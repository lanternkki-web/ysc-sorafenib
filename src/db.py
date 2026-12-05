# -*- coding: utf-8 -*-
"""
db.py — คิวงาน + content-addressed cache + provenance บน SQLite

ทำไมต้องใช้ฐานข้อมูลแทนการเขียนไฟล์ CSV เฉย ๆ
---------------------------------------------------------------------------
การ dock โมเลกุลหลายพันตัวใช้เวลาหลายวัน ระหว่างนั้นเครื่องอาจดับ อาจต้องปิด
เพื่อเอาไปเรียน หรือโดน Ctrl-C โดยบังเอิญ ถ้าเก็บผลด้วยการต่อท้ายไฟล์ CSV
เราจะไม่มีทางรู้ว่า "งานไหนทำไปแล้ว งานไหนกำลังทำค้างอยู่ งานไหนยังไม่เริ่ม"
และถ้ารันสองเครื่องพร้อมกันก็จะทำงานซ้ำกันโดยไม่รู้ตัว

SQLite แก้ปัญหานี้ด้วย transaction: การ "จอง" งานเป็นการกระทำที่แบ่งแยกไม่ได้
(atomic) จึงรับประกันได้ว่างานหนึ่งชิ้นถูกจองโดย worker เดียวเท่านั้น

!! คำเตือนสำคัญเรื่องการใช้สองเครื่อง !!
---------------------------------------------------------------------------
ห้ามวางไฟล์ SQLite ไฟล์เดียวไว้บน OneDrive / Google Drive / network share
แล้วให้สองเครื่องเขียนพร้อมกันเด็ดขาด ไฟล์จะพัง (corrupt) เพราะ:
  1) SQLite ใช้กลไก file locking ของระบบปฏิบัติการ ซึ่งข้ามเครือข่ายแล้วไม่น่าเชื่อถือ
  2) โหมด WAL ต้องใช้ shared memory ซึ่งใช้ข้ามเครื่องไม่ได้เลย
  3) โปรแกรม sync จะมองเห็นไฟล์ถูกแก้สองทางแล้วสร้างไฟล์ conflict ทับของจริง

วิธีที่ถูกต้อง: แต่ละเครื่องมีไฟล์ SQLite ของตัวเอง แบ่งงานกันด้วย
    python -m src.cli dock --shard 0 --of 2     (เครื่อง A)
    python -m src.cli dock --shard 1 --of 2     (เครื่อง B)
แล้วค่อยรวมผลทีหลังด้วย src/merge.py โดยใช้ cache_key เป็นคีย์รวม
(cache_key เป็น hash ของเงื่อนไขการคำนวณ จึงเป็นรหัสประจำตัวที่ไม่ชนกันข้ามเครื่อง)
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import random
import sqlite3
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import yaml

# ---------------------------------------------------------------------------
# ชนิดข้อมูลช่วยอ่าน
# ---------------------------------------------------------------------------
Clock = Callable[[], float]
Vec3 = Sequence[float]

DEFAULT_CONFIG_PATH = Path("config/config.yaml")
SCHEMA_PATH = Path(__file__).with_name("schema.sql")


# ===========================================================================
# ส่วนที่ 1 : config และ provenance
# ===========================================================================

def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    """
    อ่าน config.yaml

    ต้องระบุ encoding="utf-8" เสมอ เพราะค่าเริ่มต้นของ Windows ภาษาไทยคือ cp874
    ถ้าไม่ระบุ ไฟล์ที่มีคอมเมนต์ภาษาไทยจะอ่านไม่ออกและโปรแกรมพังทันที
    """
    with io.open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def canonical_json(obj: Any) -> str:
    """
    แปลงเป็น JSON แบบ "รูปเดียวเท่านั้น" สำหรับนำไป hash

    sort_keys=True  : ลำดับคีย์ใน dict ของ Python ไม่แน่นอน ถ้าไม่เรียงก่อน
                      ข้อมูลเดียวกันจะได้ hash คนละค่า
    separators      : ตัดช่องว่างออก ไม่ให้การจัดรูปแบบมีผลต่อ hash
    ensure_ascii    : False เพื่อให้ข้อความไทยเป็นอักขระจริง ไม่ใช่ \\uXXXX
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def hash_text(text: str, algorithm: str = "sha256") -> str:
    return hashlib.new(algorithm, text.encode("utf-8")).hexdigest()


def config_hash(config: Mapping[str, Any], algorithm: str = "sha256") -> str:
    """hash ของ config ทั้งก้อน — เปลี่ยนค่าใด ๆ ใน config = run คนละอันทันที"""
    return hash_text(canonical_json(config), algorithm)


def git_commit() -> str | None:
    """
    commit ปัจจุบันของ repo คืน None ถ้ายังไม่ได้ init git หรือไม่มี git ในเครื่อง

    ต้องไม่ทำให้โปรแกรมพังถ้าไม่มี git เพราะ pipeline ต้องรันได้แม้ยังไม่ได้ตั้ง repo
    """
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10,
            cwd=Path(__file__).resolve().parent.parent,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    sha = out.stdout.strip()
    return sha or None


def package_versions(packages: Iterable[str]) -> dict[str, str]:
    """
    เวอร์ชันของแพ็กเกจที่ต้องบันทึก

    เหตุผลเชิงวิทยาศาสตร์: RDKit คนละเวอร์ชันอาจให้ canonical SMILES ต่างกัน
    และ scikit-learn คนละเวอร์ชันอาจให้ผลโมเดลต่างกันแม้ seed เท่ากัน
    ถ้าไม่บันทึกไว้ เราจะอธิบายไม่ได้ว่าทำไมรันซ้ำแล้วผลไม่ตรงเดิม
    """
    from importlib.metadata import PackageNotFoundError, version

    result: dict[str, str] = {}
    for name in packages:
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = "not-installed"
    import sys
    result["python"] = sys.version.split()[0]
    result["sqlite3"] = sqlite3.sqlite_version
    return result


# ===========================================================================
# ส่วนที่ 2 : content-addressed cache key
# ===========================================================================

def compute_cache_key(
    *,
    canonical_smiles: str,
    inchikey: str,
    receptor_file_hash: str,
    box_center: Vec3,
    box_size: Vec3,
    exhaustiveness: int,
    seed: int,
    vina_version: str,
    coordinate_decimals: int = 3,
    algorithm: str = "sha256",
) -> str:
    """
    คำนวณรหัสประจำตัวของ "การคำนวณหนึ่งครั้ง" จากเงื่อนไขทั้งหมดที่มีผลต่อคะแนน

    แนวคิด content-addressed: ถ้าเงื่อนไขทุกอย่างเหมือนเดิมเป๊ะ ผลลัพธ์ย่อมเหมือนเดิม
    จึงไม่ต้องเรียก vina ซ้ำ ดึงคะแนนเก่ามาใช้ได้เลย
    => ประหยัดเวลาคำนวณมหาศาลเมื่อต้องรัน pipeline ซ้ำ หรือเพิ่มโมเลกุลเข้าไปทีหลัง

    เขียนเป็น keyword-only arguments (มี * นำหน้า) ตั้งใจให้เรียกผิดลำดับไม่ได้
    ถ้าสลับ box_center กับ box_size โดยบังเอิญ cache จะพังเงียบ ๆ หาสาเหตุยากมาก

    ทำไมแปลงพิกัดเป็น "สตริงทศนิยมตายตัว" ไม่ใช่ส่ง float ตรง ๆ
    ------------------------------------------------------------------
    float ตัวเดียวกันอาจพิมพ์ออกมาไม่เหมือนกันระหว่างเครื่อง/เวอร์ชัน Python
    (เช่น 0.1+0.2 ได้ 0.30000000000000004) ถ้าเอา repr ของ float ไป hash ตรง ๆ
    cache จะ miss ทั้งที่เงื่อนไขเหมือนกัน การ format เป็น "%.3f" ตัดปัญหานี้ทิ้งทั้งหมด
    และยังกัน -0.0 กับ 0.0 ที่ hash ไม่ตรงกันด้วย

    !! เปลี่ยน coordinate_decimals = cache_key เดิมใช้ไม่ได้ทั้งหมด ต้อง dock ใหม่ !!
    """
    def fmt3(values: Vec3) -> list[str]:
        return ["{:.{nd}f}".format(float(v) + 0.0, nd=coordinate_decimals) for v in values]

    if len(box_center) != 3 or len(box_size) != 3:
        raise ValueError("box_center และ box_size ต้องมี 3 ค่า (x, y, z)")

    payload = {
        "canonical_smiles": canonical_smiles,
        "inchikey": inchikey,
        "receptor_file_hash": receptor_file_hash,
        "box_center": fmt3(box_center),
        "box_size": fmt3(box_size),
        "exhaustiveness": int(exhaustiveness),
        "seed": int(seed),
        "vina_version": vina_version,
    }
    return hash_text(canonical_json(payload), algorithm)


def file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """hash ของไฟล์ receptor — เตรียม receptor ใหม่เมื่อไหร่ cache จะ miss เองโดยอัตโนมัติ"""
    h = hashlib.sha256()
    with io.open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


# ===========================================================================
# ส่วนที่ 3 : คลาสฐานข้อมูล
# ===========================================================================

class Database:
    """
    ตัวจัดการฐานข้อมูลของ pipeline

    การเชื่อมต่อแยกตามเธรด (thread-local)
    ------------------------------------------------------------------
    object ของ sqlite3.Connection ใช้ข้ามเธรดไม่ได้โดยปลอดภัย คลาสนี้จึงสร้าง
    connection แยกให้แต่ละเธรดอัตโนมัติ ทำให้เรียกใช้จากหลายเธรดพร้อมกันได้
    โดยไม่ต้องตั้ง check_same_thread=False (ซึ่งเป็นการปิดระบบกันพลาดทิ้งเฉย ๆ)

    clock แบบฉีดเข้ามาได้ (injectable)
    ------------------------------------------------------------------
    พารามิเตอร์ clock มีไว้เพื่อการทดสอบ: เกณฑ์ว่า worker ตายคือ heartbeat
    เก่าเกิน 15 นาที ถ้าใช้ time.time() ตรง ๆ การทดสอบกลไกนี้จะต้องรอจริง 15 นาที
    การฉีดนาฬิกาปลอมเข้ามาทำให้ทดสอบได้ในเสี้ยววินาที โดยโค้ดที่ใช้งานจริงไม่เปลี่ยน
    """

    def __init__(
        self,
        path: str | Path,
        config: Mapping[str, Any] | None = None,
        worker_id: str | None = None,
        clock: Clock = time.time,
    ) -> None:
        self.config = dict(config) if config is not None else load_config()
        self.path = Path(path)
        self._now = clock
        self._local = threading.local()
        self._rng = random.Random(0)

        db_cfg = self.config["database"]
        self.journal_mode: str = db_cfg["journal_mode"]
        self.synchronous: str = db_cfg["synchronous"]
        self.busy_timeout_ms: int = int(db_cfg["busy_timeout_ms"])
        self.stale_heartbeat_seconds: float = float(db_cfg["stale_heartbeat_seconds"])
        self.max_attempts: int = int(db_cfg["max_attempts"])
        self.claim_max_retries: int = int(db_cfg["claim_max_retries"])
        self.claim_retry_base_seconds: float = float(db_cfg["claim_retry_base_seconds"])

        cache_cfg = self.config["cache"]
        self.coordinate_decimals: int = int(cache_cfg["coordinate_decimals"])
        self.hash_algorithm: str = cache_cfg["hash_algorithm"]

        # worker_id: อาร์กิวเมนต์ > ตัวแปรสภาพแวดล้อม > config
        self.worker_id: str = (
            worker_id
            or os.environ.get("YSC_WORKER_ID")
            or self.config["project"]["worker_id"]
        )

        self.path.parent.mkdir(parents=True, exist_ok=True)

    # -- การเชื่อมต่อ -------------------------------------------------------

    @property
    def conn(self) -> sqlite3.Connection:
        con = getattr(self._local, "conn", None)
        if con is None:
            con = self._new_connection()
            self._local.conn = con
        return con

    def _new_connection(self) -> sqlite3.Connection:
        con = sqlite3.connect(
            str(self.path),
            timeout=self.busy_timeout_ms / 1000.0,
            # isolation_level=None คือปิดการจัดการ transaction อัตโนมัติของ Python
            # เพราะเราต้องสั่ง BEGIN IMMEDIATE เองเพื่อให้การจองงานเป็น atomic จริง
            isolation_level=None,
        )
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode = {}".format(self.journal_mode))
        con.execute("PRAGMA synchronous = {}".format(self.synchronous))
        con.execute("PRAGMA busy_timeout = {}".format(self.busy_timeout_ms))
        # SQLite ปิด foreign key ไว้เป็นค่าเริ่มต้นเพื่อความเข้ากันได้ย้อนหลัง
        # ต้องเปิดเองทุก connection ไม่งั้นความสัมพันธ์ระหว่างตารางไม่ถูกบังคับใช้
        con.execute("PRAGMA foreign_keys = ON")
        return con

    def close(self) -> None:
        con = getattr(self._local, "conn", None)
        if con is not None:
            con.close()
            self._local.conn = None

    def __enter__(self) -> "Database":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- transaction สำหรับเขียนข้อมูลจำนวนมาก --------------------------------

    @contextlib.contextmanager
    def transaction(self):
        """
        รวมการเขียนหลายครั้งให้เป็น transaction เดียว

        ทำไมต้องมี
        ------------------------------------------------------------------
        connection ของเราตั้ง isolation_level=None (autocommit) เพื่อให้คุม
        BEGIN IMMEDIATE เองได้ตอนจองงาน ผลข้างเคียงคือการ INSERT ทุกครั้งจะ
        commit ทันที ซึ่งหมายถึงการเขียนลงดิสก์จริงทุกแถว

        ตอนนำเข้าไลบรารี 3,322 โมเลกุล (แต่ละตัวมี structure อีกอย่างน้อย 1 แถว)
        การ commit ทีละแถวจะช้ากว่าการรวมเป็นก้อนเดียวหลายสิบเท่า
        ใช้แบบนี้:
            with db.transaction():
                for ... : db.add_molecule(...)

        ถ้าเกิด error กลางทาง จะ ROLLBACK ทั้งก้อน ไม่เหลือข้อมูลค้างครึ่ง ๆ กลาง ๆ
        """
        con = self.conn
        con.execute("BEGIN IMMEDIATE")
        try:
            yield con
        except Exception:
            self._safe_rollback(con)
            raise
        else:
            con.execute("COMMIT")

    # -- schema -------------------------------------------------------------

    def init_schema(self) -> None:
        with io.open(SCHEMA_PATH, "r", encoding="utf-8") as fh:
            self.conn.executescript(fh.read())

    # -- runs (provenance) --------------------------------------------------

    def start_run(self, command: str | None = None, notes: str | None = None) -> int:
        """
        เปิด run ใหม่ บันทึก git commit + เวอร์ชันแพ็กเกจ + hash ของ config

        ทุกผลลัพธ์ในฐานข้อมูลผูกกับ run_id จึงตอบได้เสมอว่า
        "ตัวเลขนี้มาจากการรันครั้งไหน ด้วยโค้ดคอมมิตไหน ด้วยค่าพารามิเตอร์อะไร"
        """
        now = self._now()
        versions = package_versions(self.config["provenance"]["tracked_packages"])
        cur = self.conn.execute(
            """
            INSERT INTO runs (run_uuid, worker_id, command, started_at, git_commit,
                              package_versions_json, config_hash, config_json, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(uuid.uuid4()), self.worker_id, command, now, git_commit(),
                canonical_json(versions),
                config_hash(self.config, self.hash_algorithm),
                canonical_json(self.config),
                notes,
            ),
        )
        return int(cur.lastrowid)

    def finish_run(self, run_id: int) -> None:
        self.conn.execute("UPDATE runs SET finished_at = ? WHERE id = ?", (self._now(), run_id))

    # -- ตัวนับ -------------------------------------------------------------

    def increment_counter(self, run_id: int, name: str, by: int = 1) -> None:
        """เพิ่มตัวนับแบบ atomic (UPSERT) เรียกจากหลาย worker พร้อมกันได้"""
        self.conn.execute(
            """
            INSERT INTO counters (run_id, name, value) VALUES (?, ?, ?)
            ON CONFLICT(run_id, name) DO UPDATE SET value = value + excluded.value
            """,
            (run_id, name, by),
        )

    def get_counter(self, run_id: int, name: str) -> int:
        row = self.conn.execute(
            "SELECT value FROM counters WHERE run_id = ? AND name = ?", (run_id, name)
        ).fetchone()
        return int(row["value"]) if row else 0

    # -- การใส่ข้อมูลพื้นฐาน -------------------------------------------------

    def add_molecule(
        self,
        smiles: str,
        inchikey: str,
        parent_smiles: str | None = None,
        generation_params: Mapping[str, Any] | None = None,
        source: str | None = None,
        run_id: int | None = None,
    ) -> int:
        """
        เพิ่มโมเลกุล ถ้า inchikey ซ้ำจะคืน id เดิมแทนการสร้างแถวใหม่

        InChIKey เป็นรหัสมาตรฐานสากลของโครงสร้างโมเลกุล การตั้งเป็น UNIQUE
        ทำให้การ merge ข้อมูลจากสองเครื่องรวมโมเลกุลเดียวกันเข้าด้วยกันได้เอง
        """
        self.conn.execute(
            """
            INSERT INTO molecules (worker_id, smiles, inchikey, parent_smiles,
                                   generation_params, source, run_id, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(inchikey) DO NOTHING
            """,
            (
                self.worker_id, smiles, inchikey, parent_smiles,
                canonical_json(generation_params) if generation_params else None,
                source, run_id, self._now(),
            ),
        )
        row = self.conn.execute("SELECT id FROM molecules WHERE inchikey = ?", (inchikey,)).fetchone()
        return int(row["id"])

    def add_structure(
        self,
        molecule_id: int,
        protonation_state: str,
        smiles: str,
        inchikey: str,
        net_charge: int | None = None,
        pdbqt_path: str | None = None,
    ) -> int:
        self.conn.execute(
            """
            INSERT INTO structures (worker_id, molecule_id, protonation_state, smiles,
                                    inchikey, net_charge, pdbqt_path, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(molecule_id, protonation_state) DO NOTHING
            """,
            (self.worker_id, molecule_id, protonation_state, smiles,
             inchikey, net_charge, pdbqt_path, self._now()),
        )
        row = self.conn.execute(
            "SELECT id FROM structures WHERE molecule_id = ? AND protonation_state = ?",
            (molecule_id, protonation_state),
        ).fetchone()
        return int(row["id"])

    def add_receptor(
        self,
        name: str,
        target: str,
        file_hash: str,
        box_center: Vec3,
        box_size: Vec3,
        structure_set: int = 1,
        pdb_id: str | None = None,
        chain: str | None = None,
        file_path: str | None = None,
        conformational_state: str | None = None,
        notes: str | None = None,
    ) -> int:
        self.conn.execute(
            """
            INSERT INTO receptors (name, target, structure_set, pdb_id, chain, file_path,
                                   file_hash, box_center_x, box_center_y, box_center_z,
                                   box_size_x, box_size_y, box_size_z,
                                   conformational_state, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(name) DO NOTHING
            """,
            (name, target, structure_set, pdb_id, chain, file_path, file_hash,
             float(box_center[0]), float(box_center[1]), float(box_center[2]),
             float(box_size[0]), float(box_size[1]), float(box_size[2]),
             conformational_state, notes, self._now()),
        )
        row = self.conn.execute("SELECT id FROM receptors WHERE name = ?", (name,)).fetchone()
        return int(row["id"])

    def get_receptor(self, receptor_id: int) -> sqlite3.Row:
        row = self.conn.execute("SELECT * FROM receptors WHERE id = ?", (receptor_id,)).fetchone()
        if row is None:
            raise KeyError("ไม่พบ receptor id={}".format(receptor_id))
        return row

    # -- คิวงาน -------------------------------------------------------------

    def cache_key_for(
        self,
        structure_id: int,
        receptor_id: int,
        exhaustiveness: int,
        seed: int,
        vina_version: str,
    ) -> str:
        """คำนวณ cache_key ของคู่ (structure, receptor, พารามิเตอร์) จากข้อมูลในฐานข้อมูล"""
        rec = self.get_receptor(receptor_id)
        srow = self.conn.execute(
            "SELECT smiles, inchikey FROM structures WHERE id = ?", (structure_id,)
        ).fetchone()
        if srow is None:
            raise KeyError("ไม่พบ structure id={}".format(structure_id))
        return compute_cache_key(
            canonical_smiles=srow["smiles"],
            inchikey=srow["inchikey"],
            receptor_file_hash=rec["file_hash"],
            box_center=(rec["box_center_x"], rec["box_center_y"], rec["box_center_z"]),
            box_size=(rec["box_size_x"], rec["box_size_y"], rec["box_size_z"]),
            exhaustiveness=exhaustiveness,
            seed=seed,
            vina_version=vina_version,
            coordinate_decimals=self.coordinate_decimals,
            algorithm=self.hash_algorithm,
        )

    def get_score_for_structure(
        self,
        structure_id: int,
        receptor_id: int,
        exhaustiveness: int,
        seed: int,
        vina_version: str,
    ) -> dict | None:
        """
        ดึงคะแนนของ structure หนึ่งตัว โดยค้นผ่าน "เนื้อหา" ไม่ใช่ผ่าน jobs.structure_id

        ทำไมต้องมีเมธอดนี้
        ------------------------------------------------------------------
        งานถูกยุบรวมด้วย cache_key ซึ่งคำนวณจากเนื้อหาเคมี ถ้าโมเลกุลสองแถว
        มี SMILES และ InChIKey เหมือนกันเป๊ะ (เช่น protonation state ที่ซ้ำกัน
        หรือโมเลกุลเดียวกันที่ CReM สร้างซ้ำจากคนละเส้นทาง) ทั้งคู่จะใช้ job เดียวกัน
        คอลัมน์ jobs.structure_id จึงบันทึกแค่ "structure ตัวแรกที่สร้าง job นี้"
        ไม่ใช่ตัวเดียวที่ใช้ผลนี้ได้

        ถ้าค้นด้วย WHERE jobs.structure_id = ? ตรง ๆ จะหาคะแนนของตัวที่สองไม่เจอ
        ทั้งที่คำนวณไว้แล้ว เมธอดนี้จึงคำนวณ cache_key จากเนื้อหาของ structure
        ที่ถามถึง แล้วค่อยไปหาคะแนน ซึ่งให้คำตอบถูกต้องเสมอไม่ว่าใครเป็นเจ้าของ job
        """
        key = self.cache_key_for(
            structure_id=structure_id, receptor_id=receptor_id,
            exhaustiveness=exhaustiveness, seed=seed, vina_version=vina_version,
        )
        row = self.conn.execute(
            """
            SELECT s.* FROM scores s
              JOIN jobs j ON j.id = s.job_id
             WHERE j.cache_key = ?
            """,
            (key,),
        ).fetchone()
        return dict(row) if row else None

    def enqueue_job(
        self,
        structure_id: int,
        receptor_id: int,
        exhaustiveness: int,
        seed: int,
        vina_version: str,
        al_round: int = 0,
        selected_by: str = "seed",
    ) -> tuple[int, bool]:
        """
        เพิ่มงานเข้าคิว คืน (job_id, created)

        created = False แปลว่างานนี้มีอยู่แล้ว (cache_key ซ้ำ) จึงไม่สร้างแถวใหม่
        นี่คือชั้นป้องกันการทำงานซ้ำชั้นแรก ก่อนจะถึงการเช็ค cache ของคะแนน

        หมายเหตุสำคัญ: การยุบรวมอิง "เนื้อหาเคมี" ไม่ใช่ structure_id
        ถ้า structure สองแถวมี SMILES + InChIKey เหมือนกันเป๊ะ จะใช้ job เดียวกัน
        (ถูกต้องแล้ว เพราะ Vina ที่ seed เดียวกันกับอินพุตเดียวกันให้ผลเท่ากันเสมอ
        การ dock ซ้ำจึงเป็นการเปลืองเวลาเปล่า)
        => เวลาจะอ่านคะแนนของ structure ตัวใดตัวหนึ่ง ให้ใช้ get_score_for_structure()
           อย่าค้นด้วย WHERE jobs.structure_id = ? เพราะจะพลาดตัวที่ถูกยุบรวม
        """
        key = self.cache_key_for(
            structure_id=structure_id, receptor_id=receptor_id,
            exhaustiveness=exhaustiveness, seed=seed, vina_version=vina_version,
        )
        cur = self.conn.execute(
            """
            INSERT INTO jobs (worker_id, structure_id, receptor_id, exhaustiveness, seed,
                              cache_key, al_round, selected_by, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(cache_key) DO NOTHING
            """,
            (self.worker_id, structure_id, receptor_id, exhaustiveness, seed,
             key, al_round, selected_by, self._now()),
        )
        created = cur.rowcount == 1
        row = self.conn.execute("SELECT id FROM jobs WHERE cache_key = ?", (key,)).fetchone()
        return int(row["id"]), created

    def claim_job(self, shard: int | None = None, of: int | None = None,
                  source: str | None = None,
                  selected_by: str | None = None) -> dict | None:
        """
        จองงาน 1 ชิ้นแบบ atomic คืน None เมื่อไม่มีงานเหลือ

        ทำไมต้อง BEGIN IMMEDIATE
        ------------------------------------------------------------------
        ถ้าเขียนแบบธรรมดา (SELECT หางานว่าง แล้ว UPDATE จองงานนั้น) สอง worker
        อาจ SELECT เจองานชิ้นเดียวกันในเสี้ยววินาทีเดียวกัน แล้วต่างคนต่าง UPDATE
        => งานชิ้นเดียวถูกทำสองรอบ เปลืองเวลาคำนวณและผลลัพธ์อาจซ้อนกัน
        (ปัญหาคลาสสิกชื่อ race condition)

        BEGIN IMMEDIATE สั่งให้ SQLite ขอ write lock ทันทีตั้งแต่เปิด transaction
        ไม่ใช่รอตอนจะเขียนจริง ทำให้ worker ที่สองต้องรอจนคนแรกทำเสร็จ
        การ SELECT-แล้ว-UPDATE จึงกลายเป็นการกระทำเดียวที่แทรกกลางไม่ได้

        เงื่อนไข AND status='pending' ใน UPDATE เป็นการป้องกันอีกชั้น
        ถ้ามีใครชิงไปก่อนจริง ๆ rowcount จะเป็น 0 แล้วเราจะวนไปหางานใหม่

        source — จองเฉพาะงานของโมเลกุลที่ติดป้าย source นั้น

        selected_by — จองเฉพาะงานที่ถูกเข้าคิวมาด้วยเหตุผลนั้น
        🔴 แกนนี้ตรงกับวิธีที่คนแบ่งงานกันจริงมากที่สุด
        เคสจริง 5 ธ.ค. 2569: คิวมีงานสองชุดคือ dude 995 งาน และ
        seed_variance 784 งาน สองเครื่องต้องแบ่งกันทำโดยไม่ชน
        แบ่งด้วย shard ไม่ได้เพราะต้องตกลงค่า of ให้ตรงกัน ซึ่งเครื่องหนึ่ง
        เริ่มรันไปแล้ว ส่วน source ก็ไม่ตรงเพราะ seed_variance คร่อม
        source สองกลุ่ม
        ------------------------------------------------------------------
        งานถูกหยิบตาม id จากน้อยไปมาก ซึ่งแปลว่า "งานที่สร้างทีหลังอยู่ท้ายคิว"
        ถ้าคิวมีงานค้างเป็นพัน แล้วงานที่ขั้นตอนถัดไปต้องใช้เพิ่งถูกสร้าง
        จะต้องรอทำงานเก่าทั้งหมดให้จบก่อน ทั้งที่ต้องการแค่ไม่กี่ชิ้น

        ตัวกรองนี้ให้เลือกทำกลุ่มที่ต้องการก่อนได้ โดยไม่ต้องลบงานที่เหลือทิ้ง
        ใช้ร่วมกับ shard ได้ตามปกติ (เงื่อนไขทั้งสองใช้พร้อมกัน)
        """
        if (shard is None) != (of is None):
            raise ValueError("ต้องระบุ shard และ of คู่กันเสมอ")
        if of is not None and not (0 <= int(shard) < int(of)):
            raise ValueError("ต้องมี 0 <= shard < of")

        where = "status = 'pending' AND attempts < :max_attempts"
        params: dict[str, Any] = {"max_attempts": self.max_attempts}
        if of is not None:
            where += " AND (id % :of) = :shard"
            params["of"] = int(of)
            params["shard"] = int(shard)
        if source is not None:
            where += (" AND structure_id IN ("
                      "SELECT st.id FROM structures st"
                      " JOIN molecules m ON m.id = st.molecule_id"
                      " WHERE m.source = :source)")
            params["source"] = str(source)
        if selected_by is not None:
            where += " AND selected_by = :selected_by"
            params["selected_by"] = str(selected_by)

        con = self.conn
        for attempt in range(self.claim_max_retries):
            try:
                con.execute("BEGIN IMMEDIATE")
                row = con.execute(
                    "SELECT * FROM jobs WHERE {} ORDER BY id LIMIT 1".format(where), params
                ).fetchone()
                if row is None:
                    con.execute("COMMIT")
                    return None

                now = self._now()
                cur = con.execute(
                    """
                    UPDATE jobs
                       SET status = 'claimed', claimed_by = ?, claimed_at = ?,
                           heartbeat = ?, attempts = attempts + 1
                     WHERE id = ? AND status = 'pending'
                    """,
                    (self.worker_id, now, now, row["id"]),
                )
                if cur.rowcount != 1:
                    con.execute("ROLLBACK")
                    continue
                con.execute("COMMIT")

                job = dict(row)
                job.update(
                    status="claimed", claimed_by=self.worker_id,
                    claimed_at=now, heartbeat=now, attempts=row["attempts"] + 1,
                )
                return job

            except sqlite3.OperationalError as exc:
                self._safe_rollback(con)
                if "locked" not in str(exc).lower() and "busy" not in str(exc).lower():
                    raise
                # ชนกับ worker อื่น: ถอยแบบ exponential backoff + สุ่มเล็กน้อย
                # การสุ่ม (jitter) กันไม่ให้ worker ทุกตัวตื่นมาชนกันซ้ำพร้อมกันอีก
                delay = self.claim_retry_base_seconds * (2 ** attempt)
                time.sleep(delay + self._rng.random() * delay)
        return None

    @staticmethod
    def _safe_rollback(con: sqlite3.Connection) -> None:
        try:
            con.execute("ROLLBACK")
        except sqlite3.OperationalError:
            pass  # ไม่มี transaction ค้างอยู่ ถือว่าปกติ

    def heartbeat(self, job_id: int) -> None:
        """
        ต่ออายุงาน — worker ต้องเรียกเป็นระยะระหว่างรัน vina

        ถ้า worker ตาย heartbeat จะหยุดอัปเดต พอเก่าเกินเกณฑ์
        requeue_stale_jobs() จะคืนงานให้คนอื่นทำต่อ งานจึงไม่สูญหาย
        """
        self.conn.execute(
            "UPDATE jobs SET heartbeat = ? WHERE id = ? AND status = 'claimed'",
            (self._now(), job_id),
        )

    def requeue_stale_jobs(self) -> int:
        """
        คืนงานของ worker ที่ตายแล้วกลับเข้าคิว คืนจำนวนงานที่ถูกคืน

        งานที่ล้มเหลวเกิน max_attempts จะถูกตั้งเป็น failed แทนการวนคืนไม่รู้จบ
        (กันกรณีโมเลกุลพิษที่ทำให้ vina crash ทุกครั้ง มาวนกินเวลาไปเรื่อย ๆ)
        """
        cutoff = self._now() - self.stale_heartbeat_seconds
        cur = self.conn.execute(
            """
            UPDATE jobs
               SET status     = CASE WHEN attempts >= :max THEN 'failed' ELSE 'pending' END,
                   last_error = CASE WHEN attempts >= :max
                                     THEN 'เกิน max_attempts หลัง heartbeat ขาด'
                                     ELSE last_error END,
                   claimed_by = NULL, claimed_at = NULL, heartbeat = NULL
             WHERE status = 'claimed' AND heartbeat IS NOT NULL AND heartbeat < :cutoff
            """,
            {"max": self.max_attempts, "cutoff": cutoff},
        )
        return int(cur.rowcount)

    def complete_job(
        self,
        job_id: int,
        run_id: int,
        affinity: float,
        wall_seconds: float,
        cpu_seconds: float,
        vina_version: str,
        all_modes: Sequence[float] | None = None,
        out_pdbqt_path: str | None = None,
    ) -> None:
        """
        บันทึกคะแนนและปิดงาน — ทำทั้งสองอย่างใน transaction เดียว

        ถ้าแยกกันทำแล้วเครื่องดับคั่นกลาง จะเกิดสภาพ "มีคะแนนแต่งานยังค้าง"
        หรือ "งานเสร็จแต่ไม่มีคะแนน" ซึ่งทำให้ข้อมูลไม่สอดคล้องกัน
        """
        con = self.conn
        con.execute("BEGIN IMMEDIATE")
        try:
            con.execute(
                """
                INSERT INTO scores (job_id, run_id, affinity, all_modes_json,
                                    wall_seconds, cpu_seconds, vina_version,
                                    out_pdbqt_path, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (job_id, run_id, float(affinity),
                 canonical_json(list(all_modes)) if all_modes is not None else None,
                 float(wall_seconds), float(cpu_seconds), vina_version,
                 out_pdbqt_path, self._now()),
            )
            con.execute("UPDATE jobs SET status = 'done' WHERE id = ?", (job_id,))
            con.execute("COMMIT")
        except Exception:
            self._safe_rollback(con)
            raise

    def fail_job(self, job_id: int, error: str) -> None:
        """
        บันทึกความล้มเหลว ถ้ายังไม่เกิน max_attempts ให้กลับเข้าคิวเพื่อลองใหม่

        เหตุผล: ความล้มเหลวบางอย่างเกิดชั่วคราว (ดิสก์เต็มชั่วขณะ ไฟล์ถูกล็อก)
        แต่บางอย่างเกิดซ้ำแน่นอน การจำกัดจำนวนครั้งแยกสองกรณีนี้ออกจากกันได้
        """
        row = self.conn.execute("SELECT attempts FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise KeyError("ไม่พบ job id={}".format(job_id))
        status = "failed" if row["attempts"] >= self.max_attempts else "pending"
        self.conn.execute(
            """
            UPDATE jobs SET status = ?, last_error = ?,
                            claimed_by = NULL, claimed_at = NULL, heartbeat = NULL
             WHERE id = ?
            """,
            (status, error, job_id),
        )

    def release_job(self, job_id: int, reason: str) -> None:
        """
        คืนงานเข้าคิวโดยไม่นับเป็นการลองหนึ่งครั้ง

        🔴 ใช้เฉพาะกรณีที่ความล้มเหลวไม่ได้เกิดจากตัวงาน
        ------------------------------------------------------------------
        เคสจริง 4 ธ.ค. 2569: โน้ตบุ๊กหลับระหว่างรัน เวลานาฬิกาจึงรวมเวลา
        ที่เครื่องหลับเข้าไปด้วย งานถูกฆ่าทิ้งทั้งที่ CPU แทบไม่ได้ทำงาน

            งาน 12335 ล้มเหลว: vina ใช้เวลาเกินกำหนด (62344 วินาที)
            งาน 12335 ล้มเหลว: vina ใช้เวลาเกินกำหนด (12146 วินาที)
            งาน 12335 -8.79 kcal/mol  (393.7 วินาที CPU)   <- ครั้งที่สามผ่านสบาย

        ถ้านับเป็นการลอง เครื่องที่หลับสามคืนติดกันจะทำให้งานที่ไม่มีปัญหา
        อะไรเลยถูกตีตราว่าล้มเหลวถาวร แล้วไม่มีใครรู้ว่าเสียผลไปเพราะอะไร
        """
        self.conn.execute(
            """
            UPDATE jobs
               SET status = 'pending', last_error = ?,
                   attempts = MAX(attempts - 1, 0),
                   claimed_by = NULL, claimed_at = NULL, heartbeat = NULL
             WHERE id = ?
            """,
            (reason, job_id),
        )

    # -- cache --------------------------------------------------------------

    def lookup_cached_score(self, cache_key: str, run_id: int | None = None) -> dict | None:
        """
        หาคะแนนที่เคยคำนวณไว้แล้วจาก cache_key

        เจอ  -> คืนคะแนนเดิม ไม่ต้องเรียก vina ซ้ำ และนับ cache_hit
        ไม่เจอ -> คืน None และนับ cache_miss
        อัตราส่วน hit/miss คือหนึ่งในตัวเลขประสิทธิภาพที่รายงานได้
        """
        row = self.conn.execute(
            """
            SELECT s.* FROM scores s
              JOIN jobs j ON j.id = s.job_id
             WHERE j.cache_key = ? AND j.status = 'done'
            """,
            (cache_key,),
        ).fetchone()
        if run_id is not None:
            self.increment_counter(run_id, "cache_hit" if row else "cache_miss")
        return dict(row) if row else None

    # -- สรุปสถานะ ----------------------------------------------------------

    def job_status_counts(self) -> dict[str, int]:
        rows = self.conn.execute("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status").fetchall()
        return {r["status"]: int(r["n"]) for r in rows}

    def pending_count(self, shard: int | None = None, of: int | None = None) -> int:
        sql = "SELECT COUNT(*) AS n FROM jobs WHERE status = 'pending' AND attempts < ?"
        params: list[Any] = [self.max_attempts]
        if of is not None:
            sql += " AND (id % ?) = ?"
            params += [int(of), int(shard)]
        return int(self.conn.execute(sql, params).fetchone()["n"])

    def recent_activity(self, window_minutes: float = 10.0) -> dict:
        """
        ดูว่ามีการบันทึกคะแนนล่าสุดเมื่อไหร่ และช่วงที่ผ่านมาทำได้กี่งาน

        ตอบคำถามที่ job_status_counts ตอบไม่ได้: **ตอนนี้ยังทำงานอยู่ไหม**

        จำนวนงานที่ค้างบอกไม่ได้ว่าเครื่องกำลังเดินอยู่หรือหยุดไปแล้ว
        ถ้าโปรแกรมตายกลางคัน ตัวเลขจะค้างอยู่เท่าเดิมตลอดไปโดยไม่มีอะไรบอก
        ผู้ใช้จะนั่งรออยู่หลายชั่วโมงโดยไม่รู้ว่าไม่มีอะไรเกิดขึ้นแล้ว

        เวลาล่าสุดของการบันทึกคะแนนคือสัญญาณที่ตรงที่สุด
        """
        row = self.conn.execute(
            "SELECT MAX(created_at) AS t, COUNT(*) AS n FROM scores").fetchone()
        last = row["t"]
        now = self._now()
        cutoff = now - window_minutes * 60.0
        recent = self.conn.execute(
            "SELECT COUNT(*) AS n FROM scores WHERE created_at >= ?",
            (cutoff,)).fetchone()["n"]
        return {
            "last_score_at": last,
            "seconds_since": (now - last) if last else None,
            "n_total": row["n"],
            "n_recent": recent,
            "window_minutes": window_minutes,
            "jobs_per_hour": recent * 60.0 / window_minutes if recent else 0.0,
        }

    def failed_jobs(self, limit: int = 10) -> list[dict]:
        """
        รายละเอียดงานที่ล้มเหลว พร้อมเหตุผลที่บันทึกไว้

        ตอบคำถามว่า "failed 2 คืออะไร" ซึ่งเป็นคำถามแรกที่ทุกคนถาม
        และเดิมตอบไม่ได้เลยจากบรรทัดคำสั่ง ต้องเปิด SQLite เองเท่านั้น
        """
        rows = self.conn.execute(
            """
            SELECT m.source          AS source,
                   m.inchikey        AS inchikey,
                   rc.name           AS receptor,
                   j.attempts        AS attempts,
                   j.last_error      AS last_error
            FROM jobs j
            JOIN receptors rc   ON rc.id = j.receptor_id
            LEFT JOIN structures st ON st.id = j.structure_id
            LEFT JOIN molecules m   ON m.id = st.molecule_id
            WHERE j.status = 'failed'
            ORDER BY j.id
            LIMIT ?
            """, (limit,)).fetchall()
        return [dict(r) for r in rows]

    def failure_reasons(self) -> list[tuple[str, int]]:
        """
        นับงานที่ล้มเหลวแยกตามสาเหตุ

        จัดกลุ่มด้วยคำขึ้นต้นของข้อความ เพราะข้อความเต็มมักมีชื่อไฟล์หรือ
        เลขเฉพาะของงานนั้นติดมาด้วย ถ้าจัดกลุ่มด้วยข้อความเต็มจะได้
        หนึ่งกลุ่มต่อหนึ่งงาน ซึ่งไม่ช่วยให้เห็นภาพรวมเลย
        """
        rows = self.conn.execute(
            "SELECT last_error FROM jobs WHERE status = 'failed'").fetchall()
        counter: dict[str, int] = {}
        for r in rows:
            msg = (r["last_error"] or "(ไม่ได้บันทึกเหตุผล)").strip()
            # 🔴 เอาเฉพาะบรรทัดแรก ก่อนตัดความยาว
            # ข้อความผิดพลาดหลายอันมีคำอธิบายเพิ่มในบรรทัดถัดไป
            # ถ้าตัดด้วยจำนวนตัวอักษรเฉย ๆ จะได้เศษของบรรทัดที่สอง
            # มาห้อยท้ายในตารางสรุป ซึ่งอ่านแล้วงง
            first = msg.splitlines()[0].strip()
            key = first.split(":")[0] if ":" in first else first
            counter[key.strip()[:60]] = counter.get(key.strip()[:60], 0) + 1
        return sorted(counter.items(), key=lambda kv: -kv[1])

    def compute_cost_summary(self, run_id: int | None = None) -> dict[str, float]:
        """
        รวมต้นทุนการคำนวณ — ตัวเลขชุดนี้เอาไปทำกราฟ speedup ได้ตรง ๆ

        cpu_seconds รวม คือหน่วยวัดที่ยุติธรรมกว่า wall time เพราะไม่ขึ้นกับว่า
        รันขนานกี่ process และเครื่องสองเครื่องสเปกต่างกัน
        """
        sql = "SELECT COUNT(*) AS n, SUM(wall_seconds) AS w, SUM(cpu_seconds) AS c FROM scores"
        params: tuple = ()
        if run_id is not None:
            sql += " WHERE run_id = ?"
            params = (run_id,)
        r = self.conn.execute(sql, params).fetchone()
        n = int(r["n"] or 0)
        return {
            "n_scores": n,
            "wall_seconds_total": float(r["w"] or 0.0),
            "cpu_seconds_total": float(r["c"] or 0.0),
            "cpu_hours_total": float(r["c"] or 0.0) / 3600.0,
            "mean_cpu_seconds": (float(r["c"] or 0.0) / n) if n else 0.0,
        }
