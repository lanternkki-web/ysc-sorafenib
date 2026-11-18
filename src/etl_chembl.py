# -*- coding: utf-8 -*-
"""
etl_chembl.py — ดึงและคัดกรองข้อมูล IC50 จาก ChEMBL (6 ชั้น นับทุกชั้น)

ข้อมูลนี้ใช้ทำสองอย่าง
---------------------------------------------------------------------------
  1. ชุดอ้างอิงสำหรับแปลงคะแนน docking เป็น percentile ของแต่ละเป้าหมาย
  2. ชุดตรวจสมมติฐาน 3.1 — ค่า RSPI ต้องสัมพันธ์กับผลต่าง pIC50 จริง

🔴 สิ่งที่แก้จาก legacy/chembl_fetch.py : การคัดเฉพาะ wild-type
---------------------------------------------------------------------------
โค้ดเดิมตัดสินว่า assay เป็นโปรตีนกลายพันธุ์หรือไม่ โดย **ค้นคำ** ในข้อความ
assay_description เช่น "mutant", "v600", "resistant"

วิธีนี้ติดธงผิดจำนวนมาก เพราะคำอธิบาย assay ของ wild-type มักกล่าวถึง V600E
เพื่อการเปรียบเทียบ เช่น "Inhibition of wild type BRAF relative to V600E mutant"
ซึ่งเป็น assay ของ wild-type แท้ ๆ แต่โดนตัดทิ้ง
CLAUDE.md บันทึกว่าวิธีนี้ตัดข้อมูลทิ้งไป 70-80%

วิธีใหม่ใช้ฟิลด์ `variant_sequence` ของ ChEMBL ซึ่งผู้ดูแลฐานข้อมูลระบุไว้
อย่างมีโครงสร้างว่า assay นั้นใช้โปรตีนกลายพันธุ์ตัวไหน ถ้าไม่มีค่า = wild-type
เป็นข้อเท็จจริงจากฐานข้อมูล ไม่ใช่การเดาจากข้อความ

โมดูลนี้ยังคำนวณผลของวิธีเดิมไว้ด้วย (คอลัมน์ text_flag) เพื่อให้รายงาน
เปรียบเทียบได้ว่าการแก้ครั้งนี้กู้ข้อมูลกลับมาได้เท่าไร

ทำไมต้องเก็บ cache ทีละหน้า
---------------------------------------------------------------------------
ตรวจพบเมื่อ 2026-11-11 ว่า ChEMBL ตอบ HTTP 500 สลับกับ 200 อัตราสำเร็จราว 1 ใน 3
ถ้าดึงไป 50 หน้าแล้วหน้าที่ 51 ล่ม แล้วเก็บ cache ตอนจบอย่างเดียว จะเสียงานทั้งหมด
โมดูลนี้จึงเก็บทุกหน้าลงดิสก์ทันทีที่ได้ รันใหม่แล้วไปต่อจากหน้าที่ค้างได้เลย
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

from .db import load_config
from .funnel import Funnel, funnel_from_counts

RDLogger.DisableLog("rdApp.*")


# ===========================================================================
# ชั้นเชื่อมต่อ ChEMBL — ทนต่อ API ที่ไม่เสถียร และรันต่อได้
# ===========================================================================

class ChemblError(RuntimeError):
    """ติดต่อ ChEMBL ไม่สำเร็จหลังลองซ้ำครบแล้ว"""


def _default_fetch(url: str, timeout: float = 120.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.load(resp)


@dataclass
class ChemblClient:
    """
    ตัวเรียก ChEMBL REST API

    fetch_json ถูกแยกออกมาเป็นพารามิเตอร์ เพื่อให้เทสต์ฉีดฟังก์ชันปลอมเข้ามาได้
    ชุดทดสอบจึงรันได้โดยไม่ต้องต่อเน็ต ซึ่งสำคัญมากเพราะ API นี้ล่มบ่อย
    ถ้าเทสต์ต้องพึ่งเน็ต เทสต์จะแดงเพราะเน็ตล่ม ไม่ใช่เพราะโค้ดผิด
    """
    base_url: str
    cache_dir: Path
    page_size: int = 100
    max_retries: int = 10
    retry_base_seconds: float = 2.0
    retry_max_seconds: float = 60.0
    fetch_json: Callable[[str], dict] = _default_fetch
    sleep: Callable[[float], None] = time.sleep
    verbose: bool = True

    def __post_init__(self) -> None:
        self.cache_dir = Path(self.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # -- การเรียกแบบลองซ้ำ --------------------------------------------------

    def get(self, resource: str, **params: Any) -> dict:
        """
        เรียก endpoint หนึ่งครั้ง พร้อมลองซ้ำแบบถอยเพิ่มขึ้นเรื่อย ๆ

        ถอยแบบ exponential เพราะถ้าเซิร์ฟเวอร์กำลังล้น การยิงซ้ำถี่ ๆ
        มีแต่ทำให้แย่ลง การรอนานขึ้นเรื่อย ๆ ให้โอกาสมันฟื้น
        """
        url = "{}/{}?{}".format(
            self.base_url.rstrip("/"), resource.lstrip("/"),
            urllib.parse.urlencode(params))
        delay = self.retry_base_seconds
        last: Exception | None = None

        for attempt in range(self.max_retries):
            try:
                return self.fetch_json(url)
            except Exception as exc:
                last = exc
                if attempt == self.max_retries - 1:
                    break
                self.sleep(delay)
                delay = min(delay * 1.7, self.retry_max_seconds)

        raise ChemblError(
            "เรียก ChEMBL ไม่สำเร็จหลังลอง {} ครั้ง: {}\n  url: {}\n"
            "  ChEMBL อาจกำลังล่ม ลองใหม่ภายหลัง — ข้อมูลที่ดึงมาแล้วถูก cache ไว้ "
            "จะไม่เสียเปล่า".format(self.max_retries, last, url)
        ) from last

    # -- cache ที่ทนต่อการถูกขัดจังหวะ ---------------------------------------

    def _read_cache(self, cache_file: Path) -> dict | None:
        """
        อ่านไฟล์ cache หนึ่งหน้า คืน None ถ้าใช้ไม่ได้

        🔴 ทำไมต้องกลืน error ไม่ใช่ปล่อยให้โยน
        ----------------------------------------------------------------
        ถ้าโปรแกรมถูกปิดกลางคัน (Ctrl-C, เน็ตหลุดแล้ว process ตาย, ไฟดับ)
        ไฟล์ที่กำลังเขียนค้างจะเหลือ JSON ที่ไม่ครบ หรือไฟล์ขนาด 0 ไบต์

        ถ้าอ่านแล้วปล่อยให้ json.loads โยน error ออกไป การรันครั้งต่อ ๆ ไป
        จะพังที่หน้าเดิมทุกครั้งตลอดไป และข้อความที่ได้คือ JSONDecodeError
        ซึ่งไม่บอกเลยว่าต้องไปลบไฟล์ไหน -> cache ที่ควรช่วยกลับกลายเป็นกับดัก

        คืน None แล้วให้ตัวเรียกดึงใหม่ทับไป เป็นพฤติกรรมที่ถูกต้อง
        เพราะหน้าที่ดึงไม่ครบก็คือหน้าที่ยังไม่มี
        """
        if not cache_file.exists():
            return None
        try:
            text = cache_file.read_text(encoding="utf-8")
            if not text.strip():
                raise ValueError("ไฟล์ว่าง")
            page = json.loads(text)
        except (json.JSONDecodeError, ValueError, OSError, UnicodeDecodeError):
            if self.verbose:
                sys.stdout.write(
                    "\r    cache เสียหาย ดึงใหม่: {}\n".format(cache_file.name))
                sys.stdout.flush()
            try:
                cache_file.unlink()
            except OSError:
                pass
            return None
        if not isinstance(page, dict):
            try:
                cache_file.unlink()
            except OSError:
                pass
            return None
        return page

    def _write_cache(self, cache_file: Path, page: dict) -> None:
        """
        เขียน cache แบบ atomic: เขียนลงไฟล์ชั่วคราวก่อน แล้วค่อย replace

        🔴 os.replace เป็นการสลับชื่อแบบ atomic ทั้งบน Windows และ Linux
        ผู้อ่านจึงเห็นไฟล์เป็นสองสถานะเท่านั้น คือ "ยังไม่มี" กับ "มีครบแล้ว"
        ไม่มีสถานะ "มีแต่ไม่ครบ" ให้ไปพังในการรันครั้งถัดไป

        เขียนทับตรง ๆ แบบเดิมไม่ปลอดภัย เพราะถ้าถูกปิดระหว่างเขียน
        ไฟล์จะเหลือ JSON ที่ขาดกลางและ cache จะพังถาวร
        """
        tmp = cache_file.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(page, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, cache_file)
        except OSError:
            # เขียน cache ไม่ได้ไม่ใช่เหตุให้งานทั้งหมดล้ม ข้อมูลยังอยู่ในหน่วยความจำ
            try:
                tmp.unlink()
            except OSError:
                pass

    # -- การดึงแบบแบ่งหน้าและ cache ทีละหน้า --------------------------------

    def get_paged(self, resource: str, result_key: str, cache_tag: str,
                  **params: Any) -> list[dict]:
        """
        ดึงข้อมูลทั้งหมดแบบแบ่งหน้า เก็บ cache ทีละหน้า

        รันใหม่เมื่อไหร่ก็อ่านหน้าที่มี cache แล้วทันที ไปต่อเฉพาะหน้าที่ยังขาด
        """
        rows: list[dict] = []
        offset = 0
        total: int | None = None

        while True:
            cache_file = self.cache_dir / "{}_{:07d}.json".format(cache_tag, offset)
            page = self._read_cache(cache_file)
            if page is None:
                page = self.get(resource, limit=self.page_size, offset=offset, **params)
                self._write_cache(cache_file, page)

            rows.extend(page.get(result_key, []))
            meta = page.get("page_meta", {})
            if total is None:
                total = int(meta.get("total_count", len(rows)))
                if self.verbose:
                    print("    ทั้งหมด {:,} รายการ".format(total))
            offset += self.page_size
            if self.verbose:
                sys.stdout.write("\r    ดึงแล้ว {:,}/{:,}".format(len(rows), total))
                sys.stdout.flush()
            if offset >= total or not page.get(result_key):
                break

        if self.verbose:
            print()
        return rows

    # -- endpoint ที่ใช้จริง ------------------------------------------------

    def resolve_targets(self, accession: str) -> list[str]:
        """
        UniProt accession -> target_chembl_id (เฉพาะ SINGLE PROTEIN ของมนุษย์)

        ใช้ accession เป็นจุดตั้งต้นเพราะเป็นรหัสสากลที่ไม่เปลี่ยน
        ส่วน target_chembl_id อาจเปลี่ยนระหว่างเวอร์ชันของ ChEMBL
        """
        data = self.get("target.json", target_components__accession=accession, limit=50)
        out = []
        for t in data.get("targets", []):
            if (t.get("target_type") == "SINGLE PROTEIN"
                    and t.get("organism") == "Homo sapiens"):
                out.append(t["target_chembl_id"])
        return sorted(set(out))

    def fetch_activities(self, target_id: str, standard_type: str,
                         assay_type: str, cache_tag: str) -> list[dict]:
        return self.get_paged(
            "activity.json", "activities", cache_tag,
            target_chembl_id=target_id, standard_type=standard_type,
            assay_type=assay_type)

    def fetch_assays(self, assay_ids: Sequence[str], cache_tag: str) -> dict[str, dict]:
        """
        ดึง metadata ของ assay โดยเฉพาะ variant_sequence และ confidence_score

        variant_sequence คือฟิลด์ที่ใช้ตัดสินว่าเป็น wild-type หรือกลายพันธุ์
        แทนการเดาจากข้อความ
        """
        out: dict[str, dict] = {}
        ids = sorted(set(assay_ids))
        chunk = 50
        for i in range(0, len(ids), chunk):
            part = ids[i:i + chunk]
            cache_file = self.cache_dir / "{}_assay_{:05d}.json".format(cache_tag, i)
            page = self._read_cache(cache_file)
            if page is None:
                page = self.get("assay.json",
                                assay_chembl_id__in=",".join(part), limit=chunk * 2)
                self._write_cache(cache_file, page)
            for a in page.get("assays", []):
                out[a["assay_chembl_id"]] = a
            if self.verbose:
                sys.stdout.write("\r    assay metadata {:,}/{:,}".format(len(out), len(ids)))
                sys.stdout.flush()
        if self.verbose and ids:
            print()
        return out


# ===========================================================================
# การคัดกรอง 6 ชั้น
# ===========================================================================

# คำที่โค้ดเดิมใช้ค้นในข้อความ — เก็บไว้เพื่อเปรียบเทียบเท่านั้น ไม่ได้ใช้ตัดออก
LEGACY_MUTANT_HINTS = ["v600", "mutant", "mutation", "d594", "g469", "k601",
                       "y340", "y341", "gatekeeper", "t529", "resistant"]


@dataclass
class TargetData:
    """ข้อมูลของเป้าหมายหนึ่งตัวหลังคัดกรองครบทุกชั้น"""
    gene: str
    label: str
    accession: str
    target_chembl_ids: list[str]
    compounds: list[dict] = field(default_factory=list)
    funnel: Funnel | None = None
    text_flag_count: int = 0
    variant_count: int = 0

    @property
    def n_compounds(self) -> int:
        return len(self.compounds)

    @property
    def n_scaffolds(self) -> int:
        return len({c["murcko_scaffold"] for c in self.compounds
                    if c.get("murcko_scaffold")})


def is_censored(relation: str | None) -> bool:
    """
    ค่าที่เป็น '>' หรือ '<' คือค่าที่วัดไม่ถึง (censored)

    เช่น "IC50 > 10000 nM" แปลว่าทดสอบถึง 10 µM แล้วยังไม่ยับยั้งครึ่งหนึ่ง
    ค่าจริงอาจเป็น 11 µM หรือ 1 M ก็ได้ เอามาคำนวณค่าเฉลี่ยหรือหาสหสัมพันธ์ไม่ได้
    เพราะจะทำให้ผลเอนเอียงอย่างคาดเดาไม่ได้
    """
    return (relation or "").strip() not in {"=", "~"}


def text_mutant_flag(description: str | None) -> bool:
    """วิธีเดิม: ค้นคำในข้อความ — คำนวณไว้เพื่อเปรียบเทียบเท่านั้น"""
    d = (description or "").lower()
    return any(h in d for h in LEGACY_MUTANT_HINTS)


def is_wild_type(assay: Mapping[str, Any]) -> bool:
    """
    wild-type = ไม่มี variant_sequence ในข้อมูล assay ของ ChEMBL

    เป็นข้อเท็จจริงที่ผู้ดูแลฐานข้อมูลระบุไว้ ไม่ใช่การตีความข้อความ
    """
    return assay.get("variant_sequence") in (None, {}, "")


def structure_keys(smiles: str | None) -> tuple[str | None, str | None, str | None]:
    """คืน (canonical_smiles, inchikey, murcko_scaffold) — None ถ้าอ่านไม่ได้"""
    if not smiles:
        return None, None, None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None, None
    try:
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    except Exception:                                   # pragma: no cover
        scaffold = None
    return Chem.MolToSmiles(mol), Chem.MolToInchiKey(mol), scaffold


def clean_activities(
    activities: Sequence[Mapping[str, Any]],
    assays: Mapping[str, Mapping[str, Any]],
    config: Mapping[str, Any],
    gene: str,
) -> tuple[list[dict], Funnel, dict[str, int]]:
    """
    คัดกรอง 6 ชั้น นับจำนวนที่เหลือทุกชั้น

      1. ดึงจาก ChEMBL
      2. assay คุณภาพดี (confidence_score สูงพอ)
      3. wild-type เท่านั้น            <- ชั้นที่แก้บั๊กจากโค้ดเดิม
      4. มีค่า IC50 หน่วย nM ที่ไม่ censored
      5. อ่านโครงสร้างได้ (SMILES ใช้ได้)
      6. ไม่ซ้ำ (InChIKey)
    """
    ccfg = config["chembl"]
    min_conf = int(ccfg["min_confidence_score"])
    n_raw = len(activities)

    # ---- ชั้น 2: คุณภาพของ assay ----
    step2 = []
    for a in activities:
        meta = assays.get(a.get("assay_chembl_id") or "", {})
        conf = meta.get("confidence_score")
        if conf is None or int(conf) >= min_conf:
            step2.append((a, meta))

    # ---- ชั้น 3: wild-type ----
    text_flagged = 0
    variant_count = 0
    step3 = []
    for a, meta in step2:
        desc = a.get("assay_description") or meta.get("description")
        if text_mutant_flag(desc):
            text_flagged += 1
        if is_wild_type(meta):
            step3.append((a, meta, text_mutant_flag(desc)))
        else:
            variant_count += 1

    # ---- ชั้น 4: ค่าที่ใช้ได้ ----
    step4 = []
    for a, meta, tflag in step3:
        if a.get("standard_units") != "nM":
            continue
        if is_censored(a.get("standard_relation")):
            continue
        try:
            value = float(a.get("standard_value"))
        except (TypeError, ValueError):
            continue
        if not (value > 0) or not math.isfinite(value):
            continue
        if a.get("data_validity_comment"):
            continue
        step4.append((a, meta, tflag, value))

    # ---- ชั้น 5: โครงสร้างอ่านได้ ----
    step5 = []
    for a, meta, tflag, value in step4:
        canon, key, scaffold = structure_keys(a.get("canonical_smiles"))
        if key is None:
            continue
        step5.append({
            "molecule_chembl_id": a.get("molecule_chembl_id"),
            "canonical_smiles": canon,
            "inchikey": key,
            "murcko_scaffold": scaffold,
            "assay_chembl_id": a.get("assay_chembl_id"),
            "document_chembl_id": a.get("document_chembl_id"),
            "ic50_nM": value,
            "pIC50": -math.log10(value * 1e-9),
            "text_flag": tflag,
        })

    # ---- ชั้น 6: ยุบค่าซ้ำ ----
    compounds = collapse_duplicates(step5, config)

    funnel = funnel_from_counts("chembl_{}".format(gene), [
        ("ดึงจาก ChEMBL", n_raw),
        ("assay confidence >= {}".format(min_conf), len(step2)),
        ("wild-type เท่านั้น", len(step3)),
        ("IC50 nM ที่ไม่ censored", len(step4)),
        ("โครงสร้างอ่านได้", len(step5)),
        ("สารไม่ซ้ำ (InChIKey)", len(compounds)),
    ])
    stats = {"text_flagged": text_flagged, "variant_count": variant_count}
    return compounds, funnel, stats


def collapse_duplicates(
    records: Sequence[Mapping[str, Any]], config: Mapping[str, Any]
) -> list[dict]:
    """
    ยุบค่าซ้ำสองชั้น: มัธยฐานภายใน assay เดียวกัน แล้วมัธยฐานข้าม assay

    ทำไมต้องสองชั้น ไม่ใช่เฉลี่ยรวดเดียว
    ------------------------------------------------------------------
    ถ้า assay หนึ่งรายงานค่าไว้ 10 ครั้ง อีก assay รายงานครั้งเดียว
    การเฉลี่ยรวดเดียวจะให้น้ำหนัก assay แรกมากกว่า 10 เท่าโดยไม่มีเหตุผล
    การยุบภายใน assay ก่อนทำให้แต่ละ assay มีน้ำหนักเท่ากัน

    pIC50_spread = ผลต่างระหว่าง assay ที่สูงสุดกับต่ำสุด
    ถ้ากว้างเกิน 1 log unit แปลว่าข้อมูลจากคนละแหล่งขัดกันเอง ต้องระวัง
    (อ้างอิง Kalliokoski 2013, Landrum & Riniker 2024)
    """
    by_assay: dict[tuple[str, str], list[float]] = {}
    info: dict[str, dict] = {}
    for r in records:
        key = (r["inchikey"], r["assay_chembl_id"] or "")
        by_assay.setdefault(key, []).append(r["pIC50"])
        info.setdefault(r["inchikey"], {
            "inchikey": r["inchikey"],
            "molecule_chembl_id": r["molecule_chembl_id"],
            "canonical_smiles": r["canonical_smiles"],
            "murcko_scaffold": r["murcko_scaffold"],
            "text_flag": False,
            "assays": set(),
            "n_records": 0,
        })
        info[r["inchikey"]]["assays"].add(r["assay_chembl_id"])
        info[r["inchikey"]]["n_records"] += 1
        info[r["inchikey"]]["text_flag"] |= bool(r["text_flag"])

    per_assay: dict[str, list[float]] = {}
    for (key, _assay), values in by_assay.items():
        per_assay.setdefault(key, []).append(statistics.median(values))

    out: list[dict] = []
    for key, medians in per_assay.items():
        meta = info[key]
        out.append({
            "inchikey": key,
            "molecule_chembl_id": meta["molecule_chembl_id"],
            "canonical_smiles": meta["canonical_smiles"],
            "murcko_scaffold": meta["murcko_scaffold"],
            "pIC50": statistics.median(medians),
            "pIC50_min": min(medians),
            "pIC50_max": max(medians),
            "pIC50_spread": max(medians) - min(medians),
            "n_assays": len(medians),
            "n_records": meta["n_records"],
            "text_flag": meta["text_flag"],
        })
    out.sort(key=lambda r: r["inchikey"])
    return out


# ===========================================================================
# การแบ่งชุดและสุ่มแบบแบ่งชั้น
# ===========================================================================

def scaffold_split(
    compounds: Sequence[Mapping[str, Any]],
    train_fraction: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    """
    แบ่ง calibration / held-out test ด้วย Bemis-Murcko scaffold

    ทำไมต้องแบ่งด้วย scaffold ไม่ใช่สุ่มรายโมเลกุล
    ------------------------------------------------------------------
    โมเลกุลที่มี scaffold เดียวกันคล้ายกันมาก ถ้าสุ่มรายตัว โมเลกุลพี่น้อง
    จะกระจายอยู่ทั้งสองชุด ทำให้ชุดทดสอบ "เหมือนเคยเห็นมาก่อน"
    ค่าที่วัดได้จะดีเกินจริง การแบ่งทั้ง scaffold ไปด้วยกันแก้ปัญหานี้

    เรียง scaffold จากกลุ่มใหญ่ไปเล็กแล้วหยอดลงชุดที่ยังขาด
    เพื่อให้สัดส่วนใกล้เคียงที่ขอ แม้ scaffold จะมีขนาดไม่เท่ากัน
    """
    groups: dict[str, list[int]] = {}
    for i, c in enumerate(compounds):
        groups.setdefault(c.get("murcko_scaffold") or "", []).append(i)

    order = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    n_total = len(compounds)
    n_train_target = int(round(train_fraction * n_total))

    train: list[int] = []
    test: list[int] = []
    for _scaffold, idxs in order:
        if len(train) + len(idxs) <= n_train_target:
            train.extend(idxs)
        else:
            test.extend(idxs)
    return sorted(train), sorted(test)


def stratified_reference_set(
    compounds: Sequence[Mapping[str, Any]],
    target_size: int,
    n_strata: int,
    seed: int,
) -> list[int]:
    """
    สุ่มเลือกชุดอ้างอิงโดยแบ่งชั้นตามช่วง pIC50

    ทำไมต้องแบ่งชั้น ไม่สุ่มตรง ๆ
    ------------------------------------------------------------------
    ชุดนี้ใช้เป็นฐานในการแปลงคะแนน docking เป็น percentile
    ถ้าสุ่มตรง ๆ แล้วบังเอิญได้แต่สารฤทธิ์กลาง ๆ การกระจายของชุดอ้างอิง
    จะแคบกว่าความจริง ทำให้ percentile ที่คำนวณออกมาบิดเบี้ยว
    การแบ่งชั้นรับประกันว่ามีตัวแทนครบทุกช่วงฤทธิ์ตั้งแต่อ่อนถึงแรง
    """
    if target_size >= len(compounds):
        return list(range(len(compounds)))

    ranked = sorted(range(len(compounds)), key=lambda i: compounds[i]["pIC50"])
    per = max(1, len(ranked) // n_strata)
    strata = [ranked[i:i + per] for i in range(0, len(ranked), per)]
    if len(strata) > n_strata:                       # รวมเศษเข้าชั้นสุดท้าย
        strata[n_strata - 1].extend(
            [i for s in strata[n_strata:] for i in s])
        strata = strata[:n_strata]

    rng = random.Random(seed)
    quota = target_size // len(strata)
    picked: list[int] = []
    for s in strata:
        take = min(quota, len(s))
        picked.extend(rng.sample(s, take))

    # เติมให้ครบตามโควตาถ้ายังขาด (เพราะบางชั้นมีน้อยกว่าโควตา)
    remaining = [i for i in ranked if i not in set(picked)]
    rng.shuffle(remaining)
    picked.extend(remaining[:max(0, target_size - len(picked))])
    return sorted(picked)


# ===========================================================================
# การหาสารที่มีข้อมูลทั้งสองเป้าหมาย (ชุดตรวจสมมติฐาน 3.1)
# ===========================================================================

def overlap_sets(
    a: Sequence[Mapping[str, Any]],
    b: Sequence[Mapping[str, Any]],
    max_spread: float,
) -> list[dict]:
    """
    หาสารที่มี IC50 ทั้งสองเป้าหมาย แล้วคำนวณ delta pIC50

    delta นี้คือสิ่งที่ค่า RSPI ต้องสัมพันธ์ด้วยตามสมมติฐาน 3.1
    กรองเฉพาะสารที่ข้อมูลจาก assay ต่าง ๆ ไม่ขัดกันเอง (spread แคบ)
    เพราะถ้าข้อมูลตั้งต้นขัดกันเอง การหาสหสัมพันธ์ก็ไม่มีความหมาย
    """
    idx_a = {r["inchikey"]: r for r in a}
    idx_b = {r["inchikey"]: r for r in b}
    out = []
    for key in sorted(set(idx_a) & set(idx_b)):
        ra, rb = idx_a[key], idx_b[key]
        out.append({
            "inchikey": key,
            "molecule_chembl_id": ra["molecule_chembl_id"],
            "canonical_smiles": ra["canonical_smiles"],
            "murcko_scaffold": ra["murcko_scaffold"],
            "pIC50_a": ra["pIC50"],
            "pIC50_b": rb["pIC50"],
            "delta_pIC50": ra["pIC50"] - rb["pIC50"],
            "spread_a": ra["pIC50_spread"],
            "spread_b": rb["pIC50_spread"],
            "strict": (ra["pIC50_spread"] < max_spread
                       and rb["pIC50_spread"] < max_spread),
        })
    out.sort(key=lambda r: -r["delta_pIC50"])
    return out


def describe_overlap(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """สรุปชุดตรวจสมมติฐาน 3.1 — ต้องดูทั้งจำนวนและการกระจาย"""
    strict = [r for r in rows if r["strict"]]
    deltas = [r["delta_pIC50"] for r in strict]
    return {
        "n_total": len(rows),
        "n_strict": len(strict),
        "n_scaffolds_strict": len({r["murcko_scaffold"] for r in strict}),
        "delta_min": min(deltas) if deltas else None,
        "delta_max": max(deltas) if deltas else None,
        "delta_sd": statistics.stdev(deltas) if len(deltas) > 1 else None,
    }


# ===========================================================================
# การเขียนไฟล์ผลลัพธ์
# ===========================================================================

def write_csv(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    """เขียน CSV ด้วย utf-8-sig เพื่อให้ Excel บน Windows อ่านภาษาไทยออก"""
    import csv
    import io as _io

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return path
    with _io.open(path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return path


def process_target(
    client: ChemblClient,
    gene: str,
    meta: Mapping[str, Any],
    config: Mapping[str, Any],
    out_dir: Path,
) -> TargetData:
    """ดึงและคัดกรองข้อมูลของเป้าหมายหนึ่งตัวจนจบ"""
    ccfg = config["chembl"]
    print("[{} / {}] accession {}".format(gene, meta["label"], meta["accession"]))

    target_ids = client.resolve_targets(meta["accession"])
    if not target_ids:
        print("    หา target ไม่เจอ — ข้าม\n")
        return TargetData(gene=gene, label=meta["label"],
                          accession=meta["accession"], target_chembl_ids=[])
    print("    target_chembl_id: {}".format(", ".join(target_ids)))

    activities: list[dict] = []
    for tid in target_ids:
        for std_type in ccfg["standard_types"]:
            activities += client.fetch_activities(
                tid, std_type, ccfg["assay_type"],
                cache_tag="{}_{}_{}".format(gene, tid, std_type))

    assay_ids = [a["assay_chembl_id"] for a in activities if a.get("assay_chembl_id")]
    assays = client.fetch_assays(assay_ids, cache_tag=gene)

    compounds, funnel, stats = clean_activities(activities, assays, config, gene)
    print(funnel.summary_text())
    print("    วิธีเดิมจะติดธง mutant {:,} รายการ / วิธีใหม่พบ variant จริง {:,} รายการ"
          .format(stats["text_flagged"], stats["variant_count"]))
    print("    => สารไม่ซ้ำ {:,} ตัว | scaffold {:,} แบบ\n".format(
        len(compounds), len({c["murcko_scaffold"] for c in compounds})))

    write_csv(out_dir / "{}_ic50.csv".format(gene), compounds)
    funnel.write_csv(out_dir / "funnel_{}.csv".format(gene))

    td = TargetData(gene=gene, label=meta["label"], accession=meta["accession"],
                    target_chembl_ids=target_ids, compounds=compounds, funnel=funnel,
                    text_flag_count=stats["text_flagged"],
                    variant_count=stats["variant_count"])
    return td


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="ตอนที่ 4: ดึงและคัดกรอง IC50 จาก ChEMBL (6 ชั้น)")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--outdir", default="data/processed/chembl")
    ap.add_argument("--targets", nargs="*",
                    help="ระบุเฉพาะบางเป้าหมาย เช่น RAF1 KDR (ค่าเริ่มต้นคือทั้งหมด)")
    args = ap.parse_args(argv)

    config = load_config(args.config)
    ccfg = config["chembl"]
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    client = ChemblClient(
        base_url=ccfg["base_url"],
        cache_dir=Path(ccfg["cache_dir"]),
        page_size=int(ccfg["page_size"]),
        max_retries=int(ccfg["max_retries"]),
        retry_base_seconds=float(ccfg["retry_base_seconds"]),
        retry_max_seconds=float(ccfg["retry_max_seconds"]),
    )

    print("=" * 62)
    print("ตอนที่ 4 — ดึงและคัดกรองข้อมูล IC50 จาก ChEMBL")
    print("=" * 62)
    print("ถ้า ChEMBL ล่ม โปรแกรมจะลองซ้ำและ cache ทุกหน้าที่ได้ไว้")
    print("รันใหม่เมื่อไหร่ก็ไปต่อจากจุดที่ค้าง ไม่ต้องเริ่มใหม่\n")

    wanted = args.targets or list(ccfg["targets"])
    results: dict[str, TargetData] = {}
    for gene in wanted:
        meta = ccfg["targets"][gene]
        results[gene] = process_target(client, gene, meta, config, out_dir)

    provenance: dict[str, Any] = {
        "accessed": date.today().isoformat(),
        "base_url": ccfg["base_url"],
        "standard_types": ccfg["standard_types"],
        "assay_type": ccfg["assay_type"],
        "min_confidence_score": ccfg["min_confidence_score"],
        "wild_type_method": "variant_sequence ของ ChEMBL (ไม่ใช่การค้นคำในข้อความ)",
        "targets": {},
    }

    for gene, td in results.items():
        if not td.compounds:
            continue
        train, test = scaffold_split(
            td.compounds, float(ccfg["scaffold_split"]),
            seed=int(ccfg["reference_set"]["random_seed"]))
        rcfg = ccfg["reference_set"]
        ref_idx = stratified_reference_set(
            [td.compounds[i] for i in train],
            int(rcfg["target_size"]), int(rcfg["n_strata"]),
            int(rcfg["random_seed"]))
        reference = [td.compounds[train[i]] for i in ref_idx]

        write_csv(out_dir / "{}_reference_set.csv".format(gene), reference)
        write_csv(out_dir / "{}_heldout.csv".format(gene),
                  [td.compounds[i] for i in test])

        provenance["targets"][gene] = {
            "label": td.label,
            "accession": td.accession,
            "target_chembl_ids": td.target_chembl_ids,
            "n_compounds": td.n_compounds,
            "n_scaffolds": td.n_scaffolds,
            "n_calibration": len(train),
            "n_heldout": len(test),
            "n_reference_set": len(reference),
            "legacy_text_flag_count": td.text_flag_count,
            "variant_assays_removed": td.variant_count,
        }
        print("{}: calibration {:,} | held-out {:,} | ชุดอ้างอิง {:,}".format(
            gene, len(train), len(test), len(reference)))

    # ---- ชุดตรวจสมมติฐาน 3.1 ----
    if "RAF1" in results and "KDR" in results and results["RAF1"].compounds:
        rows = overlap_sets(results["RAF1"].compounds, results["KDR"].compounds,
                            float(ccfg["max_assay_spread_log"]))
        write_csv(out_dir / "overlap_craf_vegfr2.csv", rows)
        summary = describe_overlap(rows)
        provenance["overlap_craf_vegfr2"] = summary

        print()
        print("=" * 62)
        print("ชุดตรวจสมมติฐาน 3.1 (RSPI ต้องสัมพันธ์กับผลต่าง pIC50 จริง)")
        print("=" * 62)
        print("  สารที่มี IC50 ทั้งสองเป้าหมาย : {:,}".format(summary["n_total"]))
        print("  หลังกรองเข้ม (spread < {} log) : {:,}".format(
            ccfg["max_assay_spread_log"], summary["n_strict"]))
        print("  scaffold ไม่ซ้ำในชุดเข้ม       : {:,}".format(
            summary["n_scaffolds_strict"]))
        if summary["delta_sd"] is not None:
            print("  ช่วง delta pIC50               : {:.2f} ถึง {:.2f}".format(
                summary["delta_min"], summary["delta_max"]))
            print("  SD ของ delta pIC50             : {:.2f}".format(summary["delta_sd"]))
            print()
            print("  หมายเหตุ: ต้องดูทั้งจำนวนและการกระจาย ถ้า SD เล็กมาก")
            print("  แปลว่าสารเหล่านี้ไม่ต่างกันเรื่องความเลือกจำเพาะ")
            print("  Spearman จะไม่มีอะไรให้จับ แม้ n จะเยอะก็ตาม")

    (out_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nไฟล์ทั้งหมดอยู่ใน {}/".format(out_dir))
    print("provenance.json เก็บวันที่ดึงและเกณฑ์ทั้งหมดไว้สำหรับรายงาน")
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
