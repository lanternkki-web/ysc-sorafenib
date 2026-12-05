# -*- coding: utf-8 -*-
"""
dock.py — เตรียมลิแกนด์และเรียก AutoDock Vina

สองหน้าที่
---------------------------------------------------------------------------
  1. SMILES -> โครงสร้าง 3 มิติ -> ไฟล์ PDBQT ที่ vina อ่านได้
  2. เรียก vina แล้วอ่านคะแนนกลับมา

ทำไมเรียก vina ผ่าน subprocess ไม่ใช้ Python bindings
---------------------------------------------------------------------------
Vina มี Python bindings อยู่ แต่คอมไพล์บน Windows ยากมากและไม่รองรับอย่างเป็นทางการ
การเรียกไฟล์ vina.exe ผ่าน subprocess ทำงานได้เหมือนกันทุกประการ ติดตั้งง่ายกว่ามาก
และยังได้ประโยชน์เพิ่มคือแยก process กัน ถ้า vina พังจะไม่ลากโปรแกรมเราพังไปด้วย

ทำไมอ่านคะแนนจากไฟล์ out.pdbqt ไม่ใช่จาก stdout
---------------------------------------------------------------------------
ข้อความที่ vina พิมพ์ออก stdout มีไว้ให้คนอ่าน รูปแบบเปลี่ยนได้ระหว่างเวอร์ชัน
และอาจมีคำเตือนปนมาจนตำแหน่งตัวเลขเลื่อน

ส่วนไฟล์ผลลัพธ์ out.pdbqt มีบรรทัด "REMARK VINA RESULT:" ที่เป็นรูปแบบตายตัว
เพราะเป็นส่วนหนึ่งของไฟล์ที่โปรแกรมอื่นต้องอ่านต่อ การอ่านจากไฟล์จึงเชื่อถือได้กว่า
และยังได้ท่าการจับทุกท่าพร้อมคะแนน ไม่ใช่แค่ท่าที่ดีที่สุด

นอกจากนี้ ถ้า vina จบแบบผิดพลาดกลางคัน ไฟล์ผลลัพธ์จะไม่สมบูรณ์หรือไม่มีเลย
ซึ่งเป็นสัญญาณที่ชัดเจนกว่าการเดาจากข้อความ stdout
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

from .procmetrics import ProcResult, run_with_metrics

RDLogger.DisableLog("rdApp.*")


class LigandPrepError(ValueError):
    """เตรียมลิแกนด์ไม่สำเร็จ พร้อมเหตุผลที่อ่านเข้าใจได้"""


class VinaError(RuntimeError):
    """vina ทำงานไม่สำเร็จ"""


class MachineSuspended(VinaError):
    """
    งานถูกฆ่าเพราะเครื่องหลับระหว่างรัน ไม่ใช่เพราะ vina ช้าจริง

    แยกออกมาเป็นคนละชนิด เพื่อให้ worker เอางานกลับเข้าคิวได้
    โดยไม่นับเป็นการลองหนึ่งครั้ง
    """


#: เกินเพดานกี่เท่าจึงถือว่าเครื่องหลับ ไม่ใช่เครื่องช้า
SUSPEND_FACTOR = 4.0


def describe_timeout(wall_seconds: float, timeout: float) -> None:
    """
    โยนข้อผิดพลาดที่ถูกชนิดสำหรับงานที่เกินเพดานเวลา

    🔴 เคสจริง 4 ธ.ค. 2569 — เครื่องหลับทำให้งานดี ๆ ถูกตีตราว่าล้มเหลว
    ------------------------------------------------------------------
        งาน 12335 ล้มเหลว: vina ใช้เวลาเกินกำหนด (62344 วินาที)
        งาน 12335 ล้มเหลว: vina ใช้เวลาเกินกำหนด (12146 วินาที)
        งาน 12335 -8.79 kcal/mol  (393.7 วินาที CPU)

    เพดานตั้งไว้ 900 วินาที แต่รายงานว่าใช้ไป 62,344 วินาที คือ 17 ชั่วโมง
    เป็นไปไม่ได้ที่ vina จะรันเกินเพดานไป 69 เท่า

    สาเหตุคือโน้ตบุ๊กหลับระหว่างรัน เวลาที่นับเป็นเวลานาฬิกาจึงรวมเวลาที่
    เครื่องหลับเข้าไปด้วย พองานถูกปลุกขึ้นมาก็ถูกฆ่าทิ้งทันที ทั้งที่ CPU
    แทบไม่ได้ทำงานเลย หลักฐานคือครั้งที่สามงานเดียวกันเสร็จใน 393.7 วินาที

    อันตรายคือระบบนับเป็นการลองหนึ่งครั้ง ถ้าเครื่องหลับสามคืนติดกัน
    งานที่ไม่มีปัญหาอะไรเลยจะถูกตีตราว่าล้มเหลวถาวร

    เกณฑ์ตั้งไว้ที่ {} เท่าของเพดาน เพราะเครื่องช้ากว่าปกติสองสามเท่า
    ยังอธิบายได้ แต่เกินสี่เท่าอธิบายด้วยความช้าไม่ได้แล้ว
    """.format(SUSPEND_FACTOR)
    if timeout and wall_seconds > float(timeout) * SUSPEND_FACTOR:
        raise MachineSuspended(
            "งานถูกหยุดเพราะเครื่องหลับระหว่างรัน ไม่ใช่เพราะ vina ช้า\n"
            "  เพดานเวลา {:.0f} วินาที แต่เวลานาฬิกาที่ผ่านไป {:.0f} วินาที\n"
            "  จะเอางานกลับเข้าคิวโดยไม่นับเป็นการลองหนึ่งครั้ง"
            .format(float(timeout), wall_seconds))
    raise VinaError(
        "vina ใช้เวลาเกินกำหนด ({:.0f} วินาที) — ถูกหยุดการทำงาน\n"
        "อาจเกิดจาก box ใหญ่เกินไปหรือโมเลกุลมีพันธะหมุนได้มากผิดปกติ"
        .format(wall_seconds))


# ===========================================================================
# การเตรียมลิแกนด์
# ===========================================================================

def smiles_to_pdbqt(
    smiles: str,
    config: Mapping[str, Any],
    seed: int | None = None,
) -> str:
    """
    SMILES -> PDBQT (คืนเป็นข้อความ)

    ขั้นตอน
      1. เติมไฮโดรเจน — จำเป็นเพราะ SMILES ไม่ได้เขียน H ไว้ แต่การวางตัว
         ในสามมิติต้องรู้ตำแหน่ง H
      2. สร้างพิกัด 3 มิติด้วย ETKDGv3 โดย **ตรึง seed**
         ถ้าไม่ตรึง จะได้โครงสร้างตั้งต้นคนละแบบทุกครั้ง -> vina ได้คะแนนต่างกัน
         -> ทำซ้ำไม่ได้ ซึ่งผิดหลักการข้อแรกของโครงงาน
      3. ปรับพลังงานด้วย MMFF ให้โครงสร้างสมเหตุสมผลทางเคมี
      4. ให้ Meeko กำหนดชนิดอะตอม ประจุ และพันธะที่หมุนได้ แล้วเขียนเป็น PDBQT

    หมายเหตุเรื่องพันธะหมุนได้: vina จะหมุนพันธะเหล่านี้เองระหว่างค้นหาท่าการจับ
    โครงสร้าง 3 มิติที่เราสร้างจึงเป็นแค่จุดตั้งต้น ไม่ใช่คำตอบสุดท้าย
    """
    from meeko import MoleculePreparation, PDBQTWriterLegacy

    cfg = config["ligand_prep"]
    seed = int(cfg["embed_seed"] if seed is None else seed)

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise LigandPrepError("อ่าน SMILES ไม่ได้: {!r}".format(smiles))

    mol = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    cid = AllChem.EmbedMolecule(mol, params)
    if cid != 0:
        # โมเลกุลที่มีวงซับซ้อนอาจล้มเหลวครั้งแรก ลองใหม่ด้วย seed อื่น
        # แต่ยังคงกำหนดแน่นอน (seed + 1, seed + 2, ...) เพื่อให้ทำซ้ำได้
        for extra in range(1, int(cfg["max_embed_attempts"])):
            params.randomSeed = seed + extra
            cid = AllChem.EmbedMolecule(mol, params)
            if cid == 0:
                break
        else:
            raise LigandPrepError(
                "สร้างโครงสร้าง 3 มิติไม่สำเร็จหลังลอง {} ครั้ง: {!r}".format(
                    cfg["max_embed_attempts"], smiles))

    AllChem.MMFFOptimizeMolecule(mol, maxIters=int(cfg["optimize_maxiters"]))

    try:
        setups = MoleculePreparation().prepare(mol)
    except Exception as exc:
        raise LigandPrepError("Meeko เตรียมโมเลกุลไม่สำเร็จ: {}".format(exc)) from exc
    if not setups:
        raise LigandPrepError("Meeko ไม่คืนผลลัพธ์สำหรับ {!r}".format(smiles))

    pdbqt, ok, err = PDBQTWriterLegacy.write_string(setups[0])
    if not ok:
        raise LigandPrepError("เขียน PDBQT ไม่สำเร็จ: {}".format(err))
    return pdbqt


def write_ligand_pdbqt(
    smiles: str,
    path: str | Path,
    config: Mapping[str, Any],
    seed: int | None = None,
) -> Path:
    """เตรียมลิแกนด์แล้วเขียนลงไฟล์ ข้ามถ้ามีไฟล์อยู่แล้ว (รันซ้ำได้)"""
    path = Path(path)
    if path.exists() and path.stat().st_size > 0:
        return path
    text = smiles_to_pdbqt(smiles, config, seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with io.open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return path


# ===========================================================================
# การอ่านผลลัพธ์ของ vina
# ===========================================================================

@dataclass
class DockingMode:
    """ท่าการจับหนึ่งท่าที่ vina หาได้"""
    rank: int
    affinity: float      # kcal/mol — ยิ่งติดลบมากยิ่งจับแน่น
    rmsd_lb: float
    rmsd_ub: float


_VINA_RESULT = re.compile(
    r"^REMARK\s+VINA\s+RESULT:\s*"
    r"(-?\d+\.?\d*)\s+(-?\d+\.?\d*)\s+(-?\d+\.?\d*)",
    re.IGNORECASE,
)


def parse_vina_pdbqt(text: str) -> list[DockingMode]:
    """
    อ่านคะแนนทุกท่าจากเนื้อหาไฟล์ out.pdbqt

    บรรทัดที่สนใจมีรูปแบบ:
        REMARK VINA RESULT:    -11.384      0.000      0.000
    สามตัวเลขคือ affinity (kcal/mol), RMSD ขอบล่าง, RMSD ขอบบน

    RMSD วัดจากท่าที่ดีที่สุด ท่าแรกจึงเป็น 0.000 เสมอ
    """
    modes: list[DockingMode] = []
    for line in text.splitlines():
        m = _VINA_RESULT.match(line.strip())
        if m:
            modes.append(DockingMode(
                rank=len(modes) + 1,
                affinity=float(m.group(1)),
                rmsd_lb=float(m.group(2)),
                rmsd_ub=float(m.group(3)),
            ))
    return modes


def read_vina_output(path: str | Path) -> list[DockingMode]:
    """อ่านไฟล์ผลลัพธ์ โยน VinaError ถ้าไฟล์หายหรือไม่มีคะแนนอยู่เลย"""
    path = Path(path)
    if not path.exists():
        raise VinaError("ไม่พบไฟล์ผลลัพธ์ของ vina: {}".format(path))
    text = path.read_text(encoding="utf-8", errors="replace")
    modes = parse_vina_pdbqt(text)
    if not modes:
        raise VinaError(
            "ไฟล์ {} ไม่มีบรรทัด REMARK VINA RESULT — "
            "vina อาจจบกลางคันหรือไม่พบท่าการจับเลย".format(path))
    return modes


# ===========================================================================
# การเรียก vina
# ===========================================================================

def build_vina_command(
    vina_exe: str | Path,
    receptor_pdbqt: str | Path,
    ligand_pdbqt: str | Path,
    out_pdbqt: str | Path,
    center: Sequence[float],
    size: Sequence[float],
    exhaustiveness: int,
    num_modes: int,
    energy_range: float,
    seed: int,
    cpu: int,
) -> list[str]:
    """
    ประกอบคำสั่งเรียก vina

    แยกออกมาเป็นฟังก์ชันเพื่อให้เทสต์ตรวจได้ว่าส่งพารามิเตอร์ครบและถูกต้อง
    โดยไม่ต้องรัน vina จริง ซึ่งสำคัญเพราะ vina ไม่มีบนเครื่องที่พัฒนาโค้ด

    🔴 --cpu ต้องเป็น 1 เสมอ เพราะเราขนานที่ระดับงาน
    ถ้ามากกว่า 1 เธรดภายใน vina จะแย่งกันทำงาน ทำให้ลำดับการสุ่มเปลี่ยน
    ผลลัพธ์จึงไม่เท่ากันทุกครั้งแม้ seed เดียวกัน -> ทดสอบ cross-machine ไม่ผ่าน
    """
    if cpu != 1:
        raise ValueError(
            "cpu ต้องเป็น 1 เท่านั้น (ได้ {}) — ถ้ามากกว่านี้ผลจะไม่ทำซ้ำได้ "
            "เพราะเธรดภายใน vina แย่งกันทำงานทำให้ลำดับการสุ่มเปลี่ยน".format(cpu))
    if len(center) != 3 or len(size) != 3:
        raise ValueError("center และ size ต้องมี 3 ค่า (x, y, z)")

    return [
        str(vina_exe),
        "--receptor", str(receptor_pdbqt),
        "--ligand", str(ligand_pdbqt),
        "--out", str(out_pdbqt),
        "--center_x", "{:.3f}".format(float(center[0])),
        "--center_y", "{:.3f}".format(float(center[1])),
        "--center_z", "{:.3f}".format(float(center[2])),
        "--size_x", "{:.3f}".format(float(size[0])),
        "--size_y", "{:.3f}".format(float(size[1])),
        "--size_z", "{:.3f}".format(float(size[2])),
        "--exhaustiveness", str(int(exhaustiveness)),
        "--num_modes", str(int(num_modes)),
        "--energy_range", str(float(energy_range)),
        "--seed", str(int(seed)),
        "--cpu", "1",
    ]


@dataclass
class DockingResult:
    """ผลการ dock หนึ่งครั้ง"""
    modes: list[DockingMode] = field(default_factory=list)
    wall_seconds: float = 0.0
    cpu_seconds: float = 0.0
    out_path: Path | None = None
    stdout: str = ""
    stderr: str = ""
    returncode: int = 0

    @property
    def best_affinity(self) -> float:
        if not self.modes:
            raise VinaError("ไม่มีท่าการจับให้เลือก")
        return min(m.affinity for m in self.modes)

    @property
    def affinities(self) -> list[float]:
        return [m.affinity for m in self.modes]


def run_vina(
    cmd: Sequence[str],
    out_pdbqt: str | Path,
    cpu_sample_interval: float = 0.2,
    timeout: float | None = None,
    on_sample=None,
) -> DockingResult:
    """
    รัน vina แล้วอ่านผลกลับมา พร้อมวัดเวลาที่ใช้

    on_sample ถูกเรียกเป็นระยะระหว่างรัน ใช้เป็นจังหวะส่ง heartbeat
    ไปบอกฐานข้อมูลว่า worker ยังมีชีวิตอยู่
    """
    res: ProcResult = run_with_metrics(
        cmd, cpu_sample_interval=cpu_sample_interval,
        timeout=timeout, on_sample=on_sample)

    if res.timed_out:
        describe_timeout(res.wall_seconds, timeout)
    if res.returncode != 0:
        raise VinaError(
            "vina จบด้วยรหัสข้อผิดพลาด {}\n  stderr: {}".format(
                res.returncode, res.stderr.strip()[:400]))

    modes = read_vina_output(out_pdbqt)
    return DockingResult(
        modes=modes,
        wall_seconds=res.wall_seconds,
        cpu_seconds=res.cpu_seconds,
        out_path=Path(out_pdbqt),
        stdout=res.stdout,
        stderr=res.stderr,
        returncode=res.returncode,
    )


def dock_structure(
    smiles: str,
    receptor: Mapping[str, Any],
    config: Mapping[str, Any],
    ligand_pdbqt: str | Path,
    out_pdbqt: str | Path,
    seed: int | None = None,
    on_sample=None,
) -> DockingResult:
    """
    เตรียมลิแกนด์แล้ว dock หนึ่งครั้ง — รวมทุกขั้นไว้ในฟังก์ชันเดียว

    receptor คือ dict จาก config หมวด receptors ซึ่งมี pdbqt, center, size
    """
    dcfg = config["docking"]
    if receptor.get("center") is None or receptor.get("size") is None:
        raise ValueError(
            "receptor '{}' ยังไม่ได้คำนวณ docking box — "
            "รัน make_box.py ก่อน".format(receptor.get("description", "?")))

    write_ligand_pdbqt(smiles, ligand_pdbqt, config, seed=seed)

    cmd = build_vina_command(
        vina_exe=dcfg["vina_exe"],
        receptor_pdbqt=receptor["pdbqt"],
        ligand_pdbqt=ligand_pdbqt,
        out_pdbqt=out_pdbqt,
        center=receptor["center"],
        size=receptor["size"],
        exhaustiveness=dcfg["exhaustiveness"],
        num_modes=dcfg["num_modes"],
        energy_range=dcfg["energy_range"],
        seed=int(dcfg["seed"] if seed is None else seed),
        cpu=int(dcfg["cpu_per_job"]),
    )
    Path(out_pdbqt).parent.mkdir(parents=True, exist_ok=True)
    return run_vina(cmd, out_pdbqt,
                    timeout=float(dcfg.get("timeout_s", 900)),
                    on_sample=on_sample)
