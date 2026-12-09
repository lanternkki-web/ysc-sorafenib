# -*- coding: utf-8 -*-
"""
admet.py — ข้อเสนอ 6.1 ข้อ 5 : SwissADME และ ProTox เป็น "ธงเตือน"

สิ่งที่ไฟล์นี้ทำ
---------------------------------------------------------------------------
ส่ง SMILES ไปให้เว็บเซอร์วิสสองตัวคำนวณ แล้วนำผลกลับมารวมกับตารางอันดับ

    SwissADME   การดูดซึม ตัวขนส่ง P-gp การยับยั้ง CYP ความเป็นยา
    ProTox 3.0  LD50 ที่ทำนายได้ ระดับความเป็นพิษ I–VI และพิษต่ออวัยวะ

🔴 ค่าเหล่านี้ "ไม่ใช่เกณฑ์คัดออก" — ข้อเสนอระบุไว้เองว่าใช้เป็นธงเตือน
---------------------------------------------------------------------------
ถ้าเอามาตัดโมเลกุลทิ้งตอนนี้ จะเป็นการเปลี่ยนเกณฑ์หลังเห็นผลแล้ว
อันดับ 177 ตัวที่รายงานไว้จึงไม่เปลี่ยนเพราะไฟล์นี้ ไม่ว่าผลจะออกมาอย่างไร

และที่สำคัญกว่านั้น: ทุกธงต้อง **เทียบกับซอราเฟนิบเอง** ก่อนจะตีความ
ซอราเฟนิบเป็นยาที่ใช้รักษาคนจริง ถ้ามันติดธงเดียวกัน ธงนั้นก็ไม่ใช่
หลักฐานว่าอนุพันธ์ของเราแย่ — เป็นลักษณะของสารตระกูลนี้ทั้งตระกูล
(เหตุผลเดียวกับที่ filters.py ยอมให้ผิด Lipinski ได้ 1 ข้อ)

🔴 สองเรื่องที่เบี่ยงจากข้อเสนอ และต้องเขียนในรายงาน
---------------------------------------------------------------------------
1. ข้อเสนอเขียนว่า **ProTox-II** แต่ ณ วันที่รัน ทุก URL ของ ProTox-II
   (tox.charite.de/protox_II, tox-new.charite.de/protox_II) เปลี่ยนเส้นทาง
   ไปที่ **ProTox 3.0** แล้ว ProTox-II ไม่มีให้ใช้อีก จึงใช้ 3.0
   ซึ่งเป็นบริการเดียวกันของกลุ่มเดิมที่ Charité แต่คนละรุ่น

2. SwissADME รับได้ทีละ 200 โมเลกุล จึงส่งทุกตัวที่ผ่านการคัดกรองได้ครบ
   แต่ ProTox 3.0 รับทีละ **หนึ่งตัว** เท่านั้น (ไม่มีช่องอัปโหลด SDF)
   การส่ง 3,322 ตัวคือ 6,644 คำขอไปยังเซิร์ฟเวอร์ของมหาวิทยาลัยที่ให้ใช้ฟรี
   จึงส่งเฉพาะกลุ่มที่เข้าเงื่อนไขคัดกรอง (177 ตัว) บวกสารอ้างอิง
   **ต้องรายงานว่า ProTox ครอบคลุมเฉพาะกลุ่มนี้ ไม่ใช่ทั้งคลัง**

กติกาการใช้ที่เว็บกำหนดเอง และไฟล์นี้ทำตาม
---------------------------------------------------------------------------
SwissADME FAQ เขียนไว้ว่า "Do NOT exceed 200 entries per list", "Do NOT
launch several calculations at the same time, please wait for the whole
calculation to be terminated before running the next batch" และยอมให้รวมกัน
ไม่เกิน 10,000 โมเลกุล ไฟล์นี้จึงส่งทีละชุด รอให้เสร็จ แล้วหน่วงก่อนชุดถัดไป
และเก็บผลดิบของทุกชุดลงดิสก์ เพื่อว่าถ้ารันซ้ำจะไม่ส่งชุดที่ได้ผลแล้วอีก

ใช้งาน
---------------------------------------------------------------------------
    python -m src.cli admet --paste-files    # สร้างไฟล์ให้วางในเว็บด้วยมือ
    python -m src.cli admet --swissadme      # ส่งอัตโนมัติ (หยุดแล้วต่อได้)
    python -m src.cli admet --protox         # ส่งอัตโนมัติ (หยุดแล้วต่อได้)
    python -m src.cli admet --report         # รวมผล + ตารางธงเตือน
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import time
import http.client
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .errors import SetupError

# ===========================================================================
# ส่วนที่ 1 : ค่าคงที่ของเว็บเซอร์วิส
# ===========================================================================

SWISSADME_URL = "https://www.swissadme.ch/index.php"
SWISSADME_RESULT = "https://www.swissadme.ch/results/{}/swissadme.csv"

PROTOX_BASE = "https://tox.charite.de/protox3"
PROTOX_PREDICT = PROTOX_BASE + "/index.php?site=compound_search_similarity"
PROTOX_MODELS = PROTOX_BASE + "/src/run_models.php"

#: SwissADME FAQ: "Do NOT exceed 200 entries per list"
SWISSADME_BATCH = 200

#: SwissADME ปฏิเสธบรรทัดที่ยาวเกินนี้ ("a limt of 200 characters per SMILES")
SWISSADME_MAX_LINE = 200

#: หน่วงระหว่างชุด/ระหว่างโมเลกุล (วินาที) — เว็บทั้งสองให้ใช้ฟรี
#: และ SwissADME ตอบ 403 ถ้ายิงรัว ๆ ค่านี้จึงต้องไม่เล็กเกินไป
SWISSADME_DELAY = 20.0
PROTOX_DELAY = 3.0

#: โมเดลของ ProTox ที่ขอให้คำนวณ — เลือกให้ตรงกับที่ข้อเสนอเขียนว่าจะรายงาน
#: ("toxicological endpoints") ไม่ขอทั้ง 61 ตัว เพราะยิ่งขอยิ่งกินเวลาเครื่องเขา
PROTOX_MODEL_LIST = [
    "dili", "neuro", "nephro", "respi", "cardio",          # พิษต่ออวัยวะ
    "carcino", "immuno", "mutagen", "cyto",                # toxicological endpoints
]

#: ชื่อคอลัมน์ของ SwissADME ที่เอาเข้าตาราง — ไม่เอาทั้ง 50 คอลัมน์
#: เพราะคุณสมบัติพื้นฐาน (MW, TPSA, cLogP) เรามีจาก RDKit อยู่แล้วใน
#: library_filtered.csv และสองแหล่งต้องไม่ปนกันจนไม่รู้ว่าเลขไหนมาจากไหน
SWISSADME_KEEP = [
    "GI absorption",
    "BBB permeant",
    "Pgp substrate",
    "CYP1A2 inhibitor",
    "CYP2C19 inhibitor",
    "CYP2C9 inhibitor",
    "CYP2D6 inhibitor",
    "CYP3A4 inhibitor",
    "Bioavailability Score",
    "Lipinski #violations",
    "Veber #violations",
    "Egan #violations",
    "Leadlikeness #violations",
]

CYP_COLUMNS = [c for c in SWISSADME_KEEP if c.startswith("CYP")]


# ===========================================================================
# ส่วนที่ 2 : ชุดโมเลกุลที่จะส่ง
# ===========================================================================

@dataclass(frozen=True)
class Molecule:
    """โมเลกุลหนึ่งตัวที่จะส่งไปให้เว็บเซอร์วิส"""
    ligand_id: str
    smiles: str
    #: ผ่านเงื่อนไขคัดกรองของข้อเสนอหรือไม่ (ใช้เลือกชุดของ ProTox)
    selected: bool = False
    #: เป็นสารอ้างอิง ไม่ใช่อนุพันธ์ที่เราสร้าง
    reference: bool = False


def read_library(path: Path) -> list[Molecule]:
    """อ่านโมเลกุลที่ผ่าน structural-alert filtering"""
    if not path.exists():
        raise SetupError(
            "ไม่พบ {}\nรัน `python -m src.cli filter` ก่อน".format(path))
    out: list[Molecule] = []
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if str(row.get("passed", "True")).strip().lower() in ("false", "0"):
                continue
            out.append(Molecule(ligand_id=row["ligand_id"].strip(),
                                smiles=row["smiles"].strip()))
    return out


def read_selected(path: Path) -> set[str]:
    """
    id ของโมเลกุลที่เข้าเงื่อนไขคัดกรอง (passes = 1 ในตารางอันดับ)

    ตารางอันดับใช้คอลัมน์ molecule_id ซึ่งเป็นเลขในฐานข้อมูล ไม่ใช่ ligand_id
    จึงจับคู่ด้วย inchikey ที่มีอยู่ทั้งสองไฟล์
    """
    if not path.exists():
        return set()
    keys: set[str] = set()
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if str(row.get("passes", "")).strip() == "1":
                key = (row.get("inchikey") or "").strip()
                if key:
                    keys.add(key)
    return keys


def mark_selected(molecules: Sequence[Molecule],
                  library_path: Path,
                  ranking_path: Path) -> list[Molecule]:
    """ติดธง selected ให้โมเลกุลที่เข้าเงื่อนไขคัดกรอง"""
    wanted = read_selected(ranking_path)
    if not wanted:
        return list(molecules)
    by_id: dict[str, str] = {}
    with open(library_path, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            by_id[row["ligand_id"].strip()] = (row.get("inchikey") or "").strip()
    return [
        Molecule(m.ligand_id, m.smiles,
                 selected=by_id.get(m.ligand_id, "") in wanted,
                 reference=m.reference)
        for m in molecules
    ]


#: ซอราเฟนิบ — สารตั้งต้นของโครงงาน และตัวเทียบของทุกธงเตือน
SORAFENIB_SMILES = "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1"
SORAFENIB_ID = "SORAFENIB"


def sorafenib() -> Molecule:
    """
    สารตั้งต้น — ต้องส่งไปด้วยทุกครั้ง ไม่ใช่ของแถม

    ถ้าไม่มีซอราเฟนิบในชุดเดียวกัน เราจะไม่รู้ว่าธงที่อนุพันธ์ติดนั้น
    เป็นปัญหาของอนุพันธ์ หรือเป็นลักษณะของสารตระกูลนี้อยู่แล้ว
    """
    return Molecule(SORAFENIB_ID, SORAFENIB_SMILES,
                    selected=True, reference=True)


def read_references(paths: Sequence[Path]) -> list[Molecule]:
    """
    สารอ้างอิงเพิ่มเติมจากไฟล์ (ไม่ใส่โดยปริยาย)

    reference_ligands.csv มีสารจาก ChEMBL 1,299 ตัว ซึ่งไม่ใช่สิ่งที่
    ข้อเสนอ 6.1 ข้อ 5 พูดถึง (ข้อนั้นพูดถึงโมเลกุลที่ "เราสร้าง" และ
    ผ่านการคัดกรอง) การส่งทั้งหมดไปด้วยคือเพิ่มภาระเซิร์ฟเวอร์เขาเกือบสองเท่า
    โดยไม่ได้ตอบคำถามอะไรเพิ่ม จึงต้องสั่ง --references เองถ้าอยากได้
    """
    seen: set[str] = set()
    out: list[Molecule] = []
    for path in paths:
        if not path.exists():
            raise SetupError("ไม่พบไฟล์สารอ้างอิง {}".format(path))
        with open(path, encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                lid = (row.get("ligand_id") or "").strip()
                smi = (row.get("smiles") or "").strip()
                if not lid or not smi or lid in seen:
                    continue
                seen.add(lid)
                out.append(Molecule(lid, smi, selected=True, reference=True))
    return out


def batches(molecules: Sequence[Molecule],
            size: int = SWISSADME_BATCH) -> list[list[Molecule]]:
    """แบ่งเป็นชุดละไม่เกิน size ตัว"""
    if size < 1:
        raise ValueError("ขนาดชุดต้องเป็นจำนวนเต็มบวก")
    if size > SWISSADME_BATCH:
        raise SetupError(
            "SwissADME กำหนดไม่เกิน {} ตัวต่อชุด (ขอมา {})".format(
                SWISSADME_BATCH, size))
    return [list(molecules[i:i + size]) for i in range(0, len(molecules), size)]


# ===========================================================================
# ส่วนที่ 3 : SwissADME
# ===========================================================================

def swissadme_body(batch: Sequence[Molecule]) -> str:
    """
    สร้างข้อความที่จะวางในช่อง SMILES ของ SwissADME

    🔴 ต้องคั่นบรรทัดด้วย CRLF ไม่ใช่ LF
    ---------------------------------------------------------------------
    เซิร์ฟเวอร์ตัดบรรทัดด้วย "\\r\\n" เท่านั้น ซึ่งเป็นสิ่งที่เบราว์เซอร์
    ส่งมาจาก <textarea> ตามสเปก HTML ถ้าส่ง "\\n" เซิร์ฟเวอร์จะเห็น
    ทั้งชุดเป็น SMILES เส้นเดียว แล้วตอบว่า "molecules are too large,
    respect a limt of 200 characters per SMILES" โดยไม่คำนวณอะไรเลย
    — ซึ่งเป็นข้อความที่ชวนให้เข้าใจผิดว่าโมเลกุลเราใหญ่เกิน
    """
    lines = []
    for m in batch:
        line = "{} {}".format(m.smiles, m.ligand_id)
        if len(line) > SWISSADME_MAX_LINE:
            raise SetupError(
                "บรรทัดของ {} ยาว {} ตัวอักษร เกินที่ SwissADME รับได้ "
                "({})".format(m.ligand_id, len(line), SWISSADME_MAX_LINE))
        lines.append(line)
    return "\r\n".join(lines)


def swissadme_alert(html: str) -> str:
    """
    ข้อความ alert ที่เซิร์ฟเวอร์ต่อท้ายหน้าเมื่อปฏิเสธคำขอ

    หน้าเว็บมี alert() อยู่ในสคริปต์ปกติหลายอัน (เช่นข้อความของปุ่ม)
    จึงจับเฉพาะอันที่ถูกต่อท้ายหลัง window.scrollBy ซึ่งเป็นอันที่ยิงจริง
    """
    m = re.search(r"scrollBy\(0,1000\)</script>\s*<script>alert\(\"([^\"]*)\"\)",
                  html)
    return m.group(1) if m else ""


def swissadme_result_id(html: str) -> str:
    """เลขโฟลเดอร์ผลลัพธ์ที่ต้องเอาไปต่อเป็น URL ของไฟล์ CSV"""
    m = re.search(r"results/(\d+)/swissadme\.csv", html)
    return m.group(1) if m else ""


def parse_swissadme_csv(text: str) -> list[dict[str, str]]:
    """อ่าน swissadme.csv แล้วเก็บเฉพาะคอลัมน์ที่ใช้"""
    rows = list(csv.DictReader(io.StringIO(text)))
    out: list[dict[str, str]] = []
    for row in rows:
        rec = {"ligand_id": (row.get("Molecule") or "").strip()}
        for col in SWISSADME_KEEP:
            rec[col] = (row.get(col) or "").strip()
        out.append(rec)
    return out


# ===========================================================================
# ส่วนที่ 4 : ProTox 3.0
# ===========================================================================

def protox_molblock(smiles: str) -> str:
    """
    ProTox รับ MOL block ไม่ใช่ SMILES

    ช่อง SMILES บนหน้าเว็บเป็นเพียงทางเข้าไปวาดใน sketcher ตอนกดปุ่ม
    "Start Tox-Prediction" หน้าเว็บจะเขียนโมเลกุลจาก sketcher เป็น MOL block
    แล้วโพสต์ไปที่ปลายทางจริง เราจึงสร้าง MOL block เองด้วย RDKit
    """
    from rdkit import Chem                      # นำเข้าในฟังก์ชันเพื่อให้
    from rdkit.Chem import AllChem              # เทสต์ที่ไม่ต้องใช้ RDKit เร็ว

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise SetupError("RDKit อ่าน SMILES นี้ไม่ได้: {}".format(smiles))
    mol = Chem.AddHs(mol)
    AllChem.Compute2DCoords(mol)
    return Chem.MolToMolBlock(mol)


def parse_protox_page(html: str) -> dict[str, str]:
    """
    ดึง LD50 ระดับความเป็นพิษ และความคล้ายจากหน้าผล

    ค่า "Average similarity" กับ "Prediction accuracy" ต้องเก็บมาด้วย
    เพราะ ProTox ทำนายจากสารที่คล้ายกันในชุดฝึก ถ้าความคล้ายต่ำ
    ตัวเลข LD50 ก็เชื่อถือได้น้อยลง รายงาน LD50 เปล่า ๆ จะทำให้ดูแน่นอน
    กว่าความจริง
    """
    flat = re.sub(r"<[^>]+>", " ", html)
    flat = re.sub(r"&nbsp;?", " ", flat)
    flat = re.sub(r"\s+", " ", flat)

    def grab(label: str, pattern: str) -> str:
        m = re.search(re.escape(label) + r"\s*:?\s*" + pattern, flat)
        return m.group(1).strip() if m else ""

    return {
        "ld50_mg_per_kg": grab("Predicted LD50", r"([0-9]+(?:\.[0-9]+)?)\s*mg/kg"),
        "tox_class": grab("Predicted Toxicity Class", r"([IVX0-9]+)"),
        "similarity_pct": grab("Average similarity", r"([0-9]+(?:\.[0-9]+)?)\s*%"),
        "accuracy_pct": grab("Prediction accuracy", r"([0-9]+(?:\.[0-9]+)?)\s*%"),
    }


def protox_server_id(html: str) -> str:
    """เลขอ้างอิงที่หน้าผลสร้างไว้ ต้องส่งกลับไปตอนขอให้คำนวณโมเดล"""
    m = re.search(r"var\s+server_id\s*=\s*'(\d+)'", html)
    return m.group(1) if m else ""


def parse_protox_models(text: str) -> dict[str, dict[str, str]]:
    """
    อ่าน JSON จาก run_models.php

    รูปแบบ {"dili": {"Prediction": "1.0", "Probability": "0.82"}, ...}
    แปลง Prediction เป็น Active/Inactive ตามที่หน้าเว็บทำ
    """
    try:
        raw = json.loads(text)
    except (ValueError, TypeError):
        return {}
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, dict[str, str]] = {}
    for model, rec in raw.items():
        if not isinstance(rec, Mapping):
            continue
        pred = str(rec.get("Prediction", "")).strip()
        active = pred in ("1", "1.0")
        out[str(model)] = {
            "prediction": "Active" if active else "Inactive",
            "probability": str(rec.get("Probability", "")).strip(),
        }
    return out


# ===========================================================================
# ส่วนที่ 5 : ธงเตือน
# ===========================================================================

#: เกณฑ์ของแต่ละธง ประกาศไว้ที่เดียว เพื่อให้รายงานกับโค้ดตรงกันเสมอ
FLAG_RULES: list[tuple[str, str]] = [
    ("gi_low",        "SwissADME ทำนายการดูดซึมทางเดินอาหารต่ำ"),
    ("pgp_substrate", "เป็น substrate ของ P-gp (ถูกขนออกจากเซลล์)"),
    ("cyp_many",      "ยับยั้ง CYP ตั้งแต่ 3 ตัวขึ้นไป (เสี่ยงตีกับยาอื่น)"),
    ("bioavail_low",  "Bioavailability Score ต่ำกว่า 0.55"),
    ("tox_class_high", "ProTox จัดอยู่ระดับความเป็นพิษ I–III (LD50 ≤ 300 mg/kg)"),
    ("hepatotoxic",   "ProTox ทำนายพิษต่อตับ (ความเชื่อมั่น ≥ 0.7)"),
    ("mutagenic",     "ProTox ทำนายก่อการกลายพันธุ์ (ความเชื่อมั่น ≥ 0.7)"),
    ("carcinogenic",  "ProTox ทำนายก่อมะเร็ง (ความเชื่อมั่น ≥ 0.7)"),
]

FLAG_NAMES = [name for name, _ in FLAG_RULES]

#: ความเชื่อมั่นขั้นต่ำที่จะนับว่าโมเดล ProTox "บอกว่าใช่"
#: หน้าเว็บของ ProTox เองก็ระบายสีเตือนเมื่อความเชื่อมั่นต่ำกว่า 0.7
PROTOX_CONFIDENCE = 0.70

#: ระดับความเป็นพิษที่นับเป็นธง — I–III คือ LD50 ไม่เกิน 300 mg/kg
TOX_CLASS_FLAGGED = {"1", "2", "3", "I", "II", "III"}


def _as_float(text: Any) -> float:
    try:
        return float(str(text).strip())
    except (TypeError, ValueError):
        return float("nan")


def _protox_says_yes(models: Mapping[str, Mapping[str, str]], key: str) -> bool:
    rec = models.get(key) or {}
    if str(rec.get("prediction", "")) != "Active":
        return False
    prob = _as_float(rec.get("probability"))
    return prob == prob and prob >= PROTOX_CONFIDENCE


def risk_flags(swiss: Mapping[str, str] | None,
               protox: Mapping[str, Any] | None) -> dict[str, bool | None]:
    """
    คิดธงเตือนของโมเลกุลหนึ่งตัว

    คืน None (ไม่ใช่ False) สำหรับธงที่ยังไม่มีข้อมูลมาตัดสิน
    เพราะ "ยังไม่ได้ส่งไปคำนวณ" กับ "ส่งไปแล้วไม่ติดธง" ไม่ใช่เรื่องเดียวกัน
    ถ้ายุบสองอย่างนี้เป็น False เหมือนกัน ตัวเลขสรุปจะดูดีเกินจริง
    """
    out: dict[str, bool | None] = {name: None for name in FLAG_NAMES}

    if swiss:
        out["gi_low"] = swiss.get("GI absorption", "").strip().lower() == "low"
        out["pgp_substrate"] = swiss.get("Pgp substrate", "").strip().lower() == "yes"
        inhibited = sum(1 for c in CYP_COLUMNS
                        if swiss.get(c, "").strip().lower() == "yes")
        out["cyp_many"] = inhibited >= 3
        score = _as_float(swiss.get("Bioavailability Score"))
        out["bioavail_low"] = bool(score == score and score < 0.55)

    if protox:
        tox_class = str(protox.get("tox_class", "")).strip()
        if tox_class:
            out["tox_class_high"] = tox_class in TOX_CLASS_FLAGGED
        models = protox.get("models") or {}
        if models:
            out["hepatotoxic"] = _protox_says_yes(models, "dili")
            out["mutagenic"] = _protox_says_yes(models, "mutagen")
            out["carcinogenic"] = _protox_says_yes(models, "carcino")

    return out


def count_flags(flags: Mapping[str, bool | None]) -> int:
    """จำนวนธงที่ติด — ธงที่ยังไม่มีข้อมูลไม่นับว่าติด และไม่นับว่าไม่ติด"""
    return sum(1 for name in FLAG_NAMES if flags.get(name) is True)


# ===========================================================================
# ส่วนที่ 6 : ชั้นเครือข่าย — แยกออกมาเพื่อให้เทสต์ไม่ต้องต่อเน็ต
# ===========================================================================

Fetch = Callable[[str, dict[str, str] | None], str]


#: SwissADME คำนวณชุดละ 200 โมเลกุลแบบ "ค้างสายไว้" ไม่ได้คืนเลขงานให้มารับ
#: ทีหลัง ชุดหนึ่งใช้เวลาหลายสิบนาที ตัวหมดเวลาจึงต้องยาวกว่านั้นมาก
#: 🔴 ถ้าตั้งสั้นเกิน การเชื่อมต่อจะหลุดตอนที่เซิร์ฟเวอร์เขาคำนวณไปแล้วครึ่งทาง
#:    งานที่เขาคำนวณไปจะทิ้งเปล่า แล้วเราก็ต้องส่งไปรบกวนเขาซ้ำตั้งแต่ต้น
HTTP_TIMEOUT = 5400.0


def http_fetch(url: str, data: dict[str, str] | None = None,
               timeout: float = HTTP_TIMEOUT) -> str:
    """
    ขอหน้าเว็บหนึ่งหน้า — ใช้ urllib ของไพทอนเอง ไม่เพิ่มแพ็กเกจใหม่

    ตั้ง User-Agent เป็นชื่อโครงงานกับที่อยู่ repo ตามมารยาทของการเรียก
    เซิร์ฟเวอร์วิชาการ เพื่อให้เจ้าของเซิร์ฟเวอร์รู้ว่าใครเรียกและติดต่อกลับได้
    🔴 ห้ามใส่อีเมลหรือชื่อคนลงไปในนี้ มันถูกส่งออกไปนอกเครื่องทุกคำขอ
    """
    body = urllib.parse.urlencode(data).encode("utf-8") if data else None
    req = urllib.request.Request(
        url, data=body,
        headers={"User-Agent": "ysc-sorafenib/1.0 "
                               "(+https://github.com/lanternkki-web/ysc-sorafenib)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        try:
            raw = resp.read()
        except http.client.IncompleteRead as exc:
            # 🔴 สายหลุดกลางทางหลังเซิร์ฟเวอร์คำนวณเสร็จแล้ว
            # ------------------------------------------------------------
            # หน้าผลของชุดละ 200 ตัวใหญ่กว่า 1.5 MB (ฝังตาราง CSV ทั้งก้อน
            # ไว้ในหน้า) ถ้าสายหลุดตอนโหลดมาได้ 90% การทิ้งทั้งก้อนแล้วส่งใหม่
            # เท่ากับให้เซิร์ฟเวอร์เขาคำนวณ 200 ตัวซ้ำฟรี ๆ
            # เราต้องการจากหน้านี้แค่เลขโฟลเดอร์ผลลัพธ์ ซึ่งมักอยู่ในส่วน
            # ที่โหลดมาได้แล้ว จึงใช้ของที่ได้มาก่อน แล้วให้ตัวเรียกตัดสิน
            # ว่าพอใช้ไหม (ถ้าไม่พอ submit_swissadme_batch จะฟ้องเอง)
            raw = exc.partial
        return raw.decode("utf-8", errors="replace")


def fetch_with_retry(fetch: Fetch, url: str, data: dict[str, str] | None,
                     tries: int = 4, backoff: float = 60.0,
                     sleep: Callable[[float], None] = time.sleep) -> str:
    """
    ลองซ้ำเมื่อเซิร์ฟเวอร์ตอบ 403 หรือ 5xx

    SwissADME ตอบ 403 เมื่อมีการคำนวณค้างอยู่ ซึ่งเป็นการบอกให้เรารอ
    ไม่ใช่การห้ามถาวร — เว็บเขียนไว้เองว่าให้รอชุดก่อนเสร็จก่อนส่งชุดใหม่
    """
    last = ""
    for attempt in range(1, tries + 1):
        try:
            return fetch(url, data)
        except urllib.error.HTTPError as exc:
            last = "HTTP {}".format(exc.code)
            if exc.code not in (403, 429, 500, 502, 503, 504):
                raise
        except urllib.error.URLError as exc:
            last = str(exc.reason)
        except (TimeoutError, OSError, http.client.HTTPException) as exc:
            # การเชื่อมต่อหมดเวลาหรือถูกตัดกลางทาง ไม่ได้ขึ้นเป็น URLError
            # เสมอไป ถ้าไม่จับไว้ งานทั้งก้อนจะตายเพราะชุดเดียวที่ช้า
            # IncompleteRead ก็มาทางนี้ และเป็น HTTPException ไม่ใช่ OSError
            last = "{}: {}".format(type(exc).__name__, exc)
        if attempt < tries:
            sleep(backoff * attempt)
    raise SetupError(
        "เรียก {} ไม่สำเร็จหลังลอง {} ครั้ง (ครั้งสุดท้าย: {})".format(
            url, tries, last))


# ===========================================================================
# ส่วนที่ 7 : การส่งงานจริง — เก็บผลดิบลงดิสก์ทุกชุด
# ===========================================================================

def download_swissadme_csv(result_id: str, expected: int, fetch: Fetch,
                           tries: int = 6,
                           sleep: Callable[[float], None] = time.sleep,
                           pause: float = 60.0) -> list[dict[str, str]]:
    """
    ดาวน์โหลดไฟล์ CSV ของชุดหนึ่ง และโหลดซ้ำถ้าได้แถวไม่ครบ

    🔴 ทำไมต้องโหลดซ้ำ ไม่ใช่สรุปว่าโมเลกุลที่ขาดไปคำนวณไม่สำเร็จ
    ---------------------------------------------------------------------
    ชุดละ 50 ตัวได้กลับมา 33 ตัวครั้งหนึ่ง สาเหตุคือสายหลุดกลางทางตอน
    โหลดไฟล์ ไม่ใช่ SwissADME คำนวณ 17 ตัวนั้นไม่สำเร็จ ถ้าสรุปผิดเป็น
    "คำนวณไม่สำเร็จ" โมเลกุล 17 ตัวนั้นจะถูกบันทึกว่าล้มเหลวถาวร
    แล้วจะไม่มีใครรู้ว่าหายไปเพราะเน็ต ไม่ใช่เพราะเคมี

    ไฟล์นี้เป็นไฟล์นิ่งบนเซิร์ฟเวอร์เขาแล้ว (เขาคำนวณเสร็จไปแล้ว)
    การโหลดซ้ำจึงแทบไม่กินแรงเครื่องเขาเลย ต่างจากการส่งโมเลกุลไปใหม่
    ซึ่งทำให้เขาต้องคำนวณทั้งชุดอีกรอบ

    ทำไมต้องรอนานระหว่างครั้ง (60 วินาที ไม่ใช่ 10)
    ---------------------------------------------------------------------
    ถ้าหน้าผลถูกตัดกลางทาง เราจะได้เลขโฟลเดอร์มาตั้งแต่ตอนที่เซิร์ฟเวอร์
    ยังคำนวณไม่จบ การโหลดไฟล์ทันทีจึงได้ไฟล์ที่เขายังเขียนไม่เสร็จ
    (เคยได้ 6 แถวจาก 50) การรอสั้น ๆ แล้วลองซ้ำไม่ช่วย เพราะเขายังทำไม่เสร็จ
    """
    url = SWISSADME_RESULT.format(result_id)
    best: list[dict[str, str]] = []
    for attempt in range(1, tries + 1):
        rows = parse_swissadme_csv(
            fetch_with_retry(fetch, url, None, sleep=sleep))
        if len(rows) > len(best):
            best = rows
        if len(best) >= expected:
            return best
        if attempt < tries:
            sleep(pause)
    return best


class EmptyResult(SetupError):
    """
    เซิร์ฟเวอร์ตอบกลับ แต่ไฟล์ผลยังว่างแม้รอแล้วหลายรอบ

    แยกชนิดไว้เพราะความหมายต่างกับ SetupError อื่น ๆ: อันนี้คือ
    "รอบนี้เว็บเขาไม่ว่าง" ซึ่งข้ามชุดแล้วไปต่อได้ ไม่ใช่ "เราส่งผิด"
    ซึ่งต้องหยุดทั้งงาน
    """


def submit_swissadme_batch(batch: Sequence[Molecule], fetch: Fetch,
                           sleep: Callable[[float], None] = time.sleep
                           ) -> list[dict[str, str]]:
    """ส่งหนึ่งชุด แล้วคืนแถวที่อ่านได้"""
    html = fetch_with_retry(fetch, SWISSADME_URL,
                            {"smiles": swissadme_body(batch)}, sleep=sleep)
    alert = swissadme_alert(html)
    if alert:
        raise SetupError("SwissADME ปฏิเสธชุดนี้: {}".format(alert))
    result_id = swissadme_result_id(html)
    if not result_id:
        raise SetupError("หาเลขโฟลเดอร์ผลลัพธ์ในหน้าตอบกลับของ SwissADME ไม่พบ")
    rows = download_swissadme_csv(result_id, len(batch), fetch, sleep=sleep)
    if not rows:
        raise EmptyResult(
            "SwissADME ตอบกลับมาแต่ไฟล์ CSV ว่าง (ชุดนี้ {} ตัว)".format(len(batch)))
    return rows


def submit_protox_one(molecule: Molecule, fetch: Fetch,
                      models: Sequence[str] = tuple(PROTOX_MODEL_LIST),
                      sleep: Callable[[float], None] = time.sleep
                      ) -> dict[str, Any]:
    """ส่งหนึ่งโมเลกุล — สองคำขอ: หน้า LD50 แล้วค่อยขอให้คำนวณโมเดล"""
    molblock = protox_molblock(molecule.smiles)
    html = fetch_with_retry(fetch, PROTOX_PREDICT,
                            {"smilesString": molblock}, sleep=sleep)
    rec: dict[str, Any] = {"ligand_id": molecule.ligand_id}
    rec.update(parse_protox_page(html))
    if not rec.get("ld50_mg_per_kg"):
        raise SetupError(
            "ProTox ไม่คืนค่า LD50 ของ {}".format(molecule.ligand_id))
    server_id = protox_server_id(html)
    text = fetch_with_retry(
        fetch, PROTOX_MODELS,
        {"models": " ".join(models), "sdfile": "empty",
         "mol": molblock, "id": server_id}, sleep=sleep)
    rec["models"] = parse_protox_models(text)
    return rec


def _load_cache(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (ValueError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def _save_cache(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1, sort_keys=True)
    tmp.replace(path)


def run_swissadme(molecules: Sequence[Molecule], cache_path: Path,
                  fetch: Fetch, delay: float = SWISSADME_DELAY,
                  batch_size: int = SWISSADME_BATCH,
                  retry_failed: bool = False,
                  max_batches: int = 0,
                  empty_limit: int = 3,
                  sleep: Callable[[float], None] = time.sleep,
                  log: Callable[[str], None] = print) -> dict[str, Any]:
    """
    ส่งทุกชุดที่ยังไม่มีผล แล้วเก็บลงแคช

    เขียนแคชลงดิสก์ "ทุกชุด" ไม่ใช่ตอนจบ เพราะถ้าเน็ตหลุดกลางทาง
    งานที่ส่งไปแล้วต้องไม่หาย ไม่งั้นจะกลับไปรบกวนเซิร์ฟเวอร์เขาซ้ำ
    """
    cache = _load_cache(cache_path)
    if retry_failed:
        failed = [k for k, v in cache.items()
                  if isinstance(v, Mapping) and v.get("error")]
        for k in failed:
            del cache[k]
        if failed:
            log("ลบรายการที่เคยล้มเหลว {:,} ตัว เพื่อส่งใหม่".format(len(failed)))
    todo = [m for m in molecules if m.ligand_id not in cache]
    groups = batches(todo, batch_size)
    log("SwissADME: มีผลแล้ว {:,} ตัว เหลือ {:,} ตัว = {} ชุด".format(
        len(cache), len(todo), len(groups)))
    empty_run = 0
    for i, group in enumerate(groups, start=1):
        if i > 1:
            sleep(delay)
        try:
            rows = submit_swissadme_batch(group, fetch, sleep=sleep)
        except EmptyResult as exc:
            # ชุดเดียวที่ไม่ได้ผลเลย = เว็บเขาไม่ว่างรอบนี้ ข้ามไปก่อน
            # แต่ถ้าว่างติดกันหลายชุด แปลว่าปัญหาอยู่ที่เรา/เซิร์ฟเวอร์
            # ไม่ใช่ที่โมเลกุล ต้องหยุด ไม่ใช่ไล่ส่งต่อให้ครบ 30 ชุด
            empty_run += 1
            for m in group:
                cache[m.ligand_id] = {"ligand_id": m.ligand_id,
                                      "error": str(exc)}
            _save_cache(cache_path, cache)
            log("  ชุด {}/{}: ไฟล์ผลว่าง ข้ามไว้ก่อน ({} ชุดติดกัน)".format(
                i, len(groups), empty_run))
            if empty_run >= empty_limit:
                raise SetupError(
                    "SwissADME คืนไฟล์ผลว่าง {} ชุดติดกัน — หยุดก่อน "
                    "ผลที่ได้แล้วอยู่ในแคช ลองใหม่ภายหลังด้วย --retry-failed"
                    .format(empty_run)) from exc
            continue
        empty_run = 0
        got = {row["ligand_id"]: row for row in rows if row.get("ligand_id")}
        missing = 0
        for m in group:
            if m.ligand_id in got:
                cache[m.ligand_id] = got[m.ligand_id]
            else:
                # 🔴 ส่งไปแล้วแต่ไม่ได้กลับ — ต้องบันทึกไว้ ไม่ใช่ปล่อยว่าง
                # ถ้าปล่อยว่าง การรันซ้ำครั้งหน้าจะส่งโมเลกุลพวกนี้ไปอีก
                # แล้วก็ไม่ได้กลับอีก วนอย่างนี้ตลอดไป = รบกวนเซิร์ฟเวอร์เขาฟรี ๆ
                cache[m.ligand_id] = {
                    "ligand_id": m.ligand_id,
                    "error": "SwissADME ไม่คืนผลของโมเลกุลนี้",
                }
                missing += 1
        _save_cache(cache_path, cache)
        note = " · ไม่ได้กลับ {} ตัว".format(missing) if missing else ""
        log("  ชุด {}/{}: ส่ง {} ตัว ได้กลับ {} ตัว{} (รวมมีผลแล้ว {:,})".format(
            i, len(groups), len(group), len(got), note, len(cache)))
        if max_batches and i >= max_batches and i < len(groups):
            # หยุดเองตามจำนวนชุดที่สั่ง เพื่อให้งานจบก่อนชนเพดานเวลา
            # ของระบบที่รัน — ถูกตัดกลางชุดแล้วผลชุดนั้นหายเปล่า ๆ
            log("หยุดตามที่สั่งไว้ {} ชุด · ยังเหลือ {} ชุด "
                "สั่งคำสั่งเดิมอีกครั้งเพื่อรันต่อ".format(
                    max_batches, len(groups) - i))
            break
    return cache


def run_protox(molecules: Sequence[Molecule], cache_path: Path,
               fetch: Fetch, delay: float = PROTOX_DELAY,
               consecutive_limit: int = 5,
               sleep: Callable[[float], None] = time.sleep,
               log: Callable[[str], None] = print) -> dict[str, Any]:
    """ส่งทีละตัว เก็บลงแคชทุกตัว"""
    cache = _load_cache(cache_path)
    todo = [m for m in molecules if m.ligand_id not in cache]
    log("ProTox: มีผลแล้ว {:,} ตัว เหลือ {:,} ตัว".format(len(cache), len(todo)))
    run = 0
    for i, m in enumerate(todo, start=1):
        if i > 1:
            sleep(delay)
        try:
            cache[m.ligand_id] = submit_protox_one(m, fetch, sleep=sleep)
            run = 0
        except SetupError as exc:
            # โมเลกุลเดียวที่ ProTox อ่านไม่ได้ ต้องไม่ล้มงานอีก 177 ตัว
            cache[m.ligand_id] = {"ligand_id": m.ligand_id, "error": str(exc)}
            run += 1
            log("  🔴 {} ไม่สำเร็จ: {}".format(m.ligand_id, exc))
            if run >= consecutive_limit:
                # แต่ถ้าพลาดติดกันหลายตัว ปัญหาอยู่ที่เซิร์ฟเวอร์ ไม่ใช่โมเลกุล
                # ต้องหยุด ไม่ใช่เดินต่อจนบันทึกว่าทุกตัวล้มเหลวแล้วไม่ลองอีก
                _save_cache(cache_path, cache)
                raise SetupError(
                    "ProTox ไม่สำเร็จติดกัน {} ตัว — น่าจะเป็นที่เซิร์ฟเวอร์ "
                    "ไม่ใช่ที่โมเลกุล\nหยุดไว้ก่อน ลบรายการที่ขึ้น error ใน {} "
                    "แล้วรันใหม่ทีหลัง".format(run, cache_path)) from exc
        _save_cache(cache_path, cache)
        if i % 10 == 0 or i == len(todo):
            log("  ส่งแล้ว {}/{} (รวมมีผลแล้ว {:,})".format(i, len(todo), len(cache)))
    return cache


# ===========================================================================
# ส่วนที่ 8 : ไฟล์สำหรับวางด้วยมือ (เผื่อเครื่องนี้ต่อเว็บไม่ได้)
# ===========================================================================

def import_manual_swissadme(dir_path: Path, cache_path: Path,
                            log: Callable[[str], None] = print) -> dict[str, Any]:
    """
    รับไฟล์ swissadme.csv ที่ดาวน์โหลดจากเบราว์เซอร์ด้วยมือ เข้าแคชเดียวกัน

    ต้องมีทางนี้ ไม่ใช่แค่เขียนในคู่มือว่า "เอาไฟล์ไปวางไว้"
    ถ้าทำด้วยมือแล้วไม่มีคำสั่งอ่านเข้าระบบ ผลที่ได้มาก็ค้างอยู่ในโฟลเดอร์
    แล้ว --report จะบอกว่ายังไม่มีผล ทั้งที่นั่งทำไป 17 รอบแล้ว
    """
    if not dir_path.exists():
        raise SetupError(
            "ไม่พบโฟลเดอร์ {}\n"
            "สร้างโฟลเดอร์นี้แล้วเอาไฟล์ swissadme.csv ที่ดาวน์โหลดมาวางไว้"
            .format(dir_path))
    files = sorted(p for p in dir_path.iterdir()
                   if p.suffix.lower() == ".csv")
    if not files:
        raise SetupError("ไม่มีไฟล์ .csv ในโฟลเดอร์ {}".format(dir_path))
    cache = _load_cache(cache_path)
    added = 0
    for path in files:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        rows = parse_swissadme_csv(text)
        if not rows:
            log("  ข้าม {} — อ่านไม่ได้หรือไม่มีแถวข้อมูล".format(path.name))
            continue
        n_unnamed = sum(1 for r in rows
                        if r["ligand_id"].startswith("Molecule"))
        if n_unnamed:
            log("  🔴 {} มี {} แถวที่ชื่อเป็น \"Molecule N\" "
                "— ตอนวางในเว็บไม่ได้ติดชื่อไปด้วย จับคู่กับโมเลกุลไม่ได้"
                .format(path.name, n_unnamed))
        for row in rows:
            lid = row["ligand_id"]
            if lid and not lid.startswith("Molecule"):
                cache[lid] = row
                added += 1
        log("  อ่าน {} — {} แถว".format(path.name, len(rows)))
    _save_cache(cache_path, cache)
    log("รับเข้าแคช {:,} แถว (รวมมีผลแล้ว {:,} ตัว)".format(added, len(cache)))
    return cache


def write_paste_files(molecules: Sequence[Molecule], out_dir: Path) -> list[Path]:
    """
    เขียนไฟล์ชุดละ 200 ตัว พร้อมวางลงช่องของ SwissADME ได้เลย

    มีไว้เพราะเครื่องที่รันอาจต่อเว็บไม่ได้ (เคยเกิดกับ dude.docking.org)
    ถ้าเป็นอย่างนั้นยังทำงานต่อด้วยมือได้ ไม่ต้องรอ
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    groups = batches(molecules, SWISSADME_BATCH)
    for i, group in enumerate(groups, start=1):
        path = out_dir / "swissadme_ชุดที่_{:02d}.txt".format(i)
        with open(path, "w", encoding="utf-8", newline="\r\n") as fh:
            fh.write("\n".join("{} {}".format(m.smiles, m.ligand_id)
                               for m in group))
            fh.write("\n")
        written.append(path)
    protox = [m for m in molecules if m.selected]
    path = out_dir / "protox_รายการ.txt"
    with open(path, "w", encoding="utf-8") as fh:
        for m in protox:
            fh.write("{}\t{}\n".format(m.ligand_id, m.smiles))
    written.append(path)
    return written


# ===========================================================================
# ส่วนที่ 9 : รวมผลและรายงาน
# ===========================================================================

def merge_rows(molecules: Sequence[Molecule],
               swiss: Mapping[str, Any],
               protox: Mapping[str, Any]) -> list[dict[str, Any]]:
    """รวมสองแหล่งเข้าเป็นตารางเดียว หนึ่งแถวต่อหนึ่งโมเลกุล"""
    out: list[dict[str, Any]] = []
    for m in molecules:
        s = swiss.get(m.ligand_id)
        p = protox.get(m.ligand_id)
        # รายการที่บันทึกว่า "ส่งแล้วไม่ได้กลับ" ต้องนับเป็นไม่มีข้อมูล
        # ไม่ใช่มีข้อมูลแล้วทุกธงเป็น "ไม่ติด"
        if s is not None and s.get("error"):
            s = None
        if p is not None and p.get("error"):
            p = None
        flags = risk_flags(s, p)
        row: dict[str, Any] = {
            "ligand_id": m.ligand_id,
            "smiles": m.smiles,
            "selected": int(m.selected),
            "reference": int(m.reference),
            "swissadme": int(s is not None),
            "protox": int(p is not None),
        }
        for col in SWISSADME_KEEP:
            row[col] = (s or {}).get(col, "")
        for col in ("ld50_mg_per_kg", "tox_class",
                    "similarity_pct", "accuracy_pct"):
            row[col] = (p or {}).get(col, "")
        models = (p or {}).get("models") or {}
        for name in PROTOX_MODEL_LIST:
            rec = models.get(name) or {}
            row["protox_" + name] = rec.get("prediction", "")
            row["protox_" + name + "_p"] = rec.get("probability", "")
        for name in FLAG_NAMES:
            value = flags[name]
            row["flag_" + name] = "" if value is None else int(value)
        row["n_flags"] = count_flags(flags)
        out.append(row)
    return out


def summarise(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """
    สรุปเป็นสัดส่วน พร้อมค่าของซอราเฟนิบคู่กันทุกธง

    คอลัมน์ "ซอราเฟนิบ" คือหัวใจของตารางนี้ ไม่ใช่ของตกแต่ง
    """
    def group(predicate: Callable[[Mapping[str, Any]], bool]) -> list[Mapping[str, Any]]:
        return [r for r in rows if predicate(r)]

    derived = group(lambda r: not int(r.get("reference", 0)))
    selected = group(lambda r: int(r.get("selected", 0))
                     and not int(r.get("reference", 0)))
    ref = next(
        (r for r in rows
         if str(r.get("ligand_id", "")) == SORAFENIB_ID
         or str(r.get("smiles", "")) == SORAFENIB_SMILES), None)

    def tally(subset: Sequence[Mapping[str, Any]], name: str) -> dict[str, Any]:
        known = [r for r in subset if str(r.get("flag_" + name, "")) != ""]
        hit = [r for r in known if int(r["flag_" + name]) == 1]
        return {
            "n_known": len(known),
            "n_flagged": len(hit),
            "pct": (100.0 * len(hit) / len(known)) if known else float("nan"),
        }

    return {
        "n_molecules": len(rows),
        "n_derived": len(derived),
        "n_selected": len(selected),
        "n_with_swissadme": sum(1 for r in rows if int(r.get("swissadme", 0))),
        "n_with_protox": sum(1 for r in rows if int(r.get("protox", 0))),
        "flags_all": {name: tally(derived, name) for name in FLAG_NAMES},
        "flags_selected": {name: tally(selected, name) for name in FLAG_NAMES},
        "sorafenib": {
            name: str(ref.get("flag_" + name, "")) for name in FLAG_NAMES
        } if ref else {},
        "sorafenib_found": ref is not None,
    }


def format_report(rows: Sequence[Mapping[str, Any]],
                  summary: Mapping[str, Any]) -> str:
    """ข้อความรายงาน แยกออกมาเพื่อให้เทสต์ตรวจได้โดยไม่ต้องมีไฟล์ผลจริง"""
    lines: list[str] = []
    lines.append("=" * 75)
    lines.append("SwissADME + ProTox 3.0 — ธงเตือน ไม่ใช่เกณฑ์คัดออก")
    lines.append("=" * 75)
    lines.append("")
    lines.append("โมเลกุลในตาราง        {:,}".format(summary["n_molecules"]))
    lines.append("  มีผล SwissADME      {:,}".format(summary["n_with_swissadme"]))
    lines.append("  มีผล ProTox         {:,}".format(summary["n_with_protox"]))
    lines.append("")

    if not summary.get("sorafenib_found"):
        lines.append("🔴 ไม่พบซอราเฟนิบในตาราง — เทียบธงกับสารตั้งต้นไม่ได้")
        lines.append("   ตัวเลขด้านล่างจึงบอกได้แค่ว่ากี่เปอร์เซ็นต์ติดธง")
        lines.append("   ไม่ได้บอกว่านั่นแย่กว่ายาที่ใช้รักษาคนจริงหรือไม่")
        lines.append("")

    head = "{:<16} {:>12} {:>12} {:>11}".format(
        "ธง", "ทั้งคลัง", "กลุ่มที่เลือก", "ซอราเฟนิบ")
    lines.append(head)
    lines.append("-" * 75)
    for name, label in FLAG_RULES:
        a = summary["flags_all"][name]
        s = summary["flags_selected"][name]

        def cell(t: Mapping[str, Any]) -> str:
            if not t["n_known"]:
                return "ยังไม่มีผล"
            return "{:,}/{:,} ({:.0f}%)".format(
                t["n_flagged"], t["n_known"], t["pct"])

        sor = summary.get("sorafenib", {}).get(name, "")
        sor_text = {"1": "ติดธง", "0": "ไม่ติด", "": "ยังไม่มีผล"}.get(sor, sor)
        lines.append("{:<16} {:>12} {:>12} {:>11}".format(
            name, cell(a), cell(s), sor_text))
        lines.append("    {}".format(label))
    lines.append("")
    lines.append("สี่ธงล่างมาจาก ProTox ซึ่งส่งไปเฉพาะกลุ่มที่เข้าเงื่อนไข")
    lines.append("สองคอลัมน์แรกของสี่ธงนั้นจึงเท่ากัน ไม่ใช่ความผิดพลาด")
    lines.append("— ไม่ได้แปลว่าทั้งคลังมีแค่เท่านั้น (ดู docs/swissadme_protox.md)")
    lines.append("")

    same = [name for name, _ in FLAG_RULES
            if summary.get("sorafenib", {}).get(name) == "1"]
    if same:
        lines.append("ธงที่ซอราเฟนิบเองก็ติด: {}".format(", ".join(same)))
        lines.append("ธงเหล่านี้ตีความว่า \"แย่กว่ายาที่ใช้จริง\" ไม่ได้")
        lines.append("เพราะยาที่ใช้รักษาคนจริงก็ติดธงเดียวกัน")
        lines.append("")

    extra = [m for m in PROTOX_MODEL_LIST
             if m not in ("dili", "mutagen", "carcino")]
    lines.append("โมเดล ProTox อีก {} ตัวที่ขอมาแต่ไม่ได้ทำเป็นธง: {}".format(
        len(extra), ", ".join(extra)))
    lines.append("อยู่ในตาราง admet_flags.csv ครบทุกแถว (คอลัมน์ protox_*)")
    lines.append("ไม่ทำเป็นธงเพราะยิ่งตั้งธงมาก ยิ่งมีโมเลกุลติดธงอย่างน้อย")
    lines.append("หนึ่งอันจนตัวเลขไม่แยกอะไรออกจากอะไร")
    lines.append("")
    lines.append("🔴 ไฟล์นี้ไม่เปลี่ยนอันดับใด ๆ ข้อเสนอ 6.1 ข้อ 5 ระบุว่า")
    lines.append("   ใช้เป็นธงเตือนประกอบการพิจารณา ไม่ใช่เกณฑ์คัดออก")
    lines.append("   การเอามาตัดโมเลกุลตอนนี้คือการเปลี่ยนเกณฑ์หลังเห็นผล")
    return "\n".join(lines)


def write_rows(rows: Sequence[Mapping[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise SetupError("ไม่มีแถวจะเขียน")
    cols = list(rows[0].keys())
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return path


# ===========================================================================
# ส่วนที่ 10 : CLI
# ===========================================================================

def collect_molecules(args) -> list[Molecule]:
    library = Path(args.library)
    molecules = read_library(library)
    molecules = mark_selected(molecules, library, Path(args.ranking))
    refs = read_references([Path(p) for p in (args.references or [])])
    # 🔴 ซอราเฟนิบต้องอยู่หน้าสุด ไม่ใช่ท้ายสุด
    # ------------------------------------------------------------------
    # ถ้าอยู่ท้ายสุด มันจะอยู่ในชุดที่ 67 ของ 67 แปลว่าถ้างานตายกลางทาง
    # เราจะมีผลของอนุพันธ์เป็นพัน ๆ ตัวแต่ไม่มีตัวเทียบเลยสักตัว
    # แล้วตัวเลขทั้งหมดจะตีความไม่ได้ (ดูเหตุผลที่ sorafenib())
    return [sorafenib()] + list(molecules) + refs


def do_paste_files(args) -> int:
    molecules = collect_molecules(args)
    written = write_paste_files(molecules, Path(args.paste_dir))
    print("เขียนไฟล์ {} ไฟล์ลงโฟลเดอร์ {}".format(len(written), args.paste_dir))
    print("")
    print("วิธีใช้ — ดู docs/swissadme_protox.md")
    return 0


def do_swissadme(args) -> int:
    molecules = collect_molecules(args)
    if args.limit:
        molecules = molecules[:args.limit]
    run_swissadme(molecules, Path(args.swissadme_cache), http_fetch,
                  delay=args.delay, batch_size=args.batch_size,
                  retry_failed=args.retry_failed,
                  max_batches=args.max_batches)
    return 0


def do_protox(args) -> int:
    molecules = [m for m in collect_molecules(args) if m.selected]
    if args.limit:
        molecules = molecules[:args.limit]
    run_protox(molecules, Path(args.protox_cache), http_fetch,
               delay=args.protox_delay)
    return 0


def do_report(args) -> int:
    molecules = collect_molecules(args)
    swiss = _load_cache(Path(args.swissadme_cache))
    protox = _load_cache(Path(args.protox_cache))
    if not swiss and not protox:
        raise SetupError(
            "ยังไม่มีผลจากเว็บเซอร์วิสเลย\n"
            "รัน `python -m src.cli admet --swissadme` ก่อน "
            "หรือทำด้วยมือตาม docs/swissadme_protox.md")
    rows = merge_rows(molecules, swiss, protox)
    summary = summarise(rows)
    print(format_report(rows, summary))
    out_dir = Path(args.out_dir)
    write_rows(rows, out_dir / "admet_flags.csv")
    with open(out_dir / "admet_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print("")
    print("เขียน {} และ {}".format(out_dir / "admet_flags.csv",
                                   out_dir / "admet_summary.json"))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m src.cli admet",
        description="SwissADME + ProTox 3.0 — ธงเตือนตามข้อเสนอ 6.1 ข้อ 5")
    ap.add_argument("--paste-files", action="store_true",
                    help="สร้างไฟล์ชุดละ 200 ตัว สำหรับวางในเว็บด้วยมือ")
    ap.add_argument("--swissadme", action="store_true",
                    help="ส่ง SwissADME อัตโนมัติ (หยุดแล้วรันต่อได้)")
    ap.add_argument("--protox", action="store_true",
                    help="ส่ง ProTox อัตโนมัติ เฉพาะกลุ่มที่เลือก")
    ap.add_argument("--report", action="store_true",
                    help="รวมผลที่มี แล้วพิมพ์ตารางธงเตือน")
    ap.add_argument("--import-manual", metavar="DIR", default="",
                    help="อ่านไฟล์ swissadme.csv ที่ดาวน์โหลดด้วยมือจากโฟลเดอร์นี้")
    ap.add_argument("--library", default="data/processed/library_filtered.csv")
    ap.add_argument("--ranking", default="data/processed/ranking.csv")
    ap.add_argument("--references", nargs="+", default=[],
                    help="ไฟล์สารอ้างอิงเพิ่มเติม (ซอราเฟนิบใส่ให้อยู่แล้ว)")
    ap.add_argument("--swissadme-cache", default="data/raw/admet/swissadme.json")
    ap.add_argument("--protox-cache", default="data/raw/admet/protox.json")
    ap.add_argument("--paste-dir", default="worklists/admet")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--delay", type=float, default=SWISSADME_DELAY,
                    help="หน่วงระหว่างชุดของ SwissADME (วินาที)")
    ap.add_argument("--retry-failed", action="store_true",
                    help="ส่งโมเลกุลที่เคยบันทึกว่าล้มเหลวใหม่อีกครั้ง")
    ap.add_argument("--batch-size", type=int, default=SWISSADME_BATCH,
                    help="โมเลกุลต่อชุดของ SwissADME (เว็บกำหนดไม่เกิน {}) "
                         "ลดลงถ้าสายหลุดกลางทางบ่อย เพราะหน้าผลจะเล็กลง"
                         .format(SWISSADME_BATCH))
    ap.add_argument("--protox-delay", type=float, default=PROTOX_DELAY,
                    help="หน่วงระหว่างโมเลกุลของ ProTox (วินาที)")
    ap.add_argument("--limit", type=int, default=0,
                    help="ส่งแค่กี่ตัวแรก (ใช้ทดลองว่าต่อเว็บได้)")
    ap.add_argument("--max-batches", type=int, default=0,
                    help="ทำแค่กี่ชุดแล้วหยุดเอง (0 = ไม่จำกัด) "
                         "ใช้เมื่อระบบที่รันมีเพดานเวลา "
                         "ผลที่ได้อยู่ในแคช สั่งซ้ำเพื่อรันต่อ")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if not any((args.paste_files, args.swissadme, args.protox, args.report,
                args.import_manual)):
        ap.print_help()
        return 1

    try:
        if args.paste_files:
            do_paste_files(args)
        if args.import_manual:
            import_manual_swissadme(Path(args.import_manual),
                                    Path(args.swissadme_cache))
        if args.swissadme:
            do_swissadme(args)
        if args.protox:
            do_protox(args)
        if args.report:
            do_report(args)
    except SetupError as exc:
        print("")
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
