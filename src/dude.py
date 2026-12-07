# -*- coding: utf-8 -*-
"""
dude.py — ตรวจสอบว่า docking แยกสารออกฤทธิ์จากสารหลอกได้จริงไหม

คำถามที่ไฟล์นี้ตอบ
---------------------------------------------------------------------------
ทั้งโครงงานตั้งอยู่บนสมมติฐานเดียวว่า **คะแนน docking บอกอะไรได้**
ถ้าคะแนนเป็นเพียงตัวเลขสุ่ม การจัดอันดับ การทำ Pareto front และข้อสรุป
ทั้งหมดก็ไม่มีความหมาย แต่ไม่มีอะไรในผลลัพธ์ที่จะฟ้องให้เห็น

DUD-E คือชุดข้อมูลมาตรฐานที่ให้ **สารที่ออกฤทธิ์จริง** กับ **สารหลอก**
ที่มีคุณสมบัติทางกายภาพใกล้เคียงกันแต่โครงสร้างต่างกัน ถ้าวิธี docking
ของเราใช้ได้จริง มันต้องให้คะแนนสารที่ออกฤทธิ์ดีกว่าสารหลอกอย่างเป็นระบบ

🔴 สิ่งที่ตรวจพบแล้วต้องรายงานตามตรง
---------------------------------------------------------------------------
DUD-E มี 102 เป้าหมาย ในนั้นมี

    vgfr2  = VEGFR2   ✅ ตรงกับเป้าหมายรองของเรา
    braf   = B-RAF    ✅ เป็นญาติใกล้ชิดของ C-RAF
    raf1   = C-RAF    ❌ **ไม่มี**

แปลว่า **ตรวจสอบ C-RAF โดยตรงไม่ได้** ซึ่งเป็นข้อจำกัดที่ต้องเขียนในรายงาน
ไม่ใช่ซ่อนไว้ ทางออกที่ซื่อสัตย์ที่สุดคือตรวจ VEGFR2 (ซึ่งทำได้เต็มที่)
และตรวจ B-RAF เพื่อแสดงว่า **วิธีการ** ใช้ได้กับไคเนสตระกูล RAF
แต่ต้องระบุชัดว่าไม่ได้ตรวจตัวแบบจำลอง C-RAF เอง

🔴 เรื่องขนาดข้อมูล
---------------------------------------------------------------------------
VEGFR2 มี 409 actives กับ 24,950 decoys ถ้า dock ทั้งหมดคือ 1,007 CPU-hours
(63 ชั่วโมงบน 16 process) ซึ่งมากกว่าที่ใช้ไปทั้งโครงงานจนถึงตอนนี้

จึงสุ่ม decoys มาส่วนหนึ่ง และ **ต้องระบุจำนวนที่ใช้ทุกครั้งที่รายงาน**
เพราะค่า EF ขึ้นกับสัดส่วน actives:decoys โดยตรง เทียบข้ามงานที่ใช้
สัดส่วนต่างกันไม่ได้ ส่วนค่า AUC ไม่ขึ้นกับสัดส่วน จึงใช้เป็นค่าหลัก

ใช้งาน
---------------------------------------------------------------------------
    python -m src.cli dude --prepare        # ดาวน์โหลด สุ่ม สร้างคิวงาน
    python -m src.cli dock                  # รัน docking
    python -m src.cli dude --report         # คำนวณ AUC และ EF
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import SetupError

BASE_URL = "https://dude.docking.org/db/subsets/all"

# เป้าหมายในโครงงาน -> รหัสใน DUD-E
# 🔴 craf_model ไม่มีคู่ เพราะ DUD-E ไม่มีชุดข้อมูลของ RAF1
# จงใจไม่ใส่ braf เป็นตัวแทน C-RAF ที่นี่ เพราะจะทำให้เข้าใจผิดว่า
# ตรวจสอบแบบจำลอง C-RAF แล้ว ทั้งที่ตรวจคนละโปรตีน
DUDE_FOR_RECEPTOR = {
    "vegfr2_4asd": "vgfr2",
    "vegfr2_3wzd": "vgfr2",
    "braf_1uwh": "braf",
}

NO_DUDE_SET = {
    "craf_model": "DUD-E ไม่มีชุดข้อมูลของ RAF1 (C-RAF) — ตรวจสอบโดยตรงไม่ได้",
    "craf_9o0v": "DUD-E ไม่มีชุดข้อมูลของ RAF1 (C-RAF) — ตรวจสอบโดยตรงไม่ได้",
}

LIGAND_FIELDS = ["ligand_id", "smiles", "label", "dude_target", "source_id"]


@dataclass
class DudeSet:
    receptor: str
    dude_target: str
    actives: list[tuple[str, str]] = field(default_factory=list)
    decoys: list[tuple[str, str]] = field(default_factory=list)
    n_actives_total: int = 0
    n_decoys_total: int = 0
    seed: int = 0

    @property
    def n_jobs(self) -> int:
        return len(self.actives) + len(self.decoys)

    @property
    def ratio(self) -> float:
        return len(self.decoys) / max(1, len(self.actives))


# ===========================================================================
# การดาวน์โหลด
# ===========================================================================

def download(target: str, filename: str, cache_dir: Path) -> Path:
    """
    ดาวน์โหลดไฟล์จาก DUD-E พร้อม cache

    เก็บ cache ไว้เพราะไฟล์ decoys ของ VEGFR2 ใหญ่ 1.8 MB และการรันซ้ำ
    ระหว่างพัฒนาไม่ควรต้องโหลดใหม่ทุกครั้ง
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "{}_{}".format(target, filename)
    if path.exists() and path.stat().st_size > 0:
        return path

    url = "{}/{}/{}".format(BASE_URL, target, filename)
    try:
        with urllib.request.urlopen(url, timeout=120) as resp:
            data = resp.read()
    except Exception as exc:                    # pragma: no cover
        raise SetupError(
            "ดาวน์โหลด {} ไม่สำเร็จ: {}\n"
            "  ตรวจว่าเครื่องต่ออินเทอร์เน็ตได้ แล้วลองใหม่\n"
            "  (ไฟล์ถูกเก็บ cache ไว้ จึงโหลดครั้งเดียวพอ)".format(url, exc))

    # 🔴 DUD-E ตอบ HTTP 200 พร้อมหน้า HTML เมื่อหาไฟล์ไม่เจอ
    # ถ้าไม่ตรวจ เราจะเก็บหน้า error ไว้เป็นข้อมูลแล้วอ่านไม่ออกทีหลัง
    if data[:200].lstrip().lower().startswith(b"<!doctype html"):
        raise SetupError(
            "DUD-E ส่งหน้าเว็บกลับมาแทนไฟล์ข้อมูล ({})\n"
            "  แปลว่าไม่มีเป้าหมายชื่อนี้ หรือชื่อไฟล์เปลี่ยนไป".format(url))

    path.write_bytes(data)
    return path


def read_ism(path: Path) -> list[tuple[str, str]]:
    """
    อ่านไฟล์ .ism ของ DUD-E คืน [(smiles, รหัส)]

    รูปแบบคือ SMILES เว้นวรรค แล้วตามด้วยรหัส หนึ่งโมเลกุลต่อบรรทัด
    ไฟล์ actives มีสามคอลัมน์ (เพิ่มรหัส ChEMBL) ส่วน decoys มีสอง
    """
    out: list[tuple[str, str]] = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 2:
                continue
            out.append((parts[0], parts[1]))
    return out


# ===========================================================================
# การสุ่มตัวอย่าง
# ===========================================================================

def build_set(
    receptor: str,
    cache_dir: Path,
    n_actives: int | None,
    n_decoys: int | None,
    seed: int,
) -> DudeSet:
    """
    เตรียมชุด actives/decoys ของ receptor หนึ่งตัว

    🔴 สุ่มด้วย seed ที่กำหนด เพื่อให้ได้ชุดเดิมทุกครั้งที่รัน
    ถ้าสุ่มใหม่ทุกครั้ง ค่า AUC ที่ได้จะต่างกันเล็กน้อยทุกรอบ
    แล้วจะอธิบายไม่ได้ว่าทำไมตัวเลขในรายงานกับที่รันใหม่ไม่ตรงกัน
    """
    if receptor in NO_DUDE_SET:
        raise SetupError("{}: {}".format(receptor, NO_DUDE_SET[receptor]))
    target = DUDE_FOR_RECEPTOR.get(receptor)
    if target is None:
        raise SetupError(
            "ไม่รู้ว่า {} ตรงกับเป้าหมายไหนใน DUD-E\n"
            "  ที่รองรับ: {}".format(receptor, ", ".join(sorted(DUDE_FOR_RECEPTOR))))

    actives = read_ism(download(target, "actives_final.ism", cache_dir))
    decoys = read_ism(download(target, "decoys_final.ism", cache_dir))
    result = DudeSet(receptor=receptor, dude_target=target,
                     n_actives_total=len(actives), n_decoys_total=len(decoys),
                     seed=seed)

    rng = random.Random(seed)
    if n_actives and n_actives < len(actives):
        actives = sorted(rng.sample(actives, n_actives), key=lambda t: t[1])
    if n_decoys and n_decoys < len(decoys):
        decoys = sorted(rng.sample(decoys, n_decoys), key=lambda t: t[1])

    result.actives = actives
    result.decoys = decoys
    return result


def to_rows(dude: DudeSet) -> list[dict[str, Any]]:
    """แปลงเป็นแถวที่เขียนลง CSV และนำเข้าฐานข้อมูลได้"""
    rows: list[dict[str, Any]] = []
    for smiles, source_id in dude.actives:
        rows.append({"ligand_id": "DUDE_A_{}".format(source_id),
                     "smiles": smiles, "label": 1,
                     "dude_target": dude.dude_target, "source_id": source_id})
    for smiles, source_id in dude.decoys:
        rows.append({"ligand_id": "DUDE_D_{}".format(source_id),
                     "smiles": smiles, "label": 0,
                     "dude_target": dude.dude_target, "source_id": source_id})
    return rows


# ===========================================================================
# ตัวชี้วัด
# ===========================================================================

def roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """
    พื้นที่ใต้กราฟ ROC คำนวณจากอันดับ (เทียบเท่าสถิติ Mann-Whitney U)

    ตีความตรงไปตรงมา: ความน่าจะเป็นที่หยิบสารออกฤทธิ์หนึ่งตัวกับสารหลอก
    หนึ่งตัวมาสุ่ม แล้วสารออกฤทธิ์ได้คะแนนดีกว่า

        0.5 = เดาสุ่ม ไม่มีความสามารถแยกแยะเลย
        1.0 = แยกได้สมบูรณ์แบบ

    🔴 คะแนน Vina ยิ่งติดลบยิ่งดี จึงต้องกลับเครื่องหมายก่อน
    ถ้าลืม จะได้ AUC ประมาณ 1 ลบของจริง แล้วสรุปกลับทิศทั้งหมด

    🔴 จัดการค่าเสมอด้วยอันดับเฉลี่ย (midrank) ไม่ใช่ลำดับที่เจอก่อน
    คะแนน Vina ปัดเหลือทศนิยม 1-2 ตำแหน่ง ค่าเสมอจึงเกิดบ่อยมาก
    ถ้าไม่จัดการ ผลจะขึ้นกับลำดับที่ข้อมูลเข้ามา
    """
    pairs = [(-float(s), int(l)) for s, l in zip(scores, labels)]
    n_pos = sum(1 for _s, l in pairs if l == 1)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    pairs.sort(key=lambda t: t[0])
    ranks = [0.0] * len(pairs)
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        mid = (i + j) / 2.0 + 1.0           # อันดับเฉลี่ยของกลุ่มที่เสมอกัน
        for k in range(i, j + 1):
            ranks[k] = mid
        i = j + 1

    rank_sum = sum(r for r, (_s, l) in zip(ranks, pairs) if l == 1)
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def pr_auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """
    พื้นที่ใต้กราฟ precision-recall (average precision)

    ข้อเสนอข้อ 7.3 ประกาศไว้คู่กับ ROC-AUC เพราะสองค่านี้ตอบคนละคำถาม
    เมื่อข้อมูลไม่สมดุล (ที่นี่ หลอก:จริง = 9:1)

        ROC-AUC ตอบว่า "เรียงลำดับได้ดีไหม" โดยให้น้ำหนักสองคลาสเท่ากัน
        PR-AUC  ตอบว่า "ถ้าหยิบกลุ่มหัวตารางไปใช้จริง จะได้ของจริงกี่ส่วน"

    ชุดที่มีสารหลอกท่วมอย่างของ DUD-E ค่า ROC-AUC จะดูดีได้ทั้งที่กลุ่ม
    หัวตารางเต็มไปด้วยสารหลอก เพราะสารหลอกที่อยู่ท้ายแถวนับรวมมาช่วยด้วย

    🔴 เส้นฐานของ PR-AUC ไม่ใช่ 0.5
    ------------------------------------------------------------------
    เส้นฐานคือสัดส่วนสารออกฤทธิ์ในชุด (ที่นี่ 0.10) PR-AUC = 0.30 จึงแปลว่า
    ดีกว่าสุ่มสามเท่า ไม่ใช่ "แย่" รายงานต้องพิมพ์เส้นฐานกำกับไว้เสมอ

    🔴 คะแนนที่เสมอกันต้องนับแบบเสียเปรียบตัวเอง
    ------------------------------------------------------------------
    คะแนน Vina ปัดเหลือทศนิยมหนึ่งถึงสองตำแหน่ง ค่าเสมอจึงเกิดบ่อยมาก
    ถ้าเรียงสารออกฤทธิ์ไว้หน้าสารหลอกเมื่อคะแนนเท่ากัน ตัวเลขจะสวยขึ้น
    โดยที่ docking ไม่ได้เก่งขึ้นเลย จึงเรียงด้วย (คะแนน, label) เหมือน
    enrichment_factor คือสารหลอกมาก่อนเมื่อเสมอ ได้ค่าที่เป็นขอบล่าง
    """
    n = len(scores)
    n_pos = sum(int(l) for l in labels)
    if n == 0 or n_pos == 0 or n_pos == n:
        return float("nan")

    order = sorted(range(n), key=lambda i: (float(scores[i]), int(labels[i])))

    total = 0.0
    hits = 0
    for seen, i in enumerate(order, start=1):
        if int(labels[i]) == 1:
            hits += 1
            total += hits / seen        # precision ณ จุดที่เจอของจริงตัวนี้
    return total / n_pos


def enrichment_factor(
    scores: Sequence[float], labels: Sequence[int], fraction: float
) -> float:
    """
    ตัวคูณความเข้มข้นของสารออกฤทธิ์ในกลุ่มคะแนนดีที่สุด

        EF = (สัดส่วน actives ใน top X%) / (สัดส่วน actives ในทั้งชุด)

    EF = 1 แปลว่าไม่ได้ช่วยอะไรเลย เท่ากับหยิบสุ่ม
    EF = 10 แปลว่าในกลุ่มหัวตาราง เจอสารออกฤทธิ์หนาแน่นกว่าปกติสิบเท่า

    🔴 ค่านี้ขึ้นกับสัดส่วน actives:decoys โดยตรง
    เทียบข้ามงานที่ใช้สัดส่วนต่างกันไม่ได้ ต้องระบุสัดส่วนทุกครั้งที่รายงาน
    """
    n = len(scores)
    if n == 0 or not 0 < fraction <= 1:
        return float("nan")
    n_pos = sum(int(l) for l in labels)
    if n_pos == 0:
        return float("nan")

    k = max(1, int(round(n * fraction)))
    order = sorted(range(n), key=lambda i: (float(scores[i]), int(labels[i])))
    hits = sum(int(labels[i]) for i in order[:k])
    return (hits / k) / (n_pos / n)


def bedroc(
    scores: Sequence[float], labels: Sequence[int], alpha: float = 20.0
) -> float:
    """
    BEDROC — ให้น้ำหนักกับอันดับต้น ๆ มากกว่าอันดับท้าย

    AUC ถือว่าการเลื่อนอันดับที่ 5,000 ไปที่ 4,000 สำคัญเท่ากับเลื่อนอันดับ
    ที่ 5 ไปที่ 1 ซึ่งไม่ตรงกับการใช้งานจริง เพราะเราหยิบมาทดลองแค่หัวตาราง
    BEDROC ถ่วงน้ำหนักแบบเอกซ์โพเนนเชียลเพื่อแก้จุดนั้น

    alpha = 20 ให้น้ำหนักราว 80% กับ 8% แรกของรายการ
    ค่าที่ได้อยู่ระหว่าง 0 ถึง 1 (สุ่ม ~ Ra, สมบูรณ์แบบ ~ 1)

    สูตรตาม Truchon & Bayly (2007) J Chem Inf Model 47:488
    """
    import math

    n = len(scores)
    n_pos = sum(int(l) for l in labels)
    if n == 0 or n_pos == 0 or n_pos == n:
        return float("nan")

    ra = n_pos / n
    order = sorted(range(n), key=lambda i: (float(scores[i]), int(labels[i])))

    # ผลรวมของน้ำหนักตามอันดับของสารที่ออกฤทธิ์จริง (อันดับเริ่มที่ 1)
    s = sum(math.exp(-alpha * (rank + 1) / n)
            for rank, i in enumerate(order) if int(labels[i]) == 1)

    # ค่าที่คาดหวังถ้าเรียงแบบสุ่ม
    denom = 1.0 - math.exp(-alpha / n)
    if denom == 0:
        return float("nan")
    random_sum = n_pos * (math.exp(-alpha / n) * (1 - math.exp(-alpha))
                          / (n * denom))
    if random_sum == 0:
        return float("nan")
    rie = s / random_sum

    try:
        scale = (ra * math.sinh(alpha / 2.0)
                 / (math.cosh(alpha / 2.0)
                    - math.cosh(alpha / 2.0 - alpha * ra)))
        offset = 1.0 / (1.0 - math.exp(alpha * (1.0 - ra)))
    except (OverflowError, ZeroDivisionError):      # pragma: no cover
        return float("nan")
    return rie * scale + offset


def verdict(auc: float) -> str:
    """แปลค่า AUC เป็นข้อสรุปที่อ่านแล้วรู้ว่าต้องทำอะไรต่อ"""
    if auc != auc:
        return "คำนวณไม่ได้ — ข้อมูลไม่ครบ"
    if auc < 0.5:
        return ("🔴 แย่กว่าการเดาสุ่ม — แปลว่าให้คะแนนกลับทิศ "
                "ต้องหยุดตรวจการตั้งค่าก่อนใช้ผลใด ๆ")
    if auc < 0.6:
        return ("🔴 เกือบเท่าการเดาสุ่ม — คะแนน docking แยกสารออกฤทธิ์"
                "จากสารหลอกแทบไม่ได้ ต้องรายงานเป็นข้อจำกัดสำคัญ")
    if auc < 0.7:
        return "⚠️  พอแยกได้บ้าง แต่ไม่เด่น ควรรายงานพร้อมข้อควรระวัง"
    if auc < 0.8:
        return "✅ แยกได้ดีตามมาตรฐานของ docking ทั่วไป"
    return "✅ แยกได้ดีมาก"


# ===========================================================================
# ไฟล์และคิวงาน
# ===========================================================================

def write_ligand_csv(rows: Sequence[Mapping[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=LIGAND_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in LIGAND_FIELDS})
    return path


def write_worklist(
    rows: Sequence[Mapping[str, Any]], receptor: str, path: Path
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["ligand_id", "receptor"])
        for r in rows:
            w.writerow([r["ligand_id"], receptor])
    return path


def read_labels(path: Path) -> dict[str, int]:
    """อ่านว่าโมเลกุลไหนเป็นสารออกฤทธิ์จริง (1) หรือสารหลอก (0)"""
    if not path.exists():
        raise SetupError(
            "ไม่พบ {}\n  เตรียมก่อนด้วย: python -m src.cli dude --prepare"
            .format(path))
    out: dict[str, int] = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            out[r["ligand_id"]] = int(r["label"])
    return out


def collect_scores(
    db, receptor: str, labels: Mapping[str, int], smiles_by_id: Mapping[str, str],
    config: Mapping[str, Any],
) -> tuple[list[float], list[int], int]:
    """
    ดึงคะแนน docking ของชุด DUD-E คืน (คะแนน, ป้าย, จำนวนที่ยังไม่มีคะแนน)

    จับคู่ด้วย InChIKey หลังปรับมาตรฐาน เพราะฐานข้อมูลเก็บโมเลกุลด้วยคีย์นั้น
    ไม่ได้เก็บ ligand_id ของ DUD-E ไว้
    """
    from .rank_results import load_affinities
    from .standardize import StandardizationError, standardize_smiles

    scored = load_affinities(db, receptor)
    by_key = {v["inchikey"]: v["affinity"] for v in scored.values()}

    scores: list[float] = []
    labs: list[int] = []
    missing = 0
    for ligand_id, label in labels.items():
        smiles = smiles_by_id.get(ligand_id, "")
        try:
            key = standardize_smiles(smiles, config).inchikey
        except (StandardizationError, ValueError):
            missing += 1
            continue
        if key not in by_key:
            missing += 1
            continue
        scores.append(by_key[key])
        labs.append(label)
    return scores, labs, missing


def format_prepare(sets: Sequence[DudeSet], skipped: Sequence[str],
                   mean_seconds: float) -> str:
    lines = ["=" * 74,
             "ตรวจสอบ docking ด้วยชุดข้อมูลมาตรฐาน DUD-E",
             "=" * 74, ""]
    for reason in skipped:
        lines.append("  ⬜ {}".format(reason))
    if skipped:
        lines.append("")

    total = 0
    for d in sets:
        total += d.n_jobs
        lines += [
            "  {} (DUD-E: {})".format(d.receptor, d.dude_target),
            "    {:<40}{:>8,} / {:,}".format(
                "สารออกฤทธิ์จริงที่ใช้", len(d.actives), d.n_actives_total),
            "    {:<40}{:>8,} / {:,}".format(
                "สารหลอกที่สุ่มมา", len(d.decoys), d.n_decoys_total),
            "    {:<40}{:>8.0f} : 1".format("สัดส่วน หลอก:จริง", d.ratio),
            "    {:<40}{:>8,}".format("งาน docking", d.n_jobs),
            "",
        ]

    hours = total * mean_seconds / 3600.0
    lines += ["-" * 74,
              "  รวม {:,} งาน ≈ {:,.0f} CPU-hours".format(total, hours),
              "       ≈ {:.1f} ชั่วโมงบน 16 process".format(hours / 16),
              "",
              "🔴 ต้องระบุสัดส่วนสารหลอกต่อสารจริงทุกครั้งที่รายงานค่า EF",
              "   เพราะ EF ขึ้นกับสัดส่วนโดยตรง เทียบข้ามงานที่ใช้สัดส่วน",
              "   ต่างกันไม่ได้ ส่วน AUC ไม่ขึ้นกับสัดส่วน จึงใช้เป็นค่าหลัก",
              "=" * 74]
    return "\n".join(lines)


# ===========================================================================
# CLI
# ===========================================================================

def _receptors_to_check(config: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """คืน (receptor ที่ตรวจได้, เหตุผลของตัวที่ตรวจไม่ได้)"""
    from .reference_set import receptor_not_ready

    usable: list[str] = []
    skipped: list[str] = []
    for name, rec in (config.get("receptors") or {}).items():
        why = receptor_not_ready(name, rec)
        if why:
            skipped.append("{} — {}".format(name, why))
            continue
        if name in NO_DUDE_SET:
            skipped.append("{} — {}".format(name, NO_DUDE_SET[name]))
            continue
        if name not in DUDE_FOR_RECEPTOR:
            skipped.append("{} — ไม่มีชุด DUD-E ที่ตรงกัน".format(name))
            continue
        usable.append(name)
    return usable, skipped


def do_prepare(args, config) -> int:
    from .db import Database
    from .reference_db import load_reference_ligands

    cache = Path(args.cache_dir)
    usable, skipped = _receptors_to_check(config)
    if args.receptors:
        usable = [r for r in usable if r in args.receptors]
    if not usable:
        print("ไม่มี receptor ที่ตรวจสอบด้วย DUD-E ได้", file=sys.stderr)
        for s in skipped:
            print("  {}".format(s), file=sys.stderr)
        return 1

    seed = int(config["analysis"]["random_seed"])
    sets: list[DudeSet] = []
    try:
        for name in usable:
            print("กำลังเตรียม {} ...".format(name))
            sets.append(build_set(name, cache, args.n_actives,
                                  args.n_decoys, seed))
    except SetupError as exc:
        print("ผิดพลาด: {}".format(exc), file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir)
    wl_dir = Path(args.worklist_dir)
    db = Database(config["paths"]["database"], config=config)
    try:
        run_id = db.start_run(command="dude prepare {}".format(",".join(usable)))
        for d in sets:
            rows = to_rows(d)
            lig = write_ligand_csv(
                rows, out_dir / "dude_{}.csv".format(d.receptor))
            wl = write_worklist(
                rows, d.receptor, wl_dir / "dude_{}.csv".format(d.receptor))
            load_reference_ligands(db, lig, config, run_id, worklists=[wl],
                                   source="dude", selected_by="dude")
        db.finish_run(run_id)
        cost = db.compute_cost_summary()
    finally:
        db.close()

    mean_seconds = cost.get("mean_cpu_seconds") or 143.0
    print()
    print(format_prepare(sets, skipped, mean_seconds))
    print()
    print("ขั้นต่อไป:  python -m src.cli dock")
    print("แล้วจึง:    python -m src.cli dude --report")
    return 0


def format_report(results: Sequence[Mapping[str, Any]],
                  skipped: Sequence[str]) -> str:
    """
    จัดข้อความรายงานผล DUD-E

    แยกออกมาจาก do_report เพื่อให้เทสต์ตรวจได้ว่า "ค่าที่ข้อเสนอประกาศไว้
    ถูกพิมพ์ออกมาจริง" โดยไม่ต้องมีฐานข้อมูลที่ dock เสร็จแล้ว
    """
    lines = ["=" * 74, "ผลการตรวจสอบด้วย DUD-E", "=" * 74, ""]
    for s in skipped:
        lines.append("  ⬜ {}".format(s))
    if skipped:
        lines.append("")

    for r in results:
        ratio = r["n_decoys"] / max(1, r["n_actives"])
        lines += [
            "  {} (DUD-E: {})".format(r["receptor"], r["dude_target"]),
            "    {:<34}{:>10,} จริง / {:,} หลอก  ({:.0f}:1)".format(
                "สารที่มีคะแนนแล้ว", r["n_actives"], r["n_decoys"], ratio),
        ]
        if r["n_missing"]:
            lines.append("    {:<34}{:>10,}".format(
                "ยังไม่มีคะแนน", r["n_missing"]))
        lines += [
            "    {:<34}{:>10.3f}".format("ROC-AUC (ค่าหลัก)", r["auc"]),
            "    {:<34}{:>10.3f}".format("PR-AUC", r["pr_auc"]),
            "    {:<34}{:>10.3f}".format("   เส้นฐานของ PR-AUC",
                                         r["pr_baseline"]),
            "    {:<34}{:>10.3f}".format("BEDROC (alpha=20)", r["bedroc20"]),
            "    {:<34}{:>10.1f}".format("EF 1%", r["ef1"]),
            "    {:<34}{:>10.1f}".format("EF 5%", r["ef5"]),
            "    {:<34}{:>10.1f}".format("EF 20%", r["ef20"]),
            "",
            "    {}".format(verdict(r["auc"])),
            "",
        ]

    if results:
        lines += [
            "-" * 74,
            "  ROC-AUC คือความน่าจะเป็นที่สารออกฤทธิ์จริงได้คะแนนดีกว่าสารหลอก",
            "  เมื่อหยิบมาอย่างละหนึ่งตัว  (0.5 = เดาสุ่ม)",
            "",
            "  🔴 PR-AUC ต้องอ่านเทียบเส้นฐาน ไม่ใช่เทียบ 0.5",
            "     เส้นฐานคือสัดส่วนสารออกฤทธิ์ในชุด ชุดนี้สารหลอกท่วม 9:1",
            "     ROC-AUC จึงดูดีได้ทั้งที่กลุ่มหัวตารางยังมีสารหลอกปนมาก",
            "",
            "  🔴 EF ขึ้นกับสัดส่วนหลอก:จริง ต้องระบุสัดส่วนคู่กันเสมอ",
            "     ROC-AUC กับ BEDROC ไม่ขึ้นกับสัดส่วน จึงเทียบข้ามงานได้",
            "",
            "  🔴 ผลนี้ตรวจสอบ 'วิธีการ docking' ไม่ได้ตรวจว่าโมเลกุล",
            "     ที่เราคัดมาจะออกฤทธิ์จริง ซึ่งต้องสังเคราะห์และวัดเท่านั้น",
        ]
    lines.append("=" * 74)
    return "\n".join(lines)


def do_report(args, config) -> int:
    from .db import Database

    out_dir = Path(args.out_dir)
    usable, skipped = _receptors_to_check(config)
    if args.receptors:
        usable = [r for r in usable if r in args.receptors]

    db = Database(config["paths"]["database"], config=config)
    results: list[dict[str, Any]] = []
    try:
        for name in usable:
            path = out_dir / "dude_{}.csv".format(name)
            if not path.exists():
                skipped.append("{} — ยังไม่ได้เตรียมชุดข้อมูล".format(name))
                continue
            labels = read_labels(path)
            with open(path, newline="", encoding="utf-8-sig") as fh:
                smiles_by_id = {r["ligand_id"]: r["smiles"]
                                for r in csv.DictReader(fh)}
            scores, labs, missing = collect_scores(
                db, name, labels, smiles_by_id, config)
            if not scores:
                skipped.append(
                    "{} — ยังไม่มีคะแนน docking (รัน dock ก่อน)".format(name))
                continue
            results.append({
                "receptor": name,
                "dude_target": DUDE_FOR_RECEPTOR[name],
                "n_scored": len(scores),
                "n_missing": missing,
                "n_actives": sum(labs),
                "n_decoys": len(labs) - sum(labs),
                "auc": roc_auc(scores, labs),
                "pr_auc": pr_auc(scores, labs),
                "pr_baseline": sum(labs) / len(labs) if labs else float("nan"),
                "ef1": enrichment_factor(scores, labs, 0.01),
                "ef5": enrichment_factor(scores, labs, 0.05),
                "ef20": enrichment_factor(scores, labs, 0.20),
                "bedroc20": bedroc(scores, labs, 20.0),
            })
    finally:
        db.close()

    print(format_report(results, skipped))

    if results:
        out = out_dir / "dude_results.json"
        out.write_text(json.dumps(results, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        print()
        print("เขียนผลแล้ว -> {}".format(out))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    from .db import load_config

    ap = argparse.ArgumentParser(
        prog="python -m src.cli dude",
        description="ตรวจสอบว่า docking แยกสารออกฤทธิ์จากสารหลอกได้จริงไหม")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--prepare", action="store_true",
                    help="ดาวน์โหลดข้อมูล สุ่มตัวอย่าง และสร้างคิวงาน")
    ap.add_argument("--report", action="store_true",
                    help="คำนวณ AUC / EF จากคะแนนที่ dock แล้ว")
    ap.add_argument("--receptors", nargs="+",
                    help="จำกัดเฉพาะ receptor ที่ระบุ")
    ap.add_argument("--n-actives", type=int, default=150)
    ap.add_argument("--n-decoys", type=int, default=1500)
    ap.add_argument("--cache-dir", default="data/raw/dude")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--worklist-dir", default="worklists")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if not args.prepare and not args.report:
        ap.error("ระบุ --prepare หรือ --report")

    config = load_config(args.config)
    if args.prepare:
        code = do_prepare(args, config)
        if code != 0 or not args.report:
            return code
    return do_report(args, config)


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
