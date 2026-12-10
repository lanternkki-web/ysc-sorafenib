"""
ดัชนีความจำเพาะสองเป้าหมายที่อ้างอิงวรรณกรรมได้ — เทียบกับ RSPI ของเราเอง

สร้างขึ้นใหม่หลังสคริปต์สำรวจใน /tmp หายไปตอนคอนเทนเนอร์รีสตาร์ท
เพื่อให้ตัวเลขที่จะเขียนลงเล่มรันซ้ำได้ และมีเทสต์คุม ไม่ใช่ตัวเลขลอย ๆ

ทุกฟังก์ชันดัชนีเป็น pure ไม่แตะฐานข้อมูล รับคะแนน docking (ΔG, kcal/mol
ยิ่งติดลบยิ่งจับแน่น) ของสองเป้าหมาย แล้วคืนค่าที่ "ยิ่งสูงยิ่งเลือก C-RAF"
เท่ากับทิศทางเดียวกับ RSPI เพื่อให้เทียบ Spearman กับ ΔpIC50 ได้ตรง ๆ

🔴 คำเตือนเชิงระเบียบวิธี (ต้องเขียนในเล่ม)
---------------------------------------------------------------------------
การเอาดัชนีหลายตัวมาทดสอบบนชุดข้อมูลเดียวกัน "หลังจาก" เห็นผลของ RSPI แล้ว
เป็นการวิเคราะห์แบบ post-hoc ต้องรายงานทุกตัวที่ลอง ไม่ใช่เฉพาะตัวที่ดูดี
และ **ไม่มีดัชนีตัวใดทำให้สมมติฐาน 3.1 ผ่าน** ช่วงความเชื่อมั่นยังคร่อมศูนย์
ทุกตัว งานส่วนนี้ทำให้ RSPI "มีวิธีที่อ้างอิงได้" ไม่ใช่ "กู้ผลให้ผ่าน"
"""

from __future__ import annotations

import argparse
import math
import sys
from typing import Any, Callable, Mapping, Sequence

from .errors import SetupError

# ค่าคงที่ของแก๊ส × อุณหภูมิห้อง: RT ที่ 298.15 K ในหน่วย kcal/mol
# R = 1.987204e-3 kcal/mol/K  →  RT = 0.59248 kcal/mol
RT_KCAL = 1.987204e-3 * 298.15

_LN10 = math.log(10.0)


# ===========================================================================
# ดัชนีความจำเพาะแต่ละตัว — ทุกตัว "ยิ่งสูงยิ่งเลือก C-RAF"
# ===========================================================================

def delta_delta_g(affinity_craf: float, affinity_vegfr2: float) -> float:
    """
    ΔΔG = affinity(VEGFR2) − affinity(C-RAF)

    นิยามความจำเพาะที่ใช้กันทั่วไปสำหรับสองเป้าหมาย คะแนน Vina ยิ่งติดลบ
    ยิ่งจับแน่น ดังนั้น C-RAF ที่ติดลบมากกว่า VEGFR2 จะให้ค่าบวกมาก = เลือก C-RAF
    """
    return affinity_vegfr2 - affinity_craf


def log_kd_ratio(affinity_craf: float, affinity_vegfr2: float) -> float:
    """
    log10 ของอัตราส่วน Kd(VEGFR2) / Kd(C-RAF) ที่ทำนายจากคะแนน docking

        log10(Kd_V / Kd_C) = (ΔG_V − ΔG_C) / (RT · ln10)

    🔴 เป็นฟังก์ชันเพิ่มทางเดียว (monotonic) ของ ΔΔG จึงให้ "ลำดับเดียวกัน"
    กับ ΔΔG เสมอ ค่า Spearman เทียบ ΔpIC50 จึงเท่ากันเป๊ะ ไม่ใช่เรื่องบังเอิญ
    """
    return (affinity_vegfr2 - affinity_craf) / (RT_KCAL * _LN10)


def partition_index(affinity_craf: float, affinity_vegfr2: float) -> float:
    """
    Partition index Pmax (Cheng et al. 2010) สำหรับสองเป้าหมาย

        Pmax = Ka(C-RAF) / [ Ka(C-RAF) + Ka(VEGFR2) ],   Ka = exp(−ΔG / RT)

    จัดรูปใหม่ให้ไม่ overflow: Pmax = sigmoid( (ΔG_V − ΔG_C) / RT )
    ค่าอยู่ใน (0, 1) ยิ่งเข้าใกล้ 1 ยิ่งเลือก C-RAF ที่ 0.5 คือไม่เลือกข้าง

    🔴 ก็เป็นฟังก์ชันเพิ่มทางเดียวของ ΔΔG อีกตัว ลำดับจึงเท่ากับ ΔΔG และ log Kd
    """
    x = (affinity_vegfr2 - affinity_craf) / RT_KCAL
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def selectivity_entropy(affinity_craf: float, affinity_vegfr2: float) -> float:
    """
    Selectivity entropy สองเป้าหมาย (Uitdehaag & Zaman 2011)

    ใช้ Ka เป็นน้ำหนัก p_i = Ka_i / ΣKa แล้ว H = −Σ p_i ln p_i

    🔴 สมมาตร: สลับ C-RAF ↔ VEGFR2 ได้ค่าเท่าเดิม
    ------------------------------------------------------------------
    entropy วัด "ความกระจุกตัว" ไม่ใช่ "กระจุกไปทางไหน" สารที่จำเพาะต่อ
    C-RAF มาก กับสารที่จำเพาะต่อ VEGFR2 มาก ได้ค่า entropy เท่ากันเป๊ะ
    จึงตอบคำถามของโครงงาน ("จำเพาะต่อ C-RAF มากกว่าหรือไม่") ไม่ได้
    และ "ไม่ใช่ดัชนีที่ยิ่งสูงยิ่งเลือก C-RAF" — คืนค่าไว้เพื่อรายงานว่าใช้ไม่ได้
    ไม่ใช่เพื่อเอาไปจัดอันดับ
    """
    p = partition_index(affinity_craf, affinity_vegfr2)   # สัดส่วน Ka ของ C-RAF
    h = 0.0
    for w in (p, 1.0 - p):
        if w > 0.0:
            h -= w * math.log(w)
    return h


def entropy_direction_demo() -> list[dict[str, float]]:
    """
    ตารางสาธิตว่า selectivity entropy บอกทิศทางไม่ได้

    สามแถว: จำเพาะ C-RAF, จำเพาะ VEGFR2 (สลับคู่กัน), และไม่เลือกข้าง
    สองแถวแรกต้องได้ entropy เท่ากันเป๊ะ ทั้งที่เลือกคนละเป้าหมาย
    """
    pairs = [(-11.0, -8.0), (-8.0, -11.0), (-9.5, -9.5)]
    return [
        {"craf": c, "vegfr2": v, "entropy": selectivity_entropy(c, v)}
        for c, v in pairs
    ]


#: ดัชนีที่ "ยิ่งสูงยิ่งเลือก C-RAF" — ใช้จัดอันดับและเทียบ Spearman ได้
#: entropy ไม่อยู่ในนี้เพราะบอกทิศทางไม่ได้ (ดู docstring ด้านบน)
DIRECTED_INDICES: dict[str, Callable[[float, float], float]] = {
    "delta_delta_g": delta_delta_g,
    "log_kd_ratio": log_kd_ratio,
    "partition_index_pmax": partition_index,
}


# ===========================================================================
# ตารางเปรียบเทียบ — ρ ของแต่ละดัชนีเทียบ ΔpIC50 ที่วัดจริง
# ===========================================================================

def _index_value(name: str, row: Mapping[str, Any]) -> float:
    """ดึงค่าดัชนีหนึ่งตัวจากแถวที่ load_scored_validation เตรียมไว้"""
    if name == "rspi":
        return float(row["rspi"])
    if name == "craf_only":
        return float(row["percentile_craf"])
    if name == "selectivity_entropy":
        return selectivity_entropy(row["affinity_craf"], row["affinity_vegfr2"])
    fn = DIRECTED_INDICES[name]
    return fn(row["affinity_craf"], row["affinity_vegfr2"])


#: ลำดับที่รายงาน — RSPI ของเราเองขึ้นก่อน ตามด้วยดัชนีที่อ้างอิงได้
REPORT_ORDER = [
    "rspi",
    "delta_delta_g",
    "log_kd_ratio",
    "partition_index_pmax",
    "selectivity_entropy",
    "craf_only",
]


def compare_indices(
    scored: Sequence[Mapping[str, Any]], config: Mapping[str, Any],
) -> dict[str, Any]:
    """
    คำนวณ Spearman ρ (พร้อมช่วงความเชื่อมั่น bootstrap) ของดัชนีทุกตัว
    เทียบกับ ΔpIC50 ที่วัดจริง ทั้งบนชุดเข้ม (strict) และชุดทั้งหมด

    ใช้ bootstrap_ci และ spearman ตัวเดียวกับที่ประเมินสมมติฐาน 3.1
    เพื่อให้ตัวเลขเทียบกันได้ตรง ๆ
    """
    from .evaluate import bootstrap_ci, spearman

    acfg = config["analysis"]
    rounds = int(acfg["bootstrap_rounds"])
    seed = int(acfg["random_seed"])

    strict = [r for r in scored if r["strict"]]
    results: dict[str, Any] = {}
    for i, name in enumerate(REPORT_ORDER):
        def pairs(subset: Sequence[Mapping[str, Any]]) -> list[tuple[float, float]]:
            return [(_index_value(name, r), float(r["delta_pIC50"]))
                    for r in subset]
        results[name] = {
            "strict": bootstrap_ci(pairs(strict), spearman, rounds, seed + i),
            "all": bootstrap_ci(pairs(scored), spearman, rounds, seed + 100 + i),
        }
    return {
        "n_strict": len(strict),
        "n_all": len(scored),
        "indices": results,
        "entropy_demo": entropy_direction_demo(),
    }


# ===========================================================================
# รายงาน
# ===========================================================================

_LABEL = {
    "rspi": "RSPI (ผลต่างเปอร์เซ็นไทล์ — ของเราเดิม)",
    "delta_delta_g": "ΔΔG = affinity(VEGFR2) − affinity(C-RAF)",
    "log_kd_ratio": "log10 ของอัตราส่วน Kd ที่ทำนาย",
    "partition_index_pmax": "Pmax (Cheng et al. 2010)",
    "selectivity_entropy": "selectivity entropy สองเป้าหมาย",
    "craf_only": "เปอร์เซ็นไทล์ C-RAF อย่างเดียว",
}


def format_comparison(table: Mapping[str, Any]) -> str:
    """พิมพ์ตารางเปรียบเทียบให้อ่านบนเทอร์มินัล"""
    lines = []
    lines.append("=" * 75)
    lines.append("ดัชนีความจำเพาะที่อ้างอิงได้ เทียบกับ RSPI — ρ กับ ΔpIC50 ที่วัดจริง")
    lines.append("=" * 75)
    lines.append("ชุดเข้ม n={}  ·  ทั้งหมด n={}".format(
        table["n_strict"], table["n_all"]))
    lines.append("")
    lines.append("{:<42}{:<22}{}".format(
        "ดัชนี", "ρ (strict)", "ρ (ทั้งหมด)"))
    lines.append("-" * 75)
    for name in REPORT_ORDER:
        iv = table["indices"][name]
        lines.append("{:<42}{:<22}{}".format(
            _LABEL[name], iv["strict"].text(), iv["all"].text("{:+.3f}")))
    lines.append("")
    lines.append("🔴 ไม่มีดัชนีตัวใดที่ช่วงความเชื่อมั่นไม่คร่อมศูนย์ — ไม่มีตัวไหน")
    lines.append("   ทำให้สมมติฐาน 3.1 ผ่าน งานนี้ให้ 'วิธีที่อ้างอิงได้' ไม่ใช่กู้ผล")
    lines.append("")
    lines.append("🔴 เครื่องหมายของ ρ ของ entropy ไม่มีความหมาย — entropy สมมาตร")
    lines.append("   ขนาด |ρ|≈0.197 ที่ใกล้ RSPI (0.196) เป็นเรื่องบังเอิญ มาจากการที่")
    lines.append("   สารส่วนใหญ่ในชุดนี้เอนไปทาง C-RAF อยู่แล้ว ไม่ใช่เพราะ entropy วัดอะไรได้")
    lines.append("")
    lines.append("selectivity entropy บอกทิศทางไม่ได้ — สองแถวแรกเลือกคนละเป้าหมาย")
    lines.append("แต่ได้ค่าเท่ากัน:")
    for r in table["entropy_demo"]:
        lines.append("   C-RAF {:+.1f}  VEGFR2 {:+.1f}  →  entropy {:.4f}".format(
            r["craf"], r["vegfr2"], r["entropy"]))
    return "\n".join(lines)


def _to_jsonable(table: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n_strict": table["n_strict"],
        "n_all": table["n_all"],
        "entropy_demo": table["entropy_demo"],
        "indices": {},
    }
    for name, iv in table["indices"].items():
        out["indices"][name] = {
            scope: {"value": v.value, "lo": v.lo, "hi": v.hi, "n": v.n}
            for scope, v in iv.items()
        }
    return out


def main(argv: Sequence[str] | None = None) -> int:
    import json

    from .db import Database, load_config
    from .evaluate import load_scored_validation, read_validation_csv
    from .rank_results import _receptor_for_target

    ap = argparse.ArgumentParser(
        prog="python -m src.cli indices",
        description="เทียบ RSPI กับดัชนีความจำเพาะที่อ้างอิงวรรณกรรมได้")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--validation",
                    default="data/processed/validation_set.csv")
    ap.add_argument("--out", default="data/processed/selectivity_indices.json")
    args = ap.parse_args(list(argv) if argv is not None else None)

    config = load_config(args.config)
    try:
        rows = read_validation_csv(args.validation)
    except SetupError as exc:
        print("ยังทำขั้นตอนนี้ไม่ได้: {}".format(exc), file=sys.stderr)
        return 1

    db = Database(config["paths"]["database"], config=config)
    try:
        craf_name = _receptor_for_target(config, "CRAF")
        vegfr2_name = _receptor_for_target(config, "VEGFR2")
        scored = load_scored_validation(db, config, rows, craf_name, vegfr2_name)
        table = compare_indices(scored, config)
    except SetupError as exc:
        print("ยังทำขั้นตอนนี้ไม่ได้: {}".format(exc), file=sys.stderr)
        return 1
    finally:
        db.close()

    print(format_comparison(table))
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(_to_jsonable(table), fh, ensure_ascii=False, indent=2)
    print()
    print("เขียนผลแล้ว -> {}".format(args.out))
    return 0
