# -*- coding: utf-8 -*-
"""
ขั้นตอน 3.3 — เปรียบเทียบรายชื่อ Top-K จาก M1/M2/M3 บนสารชุดเดียวกัน

เอกสาร FixSORA_RSPI_Chapter3.pdf หน้า 5 ข้อ 3.3 สั่งว่า
    * เรียงสารชุดเดียวกันด้วยแต่ละวิธี **ก่อนกรอง**
    * K = 20 เป็นผลหลัก ใช้ 10 และ 50 ตรวจความไว
    * บันทึก ID ที่เข้าและออกจากรายชื่อ
    * ตรวจว่ากลุ่มที่เสมอกันคร่อมตำแหน่ง K หรือไม่ เพราะการสลับภายในรายชื่อ
      อาจไม่เปลี่ยนสมาชิกเลย

🔴 ข้อจำกัด — ใช้ผลรอบที่ 1 (craf_model + vegfr2_4asd)
----------------------------------------------------------------------
เป็นชุด docking เดียวที่มีอยู่ ต้องรันซ้ำกับชุดที่สองเมื่อ craf_9o0v ถูก dock แล้ว

อ่านอย่างเดียว ตรวจ SHA256 ของ ranking.csv ซ้ำหลังอ่านเสร็จ

    python -X utf8 scripts/section33_topk_overlap.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rank_methods import overlap_at_k, percentile_exact, rank_by  # noqa: E402

RANKING = ROOT / "data" / "processed" / "ranking.csv"
SUMMARY = ROOT / "data" / "processed" / "ranking_summary.json"
OUT = ROOT / "data" / "processed" / "section_3_3_topk_overlap.json"


def main() -> int:
    sha_before = hashlib.sha256(RANKING.read_bytes()).hexdigest()
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    nc, nv = int(summary["n_reference_craf"]), int(summary["n_reference_vegfr2"])

    with RANKING.open(encoding="utf-8-sig") as fh:
        rows = [r for r in csv.DictReader(fh) if r["source"] == "legacy_import"]

    recs = [{
        "molecule_id": r["molecule_id"],
        "inchikey": r["inchikey"],
        "C": percentile_exact(r["percentile_craf"], nc),
        "V": percentile_exact(r["percentile_vegfr2"], nv),
        "passes": r["passes"] == "1",
    } for r in rows]

    ranked = {m: rank_by(recs, m) for m in ("M1", "M2", "M3")}

    # ตำแหน่งแรกที่แต่ละคู่เริ่มต่างกัน — บอกได้ทันทีว่า Top-K ใดได้รับผลกระทบ
    def first_divergence(a, b):
        for i, (x, y) in enumerate(zip(a, b), start=1):
            if x["molecule_id"] != y["molecule_id"]:
                return i
        return None

    comparisons = {}
    for other in ("M2", "M3"):
        pair = {"first_position_where_order_differs":
                first_divergence(ranked["M1"], ranked[other])}
        for k in (10, 20, 50):
            res = overlap_at_k(ranked["M1"], ranked[other], k)
            pair["K%d" % k] = {
                "overlap_pct": res["overlap_pct"],
                "n_shared": res["n_shared"],
                "entered_in_" + other: res["entered"],
                "left_from_M1": res["left"],
                "tie_group_straddles_K_in_M1": res["tie_group_straddles_k_in_a"],
                "tie_group_straddles_K_in_" + other: res["tie_group_straddles_k_in_b"],
            }
        comparisons["M1_vs_" + other] = pair

    top20 = {m: [{"position": r["position"],
                  "molecule_id": r["molecule_id"],
                  "inchikey": r["inchikey"],
                  "C": round(float(r["C"]), 2),
                  "V": round(float(r["V"]), 2),
                  "D": round(float(r["C"] - r["V"]), 4),
                  "passes": r["passes"]}
                 for r in ranked[m][:20]]
              for m in ("M1", "M2", "M3")}

    sha_after = hashlib.sha256(RANKING.read_bytes()).hexdigest()
    if sha_after != sha_before:
        print("ranking.csv เปลี่ยนระหว่างการอ่าน — ยกเลิก")
        return 2

    out = {
        "section": "3.3 เปรียบเทียบรายชื่อ Top-K จาก M1-M3",
        "specification": "FixSORA_RSPI_Chapter3.pdf (16 ธ.ค. 2026) หน้า 5 ข้อ 3.3",
        "source_file": "data/processed/ranking.csv",
        "source_sha256": sha_before,
        "docking_round": 1,
        "receptors": {"craf": summary["receptor_craf"], "vegfr2": summary["receptor_vegfr2"]},
        "n_molecules_ranked": len(recs),
        "ranked_before_filtering": True,
        "primary_k": 20,
        "sensitivity_k": [10, 50],
        "tie_break_for_position": "InChIKey ตามตัวอักษร (เอกสารหน้า 3)",
        "comparisons": comparisons,
        "top20_by_method": top20,
        "interpretation": {
            "M3": ("M3 ไม่สลับคู่ใดเลย (RIR = 0% จากข้อ 3.1-3.2) และคู่ที่ M3 แยกได้ "
                   "ทั้ง 9 คู่อยู่ที่อันดับ 500 ลงไป รายชื่อและลำดับ 50 อันดับแรก "
                   "จึงเหมือน M1 ทุกตำแหน่ง Overlap = 100% เป็นผลที่คาดไว้ล่วงหน้า "
                   "ไม่ใช่หลักฐานว่า M3 ไม่มีผล — ตัวชี้วัดที่ตอบคำถามของ M3 คือ "
                   "Tie Resolution Rate และ Rank Inversion Rate ในตาราง 1"),
            "M2": ("M2 เปลี่ยนน้ำหนักของทุกคู่ ไม่ใช่เฉพาะคู่ที่เสมอ จึงสลับรายชื่อ "
                   "ได้จริง ค่า Overlap ที่ต่ำกว่า 100% สะท้อนว่า M2 เป็นการเปลี่ยน "
                   "เกณฑ์คัดเลือก ไม่ใช่การเปลี่ยนกฎตัดเสมอ"),
            "no_tie_group_straddles_k": ("ถ้าไม่มีกลุ่มเสมอคร่อมตำแหน่ง K สมาชิกของ "
                                         "รายชื่อจะไม่เปลี่ยนแม้ลำดับภายในจะต่าง "
                                         "ค่า Overlap จึงตีความได้ตรงไปตรงมา"),
        },
    }

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("เขียน {}".format(OUT))
    print(json.dumps(comparisons, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
