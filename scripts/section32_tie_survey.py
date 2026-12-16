# -*- coding: utf-8 -*-
"""
ขั้นตอน 3.2 — สำรวจคะแนนเสมอในคลังอนุพันธ์ ตาม FixSORA_RSPI_Chapter3.pdf หน้า 5

เอกสารสั่งให้นับสี่อย่าง
    1. จำนวนกลุ่มที่ D ซ้ำ
    2. จำนวนสารในกลุ่มเหล่านี้
    3. จำนวนคู่ที่ D เท่ากัน
    4. จำนวนคู่ที่ D เท่ากันแต่ C ต่างกัน
และให้ "ตรวจยอดหลังเตรียมข้อมูลใหม่" เทียบกับ 3,322 ตัวตามรายงานเดิม

พร้อมกันนั้นคำนวณตัวชี้วัดหน้า 6 ที่ไม่ต้องรอ docking ชุดที่สอง คือ Tie Rate,
Tie Resolution Rate และ Rank Inversion Rate เพื่อเติมตาราง 1 หน้า 8

🔴 ข้อจำกัดที่ต้องอ่านคู่กับตัวเลขทุกตัวในไฟล์นี้
----------------------------------------------------------------------
ใช้ผลรอบที่ 1 (craf_model + vegfr2_4asd) เพราะเป็นข้อมูล docking ชุดเดียวที่มี
โครงสร้างชุดที่สอง (craf_9o0v) ยังไม่ได้ dock โครงสร้างของคะแนนเสมอขึ้นกับชุด
อ้างอิงของแต่ละตัวรับโดยตรง จึงต้องรันสคริปต์นี้ซ้ำกับข้อมูลชุดที่สองเมื่อมีผล

อ่านอย่างเดียว ไม่แก้ไฟล์ผลรอบแรก — ตรวจ SHA256 ซ้ำหลังอ่านเสร็จ

    python -X utf8 scripts/section32_tie_survey.py
"""

from __future__ import annotations

import collections
import csv
import hashlib
import itertools
import json
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rank_methods import (  # noqa: E402
    METHOD_KEYS,
    percentile_exact,
    rank_inversion_rate,
    tie_rate,
    tie_resolution_rate,
)

RANKING = ROOT / "data" / "processed" / "ranking.csv"
SUMMARY = ROOT / "data" / "processed" / "ranking_summary.json"
OUT = ROOT / "data" / "processed" / "section_3_2_tie_survey.json"

EXPECTED_LIBRARY_SIZE = 3322


def main() -> int:
    if not RANKING.exists():
        print("ไม่พบ {} — ต้องรัน rank_results ก่อน".format(RANKING))
        return 1

    sha_before = hashlib.sha256(RANKING.read_bytes()).hexdigest()
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    n_ref = {"C": int(summary["n_reference_craf"]), "V": int(summary["n_reference_vegfr2"])}

    with RANKING.open(encoding="utf-8-sig") as fh:
        all_rows = list(csv.DictReader(fh))
    rows = [r for r in all_rows if r["source"] == "legacy_import"]

    excluded = collections.Counter(r["source"] for r in all_rows if r["source"] != "legacy_import")

    recs = []
    for r in rows:
        recs.append({
            "molecule_id": r["molecule_id"],
            "inchikey": r["inchikey"],
            "C": percentile_exact(r["percentile_craf"], n_ref["C"]),
            "V": percentile_exact(r["percentile_vegfr2"], n_ref["V"]),
            "round1_rank": int(r["rank"]),
            "passes": r["passes"] == "1",
        })

    n = len(recs)
    data_check = {
        "rows_in_ranking_csv": len(all_rows),
        "rows_with_source_legacy_import": n,
        "excluded_by_source": dict(excluded),
        "expected_library_size_from_previous_report": EXPECTED_LIBRARY_SIZE,
        "matches_previous_report": n == EXPECTED_LIBRARY_SIZE,
        "duplicate_molecule_ids": len(recs) - len({r["molecule_id"] for r in recs}),
        "duplicate_inchikeys": len(recs) - len({r["inchikey"] for r in recs}),
        "rows_missing_either_score": sum(
            1 for r in rows if not r["affinity_craf"] or not r["affinity_vegfr2"]),
        "note": ("ranking.csv มีเฉพาะสารที่มีคะแนนครบทั้งสองเป้าหมายอยู่แล้ว "
                 "สารที่ขาดคะแนนถูกคัดออกตั้งแต่ขั้น rank_results จึงไม่ปรากฏที่นี่ "
                 "ไม่ได้แทนค่าขาดด้วยศูนย์"),
    }

    # --- ข้อ 1-4 ที่เอกสารสั่งโดยตรง: นับบน D ----------------------------
    byD = collections.defaultdict(list)
    for r in recs:
        byD[r["C"] - r["V"]].append(r)
    tied_groups = [g for g in byD.values() if len(g) > 1]
    n_in_groups = sum(len(g) for g in tied_groups)
    pairs_equal_D = sum(len(g) * (len(g) - 1) // 2 for g in tied_groups)

    resolvable = []
    for g in tied_groups:
        for a, b in itertools.combinations(g, 2):
            if a["C"] != b["C"]:
                hi, lo = (a, b) if a["C"] > b["C"] else (b, a)
                resolvable.append({
                    "D": float(a["C"] - a["V"]),
                    "higher_C": {"molecule_id": hi["molecule_id"],
                                 "C": float(hi["C"]), "V": float(hi["V"]),
                                 "round1_rank": hi["round1_rank"], "passes": hi["passes"]},
                    "lower_C": {"molecule_id": lo["molecule_id"],
                                "C": float(lo["C"]), "V": float(lo["V"]),
                                "round1_rank": lo["round1_rank"], "passes": lo["passes"]},
                    "both_in_region_C_lt_V": hi["C"] < hi["V"] and lo["C"] < lo["V"],
                })
    resolvable.sort(key=lambda p: min(p["higher_C"]["round1_rank"], p["lower_C"]["round1_rank"]))

    counts_the_document_asks_for = {
        "n_groups_with_duplicate_D": len(tied_groups),
        "n_molecules_in_those_groups": n_in_groups,
        "pct_molecules_in_those_groups": round(100.0 * n_in_groups / n, 3),
        "n_pairs_with_equal_D": pairs_equal_D,
        "n_pairs_with_equal_D_and_differing_C": len(resolvable),
        "largest_group_size": max((len(g) for g in tied_groups), default=1),
        "group_size_histogram": dict(sorted(
            collections.Counter(len(g) for g in tied_groups).items())),
    }

    # --- ตัวชี้วัดหน้า 6 ที่คำนวณได้โดยไม่ต้องรอ docking ชุดที่สอง --------
    per_method = {}
    for m in ("M1", "M2", "M3"):
        keyfn = METHOD_KEYS[m]
        groups = collections.Counter(keyfn(r["C"], r["V"]) for r in recs)
        tg = {k: c for k, c in groups.items() if c > 1}
        per_method[m] = {
            "n_distinct_scores": len(groups),
            "n_tie_groups": len(tg),
            "n_molecules_in_tie_groups": sum(tg.values()),
            "n_tied_pairs_unordered": sum(c * (c - 1) // 2 for c in tg.values()),
            "tie_rate_pct": tie_rate(recs, m),
        }

    comparisons = {}
    for m in ("M2", "M3"):
        comparisons[m + "_vs_M1"] = {
            "tie_resolution": tie_resolution_rate(recs, m),
            "rank_inversion": rank_inversion_rate(recs, m),
        }

    # --- ตัวตัดเสมอที่ไปป์ไลน์ใช้อยู่จริงในวันนี้ ------------------------
    # src/rank.py::rspi_ordered บวกพจน์จิ๋ว (2·[C≥V] − 1)·max(C,V)/1e6 เข้ากับ D
    # ถือเป็นกฎตัดเสมอที่ผลรอบที่ 1 ใช้ไปแล้ว จึงต้องเทียบกับ M3 ให้ชัด
    def eps_ordered(r):
        sign = 1 if r["C"] >= r["V"] else -1
        return sign * float(max(r["C"], r["V"])) / 1e6

    agree = 0
    for p in resolvable:
        hi = next(r for r in recs if r["molecule_id"] == p["higher_C"]["molecule_id"])
        lo = next(r for r in recs if r["molecule_id"] == p["lower_C"]["molecule_id"])
        if float(hi["C"] - hi["V"]) + eps_ordered(hi) > float(lo["C"] - lo["V"]) + eps_ordered(lo):
            agree += 1

    # ตัวเลขใน docstring ของ rspi_ordered อ้าง 1,244/3,323 = 37.4% ตรวจว่าวัดจากอะไร
    dup_rounded = sum(c for c in collections.Counter(
        r["rspi"] for r in rows).values() if c > 1)

    existing = {
        "function": "src/rank.py::rspi_ordered",
        "formula": "D + (2*[C >= V] - 1) * max(C, V) / 1e6",
        "used_by": "src/rank_results.py:306 — จึงเป็นกฎที่ผลรอบที่ 1 ใช้ไปแล้ว",
        "n_resolvable_pairs": len(resolvable),
        "n_where_it_agrees_with_M3": agree,
        "why_it_disagrees": (
            "พจน์ตัดเสมอมีเครื่องหมายกลับด้านเมื่อ C < V คือกลายเป็น −max(C,V)/1e6 = −V/1e6 "
            "เมื่อ D เท่ากัน C ที่สูงกว่าย่อมมาคู่กับ V ที่สูงกว่า พจน์จึงยิ่งติดลบ "
            "ทำให้สารที่ C สูงกว่าได้อันดับแย่ลง ตรงข้ามกับกติกาของ M3 "
            "ในบริเวณ C >= V ทิศทางถูกต้อง แต่บริเวณนั้นไม่มีคู่ที่แยกได้เลยสักคู่"),
        "docstring_figure_check": {
            "docstring_claims": "1,244 / 3,323 = 37.4% ชนกันเป๊ะ ลดเหลือ 7.8%",
            "n_tied_on_reported_2dp_rspi": dup_rounded,
            "pct_tied_on_reported_2dp_rspi": round(100.0 * dup_rounded / n, 1),
            "n_tied_on_exact_D": n_in_groups,
            "pct_tied_on_exact_D": round(100.0 * n_in_groups / n, 1),
            "n_in_identical_CV_cell": per_method["M3"]["n_molecules_in_tie_groups"],
            "pct_in_identical_CV_cell": round(
                100.0 * per_method["M3"]["n_molecules_in_tie_groups"] / n, 1),
            "finding": (
                "ตัวเลข 37.4% ทำซ้ำได้เฉพาะเมื่อนับบน rspi ที่ปัดเหลือ 2 ตำแหน่งแล้ว "
                "ไม่ใช่ค่าเต็มที่การเรียงใช้จริง ส่วนตัวเลข 7.8% ตรงกับขีดจำกัดค่าเต็ม "
                "ทั้งสองจึงเป็นคนละความละเอียดกัน และไม่ควรอ่านเป็นคู่ก่อน/หลัง "
                "ค่าก่อนที่ถูกต้องคือ 8.4% ตัวตัดเสมอจึงมีผลได้มากที่สุด 0.6 จุด ไม่ใช่ 29.6 จุด"),
        },
    }

    sha_after = hashlib.sha256(RANKING.read_bytes()).hexdigest()
    if sha_after != sha_before:
        print("ranking.csv เปลี่ยนระหว่างการอ่าน — ยกเลิก")
        return 2

    out = {
        "section": "3.2 สำรวจคะแนนเสมอในคลังอนุพันธ์",
        "specification": "FixSORA_RSPI_Chapter3.pdf (16 ธ.ค. 2026) หน้า 5 ข้อ 3.2 และหน้า 6",
        "source_file": "data/processed/ranking.csv",
        "source_sha256": sha_before,
        "source_unmodified_after_read": True,
        "docking_round": 1,
        "receptors": {"craf": summary["receptor_craf"], "vegfr2": summary["receptor_vegfr2"]},
        "limitation": ("ผลนี้ผูกกับชุดอ้างอิงของตัวรับรอบที่ 1 ต้องรันซ้ำกับข้อมูล"
                       "ชุดที่สองเมื่อ craf_9o0v ถูก dock แล้ว"),
        "methods": {"M1": "C - V", "M2": "0.6C - 0.4V", "M3": "lexicographic (C - V, C)"},
        "precision": {
            "n_reference_craf": n_ref["C"],
            "n_reference_vegfr2": n_ref["V"],
            "grid_step_craf_pct": 100.0 / (2 * n_ref["C"]),
            "grid_step_vegfr2_pct": 100.0 / (2 * n_ref["V"]),
            "note": ("เปอร์เซ็นไทล์ใน ranking.csv ปัดเหลือ 2 ตำแหน่ง แต่การเรียงใช้ค่าเต็ม "
                     "จึงย้อนค่าจริงด้วย percentile_exact() ก่อนนับเสมอ ตามที่เอกสารหน้า 2 "
                     "สั่งให้ใช้ค่าก่อนปัดเศษ"),
        },
        "data_check": data_check,
        "counts_the_document_asks_for": counts_the_document_asks_for,
        "per_method_tie_structure": per_method,
        "existing_tie_breaker_in_pipeline": existing,
        "method_comparisons": comparisons,
        "pairs_M3_reorders": {
            "n": len(resolvable),
            "all_lie_in_region_C_lt_V": all(p["both_in_region_C_lt_V"] for p in resolvable)
                                        if resolvable else None,
            "best_round1_rank_involved": min(
                (min(p["higher_C"]["round1_rank"], p["lower_C"]["round1_rank"])
                 for p in resolvable), default=None),
            "n_touching_the_passing_set": sum(
                1 for p in resolvable
                if p["higher_C"]["passes"] or p["lower_C"]["passes"]),
            "pairs": resolvable,
        },
    }

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("เขียน {}".format(OUT))
    print(json.dumps({k: out[k] for k in
                      ("data_check", "counts_the_document_asks_for",
                       "per_method_tie_structure", "method_comparisons")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
