# -*- coding: utf-8 -*-
"""
ขั้นตอน 3.4–3.5 — ความสอดคล้องกับข้อมูลฤทธิ์ยับยั้ง และความไม่แน่นอน

เอกสาร FixSORA_RSPI_Chapter3.pdf (16 ธ.ค. 2026)

หน้า 5 ข้อ 3.4
    ใช้สารที่มีข้อมูล IC₅₀ ครบทั้งสองเป้าหมาย 43 ตัวตามรายงานเดิม
    คำนวณสหสัมพันธ์ตามหน้า 7 แยกจากการวิเคราะห์คลังอนุพันธ์

หน้า 7
    1. ΔpIC₅₀ = pIC₅₀(C-RAF) − pIC₅₀(VEGFR2)
    2. ρ = Corr[Rank(S), Rank(ΔpIC₅₀)] ใช้อันดับเฉลี่ยเมื่อเสมอจริง
       และไม่นำ InChIKey มาตัดสินอันดับสำหรับการคำนวณนี้
    3. Kendall's τ-b เป็นตัวชี้วัดเสริม
    4. สุ่มสารคืนตัวอย่าง 100,000 รอบด้วย seed 42 ใช้ดัชนีสารเดียวกันทุกวิธี
       ในแต่ละรอบ รายงานช่วง 95% ของ ρ รายวิธี สำหรับผลต่างสองคู่ใช้ Bonferroni
       ที่ระดับรวม 0.05 จึงใช้ช่วง 97.5% ต่อคู่ (เปอร์เซ็นไทล์ 1.25 และ 98.75)

หน้า 5 ข้อ 3.5
    รายงานช่วงความเชื่อมั่นและจำนวนรอบที่คำนวณสหสัมพันธ์ไม่ได้

🔴 คำแปลผลที่กำหนดไว้ล่วงหน้า — เขียนก่อนรันสคริปต์นี้
----------------------------------------------------------------------
M1 กับ M3 ต่างกันเฉพาะคู่ที่ D เท่ากันแต่ C ต่างกัน ข้อ 3.2 วัดแล้วว่าในคลัง
3,322 ตัวมีเพียง 9 คู่ และทุกคู่อยู่ที่อันดับ 500 ลงไป ถ้าไม่มีสารจากคู่เหล่านั้น
อยู่ในชุด 43 ตัวนี้ Δρ(M3 − M1) จะเป็นศูนย์พอดี **โดยโครงสร้าง ไม่ใช่โดยบังเอิญ**
ค่าที่ใกล้ศูนย์จึงไม่ใช่หลักฐานว่า M3 ด้อยกว่า
ดู docs/บทที่3_ส่วนเพิ่มเติม.md ข้อ 1

ความละเอียดของเปอร์เซ็นไทล์
----------------------------------------------------------------------
ค่าที่ได้จาก load_scored_validation() เป็นผลของ 100 × (W + 0.5T) / Nref ตรง ๆ
ยังไม่ผ่านการปัดเพื่อแสดงผล สองสารที่ค่าเท่ากันทางคณิตศาสตร์จึงได้ float
ตัวเดียวกันเป๊ะ การแปลงเป็น Fraction จากค่า float นั้นจึงรักษาโครงสร้างคู่เสมอ
ไว้ครบ ไม่ต้อง snap กลับเข้ากริดเหมือนกรณีที่อ่านจาก ranking.csv

    python -X utf8 scripts/section34_35_activity_agreement.py
"""

from __future__ import annotations

import json
import sqlite3
import sys
from contextlib import closing
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import kendalltau, rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.db import load_config  # noqa: E402
from src.evaluate import load_scored_validation, read_validation_csv  # noqa: E402
from src.rank_methods import rank_by  # noqa: E402
from src.rank_results import _receptor_for_target  # noqa: E402

OUT = ROOT / "data" / "processed" / "section_3_4_3_5_activity_agreement.json"
EXPECTED_N = 43
CHUNK = 10_000


def rank_rows(score_matrix: np.ndarray) -> np.ndarray:
    """อันดับเฉลี่ยตามแถว — ค่ามากได้เลขอันดับมาก ตามที่เอกสารหน้า 7 กำหนด"""
    return rankdata(score_matrix, method="average", axis=-1)


def pearson_of_ranks(rx: np.ndarray, ry: np.ndarray) -> np.ndarray:
    """
    ρ = Pearson ระหว่างอันดับ คืน nan เมื่อด้านใดด้านหนึ่งไม่มีความแปรปรวน

    กรณีนั้นเกิดได้จริงเมื่อการสุ่มคืนตัวอย่างหยิบสารตัวเดียวซ้ำทั้งรอบ
    หรือหยิบเฉพาะสารที่คะแนนเสมอกันหมด เอกสารข้อ 3.5 สั่งให้นับรอบเหล่านี้แยก
    """
    rx = rx - rx.mean(axis=-1, keepdims=True)
    ry = ry - ry.mean(axis=-1, keepdims=True)
    denom = np.sqrt((rx ** 2).sum(axis=-1) * (ry ** 2).sum(axis=-1))
    return np.divide((rx * ry).sum(axis=-1), denom,
                     out=np.full_like(denom, np.nan), where=denom > 0)


def main() -> int:
    config = load_config("config/config.yaml")
    analysis = config["analysis"]
    draws = int(analysis["bootstrap_rounds_chapter3"])
    seed = int(analysis["bootstrap_seed"])
    family_alpha = float(analysis["chapter3_family_alpha"])
    n_comparisons = int(analysis["chapter3_comparisons"])

    # Bonferroni: ระดับรวม 0.05 หาร 2 คู่ ได้ 0.025 ต่อคู่ จึงเป็นช่วง 97.5%
    per_pair_alpha = family_alpha / n_comparisons
    lo_pct = 100.0 * per_pair_alpha / 2.0          # 1.25
    hi_pct = 100.0 - lo_pct                        # 98.75

    db = Path(config["paths"]["database"]).resolve()
    validation = read_validation_csv("data/processed/validation_set.csv")
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        rows = load_scored_validation(
            SimpleNamespace(conn=conn), config, validation,
            _receptor_for_target(config, "CRAF"), _receptor_for_target(config, "VEGFR2"),
            held_out_keys={r["inchikey"] for r in validation},
        )

    strict = sorted((r for r in rows if r["strict"]), key=lambda r: r["inchikey"])
    n = len(strict)
    if n < 3:
        print("ต้องมีสาร strict อย่างน้อย 3 ตัว — มี {}".format(n))
        return 1

    recs = [{
        "molecule_id": r.get("ligand_id") or r["inchikey"],
        "inchikey": r["inchikey"],
        "C": Fraction(float(r["percentile_craf"])),
        "V": Fraction(float(r["percentile_vegfr2"])),
    } for r in strict]
    measured = np.array([float(r["delta_pIC50"]) for r in strict], dtype=float)

    # --- Rank(S) ของแต่ละวิธี ไม่ใช้ InChIKey ตัดสิน ----------------------
    ordinals = {}
    tie_info = {}
    for m in ("M1", "M2", "M3"):
        ranked = rank_by(recs, m, average_ties=True)
        by_key = {r["inchikey"]: float(r["rank_s"]) for r in ranked}
        ordinals[m] = np.array([by_key[r["inchikey"]] for r in recs], dtype=float)
        groups = {}
        for r in ranked:
            groups.setdefault(r["_key"], []).append(r["inchikey"])
        tied = [g for g in groups.values() if len(g) > 1]
        tie_info[m] = {
            "n_distinct_scores": len(groups),
            "n_tie_groups": len(tied),
            "n_molecules_tied": sum(len(g) for g in tied),
            "tied_groups": tied,
        }

    # ตรวจว่าการใช้ ordinal แทนคะแนนดิบไม่เปลี่ยนอันดับของ M1 และ M2
    raw = {"M1": np.array([float(r["C"] - r["V"]) for r in recs]),
           "M2": np.array([float(Fraction(3, 5) * r["C"] - Fraction(2, 5) * r["V"])
                           for r in recs])}
    for m, vals in raw.items():
        assert np.array_equal(rankdata(ordinals[m], method="average"),
                              rankdata(vals, method="average")), m

    identical_orderings = {
        "M1_equals_M3": bool(np.array_equal(rankdata(ordinals["M1"], method="average"),
                                            rankdata(ordinals["M3"], method="average"))),
        "M1_equals_M2": bool(np.array_equal(rankdata(ordinals["M1"], method="average"),
                                            rankdata(ordinals["M2"], method="average"))),
    }

    # --- ค่าจุดของ ρ และ τ-b ---------------------------------------------
    # ทำไมไม่เรียก scipy.stats.spearmanr ทั้งที่เรียกได้
    # ----------------------------------------------------------------
    # pearson_of_ranks() ข้างบนใช้เฉพาะการคูณทีละตัวกับการบวก จึงไม่พึ่ง BLAS
    # และให้ผลเหมือนกันไม่ว่าจะเรียก Python แบบ activate environment หรือไม่
    # ตรวจไขว้ด้วย statistics.correlation ซึ่งเป็นไพทอนล้วน เป็นการตรวจที่เป็นอิสระ
    # จาก numpy ทั้งก้อน
    #
    # หมายเหตุประวัติ: เคยเข้าใจผิดว่า BLAS ของเครื่องนี้พัง เพราะเรียก python.exe
    # ด้วยพาธเต็มโดยไม่ activate environment ทำให้ MKL หา libiomp5md.dll ไม่เจอ
    # แล้วโพรเซสจบด้วย 0xC06D007F โดยไม่มี traceback เมื่อ activate แล้วใช้ได้ปกติ
    # รายละเอียด: docs/บทที่3_ส่วนเพิ่มเติม.md หัวข้อ "วิธีเรียกใช้สคริปต์"
    import statistics

    ry_point = rankdata(measured, method="average")
    point = {}
    for m in ("M1", "M2", "M3"):
        rx_point = rankdata(ordinals[m], method="average")
        rho = float(pearson_of_ranks(rx_point, ry_point))
        cross_check = statistics.correlation(rx_point.tolist(), ry_point.tolist())
        assert abs(rho - cross_check) < 1e-12, (m, rho, cross_check)
        kt = kendalltau(ordinals[m], measured, variant="b")
        point[m] = {
            "spearman_rho": rho,
            "spearman_rho_cross_check_pure_python": cross_check,
            "kendall_tau_b": float(kt.statistic),
            "kendall_p_value": float(kt.pvalue),
        }

    # --- bootstrap แบบจับคู่ ดัชนีเดียวกันทุกวิธี --------------------------
    rng = np.random.default_rng(seed)
    boot = {m: np.empty(draws, dtype=float) for m in ("M1", "M2", "M3")}
    done = 0
    while done < draws:
        size = min(CHUNK, draws - done)
        idx = rng.integers(n, size=(size, n))
        ry = rank_rows(measured[idx])
        for m in ("M1", "M2", "M3"):
            boot[m][done:done + size] = pearson_of_ranks(rank_rows(ordinals[m][idx]), ry)
        done += size

    methods_out = {}
    for m in ("M1", "M2", "M3"):
        b = boot[m]
        ok = np.isfinite(b)
        methods_out[m] = {
            **point[m],
            "bootstrap_ci95": [float(x) for x in np.percentile(b[ok], [2.5, 97.5])],
            "bootstrap_median": float(np.median(b[ok])),
            "n_rounds_undefined": int(draws - int(ok.sum())),
            "pct_rounds_undefined": round(100.0 * (draws - int(ok.sum())) / draws, 4),
            "tie_structure_in_panel": {k: v for k, v in tie_info[m].items()
                                       if k != "tied_groups"},
        }

    # --- ตาราง 3: ผลต่างของสหสัมพันธ์แบบจับคู่ ----------------------------
    pairs_out = {}
    for label, a, b_ in (("M3_minus_M1", "M3", "M1"), ("M3_minus_M2", "M3", "M2")):
        diff = boot[a] - boot[b_]
        ok = np.isfinite(diff)
        delta_point = point[a]["spearman_rho"] - point[b_]["spearman_rho"]
        ci = [float(x) for x in np.percentile(diff[ok], [lo_pct, hi_pct])]
        if ci[0] > 0:
            verdict = "ช่วงอยู่เหนือศูนย์ทั้งหมด — {} สูงกว่า {}".format(a, b_)
        elif ci[1] < 0:
            verdict = "ช่วงอยู่ใต้ศูนย์ทั้งหมด — {} ต่ำกว่า {}".format(a, b_)
        elif ci == [0.0, 0.0] and delta_point == 0.0:
            verdict = ("ผลต่างเป็นศูนย์พอดีทุกรอบ — สองวิธีจัดอันดับสารชุดนี้เหมือนกัน"
                       "ทุกตัว รายงานข้อเท็จจริงนี้โดยตรงตามเอกสารหน้า 7")
        else:
            verdict = "ช่วงครอบคลุมศูนย์ — ยังสรุปทิศทางความแตกต่างไม่ได้"
        pairs_out[label] = {
            "delta_rho_point": delta_point,
            "ci_per_pair": ci,
            "ci_level_pct": round(100.0 * (1 - per_pair_alpha), 2),
            "percentiles_used": [lo_pct, hi_pct],
            "n_rounds_undefined": int(draws - int(ok.sum())),
            "n_rounds_exactly_zero": int(np.count_nonzero(diff[ok] == 0.0)),
            "verdict": verdict,
        }

    out = {
        "sections": ["3.4 ตรวจสอบกับข้อมูลฤทธิ์ยับยั้ง", "3.5 วิเคราะห์ความไม่แน่นอน"],
        "specification": "FixSORA_RSPI_Chapter3.pdf (16 ธ.ค. 2026) หน้า 5 และ 7",
        "panel": {
            "source": "data/processed/validation_set.csv",
            "n_strict_used": n,
            "expected_from_previous_report": EXPECTED_N,
            "matches_previous_report": n == EXPECTED_N,
            "delta_definition": "delta_pIC50 = pIC50(C-RAF) - pIC50(VEGFR2)",
            "delta_definition_matches_document": True,
            "note": ("สารที่ข้อมูลขัดกันเองถูกตัดออกด้วยธง strict ตั้งแต่ขั้น "
                     "validation_set ไม่ได้ตัดในสคริปต์นี้"),
            "held_out": ("ส่งทุก inchikey ของชุดตรวจเป็น held_out_keys จึงไม่ถูกใช้"
                         "เป็นสารอ้างอิงคำนวณเปอร์เซ็นไทล์ของตัวเอง"),
        },
        "receptors": {"craf": _receptor_for_target(config, "CRAF"),
                      "vegfr2": _receptor_for_target(config, "VEGFR2")},
        "docking_round": 1,
        "limitation": ("ชุด 43 ตัวนี้เป็นการวิเคราะห์เชิงสำรวจ ยังไม่ใช่ชุดยืนยันอิสระ "
                       "ตามที่เอกสารหน้า 7 ระบุเอง และผูกกับตัวรับรอบที่ 1"),
        "bootstrap": {
            "draws": draws,
            "seed": seed,
            "paired": True,
            "shared_indices_across_methods": True,
            "config_key": "analysis.bootstrap_rounds_chapter3",
            "bonferroni": {
                "family_alpha": family_alpha,
                "n_comparisons": n_comparisons,
                "per_pair_alpha": per_pair_alpha,
                "per_pair_ci_pct": round(100.0 * (1 - per_pair_alpha), 2),
                "percentiles": [lo_pct, hi_pct],
            },
        },
        "identical_orderings_on_this_panel": identical_orderings,
        "table2_agreement_with_activity": methods_out,
        "table3_paired_correlation_differences": pairs_out,
        "tie_groups_detail": {m: tie_info[m]["tied_groups"] for m in tie_info},
    }

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("เขียน {}".format(OUT))
    print(json.dumps({"panel": out["panel"],
                      "identical_orderings_on_this_panel": identical_orderings,
                      "table2": methods_out,
                      "table3": pairs_out}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
