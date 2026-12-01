# -*- coding: utf-8 -*-
"""
rspi_alpha.py — RSPI แบบถ่วงน้ำหนัก และการวัดจุดอ่อนของสูตรเดิมเป็นตัวเลข

ที่มา — คอมเมนต์อาจารย์ที่ปรึกษา 30 พ.ย. 2569
---------------------------------------------------------------------------
สูตรที่ประกาศไว้ในข้อเสนอโครงการข้อ 6.3.3 คือ

    RSPI = percentile_CRAF - percentile_VEGFR2

จุดอ่อนที่อาจารย์ชี้ถูกต้อง: คู่ (90, 80) กับ (30, 20) ได้ RSPI = 10 เท่ากัน
ทั้งที่ตัวแรกจับ C-RAF ได้ดีกว่ามาก เพราะการใช้ "ผลต่าง" ให้น้ำหนัก
สองเป้าหมายเท่ากัน (0.5 ต่อ 0.5) คู่ที่เลื่อนขึ้นพร้อมกันจึงหักล้างกันพอดี

🔴 ทางแก้ที่เสนอในที่ประชุมทำให้อันดับกลับทาง
---------------------------------------------------------------------------
ข้อเสนอคือหารด้วยเปอร์เซ็นไทล์ VEGFR2

    RSPI' = (P_CRAF - P_VEGFR2) / P_VEGFR2 = P_CRAF / P_VEGFR2 - 1

ซึ่งเท่ากับจัดอันดับด้วย *อัตราส่วน* P_CRAF ต่อ P_VEGFR2 ยิ่ง P_VEGFR2
เล็กยิ่งได้เปรียบ โดยไม่สนว่า P_CRAF สูงจริงหรือไม่

    (90, 80) -> 0.125    อันดับ 3
    (50, 40) -> 0.250    อันดับ 2
    (30, 20) -> 0.500    อันดับ 1

ผลคือโมเลกุลที่จับ C-RAF แย่ที่สุดขึ้นมาเป็นอันดับหนึ่ง ตรงข้ามกับที่ต้องการ
อาจารย์บอกเองว่าเป็นการเดาและให้ลองคำนวณดูก่อน ตัวเลขข้างบนคือผลนั้น

สูตรที่ใช้แทน
---------------------------------------------------------------------------
    RSPI(alpha) = alpha * P_CRAF - (1 - alpha) * P_VEGFR2     โดย 0.5 <= alpha <= 1

ข้อดีสามข้อ

1. **alpha = 0.5 ให้อันดับเหมือนสูตรเดิมเป๊ะ** เพราะ 0.5 * (P_C - P_V)
   คือสูตรเดิมหารสอง ซึ่งเป็นการแปลงแบบเพิ่มทางเดียว อันดับจึงไม่เปลี่ยน
   สูตรเดิมกลายเป็นกรณีเฉพาะของสูตรใหม่ ไม่ได้ทิ้งงานที่ทำมาแล้ว
2. มีพารามิเตอร์ตัวเดียว อธิบายบนเวทีได้ในหนึ่งประโยค
3. ชื่อ RSPI มีคำว่า Preference อยู่แล้ว alpha คือค่าความเอนเอียงที่เรายอมรับ
   ซึ่งสูตรเดิมตั้งไว้ที่ 0.5 แบบไม่ได้ประกาศ การทำให้เห็นชัดเป็นการปรับปรุง
   เชิงแนวคิด ไม่ใช่แค่เปลี่ยนเลข

🔴 ความซื่อตรง — ห้ามเปลี่ยนสูตรเงียบ ๆ แล้วรายงานเฉพาะสูตรใหม่
---------------------------------------------------------------------------
สูตร RSPI ถูกประกาศไว้ล่วงหน้าแล้ว การเปลี่ยนหลังเห็นผลคือการเลือกเกณฑ์
ที่ทำให้ผลออกมาสวย จึงต้องรายงานแบบนี้เสมอ

    ผลหลัก  RSPI เดิม (alpha = 0.5) ตามที่ประกาศไว้
    ผลรอง   RSPI(alpha) ในฐานะ sensitivity analysis พร้อมกราฟ rho(alpha)

เสนอ alpha ใหม่เป็นสูตรที่แนะนำสำหรับงานต่อไป เฉพาะเมื่อมันชนะ alpha = 0.5
ออกนอกช่วงความเชื่อมั่น

ใช้งาน
---------------------------------------------------------------------------
    python -m src.cli rspi-alpha
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import SetupError

# ช่วงของ alpha ที่ยอมรับ
#   ต่ำกว่า 0.5 = ให้น้ำหนัก VEGFR2 มากกว่า C-RAF ซึ่งขัดกับเป้าหมายของงาน
#   สูงกว่า 1   = สัมประสิทธิ์ของ VEGFR2 เป็นบวก คือยิ่งจับ VEGFR2 แน่นยิ่งดี
ALPHA_MIN = 0.5
ALPHA_MAX = 1.0

# ค่าเริ่มต้นของการกวาด — ตามเอกสารแผนปรับงาน 30 พ.ย. 2569
DEFAULT_ALPHAS = [round(0.50 + 0.05 * i, 2) for i in range(9)]   # 0.50 ... 0.90


# ===========================================================================
# สูตร
# ===========================================================================

def rspi_alpha(alpha: float, percentile_craf: float, percentile_vegfr2: float) -> float:
    """
    RSPI แบบถ่วงน้ำหนัก

    alpha = 0.5 ให้ค่าเท่ากับสูตรเดิมหารสอง จึงให้อันดับเดียวกันเสมอ
    """
    a = float(alpha)
    if not (ALPHA_MIN <= a <= ALPHA_MAX):
        raise ValueError(
            "alpha ต้องอยู่ระหว่าง {} ถึง {} — ได้ {}\n"
            "  ต่ำกว่า {} คือให้น้ำหนัก VEGFR2 มากกว่า C-RAF ซึ่งขัดกับเป้าหมาย\n"
            "  สูงกว่า {} ทำให้การจับ VEGFR2 แน่นขึ้นกลายเป็นข้อดี"
            .format(ALPHA_MIN, ALPHA_MAX, alpha, ALPHA_MIN, ALPHA_MAX))
    return a * float(percentile_craf) - (1.0 - a) * float(percentile_vegfr2)


# ===========================================================================
# วัดจุดอ่อนของสูตรเดิมเป็นตัวเลข
# ===========================================================================

def tie_weakness(
    rows: Sequence[Mapping[str, Any]],
    rspi_tol: float = 2.0,
    craf_gap: float = 20.0,
) -> int:
    """
    นับคู่โมเลกุลที่ RSPI เดิมต่างกันไม่เกิน `rspi_tol`
    แต่เปอร์เซ็นไทล์ C-RAF ต่างกันเกิน `craf_gap`

    นี่คือการแปลงคำติของอาจารย์ให้เป็นผลการทดลองหนึ่งชิ้น
    แทนที่จะเป็นความเห็นลอย ๆ ว่า "สูตรมีจุดอ่อน"

    ใช้สูตรเดิม (ผลต่างตรง ๆ) โดยตั้งใจ เพราะกำลังวัดจุดอ่อนของสูตรนั้น
    """
    pts = [(float(r["percentile_craf"]), float(r["percentile_vegfr2"])) for r in rows]
    vals = [pc - pv for pc, pv in pts]

    n = 0
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            if abs(vals[i] - vals[j]) <= rspi_tol and abs(pts[i][0] - pts[j][0]) > craf_gap:
                n += 1
    return n


def excluded_by_constraint(
    rows: Sequence[Mapping[str, Any]],
    sora_craf: float,
    sora_vegfr2: float,
    top_k: int,
) -> tuple[int, int]:
    """
    ใน K อันดับแรกตาม RSPI เดิม มีกี่ตัวที่เงื่อนไขเทียบซอราเฟนิบตัดออก

    คืน (จำนวนที่ถูกตัด, จำนวนที่ดูทั้งหมด)

    ข้อเสนอข้อ 6.3.5 กำหนดให้กรองด้วยเงื่อนไขก่อนเข้า Pareto โมเลกุลแบบ
    (30, 20) จึงถูกตัดตั้งแต่ก่อนจัดอันดับ จุดอ่อนที่อาจารย์ชี้จึงโผล่เฉพาะ
    ใน baseline แบบ RSPI อย่างเดียว ไม่ใช่ในวิธีหลักของเรา ตัวเลขนี้
    คือหลักฐานของข้อนั้น
    """
    scored = sorted(
        ((float(r["percentile_craf"]) - float(r["percentile_vegfr2"]), r) for r in rows),
        key=lambda t: -t[0])[:int(top_k)]

    n_out = 0
    for _v, r in scored:
        pc, pv = float(r["percentile_craf"]), float(r["percentile_vegfr2"])
        if not (pc >= sora_craf and pv < sora_vegfr2):
            n_out += 1
    return n_out, len(scored)


# ===========================================================================
# เลือก alpha จากข้อมูลจริง
# ===========================================================================

@dataclass
class AlphaPoint:
    alpha: float
    value: float
    lo: float
    hi: float
    n: int


def alpha_sweep(
    rows: Sequence[Mapping[str, Any]],
    alphas: Sequence[float] | None = None,
    rounds: int = 1000,
    seed: int = 42,
) -> list[AlphaPoint]:
    """
    กวาดค่า alpha แล้ววัด Spearman ระหว่าง RSPI(alpha) กับ delta pIC50 ที่วัดจริง

    แต่ละค่ามีช่วงความเชื่อมั่น 95% จาก bootstrap เพื่อให้เห็นว่าความต่าง
    ระหว่าง alpha มีนัยสำคัญจริงหรือเป็นเพียง noise

    🔴 เลือก alpha จากข้อมูล ไม่ใช่เลือกค่าที่ทำให้ผลสวย
    """
    from .evaluate import bootstrap_ci, spearman

    if not rows:
        raise SetupError(
            "ไม่มีข้อมูลชุดตรวจ จึงเลือก alpha จากข้อมูลไม่ได้\n"
            "ขั้นตอนก่อนหน้า: validation-set -> dock -> evaluate")

    use = list(alphas) if alphas else list(DEFAULT_ALPHAS)
    out: list[AlphaPoint] = []
    for k, a in enumerate(use):
        pairs = [(rspi_alpha(a, r["percentile_craf"], r["percentile_vegfr2"]),
                  float(r["delta_pIC50"])) for r in rows]
        iv = bootstrap_ci(pairs, spearman, rounds, seed + k)
        out.append(AlphaPoint(alpha=float(a), value=iv.value, lo=iv.lo, hi=iv.hi,
                              n=len(pairs)))
    return out


def best_alpha(points: Sequence[AlphaPoint]) -> AlphaPoint | None:
    """ค่า alpha ที่ให้ Spearman สูงสุด คืน None ถ้าทุกค่าเป็น nan"""
    ok = [p for p in points if not math.isnan(p.value)]
    return max(ok, key=lambda p: p.value) if ok else None


def beats_baseline(points: Sequence[AlphaPoint]) -> bool:
    """
    alpha ที่ดีที่สุดชนะ alpha = 0.5 ออกนอกช่วงความเชื่อมั่นหรือไม่

    ถ้าไม่ชนะ ห้ามเสนอเป็นสูตรที่แนะนำ ต้องรายงานเป็น sensitivity analysis
    เท่านั้น ตามหลักความซื่อตรงที่อธิบายไว้หัวไฟล์
    """
    base = next((p for p in points if abs(p.alpha - 0.5) < 1e-9), None)
    top = best_alpha(points)
    if base is None or top is None or abs(top.alpha - base.alpha) < 1e-9:
        return False
    return top.value > base.hi


# ===========================================================================
# รายงาน
# ===========================================================================

@dataclass
class AlphaReport:
    points: list[AlphaPoint]
    n_tie_pairs: int = 0
    n_excluded: int = 0
    n_top_checked: int = 0
    n_candidates: int = 0
    sora_craf: float = 0.0
    sora_vegfr2: float = 0.0
    recommend: bool = False

    def summary(self) -> str:
        L = ["RSPI แบบถ่วงน้ำหนัก และจุดอ่อนของสูตรเดิม", ""]
        L += ["  RSPI(alpha) = alpha x %C-RAF - (1 - alpha) x %VEGFR2", ""]

        L += ["จุดอ่อนของสูตรเดิมวัดเป็นตัวเลขแล้ว", ""]
        L.append("  {:<52}{:>8,}".format(
            "คู่ที่ RSPI ต่างกันไม่เกิน 2 แต่ %C-RAF ต่างเกิน 20", self.n_tie_pairs))
        L.append("  {:<52}{:>8,}".format("จากผู้สมัครทั้งหมด", self.n_candidates))
        L.append("  {:<52}{:>5,} / {}".format(
            "ใน K อันดับแรกตาม RSPI ที่เงื่อนไขตัดออก",
            self.n_excluded, self.n_top_checked))
        L += ["",
              "  เงื่อนไขเทียบซอราเฟนิบกรองโมเลกุลแบบ (30, 20) ออกก่อนจัดอันดับอยู่แล้ว",
              "  จุดอ่อนนี้จึงโผล่เฉพาะใน baseline แบบ RSPI อย่างเดียว ไม่ใช่ในวิธีหลัก",
              ""]

        if self.points:
            L += ["-" * 66, "",
                  "Spearman ของ RSPI(alpha) เทียบ delta pIC50 ที่วัดจริง", ""]
            L.append("  {:<8}{:>10}{:>24}{:>8}".format("alpha", "rho", "ช่วง 95%", "n"))
            top = best_alpha(self.points)
            for p in self.points:
                mark = "  <- สูงสุด" if top and p.alpha == top.alpha else ""
                tag = "  (สูตรเดิม)" if abs(p.alpha - 0.5) < 1e-9 else ""
                L.append("  {:<8.2f}{:>+10.3f}   [{:+.3f}, {:+.3f}]{:>6}{}{}".format(
                    p.alpha, p.value, p.lo, p.hi, p.n, tag, mark))
            L += ["",
                  "  ผลหลักรายงานด้วย alpha = 0.50 ตามที่ประกาศไว้ในข้อเสนอข้อ 6.3.3",
                  "  ค่าอื่นเป็น sensitivity analysis"]
            L.append("  {}".format(
                "alpha ที่ดีที่สุดชนะสูตรเดิมออกนอกช่วงความเชื่อมั่น — เสนอเป็นสูตรแนะนำได้"
                if self.recommend else
                "ยังไม่ชนะสูตรเดิมออกนอกช่วงความเชื่อมั่น — ห้ามเสนอเป็นสูตรแนะนำ"))
        return "\n".join(L)


def build_report(db, config: Mapping[str, Any],
                 alphas: Sequence[float] | None = None) -> AlphaReport:
    from .evaluate import read_validation_csv
    from .rank_results import build_ranking

    rows, rank_rep = build_ranking(db, config)
    cands = [r for r in rows if r.get("source") != "reference"]

    acfg = config["analysis"]
    k = int(acfg.get("primary_k", 20))
    n_out, n_seen = excluded_by_constraint(
        cands, rank_rep.sorafenib_percentile_craf,
        rank_rep.sorafenib_percentile_vegfr2, k)

    rep = AlphaReport(
        points=[],
        n_tie_pairs=tie_weakness(cands),
        n_excluded=n_out, n_top_checked=n_seen, n_candidates=len(cands),
        sora_craf=rank_rep.sorafenib_percentile_craf,
        sora_vegfr2=rank_rep.sorafenib_percentile_vegfr2)

    # 🔴 ต้องใช้เปอร์เซ็นไทล์จากสเกลเดียวกับที่ใช้จัดอันดับอนุพันธ์
    # load_scored_validation ทำให้แล้ว การ join เองด้วย InChIKey จาก
    # ตารางอันดับใช้ไม่ได้ เพราะสารชุดตรวจติดป้าย source='validation'
    # จึงไม่อยู่ในตารางผู้สมัคร
    from .evaluate import DEFAULT_VALIDATION, load_scored_validation
    from .rank_results import _receptor_for_target

    joined: list[dict[str, Any]] = []
    path = Path(DEFAULT_VALIDATION)
    if path.exists():
        vrows = read_validation_csv(path)
        try:
            scored = load_scored_validation(
                db, config, vrows,
                _receptor_for_target(config, "CRAF"),
                _receptor_for_target(config, "VEGFR2"))
        except SetupError:
            scored = []
        for v in scored:
            if not v.get("strict") or v.get("delta_pIC50") is None:
                continue
            joined.append({"percentile_craf": v["percentile_craf"],
                           "percentile_vegfr2": v["percentile_vegfr2"],
                           "delta_pIC50": v["delta_pIC50"]})

    if joined:
        rep.points = alpha_sweep(joined, alphas,
                                 int(acfg.get("bootstrap_rounds", 1000)),
                                 int(config.get("select", {}).get("random_seed", 42)))
        rep.recommend = beats_baseline(rep.points)
    return rep


# ===========================================================================
# CLI
# ===========================================================================

def main(argv: Sequence[str] | None = None) -> int:
    from .db import Database, load_config

    ap = argparse.ArgumentParser(
        description="RSPI แบบถ่วงน้ำหนัก และการวัดจุดอ่อนของสูตรเดิม")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--alphas", nargs="*", type=float)
    ap.add_argument("--out", default="data/processed/rspi_alpha.json")
    args = ap.parse_args(argv)

    config = load_config(args.config)
    db = Database(config["paths"]["database"], config=config)
    db.init_schema()

    rep = build_report(db, config, args.alphas)

    print("=" * 78)
    print(rep.summary())
    print("=" * 78)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"points": [asdict(p) for p in rep.points],
         "n_tie_pairs": rep.n_tie_pairs, "n_excluded": rep.n_excluded,
         "n_top_checked": rep.n_top_checked, "n_candidates": rep.n_candidates,
         "sorafenib_percentile_craf": rep.sora_craf,
         "sorafenib_percentile_vegfr2": rep.sora_vegfr2,
         "recommend_new_alpha": rep.recommend},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nเขียนผลแล้ว -> {}".format(out))
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
