"""
วัดความครอบคลุมของ split-conformal บน "ชุดที่กันไว้" — ไม่ใช่ชุด calibration เอง

ทำไมต้องมีไฟล์นี้
---------------------------------------------------------------------------
เทสต์เดิม test_delta_covers_the_promised_share_of_residuals ตรวจว่า delta
ครอบคลุม residual ตามสัดส่วนที่ประกาศ แต่ตรวจ "บนชุด calibration เดียวกับที่
นิยาม delta" ซึ่งจริงโดยนิยามเสมอ ไม่ได้ยืนยันอะไร

คำสัญญาจริงของ conformal prediction คือความครอบคลุมบน "ข้อมูลใหม่"
(Norinder et al. 2014): ระดับความเชื่อมั่น q หมายถึงบนข้อมูลที่ยังไม่เคยเห็น
ค่าจริงจะหลุดกรอบไม่เกิน (1−q) ของกรณี ไฟล์นี้วัดข้อนั้นตรง ๆ

🔴 scaffold split จงใจละเมิดสมมติฐาน exchangeability (โครงหลักของชุดทดสอบ
ต่างจากชุดเทรน) ดังนั้นถ้าความครอบคลุมที่วัดได้ "ต่ำกว่า" ที่ประกาศ นั่นไม่ใช่
บั๊ก แต่เป็นผลที่วัดได้ของการแบ่งแบบ scaffold — และเป็นเนื้อหาเชิงวิธีการที่
รายงานได้ ถ้าใกล้เคียง = การรับประกันยังอยู่แม้โครงสร้างต่างกัน
"""

from __future__ import annotations

import argparse
import sys
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .errors import SetupError


def holdout_coverage(
    X: np.ndarray,
    y: np.ndarray,
    smiles: Sequence[str],
    *,
    model_factory: Callable[[int], Any],
    quantile: float,
    calibration_fraction: float,
    n_splits: int,
    seed: int,
) -> dict[str, Any]:
    """
    วัดความครอบคลุมของ delta บน fold ที่กันไว้ แยกจากทั้งชุดเทรนและชุด calibration

    สำหรับแต่ละ fold f:
      - fold f เป็น "ชุดทดสอบที่กันไว้"
      - fold ที่เหลือถูกแบ่งอีกทีเป็น fit + calibration ด้วย scaffold_split
      - เทรนบน fit · คิด delta จาก residual ของ calibration ที่ควอนไทล์ q
      - วัดสัดส่วนของ residual บนชุดทดสอบที่ยังอยู่ในกรอบ delta

    ทั้งสามส่วน (fit, calibration, test) โครงหลักไม่ทับกัน เพราะ scaffold_folds
    แยกโครงหลักระหว่าง fold อยู่แล้ว และ scaffold_split แยกภายในส่วนที่เหลือ
    """
    from .ml_benchmark import scaffold_folds
    from .surrogate import conformal_delta, scaffold_split

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    folds = scaffold_folds(list(smiles), n_splits, seed)

    per_fold: list[dict[str, Any]] = []
    for f, (rest_idx, test_idx) in enumerate(folds):
        rest_smiles = [smiles[i] for i in rest_idx]
        fit_rel, calib_rel = scaffold_split(rest_smiles, calibration_fraction, seed)
        fit_idx = [rest_idx[i] for i in fit_rel]
        calib_idx = [rest_idx[i] for i in calib_rel]
        if not fit_idx or not calib_idx or len(test_idx) == 0:
            continue

        model = model_factory(seed)
        model.fit(X[fit_idx], y[fit_idx])

        calib_resid = model.predict(X[calib_idx]) - y[calib_idx]
        delta = conformal_delta(calib_resid, quantile)

        test_resid = model.predict(X[list(test_idx)]) - y[list(test_idx)]
        covered = int(np.sum(test_resid <= delta))
        per_fold.append({
            "fold": f,
            "n_fit": len(fit_idx),
            "n_calibration": len(calib_idx),
            "n_test": int(len(test_idx)),
            "delta": float(delta),
            "coverage": covered / len(test_idx),
        })

    if not per_fold:
        raise SetupError("ไม่มี fold ที่แบ่ง fit/calibration/test ได้ครบ")

    covs = [r["coverage"] for r in per_fold]
    return {
        "promised": float(quantile),
        "n_splits": n_splits,
        "mean_coverage": float(np.mean(covs)),
        "min_coverage": float(np.min(covs)),
        "max_coverage": float(np.max(covs)),
        "per_fold": per_fold,
    }


# ===========================================================================
# ต่อกับข้อมูลจริงในฐานข้อมูล
# ===========================================================================

def coverage_report(
    db, config: Mapping[str, Any], receptor_name: str | None = None,
) -> dict[str, Any]:
    """โหลดคะแนน docking จริงของ receptor หนึ่งตัว แล้ววัดความครอบคลุม"""
    from .ml_benchmark import FACTORIES
    from .rank_results import _receptor_for_target
    from .surrogate import featurize

    name = receptor_name or _receptor_for_target(config, "CRAF")
    row = db.conn.execute(
        "SELECT id FROM receptors WHERE name = ?", (name,)).fetchone()
    if row is None:
        raise SetupError("ยังไม่มี receptor ชื่อ {} ในฐานข้อมูล".format(name))

    rows = db.conn.execute(
        """SELECT st.smiles AS smiles, sc.affinity AS affinity
             FROM scores sc JOIN jobs j ON j.id = sc.job_id
             JOIN structures st ON st.id = j.structure_id
            WHERE j.receptor_id = ? ORDER BY st.id""",
        (int(row["id"]),)).fetchall()
    if len(rows) < 50:
        raise SetupError(
            "คะแนน docking ของ {} มีเพียง {} ตัว น้อยเกินกว่าจะวัดได้".format(
                name, len(rows)))

    smiles = [r["smiles"] for r in rows]
    y = np.array([float(r["affinity"]) for r in rows])
    X = featurize(smiles, config)

    scfg = config.get("surrogate", {})
    acfg = config["analysis"]
    out = holdout_coverage(
        X, y, smiles,
        model_factory=FACTORIES[config["surrogate"]["algo"].lower()
                                if config["surrogate"]["algo"].lower() in FACTORIES
                                else "xgboost"],
        quantile=float(scfg["conformal_quantile"]),
        calibration_fraction=float(acfg["calibration_split"]),
        n_splits=int(scfg.get("cv_folds", 5)),
        seed=int(config.get("select", {}).get("random_seed", 42)),
    )
    out["receptor"] = name
    out["n_molecules"] = len(y)
    return out


def format_coverage(rep: Mapping[str, Any]) -> str:
    lines = []
    lines.append("=" * 72)
    lines.append("ความครอบคลุมของ split-conformal บนชุดที่กันไว้ (scaffold hold-out)")
    lines.append("=" * 72)
    lines.append("receptor: {}  ·  โมเลกุล {:,} ตัว  ·  {} fold".format(
        rep.get("receptor", "?"), rep.get("n_molecules", 0), rep["n_splits"]))
    lines.append("ระดับที่ประกาศไว้: {:.0%}".format(rep["promised"]))
    lines.append("")
    lines.append("  {:<6}{:>10}{:>14}{:>12}{:>12}".format(
        "fold", "n_test", "delta", "ครอบคลุม", "ประกาศ"))
    for r in rep["per_fold"]:
        lines.append("  {:<6}{:>10}{:>12.3f}{:>12.1%}{:>12.0%}".format(
            r["fold"], r["n_test"], r["delta"], r["coverage"], rep["promised"]))
    lines.append("")
    lines.append("  ความครอบคลุมเฉลี่ย {:.1%}  (ต่ำสุด {:.1%} · สูงสุด {:.1%})".format(
        rep["mean_coverage"], rep["min_coverage"], rep["max_coverage"]))
    gap = rep["mean_coverage"] - rep["promised"]
    if gap < -0.03:
        lines.append("")
        lines.append("  🔴 ความครอบคลุมต่ำกว่าที่ประกาศ {:.1f} จุด — scaffold split".format(
            abs(gap) * 100))
        lines.append("     ละเมิด exchangeability จงใจ (โครงหลักชุดทดสอบต่างจากชุดเทรน)")
        lines.append("     นี่คือผลที่วัดได้ ไม่ใช่บั๊ก ต้องรายงานว่า delta บนโครงสร้าง")
        lines.append("     ใหม่ที่ไม่เคยเห็น แคบกว่าที่การรับประกันบอก")
    else:
        lines.append("")
        lines.append("  การรับประกันยังอยู่แม้โครงหลักต่างกัน (ห่างจากที่ประกาศ {:.1f} จุด)"
                     .format(gap * 100))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    import json

    from .db import Database, load_config

    ap = argparse.ArgumentParser(
        prog="python -m src.cli conformal",
        description="วัดความครอบคลุมของ split-conformal บนชุดที่กันไว้")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--receptor", default=None)
    ap.add_argument("--out", default="data/processed/conformal_coverage.json")
    args = ap.parse_args(list(argv) if argv is not None else None)

    config = load_config(args.config)
    db = Database(config["paths"]["database"], config=config)
    try:
        rep = coverage_report(db, config, args.receptor)
    except SetupError as exc:
        print("ยังทำขั้นตอนนี้ไม่ได้: {}".format(exc), file=sys.stderr)
        return 1
    finally:
        db.close()

    print(format_coverage(rep))
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=2)
    print()
    print("เขียนผลแล้ว -> {}".format(args.out))
    return 0
