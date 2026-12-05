# -*- coding: utf-8 -*-
"""
seed_variance.py — ความสม่ำเสมอของผลเมื่อเปลี่ยน random seed ของ docking

ข้อเสนอ 6.3 ข้อ 8 กำหนด
---------------------------------------------------------------------------
    ทำการจำลองซ้ำโดยกำหนดจำนวน seed ไว้ที่ 5 ค่า และเพิ่มได้ไม่เกิน 10 ค่า
    เฉพาะกับโมเลกุลที่ได้รับการคัดเลือกจากแต่ละวิธีเปรียบเทียบ
    โดยใช้โมเลกุล 20 อันดับแรก

🔴 "จำลองซ้ำ" คือ dock ใหม่ด้วย seed อื่น ไม่ใช่คำนวณจากผลเดิม
AutoDock Vina เป็นอัลกอริทึมที่มีการสุ่ม ผลจึงต่างกันได้ทุกครั้งที่รัน
ถ้าคะแนนแกว่งมากจนอันดับพลิก ข้อสรุปของโครงงานก็ขึ้นกับความบังเอิญ

ทำไมวัดด้วย affinity ดิบ ไม่ใช่เปอร์เซ็นไทล์
---------------------------------------------------------------------------
เปอร์เซ็นไทล์ต้องเทียบกับชุดสารอ้างอิงที่ dock ด้วย seed เดียวกัน
ซึ่งจะเพิ่มงานอีก 650 x 2 x 4 = 5,200 งาน หรือราว 170 CPU-hours
ข้อเสนอกำหนดให้ทำเฉพาะโมเลกุลที่ถูกเลือก จึงวัดการแกว่งของคะแนนและ
ลำดับภายในกลุ่มที่เลือกมา ซึ่งตอบคำถามเดียวกันโดยไม่ต้องจ่ายส่วนนั้น

ใช้งาน
---------------------------------------------------------------------------
    python -m src.cli seed-variance --enqueue    # สร้างคิวงาน
    python -m src.cli dock                       # รัน
    python -m src.cli seed-variance              # ดูผล
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import SetupError

#: ขอบของจำนวน seed ตามข้อเสนอ 6.3 ข้อ 8
MIN_SEEDS = 5
MAX_SEEDS = 10

#: วิธีที่ข้อเสนอกำหนด — ไม่รวม weighted_sum ซึ่งเราเพิ่มเข้ามาเอง
PROPOSAL_METHODS = frozenset({
    "pareto", "random", "tanimoto", "craf_only", "rspi_only", "constraint_only",
})

#: เป้าหมายที่ใช้จัดอันดับจริง
#:
#: 🔴 ไม่รวม B-RAF ซึ่งเป็นตัวชี้วัดเสริม ไม่ได้อยู่ในการคัดเลือก
#: เคสจริง 5 ธ.ค. 2569: รอบแรกเข้าคิวไป 3 receptor เพราะ braf_1uwh
#: ก็เป็นชุดที่ 1 เหมือนกัน ทำให้งานโตจาก ~820 เป็น 1,232 งาน
#: คิดเป็นเวลาเครื่องที่เสียไปราว 13 CPU-hours กับตัวเลขที่ไม่ได้ใช้
RANKING_TARGETS = frozenset({"CRAF", "VEGFR2"})

DEFAULT_BASELINES = "data/processed/baselines.json"


def receptors_for_variance(config: Mapping[str, Any]) -> list[str]:
    """receptor ชุดที่ 1 ของเป้าหมายที่ใช้จัดอันดับ และพร้อมใช้งานจริง"""
    return [name for name, rec in (config.get("receptors") or {}).items()
            if int(rec.get("set", 1)) == 1
            and str(rec.get("target", "")).upper() in RANKING_TARGETS
            and rec.get("center") is not None]
DEFAULT_OUT = "data/processed/seed_variance.json"


def seeds_for(base: int, n: int) -> list[int]:
    """
    รายการ seed ที่จะใช้ เริ่มจาก seed เดิมที่ dock ไปแล้ว

    🔴 ต้องเริ่มจาก seed เดิม ไม่งั้นต้อง dock ใหม่ทั้งหมด
    ทั้งที่มีผลของ seed นั้นอยู่แล้วหนึ่งชุด

    🔴 และต้องอยู่ในช่วงที่ข้อเสนอประกาศไว้
    config เคยตั้ง seed_variance_n_seeds ไว้ที่ 20 ซึ่งเกินขอบบนเท่าตัว
    ถ้ารันตามนั้นจะกลายเป็นทำเกินที่ลงทะเบียนไว้ล่วงหน้า
    ซึ่งเป็นสิ่งที่การประกาศขอบเขตมีไว้ป้องกัน
    """
    n = int(n)
    if not (MIN_SEEDS <= n <= MAX_SEEDS):
        raise SetupError(
            "จำนวน seed ต้องอยู่ระหว่าง {} ถึง {} ตามข้อเสนอ 6.3 ข้อ 8\n"
            "  ที่ตั้งไว้คือ {}\n"
            "  แก้ที่ config/config.yaml ใต้ analysis.seed_variance_n_seeds"
            .format(MIN_SEEDS, MAX_SEEDS, n))
    return [int(base) + i for i in range(n)]


def molecules_for_variance(baselines: Mapping[str, Any], k: int) -> set[int]:
    """
    โมเลกุล K อันดับแรกของทุกวิธีที่ข้อเสนอกำหนด รวมกันแบบไม่ซ้ำ

    🔴 ไม่รวม weighted_sum เพราะข้อเสนอไม่ได้กำหนดวิธีนั้น
    ถ้ารวมเข้าไป จำนวนโมเลกุลโตจาก 98 เป็น 130 ตัว คิดเป็นเวลาเครื่อง
    ที่เพิ่มขึ้นราว 8 CPU-hours โดยไม่มีข้อเสนอรองรับ
    """
    out: set[int] = set()
    for sel in baselines.get("selections") or []:
        if int(sel.get("k", -1)) != int(k):
            continue
        if sel.get("method") not in PROPOSAL_METHODS:
            continue
        out.update(int(i) for i in sel.get("molecule_ids") or [])
    if not out:
        raise SetupError(
            "ไม่พบโมเลกุลของวิธีใดเลยที่ K = {} ใน baselines\n"
            "  ต้องรันก่อน: python -m src.cli baselines".format(k))
    return out


@dataclass
class Spread:
    """การแกว่งของคะแนนโมเลกุลหนึ่งตัวข้าม seed"""
    n: int = 0
    mean: float = float("nan")
    sd: float = float("nan")
    range: float = float("nan")


def molecule_spread(by_seed: Mapping[int, float]) -> Spread:
    """
    วัดการแกว่งของคะแนนข้าม seed

    🔴 ห้ามเติมค่าที่หายไปด้วยค่าเฉลี่ย
    โมเลกุลที่ dock ไม่สำเร็จบาง seed ต้องถูกรายงานว่าข้อมูลไม่ครบ
    การเติมค่าจะทำให้ดูนิ่งกว่าความจริง ซึ่งเข้าข้างข้อสรุปของเราเอง
    """
    vals = [float(v) for v in by_seed.values() if v is not None
            and not math.isnan(float(v))]
    if not vals:
        return Spread()
    return Spread(
        n=len(vals),
        mean=statistics.fmean(vals),
        sd=statistics.pstdev(vals) if len(vals) > 1 else 0.0,
        range=max(vals) - min(vals))


def order_stability(scores: Mapping[int, Mapping[int, float]],
                    base_seed: int) -> dict[int, float]:
    """
    Spearman ของลำดับภายในกลุ่มที่เลือกมา เทียบ seed ฐานกับ seed อื่น

    ตอบคำถามว่า "ถ้าเปลี่ยน seed แล้วลำดับของสารที่เราเลือกไว้เปลี่ยนไหม"
    ค่าใกล้ 1 คือลำดับแทบไม่ขยับ ค่าต่ำคือลำดับขึ้นกับความบังเอิญ
    """
    from scipy.stats import spearmanr

    mols = sorted(scores)
    other = sorted({s for v in scores.values() for s in v} - {base_seed})
    out: dict[int, float] = {}
    for seed in other:
        pairs = [(scores[m].get(base_seed), scores[m].get(seed)) for m in mols]
        usable = [(a, b) for a, b in pairs
                  if a is not None and b is not None]
        if len(usable) < 3:
            out[seed] = float("nan")
            continue
        out[seed] = float(spearmanr([a for a, _ in usable],
                                    [b for _, b in usable]).statistic)
    return out


# ===========================================================================
# สร้างคิวงาน
# ===========================================================================

def enqueue_seed_variance(db, config: Mapping[str, Any], mol_ids: Sequence[int],
                          seeds: Sequence[int]) -> dict[str, int]:
    """
    สร้างงาน docking ของโมเลกุลที่เลือก ครบทุก seed และทุก receptor ชุดที่ 1

    งานของ seed เดิมมีอยู่แล้ว enqueue_job จะข้ามให้เองเพราะ cache_key ซ้ำ
    """
    from .worker import _receptor_hash, _vina_version

    dcfg = config["docking"]
    receptors = config["receptors"]
    names = receptors_for_variance(config)
    if not names:
        raise SetupError(
            "ไม่มี receptor ของ C-RAF หรือ VEGFR2 ชุดที่ 1 ที่พร้อมใช้งาน")

    receptor_ids = {}
    for name in names:
        r = receptors[name]
        receptor_ids[name] = db.add_receptor(
            name=name, target=r["target"],
            file_hash=_receptor_hash(Path(r["pdbqt"])),
            box_center=r["center"], box_size=r["size"],
            structure_set=int(r.get("set", 1)), pdb_id=r.get("pdb_id"),
            chain=r.get("chain"), file_path=str(r["pdbqt"]),
            conformational_state=r.get("conformational_state"),
            notes=r.get("note"))

    marks = ",".join("?" * len(mol_ids))
    rows = db.conn.execute(
        "SELECT id FROM structures WHERE molecule_id IN ({}) ORDER BY id"
        .format(marks), [int(i) for i in mol_ids]).fetchall()
    if not rows:
        raise SetupError("ไม่พบโครงสร้างของโมเลกุลที่เลือกในฐานข้อมูล")

    created = skipped = 0
    with db.transaction():
        for srow in rows:
            for rid in receptor_ids.values():
                for seed in seeds:
                    _, was_new = db.enqueue_job(
                        structure_id=int(srow["id"]), receptor_id=rid,
                        exhaustiveness=int(dcfg["exhaustiveness"]),
                        seed=int(seed), vina_version=_vina_version(config),
                        al_round=0, selected_by="seed_variance")
                    created += was_new
                    skipped += (not was_new)
    return {"molecules": len(mol_ids), "structures": len(rows),
            "receptors": len(receptor_ids), "seeds": len(seeds),
            "jobs_created": created, "jobs_already_present": skipped}


# ===========================================================================
# อ่านผลและรายงาน
# ===========================================================================

def collect_scores(db, receptor_name: str, mol_ids: Sequence[int],
                   seeds: Sequence[int]) -> dict[int, dict[int, float]]:
    """molecule_id -> {seed: affinity ที่ดีที่สุดของ seed นั้น}"""
    marks = ",".join("?" * len(mol_ids))
    smarks = ",".join("?" * len(seeds))
    rows = db.conn.execute(
        """
        SELECT st.molecule_id AS mid, j.seed AS seed, MIN(s.affinity) AS aff
          FROM scores s
          JOIN jobs j        ON j.id = s.job_id
          JOIN structures st ON st.id = j.structure_id
          JOIN receptors r   ON r.id = j.receptor_id
         WHERE r.name = ? AND st.molecule_id IN ({}) AND j.seed IN ({})
         GROUP BY st.molecule_id, j.seed
        """.format(marks, smarks),
        [receptor_name] + [int(i) for i in mol_ids] + [int(s) for s in seeds],
    ).fetchall()
    out: dict[int, dict[int, float]] = {}
    for r in rows:
        out.setdefault(int(r["mid"]), {})[int(r["seed"])] = float(r["aff"])
    return out


@dataclass
class ReceptorVariance:
    receptor: str = ""
    n_molecules: int = 0
    n_complete: int = 0
    mean_sd: float = float("nan")
    max_range: float = float("nan")
    worst_molecule: int = -1
    stability: dict[int, float] = field(default_factory=dict)
    #: ต้องห่างกันกี่อันดับ ค่าถึงจะต่างกันเกินความผันผวนจาก seed
    rank_resolution: int | None = None
    #: ส่วนเบี่ยงเบนของคะแนน *ระหว่างโมเลกุล* — ตัวหารที่ทำให้ mean_sd อ่านได้
    between_sd: float = float("nan")
    #: มัธยฐานผลต่างของโมเลกุลที่อยู่ติดกันในอันดับ
    median_gap: float = float("nan")


def summarise(receptor: str, scores: Mapping[int, Mapping[int, float]],
              seeds: Sequence[int], base_seed: int) -> ReceptorVariance:
    spreads = {m: molecule_spread(v) for m, v in scores.items()}
    complete = {m: s for m, s in spreads.items() if s.n == len(seeds)}
    rep = ReceptorVariance(
        receptor=receptor, n_molecules=len(spreads), n_complete=len(complete))
    if complete:
        rep.mean_sd = statistics.fmean(s.sd for s in complete.values())
        worst = max(complete.items(), key=lambda kv: kv[1].range)
        rep.worst_molecule, rep.max_range = worst[0], worst[1].range
    if len(scores) >= 3:
        rep.stability = order_stability(scores, base_seed)
    if complete and not math.isnan(rep.mean_sd):
        means = [sp.mean for sp in complete.values()]
        rep.rank_resolution = rank_resolution(means, rep.mean_sd)

        # 🔴 ตัวเลขสองตัวนี้คือสิ่งที่ทำให้ mean_sd แปลความได้
        #
        # "ส่วนเบี่ยงเบน 0.264 kcal/mol" ตอบไม่ได้ว่ามากหรือน้อย จนกว่าจะรู้ว่า
        # โมเลกุลที่เราจัดอันดับต่างกันแค่ไหน เคยเขียนสองค่านี้ด้วยมือลงเอกสาร
        # ผลและอภิปราย แล้วคลาดจากค่าจริงในหลักพันของ kcal/mol
        # จึงคำนวณไว้ในรายงานเสียเลย ไม่ต้องมีใครคิดเองอีก
        if len(means) >= 2:
            rep.between_sd = statistics.stdev(means)
            ordered = sorted(means)
            rep.median_gap = statistics.median(
                ordered[i + 1] - ordered[i] for i in range(len(ordered) - 1))
    return rep


#: ตัวคูณของช่วงความเชื่อมั่น 95% สำหรับผลต่างของค่าสองค่าที่วัดอิสระกัน
#: sd ของผลต่าง = sd ของค่าเดี่ยว x sqrt(2)
Z95 = 1.96


def rank_resolution(values: Sequence[float], noise_sd: float,
                    z: float = Z95) -> int | None:
    """
    ต้องห่างกันกี่อันดับ ค่าถึงจะต่างกันเกินความผันผวนจาก seed

    🔴 ค่า sd เดี่ยว ๆ แปลความไม่ได้
    ------------------------------------------------------------------
    ส่วนเบี่ยงเบน 0.264 kcal/mol จะมากหรือน้อย ขึ้นกับว่าโมเลกุลที่เรา
    จัดอันดับต่างกันแค่ไหน ถ้าโมเลกุลที่อยู่ติดกันในอันดับต่างกันแค่
    0.020 kcal/mol อันดับนั้นก็แยกกันไม่ได้เลย

    ผลจริง 5 ธ.ค. 2569 บนโมเลกุล 98 ตัว
        craf_model   noise 0.264  เกณฑ์ 0.732 kcal/mol  ต้องห่าง 27 อันดับ
        vegfr2_4asd  noise 0.248  เกณฑ์ 0.687 kcal/mol  ต้องห่าง 26 อันดับ

    คืน None ถ้าไม่มีระยะห่างใดที่ทำให้ต่างกันเกินเกณฑ์ได้เลย
    """
    vals = sorted(float(v) for v in values)
    if len(vals) < 2 or noise_sd is None or math.isnan(float(noise_sd)):
        return None
    critical = float(z) * float(noise_sd) * math.sqrt(2.0)
    for d in range(1, len(vals)):
        diffs = [vals[i + d] - vals[i] for i in range(len(vals) - d)]
        if statistics.median(diffs) >= critical:
            return d
    return None


def guard_has_data(reports: Sequence["ReceptorVariance"]) -> None:
    """
    🔴 "ครบทุก seed 0 จาก 98" ไม่ใช่ผล มันคือยังไม่ได้รัน

    เคสจริง 5 ธ.ค. 2569: รายงานพิมพ์ตารางออกมาสวยงามพร้อมเขียนไฟล์ผล
    ทั้งที่ยังไม่มีคะแนนของ seed ไหนนอกจาก seed เดิมเลย
    ถ้าปล่อยไว้จะมีไฟล์ผลที่ดูเหมือนทำแล้วแต่ว่างเปล่า
    แล้ววันหนึ่งจะถูกหยิบไปอ้างในเล่มโดยไม่มีใครรู้ว่ามันว่าง
    """
    if any(r.n_complete > 0 for r in reports):
        return
    raise SetupError(
        "ยังไม่มีโมเลกุลไหนที่มีผลครบทุก seed\n"
        "  แปลว่ายังไม่ได้ dock ด้วย seed อื่นนอกจาก seed เดิม\n"
        "  ต้องรันก่อน:\n"
        "    python -m src.cli seed-variance --enqueue\n"
        "    python -m src.cli dock")


def format_report(reports: Sequence[ReceptorVariance], seeds: Sequence[int],
                  k: int) -> str:
    L = ["ความสม่ำเสมอเมื่อเปลี่ยน random seed ของ docking", ""]
    L += ["  {:<34}{}".format("seed ที่ใช้",
                              ", ".join(str(s) for s in seeds)),
          "  {:<34}{} อันดับแรกของทุกวิธีที่ข้อเสนอกำหนด".format("กลุ่มที่ตรวจ", k),
          ""]
    for rep in reports:
        L += ["-" * 70, "",
              "  {}".format(rep.receptor), "",
              "  {:<34}{:,} / {:,}".format(
                  "โมเลกุลที่มีผลครบทุก seed", rep.n_complete, rep.n_molecules)]
        if rep.n_complete:
            L += ["  {:<34}{:.3f} kcal/mol".format(
                      "ส่วนเบี่ยงเบนเฉลี่ยข้าม seed", rep.mean_sd),
                  "  {:<34}{:.3f} kcal/mol  (molecule_id {})".format(
                      "ช่วงที่กว้างที่สุด", rep.max_range, rep.worst_molecule)]
            if not math.isnan(rep.between_sd):
                L += ["  {:<34}{:.3f} kcal/mol".format(
                          "ส่วนเบี่ยงเบนระหว่างโมเลกุล", rep.between_sd),
                      "  {:<34}{:.1f}%".format(
                          "ความผันผวนคิดเป็นสัดส่วนเท่าไร",
                          100.0 * rep.mean_sd / rep.between_sd)]
            if not math.isnan(rep.median_gap):
                L += ["  {:<34}{:.3f} kcal/mol".format(
                    "มัธยฐานผลต่างของอันดับที่ติดกัน", rep.median_gap)]
        if rep.stability:
            vals = [v for v in rep.stability.values() if not math.isnan(v)]
            if vals:
                L += ["  {:<34}{:.3f} ถึง {:.3f}".format(
                    "Spearman ของลำดับเทียบ seed ฐาน", min(vals), max(vals))]
        if rep.rank_resolution is not None:
            L += ["  {:<34}{} อันดับ".format(
                "ต้องห่างกันเท่าไรถึงต่างกันจริง", rep.rank_resolution)]
            if rep.rank_resolution > k:
                L += ["",
                      "  🔴 มากกว่า K = {} แปลว่าใน {} อันดับแรก".format(k, k),
                      "     ไม่มีคู่ไหนที่บอกได้ว่าตัวไหนดีกว่าตัวไหน",
                      "     ทั้งกลุ่มแยกกันไม่ได้ด้วยคะแนน docking",
                      "     ต้องนำเสนอเป็นกลุ่มที่ผ่านการคัดเลือก",
                      "     ห้ามนำเสนอว่าอันดับ 1 ดีกว่าอันดับ 2"]
        L.append("")

    L += ["-" * 70, "",
          "  🔴 ตัวเลขนี้บอกว่าข้อสรุปขึ้นกับความบังเอิญแค่ไหน",
          "     AutoDock Vina มีการสุ่มในตัว ผลจึงต่างกันได้ทุกครั้งที่รัน",
          "     ถ้าส่วนเบี่ยงเบนใกล้เคียงกับความต่างระหว่างโมเลกุลที่เราจัดอันดับ",
          "     แปลว่าอันดับนั้นแยกโมเลกุลออกจากกันไม่ได้จริง",
          "",
          "     วัดด้วย affinity ดิบ ไม่ใช่เปอร์เซ็นไทล์ เพราะเปอร์เซ็นไทล์",
          "     ต้องใช้ชุดสารอ้างอิงที่ dock ด้วย seed เดียวกัน ซึ่งเพิ่มงาน",
          "     อีกราว 5,200 งาน ข้อเสนอกำหนดให้ทำเฉพาะโมเลกุลที่ถูกเลือก"]
    return "\n".join(L)


def main(argv: Sequence[str] | None = None) -> int:
    from .db import Database, load_config

    ap = argparse.ArgumentParser(
        prog="python -m src.cli seed-variance",
        description="ความสม่ำเสมอของผลเมื่อเปลี่ยน random seed ของ docking")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--baselines", default=DEFAULT_BASELINES)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--enqueue", action="store_true",
                    help="สร้างคิวงาน docking แทนการดูผล")
    args = ap.parse_args(list(argv) if argv is not None else None)

    config = load_config(args.config)
    acfg = config["analysis"]
    k = int(acfg.get("primary_k", 20))
    base_seed = int(config["docking"]["seed"])

    db = Database(config["paths"]["database"], config=config)
    db.init_schema()
    try:
        seeds = seeds_for(base_seed, int(acfg["seed_variance_n_seeds"]))
        path = Path(args.baselines)
        if not path.exists():
            raise SetupError(
                "ไม่พบ {}\n  ต้องรันก่อน: python -m src.cli baselines"
                .format(path))
        with open(path, encoding="utf-8") as fh:
            mol_ids = sorted(molecules_for_variance(json.load(fh), k))

        if args.enqueue:
            info = enqueue_seed_variance(db, config, mol_ids, seeds)
            print("=" * 70)
            print("สร้างคิวงานตรวจความสม่ำเสมอของ seed")
            print("=" * 70)
            for key, val in info.items():
                print("  {:<30}{:>12,}".format(key, val))
            print()
            print("  ขั้นต่อไป: python -m src.cli dock")
            return 0

        reports = []
        for name in receptors_for_variance(config):
            scores = collect_scores(db, name, mol_ids, seeds)
            if scores:
                reports.append(summarise(name, scores, seeds, base_seed))
        guard_has_data(reports)
    except SetupError as exc:
        print("ยังทำขั้นตอนนี้ไม่ได้\n{}\n{}".format("-" * 62, exc),
              file=sys.stderr)
        return 1
    finally:
        db.close()

    print("=" * 70)
    print(format_report(reports, seeds, k))
    print("=" * 70)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "seeds": seeds, "k": k, "n_molecules": len(mol_ids),
        "receptors": [{
            "receptor": r.receptor, "n_molecules": r.n_molecules,
            "n_complete": r.n_complete, "mean_sd": r.mean_sd,
            "between_sd": r.between_sd, "median_gap": r.median_gap,
            "max_range": r.max_range, "worst_molecule": r.worst_molecule,
            "rank_resolution": r.rank_resolution,
            "stability": {str(s): v for s, v in r.stability.items()},
        } for r in reports],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nเขียนผลแล้ว -> {}".format(out))
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
