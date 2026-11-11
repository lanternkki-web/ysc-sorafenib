# -*- coding: utf-8 -*-
"""
select.py — เลือกว่าจะ dock โมเลกุลไหนก่อน และกันชุดไหนไว้วัดผล

แบ่งไลบรารีออกเป็น 3 ส่วน
---------------------------------------------------------------------------
  1. ground truth  (ราว 350 ตัว)  กันไว้วัด Recall ของ cascade/active learning
  2. seed set      (ราว 500 ตัว)  ชุดเทรน surrogate รอบแรก = รอบ 0 ของ AL
  3. ที่เหลือ                      รอให้ active learning เลือกมา dock ทีละรอบ

ทำไมสองชุดแรกต้องเลือกคนละวิธี
---------------------------------------------------------------------------
เป็นจุดที่พลาดกันบ่อย และเหตุผลต่างกันคนละเรื่อง

**ground truth เลือกแบบสุ่ม** เพราะทำหน้าที่เป็น "ตัวแทนของประชากรทั้งหมด"
เวลาเราบอกว่า "วิธีเราหาโมเลกุลดีเจอ 80% ของที่มีอยู่จริง" ตัวเลข 80% นั้น
จะมีความหมายก็ต่อเมื่อชุดที่ใช้วัดเป็นตัวแทนที่ไม่เอนเอียง
ถ้าเลือกแบบกระจาย ชุดวัดจะเต็มไปด้วยโมเลกุลแปลก ๆ ที่อยู่ขอบ chemical space
ซึ่งไม่ได้สะท้อนว่าไลบรารีจริงหน้าตาเป็นอย่างไร

**seed set เลือกแบบกระจาย (MaxMinPicker)** เพราะเป็น training set ของโมเดล
โมเดลเรียนรู้ได้เฉพาะบริเวณที่มีข้อมูล ถ้าสุ่มมาแล้วบังเอิญกระจุกอยู่มุมเดียว
พอเจอโมเลกุลนอกบริเวณนั้นจะทำนายมั่ว (extrapolation) ซึ่งอันตรายมากกับ
active learning เพราะรอบถัดไปจะเลือกผิดต่อเนื่องกันไปเรื่อย ๆ
การเลือกแบบกระจายให้ข้อมูลครอบคลุมกว่าด้วยจำนวนเท่ากัน

MaxMinPicker ทำงานยังไง
---------------------------------------------------------------------------
เลือกทีละตัวแบบละโมบ (greedy): ตัวถัดไปคือตัวที่ "ห่างจากทุกตัวที่เลือกไปแล้ว
มากที่สุด" วัดด้วยระยะ Tanimoto บนลายนิ้วมือโมเลกุล
ผลคือได้ชุดที่กระจายทั่วพื้นที่ แทนที่จะกระจุกอยู่กลุ่มเดียว
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from rdkit import Chem, DataStructs, RDLogger
from rdkit.SimDivFilters import rdSimDivPickers

from .db import Database, canonical_json, load_config
from .filters import _morgan_generator

RDLogger.DisableLog("rdApp.*")


@dataclass
class Selection:
    """ผลการแบ่งไลบรารีออกเป็นสามส่วน"""
    ground_truth: list[int] = field(default_factory=list)   # ดัชนีในไลบรารีต้นทาง
    seed_set: list[int] = field(default_factory=list)
    remaining: list[int] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def n_total(self) -> int:
        return len(self.ground_truth) + len(self.seed_set) + len(self.remaining)

    def validate(self, n_library: int) -> None:
        """
        ตรวจว่าสามส่วนแบ่งกันครบ ไม่ทับกัน ไม่ขาด

        ถ้าทับกัน = โมเลกุลที่ใช้เทรนโมเดลไปโผล่ในชุดวัดผล ทำให้ค่าที่วัดได้
        สูงเกินจริง (เหมือนให้นักเรียนทำข้อสอบที่เคยเห็นเฉลยมาก่อน)
        """
        gt, seed, rest = set(self.ground_truth), set(self.seed_set), set(self.remaining)
        if gt & seed:
            raise ValueError(
                "ground truth กับ seed set ทับกัน {} ตัว — "
                "โมเดลจะถูกวัดด้วยข้อมูลที่เคยเห็นมาก่อน".format(len(gt & seed)))
        if gt & rest or seed & rest:
            raise ValueError("ชุดที่เหลือทับกับชุดอื่น")
        if len(gt) + len(seed) + len(rest) != n_library:
            raise ValueError(
                "แบ่งแล้วได้ {} ตัว แต่ไลบรารีมี {} ตัว — มีโมเลกุลหายหรือซ้ำ"
                .format(len(gt) + len(seed) + len(rest), n_library))


# ===========================================================================
# ลายนิ้วมือโมเลกุล
# ===========================================================================

def fingerprints_for(smiles_list: Sequence[str], config: Mapping[str, Any]) -> list:
    """
    สร้างลายนิ้วมือ Morgan ของทุกโมเลกุล

    ใช้พารามิเตอร์เดียวกับที่ filters.py ใช้วัด Tanimoto เทียบซอราเฟนิบ
    เพื่อให้ "ความคล้าย" หมายถึงสิ่งเดียวกันตลอดทั้งโครงงาน
    """
    fcfg = config["filters"]
    gen = _morgan_generator(int(fcfg["morgan_radius"]), int(fcfg["morgan_bits"]))
    fps = []
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError("อ่าน SMILES ไม่ได้ที่ตำแหน่ง {}: {!r}".format(i, smi))
        fps.append(gen.GetFingerprint(mol))
    return fps


# ===========================================================================
# การเลือกแบบกระจาย
# ===========================================================================

def pick_diverse_indices(
    fps: Sequence,
    n_pick: int,
    seed: int,
    first_picks: Sequence[int] = (),
) -> list[int]:
    """
    เลือก n_pick ตัวที่กระจายทั่ว chemical space ด้วย MaxMinPicker

    first_picks = ตัวที่ต้องเลือกแน่นอนเป็นลำดับแรก (เช่น ซอราเฟนิบ)
    seed        = ตรึงไว้เพื่อให้เลือกได้ชุดเดิมทุกครั้งที่รัน

    คืนรายการดัชนี เรียงตามลำดับที่ถูกเลือก (ตัวแรกสุดคือตัวที่ถูกเลือกก่อน)
    ลำดับนี้มีความหมาย: ถ้าภายหลังอยากได้ชุดเล็กลง ให้ตัดท้ายทิ้งได้เลย
    เพราะตัวต้น ๆ คือตัวที่กระจายดีที่สุด
    """
    if n_pick <= 0:
        return []
    pool = len(fps)
    if n_pick > pool:
        raise ValueError("ขอเลือก {} ตัว แต่มีให้เลือกแค่ {} ตัว".format(n_pick, pool))

    picker = rdSimDivPickers.MaxMinPicker()
    picked = picker.LazyBitVectorPick(
        list(fps), pool, n_pick, list(first_picks), seed
    )
    return list(picked)


def mean_nearest_neighbour_distance(fps: Sequence, indices: Sequence[int]) -> float:
    """
    วัดว่าชุดที่เลือกมา "กระจาย" แค่ไหน

    คำนวณระยะ Tanimoto จากแต่ละตัวไปยังเพื่อนบ้านที่ใกล้ที่สุดในชุดเดียวกัน
    แล้วเฉลี่ย ค่ายิ่งสูง = ยิ่งกระจาย (ตัวต่าง ๆ ไม่คล้ายกันเอง)

    ใช้เปรียบเทียบว่า MaxMinPicker ให้ชุดที่กระจายกว่าการสุ่มจริงไหม
    ซึ่งเป็นตัวเลขที่เอาไปใส่รายงานได้
    """
    if len(indices) < 2:
        return 0.0
    sel = [fps[i] for i in indices]
    total = 0.0
    for i, fp in enumerate(sel):
        others = sel[:i] + sel[i + 1:]
        sims = DataStructs.BulkTanimotoSimilarity(fp, others)
        total += 1.0 - max(sims)
    return total / len(sel)


# ===========================================================================
# การแบ่งสามส่วน
# ===========================================================================

def split_library(
    smiles_list: Sequence[str],
    config: Mapping[str, Any],
    ground_truth_size: int | None = None,
    seed_set_size: int | None = None,
    reference_index: int | None = None,
) -> Selection:
    """
    แบ่งไลบรารีเป็น ground truth / seed set / ที่เหลือ

    ลำดับการแบ่งสำคัญ:
      1. กัน ground truth ออกก่อน (สุ่ม) — ต้องไม่ถูกแตะโดยขั้นตอนใด ๆ อีกเลย
      2. เลือก seed set จาก "ส่วนที่เหลือ" ด้วย MaxMinPicker
      3. ที่เหลือจากนั้นคือกลุ่มที่ active learning จะทยอยเลือกมา dock

    ถ้าเลือก seed set ก่อนแล้วค่อยกัน ground truth จากที่เหลือ ชุดวัดผลจะเอนเอียง
    เพราะโมเลกุลที่กระจายดีถูกหยิบไปหมดแล้ว
    """
    scfg = config["select"]
    n = len(smiles_list)
    gt_size = int(ground_truth_size if ground_truth_size is not None
                  else scfg["ground_truth_size"])
    seed_size = int(seed_set_size if seed_set_size is not None
                    else scfg["seed_set_size"])
    rng_seed = int(scfg["random_seed"])

    if gt_size + seed_size > n:
        raise ValueError(
            "ขอ ground truth {} + seed set {} = {} ตัว แต่ไลบรารีมีแค่ {} ตัว"
            .format(gt_size, seed_size, gt_size + seed_size, n))

    # ---- 1. ground truth: สุ่มแบบตรึง seed ----
    rng = random.Random(rng_seed)
    all_idx = list(range(n))
    ground_truth = sorted(rng.sample(all_idx, gt_size))
    gt_set = set(ground_truth)

    # ---- 2. seed set: เลือกแบบกระจายจากส่วนที่เหลือ ----
    pool_idx = [i for i in all_idx if i not in gt_set]
    pool_fps = fingerprints_for([smiles_list[i] for i in pool_idx], config)

    first_picks: list[int] = []
    if reference_index is not None and reference_index in set(pool_idx):
        first_picks = [pool_idx.index(reference_index)]

    picked_local = pick_diverse_indices(pool_fps, seed_size, rng_seed, first_picks)
    seed_set = [pool_idx[i] for i in picked_local]
    chosen = gt_set | set(seed_set)
    remaining = [i for i in all_idx if i not in chosen]

    sel = Selection(
        ground_truth=ground_truth,
        seed_set=seed_set,            # เรียงตามลำดับที่ถูกเลือก ไม่ใช่ตามดัชนี
        remaining=remaining,
        params={
            "random_seed": rng_seed,
            "ground_truth_size": gt_size,
            "seed_set_size": seed_size,
            "n_library": n,
            "picker": "MaxMinPicker (LazyBitVectorPick)",
            "fingerprint": "Morgan r={} bits={}".format(
                config["filters"]["morgan_radius"], config["filters"]["morgan_bits"]),
            "ground_truth_method": "สุ่มแบบตรึง seed (ตัวแทนประชากรที่ไม่เอนเอียง)",
            "seed_set_method": "MaxMinPicker (กระจายทั่ว chemical space)",
        },
    )
    sel.validate(n)
    return sel


def compare_against_random(
    smiles_list: Sequence[str],
    config: Mapping[str, Any],
    n_pick: int,
    n_repeats: int = 5,
) -> dict[str, float]:
    """
    เปรียบเทียบว่า MaxMinPicker ให้ชุดที่กระจายกว่าการสุ่มจริงไหม

    เป็นตัวเลขที่ตอบคำถามกรรมการได้ตรง ๆ ว่า "ทำไมไม่สุ่มเอา"
    ไม่ใช่แค่อ้างว่าทฤษฎีบอกว่าดีกว่า
    """
    fps = fingerprints_for(smiles_list, config)
    rng_seed = int(config["select"]["random_seed"])

    diverse_idx = pick_diverse_indices(fps, n_pick, rng_seed)
    diverse_score = mean_nearest_neighbour_distance(fps, diverse_idx)

    rng = random.Random(rng_seed)
    random_scores = []
    for _ in range(n_repeats):
        idx = rng.sample(range(len(fps)), n_pick)
        random_scores.append(mean_nearest_neighbour_distance(fps, idx))

    mean_random = sum(random_scores) / len(random_scores)
    return {
        "maxmin_diversity": diverse_score,
        "random_diversity_mean": mean_random,
        "random_diversity_min": min(random_scores),
        "random_diversity_max": max(random_scores),
        "improvement": diverse_score - mean_random,
        "n_pick": n_pick,
        "n_repeats": n_repeats,
    }


# ===========================================================================
# อ่านไลบรารีจากฐานข้อมูล
# ===========================================================================

def load_library_from_db(db: Database) -> tuple[list[int], list[str]]:
    """อ่านโมเลกุลทั้งหมดจากฐานข้อมูล คืน (molecule_id, smiles) เรียงตาม id"""
    rows = db.conn.execute(
        "SELECT id, smiles FROM molecules ORDER BY id").fetchall()
    if not rows:
        raise ValueError(
            "ไม่มีโมเลกุลในฐานข้อมูล — รัน src.generate ก่อน")
    return [int(r["id"]) for r in rows], [r["smiles"] for r in rows]


# ===========================================================================
# CLI
# ===========================================================================

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="แบ่งไลบรารีเป็น ground truth / seed set / ที่เหลือ")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--ground-truth-size", type=int)
    ap.add_argument("--seed-set-size", type=int)
    ap.add_argument("--out", default="data/processed/selection.json")
    ap.add_argument("--compare-random", action="store_true",
                    help="เทียบความกระจายกับการสุ่ม (ช้ากว่า แต่ได้ตัวเลขใส่รายงาน)")
    args = ap.parse_args(argv)

    config = load_config(args.config)
    db = Database(config["paths"]["database"], config=config)
    db.init_schema()
    mol_ids, smiles = load_library_from_db(db)

    print("=" * 62)
    print("ตอนที่ 3 — แบ่งไลบรารีสำหรับ docking และวัดผล")
    print("=" * 62)
    print("ไลบรารีในฐานข้อมูล : {:,} โมเลกุล".format(len(mol_ids)))

    sel = split_library(smiles, config,
                        ground_truth_size=args.ground_truth_size,
                        seed_set_size=args.seed_set_size)

    print()
    print("{:<26}{:>8}  {}".format("ส่วน", "จำนวน", "วิธีเลือก"))
    print("-" * 62)
    print("{:<26}{:>8,}  {}".format(
        "ground truth", len(sel.ground_truth), "สุ่ม (ตัวแทนที่ไม่เอนเอียง)"))
    print("{:<26}{:>8,}  {}".format(
        "seed set (AL รอบ 0)", len(sel.seed_set), "MaxMinPicker (กระจาย)"))
    print("{:<26}{:>8,}  {}".format(
        "รอ active learning เลือก", len(sel.remaining), "-"))
    print("-" * 62)
    print("{:<26}{:>8,}".format("รวม", sel.n_total))

    if args.compare_random:
        print("\nกำลังเทียบความกระจายกับการสุ่ม ...")
        stats = compare_against_random(smiles, config, len(sel.seed_set))
        print("  MaxMinPicker : {:.4f}".format(stats["maxmin_diversity"]))
        print("  สุ่ม (เฉลี่ย {} ครั้ง) : {:.4f}  (ช่วง {:.4f} – {:.4f})".format(
            stats["n_repeats"], stats["random_diversity_mean"],
            stats["random_diversity_min"], stats["random_diversity_max"]))
        print("  กระจายกว่า   : {:+.4f}".format(stats["improvement"]))
        sel.params["diversity_comparison"] = stats

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "params": sel.params,
        "ground_truth_molecule_ids": [mol_ids[i] for i in sel.ground_truth],
        "seed_set_molecule_ids": [mol_ids[i] for i in sel.seed_set],
        "remaining_molecule_ids": [mol_ids[i] for i in sel.remaining],
    }
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nบันทึกผลการแบ่ง -> {}".format(out))
    print("(เก็บเป็น molecule_id ไม่ใช่ลำดับในไฟล์ จึงอ้างอิงกับฐานข้อมูลได้ตรง)")
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
