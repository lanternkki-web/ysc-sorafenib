# -*- coding: utf-8 -*-
"""
braf.py — ตัวชี้วัดเสริม: แนวโน้มการจับ B-RAF

ทำไมต้องมี
---------------------------------------------------------------------------
ข้อเสนอ 6.2 ข้อ 1 ระบุเหตุผลไว้ว่า

    ข้อมูลของ B-RAF ใช้เพื่อประเมินข้อมูลเพิ่มเติมเกี่ยวกับแนวโน้มการจับ
    ต่อ B-RAF ซึ่งมีความเกี่ยวข้องกับการกระตุ้น MAPK แบบย้อนแย้งของ
    สารยับยั้ง RAF

และข้อ 6.3 ข้อ 6 กับข้อ 8 กำหนดให้รายงานเปอร์เซ็นไทล์ B-RAF ควบคู่ไปกับผล

🔴 สามข้อที่ไฟล์นี้ต้องไม่ทำเด็ดขาด
---------------------------------------------------------------------------
1. ห้ามแตะเกณฑ์คัดเลือก
   เกณฑ์ Pareto และ RSPI ใช้แค่ C-RAF กับ VEGFR2 ตามที่ประกาศไว้ในข้อเสนอ
   ถ้า B-RAF หลุดเข้าไป เกณฑ์จะเปลี่ยนโดยไม่มีอะไรฟ้อง และผลที่รันไปแล้ว
   394 CPU-hours จะเทียบกับผลใหม่ไม่ได้เลย

2. ห้ามเขียนทับตารางอันดับ
   ไฟล์นี้อ่าน data/processed/ranking.csv อย่างเดียว

3. ห้ามตั้งเกณฑ์ผ่าน/ไม่ผ่านของ B-RAF ขึ้นมาเอง
   ข้อเสนอไม่ได้กำหนดเกณฑ์ตัดไว้ จึงรายงานเป็นค่าเทียบกับซอราเฟนิบ
   ซึ่งเป็นจุดอ้างอิงเดียวกับที่ใช้ทั้งโครงงาน แล้วให้คนอ่านตัดสินเอง
   การตั้งเกณฑ์เองหลังเห็นข้อมูลคือการเพิ่มเกณฑ์ที่ไม่ได้ประกาศล่วงหน้า

ใช้งาน
---------------------------------------------------------------------------
    python -m src.cli braf
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import SetupError

DEFAULT_RANKING = "data/processed/ranking.csv"
DEFAULT_OUT = "data/processed/braf_supplementary.csv"
DEFAULT_SUMMARY = "data/processed/braf_supplementary.json"


def compare_to_sorafenib(value: float, reference: float) -> str:
    """คำบรรยายเทียบกับซอราเฟนิบ ไม่ใช่คำตัดสินผ่าน/ไม่ผ่าน"""
    if value > reference:
        return "สูงกว่าซอราเฟนิบ"
    if value < reference:
        return "ต่ำกว่าซอราเฟนิบ"
    return "เท่าซอราเฟนิบ"


def coverage(rows: Sequence[Mapping[str, Any]],
             braf_percentiles: Mapping[int, float]) -> tuple[int, int]:
    """คืน (จำนวนที่มีคะแนน B-RAF, จำนวนทั้งหมด)"""
    have = sum(1 for r in rows
               if int(r["molecule_id"]) in braf_percentiles)
    return have, len(rows)


def build_rows(rows: Sequence[Mapping[str, Any]],
               braf_percentiles: Mapping[int, float]) -> list[dict[str, Any]]:
    """
    เติมเปอร์เซ็นไทล์ B-RAF ให้เฉพาะโมเลกุลที่มีคะแนนจริง

    🔴 โมเลกุลที่ยังไม่ได้ dock ต้องไม่โผล่ในตาราง
    การใส่ช่องว่างแทนจะอ่านเหมือนว่า "จับ B-RAF ไม่ได้" ซึ่งคนละเรื่อง
    กับ "ยังไม่ได้วัด" และเป็นข้อสรุปทางเคมีที่ผิดอย่างสิ้นเชิง
    """
    out = [
        {**dict(r), "percentile_braf": float(braf_percentiles[int(r["molecule_id"])])}
        for r in rows if int(r["molecule_id"]) in braf_percentiles
    ]
    if not out:
        raise SetupError(
            "ไม่มีโมเลกุลไหนมีคะแนน B-RAF เลย\n"
            "  ต้องรันก่อน:\n"
            "    python -m src.cli dock --source reference\n"
            "    python -m src.cli dock")
    return out


def read_ranking(path=DEFAULT_RANKING) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        raise SetupError(
            "ไม่พบตารางอันดับ: {}\n  ต้องรันก่อน: python -m src.cli rank"
            .format(path))
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SetupError("ตารางอันดับว่าง: {}".format(path))
    return rows


def braf_receptor_name(config: Mapping[str, Any]) -> str:
    """ชื่อ receptor ของ B-RAF ใน config"""
    for key, rec in (config.get("receptors") or {}).items():
        if str(rec.get("target", "")).upper() == "BRAF":
            return key
    raise SetupError("ไม่มี receptor ของ B-RAF ใน config")


def braf_percentiles(db, config: Mapping[str, Any]) -> tuple[dict[int, float], float, int]:
    """
    เปอร์เซ็นไทล์ B-RAF ของผู้สมัคร และของซอราเฟนิบ

    ใช้สเกลเดียวกับที่โครงงานใช้ทุกที่ คือเทียบกับชุดสารอ้างอิงของเป้าหมายนั้น
    ไม่ใช่เทียบกันเองในกลุ่มผู้สมัคร ถ้าเทียบกันเอง ค่าจะเปลี่ยนไปทุกครั้ง
    ที่กลุ่มผู้สมัครเปลี่ยน และเทียบกับ C-RAF หรือ VEGFR2 ไม่ได้เลย
    """
    from .rank import to_percentiles
    from .rank_results import load_affinities, sorafenib_inchikey

    name = braf_receptor_name(config)
    scores = load_affinities(db, name)
    if not scores:
        raise SetupError(
            "ยังไม่มีคะแนน docking ของ {} เลย\n"
            "  ต้องรันก่อน:\n"
            "    python -m src.cli dock --source reference\n"
            "    python -m src.cli dock".format(name))

    reference = [v["affinity"] for v in scores.values()
                 if v["source"] == "reference"]
    if not reference:
        raise SetupError(
            "ยังไม่มีคะแนนของชุดสารอ้างอิง B-RAF จึงคิดเปอร์เซ็นไทล์ไม่ได้\n"
            "  ต้องรันก่อน: python -m src.cli dock --source reference")

    sora_key = sorafenib_inchikey(config)
    candidates = {mid: v for mid, v in scores.items()
                  if v["source"] != "reference"}
    ids = sorted(candidates)
    pcts = to_percentiles([candidates[i]["affinity"] for i in ids], reference)

    sora = float("nan")
    for mid, v in scores.items():
        if v["inchikey"] == sora_key:
            sora = to_percentiles([v["affinity"]], reference)[0]
            break

    return ({int(i): float(p) for i, p in zip(ids, pcts)}, sora,
            len(reference))


def summary(rows: Sequence[Mapping[str, Any]], sora: float,
            have: int, total: int, n_reference: int) -> str:
    L = ["ตัวชี้วัดเสริม — แนวโน้มการจับ B-RAF", ""]
    L += ["  {:<40}{:>10}".format("โมเลกุลที่มีคะแนน B-RAF",
                                  "{:,} / {:,}".format(have, total)),
          "  {:<40}{:>10,}".format("สารอ้างอิง B-RAF ที่ใช้คิดเปอร์เซ็นไทล์",
                                   n_reference),
          "  {:<40}{:>10.1f}".format("เปอร์เซ็นไทล์ B-RAF ของซอราเฟนิบ", sora),
          ""]

    passing = [r for r in rows if str(r.get("passes", "0")) in {"1", "True", "true"}]
    if passing:
        higher = sum(1 for r in passing if r["percentile_braf"] > sora)
        L += ["-" * 70, "",
              "  ในกลุ่มที่ผ่านเกณฑ์คัดเลือก {:,} ตัว".format(len(passing)),
              "    จับ B-RAF แน่นกว่าซอราเฟนิบ   {:,} ตัว".format(higher),
              "    จับ B-RAF อ่อนกว่าซอราเฟนิบ   {:,} ตัว"
              .format(len(passing) - higher), ""]

        L += ["  สิบอันดับแรกตามการจัดอันดับหลัก", "",
              "  {:>6}{:>12}{:>12}{:>12}  {}".format(
                  "อันดับ", "%C-RAF", "%VEGFR2", "%B-RAF", "เทียบซอราเฟนิบ"), ""]
        for r in passing[:10]:
            L.append("  {:>6}{:>12.1f}{:>12.1f}{:>12.1f}  {}".format(
                r.get("rank", "-"), float(r["percentile_craf"]),
                float(r["percentile_vegfr2"]), r["percentile_braf"],
                compare_to_sorafenib(r["percentile_braf"], sora)))

    L += ["", "-" * 70, "",
          "  🔴 ค่านี้เป็นตัวชี้วัดเสริม ไม่ได้อยู่ในเกณฑ์คัดเลือก",
          "     ข้อเสนอไม่ได้กำหนดเกณฑ์ตัดของ B-RAF ไว้ จึงไม่มีการตัดสิน",
          "     ผ่าน/ไม่ผ่าน รายงานเป็นค่าเทียบกับซอราเฟนิบเท่านั้น",
          "",
          "     ความเกี่ยวข้องคือการกระตุ้น MAPK แบบย้อนแย้งของสารยับยั้ง RAF",
          "     ตามที่ข้อเสนอข้อ 6.2 ระบุไว้"]
    return "\n".join(L)


def main(argv: Sequence[str] | None = None) -> int:
    from .db import Database, load_config

    ap = argparse.ArgumentParser(
        prog="python -m src.cli braf",
        description="ตัวชี้วัดเสริม — แนวโน้มการจับ B-RAF")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--ranking", default=DEFAULT_RANKING)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--summary", default=DEFAULT_SUMMARY)
    args = ap.parse_args(list(argv) if argv is not None else None)

    config = load_config(args.config)
    db = Database(config["paths"]["database"], config=config)
    db.init_schema()

    try:
        rows = read_ranking(args.ranking)
        pcts, sora, n_ref = braf_percentiles(db, config)
        filled = build_rows(rows, pcts)
        name = braf_receptor_name(config)
    except SetupError as exc:
        print("ยังทำขั้นตอนนี้ไม่ได้\n{}\n{}".format("-" * 62, exc),
              file=sys.stderr)
        return 1
    finally:
        db.close()

    have, total = coverage(rows, pcts)

    print("=" * 70)
    print(summary(filled, sora, have, total, n_ref))
    print("=" * 70)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["rank", "molecule_id", "percentile_craf", "percentile_vegfr2",
              "percentile_braf", "passes"]
    with open(out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(filled)

    Path(args.summary).write_text(json.dumps({
        "receptor": name, "n_with_braf": have, "n_total": total,
        "n_reference": n_ref, "sorafenib_percentile_braf": sora,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nเขียนผลแล้ว -> {}".format(out))
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
