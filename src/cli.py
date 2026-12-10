# -*- coding: utf-8 -*-
"""
cli.py — ประตูเดียวที่เรียกทุกขั้นตอนของ pipeline ได้

ทำไมต้องมี CLI รวม
---------------------------------------------------------------------------
แต่ละโมดูลมี CLI ของตัวเองอยู่แล้ว แต่การจำว่าขั้นตอนไหนอยู่โมดูลไหน
เป็นภาระที่ไม่จำเป็น และทำให้คนที่มาอ่าน repo ทีหลัง (รวมถึงกรรมการ)
ไม่เห็นภาพรวมว่า pipeline มีกี่ขั้นและเรียงกันอย่างไร

ไฟล์นี้จึงเป็นสารบัญที่รันได้ พิมพ์ `python -m src.cli` เปล่า ๆ
จะเห็นทุกขั้นตอนเรียงตามลำดับที่ต้องทำ

ลำดับการใช้งานทั้งโครงงาน
---------------------------------------------------------------------------
    python -m src.cli generate --mode import --csv ligands/library_filtered.csv
    python -m src.cli select
    python -m src.cli etl-chembl
    python -m src.cli reference-set      # ชุดอ้างอิงสำหรับทำ percentile
    python -m src.cli benchmark            # วัดว่าเครื่องนี้ควรรันกี่ process
    python -m src.cli enqueue              # สร้างคิวงาน docking
    python -m src.cli dock --shard 0 --of 2
    python -m src.cli status               # ดูความคืบหน้า
    python -m src.cli complexity           # วัดเวลา Pareto สองเวอร์ชัน
"""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

# ลำดับขั้นตอนของ pipeline พร้อมคำอธิบายสั้น ๆ
# เก็บเป็นข้อมูลเพื่อให้ข้อความช่วยเหลือกับการส่งต่อคำสั่งใช้แหล่งเดียวกัน
STEPS: list[tuple[str, str, str]] = [
    ("generate",   "src.generate",  "ตอนที่ 1 — สร้างไลบรารีด้วย CReM หรือนำเข้าของเดิม"),
    ("select",     "src.select",    "ตอนที่ 3 — แบ่ง ground truth / seed set / ที่เหลือ"),
    ("etl-chembl", "src.etl_chembl", "ตอนที่ 4 — ดึงและคัดกรอง IC50 จาก ChEMBL"),
    ("reference-set", "src.reference_set",
     "ตอนที่ 4 — เลือกชุดสารอ้างอิงแล้วสร้าง worklist สำหรับ dock"),
    ("load-reference", "src.reference_db", "ตอนที่ 4 — นำชุดสารอ้างอิงเข้าฐานข้อมูลเพื่อรอ dock"),
    ("benchmark",  "src.benchmark", "ตอนที่ 5 — วัดว่าเครื่องนี้ควรรัน docking กี่ process"),
    ("enqueue",    "src.worker",    "ตอนที่ 5 — สร้างคิวงาน docking"),
    ("dock",       "src.worker",    "ตอนที่ 5 — เริ่ม docking (รองรับ --shard N --of M)"),
    ("split-work", "src.split_work", "ตอนที่ 5 — วางแผนแบ่งงาน docking ข้ามเครื่อง"),
    ("prune-queue", "src.prune_queue", "ลบงานที่ยังไม่ได้ทำออกจากคิว (ไม่แตะงานที่มีคะแนนแล้ว)"),
    ("status",     "src.worker",    "ตอนที่ 5 — ดูความคืบหน้าของคิวงาน"),
    ("surrogate",  "src.surrogate", "ตอนที่ 6 — เทรนโมเดลทำนายคะแนน แล้วทำนายทั้งไลบรารี"),
    ("cascade",    "src.cascade",   "ตอนที่ 7 — เทียบกลยุทธ์เลือกโมเลกุลมา dock (active learning)"),
    ("import-legacy", "src.import_legacy", "นำผล docking จากสคริปต์รุ่นเก่า (results.csv) เข้าฐานข้อมูล"),
    ("merge",      "src.merge_results", "รวมไฟล์ results.csv ของสคริปต์รุ่นเก่า (legacy/dock_runner.py)"),
    ("merge-db",   "src.merge_db",  "รวมฐานข้อมูล .sqlite จากหลายเครื่อง — ใช้กับผลของ dock --shard"),
    ("report",     "src.run_report", "วิเคราะห์ว่าเกิดอะไรขึ้นจริงระหว่างการรัน docking"),
    ("add-parent", "src.add_parent", "เติมซอราเฟนิบเข้าไลบรารี เพื่อใช้เป็นจุดอ้างอิงของเกณฑ์"),
    ("rank",       "src.rank_results", "ตอนที่ 8 — จัดอันดับอนุพันธ์จากคะแนน docking จริง"),
    ("complexity", "src.rank",      "ตอนที่ 8 — วัดเวลา Pareto front สองเวอร์ชัน"),
    ("rspi-alpha", "src.rspi_alpha", "ตอนที่ 8 — RSPI ถ่วงน้ำหนัก + วัดจุดอ่อนของสูตรเดิม"),
    ("novelty",    "src.novelty",   "ตอนที่ 9 — อนุพันธ์ที่ได้เป็นของใหม่จริงไหม เทียบ ChEMBL"),
    ("scaffold-baseline", "src.scaffold_baseline",
     "ตอนที่ 9 — วัดว่าการคุมโครงสร้างแกนมีผลจริงแค่ไหน"),
    ("sync",       "src.sync",      "ดึงโค้ดใหม่จาก GitHub โดยไม่ติดไฟล์ผลที่เพิ่งรัน"),
    ("seed-variance", "src.seed_variance",
     "ตรวจความสม่ำเสมอของผลเมื่อเปลี่ยน random seed ของ docking"),
    ("save-results", "src.save_results",
     "บันทึกผลการทดลองขึ้น GitHub"),
    ("peek-db", "src.peek_db",
     "ดูว่าไฟล์ .sqlite แต่ละไฟล์มีผลอะไรอยู่ (อ่านอย่างเดียว)"),
    ("braf", "src.braf",
     "ตัวชี้วัดเสริม — แนวโน้มการจับ B-RAF (ไม่อยู่ในเกณฑ์คัดเลือก)"),
    ("consistency", "src.consistency",
     "สมมติฐาน 3.2 — ความคงเส้นคงวาของอันดับข้ามโครงสร้างโปรตีน"),
    ("ml-benchmark", "src.ml_benchmark",
     "ตอนที่ 6 — เทียบ ridge / RF / LightGBM / XGBoost บนการแบ่งชุดเดียวกัน"),
    ("validation-set", "src.validation_set",
     "เตรียมชุดตรวจสมมติฐานจากสารที่มี IC50 วัดจริงทั้งสองเป้าหมาย"),
    ("baselines",  "src.baselines", "ตอนที่ 9 — เลือกสารด้วยวิธีเปรียบเทียบ 5 วิธี บนกลุ่มเดียวกัน"),
    ("evaluate",   "src.evaluate",  "ตอนที่ 10 — ตัดสินด้วยเกณฑ์จากข้างนอก (ฤทธิ์จริง + CRR)"),
    ("uncertainty", "src.uncertainty",
     "ตอนที่ 10 — งบประมาณความไม่แน่นอน: noise มาจากไหน และกินกำลังเท่าไร"),
    ("mmp",        "src.mmp",       "ตอนที่ 11 — การแทนที่หมู่ไหนทำให้เลือกจำเพาะดีขึ้น"),
    ("figures",    "src.figures",   "ตอนที่ 12 — สร้างรูปสำหรับโปสเตอร์จากไฟล์ผลลัพธ์จริง"),
    ("dashboard",  "src.dashboard", "ตอนที่ 13 — หน้าเว็บสำรวจผล เปิดได้โดยไม่ต้องต่อเน็ต"),
    ("dude",       "src.dude",      "ตรวจสอบว่า docking แยกสารออกฤทธิ์จากสารหลอกได้จริงไหม"),
    ("ensemble",   "src.ensemble",  "รวมคะแนน docking ข้ามโครงสร้าง (MIN / ECR) ฝั่ง VEGFR2 + วัดผลต่าง"),
    ("admet",      "src.admet",     "ข้อเสนอ 6.1 ข้อ 5 — SwissADME + ProTox เป็นธงเตือน"),
    ("indices",    "src.selectivity_indices", "เทียบ RSPI กับดัชนีความจำเพาะที่อ้างอิงวรรณกรรมได้"),
    ("conformal",  "src.conformal", "วัดความครอบคลุม split-conformal บนชุดที่กันไว้ (scaffold hold-out)"),
    ("al-multiseed", "src.cascade", "ตอนที่ 7 — รัน active learning ซ้ำหลาย seed แล้วรายงานค่าเฉลี่ย + ช่วงความเชื่อมั่น"),
    ("doctor",     "src.cli",       "ตรวจสภาพแวดล้อมของเครื่องนี้ (รันก่อนเริ่มงานบนเครื่องใหม่)"),
]


# แพ็กเกจที่ต้องมีเวอร์ชันตรงกันทั้งสองเครื่อง
# 🔴 ถ้าเวอร์ชันต่างกัน ผลการคำนวณอาจต่างกันโดยไม่มีใครรู้
# RDKit คนละเวอร์ชันให้ canonical SMILES ต่างกันได้
# Meeko คนละเวอร์ชันเขียน PDBQT ต่างกันได้ -> คะแนน docking ต่าง
# ชื่อ conda environment ที่เอกสารของโครงงานนี้ใช้
# เป็นเพียงคำแนะนำ ไม่ใช่ข้อบังคับ — doctor จะบอกให้รัน `conda env list`
# ควบคู่ไปด้วยเสมอ เผื่อเครื่องไหนตั้งชื่อต่างออกไป
PROJECT_ENV_NAME = "ysc"

REQUIRED_PACKAGES = [
    ("rdkit", "2026.09.1"),
    ("meeko", "0.8.0"),
    ("crem", "0.3.2"),
    ("dimorphite-dl", "2.1.0"),
    ("numpy", None),
    ("scipy", None),
    ("pandas", None),
    ("scikit-learn", None),
    ("matplotlib", None),
    ("plotly", None),
    # สองตัวนี้ใช้ใน ml-benchmark — ไม่ตรึงเวอร์ชัน เพราะวิธีเทียบแบบจับคู่
    # รับมือความต่างของเวอร์ชันได้แล้ว แต่ต้องมีอยู่ ไม่งั้นคำสั่งข้ามโมเดลไป
    ("lightgbm", None),
    ("xgboost", None),
    ("psutil", None),
    ("pyyaml", None),
    ("pytest", None),
]


def normalize_version(v: str) -> tuple:
    """
    แปลงเลขเวอร์ชันให้เทียบกันได้ตรงความหมาย ไม่ใช่เทียบตัวอักษร

    pip ตัดศูนย์นำหน้าออก "2026.09.1" จึงกลายเป็น "2026.9.1"
    ซึ่งเป็นเวอร์ชันเดียวกัน แต่ถ้าเทียบเป็นสตริงจะบอกว่าไม่ตรง
    ทำให้ขึ้นคำเตือนผิด ๆ แล้วผู้ใช้จะเริ่มไม่เชื่อคำเตือนของเรา
    ซึ่งอันตรายกว่าไม่มีคำเตือนเลย
    """
    parts = []
    for chunk in str(v).replace("-", ".").split("."):
        parts.append(int(chunk) if chunk.isdigit() else chunk)
    return tuple(parts)


def run_doctor(argv: Sequence[str]) -> int:
    """
    ตรวจว่าเครื่องนี้พร้อมทำงานไหม และเวอร์ชันตรงกับที่โครงงานกำหนดหรือเปล่า

    รันก่อนเริ่มงานบนเครื่องใหม่เสมอ เพราะถ้าเวอร์ชันต่างกันระหว่างสองเครื่อง
    ผลที่ได้จะเทียบกันไม่ได้ และจะรู้ตัวก็ต่อเมื่อ dock ไปหลายพันงานแล้ว
    """
    import importlib
    import importlib.metadata as md
    import os
    import platform
    import sys as _sys
    from pathlib import Path

    env_name = os.environ.get("CONDA_DEFAULT_ENV") or "(ไม่ได้ใช้ conda)"

    print("=" * 66)
    print("ตรวจสภาพแวดล้อมของเครื่องนี้")
    print("=" * 66)
    print("ระบบปฏิบัติการ : {} {}".format(platform.system(), platform.release()))
    print("Python         : {}".format(platform.python_version()))
    print("conda env      : {}".format(env_name))
    print("ที่อยู่ Python  : {}".format(_sys.executable))
    print()

    problems: list[str] = []
    print("{:<18}{:<16}{:<16}{}".format("แพ็กเกจ", "ที่มี", "ที่ต้องการ", "ผล"))
    print("-" * 66)
    for name, wanted in REQUIRED_PACKAGES:
        try:
            got = md.version(name)
        except Exception:
            print("{:<18}{:<16}{:<16}{}".format(name, "ไม่มี", wanted or "-", "ขาด"))
            problems.append("ไม่ได้ติดตั้ง {}".format(name))
            continue
        if wanted and normalize_version(got) != normalize_version(wanted):
            print("{:<18}{:<16}{:<16}{}".format(name, got, wanted, "เวอร์ชันไม่ตรง"))
            problems.append("{} เป็น {} แต่ต้องการ {}".format(name, got, wanted))
        else:
            print("{:<18}{:<16}{:<16}{}".format(name, got, wanted or "-", "ผ่าน"))

    print()

    # 🔴 สาเหตุที่พบบ่อยที่สุดของ "แพ็กเกจขาดทั้งแผง" คือยืนผิด environment
    # ไม่ใช่ติดตั้งไม่ครบ ต้องแยกสองกรณีนี้ให้ออก ไม่งั้นผู้ใช้จะไปไล่ลงแพ็กเกจใหม่
    # ทั้งที่ของมีอยู่แล้วใน environment อื่น
    missing = [n for n, _w in REQUIRED_PACKAGES
               if any(p.startswith("ไม่ได้ติดตั้ง {}".format(n)) for p in problems)]
    wrong_env = len(missing) >= 3

    if wrong_env:
        print("=" * 66)
        print("🔴 แพ็กเกจขาด {} ตัว — เกือบแน่นอนว่ายืนผิด environment".format(
            len(missing)))
        print("=" * 66)
        print("ตอนนี้อยู่ใน environment ชื่อ: {}".format(env_name))
        print()
        print("แก้ด้วยคำสั่งนี้")
        print()
        print("    conda activate {}".format(PROJECT_ENV_NAME))
        print()
        print("ถ้าขึ้นว่าไม่พบ environment ชื่อนั้น ให้ดูว่ามีอะไรบ้างด้วย")
        print()
        print("    conda env list")
        print()
        print("แล้วรัน  python -m src.cli doctor  ใหม่อีกครั้ง")
        print("(ยังไม่ต้องติดตั้งแพ็กเกจใหม่ ของน่าจะมีอยู่แล้วใน environment อื่น)")
        return 1

    config_path = Path("config/config.yaml")
    if config_path.exists():
        try:
            from .db import config_hash, load_config
            cfg = load_config(config_path)
        except ImportError as exc:
            # ไปต่อไม่ได้ แต่ต้องไม่โยน traceback ใส่หน้าผู้ใช้
            # เพราะ doctor คือเครื่องมือที่มีไว้ "อธิบายปัญหา" ไม่ใช่สร้างปัญหาเพิ่ม
            print("อ่าน config ไม่ได้: ขาดแพ็กเกจ {}".format(exc.name))
            problems.append("ขาดแพ็กเกจ {} จึงอ่าน config ไม่ได้".format(exc.name))
            print()
            print("พบปัญหา {} อย่าง:".format(len(problems)))
            for p_ in problems:
                print("  - {}".format(p_))
            return 1
        print("config hash    : {}".format(config_hash(cfg)[:16]))
        print("  🔴 ค่านี้ต้องตรงกันทั้งสองเครื่อง ถ้าต่างแปลว่าใช้พารามิเตอร์คนละชุด")
        vina = cfg.get("docking", {}).get("vina_exe")
        if vina:
            exists = Path(vina).exists()
            print("vina           : {}  {}".format(
                vina, "พบไฟล์" if exists else "ไม่พบไฟล์"))
            if not exists:
                problems.append("ไม่พบ vina ที่ {}".format(vina))
    else:
        problems.append("ไม่พบ config/config.yaml — อยู่ผิดโฟลเดอร์หรือยังไม่ได้ clone")
        print("ไม่พบ config/config.yaml")
        print("  ต้องรันคำสั่งนี้จากโฟลเดอร์ที่ clone repo มา")

    print()
    if problems:
        print("พบปัญหา {} อย่าง:".format(len(problems)))
        for p in problems:
            print("  - {}".format(p))

        # 🔴 บอกปัญหาแล้วต้องบอกวิธีแก้ด้วย
        #
        # เครื่องของเพื่อนร่วมทีมติดอยู่ที่ "ไม่ได้ติดตั้ง xgboost" หลายวัน
        # เพราะ doctor บอกแค่ว่าขาด ไม่ได้บอกว่าพิมพ์อะไรถึงจะได้มา
        # และแพ็กเกจนั้นไม่ได้อยู่ใน requirements.txt ให้ไปอ่านเอาด้วย
        if missing:
            print()
            print("ติดตั้งที่ขาดด้วยคำสั่งนี้ (ใน environment {})".format(
                PROJECT_ENV_NAME))
            print()
            print("    pip install {}".format(" ".join(missing)))
            print()
            print("ถ้าเป็นแพ็กเกจที่ต้องลงผ่าน conda ให้ใช้")
            print()
            print("    conda install -c conda-forge {}".format(" ".join(missing)))
        return 1
    print("พร้อมทำงาน")
    return 0


def build_parser() -> argparse.ArgumentParser:
    lines = ["ขั้นตอนทั้งหมดของ pipeline เรียงตามลำดับที่ต้องทำ:", ""]
    for name, _module, desc in STEPS:
        lines.append("  {:<14} {}".format(name, desc))
    lines += [
        "",
        "ดูตัวเลือกของแต่ละขั้นตอน:  python -m src.cli <ขั้นตอน> --help",
        "",
        "ตัวอย่างการแบ่งงานสองเครื่อง:",
        "  เครื่อง A:  python -m src.cli dock --selected-by dude",
        "  เครื่อง B:  python -m src.cli dock",
        "",
        "  (--shard 0 --of 2 ก็แบ่งได้ แต่ใช้ได้ต่อเมื่อคิวงานของสองเครื่อง",
        "   เหมือนกันทุก id ถ้าเครื่องไหนเข้าคิวเพิ่มทีหลัง งานบางชิ้น",
        "   จะไม่มีเครื่องไหนรับไปทำเลย)",
    ]
    return argparse.ArgumentParser(
        prog="python -m src.cli",
        description="\n".join(lines),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        add_help=True,
    )


def dispatch(command: str, rest: Sequence[str]) -> int:
    """
    ส่งต่อคำสั่งไปยังโมดูลที่รับผิดชอบ

    ขั้นตอน enqueue / dock / status เป็น subcommand ของ src.worker อยู่แล้ว
    จึงแปลงชื่อให้ตรงกันก่อนส่งต่อ ส่วนขั้นตอนอื่นส่งอาร์กิวเมนต์ไปตรง ๆ
    """
    if command == "split-work":
        from .split_work import main as m
        return m(list(rest))

    if command == "prune-queue":
        from .prune_queue import main as m
        return m(list(rest))

    if command in {"enqueue", "status"}:
        from .worker import main as worker_main
        return worker_main([command, *rest])

    if command == "dock":
        # "dock" ของ CLI รวม = "run" ของ src.worker
        from .worker import main as worker_main
        return worker_main(["run", *rest])

    if command == "generate":
        from .generate import main as m
        return m(list(rest))

    if command == "select":
        from .select import main as m
        return m(list(rest))

    if command == "etl-chembl":
        from .etl_chembl import main as m
        return m(list(rest))

    if command == "reference-set":
        from .reference_set import main as m
        return m(list(rest))

    if command == "load-reference":
        from .reference_db import main as m
        return m(list(rest))

    if command == "benchmark":
        from .benchmark import main as m
        return m(list(rest))

    if command == "add-parent":
        from .add_parent import main as m
        return m(list(rest))

    if command == "rank":
        from .rank_results import main as m
        return m(list(rest))

    if command == "complexity":
        from .rank import main as m
        return m(list(rest))

    if command == "surrogate":
        from .surrogate import main as m
        return m(list(rest))

    if command == "validation-set":
        from .validation_set import main as m
        return m(list(rest))

    if command == "novelty":
        from .novelty import main as m
        return m(list(rest))

    if command == "scaffold-baseline":
        from .scaffold_baseline import main as m
        return m(list(rest))

    if command == "sync":
        from .sync import main as m
        return m(list(rest))

    if command == "seed-variance":
        from .seed_variance import main as m
        return m(rest)

    if command == "save-results":
        from .save_results import main as m
        return m(rest)

    if command == "peek-db":
        from .peek_db import main as m
        return m(rest)

    if command == "braf":
        from .braf import main as m
        return m(rest)

    if command == "consistency":
        from .consistency import main as m
        return m(rest)

    if command == "uncertainty":
        from .uncertainty import main as m
        return m(list(rest))

    if command == "ml-benchmark":
        from .ml_benchmark import main as m
        return m(list(rest))

    if command == "rspi-alpha":
        from .rspi_alpha import main as m
        return m(list(rest))

    if command == "dude":
        from .dude import main as m
        return m(list(rest))

    if command == "ensemble":
        from .ensemble import main as m
        return m(list(rest))

    if command == "admet":
        from .admet import main as m
        return m(list(rest))

    if command == "indices":
        from .selectivity_indices import main as m
        return m(list(rest))

    if command == "conformal":
        from .conformal import main as m
        return m(list(rest))

    if command == "dashboard":
        from .dashboard import main as m
        return m(list(rest))

    if command == "figures":
        from .figures import main as m
        return m(list(rest))

    if command == "mmp":
        from .mmp import main as m
        return m(list(rest))

    if command == "evaluate":
        from .evaluate import main as m
        return m(list(rest))

    if command == "baselines":
        from .baselines import main as m
        return m(list(rest))

    if command == "cascade":
        from .cascade import main as m
        return m(list(rest))

    if command == "al-multiseed":
        from .cascade import main_multiseed as m
        return m(list(rest))

    if command == "import-legacy":
        from .import_legacy import main as m
        return m(list(rest))

    if command == "merge":
        from .merge_results import main as m
        return m(list(rest))

    if command == "merge-db":
        from .merge_db import main as m
        return m(list(rest))

    if command == "report":
        from .run_report import main as m
        return m(list(rest))

    if command == "doctor":
        return run_doctor(rest)

    raise ValueError("ไม่รู้จักขั้นตอน: {}".format(command))


def force_utf8_output() -> None:
    """
    บังคับให้ stdout/stderr เป็น UTF-8 เสมอ

    ทำไมต้องบังคับ
    ------------------------------------------------------------------
    บน Windows เมื่อผลลัพธ์ไม่ได้ออกหน้าจอโดยตรง — เช่น `| more`,
    `> ไฟล์.txt` หรือส่งต่อให้โปรแกรมอื่น — Python จะเลิกใช้ UTF-8
    แล้วกลับไปใช้ encoding ของเครื่อง (มักเป็น cp1252) ซึ่งเขียนอักษรไทย
    ไม่ได้เลย โปรแกรมจึงพังด้วย UnicodeEncodeError ทั้งที่ยังไม่ได้ทำอะไรผิด

        UnicodeEncodeError: 'charmap' codec can't encode characters

    ข้อความทุกบรรทัดของโปรแกรมนี้เป็นภาษาไทย ถ้าปล่อยไว้เท่ากับ
    ใช้ redirect ไม่ได้เลย ซึ่งเป็นวิธีที่ผู้ใช้ต้องใช้เวลาจะเก็บผล
    ไว้ส่งให้คนอื่นดู หรือแนบไปในรายงาน

    errors="replace" เป็นตาข่ายรองชั้นสุดท้าย เผื่อเจอปลายทางที่แปลก
    จริง ๆ — ยอมให้ตัวอักษรบางตัวเพี้ยน ดีกว่าทั้งคำสั่งพังทั้งอัน
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue                      # ถูกแทนที่ด้วย StringIO ในเทสต์
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):     # pragma: no cover - ปลายทางแปลก
            pass


def main(argv: Sequence[str] | None = None) -> int:
    force_utf8_output()
    args = list(sys.argv[1:] if argv is None else argv)
    known = {name for name, _m, _d in STEPS}

    if not args or args[0] in {"-h", "--help", "help"}:
        build_parser().print_help()
        return 0

    command = args[0]
    if command not in known:
        print("ไม่รู้จักขั้นตอน '{}'\n".format(command))
        build_parser().print_help()
        return 2

    # ดักเฉพาะ SetupError เท่านั้น ไม่ดัก Exception ทั้งหมด
    # เพราะถ้ากลบบั๊กจริงไว้ใต้ข้อความสวย ๆ จะหาสาเหตุไม่เจอเลย
    # ซึ่งแย่กว่า traceback น่าเกลียดมาก
    from .errors import SetupError
    try:
        return dispatch(command, args[1:])
    except SetupError as exc:
        print()
        print("ยังทำขั้นตอนนี้ไม่ได้")
        print("-" * 62)
        print(exc)
        print()
        print("ดูลำดับขั้นตอนทั้งหมดได้ด้วย: python -m src.cli")
        return 1


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
