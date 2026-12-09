#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
driver.py — ตัวขับโครงงาน ysc-sorafenib สำหรับ agent

ทำไมต้องมีไฟล์นี้
---------------------------------------------------------------------------
โครงงานนี้เป็น CLI ที่เขียนผลลงฐานข้อมูล SQLite และโฟลเดอร์ data/processed
ถ้า agent รันคำสั่งตรง ๆ เพื่อ "ลองดูว่าใช้ได้ไหม" มันจะเขียนทับผลการทดลอง
ที่ใช้เวลา docking หลายสิบชั่วโมงกว่าจะได้มา และไม่มีอะไรเตือน

driver.py จึงรันทุกอย่างใน **สำเนาที่แยกออกมา** (scratch workspace)
ฐานข้อมูลจริงและผลจริงใน repo ไม่ถูกแตะเลย

คำสั่ง
---------------------------------------------------------------------------
    python .claude/skills/run-ysc-sorafenib/driver.py check
        รายงานสภาพแวดล้อม — แพ็กเกจ, vina, ข้อมูลที่ commit ไว้

    python .claude/skills/run-ysc-sorafenib/driver.py dock-one
        dock ซอราเฟนิบกับ C-RAF จริง ๆ หนึ่งงาน แล้วพิมพ์คะแนนออกมา
        เป็นทางที่สั้นที่สุดที่พิสูจน์ว่า "ท่อ docking ทำงานได้บนเครื่องนี้"

    python .claude/skills/run-ysc-sorafenib/driver.py analysis
        รันขั้นวิเคราะห์ทั้งสายจากข้อมูลที่ commit ไว้ (ไม่ dock)

    python .claude/skills/run-ysc-sorafenib/driver.py figures
        สร้างรูปทั้งหมด + dashboard แล้วถ่ายภาพหน้า dashboard

    python .claude/skills/run-ysc-sorafenib/driver.py smoke
        ทั้งหมดข้างบนตามลำดับ แล้วสรุปเป็นตารางผ่าน/ไม่ผ่าน

ตัวเลือกร่วม
---------------------------------------------------------------------------
    --scratch DIR    โฟลเดอร์ทำงาน (ค่าตั้งต้น: /tmp/ysc-scratch)
    --keep           ไม่ลบ scratch ทิ้งหลังรันเสร็จ (ค่าตั้งต้นคือเก็บไว้)
    --vina PATH      ตำแหน่ง vina (ค่าตั้งต้น: หาจาก PATH แล้ว /opt/vina/vina)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DEFAULT_SCRATCH = Path("/tmp/ysc-scratch")

# แพ็กเกจที่ต้องมีจึงจะรันขั้นวิเคราะห์ได้
# gemmi ไม่ได้อยู่ใน requirements.txt แต่ meeko 0.8.0 import มันตอน import
REQUIRED = ["rdkit", "scipy", "numpy", "pandas", "sklearn", "yaml",
            "matplotlib", "plotly", "psutil", "pytest"]
DOCKING_ONLY = ["meeko", "crem", "gemmi", "dimorphite_dl"]

GREEN, RED, YELLOW, DIM, OFF = "\033[32m", "\033[31m", "\033[33m", "\033[2m", "\033[0m"


def say(msg: str, *, color: str = "") -> None:
    print("{}{}{}".format(color, msg, OFF if color else ""), flush=True)


def run(cmd: list[str], *, cwd: Path | None = None, env: dict | None = None,
        timeout: int = 1800) -> tuple[int, str]:
    """รันคำสั่ง คืน (exit code, ผลรวม stdout+stderr)"""
    t0 = time.time()
    proc = subprocess.run(
        cmd, cwd=str(cwd or REPO), env={**os.environ, **(env or {})},
        capture_output=True, text=True, timeout=timeout)
    out = (proc.stdout or "") + (proc.stderr or "")
    say("    {}[{:.1f}s] {}{}".format(
        DIM, time.time() - t0, " ".join(cmd[:6]), OFF))
    return proc.returncode, out


# ===========================================================================
# สภาพแวดล้อม
# ===========================================================================

def find_vina(explicit: str | None) -> str | None:
    if explicit:
        return explicit if Path(explicit).exists() else None
    found = shutil.which("vina")
    if found:
        return found
    for guess in ("/opt/vina/vina", "/opt/vina-dl/vina_1.2.7_linux_x86_64",
                  "/usr/local/bin/vina"):
        if Path(guess).exists():
            return guess
    return None


def cmd_check(args) -> bool:
    say("== สภาพแวดล้อม ==")
    ok = True

    say("  python {}".format(sys.version.split()[0]))

    import importlib
    missing = []
    for mod in REQUIRED:
        try:
            importlib.import_module(mod)
        except Exception:
            missing.append(mod)
    if missing:
        say("  แพ็กเกจที่ขาด (ขั้นวิเคราะห์): {}".format(", ".join(missing)), color=RED)
        say("    แก้ด้วย: pip install -r requirements.txt", color=DIM)
        ok = False
    else:
        say("  แพ็กเกจขั้นวิเคราะห์ครบ", color=GREEN)

    dock_missing = []
    for mod in DOCKING_ONLY:
        try:
            importlib.import_module(mod)
        except Exception:
            dock_missing.append(mod)
    if dock_missing:
        say("  แพ็กเกจที่ขาด (ขั้น docking): {}".format(", ".join(dock_missing)),
            color=YELLOW)
        if "gemmi" in dock_missing:
            say("    gemmi ไม่ได้อยู่ใน requirements.txt แต่ meeko 0.8.0 ต้องใช้",
                color=DIM)
            say("    แก้ด้วย: pip install gemmi", color=DIM)
    else:
        say("  แพ็กเกจขั้น docking ครบ", color=GREEN)

    vina = find_vina(args.vina)
    if vina:
        rc, out = run([vina, "--version"], timeout=60)
        say("  vina: {} ({})".format(vina, out.strip().splitlines()[0] if out.strip() else "?"),
            color=GREEN if rc == 0 else RED)
    else:
        say("  vina: ไม่พบ — dock-one จะข้าม", color=YELLOW)
        say("    config ชี้ไป C:/tools/vina/vina.exe ซึ่งเป็นเส้นทางบนวินโดวส์",
            color=DIM)

    db = REPO / "db" / "ysc.sqlite"
    if db.exists():
        import sqlite3
        conn = sqlite3.connect(db)
        n_scores = conn.execute("SELECT count(*) FROM scores").fetchone()[0]
        n_mol = conn.execute("SELECT count(*) FROM molecules").fetchone()[0]
        conn.close()
        say("  ฐานข้อมูล: {:,} คะแนน · {:,} โมเลกุล".format(n_scores, n_mol),
            color=GREEN)
    else:
        say("  ไม่พบ db/ysc.sqlite — ขั้นวิเคราะห์รันไม่ได้", color=RED)
        ok = False

    return ok


# ===========================================================================
# scratch workspace — กันไม่ให้ไปแตะผลจริง
# ===========================================================================

#: ไฟล์หมายว่าโฟลเดอร์นี้เป็นของ driver จริง ๆ ลบทิ้งได้
MARKER = ".ysc-scratch"


def guard_scratch(scratch: Path) -> Path:
    """
    ตรวจว่า --scratch ที่ส่งมา ลบทิ้งได้จริงโดยไม่พาอะไรไปด้วย

    🔴 driver ลบโฟลเดอร์นี้ทิ้งทุกครั้งก่อนสร้างใหม่ ถ้าใครเผลอส่ง
    --scratch . หรือ --scratch ~ เข้ามา จะลบ repo หรือโฮมไดเรกทอรีทั้งก้อน
    เครื่องมือที่มีไว้กันข้อมูลหาย ต้องไม่เป็นตัวทำข้อมูลหายเสียเอง
    """
    scratch = scratch.expanduser().resolve()
    if len(scratch.parts) < 3:
        raise SystemExit("--scratch ตื้นเกินไป: {}".format(scratch))
    for other in (REPO, Path.home()):
        try:
            other = other.resolve()
        except OSError:
            continue
        if scratch == other or other.is_relative_to(scratch):
            raise SystemExit(
                "--scratch ชี้ทับ {} ซึ่ง driver จะลบทิ้ง "
                "เลือกที่อื่น เช่น /tmp/ysc-scratch".format(other))
    if scratch.exists() and not (scratch / MARKER).exists() \
            and any(scratch.iterdir()):
        raise SystemExit(
            "{} มีไฟล์อยู่แล้วและไม่มีไฟล์หมาย {} "
            "จึงไม่ลบทิ้ง เลือกโฟลเดอร์ว่างหรือ scratch เดิมของ driver"
            .format(scratch, MARKER))
    return scratch


def mark_scratch(scratch: Path) -> Path:
    """สร้างโฟลเดอร์พร้อมไฟล์หมาย เพื่อให้รอบถัดไปลบทิ้งได้"""
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / MARKER).write_text("", encoding="utf-8")
    return scratch


def make_scratch(scratch: Path, vina: str | None) -> Path:
    """
    สร้างสำเนาที่แยกออกมา แล้วคืนตำแหน่ง config ที่ชี้เข้าสำเนานั้น

    🔴 เหตุผลที่ต้องทำ — คำสั่งอย่าง enqueue/dock เขียนลง db โดยตรง
    ถ้า agent รันบน db จริงเพื่อ "ลองดู" ผล docking หลายหมื่นงานจะปนเปื้อน
    โดยไม่มีอะไรเตือน และย้อนกลับไม่ได้ถ้าไม่ได้ commit ไว้
    """
    scratch = guard_scratch(scratch)
    if scratch.exists():
        shutil.rmtree(scratch)
    mark_scratch(scratch)
    (scratch / "db").mkdir(parents=True)
    shutil.copy2(REPO / "db" / "ysc.sqlite", scratch / "db" / "ysc.sqlite")
    shutil.copytree(REPO / "data" / "processed", scratch / "data" / "processed")
    (scratch / "figures").mkdir(parents=True, exist_ok=True)
    (scratch / "data" / "interim").mkdir(parents=True, exist_ok=True)

    import yaml
    with open(REPO / "config" / "config.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["paths"]["database"] = str(scratch / "db" / "ysc.sqlite")
    cfg["paths"]["data_processed"] = str(scratch / "data" / "processed")
    cfg["paths"]["data_interim"] = str(scratch / "data" / "interim")
    cfg["paths"]["figures"] = str(scratch / "figures")
    if vina:
        cfg["docking"]["vina_exe"] = vina
    cfg_path = scratch / "config.yaml"
    with open(cfg_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, allow_unicode=True, sort_keys=False)
    return cfg_path


# ===========================================================================
# docking จริงหนึ่งงาน
# ===========================================================================

SORAFENIB = ("CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1")


def cmd_dock_one(args) -> bool:
    """
    dock ซอราเฟนิบกับ C-RAF หนึ่งงาน โดยเรียกฟังก์ชันภายในตรง ๆ

    ไม่ผ่าน CLI เพราะ CLI ทำงานเป็นคิว ซึ่งต้อง enqueue ก่อน
    ทางนี้สั้นกว่าและเป็นชั้นที่ PR ส่วนใหญ่แตะ
    """
    say("== dock หนึ่งงานจริง ==")
    vina = find_vina(args.vina)
    if not vina:
        say("  ข้าม — ไม่พบ vina", color=YELLOW)
        return True

    scratch = mark_scratch(guard_scratch(Path(args.scratch)))
    work = scratch / "dock-one"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    code = r'''
import json, sys
sys.path.insert(0, {repo!r})
from src.db import load_config
from src.dock import build_vina_command, run_vina, write_ligand_pdbqt

config = load_config({repo!r} + "/config/config.yaml")
dcfg = config["docking"]
rec = config["receptors"]["craf_model"]

lig = {work!r} + "/ligand.pdbqt"
write_ligand_pdbqt({smiles!r}, lig, config)

cmd = build_vina_command(
    {vina!r}, {repo!r} + "/" + rec["pdbqt"], lig, {work!r} + "/out.pdbqt",
    rec["center"], rec["size"],
    exhaustiveness={exh},
    num_modes=int(dcfg["num_modes"]),
    energy_range=float(dcfg["energy_range"]),
    seed=int(dcfg["seed"]), cpu=1)

result = run_vina(cmd, {work!r} + "/out.pdbqt",
                  timeout=float(dcfg["timeout_s"]))
print(json.dumps({{"affinity": result.best_affinity,
                   "modes": len(result.modes),
                   "seconds": round(result.wall_seconds, 1)}}))
'''.format(repo=str(REPO), vina=vina, work=str(work), smiles=SORAFENIB,
           exh=int(args.exhaustiveness))

    script = work / "_dock_one.py"
    script.write_text(code, encoding="utf-8")
    rc, out = run([sys.executable, str(script)], timeout=1200)
    if rc != 0:
        say("  ล้มเหลว", color=RED)
        print(out[-2500:])
        return False

    line = [ln for ln in out.strip().splitlines() if ln.startswith("{")]
    if not line:
        say("  ไม่ได้คะแนนกลับมา", color=RED)
        print(out[-1500:])
        return False
    data = json.loads(line[-1])
    say("  คะแนนซอราเฟนิบกับ C-RAF = {} kcal/mol · {} ท่า · {} วินาที".format(
        data["affinity"], data["modes"], data["seconds"]), color=GREEN)
    say("  ผลอยู่ที่ {}".format(work), color=DIM)
    return True


# ===========================================================================
# ขั้นวิเคราะห์
# ===========================================================================

# 🔴 ทุกขั้นต้องส่ง --out/--report/--summary เข้าสำเนาเอง
# ----------------------------------------------------------------------
# เคสจริง 9 ธ.ค. 2569: driver รุ่นแรกแก้แค่ paths ใน config แล้วคิดว่าพอ
# ปรากฏว่า argparse ของแต่ละโมดูลตั้ง default เป็นสตริง "data/processed/..."
# ตรง ๆ ไม่ได้อ่านจาก config เลย การรัน driver ครั้งเดียวจึงเขียนทับ
# ranking.csv, ranking_summary.json, braf_supplementary.csv ของจริง
# โชคดีที่ commit ไว้แล้วจึง git checkout กลับมาได้
#
# ฟังก์ชัน outputs() คืนธงที่ชี้ออกจาก repo และ assert_repo_clean()
# ตรวจซ้ำหลังรันว่าไม่มีอะไรใน data/processed เปลี่ยนจริง ๆ
def analysis_steps(scratch: Path) -> list[tuple[str, list[str]]]:
    d = scratch / "data" / "processed"
    return [
        ("rank", ["rank", "--out", str(d / "ranking.csv"),
                  "--report", str(d / "ranking_summary.json")]),
        ("evaluate", ["evaluate", "--skip-crr",
                      "--out", str(d / "evaluation.json")]),
        ("uncertainty", ["uncertainty", "--rounds", "200",
                         "--out", str(d / "uncertainty.json")]),
        ("novelty", ["novelty", "--out", str(d / "novelty.json")]),
        ("braf", ["braf", "--out", str(d / "braf_supplementary.csv"),
                  "--summary", str(d / "braf_supplementary.json")]),
    ]


def result_files_dirty() -> set[str] | None:
    """ไฟล์ผลจริงที่ต่างจาก git ณ ขณะนี้ — None ถ้าถาม git ไม่ได้"""
    rc, out = run(["git", "status", "--porcelain",
                   "data/processed", "db", "figures"], timeout=120)
    if rc != 0:
        return None
    return {ln.strip() for ln in out.strip().splitlines() if ln.strip()}


def assert_repo_clean(before: set[str] | None = None) -> bool:
    """
    ตรวจว่าไม่มีไฟล์ผลจริงใน repo เปลี่ยน — ตาข่ายกันพลาดชั้นสุดท้าย

    เทียบกับสถานะ *ก่อน* รัน ไม่ใช่กับ "สะอาดทั้งหมด" เพราะถ้าผู้ใช้
    กำลังแก้ไฟล์ผลอยู่ก่อนแล้ว driver ไม่ควรรายงานว่าตัวเองรั่ว
    """
    now = result_files_dirty()
    if now is None:
        say("  ตรวจ git ไม่ได้ ข้ามการตรวจ", color=YELLOW)
        return True
    dirty = sorted(now - (before or set()))
    if dirty:
        say("  🔴 ไฟล์ผลจริงถูกแก้ไข — driver รั่ว", color=RED)
        for ln in dirty[:10]:
            say("     {}".format(ln), color=RED)
        say("     กู้คืนด้วย: git checkout -- data/processed db figures", color=RED)
        return False
    if before:
        say("  ไฟล์ผลจริงไม่ถูกแตะ (มี {} ไฟล์ที่ต่างจาก git อยู่ก่อนแล้ว)"
            .format(len(before)), color=GREEN)
        return True
    say("  ไฟล์ผลจริงไม่ถูกแตะ", color=GREEN)
    return True


def cmd_analysis(args) -> bool:
    say("== ขั้นวิเคราะห์ (บนสำเนา) ==")
    scratch = guard_scratch(Path(args.scratch))
    before = result_files_dirty()          # สถานะก่อนรัน ใช้เป็นฐานเทียบ
    cfg = make_scratch(scratch, find_vina(args.vina))
    say("  สำเนาอยู่ที่ {}".format(scratch), color=DIM)

    ok = True
    for name, sub in analysis_steps(scratch):
        rc, out = run([sys.executable, "-m", "src.cli", *sub,
                       "--config", str(cfg)])
        if rc == 0:
            say("  {:<14} ผ่าน".format(name), color=GREEN)
        else:
            say("  {:<14} ล้มเหลว".format(name), color=RED)
            print(out[-1800:])
            ok = False
    return assert_repo_clean(before) and ok


# ===========================================================================
# รูปและ dashboard
# ===========================================================================

def cmd_figures(args) -> bool:
    say("== รูปและ dashboard ==")
    scratch = guard_scratch(Path(args.scratch))
    if not (scratch / "config.yaml").exists():
        make_scratch(scratch, find_vina(args.vina))
    cfg = scratch / "config.yaml"
    processed = scratch / "data" / "processed"
    outdir = scratch / "figures"

    rc, out = run([sys.executable, "-m", "src.cli", "figures", "--all",
                   "--config", str(cfg), "--processed", str(processed),
                   "--out-dir", str(outdir), "--formats", "png"])
    if rc != 0:
        say("  figures ล้มเหลว", color=RED)
        print(out[-1800:])
        return False
    made = sorted(p.name for p in outdir.glob("fig_*.png"))
    say("  สร้างรูป {} รูป".format(len(made)), color=GREEN)
    say("    {}".format(", ".join(m[4:-4] for m in made)), color=DIM)

    html = outdir / "dashboard.html"
    rc, out = run([sys.executable, "-m", "src.cli", "dashboard",
                   "--config", str(cfg), "--processed", str(processed),
                   "--out", str(html)])
    if rc != 0:
        say("  dashboard ล้มเหลว", color=RED)
        print(out[-1800:])
        return False
    say("  dashboard {:.1f} MB".format(html.stat().st_size / 1e6), color=GREEN)

    shot = shoot(html, outdir / "dashboard.png")
    if shot:
        say("  ภาพหน้าจอ {}".format(shot), color=GREEN)
    else:
        say("  ถ่ายภาพหน้าจอไม่ได้ (ไม่มี google-chrome)", color=YELLOW)
    return True


def shoot(html: Path, out: Path) -> Path | None:
    """
    ถ่ายภาพ dashboard ด้วย headless chrome

    🔴 ต้องมี --virtual-time-budget ไม่งั้นได้หน้าขาว
    dashboard วาดกราฟด้วย plotly หลังโหลดเสร็จ chrome จึงต้องรอ javascript
    """
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        return None
    rc, _out = run([
        chrome, "--headless", "--no-sandbox", "--disable-gpu",
        "--hide-scrollbars", "--window-size=1600,1200",
        "--virtual-time-budget=15000",
        "--screenshot={}".format(out), html.as_uri()], timeout=180)
    return out if rc == 0 and out.exists() else None


# ===========================================================================
# เทสต์
# ===========================================================================

def cmd_tests(args) -> bool:
    say("== เทสต์ ==")
    rc, out = run([sys.executable, "-m", "pytest", "-q"], timeout=2400)
    tail = [ln for ln in out.strip().splitlines() if "passed" in ln or "failed" in ln]
    say("  {}".format(tail[-1] if tail else "ไม่มีผลสรุป"),
        color=GREEN if rc == 0 else RED)
    if rc != 0:
        for ln in out.splitlines():
            if ln.startswith("FAILED"):
                say("    {}".format(ln), color=RED)
    return rc == 0


# ===========================================================================
# smoke
# ===========================================================================

def cmd_smoke(args) -> bool:
    results = []
    for name, fn in (("check", cmd_check), ("dock-one", cmd_dock_one),
                     ("analysis", cmd_analysis), ("figures", cmd_figures),
                     ("tests", cmd_tests)):
        try:
            results.append((name, fn(args)))
        except Exception as exc:                       # noqa: BLE001
            say("  {} ระเบิด: {}".format(name, exc), color=RED)
            results.append((name, False))
        print()

    say("== สรุป ==")
    for name, ok in results:
        say("  {:<12}{}".format(name, "ผ่าน" if ok else "ไม่ผ่าน"),
            color=GREEN if ok else RED)
    return all(ok for _n, ok in results)


COMMANDS = {
    "check": cmd_check, "dock-one": cmd_dock_one, "analysis": cmd_analysis,
    "figures": cmd_figures, "tests": cmd_tests, "smoke": cmd_smoke,
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("command", choices=sorted(COMMANDS))
    ap.add_argument("--scratch", default=str(DEFAULT_SCRATCH))
    ap.add_argument("--vina", default=None)
    ap.add_argument("--exhaustiveness", type=int, default=4,
                    help="ค่าตั้งต้น 4 เพื่อความเร็ว · ใช้ 8 ถ้าต้องการให้ตรง"
                         "กับคะแนนที่ commit ไว้")
    args = ap.parse_args()
    return 0 if COMMANDS[args.command](args) else 1


if __name__ == "__main__":
    sys.exit(main())
