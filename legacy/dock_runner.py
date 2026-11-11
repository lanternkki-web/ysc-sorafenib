#!/usr/bin/env python
"""
dock_runner.py — ตัวรัน AutoDock Vina แบบขนานที่ "รันซ้ำได้โดยไม่เสียของ"

หัวใจ: ถ้าไฟดับ / Windows รีบูต / กด Ctrl-C / เน็ตหลุด
       -> รันคำสั่งเดิมซ้ำ มันจะข้ามงานที่เสร็จแล้วและไปต่อจากเดิมเอง

ใช้:
    python dock_runner.py --config config.yaml --worklist worklists/pilot.csv \
                          --out results/pilot

worklist CSV ต้องมีคอลัมน์:
    ligand_id, ligand_pdbqt, receptor
และ (ไม่บังคับ) seed  -- ถ้าไม่ใส่จะใช้ค่า seed จาก config

ผลลัพธ์:
    <out>/results.csv    ผลที่สำเร็จ (append ทีละแถว, fsync ทุกแถว)
    <out>/failures.csv   งานที่ล้มเหลว + สาเหตุ
    <out>/progress.json  สถานะสด -- อ่านจาก iPad ผ่าน Google Drive ได้
    <out>/poses/         ไฟล์ท่าการจับ .pdbqt
"""

import argparse
import csv
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

try:
    import yaml
except ImportError:
    sys.exit("ต้องติดตั้งก่อน:  pip install pyyaml")

RESULT_FIELDS = [
    "job_id", "ligand_id", "receptor", "seed", "affinity",
    "rmsd_lb", "rmsd_ub", "n_modes", "wall_s", "exhaustiveness",
    "center", "size", "vina_exe", "timestamp_utc",
]
FAIL_FIELDS = ["job_id", "ligand_id", "receptor", "seed", "reason", "timestamp_utc"]

# บรรทัดผลของ Vina:  "   1       -7.123          0          0"
MODE_RE = re.compile(r"^\s*(\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$")

# รัน vina ที่ priority ต่ำกว่าปกติ เพื่อให้ยังเขียนโค้ด / เปิด VS Code / ดูเว็บได้
# ขณะที่ docking รันอยู่เบื้องหลัง งาน docking จะได้ CPU ที่เหลือทั้งหมด
# แต่จะยอมหลีกให้งานที่เราใช้มืออยู่เสมอ
if sys.platform == "win32":
    LOW_PRIORITY_KWARGS = {"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS}
else:
    LOW_PRIORITY_KWARGS = {"preexec_fn": lambda: os.nice(10)}

_stop = threading.Event()
_write_lock = threading.Lock()


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def make_job_id(ligand_id, receptor, seed):
    return f"{ligand_id}__{receptor}__s{seed}"


def load_done(path):
    """อ่าน job_id ที่ทำเสร็จแล้ว -- นี่คือกลไก resume"""
    done = set()
    if not path.exists():
        return done
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            jid = row.get("job_id")
            if jid:
                done.add(jid)
    return done


class SafeWriter:
    """เขียน CSV แบบ append + flush + fsync ทุกแถว ข้อมูลจึงไม่หายแม้ไฟดับกลางคัน"""

    def __init__(self, path, fields):
        self.path = Path(path)
        self.fields = fields
        new = not self.path.exists() or self.path.stat().st_size == 0
        self.fh = open(self.path, "a", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.fh, fieldnames=fields)
        if new:
            self.writer.writeheader()
            self.fh.flush()
            os.fsync(self.fh.fileno())

    def write(self, row):
        with _write_lock:
            self.writer.writerow({k: row.get(k, "") for k in self.fields})
            self.fh.flush()
            os.fsync(self.fh.fileno())

    def close(self):
        try:
            self.fh.close()
        except Exception:
            pass


def parse_vina_stdout(text):
    """คืน (affinity, rmsd_lb, rmsd_ub, n_modes) ของ mode ที่ดีที่สุด"""
    modes = []
    for line in text.splitlines():
        m = MODE_RE.match(line)
        if m:
            modes.append((int(m.group(1)), float(m.group(2)),
                          float(m.group(3)), float(m.group(4))))
    if not modes:
        return None
    modes.sort(key=lambda r: r[0])
    _, aff, lb, ub = modes[0]
    return aff, lb, ub, len(modes)


def parse_pose_file(path):
    """สำรอง: อ่านจาก REMARK VINA RESULT ในไฟล์ท่าการจับ"""
    try:
        with open(path, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if line.startswith("REMARK VINA RESULT:"):
                    parts = line.split(":")[1].split()
                    return float(parts[0]), float(parts[1]), float(parts[2]), 1
    except Exception:
        pass
    return None


def run_one(job, cfg, out_dir):
    """รัน vina หนึ่งงาน -> (ok, row หรือ failure row)"""
    if _stop.is_set():
        return None

    lig_id = job["ligand_id"]
    rec_key = job["receptor"]
    seed = int(job.get("seed") or cfg["docking"]["seed"])
    job_id = make_job_id(lig_id, rec_key, seed)
    rec = cfg["receptors"][rec_key]

    lig_path = Path(job["ligand_pdbqt"])
    if not lig_path.exists():
        return ("fail", {"job_id": job_id, "ligand_id": lig_id, "receptor": rec_key,
                         "seed": seed, "reason": f"ไม่พบไฟล์ ligand: {lig_path}",
                         "timestamp_utc": _now()})

    pose_path = out_dir / "poses" / f"{job_id}.pdbqt"
    pose_path.parent.mkdir(parents=True, exist_ok=True)

    cx, cy, cz = rec["center"]
    sx, sy, sz = rec["size"]
    d = cfg["docking"]

    cmd = [
        cfg["run"]["vina_exe"],
        "--receptor", str(rec["pdbqt"]),
        "--ligand", str(lig_path),
        "--out", str(pose_path),
        "--center_x", str(cx), "--center_y", str(cy), "--center_z", str(cz),
        "--size_x", str(sx), "--size_y", str(sy), "--size_z", str(sz),
        "--exhaustiveness", str(d["exhaustiveness"]),
        "--num_modes", str(d["num_modes"]),
        "--energy_range", str(d["energy_range"]),
        "--seed", str(seed),
        "--cpu", str(d.get("cpu_per_job", 1)),
    ]

    popen_kwargs = dict(LOW_PRIORITY_KWARGS) if cfg["run"].get("low_priority", True) else {}

    t0 = time.time()
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True,
            timeout=cfg["run"].get("timeout_s", 900),
            **popen_kwargs,
        )
    except subprocess.TimeoutExpired:
        return ("fail", {"job_id": job_id, "ligand_id": lig_id, "receptor": rec_key,
                         "seed": seed, "reason": "timeout", "timestamp_utc": _now()})
    except FileNotFoundError:
        _stop.set()
        return ("fail", {"job_id": job_id, "ligand_id": lig_id, "receptor": rec_key,
                         "seed": seed, "reason": "ไม่พบ vina.exe -- ตรวจ run.vina_exe",
                         "timestamp_utc": _now()})
    wall = time.time() - t0

    parsed = parse_vina_stdout(proc.stdout or "")
    if parsed is None:
        parsed = parse_pose_file(pose_path)
    if parsed is None:
        reason = (proc.stderr or proc.stdout or "no output").strip().replace("\n", " ")[:300]
        return ("fail", {"job_id": job_id, "ligand_id": lig_id, "receptor": rec_key,
                         "seed": seed, "reason": reason, "timestamp_utc": _now()})

    aff, lb, ub, nmodes = parsed

    # ชุดใหญ่ที่ไม่ต้องดูท่าการจับ (เช่น seed-variance) ตั้ง keep_poses: false เพื่อประหยัดดิสก์
    if not cfg["run"].get("keep_poses", True):
        try:
            pose_path.unlink()
        except OSError:
            pass

    return ("ok", {
        "job_id": job_id, "ligand_id": lig_id, "receptor": rec_key, "seed": seed,
        "affinity": f"{aff:.3f}", "rmsd_lb": f"{lb:.3f}", "rmsd_ub": f"{ub:.3f}",
        "n_modes": nmodes, "wall_s": f"{wall:.1f}",
        "exhaustiveness": d["exhaustiveness"],
        "center": f"{cx},{cy},{cz}", "size": f"{sx},{sy},{sz}",
        "vina_exe": Path(cfg["run"]["vina_exe"]).name,
        "timestamp_utc": _now(),
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--worklist", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=None, help="override config")
    ap.add_argument("--limit", type=int, default=None, help="รันแค่ N งานแรก (ใช้ตอน pilot)")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    workers = args.workers or cfg["run"].get("workers", 4)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "results.csv"
    fail_path = out_dir / "failures.csv"
    prog_path = out_dir / "progress.json"

    with open(args.worklist, newline="", encoding="utf-8") as fh:
        jobs = list(csv.DictReader(fh))

    missing = {j["receptor"] for j in jobs} - set(cfg["receptors"])
    if missing:
        sys.exit(f"worklist อ้างถึง receptor ที่ไม่มีใน config: {sorted(missing)}")

    done = load_done(res_path)
    todo = [j for j in jobs
            if make_job_id(j["ligand_id"], j["receptor"],
                           int(j.get("seed") or cfg["docking"]["seed"])) not in done]
    if args.limit:
        todo = todo[:args.limit]

    print(f"ทั้งหมด {len(jobs)} งาน | เสร็จแล้ว {len(done)} | ต้องรัน {len(todo)} | workers={workers}")
    if not todo:
        print("ไม่มีอะไรต้องรัน เสร็จครบแล้ว")
        return

    def on_sigint(signum, frame):
        if not _stop.is_set():
            print("\n[หยุด] รอให้งานที่กำลังรันอยู่จบก่อน... (Ctrl-C อีกครั้งเพื่อบังคับออก)")
            _stop.set()
        else:
            os._exit(1)

    signal.signal(signal.SIGINT, on_sigint)

    rw = SafeWriter(res_path, RESULT_FIELDS)
    fw = SafeWriter(fail_path, FAIL_FIELDS)
    n_ok = n_fail = 0
    t_start = time.time()
    times = []

    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = {ex.submit(run_one, j, cfg, out_dir): j for j in todo}
            for i, fut in enumerate(as_completed(futures), 1):
                out = fut.result()
                if out is None:
                    continue
                kind, row = out
                if kind == "ok":
                    rw.write(row)
                    n_ok += 1
                    times.append(float(row["wall_s"]))
                else:
                    fw.write(row)
                    n_fail += 1
                    print(f"  [ล้มเหลว] {row['job_id']}: {row['reason'][:90]}")

                elapsed = time.time() - t_start
                rate = n_ok / elapsed * 3600 if elapsed > 0 else 0
                remaining = len(todo) - i
                eta_h = remaining / rate if rate > 0 else float("nan")

                if i % 10 == 0 or i == len(todo):
                    print(f"  {i}/{len(todo)}  ok={n_ok} fail={n_fail}  "
                          f"{rate:.0f} งาน/ชม.  เหลืออีก ~{eta_h:.1f} ชม.")
                    prog_path.write_text(json.dumps({
                        "run": cfg["run"]["name"],
                        "worklist": args.worklist,
                        "total_in_worklist": len(jobs),
                        "already_done_at_start": len(done),
                        "completed_this_session": n_ok,
                        "failed_this_session": n_fail,
                        "remaining": remaining,
                        "jobs_per_hour": round(rate, 1),
                        "eta_hours": round(eta_h, 2) if rate > 0 else None,
                        "mean_wall_s": round(sum(times) / len(times), 1) if times else None,
                        "workers": workers,
                        "updated_utc": _now(),
                        "stopping": _stop.is_set(),
                    }, indent=2, ensure_ascii=False), encoding="utf-8")
    finally:
        rw.close()
        fw.close()

    total_h = (time.time() - t_start) / 3600
    print(f"\nจบ: สำเร็จ {n_ok} | ล้มเหลว {n_fail} | ใช้เวลา {total_h:.2f} ชม.")
    if times:
        mean = sum(times) / len(times)
        print(f"เฉลี่ย {mean:.1f} วินาที/งาน -> ประมาณ {workers / mean * 3600:.0f} งาน/ชั่วโมง")
        print(f"==> ใช้ตัวเลขนี้คำนวณงบ docking ทั้งโครงงาน")
    if _stop.is_set():
        print("หยุดกลางคัน -- รันคำสั่งเดิมซ้ำได้เลย มันจะไปต่อจากเดิม")


if __name__ == "__main__":
    main()
