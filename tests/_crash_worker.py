# -*- coding: utf-8 -*-
"""
worker จำลองสำหรับเทสต์ crash recovery — ตั้งใจให้ถูก kill กลางคัน

รันเป็น process แยกจริง ๆ ไม่ใช่เธรด เพราะต้องการพิสูจน์ว่า
เมื่อ process ตายกะทันหัน (ไฟดับ / Ctrl-C / Task Manager) ฐานข้อมูลไม่พัง
และงานที่ค้างอยู่กู้คืนได้ครบ

ใช้: python tests/_crash_worker.py <db_path> <run_id> <seconds_per_job>
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.db import Database, load_config  # noqa: E402


def main() -> None:
    db_path, run_id, per_job = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    cfg = load_config(PROJECT_ROOT / "config" / "config.yaml")
    db = Database(db_path, config=cfg, worker_id="CRASHER")

    while True:
        job = db.claim_job()
        if job is None:
            break
        # จำลองการรัน vina: ระหว่างนี้แหละที่ process จะถูก kill
        time.sleep(per_job)
        db.complete_job(
            job_id=job["id"], run_id=run_id, affinity=-9.5,
            wall_seconds=per_job, cpu_seconds=per_job * 0.9,
            vina_version="1.2.7",
        )
        print("done {}".format(job["id"]), flush=True)


if __name__ == "__main__":
    main()
