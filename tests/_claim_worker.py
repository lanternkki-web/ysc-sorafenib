# -*- coding: utf-8 -*-
"""
worker จำลองสำหรับเทสต์การจองงานข้าม process จริง
พิมพ์รายการ job_id ที่จองได้ออกมาเป็น JSON บรรทัดสุดท้าย

ใช้: python tests/_claim_worker.py <db_path> <worker_id>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.db import Database, load_config  # noqa: E402


def main() -> None:
    db = Database(
        sys.argv[1],
        config=load_config(PROJECT_ROOT / "config" / "config.yaml"),
        worker_id=sys.argv[2],
    )
    claimed = []
    while True:
        job = db.claim_job()
        if job is None:
            break
        claimed.append(job["id"])
    print(json.dumps(claimed))


if __name__ == "__main__":
    main()
