"""รูปแบบ CSV สำหรับนำเข้าลิแกนด์และสร้างคิวงาน."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping, Sequence


def write_ligand_table(
    rows: Sequence[Mapping[str, Any]],
    path: str | Path,
    fields: Sequence[str],
) -> Path:
    """เขียนคอลัมน์ตาม schema ที่กำหนด พร้อม BOM สำหรับ Excel."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_receptor_worklist(
    rows: Sequence[Mapping[str, Any]], receptor: str, path: str | Path,
) -> Path:
    """จับลิแกนด์ทุกตัวในตารางกับ receptor เดียว."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ligand_id", "receptor"])
        writer.writerows((row["ligand_id"], receptor) for row in rows)
    return path
