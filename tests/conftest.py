# -*- coding: utf-8 -*-
"""fixture ที่ใช้ร่วมกันในชุดทดสอบ"""

from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.db import Database, load_config  # noqa: E402

CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def pytest_configure(config) -> None:
    """
    ลงทะเบียน marker ที่นี่ด้วย ไม่พึ่ง pytest.ini อย่างเดียว

    เหตุผล: ถ้า pytest หา pytest.ini ไม่เจอ (เช่นสั่งรันจากโฟลเดอร์อื่น หรือมีไฟล์
    config อื่นอย่าง pyproject.toml / setup.cfg อยู่สูงกว่าในสายโฟลเดอร์)
    จะขึ้น PytestUnknownMarkWarning ซึ่งเกิดขึ้นจริงตอนรันบน Windows
    ส่วน conftest.py ถูกโหลดเสมอไม่ว่า config จะอยู่ไหน การลงทะเบียนตรงนี้จึงชัวร์กว่า
    """
    config.addinivalue_line("markers", "slow: เทสต์ที่ใช้เวลานาน (รัน process จริง)")


class FakeClock:
    """
    นาฬิกาปลอมสำหรับทดสอบ

    เกณฑ์ "worker ตาย" คือ heartbeat เก่าเกิน 15 นาที ถ้าทดสอบด้วยนาฬิกาจริง
    ต้องรอ 15 นาทีต่อหนึ่งเทสต์ ซึ่งทำไม่ได้ในทางปฏิบัติ
    การฉีดนาฬิกาปลอมเข้าไปทำให้ "เลื่อนเวลา" ได้ทันทีโดยโค้ดจริงไม่ต้องแก้เลย
    """

    def __init__(self, start: float = 1_000_000.0) -> None:
        self.t = float(start)

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += float(seconds)


@pytest.fixture
def base_config() -> dict:
    return load_config(CONFIG_PATH)


@pytest.fixture
def make_db(tmp_path, base_config):
    """
    สร้างฐานข้อมูลใหม่ในโฟลเดอร์ชั่วคราว

    ส่ง keyword ใด ๆ เข้าไปเพื่อ override ค่าในหมวด database ของ config ได้
    เช่น make_db(stale_heartbeat_seconds=0.5) สำหรับเทสต์ที่ต้องการให้งานค้างเร็ว ๆ
    """
    created: list[Database] = []

    def _make(clock=time.time, worker_id: str = "T", **db_overrides) -> Database:
        cfg = copy.deepcopy(base_config)
        cfg["database"].update(db_overrides)
        db = Database(tmp_path / "test.sqlite", config=cfg, worker_id=worker_id, clock=clock)
        db.init_schema()
        created.append(db)
        return db

    yield _make

    for db in created:
        db.close()


def seed_receptor(db: Database, name: str = "craf_model", target: str = "CRAF") -> int:
    """ใส่ receptor ตัวอย่าง 1 ตัว (ค่า box สมมติ ไม่ได้ใช้ dock จริงในเทสต์)"""
    return db.add_receptor(
        name=name,
        target=target,
        file_hash="a" * 64,
        box_center=(10.0, 20.0, 30.0),
        box_size=(22.0, 22.0, 22.0),
        pdb_id="MODEL",
        chain="A",
        conformational_state="DFG-out",
    )


def seed_jobs(db: Database, n: int, receptor_id: int | None = None,
              vina_version: str = "1.2.7") -> list[int]:
    """สร้างโมเลกุล n ตัว แต่ละตัวมี 1 structure และ 1 job คืนรายการ job_id"""
    if receptor_id is None:
        receptor_id = seed_receptor(db)
    job_ids: list[int] = []
    for i in range(n):
        mol_id = db.add_molecule(
            smiles="C" * (i % 5 + 1) + "O",
            inchikey="TESTMOL{:06d}-AAAAAAAAAA-N".format(i),
            source="test",
        )
        st_id = db.add_structure(
            molecule_id=mol_id,
            protonation_state="pH7.4_s0",
            smiles="C" * (i % 5 + 1) + "O",
            inchikey="TESTMOL{:06d}-AAAAAAAAAA-N".format(i),
        )
        job_id, _ = db.enqueue_job(
            structure_id=st_id, receptor_id=receptor_id,
            exhaustiveness=8, seed=42, vina_version=vina_version,
        )
        job_ids.append(job_id)
    return job_ids
