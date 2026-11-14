# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/merge_results.py

เน้นเรื่องเดียวที่สำคัญที่สุด: การตรวจว่าผลจากสองแหล่งขัดกันหรือไม่
เพราะถ้ารวมโดยไม่ตรวจ ค่าที่ขัดกันจะถูกกลบแล้วไม่มีใครรู้ว่าสองเครื่องให้ผลต่างกัน
"""

from __future__ import annotations

import csv
import io

import pytest

from src.merge_results import (
    MergeReport,
    find_results_files,
    merge,
    read_results,
    write_merged,
)


def make_results(directory, rows):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "results.csv"
    fields = ["job_id", "ligand_id", "receptor", "seed", "affinity", "wall_s"]
    with io.open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return path


def row(ligand, receptor="craf_model", seed=42, affinity=-9.5, wall=130.0):
    return {
        "job_id": "{}__{}__s{}".format(ligand, receptor, seed),
        "ligand_id": ligand, "receptor": receptor, "seed": seed,
        "affinity": affinity, "wall_s": wall,
    }


# ===========================================================================
# การรวมพื้นฐาน
# ===========================================================================

def test_merges_two_folders_without_overlap(tmp_path):
    """สองโฟลเดอร์ที่ไม่ซ้ำกันเลย รวมแล้วต้องได้ผลรวมของทั้งสอง"""
    a = tmp_path / "result" / "craf"
    b = tmp_path / "results" / "craf"
    make_results(a, [row("SOR00001"), row("SOR00002")])
    make_results(b, [row("SOR00003"), row("SOR00004")])

    merged, report = merge([a, b])

    assert len(merged) == 4
    assert report.unique_jobs == 4
    assert report.duplicate_rows == 0
    assert report.overlap == {}
    assert report.is_consistent


def test_deduplicates_overlapping_jobs(tmp_path):
    """
    งานที่ทำซ้ำกันสองโฟลเดอร์ต้องนับเป็นงานเดียว และรายงานว่าเสียเวลาไปเท่าไร

    เป็นสถานการณ์ที่เกิดจริงเมื่อพิมพ์ --out ผิดแล้วรันซ้ำ
    """
    a = tmp_path / "result" / "craf"
    b = tmp_path / "results" / "craf"
    make_results(a, [row("SOR00001"), row("SOR00002"), row("SOR00003")])
    make_results(b, [row("SOR00002"), row("SOR00003"), row("SOR00004")])

    merged, report = merge([a, b])

    assert report.unique_jobs == 4
    assert report.total_rows == 6
    assert report.duplicate_rows == 2
    assert sum(report.overlap.values()) == 2, "ต้องรายงานว่ามี 2 งานที่ทำซ้ำ"
    assert report.is_consistent


# ===========================================================================
# 🔴 การตรวจค่าขัดกัน — ส่วนที่สำคัญที่สุด
# ===========================================================================

def test_detects_conflicting_affinity(tmp_path):
    """
    🔴 job_id เดียวกันแต่คะแนนต่างกัน = ทำซ้ำไม่ได้ ต้องจับให้ได้

    Vina ที่ seed เดียวกัน ลิแกนด์เดียวกัน box เดียวกัน cpu=1
    ต้องให้คะแนนเท่ากันเสมอไม่ว่าเครื่องไหน
    ถ้าต่างกันแปลว่ามีอะไรผิด: เวอร์ชัน Vina, config, ไฟล์ receptor, หรือ cpu>1

    ถ้าไม่ตรวจแล้วรวมไปเงียบ ๆ จะไม่มีใครรู้ว่าผลสองเครื่องเทียบกันไม่ได้
    """
    a = tmp_path / "machine_a"
    b = tmp_path / "machine_b"
    make_results(a, [row("SOR00001", affinity=-9.5)])
    make_results(b, [row("SOR00001", affinity=-9.8)])

    merged, report = merge([a, b])

    assert not report.is_consistent
    assert len(report.conflicts) == 1
    c = report.conflicts[0]
    assert c.job_id == "SOR00001__craf_model__s42"
    assert c.spread == pytest.approx(0.3)


def test_identical_values_are_not_conflicts(tmp_path):
    """ค่าเท่ากันเป๊ะต้องไม่ถูกรายงานว่าขัดกัน"""
    a = tmp_path / "a"
    b = tmp_path / "b"
    make_results(a, [row("SOR00001", affinity=-9.5)])
    make_results(b, [row("SOR00001", affinity=-9.5)])

    _merged, report = merge([a, b])
    assert report.is_consistent
    assert report.conflicts == []


def test_tolerance_allows_small_differences(tmp_path):
    """ถ้ายืนยันว่ายอมรับความต่างได้ ต้องตั้ง tolerance อย่างชัดเจน ไม่ใช่ค่าเริ่มต้น"""
    a = tmp_path / "a"
    b = tmp_path / "b"
    make_results(a, [row("SOR00001", affinity=-9.50)])
    make_results(b, [row("SOR00001", affinity=-9.51)])

    _m, strict = merge([a, b])
    assert not strict.is_consistent

    _m, loose = merge([a, b], affinity_tolerance=0.05)
    assert loose.is_consistent


def test_conflicts_sorted_worst_first(tmp_path):
    """ความต่างมากสุดต้องขึ้นก่อน เพราะเป็นตัวที่น่าสงสัยที่สุด"""
    a = tmp_path / "a"
    b = tmp_path / "b"
    make_results(a, [row("SOR00001", affinity=-9.5), row("SOR00002", affinity=-8.0)])
    make_results(b, [row("SOR00001", affinity=-9.6), row("SOR00002", affinity=-9.0)])

    _m, report = merge([a, b])
    assert len(report.conflicts) == 2
    assert report.conflicts[0].spread > report.conflicts[1].spread


def test_summary_explains_what_to_check(tmp_path):
    """
    ข้อความสรุปต้องบอกว่าควรไปตรวจอะไร ไม่ใช่แค่บอกว่าผิด

    ผู้ใช้เป็นนักเรียนที่เพิ่งเริ่ม ถ้าบอกแค่ว่า conflict จะไม่รู้ว่าทำอะไรต่อ
    """
    a = tmp_path / "a"
    b = tmp_path / "b"
    make_results(a, [row("SOR00001", affinity=-9.5)])
    make_results(b, [row("SOR00001", affinity=-9.9)])

    _m, report = merge([a, b])
    text = report.summary()
    assert "เวอร์ชัน Vina" in text
    assert "config.yaml" in text
    assert "cpu_per_job" in text


# ===========================================================================
# การหาไฟล์และการเขียน
# ===========================================================================

def test_finds_results_in_subfolders(tmp_path):
    """รองรับทั้ง results/results.csv และ results/craf/results.csv"""
    root = tmp_path / "results"
    make_results(root / "craf", [row("SOR00001")])
    make_results(root / "vegfr2", [row("SOR00001", receptor="vegfr2_4asd")])

    files = find_results_files(root)
    assert len(files) == 2


def test_different_receptors_are_different_jobs(tmp_path):
    """
    ลิแกนด์เดียวกันแต่คนละ receptor คือคนละงาน ต้องไม่ถูกยุบรวม

    job_id มี receptor อยู่ด้วย จึงแยกกันโดยธรรมชาติ
    """
    root = tmp_path / "results"
    make_results(root / "craf", [row("SOR00001", receptor="craf_model")])
    make_results(root / "vegfr2", [row("SOR00001", receptor="vegfr2_4asd")])

    merged, report = merge([root])
    assert report.unique_jobs == 2
    assert report.is_consistent


def test_same_ligand_different_seed_is_different_job(tmp_path):
    """seed ต่างกันคือคนละงาน ใช้ตอนทดสอบความสม่ำเสมอของ seed"""
    a = tmp_path / "a"
    make_results(a, [row("SOR00001", seed=42), row("SOR00001", seed=43)])
    _m, report = merge([a])
    assert report.unique_jobs == 2


def test_missing_folder_is_handled(tmp_path):
    """โฟลเดอร์ที่ไม่มีอยู่ต้องไม่ทำให้พัง — แค่ไม่มีข้อมูลจากแหล่งนั้น"""
    a = tmp_path / "a"
    make_results(a, [row("SOR00001")])
    merged, report = merge([a, tmp_path / "ไม่มีโฟลเดอร์นี้"])
    assert len(merged) == 1
    assert report.rows_per_source[str(tmp_path / "ไม่มีโฟลเดอร์นี้")] == 0


def test_write_merged_roundtrip(tmp_path):
    a = tmp_path / "a"
    make_results(a, [row("SOR00001"), row("SOR00002")])
    merged, _ = merge([a])

    out = write_merged(merged, tmp_path / "merged.csv")
    back = read_results(out)
    assert len(back) == 2
    assert {r["job_id"] for r in back} == {r["job_id"] for r in merged}


def test_merged_rows_record_their_source(tmp_path):
    """
    🔴 แถวที่รวมแล้วต้องบอกได้ว่ามาจากโฟลเดอร์ไหน

    results.csv ของ dock_runner บันทึก vina_exe เป็น path สัมพัทธ์ ("vina.exe")
    ซึ่งเหมือนกันทุกเครื่อง ตรวจแล้วบนเครื่องจริงยืนยันว่าเป็นแบบนี้
    พอรวมผลเครื่อง A กับ B จึงตรวจย้อนไม่ได้ว่าแถวไหนมาจากเครื่องอะไร

    ข้อมูลนี้จำเป็นตอนเขียนรายงาน และตอนไล่หาสาเหตุถ้าเจอค่าผิดปกติ
    """
    a = tmp_path / "machine_a"
    b = tmp_path / "machine_b"
    make_results(a, [row("SOR00001")])
    make_results(b, [row("SOR00002")])

    merged, _report = merge([a, b])

    sources = {r["job_id"]: r["_source"] for r in merged}
    assert "machine_a" in sources["SOR00001__craf_model__s42"]
    assert "machine_b" in sources["SOR00002__craf_model__s42"]


def test_source_column_can_be_turned_off(tmp_path):
    """ปิดได้ถ้าต้องการ schema เดิมเป๊ะเพื่อให้เครื่องมืออื่นอ่านต่อ"""
    a = tmp_path / "a"
    make_results(a, [row("SOR00001")])
    merged, _ = merge([a], add_source_column=False)
    assert "_source" not in merged[0]
