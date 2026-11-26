# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/dashboard.py (ตอนที่ 13)

ของชิ้นนี้ใช้ที่บูธแข่งขัน ซึ่งเน็ตมักใช้ไม่ได้ ความผิดพลาดที่แย่ที่สุด
คือหน้าเว็บขึ้นหน้าขาวต่อหน้ากรรมการ แล้วแก้อะไรไม่ได้ในตอนนั้น
"""

from __future__ import annotations

import csv
import json

import pytest

from src.dashboard import (
    MB,
    build_html,
    build_points,
    check_size,
    load_baselines,
    molecule_svg,
    read_ranking,
)
from src.errors import SetupError

SORAFENIB = "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1"

SUMMARY = {"sorafenib_percentile_craf": 61.402157,
           "sorafenib_percentile_vegfr2": 91.263651,
           "receptor_craf": "craf_model", "receptor_vegfr2": "vegfr2_4asd"}


def write_ranking(path, rows):
    fields = ["rank", "molecule_id", "inchikey", "smiles", "source",
              "affinity_craf", "affinity_vegfr2", "percentile_craf",
              "percentile_vegfr2", "rspi", "passes", "front_rank", "crowding"]
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    return path


# ===========================================================================
# 🔴 ต้องเปิดได้โดยไม่ต้องต่อเน็ต
# ===========================================================================

def test_plotly_is_embedded_not_linked():
    """
    🔴 ถ้าใช้ลิงก์ไป CDN หน้าเว็บจะว่างเปล่าเมื่อไม่มีเน็ต
    ซึ่งคือสถานการณ์ที่บูธแข่งขันพอดี
    """
    html = build_html({"x": [], "y": [], "group": [], "id": [], "rank": [],
                       "rspi": [], "craf": [], "vegfr2": [],
                       "passes": [], "passes_craf": [],
                       "parent": {"x": 50.0, "y": 50.0}},
                      {}, {}, {}, "t", "s")
    # ไม่มีการโหลดไฟล์จากภายนอกเลย
    assert "<script src=" not in html
    assert "<link " not in html
    assert "Plotly" in html

    # หมายเหตุ: สตริง cdn.plot.ly มีอยู่ในตัว plotly.js เอง
    # เป็นค่าเริ่มต้นของ topojsonURL ซึ่งใช้เฉพาะกราฟแผนที่ที่เราไม่ได้ใช้
    # จึงไม่มีคำขอออกเน็ตจริง — ยืนยันด้วยการเปิดในเบราว์เซอร์แบบตัดเน็ต
    # (ผลที่ได้คือคำขอภายนอก 0 รายการ)
    assert html.count("cdn.plot.ly") <= 1


def test_page_is_a_single_self_contained_file():
    html = build_html({"x": [], "y": [], "group": [], "id": [], "rank": [],
                       "rspi": [], "craf": [], "vegfr2": [],
                       "passes": [], "passes_craf": [],
                       "parent": {"x": 0.0, "y": 0.0}},
                      {}, {}, {}, "t", "s")
    assert "<script src=" not in html
    assert "<link " not in html


# ===========================================================================
# 🔴 ขนาดไฟล์
# ===========================================================================

def test_oversized_file_is_refused(tmp_path):
    """
    🔴 ไฟล์ใหญ่เกินเปิดช้าจนใช้ที่บูธไม่ได้ ต้องรู้ตอนสร้าง ไม่ใช่ตอนยืนหน้าบูธ
    """
    big = tmp_path / "big.html"
    big.write_bytes(b"x" * int(1.5 * MB))
    with pytest.raises(SetupError, match="เกินเพดาน"):
        check_size(big, limit_mb=1.0)


def test_file_within_limit_passes(tmp_path):
    small = tmp_path / "ok.html"
    small.write_bytes(b"x" * 1024)
    check_size(small, limit_mb=1.0)        # ต้องไม่โยนอะไร


# ===========================================================================
# 🔴 จำนวนที่แสดงต้องตรงกับตารางอันดับ
# ===========================================================================

def test_passes_flag_comes_from_the_file_not_recomputed(tmp_path):
    """
    🔴 ranking.csv ปัดเปอร์เซ็นไทล์เหลือ 2 ตำแหน่ง

    โมเลกุลที่ค่าปัดแล้วเท่ากับเส้นพอดี จะถูกคำนวณใหม่ว่า "ผ่าน"
    ทั้งที่ค่าจริงไม่ผ่าน แล้วเลขในหน้าเว็บจะไม่ตรงกับในรายงาน
    จึงต้องเชื่อธง passes ที่มาจากไฟล์
    """
    p = write_ranking(tmp_path / "r.csv", [
        # ค่าปัดแล้วดูเหมือนผ่าน แต่ไฟล์บอกว่าไม่ผ่าน
        {"rank": 1, "molecule_id": "A", "percentile_craf": 87.37,
         "percentile_vegfr2": 91.26, "passes": 0, "front_rank": 0,
         "rspi": 1, "affinity_craf": -10, "affinity_vegfr2": -9,
         "smiles": SORAFENIB},
        {"rank": 2, "molecule_id": "B", "percentile_craf": 90.0,
         "percentile_vegfr2": 50.0, "passes": 1, "front_rank": 1,
         "rspi": 40, "affinity_craf": -11, "affinity_vegfr2": -7,
         "smiles": SORAFENIB},
    ])
    pts = build_points(read_ranking(p), SUMMARY)
    assert pts["passes"] == [0, 1], "ต้องใช้ธงจากไฟล์ ไม่คำนวณใหม่"
    assert pts["passes_craf"] == [1, 1]


def test_percentiles_keep_four_decimals(tmp_path):
    """
    ทศนิยม 2 ตำแหน่งไม่พอ เพราะเส้นของซอราเฟนิบอยู่ที่ 91.2637
    โมเลกุลที่อยู่ติดเส้นจะข้ามฝั่งได้ถ้าปัดหยาบไป
    """
    p = write_ranking(tmp_path / "r.csv", [
        {"rank": 1, "molecule_id": "A", "percentile_craf": 61.402157,
         "percentile_vegfr2": 91.263651, "passes": 0, "front_rank": 0,
         "rspi": 0, "affinity_craf": -9, "affinity_vegfr2": -9,
         "smiles": SORAFENIB}])
    pts = build_points(read_ranking(p), SUMMARY)
    assert pts["parent"]["y"] == pytest.approx(91.2637, abs=1e-4)
    assert pts["y"][0] == pytest.approx(91.2637, abs=1e-4)


def test_groups_are_assigned_correctly(tmp_path):
    p = write_ranking(tmp_path / "r.csv", [
        {"rank": 1, "molecule_id": "F", "percentile_craf": 90,
         "percentile_vegfr2": 10, "passes": 1, "front_rank": 1,
         "rspi": 80, "affinity_craf": -12, "affinity_vegfr2": -6,
         "smiles": SORAFENIB},
        {"rank": 2, "molecule_id": "P", "percentile_craf": 80,
         "percentile_vegfr2": 20, "passes": 1, "front_rank": 2,
         "rspi": 60, "affinity_craf": -11, "affinity_vegfr2": -7,
         "smiles": SORAFENIB},
        {"rank": 3, "molecule_id": "O", "percentile_craf": 10,
         "percentile_vegfr2": 95, "passes": 0, "front_rank": 0,
         "rspi": -85, "affinity_craf": -7, "affinity_vegfr2": -12,
         "smiles": SORAFENIB}])
    pts = build_points(read_ranking(p), SUMMARY)
    assert pts["group"] == [2, 1, 0]


# ===========================================================================
# โครงสร้างโมเลกุล
# ===========================================================================

def test_svg_has_no_xml_header():
    """ส่วนหัว XML กลางเอกสาร HTML ทำให้บางเบราว์เซอร์แสดงผลเพี้ยน"""
    svg = molecule_svg(SORAFENIB, 200, 150)
    assert svg.startswith("<svg")
    assert "<?xml" not in svg


def test_bad_smiles_gives_empty_svg_not_a_crash():
    assert molecule_svg("ไม่ใช่ SMILES", 200, 150) == ""
    assert molecule_svg("", 200, 150) == ""


def test_structures_are_embedded_by_index():
    html = build_html({"x": [1], "y": [2], "group": [0], "id": ["a"],
                       "rank": [1], "rspi": [0], "craf": [0], "vegfr2": [0],
                       "passes": [0], "passes_craf": [0],
                       "parent": {"x": 0.0, "y": 0.0}},
                      {0: "<svg>ทดสอบ</svg>"}, {}, {}, "t", "s")
    assert '"0":"<svg>' in html.replace(" ", "")


# ===========================================================================
# วิธีเปรียบเทียบ
# ===========================================================================

def test_baselines_are_mapped_to_point_indices(tmp_path):
    p = tmp_path / "baselines.json"
    p.write_text(json.dumps({"selections": [
        {"method": "rspi_only", "k": 10, "molecule_ids": ["b", "c"],
         "n_passing": 2, "detail": {}},
        {"method": "rspi_only", "k": 5, "molecule_ids": ["a"],
         "n_passing": 1, "detail": {}},
    ]}), encoding="utf-8")
    got = load_baselines(p, {"a": 0, "b": 1, "c": 2})
    # ใช้ K ใหญ่สุด
    assert got == {"rspi_only": [1, 2]}


def test_missing_baselines_file_is_not_an_error(tmp_path):
    assert load_baselines(tmp_path / "ไม่มี.json", {}) == {}


def test_unknown_molecule_ids_are_skipped(tmp_path):
    p = tmp_path / "b.json"
    p.write_text(json.dumps({"selections": [
        {"method": "m", "k": 3, "molecule_ids": ["a", "ไม่มีตัวนี้"],
         "n_passing": 1, "detail": {}}]}), encoding="utf-8")
    assert load_baselines(p, {"a": 0}) == {"m": [0]}


# ===========================================================================
# 🔴 สิ่งที่ห้ามหลุด
# ===========================================================================

def test_hoverinfo_none_is_never_used():
    """
    🔴 hoverinfo:"none" ปิดทั้งป้ายและเหตุการณ์ plotly_hover
    ทำให้แผงโครงสร้างด้านขวาไม่ทำงาน ซึ่งเป็นฟีเจอร์หลักของหน้านี้
    เคยพลาดมาแล้วจริงระหว่างพัฒนา
    """
    from pathlib import Path
    source = Path("src/dashboard.py").read_text(encoding="utf-8")
    assert 'hoverinfo: "none"' not in source
    assert "hovertemplate" in source


def test_webgl_is_not_required():
    """
    🔴 scattergl ต้องใช้ WebGL ซึ่งคอมเก่าที่บูธอาจไม่รองรับ
    ถ้าไม่รองรับจะได้กราฟเปล่า ใช้ scatter ธรรมดาปลอดภัยกว่า
    """
    from pathlib import Path
    source = Path("src/dashboard.py").read_text(encoding="utf-8")
    assert "scattergl" not in source


def test_click_handler_exists_for_touchscreens():
    """ที่บูธอาจใช้จอสัมผัส ซึ่งชี้ไม่ได้ ต้องแตะแล้วได้ผลเหมือนกัน"""
    from pathlib import Path
    source = Path("src/dashboard.py").read_text(encoding="utf-8")
    assert "plotly_click" in source


def test_hover_handler_is_bound_once():
    """
    ผูกตัวรับใหม่ทุกครั้งที่วาด จะซ้อนกันเรื่อย ๆ ทุกครั้งที่เลื่อนสไลเดอร์
    จนหน้าเว็บหน่วง ซึ่งจะเห็นผลตอนใช้งานจริงที่บูธ
    """
    from pathlib import Path
    source = Path("src/dashboard.py").read_text(encoding="utf-8")
    assert "function bindHover()" in source
    draw = source.split("function draw()")[1].split("function bindHover")[0]
    assert "plotly_hover" not in draw


# ===========================================================================
# อินพุตที่ใช้ไม่ได้
# ===========================================================================

def test_missing_ranking_names_the_command(tmp_path):
    with pytest.raises(SetupError, match="rank"):
        read_ranking(tmp_path / "ไม่มี.csv")


def test_empty_ranking_is_refused(tmp_path):
    p = write_ranking(tmp_path / "r.csv", [])
    with pytest.raises(SetupError, match="ว่าง"):
        read_ranking(p)


def test_cli_knows_the_dashboard_step():
    from src.cli import STEPS
    assert "dashboard" in {name for name, _m, _d in STEPS}
