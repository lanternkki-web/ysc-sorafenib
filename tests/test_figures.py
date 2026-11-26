# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/figures.py (ตอนที่ 12)

รูปคือสิ่งที่กรรมการดูก่อนอ่านอะไรทั้งนั้น ความผิดพลาดที่อันตรายที่สุด
คือรูปที่ดูสวยแต่ตัวเลขไม่ตรงกับข้อมูลจริง เพราะไม่มีใครจับได้
จนกว่าจะมีคนถามว่าเลขนี้มาจากไหน
"""

from __future__ import annotations

import csv
import json

import pytest

from src.db import load_config
from src.figures import (
    FIGURES,
    MissingData,
    as_float,
    label_for,
    render,
    setup_style,
    write_caption_file,
)

CONFIG = load_config("config/config.yaml")


@pytest.fixture(autouse=True)
def _style():
    setup_style()


def ctx_for(tmp_path):
    return {"config": CONFIG, "processed": tmp_path}


def write_funnel(path, stages):
    fields = ["order", "stage", "description", "n_in", "n_out",
              "n_removed", "pct_kept", "reason"]
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for i, (name, a, b) in enumerate(stages, start=1):
            w.writerow({"order": i, "stage": name, "description": "",
                        "n_in": a, "n_out": b, "n_removed": a - b,
                        "pct_kept": 100.0 * b / a, "reason": ""})
    return path


# ===========================================================================
# 🔴 ตัวเลขในรูปต้องมาจากข้อมูล ไม่ใช่พิมพ์ไว้ในโค้ด
# ===========================================================================

def test_funnel_reflects_the_numbers_in_the_file(tmp_path):
    """
    🔴 เปลี่ยนตัวเลขในไฟล์ แล้วตัวเลขในรูปต้องเปลี่ยนตาม

    ถ้ารูปไม่เปลี่ยน แปลว่ามีเลขพิมพ์ไว้ในโค้ด ซึ่งจะไม่ตรงกับรายงาน
    ทันทีที่ข้อมูลอัปเดต และไม่มีใครรู้ตัว
    """
    from src.figures import fig_funnel

    write_funnel(tmp_path / "funnel_library.csv",
                 [("read_chembl", 1000, 900), ("standardize", 900, 850)])
    fig = fig_funnel(ctx_for(tmp_path))
    texts = {t.get_text() for t in fig.axes[0].texts}
    assert "-100" in texts, texts      # 1000 -> 900
    assert "-50" in texts, texts       # 900 -> 850


def test_funnel_changes_when_the_data_changes(tmp_path):
    from src.figures import fig_funnel

    write_funnel(tmp_path / "funnel_library.csv", [("standardize", 10, 7)])
    a = {t.get_text() for t in fig_funnel(ctx_for(tmp_path)).axes[0].texts}
    write_funnel(tmp_path / "funnel_library.csv", [("standardize", 10, 2)])
    b = {t.get_text() for t in fig_funnel(ctx_for(tmp_path)).axes[0].texts}
    assert a != b


def test_pareto_marks_sorafenib_where_the_summary_says(tmp_path):
    """ตำแหน่งดาวต้องมาจาก ranking_summary.json ไม่ใช่ค่าคงที่"""
    from src.figures import fig_pareto

    (tmp_path / "ranking_summary.json").write_text(json.dumps({
        "sorafenib_percentile_craf": 42.5,
        "sorafenib_percentile_vegfr2": 77.5,
    }), encoding="utf-8")
    with open(tmp_path / "ranking.csv", "w", newline="",
              encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=[
            "percentile_craf", "percentile_vegfr2", "front_rank", "passes"])
        w.writeheader()
        w.writerow({"percentile_craf": 90, "percentile_vegfr2": 10,
                    "front_rank": 1, "passes": 1})
        w.writerow({"percentile_craf": 20, "percentile_vegfr2": 80,
                    "front_rank": 0, "passes": 0})

    fig = fig_pareto(ctx_for(tmp_path))
    ax = fig.axes[0]
    lines = [(ln.get_xdata()[0], ln.get_ydata()[0]) for ln in ax.lines]
    xs = {round(float(x), 1) for x, _y in lines}
    ys = {round(float(y), 1) for _x, y in lines}
    assert 42.5 in xs, "เส้นแนวตั้งต้องอยู่ที่เปอร์เซ็นไทล์ของซอราเฟนิบ"
    assert 77.5 in ys


def test_pareto_counts_each_group_correctly(tmp_path):
    from src.figures import fig_pareto

    (tmp_path / "ranking_summary.json").write_text(json.dumps({
        "sorafenib_percentile_craf": 50.0,
        "sorafenib_percentile_vegfr2": 50.0}), encoding="utf-8")
    with open(tmp_path / "ranking.csv", "w", newline="",
              encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=[
            "percentile_craf", "percentile_vegfr2", "front_rank", "passes"])
        w.writeheader()
        for front, passes, n in ((1, 1, 2), (0, 1, 3), (0, 0, 5)):
            for _ in range(n):
                w.writerow({"percentile_craf": 60, "percentile_vegfr2": 40,
                            "front_rank": front, "passes": passes})

    labels = " ".join(t.get_text()
                      for t in fig_pareto(ctx_for(tmp_path)).axes[0].get_legend().texts)
    assert "n=2" in labels and "n=3" in labels and "n=5" in labels


# ===========================================================================
# 🔴 ข้อมูลไม่ครบ = ข้าม ไม่ใช่วาดรูปเปล่า
# ===========================================================================

def test_missing_file_is_skipped_not_crashed(tmp_path):
    """
    🔴 รูปเปล่าที่ดูเหมือนมีข้อมูล อันตรายกว่าไม่มีรูป
    เพราะอาจหลุดขึ้นโปสเตอร์แล้วอธิบายไม่ได้
    """
    result = render("funnel", ctx_for(tmp_path), tmp_path / "out", ["png"])
    assert not result.ok
    assert "ไม่พบ" in result.skipped_reason
    assert result.written == []
    assert not (tmp_path / "out" / "fig_funnel.png").exists()


def test_empty_file_is_skipped(tmp_path):
    (tmp_path / "funnel_library.csv").write_text("stage,n_in,n_out\n",
                                                 encoding="utf-8")
    result = render("funnel", ctx_for(tmp_path), tmp_path / "out", ["png"])
    assert not result.ok


def test_every_registered_figure_skips_cleanly_without_data(tmp_path):
    """ทุกรูปต้องจัดการกับ 'ไม่มีข้อมูล' ได้ ไม่ใช่โยน traceback"""
    for name in FIGURES:
        result = render(name, ctx_for(tmp_path), tmp_path / "out", ["png"])
        assert not result.ok, name
        assert result.skipped_reason, name


# ===========================================================================
# 🔴 อักษรที่ฟอนต์วาดไม่ได้
# ===========================================================================

def test_thai_stage_names_are_translated(tmp_path):
    """
    🔴 ไฟล์ผลลัพธ์มีข้อความไทย ถ้าใส่ลงรูปตรง ๆ จะเป็นกล่องสี่เหลี่ยม
    และจะรู้ตัวตอนพิมพ์โปสเตอร์แล้ว
    """
    assert label_for("ปรับมาตรฐานผ่าน") == "standardized"
    assert label_for("ไม่ติด PAINS") == "no PAINS alert"


def test_unknown_thai_label_becomes_safe_text():
    assert all(ord(c) < 128 for c in label_for("ชื่อที่ไม่รู้จัก"))


def test_ascii_label_is_left_alone():
    """ชื่อที่เป็น ASCII อยู่แล้วและไม่อยู่ในตารางแปล ต้องผ่านไปตามเดิม"""
    assert label_for("custom filter step") == "custom filter step"


def test_known_name_uses_the_translation_table():
    """ชื่อที่อยู่ในตารางแปล ต้องใช้คำแปล แม้จะเป็น ASCII อยู่แล้ว"""
    assert label_for("standardize") == "standardized"


def test_figure_with_unrenderable_glyphs_is_refused(tmp_path):
    """
    🔴 ด่านสุดท้าย: ถ้าหลุดมาถึงตอนวาด ต้องล้ม ไม่ใช่บันทึกกล่องสี่เหลี่ยม

    matplotlib แค่เตือนแล้ววาดต่อ ซึ่งผ่านไปจนถึงโปสเตอร์ได้
    """
    import matplotlib.pyplot as plt

    from src.figures import assert_renderable

    fig, ax = plt.subplots()
    ax.set_title("ข้อความภาษาไทยที่ฟอนต์ไม่มี")
    with pytest.raises(MissingData, match="ฟอนต์"):
        assert_renderable(fig)
    plt.close(fig)


def test_ascii_figure_passes_the_glyph_check():
    import matplotlib.pyplot as plt

    from src.figures import assert_renderable

    fig, ax = plt.subplots()
    ax.set_title("Docking score distribution")
    assert_renderable(fig)            # ต้องไม่โยนอะไร
    plt.close(fig)


# ===========================================================================
# ไฟล์ที่เขียนออกมา
# ===========================================================================

def test_both_formats_are_written(tmp_path):
    write_funnel(tmp_path / "funnel_library.csv", [("standardize", 10, 8)])
    result = render("funnel", ctx_for(tmp_path), tmp_path / "out",
                    ["png", "svg"])
    assert result.ok
    assert (tmp_path / "out" / "fig_funnel.png").exists()
    assert (tmp_path / "out" / "fig_funnel.svg").exists()


def test_png_is_high_resolution(tmp_path):
    """โปสเตอร์ต้องใช้ 300 dpi ไม่งั้นพิมพ์ออกมาแตก"""
    write_funnel(tmp_path / "funnel_library.csv", [("standardize", 10, 8)])
    render("funnel", ctx_for(tmp_path), tmp_path / "out", ["png"])
    size = (tmp_path / "out" / "fig_funnel.png").stat().st_size
    assert size > 20_000, "ไฟล์เล็กผิดปกติ อาจไม่ได้ใช้ 300 dpi"


def test_caption_file_lists_every_figure(tmp_path):
    from src.figures import FigureResult

    results = [FigureResult("pareto", written=["figures/fig_pareto.png"]),
               FigureResult("mmp", skipped_reason="ไม่พบไฟล์")]
    path = write_caption_file(results, tmp_path / "cap.md")
    text = path.read_text(encoding="utf-8")
    assert "fig_pareto" in text and "fig_mmp" in text
    assert "ยังไม่ได้สร้าง" in text


def test_only_one_figure_does_not_erase_the_others_captions(tmp_path):
    """
    🔴 รัน --only แล้วคำอธิบายของรูปอื่นต้องไม่หาย

    เคสจริงที่เกิดขึ้น: รูปถูกสร้างครบ 8 รูป แล้วรัน `figures --only mmp`
    ทีหลัง ไฟล์คำอธิบายถูกเขียนทับเหลือรูปเดียว คำอธิบายของอีก 7 รูปหายไป
    โดยไม่มีสัญญาณเตือน — รูปยังอยู่บนดิสก์ครบ แต่ไฟล์ที่ใช้ทำโปสเตอร์บอกว่ามีรูปเดียว

    เป็นบั๊กที่เงียบมาก เพราะคำสั่งรายงานว่าสำเร็จ และจะไปโผล่ตอนทำโปสเตอร์
    ซึ่งเป็นตอนที่ไม่มีเวลาแก้แล้ว
    """
    from src.figures import FigureResult

    out = tmp_path / "figures"
    out.mkdir()
    # รูปที่สร้างไว้ก่อนหน้านี้ ยังอยู่บนดิสก์
    (out / "fig_pareto.png").write_bytes(b"x")
    (out / "fig_pareto.svg").write_bytes(b"x")
    (out / "fig_scores.png").write_bytes(b"x")

    # รอบนี้รันแค่ mmp รูปเดียว
    results = [FigureResult("mmp", written=[str(out / "fig_mmp.png")])]
    text = write_caption_file(results, out / "cap.md").read_text(encoding="utf-8")

    assert "fig_mmp" in text, "รูปที่สร้างรอบนี้ต้องอยู่"
    assert "fig_pareto" in text, "รูปที่มีอยู่บนดิสก์แล้วต้องไม่หายไปจากคำอธิบาย"
    assert "fig_scores" in text, "รูปที่มีอยู่บนดิสก์แล้วต้องไม่หายไปจากคำอธิบาย"
    assert "ภูมิทัศน์ความเลือกจำเพาะ" in text, "ต้องมีคำอธิบายไทยของ pareto ด้วย"
    assert "fig_pareto.png" in text, "ต้องบอก path ของไฟล์ที่มีอยู่จริง"


def test_caption_file_covers_all_figures_in_registry_order(tmp_path):
    """
    ไฟล์คำอธิบายต้องครอบคลุมทุกรูปในทะเบียน เรียงลำดับคงที่

    ลำดับคงที่สำคัญเพราะจะคัดลอกไปวางในโปสเตอร์ ถ้าลำดับเปลี่ยนไปตาม
    ลำดับที่รันในแต่ละรอบ จะเทียบกับรอบก่อนไม่ได้
    """
    from src.figures import FigureResult

    out = tmp_path / "figures"
    out.mkdir()
    text = write_caption_file([FigureResult("mmp", written=["a.png"])],
                              out / "cap.md").read_text(encoding="utf-8")

    for name in FIGURES:
        assert "fig_{}".format(name) in text, name

    positions = [text.index("## fig_{}".format(n)) for n in FIGURES]
    assert positions == sorted(positions), "ลำดับต้องตรงกับทะเบียน FIGURES"


def test_every_figure_has_a_thai_caption():
    """ทุกรูปต้องมีคำอธิบายไทยไว้วางใต้รูปในโปสเตอร์"""
    for name, (_func, caption) in FIGURES.items():
        assert caption.strip(), name
        assert any(ord(c) > 3000 for c in caption), name


def test_there_are_nine_figures():
    """สเปกกำหนดไว้ 9 รูป — เทสต์นี้จะแดงถ้ามีคนเพิ่มหรือลบโดยไม่ตั้งใจ"""
    assert len(FIGURES) == 9, sorted(FIGURES)


# ===========================================================================
# เบ็ดเตล็ด
# ===========================================================================

def test_as_float_refuses_bad_values_without_a_default():
    with pytest.raises(MissingData):
        as_float("ไม่ใช่เลข")
    assert as_float("ไม่ใช่เลข", 0.0) == 0.0


def test_cli_knows_the_figures_step():
    from src.cli import STEPS
    assert "figures" in {name for name, _m, _d in STEPS}


def test_cli_requires_all_or_only():
    from src.figures import main
    with pytest.raises(SystemExit):
        main([])
