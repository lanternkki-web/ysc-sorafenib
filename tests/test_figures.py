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
    assert_renderable,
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


def test_the_figure_inventory_is_exactly_what_the_plan_asks_for():
    """
    รายชื่อรูปทั้งหมด — เทสต์นี้จะแดงถ้ามีคนเพิ่มหรือลบโดยไม่ตั้งใจ

    9 รูปแรกมาจากสเปกเดิม อีก 3 รูปมาจากแผนปรับงาน 30 พ.ย. 2569
      rspi_alpha    กราฟ rho(alpha) — หลักฐานว่าเลือกสูตรจากข้อมูล
      ml_benchmark  เทียบโมเดลสี่ตัว ตามที่อาจารย์ขอให้เพิ่ม XGBoost
      workflow      ผังงานสองแขน สำหรับสไลด์ที่ 7

    อีก 2 รูปมาจากการวางกรอบใหม่ 9 ธ.ค. 2569 (หัวข้อ 4.4.1)
      uncertainty_budget  แหล่งความคลาดเคลื่อนและสัญญาณที่เหลือ
      power               กำลังการทดสอบเทียบเพดานข้อมูลสาธารณะ
    """
    assert sorted(FIGURES) == sorted([
        "funnel", "properties", "scores", "pareto", "active_learning",
        "baselines", "evaluation", "mmp", "benchmark",
        "rspi_alpha", "ml_benchmark", "workflow",
        "uncertainty_budget", "power",
    ]), sorted(FIGURES)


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


# ===========================================================================
# รูปที่แผนปรับงาน 30 พ.ย. 2569 กำหนดให้มี
# ===========================================================================

def test_rspi_alpha_figure_exists():
    """
    กราฟ rho(alpha) — แผนปรับงานระบุว่า "เอาขึ้นสไลด์ นี่คือหลักฐาน
    ว่าเลือกสูตรจากข้อมูล ไม่ใช่เลือกเพราะคิดเอง"
    """
    assert "rspi_alpha" in FIGURES, "ต้องมีรูป rspi_alpha"


def test_ml_benchmark_figure_exists():
    """
    กราฟเทียบโมเดล — แผนปรับงานกำหนดสไลด์ 10-11 ว่าต้องมีตาราง benchmark
    """
    assert "ml_benchmark" in FIGURES, "ต้องมีรูป ml_benchmark"


def test_rspi_alpha_figure_is_drawn_from_real_output(tmp_path):
    """วาดจากไฟล์ rspi_alpha.json ที่คำสั่งผลิตจริง ไม่ใช่ตัวเลขฮาร์ดโค้ด"""
    import json

    (tmp_path / "rspi_alpha.json").write_text(json.dumps({
        "points": [
            {"alpha": 0.50, "value": 0.196, "lo": -0.101, "hi": 0.463, "n": 43},
            {"alpha": 0.60, "value": 0.106, "lo": -0.178, "hi": 0.377, "n": 43},
            {"alpha": 0.70, "value": 0.042, "lo": -0.253, "hi": 0.293, "n": 43},
        ],
        "n_tie_pairs": 96481, "n_candidates": 3323,
        "n_excluded": 7, "n_top_checked": 20,
        "recommend_new_alpha": False,
    }, ensure_ascii=False), encoding="utf-8")

    out = tmp_path / "out"
    r = render("rspi_alpha", ctx_for(tmp_path), out, ["png"])
    assert r.ok, r.skipped_reason
    assert (out / "fig_rspi_alpha.png").stat().st_size > 10_000


def test_rspi_alpha_figure_skips_when_the_command_has_not_run(tmp_path):
    """ยังไม่ได้รัน rspi-alpha ต้องข้ามรูปนี้ ไม่ใช่วาดรูปเปล่า"""
    r = render("rspi_alpha", ctx_for(tmp_path), tmp_path / "out", ["png"])
    assert not r.ok and r.skipped_reason


def test_glyph_guard_still_catches_after_the_figure_was_already_drawn():
    """
    🔴 ตัวกันอักษรต้องจับได้แม้รูปถูกวาดไปแล้วรอบหนึ่ง

    เคสจริง 1 ธ.ค. 2569: ฟังก์ชันวาดรูปที่เรียก fig.tight_layout() ทำให้
    matplotlib วาดรูปไปแล้วหนึ่งครั้ง matplotlib เตือนเรื่องอักษรที่วาดไม่ได้
    เพียงครั้งเดียวต่อ glyph ต่อโปรเซส พอ assert_renderable มาวาดซ้ำ
    จึงไม่มี warning ให้จับ ตัวกันเลยเงียบ

    ผลคืออักษรไทยหลุดไปเป็นกล่องสี่เหลี่ยมบนรูป โดยที่คำสั่งขึ้นว่าสำเร็จ
    ซึ่งเป็นสิ่งที่ตัวกันนี้ถูกเขียนขึ้นมาเพื่อป้องกันตั้งแต่แรก
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.set_xlabel("ภาษาไทยที่ฟอนต์วาดไม่ได้")
    fig.canvas.draw()                      # วาดไปแล้วหนึ่งครั้ง เหมือน tight_layout
    try:
        with pytest.raises(MissingData):
            assert_renderable(fig)
    finally:
        plt.close(fig)


def test_glyph_guard_lets_plain_ascii_through():
    """ข้อความอังกฤษล้วนต้องผ่านเสมอ ไม่ใช่ล้มทุกอย่าง"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.set_xlabel("Spearman rho")
    ax.set_title("model comparison")
    fig.canvas.draw()
    try:
        assert_renderable(fig)
    finally:
        plt.close(fig)


def test_new_figures_keep_their_text_in_ascii(tmp_path):
    """
    รูปที่เพิ่มใหม่ต้องใช้ข้อความอังกฤษเหมือนรูปอื่น ๆ

    ธรรมเนียมของโปรเจกต์คือข้อความในรูปเป็นอังกฤษ ส่วนคำอธิบายภาษาไทย
    อยู่ใน figures/คำอธิบายรูป.md เพราะฟอนต์ที่ matplotlib ใช้ไม่มีอักษรไทย
    """
    import json

    (tmp_path / "rspi_alpha.json").write_text(json.dumps({
        "points": [{"alpha": 0.5, "value": 0.196, "lo": -0.101, "hi": 0.463, "n": 43},
                   {"alpha": 0.7, "value": 0.042, "lo": -0.253, "hi": 0.293, "n": 43}],
    }), encoding="utf-8")
    (tmp_path / "ml_benchmark.json").write_text(json.dumps({
        "results": [
            {"name": "ridge", "metrics": {"spearman": {"value": 0.679, "lo": 0.661, "hi": 0.697}}},
            {"name": "xgboost", "metrics": {"spearman": {"value": 0.759, "lo": 0.744, "hi": 0.774}}},
        ],
        "paired_spearman_delta": [
            {"best": "xgboost", "other": "ridge", "value": 0.079, "lo": 0.066, "hi": 0.094}],
    }), encoding="utf-8")

    for name in ("rspi_alpha", "ml_benchmark"):
        r = render(name, ctx_for(tmp_path), tmp_path / "out", ["png"])
        assert r.ok, "{} ล้ม: {}".format(name, r.skipped_reason)


def test_workflow_figure_exists():
    """
    ผังงาน 2 แขน — แผนปรับงาน 30 พ.ย. 2569 กำหนดให้เป็นสไลด์ที่ 7
    และย้ำว่าต้องเป็น 2 แขน ไม่ใช่ 3 เส้นทาง
    """
    assert "workflow" in FIGURES


def test_workflow_figure_draws_from_real_numbers(tmp_path):
    """
    ตัวเลขในผังต้องมาจากไฟล์ผลจริง ไม่ใช่พิมพ์ลงไปในโค้ด

    ผังงานที่ตัวเลขไม่ตรงกับผลคือสิ่งที่กรรมการจับได้ง่ายที่สุด
    เพราะเขาเห็นทั้งผังและตารางผลในสไลด์เดียวกัน
    """
    import json

    (tmp_path / "ranking_summary.json").write_text(json.dumps({
        "n_candidates": 3323, "n_passing": 177, "front_size": 4,
    }), encoding="utf-8")
    (tmp_path / "al_comparison.json").write_text(json.dumps({
        "n_scored": 3301,
        "results": [{"strategy": "greedy", "budgets": [494, 994],
                     "recall": [0.15, 0.95]}],
    }), encoding="utf-8")

    out = tmp_path / "out"
    r = render("workflow", ctx_for(tmp_path), out, ["png"])
    assert r.ok, r.skipped_reason
    assert (out / "fig_workflow.png").stat().st_size > 10_000


def test_workflow_figure_skips_without_results(tmp_path):
    """ยังไม่มีผล ต้องข้ามไป ไม่ใช่วาดผังที่ตัวเลขว่าง"""
    r = render("workflow", ctx_for(tmp_path), tmp_path / "out", ["png"])
    assert not r.ok and r.skipped_reason


def test_glyph_guard_allows_typographic_characters_the_font_can_draw():
    """
    🔴 ตัวกันต้องไม่บล็อกอักขระที่วาดได้จริง

    เคสจริง 1 ธ.ค. 2569 บนเครื่อง Windows: รูปสี่รูปถูกข้ามเพราะ

        ⬜ ml_benchmark   อักขระ: −     (U+2212 เครื่องหมายลบ)
        ⬜ mmp            อักขระ: Δ     (U+0394 เดลตา)
        ⬜ workflow       อักขระ: —     (U+2014 ขีดยาว)

    ทั้งสามตัวนี้ DejaVu Sans มี glyph ครบ และรูปที่มีมันก็เคยสร้างได้
    มาตลอด ปัญหาคือตัวกันดูเฉพาะฟอนต์ตัวแรกที่ findfont คืนมา
    ทั้งที่ matplotlib ไล่ใช้ฟอนต์สำรองทั้งรายการ rcParams["font.sans-serif"]

    ตัวกันที่เข้มเกินไปแย่กว่าไม่มีเลย เพราะมันบล็อกงานที่ถูกต้อง
    แล้วผู้ใช้จะเริ่มเพิกเฉยต่อคำเตือนทุกอัน
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.figures import unrenderable_characters

    fig, ax = plt.subplots()
    ax.set_title("Arm A — ranking quality")          # ขีดยาว
    ax.set_xlabel("delta pIC50  Δ  −0.5")            # เดลตา และเครื่องหมายลบ
    try:
        bad = unrenderable_characters(fig)
        assert bad == set(), "อักขระพวกนี้วาดได้: {}".format(bad)
    finally:
        plt.close(fig)


def test_glyph_guard_still_catches_thai():
    """แต่อักษรไทยต้องยังถูกจับเหมือนเดิม — ฟอนต์ของ matplotlib ไม่มีจริง"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.figures import unrenderable_characters

    fig, ax = plt.subplots()
    ax.set_xlabel("ภาษาไทย")
    try:
        assert unrenderable_characters(fig), "อักษรไทยต้องถูกจับ"
    finally:
        plt.close(fig)


# ===========================================================================
# ตัวกันอักขระต้องเงียบ ไม่ใช่พ่น warning ของตัวเอง
# ===========================================================================

def test_font_lookup_does_not_warn_about_fonts_that_are_not_installed(caplog):
    """
    🔴 การหาฟอนต์ต้องไม่พ่น findfont warning ออกมาเอง

    เคสจริง 2 ธ.ค. 2569 บนเครื่อง Windows: figures --all ขึ้น 7 บรรทัด

        findfont: Font family ['Bitstream Vera Sans'] not found.
        findfont: Font family ['Lucida Grande'] not found.
        ...

    ทุกบรรทัดไม่เป็นอันตราย เพราะเป็นชื่อในรายการสำรองที่ matplotlib
    ตั้งมาให้ตั้งแต่ต้น แต่ขึ้นสีแดงปนกับผลจริงตอนจะไปนำเสนอ
    ผู้ใช้แยกไม่ออกว่าอันไหนต้องสนใจ แล้วจะเริ่มมองข้ามทุกคำเตือน

    วิธีแก้คือถามเฉพาะฟอนต์ที่ติดตั้งอยู่จริง ไม่ยิง findfont แบบเดาสุ่ม
    """
    import logging

    from src import figures

    with caplog.at_level(logging.WARNING, logger="matplotlib.font_manager"):
        files = figures._font_fallback_files()

    noisy = [r.getMessage() for r in caplog.records if "not found" in r.getMessage()]
    assert not noisy, "หาฟอนต์แล้วพ่น warning ออกมา {} บรรทัด: {}".format(
        len(noisy), noisy[:3])
    assert files, "ต้องได้ไฟล์ฟอนต์อย่างน้อยหนึ่งไฟล์เสมอ"


# ===========================================================================
# รูป .svg ต้องออกมาเหมือนเดิมทุกไบต์ ถ้าข้อมูลไม่เปลี่ยน
# ===========================================================================

SVG_TWICE_SCRIPT = """
import sys
import matplotlib
matplotlib.use("Agg")
from src.figures import setup_style, save_fig
import matplotlib.pyplot as plt

setup_style()
fig, ax = plt.subplots(figsize=(3, 2))
ax.plot([1, 2, 3], [2.0, 1.5, 3.25], marker="o")
ax.set_title("Determinism check")
save_fig(fig, sys.argv[1], "svg")
"""


def test_svg_output_is_byte_identical_across_separate_runs(tmp_path):
    """
    🔴 ไฟล์ .svg ที่เปลี่ยนทุกครั้งที่รัน ทำให้ sync ชน conflict ไม่จบ

    เคสจริง 1-2 ธ.ค. 2569: ทุกครั้งที่สองเครื่องรัน figures แล้ว sync
    git ขึ้น CONFLICT ที่ figures/*.svg ทั้ง 8-10 ไฟล์ ทั้งที่ผลเหมือนกัน
    เพราะ matplotlib ใส่เวลาที่สร้างไฟล์ และสุ่มรหัส id ของ clip path ใหม่
    ทุกโปรเซส ไฟล์จึงต่างกันทุกไบต์แม้ข้อมูลตรงกันเป๊ะ

    ผลคือผู้ใช้ต้องแก้ conflict ทุกรอบจนเริ่มชินกับการกด --theirs รวด
    แล้ววันหนึ่งจะกดทับผลจริงที่ต่างกันโดยไม่ทันดู

    ตรึง svg.hashsalt และไม่เขียนเวลา ทำให้ไฟล์เดิมได้ไบต์เดิม
    git จึงเห็นว่า "ไม่มีอะไรเปลี่ยน" และไม่มี conflict ให้แก้
    """
    import os
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    script = tmp_path / "render.py"
    script.write_text(SVG_TWICE_SCRIPT, encoding="utf-8")

    env = dict(os.environ, PYTHONPATH=str(repo))
    outs = []
    for i in (1, 2):
        target = tmp_path / "out{}.svg".format(i)
        proc = subprocess.run([sys.executable, str(script), str(target)],
                              cwd=repo, capture_output=True, text=True, env=env)
        assert proc.returncode == 0, proc.stderr
        outs.append(target.read_bytes())

    assert outs[0] == outs[1], "รันสองครั้งได้ .svg ไม่เหมือนกัน"


def test_figures_use_a_font_that_ships_with_matplotlib(tmp_path):
    """
    🔴 ฟอนต์ต้องมาจาก matplotlib เท่านั้น ห้ามใช้ฟอนต์ของเครื่อง

    เคสจริง 2 ธ.ค. 2569: เครื่องที่สร้างรูปสองเครื่องตั้งฟอนต์ไว้ไม่เหมือนกัน
    เครื่องหนึ่งมี Inter ติดตั้งไว้ อีกเครื่องไม่มีจึงตกไปใช้ DejaVu Sans

        /etc/matplotlib/matplotlibrc:  font.family: Inter, sans-serif, ...

    ผลที่หนักกว่าเรื่อง conflict คือรูปบนโปสเตอร์จะเป็นคนละแบบอักษรกัน
    ขึ้นกับว่าใครเป็นคนรันคำสั่ง ซึ่งไม่มีใครตั้งใจและไม่มีอะไรฟ้อง

    และเพราะ svg.fonttype เป็น path ตัวอักษรถูกแปลงเป็นเส้นเวกเตอร์
    จากไฟล์ฟอนต์จริง ไฟล์ .svg สองเครื่องจึงต่างกันเสมอ แก้ไม่หาย

    DejaVu Sans มากับ matplotlib ทุกเครื่อง จึงเป็นตัวเดียวที่การันตีได้
    """
    from pathlib import Path

    import matplotlib

    from src import figures

    figures.setup_style()
    mpl_data = Path(matplotlib.get_data_path()).resolve()

    used = [Path(str(f)).resolve() for f in figures._font_fallback_files()]
    assert used, "ต้องได้ไฟล์ฟอนต์อย่างน้อยหนึ่งไฟล์"

    outside = [p for p in used if mpl_data not in p.parents]
    assert not outside, (
        "ใช้ฟอนต์ของเครื่องซึ่งอีกเครื่องอาจไม่มี: {}".format(
            [p.name for p in outside]))
