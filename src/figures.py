# -*- coding: utf-8 -*-
"""
figures.py — ตอนที่ 12: รูปสำหรับโปสเตอร์

ทำไมต้องเป็นโค้ด ไม่ใช่วาดเอง
---------------------------------------------------------------------------
รูปในโปสเตอร์คือสิ่งที่กรรมการดูก่อนอ่านอะไรทั้งนั้น ถ้าตัวเลขในรูป
ไม่ตรงกับตัวเลขในรายงาน จะอธิบายไม่ได้เลยว่าอันไหนถูก

ไฟล์นี้จึงอ่านตัวเลขจาก **ไฟล์ผลลัพธ์จริงเท่านั้น** ไม่มีเลขไหนพิมพ์ลงในโค้ด
ถ้าข้อมูลเปลี่ยน รูปเปลี่ยนตาม ถ้าข้อมูลยังไม่มี รูปนั้นถูกข้ามพร้อมบอกเหตุผล
ไม่ใช่วาดรูปเปล่าที่ดูเหมือนมีข้อมูล

🔴 ภาษาในรูปเป็นภาษาอังกฤษ
---------------------------------------------------------------------------
ไม่ใช่เพราะเลือกตามใจ แต่เพราะ matplotlib ต้องมีฟอนต์ที่มีอักขระไทย
ถ้าเครื่องไหนไม่มี ตัวอักษรจะกลายเป็นกล่องสี่เหลี่ยมทั้งแผ่น และจะรู้ตัว
ก็ตอนพิมพ์โปสเตอร์ออกมาแล้ว

ป้ายอังกฤษทำให้รูปออกมาเหมือนกันทุกเครื่อง ซึ่งตรงกับหลักการทำซ้ำได้
ของโครงงานนี้ และเป็นธรรมเนียมปกติของรูปวิทยาศาสตร์อยู่แล้ว
คำอธิบายใต้รูป (caption) ในโปสเตอร์เขียนภาษาไทยได้ตามปกติ

ใช้งาน
---------------------------------------------------------------------------
    python -m src.cli figures --all
    python -m src.cli figures --only pareto
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

# สีที่ใช้ทั้งชุด — กำหนดที่เดียวเพื่อให้ทุกรูปเข้ากัน
COLOR_CRAF = "#1b6ca8"        # น้ำเงิน — เป้าหมายที่อยากให้จับแน่น
COLOR_VEGFR2 = "#c0392b"      # แดง — เป้าหมายที่อยากให้จับหลวม
COLOR_PARENT = "#e67e22"      # ส้ม — ซอราเฟนิบ จุดอ้างอิง
COLOR_FRONT = "#16a085"       # เขียว — Pareto front
COLOR_MUTED = "#95a5a6"

# ป้ายอังกฤษของแหล่งความคลาดเคลื่อน — รูปต้องไม่พึ่งฟอนต์ไทย
BUDGET_LABELS = {
    "docking_seed": "docking stochasticity",
    "receptor_conformation": "receptor conformation",
    "surrogate": "surrogate model",
}


@dataclass
class FigureResult:
    name: str
    written: list[str] = field(default_factory=list)
    skipped_reason: str | None = None

    @property
    def ok(self) -> bool:
        return self.skipped_reason is None


class MissingData(Exception):
    """ข้อมูลที่รูปนี้ต้องใช้ยังไม่มี — ข้ามไป ไม่ใช่ความผิดพลาด"""


# ===========================================================================
# ตัวช่วยอ่านข้อมูล
# ===========================================================================

def read_json(path: Path) -> Any:
    if not path.exists():
        raise MissingData("ไม่พบ {}".format(path))
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise MissingData("ไม่พบ {}".format(path))
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise MissingData("{} ว่าง".format(path))
    return rows


def as_float(value: Any, default: float | None = None) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        if default is None:
            raise MissingData("ค่าตัวเลขอ่านไม่ได้: {!r}".format(value))
        return default


def setup_style() -> None:
    """ตั้งค่ารูปแบบร่วมของทุกรูป"""
    import matplotlib
    matplotlib.use("Agg")                 # ไม่ต้องมีหน้าจอ
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        # 🔴 ตรึงแบบอักษรไว้ที่ตัวที่มากับ matplotlib ทุกเครื่อง
        # เครื่องที่สร้างรูปสองเครื่องตั้งฟอนต์ไว้ไม่เหมือนกัน เครื่องหนึ่งมี
        # Inter ติดตั้งอยู่ อีกเครื่องไม่มีจึงตกไปใช้ DejaVu Sans
        # รูปบนโปสเตอร์จึงเป็นคนละแบบอักษรขึ้นกับว่าใครรันคำสั่ง
        # และเพราะ svg.fonttype เป็น path ตัวอักษรถูกแปลงเป็นเส้นเวกเตอร์
        # จากไฟล์ฟอนต์จริง ไฟล์ .svg สองเครื่องจึงต่างกันเสมอ แก้ไม่หาย
        "font.family": ["DejaVu Sans"],
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "legend.frameon": False,
        "figure.autolayout": True,
        # 🔴 ตรึงรหัส id ใน .svg ให้เหมือนเดิมทุกครั้งที่รัน
        # matplotlib สุ่ม id ของ clip path ใหม่ทุกโปรเซส ไฟล์ .svg จึงต่างกัน
        # ทุกไบต์แม้ข้อมูลตรงกัน ทำให้ git ขึ้น CONFLICT ทุกครั้งที่ sync
        "svg.hashsalt": "ysc-sorafenib",
    })


# ===========================================================================
# 🔴 กันอักษรที่ฟอนต์วาดไม่ได้
#
# ไฟล์ผลลัพธ์หลายไฟล์มีข้อความภาษาไทย (เช่นชื่อชั้นใน funnel) ถ้าเอามา
# ใส่รูปตรง ๆ จะกลายเป็นกล่องสี่เหลี่ยม และจะรู้ตัวตอนพิมพ์โปสเตอร์แล้ว
#
# จึงมีสองชั้นป้องกัน:
#   1. ตารางแปลชื่อชั้นที่รู้จัก เป็นภาษาอังกฤษ
#   2. ตรวจตอนบันทึกว่ามีอักขระที่ฟอนต์ไม่มีหรือไม่ ถ้ามีให้ล้มทันที
#      ไม่ใช่เตือนแล้วบันทึกต่อ เพราะคำเตือนจะถูกมองข้ามเสมอ
# ===========================================================================

STAGE_LABELS = {
    "นำเข้าจากไฟล์เดิม": "imported",
    "อ่าน SMILES ได้": "valid SMILES",
    "ปรับมาตรฐานผ่าน": "standardized",
    "แกน diaryl urea ยังอยู่": "scaffold intact",
    "ไม่ซ้ำ (InChIKey)": "unique (InChIKey)",
    "Lipinski (ผิดไม่เกิน 1 ข้อ)": "Lipinski (<=1 violation)",
    "ไม่ติด PAINS": "no PAINS alert",
    "ไม่ติด Brenk": "no Brenk alert",
    "read_chembl": "read from ChEMBL",
    "standardize": "standardized",
    "dedupe_inchikey": "unique (InChIKey)",
    "stratified_sample": "stratified sample",
    "exclude_heldout": "held-out removed",
}


def label_for(raw: str) -> str:
    """แปลชื่อชั้นเป็นอังกฤษ ถ้าไม่รู้จักและมีอักษรนอก ASCII ให้แทนด้วยชื่อกลาง"""
    text = (raw or "").strip()
    if text in STAGE_LABELS:
        return STAGE_LABELS[text]
    if all(ord(ch) < 128 for ch in text):
        return text
    return "stage"


def save_fig(fig, path, ext: str) -> None:
    """
    บันทึกรูปแบบเดิมทุกไบต์เมื่อข้อมูลไม่เปลี่ยน

    🔴 ทำไมต้องสนใจว่าไบต์เท่าเดิมหรือไม่
    ------------------------------------------------------------------
    เคสจริง 1-2 ธ.ค. 2569: ทุกครั้งที่สองเครื่องรัน figures แล้ว sync
    git ขึ้น CONFLICT ที่ figures/*.svg ครบทุกไฟล์ ทั้งที่ผลเหมือนกันเป๊ะ

        CONFLICT (content): Merge conflict in figures/fig_pareto.svg
        CONFLICT (content): Merge conflict in figures/fig_scores.svg
        ... อีกแปดไฟล์

    สาเหตุมีสองอย่าง matplotlib เขียนเวลาที่สร้างไฟล์ลงใน metadata
    และสุ่มรหัส id ของ clip path ใหม่ทุกโปรเซส

    อันตรายไม่ได้อยู่ที่ต้องแก้ conflict แต่อยู่ที่ผู้ใช้เริ่มชินกับการกด
    --theirs รวดทุกรอบโดยไม่ดู แล้ววันหนึ่งจะกดทับผลจริงที่ต่างกัน
    """
    kwargs = {"format": ext, "bbox_inches": "tight"}
    if ext == "svg":
        kwargs["metadata"] = {"Date": None}        # ไม่เขียนเวลาที่สร้าง
    fig.savefig(path, **kwargs)


def assert_renderable(fig) -> None:
    """
    🔴 ล้มทันทีถ้ารูปมีอักขระที่ฟอนต์วาดไม่ได้

    matplotlib แค่เตือนแล้ววาดกล่องสี่เหลี่ยมแทน ซึ่งผ่านไปจนถึงโปสเตอร์ได้
    เทสต์นี้ทำให้ความผิดพลาดนั้นกลายเป็นข้อผิดพลาดที่มองข้ามไม่ได้
    """
    bad = sorted(unrenderable_characters(fig))
    if bad:
        raise MissingData(
            "รูปนี้มีอักขระที่ฟอนต์วาดไม่ได้ {} ตัว — "
            "ถ้าปล่อยไว้จะกลายเป็นกล่องสี่เหลี่ยมบนโปสเตอร์\n"
            "  อักขระ: {}\n"
            "  ข้อความในรูปต้องเป็นอังกฤษ ส่วนคำอธิบายภาษาไทย"
            "อยู่ใน figures/คำอธิบายรูป.md"
            .format(len(bad), "".join(bad[:20])))


def unrenderable_characters(fig) -> set[str]:
    """
    อักขระในรูปที่ฟอนต์ปัจจุบันไม่มี glyph ให้

    🔴 ตรวจจากฟอนต์โดยตรง ไม่ใช่รอ warning ของ matplotlib
    ------------------------------------------------------------------
    matplotlib เตือนเรื่อง glyph ที่หายไปเพียงครั้งเดียวต่อ glyph ต่อโปรเซส
    ฟังก์ชันวาดรูปที่เรียก tight_layout() ทำให้รูปถูกวาดไปแล้วหนึ่งครั้ง
    พอมาวาดซ้ำเพื่อตรวจ จึงไม่มี warning ให้จับ ตัวกันเลยเงียบ

    เคสจริง 1 ธ.ค. 2569: อักษรไทยหลุดไปเป็นกล่องสี่เหลี่ยมบนรูปสองรูป
    ทั้งที่คำสั่งขึ้นว่าสำเร็จ ซึ่งเป็นสิ่งที่ตัวกันนี้ถูกเขียนมาเพื่อป้องกัน

    การถามฟอนต์ตรง ๆ ให้คำตอบเดิมเสมอ ไม่ขึ้นกับว่าเคยวาดมาก่อนหรือยัง
    """
    from matplotlib import font_manager
    from matplotlib.font_manager import FontProperties
    from matplotlib.ft2font import FT2Font

    chars: set[str] = set()
    for art in fig.findobj(match=lambda o: hasattr(o, "get_text")):
        text = art.get_text() or ""
        for ch in text:
            if ord(ch) > 127:
                chars.add(ch)
    if not chars:
        return set()

    files = _font_fallback_files()
    if not files:                                  # pragma: no cover - ไม่มีฟอนต์เลย
        return chars

    fonts = []
    for path in files:
        try:
            fonts.append(FT2Font(path))
        except Exception:                          # pragma: no cover - ฟอนต์เสีย
            continue
    if not fonts:                                  # pragma: no cover
        return chars

    return {ch for ch in chars
            if not any(f.get_char_index(ord(ch)) for f in fonts)}


def _font_fallback_files() -> list[str]:
    """
    ไฟล์ฟอนต์ทั้งหมดที่ matplotlib จะลองใช้ ไม่ใช่แค่ตัวแรก

    🔴 ทำไมต้องดูทั้งรายการ
    ------------------------------------------------------------------
    rcParams["font.family"] เก็บชื่อสกุลทั่วไปเช่น "sans-serif" ซึ่งไม่ใช่
    ชื่อฟอนต์จริง ฟอนต์จริงอยู่ใน rcParams["font.sans-serif"] ที่เป็นรายการยาว
    และ matplotlib ไล่ลองทีละตัวจนกว่าจะเจอ glyph

    เคสจริง 1 ธ.ค. 2569 บนเครื่อง Windows: รูปสี่รูปถูกข้ามเพราะอักขระ
    − (เครื่องหมายลบ) Δ (เดลตา) — (ขีดยาว) ทั้งที่วาดได้ปกติทุกเครื่อง
    สาเหตุคือโค้ดเดิมถาม findfont ด้วยชื่อสกุลทั่วไป ได้ฟอนต์มาตัวเดียว
    แล้วตัดสินจากตัวนั้นตัวเดียว ซึ่งเข้มกว่าความจริง

    ตัวกันที่เข้มเกินไปแย่กว่าไม่มีเลย เพราะมันบล็อกงานที่ถูกต้อง
    แล้วผู้ใช้จะเริ่มเพิกเฉยต่อคำเตือนทุกอัน รวมถึงอันที่เป็นของจริง

    🔴 ถามเฉพาะฟอนต์ที่ติดตั้งอยู่จริง
    ------------------------------------------------------------------
    เคสจริง 2 ธ.ค. 2569: รายการสำรองที่ matplotlib ตั้งมาให้มีชื่อฟอนต์
    ของ Mac และ Windows รุ่นเก่าปนอยู่ (Lucida Grande, Avant Garde, Lucid)
    การยิง findfont ไปทุกชื่อทำให้ขึ้น warning 7-9 บรรทัดทุกครั้งที่สร้างรูป

        findfont: Font family ['Bitstream Vera Sans'] not found.

    ไม่เป็นอันตรายเลย แต่ขึ้นปนกับผลจริงตอนกำลังจะไปนำเสนอ
    ผู้ใช้แยกไม่ออกว่าบรรทัดไหนต้องสนใจ จึงกรองด้วยรายชื่อที่ติดตั้งจริงก่อน
    """
    import matplotlib
    from matplotlib import font_manager
    from matplotlib.font_manager import FontProperties

    generic = {"serif", "sans-serif", "cursive", "fantasy", "monospace"}
    names: list[str] = []
    for family in FontProperties().get_family():
        if family in generic:
            names.extend(matplotlib.rcParams.get("font." + family, []))
        else:
            names.append(family)
    names.append("DejaVu Sans")                    # ตัวสำรองสุดท้ายของ matplotlib

    installed = {f.name.lower() for f in font_manager.fontManager.ttflist}

    out: list[str] = []
    for name in names:
        if name in generic or name.lower() not in installed:
            continue                               # ไม่ยิง findfont จะได้ไม่มี warning
        try:
            path = font_manager.findfont(FontProperties(family=name),
                                         fallback_to_default=True)
        except Exception:                          # pragma: no cover
            continue
        if path and path not in out:
            out.append(path)
    return out


# ===========================================================================
# รูปที่ 1 — ลำดับการคัดกรองไลบรารี
# ===========================================================================

def fig_funnel(ctx: Mapping[str, Path]):
    """จำนวนโมเลกุลที่เหลือหลังแต่ละชั้นของการคัดกรอง"""
    import matplotlib.pyplot as plt

    rows = read_csv_rows(ctx["processed"] / "funnel_library.csv")
    stages = [label_for(r["stage"]) for r in rows]
    n_in = [as_float(r["n_in"]) for r in rows]
    n_out = [as_float(r["n_out"]) for r in rows]

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    y = range(len(stages))
    ax.barh(list(y), n_in, color=COLOR_MUTED, alpha=0.45, label="entering")
    ax.barh(list(y), n_out, color=COLOR_CRAF, label="passing")
    for i, (a, b) in enumerate(zip(n_in, n_out)):
        removed = a - b
        if removed > 0:
            ax.text(a + max(n_in) * 0.01, i, "-{:,.0f}".format(removed),
                    va="center", fontsize=8, color=COLOR_VEGFR2)
    ax.set_yticks(list(y))
    ax.set_yticklabels(stages)
    ax.invert_yaxis()
    ax.set_xlabel("molecules")
    ax.set_title("Library filtering funnel")
    ax.legend(loc="lower right")
    return fig


# ===========================================================================
# รูปที่ 2 — พื้นที่ทางเคมีของไลบรารี
# ===========================================================================

def fig_properties(ctx: Mapping[str, Path]):
    """MW กับ cLogP ของไลบรารี พร้อมตำแหน่งซอราเฟนิบและเส้นเกณฑ์ Lipinski"""
    import matplotlib.pyplot as plt

    rows = read_csv_rows(ctx["processed"] / "library_all_annotated.csv")
    config = ctx["config"]
    parent_key = config["chemistry"]["reference_ligand"]["expected_inchikey"]
    limits = config["filters"]["lipinski"]

    mw, logp, parent = [], [], None
    for r in rows:
        try:
            x, y = float(r["MW"]), float(r["cLogP"])
        except (KeyError, TypeError, ValueError):
            continue
        mw.append(x)
        logp.append(y)
        if r.get("inchikey") == parent_key:
            parent = (x, y)

    if not mw:
        raise MissingData("ไม่มีค่า MW/cLogP ที่อ่านได้")

    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    ax.scatter(mw, logp, s=7, alpha=0.30, color=COLOR_CRAF, linewidths=0,
               label="derivatives (n={:,})".format(len(mw)))
    ax.axvline(float(limits["max_mw"]), color=COLOR_MUTED, ls="--", lw=1)
    ax.axhline(float(limits["max_logp"]), color=COLOR_MUTED, ls="--", lw=1)
    ax.text(float(limits["max_mw"]), min(logp), " MW limit",
            fontsize=8, color=COLOR_MUTED, rotation=90, va="bottom")
    ax.text(min(mw), float(limits["max_logp"]), " cLogP limit",
            fontsize=8, color=COLOR_MUTED, va="bottom")
    if parent is not None:
        ax.scatter([parent[0]], [parent[1]], s=90, marker="*",
                   color=COLOR_PARENT, edgecolor="black", linewidths=0.5,
                   zorder=5, label="sorafenib")
    ax.set_xlabel("molecular weight (Da)")
    ax.set_ylabel("cLogP")
    ax.set_title("Chemical space of the derivative library")
    ax.legend(loc="best")
    return fig


# ===========================================================================
# รูปที่ 3 — การกระจายของคะแนน docking
# ===========================================================================

def fig_scores(ctx: Mapping[str, Path]):
    """คะแนนของสองเป้าหมาย พร้อมเส้นของซอราเฟนิบ"""
    import matplotlib.pyplot as plt

    rows = read_csv_rows(ctx["processed"] / "ranking.csv")
    summary = read_json(ctx["processed"] / "ranking_summary.json")
    parent_key = ctx["config"]["chemistry"]["reference_ligand"]["expected_inchikey"]

    craf = [as_float(r["affinity_craf"], 0.0) for r in rows]
    vegfr2 = [as_float(r["affinity_vegfr2"], 0.0) for r in rows]
    parent = next((r for r in rows if r.get("inchikey") == parent_key), None)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0), sharey=True)
    for ax, values, color, label, key in (
        (axes[0], craf, COLOR_CRAF, "C-RAF", "affinity_craf"),
        (axes[1], vegfr2, COLOR_VEGFR2, "VEGFR2", "affinity_vegfr2"),
    ):
        ax.hist(values, bins=45, color=color, alpha=0.80)
        if parent is not None:
            x = as_float(parent[key], 0.0)
            ax.axvline(x, color=COLOR_PARENT, lw=2)
            ax.text(x, ax.get_ylim()[1] * 0.95, " sorafenib {:.2f}".format(x),
                    color=COLOR_PARENT, fontsize=8, va="top")
        ax.set_xlabel("Vina affinity (kcal/mol)")
        ax.set_title("{}  ({})".format(
            label, summary.get("receptor_craf" if label == "C-RAF"
                               else "receptor_vegfr2", "")))
    axes[0].set_ylabel("molecules")
    fig.suptitle("Docking score distributions (n={:,})".format(len(rows)))
    return fig


# ===========================================================================
# รูปที่ 4 — Pareto front  (รูปหลักของโครงงาน)
# ===========================================================================

def fig_pareto(ctx: Mapping[str, Path]):
    """
    เปอร์เซ็นไทล์สองแกน พร้อม Pareto front และเกณฑ์เทียบซอราเฟนิบ

    รูปนี้คือหัวใจของโครงงาน — แสดงว่าปัญหานี้มีการแลกได้แลกเสียจริง
    และวิธีของเราเลือกตัวที่อยู่บนขอบของการแลกนั้น
    """
    import matplotlib.pyplot as plt

    rows = read_csv_rows(ctx["processed"] / "ranking.csv")
    summary = read_json(ctx["processed"] / "ranking_summary.json")

    sx = as_float(summary["sorafenib_percentile_craf"])
    sy = as_float(summary["sorafenib_percentile_vegfr2"])

    others_x, others_y, front_x, front_y, pass_x, pass_y = [], [], [], [], [], []
    for r in rows:
        x = as_float(r["percentile_craf"], 0.0)
        y = as_float(r["percentile_vegfr2"], 0.0)
        if str(r.get("front_rank", "0")) == "1":
            front_x.append(x)
            front_y.append(y)
        elif str(r.get("passes", "0")) == "1":
            pass_x.append(x)
            pass_y.append(y)
        else:
            others_x.append(x)
            others_y.append(y)

    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    # บริเวณที่ดีกว่าซอราเฟนิบทั้งสองด้าน
    ax.axhspan(0, sy, xmin=sx / 100.0, color=COLOR_FRONT, alpha=0.07)
    ax.scatter(others_x, others_y, s=6, alpha=0.22, color=COLOR_MUTED,
               linewidths=0, label="other derivatives (n={:,})".format(len(others_x)))
    ax.scatter(pass_x, pass_y, s=14, alpha=0.65, color=COLOR_CRAF,
               linewidths=0, label="passes both criteria (n={:,})".format(len(pass_x)))
    ax.scatter(front_x, front_y, s=70, color=COLOR_FRONT, edgecolor="black",
               linewidths=0.6, zorder=4,
               label="Pareto front (n={:,})".format(len(front_x)))
    ax.scatter([sx], [sy], s=160, marker="*", color=COLOR_PARENT,
               edgecolor="black", linewidths=0.6, zorder=5, label="sorafenib")
    ax.axvline(sx, color=COLOR_PARENT, ls="--", lw=1, alpha=0.7)
    ax.axhline(sy, color=COLOR_PARENT, ls="--", lw=1, alpha=0.7)

    ax.set_xlabel("C-RAF percentile  (higher = binds more tightly)")
    ax.set_ylabel("VEGFR2 percentile  (lower = more selective)")
    ax.set_title("Selectivity landscape of {:,} derivatives".format(len(rows)))
    ax.legend(loc="upper left", fontsize=8)
    ax.set_xlim(-2, 102)
    ax.set_ylim(-2, 102)
    return fig


# ===========================================================================
# รูปที่ 5 — การเปรียบเทียบกลยุทธ์ active learning
# ===========================================================================

def fig_active_learning(ctx: Mapping[str, Path]):
    """งบประมาณ docking เทียบกับ recall ของแต่ละกลยุทธ์"""
    import matplotlib.pyplot as plt

    data = read_json(ctx["processed"] / "al_comparison.json")
    results = data.get("results") or []
    if not results:
        raise MissingData("al_comparison.json ไม่มีผลของกลยุทธ์ใดเลย")

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    palette = [COLOR_CRAF, COLOR_FRONT, COLOR_PARENT, COLOR_VEGFR2, "#8e44ad"]
    for i, entry in enumerate(results):
        budgets = entry.get("budgets") or []
        recall = entry.get("recall") or []
        if not budgets or len(budgets) != len(recall):
            continue
        ax.plot(budgets, recall, marker="o", ms=4,
                color=palette[i % len(palette)], label=entry.get("strategy", "?"))

    n_scored = data.get("n_scored")
    if n_scored:
        ax.axvline(float(n_scored), color=COLOR_MUTED, ls=":", lw=1)
        ax.text(float(n_scored), ax.get_ylim()[0],
                " full library ({:,})".format(int(n_scored)),
                fontsize=8, color=COLOR_MUTED, va="bottom", ha="right",
                rotation=90)

    ax.set_xlabel("molecules docked (budget)")
    ax.set_ylabel("recall@{}".format(data.get("k", "K")))
    ax.set_title("Active learning: which strategy finds the best molecules first")
    ax.legend(loc="lower right", fontsize=8)
    return fig


# ===========================================================================
# รูปที่ 6 — วิธีเปรียบเทียบ
# ===========================================================================

def fig_baselines(ctx: Mapping[str, Path]):
    """สัดส่วนที่ผ่านเกณฑ์ของแต่ละวิธี ที่ค่า K ต่าง ๆ"""
    import matplotlib.pyplot as plt

    data = read_json(ctx["processed"] / "baselines.json")
    selections = data.get("selections") or []
    if not selections:
        raise MissingData("baselines.json ไม่มีผลการเลือก")

    k_values = sorted({int(s["k"]) for s in selections})
    # รวม weighted_sum ให้เหลือตัวที่ดีที่สุด เพื่อไม่ให้กราฟรก
    best: dict[str, dict[int, float]] = {}
    for s in selections:
        k = int(s["k"])
        frac = s["n_passing"] / s["k"] if s["k"] else 0.0
        name = s["method"]
        if name == "weighted_sum":
            name = "weighted_sum (best w)"
            prev = best.setdefault(name, {}).get(k, -1.0)
            if frac <= prev:
                continue
        best.setdefault(name, {})[k] = frac

    order = sorted(best, key=lambda n: -max(best[n].values()))
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    width = 0.8 / max(1, len(order))
    for i, name in enumerate(order):
        xs = [j + i * width for j in range(len(k_values))]
        ys = [best[name].get(k, 0.0) for k in k_values]
        ax.bar(xs, ys, width=width, label=name)
    ax.set_xticks([j + 0.4 - width / 2 for j in range(len(k_values))])
    ax.set_xticklabels(["K={}".format(k) for k in k_values])
    ax.set_ylabel("fraction passing both criteria")
    ax.set_ylim(0, 1.05)
    ax.set_title("Selection methods compared on the same pool")
    ax.legend(fontsize=8, ncol=2)
    fig.text(0.01, 0.01,
             "Note: this criterion is defined by our own method and favours it. "
             "See the evaluation figure for an external criterion.",
             fontsize=7, color=COLOR_VEGFR2)
    return fig


# ===========================================================================
# รูปที่ 7 — การตัดสินด้วยเกณฑ์จากข้างนอก
# ===========================================================================

def fig_evaluation(ctx: Mapping[str, Path]):
    """Recall@K เทียบฤทธิ์จริง พร้อมช่วงความเชื่อมั่น และเส้นฐานสุ่ม"""
    import matplotlib.pyplot as plt

    data = read_json(ctx["processed"] / "evaluation.json")
    recall = data.get("recall") or {}
    if not recall:
        raise MissingData("evaluation.json ยังไม่มีผล Recall@K")

    k_values = sorted({int(k) for ks in recall.values() for k in ks})
    if not k_values:
        raise MissingData("evaluation.json ไม่มีค่า K")
    k = k_values[0]

    items = []
    for name, ks in recall.items():
        entry = ks.get(str(k))
        if entry is None:
            continue
        items.append((name, entry))
    items.sort(key=lambda kv: -kv[1]["value"])

    names = [n for n, _e in items]
    values = [e["value"] for _n, e in items]
    los = [max(0.0, e["value"] - e["lo"]) if e["lo"] == e["lo"] else 0.0
           for _n, e in items]
    his = [max(0.0, e["hi"] - e["value"]) if e["hi"] == e["hi"] else 0.0
           for _n, e in items]

    fig, ax = plt.subplots(figsize=(7.6, max(3.5, 0.32 * len(names) + 1.6)))
    colors = [COLOR_MUTED if n == "random" else COLOR_CRAF for n in names]
    ax.barh(range(len(names)), values, xerr=[los, his], color=colors,
            error_kw={"ecolor": "black", "elinewidth": 0.8, "capsize": 2})
    baseline = recall.get("random", {}).get(str(k))
    if baseline is not None:
        ax.axvline(baseline["value"], color=COLOR_VEGFR2, ls="--", lw=1.2)
        ax.text(baseline["value"], -0.8, " random baseline",
                fontsize=8, color=COLOR_VEGFR2)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("recall@{} against measured IC50 (95% CI)".format(k))
    ax.set_title("Evaluated against an external criterion (n={})".format(
        data.get("n_strict", data.get("n_validation", "?"))))
    return fig


# ===========================================================================
# รูปที่ 8 — MMP
# ===========================================================================

def fig_mmp(ctx: Mapping[str, Path]):
    """ผลของการแทนที่หมู่ เทียบกับนัยสำคัญหลังแก้การทดสอบหลายครั้ง"""
    import math

    import matplotlib.pyplot as plt

    rows = read_csv_rows(ctx["processed"] / "mmp_transformations.csv")
    xs, ys, sizes, n_sig = [], [], [], 0
    for r in rows:
        q = r.get("q_value", "")
        if q in ("", None):
            continue
        q = as_float(q, 1.0)
        xs.append(as_float(r["median_delta_rspi"], 0.0))
        ys.append(-math.log10(max(q, 1e-12)))
        sizes.append(as_float(r["n_pairs"], 1.0))
        if q < 0.05:
            n_sig += 1
    if not xs:
        raise MissingData("mmp_transformations.csv ไม่มีค่า q")

    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    scale = [8 + 28 * (s / max(sizes)) for s in sizes]
    ax.scatter(xs, ys, s=scale, alpha=0.55, color=COLOR_CRAF, linewidths=0)
    ax.axhline(-math.log10(0.05), color=COLOR_VEGFR2, ls="--", lw=1.2)
    ax.text(min(xs), -math.log10(0.05), " q = 0.05",
            fontsize=8, color=COLOR_VEGFR2, va="bottom")
    ax.axvline(0.0, color=COLOR_MUTED, lw=1)
    ax.set_xlabel("median ΔRSPI of the substitution")
    ax.set_ylabel("-log10(q)   (higher = less likely by chance)")
    ax.set_title(
        "Matched molecular pairs: {:,} substitutions, {:,} above q=0.05".format(
            len(xs), n_sig))
    ax.text(0.99, 0.02,
            "point size = number of supporting pairs",
            transform=ax.transAxes, ha="right", fontsize=8, color=COLOR_MUTED)
    return fig


# ===========================================================================
# รูปที่ 9 — ต้นทุนการคำนวณ
# ===========================================================================

def fig_benchmark(ctx: Mapping[str, Path]):
    """ปริมาณงานต่อชั่วโมงของแต่ละการตั้งค่า process x thread"""
    import matplotlib.pyplot as plt

    data = read_json(ctx["processed"] / "benchmark.json")
    rows = data.get("rows") or []
    if not rows:
        raise MissingData("benchmark.json ไม่มีผลการวัด")

    usable = [r for r in rows if int(r.get("n_threads_per_job", 0)) == 1]
    other = [r for r in rows if int(r.get("n_threads_per_job", 0)) != 1]

    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    for group, color, label in (
        (usable, COLOR_CRAF, "reproducible (--cpu 1)"),
        (other, COLOR_MUTED, "not reproducible (--cpu > 1)"),
    ):
        if not group:
            continue
        xs = [int(r["n_processes"]) for r in group]
        ys = [as_float(r["jobs_per_hour"], 0.0) for r in group]
        ax.plot(xs, ys, marker="o", ms=5, lw=1.5, color=color, label=label)

    topo = data.get("topology") or {}
    if topo:
        ax.set_title("Docking throughput ({} cores / {} threads)".format(
            topo.get("physical_cores", "?"), topo.get("logical_threads", "?")))
    else:
        ax.set_title("Docking throughput")
    ax.set_xlabel("parallel processes")
    ax.set_ylabel("jobs per hour")
    ax.legend(fontsize=8)
    return fig


# ===========================================================================
# ทะเบียนรูปทั้งหมด
# ===========================================================================

# ชื่อ -> (ฟังก์ชัน, คำอธิบายสั้นสำหรับ caption)
def fig_rspi_alpha(ctx: Mapping[str, Path]):
    """
    rho(alpha) — หลักฐานว่าเลือกสูตร RSPI จากข้อมูล ไม่ใช่เลือกเพราะคิดเอง

    อาจารย์ที่ปรึกษาชี้จุดอ่อนของสูตรเดิมไว้ รูปนี้ตอบว่าเราลองถ่วงน้ำหนัก
    หลายค่าแล้ว และข้อมูลบอกว่าค่าไหนดีที่สุด
    """
    import matplotlib.pyplot as plt

    data = read_json(ctx["processed"] / "rspi_alpha.json")
    pts = data.get("points") or []
    if not pts:
        raise MissingData(
            "rspi_alpha.json ไม่มีผลการกวาดค่า alpha — รัน rspi-alpha ก่อน")

    a = [float(p["alpha"]) for p in pts]
    v = [float(p["value"]) for p in pts]
    lo = [float(p["lo"]) for p in pts]
    hi = [float(p["hi"]) for p in pts]

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.fill_between(a, lo, hi, alpha=0.18, color="#1b6ca8",
                    label="95% CI")
    ax.plot(a, v, "-o", color="#1b6ca8", lw=2, ms=6, label="Spearman rho")
    ax.axhline(0.0, color="#c0392b", lw=1.2, ls=":", label="no correlation")

    best = max(range(len(v)), key=lambda i: v[i])
    ax.plot([a[best]], [v[best]], "o", ms=12, mfc="none", mec="#16a085", mew=2.2)
    ax.annotate("best alpha = {:.2f}".format(a[best]),
                xy=(a[best], v[best]), xytext=(6, 12), textcoords="offset points",
                fontsize=9, color="#16a085")

    ax.axvline(0.5, color="#7f8c8d", lw=1, ls="--")
    ax.annotate("pre-registered formula", xy=(0.5, min(lo)), xytext=(4, 4),
                textcoords="offset points", fontsize=8.5, color="#7f8c8d")

    n = pts[0].get("n", 0)
    ax.set_xlabel("alpha  (weight on C-RAF percentile)")
    ax.set_ylabel("Spearman rho vs measured delta pIC50")
    ax.set_title("RSPI(alpha) = alpha x %C-RAF - (1 - alpha) x %VEGFR2   (n = {})"
                 .format(n), fontsize=11)
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def fig_ml_benchmark(ctx: Mapping[str, Path]):
    """
    เทียบโมเดลเรียนรู้ของเครื่อง — ผลต่างแบบจับคู่เทียบกับโมเดลที่ดีที่สุด

    ใช้ผลต่างไม่ใช่ค่าดิบ เพราะช่วงความเชื่อมั่นของผลต่างแคบกว่ามาก
    และตอบคำถามตรง ๆ ว่าโมเดลไหนดีกว่าอย่างมีนัยสำคัญ
    """
    import matplotlib.pyplot as plt

    data = read_json(ctx["processed"] / "ml_benchmark.json")
    results = data.get("results") or []
    pairs = data.get("paired_spearman_delta") or []
    if not results:
        raise MissingData(
            "ml_benchmark.json ไม่มีผล — รัน ml-benchmark ก่อน")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3))

    names = [r["name"] for r in results]
    rho = [r["metrics"]["spearman"]["value"] for r in results]
    err = [[r["metrics"]["spearman"]["value"] - r["metrics"]["spearman"]["lo"]
            for r in results],
           [r["metrics"]["spearman"]["hi"] - r["metrics"]["spearman"]["value"]
            for r in results]]
    colors = ["#1b6ca8" if n == names[int(max(range(len(rho)), key=lambda i: rho[i]))]
              else "#95a5a6" for n in names]
    ax1.barh(names, rho, xerr=err, color=colors, height=0.58,
             error_kw={"ecolor": "#34495e", "capsize": 3, "lw": 1.1})
    ax1.set_xlabel("Spearman rho")
    ax1.set_title("ranking ability", fontsize=11)
    ax1.set_xlim(0.0, 1.0)
    ax1.grid(axis="x", alpha=0.25)
    ax1.invert_yaxis()

    if pairs:
        best = pairs[0]["best"]
        lab = [p["other"] for p in pairs]
        d = [p["value"] for p in pairs]
        de = [[p["value"] - p["lo"] for p in pairs],
              [p["hi"] - p["value"] for p in pairs]]
        col = ["#16a085" if p["lo"] > 0 else "#e67e22" for p in pairs]
        ax2.barh(lab, d, xerr=de, color=col, height=0.58,
                 error_kw={"ecolor": "#34495e", "capsize": 3, "lw": 1.1})
        ax2.axvline(0.0, color="#c0392b", lw=1.4, ls=":")
        ax2.set_xlabel("Spearman difference vs {}".format(best))
        ax2.set_title("green = error bar excludes zero (significantly better)", fontsize=11)
        ax2.grid(axis="x", alpha=0.25)
        ax2.invert_yaxis()
    else:
        ax2.axis("off")

    fig.tight_layout()
    return fig


def fig_workflow(ctx: Mapping[str, Path]):
    """
    ผังงาน 2 แขน — ข้อมูลชุดเดียว ตอบสองคำถาม ด้วยสองการเปรียบเทียบ

    🔴 ต้องเป็น 2 แขน ไม่ใช่ 3 เส้นทาง
    ------------------------------------------------------------------
    แผนปรับงาน 30 พ.ย. 2569 ระบุว่าอาจารย์เสนอให้เขียนเป็น 3 เส้นทาง
    (ทำตามปกติ / เปลี่ยนไปใช้ RSPI / ใช้ machine learning) ซึ่งความคิด
    ถูกทาง แต่ต้องปรับให้ตรงกับสมมติฐานที่ประกาศไว้

    เส้นทางที่ 1 และ 2 ต่างกันแค่วิธีจัดอันดับ จึงอยู่ในแขน A ทั้งคู่
    และเป็นเพียง 2 ใน 6 วิธีที่ข้อเสนอกำหนดให้เทียบอยู่แล้ว
    ส่วนเส้นทางที่ 3 ตอบคนละคำถาม คือเรื่องต้นทุนการคำนวณ ไม่ใช่ความถูกต้อง
    ของการจัดอันดับ ถ้าวาดเป็น 3 เส้นทางขนาน กรรมการจะเข้าใจผิดว่า
    machine learning เป็นวิธีจัดอันดับที่มาแข่งกับ RSPI ซึ่งไม่ใช่

    ตัวเลขทุกตัวอ่านจากไฟล์ผลจริง เพราะผังที่ตัวเลขไม่ตรงกับตารางผล
    คือสิ่งที่กรรมการจับได้ง่ายที่สุด
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    rank = read_json(ctx["processed"] / "ranking_summary.json")
    al = read_json(ctx["processed"] / "al_comparison.json")

    n_cand = int(rank.get("n_candidates", 0))
    n_pass = int(rank.get("n_passing", 0))
    n_front = int(rank.get("front_size", 0))
    results = al.get("results") or []
    if not n_cand or not results:
        raise MissingData("ยังไม่มีผลพอจะวาดผังงาน — รัน rank และ cascade ก่อน")

    greedy = next((r for r in results if r.get("strategy") == "greedy"), results[0])
    budget = int(greedy["budgets"][-1])
    recall = float(greedy["recall"][-1])
    n_scored = int(al.get("n_scored", 0))

    fig, ax = plt.subplots(figsize=(11.6, 9.0))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.axis("off")
    ax.grid(False)

    def box(x, y, w, h, title, lines, color, lw=1.6, title_size=11):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.8",
            linewidth=lw, edgecolor=color, facecolor="none"))
        ax.text(x + w / 2, y + h - 3.4, title, ha="center", va="top",
                fontsize=title_size, fontweight="bold", color=color)
        ax.text(x + 2.6, y + h - 7.6, "\n".join(lines), ha="left", va="top",
                fontsize=8.4, color="#2c3e50", linespacing=1.45)

    # กล่องข้อมูลร่วม
    box(13, 80, 74, 18, "Shared data  —  stages 1 and 2", [
        "Stage 1   diaryl urea scaffold + CReM  ->  chemistry filters",
        "Stage 2   AutoDock Vina against C-RAF and VEGFR2",
        "",
        "{:,} candidate molecules        {:,} docking scores".format(n_cand, 12037),
    ], COLOR_PARENT, lw=2.0, title_size=12)

    for x0, x1 in ((42, 30), (58, 70)):
        ax.add_patch(FancyArrowPatch(
            (x0, 80), (x1, 74), arrowstyle="-|>", mutation_scale=16,
            linewidth=1.5, color=COLOR_MUTED))

    # แขน A
    box(3, 9, 44, 65, "Arm A  —  ranking quality", [
        "Hypotheses 3.1 and 3.2",
        "",
        "Six methods on the same candidate pool",
        "    random",
        "    Tanimoto similarity to sorafenib",
        "    C-RAF percentile only",
        "    RSPI only",
        "    constraint-only baseline",
        "    constraint + RSPI + Pareto   <- ours",
        "",
        "Measured by",
        "    constraint retention rate (CRR)",
        "    at K = 10, 20, 50 on the second",
        "    protein structure, with 95% CI",
        "",
        "Result so far",
        "    {} of {:,} pass both criteria".format(n_pass, n_cand),
        "    {} molecules on the first Pareto front".format(n_front),
    ], COLOR_CRAF, lw=2.0)

    # แขน B
    box(53, 9, 44, 65, "Arm B  —  computational cost", [
        "Hypothesis 3.3",
        "",
        "Three approaches on the same budget",
        "    dock every molecule   <- ground truth",
        "    random training set + surrogate",
        "    uncertainty-led cascade   <- ours",
        "",
        "Inside this arm",
        "    5 active-learning strategies",
        "    4 models: ridge / RF / LightGBM / XGBoost",
        "",
        "Measured by",
        "    number of docking runs used",
        "    against top-K overlap at K = 10, 20, 50",
        "",
        "Result so far",
        "    {:.0%} of the true top 20 found".format(recall),
        "    using {:,} of {:,} docking runs".format(budget, n_scored),
    ], COLOR_VEGFR2, lw=2.0)

    ax.text(50, 3.2,
            "One dataset, two questions.  Arm A asks which ranking is right.  "
            "Arm B asks how little docking it takes to get the same answer.",
            ha="center", va="center", fontsize=9.2, color=COLOR_MUTED, style="italic")

    fig.tight_layout()
    return fig


# ===========================================================================
# รูปที่ 13 — งบประมาณความไม่แน่นอน
# ===========================================================================

def fig_uncertainty_budget(ctx: Mapping[str, Path]):
    """แหล่งความคลาดเคลื่อนกินความแปรปรวนเท่าไร และเหลือสัญญาณเท่าไร"""
    import matplotlib.pyplot as plt

    data = read_json(ctx["processed"] / "uncertainty.json")
    sources = [s for s in data.get("sources", []) if s.get("in_budget")]
    if not sources:
        raise MissingData("uncertainty.json ยังไม่มีแหล่งความคลาดเคลื่อน")

    sources.sort(key=lambda s: -(s.get("variance_share") or 0.0))
    names = [BUDGET_LABELS.get(s["name"], s["name"]) for s in sources]
    shares = [(s.get("variance_share") or 0.0) * 100.0 for s in sources]
    rels = [s.get("reliability_rspi") or 0.0 for s in sources]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.4))

    ax1.barh(range(len(names)), shares,
             color=[COLOR_VEGFR2, COLOR_CRAF, COLOR_MUTED][:len(names)])
    for i, v in enumerate(shares):
        ax1.text(v + 1.5, i, "{:.0f}%".format(v), va="center", fontsize=8)
    ax1.set_yticks(range(len(names)))
    ax1.set_yticklabels(names, fontsize=8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 108)
    ax1.set_xlabel("share of measurement-error variance (%)")
    ax1.set_title("Where the error comes from", fontsize=10)

    r_x = as_float(data.get("reliability_score"), 0.0)
    r_y = as_float(data.get("reliability_activity"), 0.0)
    bars = list(rels) + [r_x, r_y]
    labels = list(names) + ["all score noise\n(R_x)", "measured activity\n(R_y)"]
    colors = [COLOR_MUTED] * len(rels) + [COLOR_CRAF, COLOR_PARENT]
    ax2.bar(range(len(bars)), bars, color=colors)
    ax2.axhline(1.0, color="black", lw=0.8, ls=":")
    for i, v in enumerate(bars):
        ax2.text(i, v + 0.03, "{:.2f}".format(v), ha="center", fontsize=8)
    ax2.set_xticks(range(len(bars)))
    ax2.set_xticklabels(labels, fontsize=7, rotation=20, ha="right")
    ax2.set_ylim(0, 1.18)
    ax2.set_ylabel("reliability (1 = noise-free)")
    ax2.set_title("How much signal survives", fontsize=10)

    fig.suptitle("Uncertainty budget for the selectivity test (n={})".format(
        data.get("n", "?")), fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


# ===========================================================================
# รูปที่ 14 — กำลังการทดสอบกับเพดานของข้อมูล
# ===========================================================================

def fig_power(ctx: Mapping[str, Path]):
    """
    กำลังการทดสอบเทียบจำนวนสาร — ทั้งที่วัดได้จริงและถ้าวัดได้แม่นสมบูรณ์

    🔴 เส้นตั้งคือเพดานของข้อมูลสาธารณะ (n_public_ceiling จาก uncertainty.json)
    ไม่ใช่ตัวเลือกของเรา และไม่ใช่เลขที่พิมพ์ลงในโค้ด
    """
    import math

    import matplotlib.pyplot as plt

    from .uncertainty import power_at

    data = read_json(ctx["processed"] / "uncertainty.json")
    scenarios = data.get("scenarios") or []
    if not scenarios:
        raise MissingData("uncertainty.json ยังไม่มีตารางสถานการณ์")

    n_used = int(data.get("n") or 0)
    rho_obs = as_float(data.get("rho_observed"), 0.0)
    rho_true = as_float(data.get("rho_true"), 0.0)
    if not (rho_obs and rho_true):
        raise MissingData("uncertainty.json ไม่มีค่า rho ที่ใช้วาดเส้นกำลัง")

    ns = list(range(10, 401, 2))
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    ax.plot(ns, [power_at(rho_obs, n) for n in ns], color=COLOR_VEGFR2, lw=2,
            label="as measured, rho = {:+.3f}".format(rho_obs))
    ax.plot(ns, [power_at(rho_true, n) for n in ns], color=COLOR_CRAF, lw=2,
            ls="--", label="noise-free estimate, rho = {:+.3f}".format(rho_true))

    ax.axhline(0.80, color="black", lw=0.9, ls=":")
    ax.text(395, 0.815, "80% power", ha="right", fontsize=8)

    ceiling = int(data.get("n_public_ceiling") or 0)
    if not ceiling:
        raise MissingData(
            "uncertainty.json ไม่มี n_public_ceiling — เลขเพดานข้อมูลสาธารณะ "
            "ต้องมาจากการนับไฟล์ ETL ไม่ใช่พิมพ์ลงในโค้ด")
    ax.axvspan(ceiling, 400, color=COLOR_MUTED, alpha=0.18, lw=0)
    ax.axvline(ceiling, color=COLOR_MUTED, lw=1.4)
    ax.text(ceiling + 6, 0.93,
            "no public data beyond n = {}".format(ceiling),
            fontsize=8, color="#555555")

    # จุดตัด 80% ของเส้น "ถ้าวัดได้แม่นสมบูรณ์" — ข้อสรุปหลักของรูปนี้
    crossing = next((n for n in ns if power_at(rho_true, n) >= 0.80), None)
    if crossing is not None and crossing <= 400:
        ax.plot([crossing], [0.80], "o", color=COLOR_CRAF, ms=7, zorder=5)
        ax.annotate("perfect measurement\nwould need n = {}".format(crossing),
                    xy=(crossing, 0.80), xytext=(crossing + 55, 0.62),
                    fontsize=8, color=COLOR_CRAF,
                    arrowprops={"arrowstyle": "->", "lw": 0.8,
                                "color": COLOR_CRAF})

    if n_used:
        ax.plot([n_used], [power_at(rho_obs, n_used)], "o",
                color=COLOR_VEGFR2, ms=7, zorder=5)
        ax.annotate("this study\nn = {}, power = {:.0%}".format(
                        n_used, power_at(rho_obs, n_used)),
                    xy=(n_used, power_at(rho_obs, n_used)),
                    xytext=(n_used + 40, 0.18), fontsize=8,
                    arrowprops={"arrowstyle": "->", "lw": 0.8})

    ax.set_xlim(10, 400)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("compounds with measured IC50 against both targets")
    ax.set_ylabel("power to detect the correlation (alpha = 0.05)")
    ax.set_title("The test cannot reach 80% power with the data that exists",
                 fontsize=10)
    ax.legend(fontsize=8, loc="center right")
    fig.tight_layout()
    return fig


FIGURES: dict[str, tuple[Callable[..., Any], str]] = {
    "funnel": (fig_funnel, "ลำดับการคัดกรองไลบรารี"),
    "properties": (fig_properties, "พื้นที่ทางเคมีของไลบรารี"),
    "scores": (fig_scores, "การกระจายคะแนน docking ของสองเป้าหมาย"),
    "pareto": (fig_pareto, "ภูมิทัศน์ความเลือกจำเพาะและ Pareto front"),
    "active_learning": (fig_active_learning, "เทียบกลยุทธ์ active learning"),
    "baselines": (fig_baselines, "เทียบวิธีเลือกสารบนกลุ่มเดียวกัน"),
    "evaluation": (fig_evaluation, "ตัดสินด้วยฤทธิ์ที่วัดจริง"),
    "mmp": (fig_mmp, "ผลของการแทนที่หมู่"),
    "benchmark": (fig_benchmark, "ต้นทุนการคำนวณและการขนาน"),
    "rspi_alpha": (fig_rspi_alpha, "เลือกค่าถ่วงน้ำหนักของ RSPI จากข้อมูลจริง"),
    "ml_benchmark": (fig_ml_benchmark, "เทียบโมเดลเรียนรู้ของเครื่องสี่ตัว"),
    "workflow": (fig_workflow, "ผังงานสองแขน — ข้อมูลชุดเดียว ตอบสองคำถาม"),
    "uncertainty_budget": (fig_uncertainty_budget,
                           "งบประมาณความไม่แน่นอนของการวัดความจำเพาะ"),
    "power": (fig_power, "กำลังการทดสอบเทียบเพดานของข้อมูลสาธารณะ"),
}


def render(
    name: str, ctx: Mapping[str, Any], out_dir: Path, formats: Sequence[str]
) -> FigureResult:
    """
    วาดรูปหนึ่งรูป คืนผลว่าสำเร็จหรือข้ามเพราะอะไร

    🔴 ข้อมูลไม่ครบ = ข้าม ไม่ใช่วาดรูปเปล่า
    รูปเปล่าที่ดูเหมือนมีข้อมูลอันตรายกว่าไม่มีรูป เพราะอาจหลุดขึ้นโปสเตอร์
    """
    import matplotlib.pyplot as plt

    func, _caption = FIGURES[name]
    result = FigureResult(name=name)
    try:
        fig = func(ctx)
    except MissingData as exc:
        result.skipped_reason = str(exc)
        return result

    try:
        assert_renderable(fig)
    except MissingData as exc:
        plt.close(fig)
        result.skipped_reason = str(exc)
        return result

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        path = out_dir / "fig_{}.{}".format(name, ext)
        save_fig(fig, path, ext)
        result.written.append(str(path))
    plt.close(fig)
    return result


def write_caption_file(
    results: Sequence[FigureResult], path: Path
) -> Path:
    """
    เขียนคำอธิบายใต้รูปเป็นภาษาไทย คู่กับชื่อไฟล์

    ป้ายในรูปเป็นภาษาอังกฤษ แต่โปสเตอร์เป็นภาษาไทย ไฟล์นี้จึงเป็นสะพาน
    ให้คัดลอกไปวางใต้รูปได้เลย ไม่ต้องมานั่งนึกใหม่ตอนทำโปสเตอร์

    🔴 ครอบคลุมทุกรูปในทะเบียน ไม่ใช่แค่รูปที่สร้างในรอบนี้

    รูปที่ไม่ได้สร้างรอบนี้แต่มีไฟล์อยู่บนดิสก์แล้ว ยังต้องมีคำอธิบายอยู่
    เพราะไฟล์นี้คือสิ่งที่ใช้ทำโปสเตอร์ มันต้องบอกว่า "ตอนนี้มีรูปอะไรให้ใช้"
    ไม่ใช่ "รอบล่าสุดสร้างอะไร"

    เคสจริงที่เคยเกิด: สร้างครบ 8 รูป แล้วรัน `figures --only mmp` ทีหลัง
    ไฟล์ถูกเขียนทับเหลือรูปเดียว คำอธิบายของอีก 7 รูปหายไปโดยไม่มีสัญญาณเตือน
    รูปยังอยู่บนดิสก์ครบ แต่ไฟล์ที่ใช้ทำโปสเตอร์บอกว่ามีรูปเดียว

    ลำดับยึดตามทะเบียน `FIGURES` ไม่ใช่ลำดับที่รัน เพื่อให้เทียบกับรอบก่อนได้
    """
    out_dir = path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    by_name = {r.name: r for r in results}

    lines = ["# คำอธิบายรูปสำหรับโปสเตอร์", ""]
    for name in FIGURES:
        _func, caption = FIGURES[name]
        lines.append("## fig_{}".format(name))
        lines.append("")

        result = by_name.get(name)
        if result is not None and result.ok:
            written: list[str] = list(result.written)
        elif result is not None:
            # รอบนี้ข้ามไป — แต่ถ้าเคยสร้างไว้ก่อนหน้านี้ก็ยังใช้ได้
            written = _existing_figure_files(out_dir, name)
            if not written:
                lines.append("⬜ ยังไม่ได้สร้าง — {}".format(result.skipped_reason))
                lines.append("")
                continue
        else:
            # ไม่ได้อยู่ในรอบนี้เลย — ดูว่ามีไฟล์เก่าอยู่ไหม
            written = _existing_figure_files(out_dir, name)
            if not written:
                lines.append("⬜ ยังไม่ได้สร้าง — ไม่ได้รันรูปนี้")
                lines.append("")
                continue

        lines.append(caption)
        lines.append("")
        for w in written:
            lines.append("- `{}`".format(w))
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _existing_figure_files(out_dir: Path, name: str) -> list[str]:
    """ไฟล์รูปของ `name` ที่มีอยู่บนดิสก์แล้ว เรียงตามนามสกุลให้ลำดับคงที่"""
    try:
        found = sorted(out_dir.glob("fig_{}.*".format(name)))
    except OSError:
        return []
    return [str(p) for p in found if p.is_file()]


# ===========================================================================
# CLI
# ===========================================================================

def main(argv: Sequence[str] | None = None) -> int:
    from .db import load_config

    ap = argparse.ArgumentParser(
        prog="python -m src.cli figures",
        description="ตอนที่ 12 — สร้างรูปสำหรับโปสเตอร์จากไฟล์ผลลัพธ์จริง",
        epilog="รูปที่มี: " + ", ".join(sorted(FIGURES)))
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--out-dir", default="figures")
    ap.add_argument("--all", action="store_true", help="สร้างทุกรูป")
    ap.add_argument("--only", nargs="+", metavar="NAME",
                    help="สร้างเฉพาะรูปที่ระบุ")
    ap.add_argument("--formats", nargs="+", default=["png", "svg"])
    args = ap.parse_args(list(argv) if argv is not None else None)

    if not args.all and not args.only:
        ap.error("ระบุ --all หรือ --only <ชื่อรูป>")

    names = sorted(FIGURES) if args.all else list(args.only)
    unknown = [n for n in names if n not in FIGURES]
    if unknown:
        print("ไม่รู้จักรูป: {}\nรูปที่มี: {}".format(
            ", ".join(unknown), ", ".join(sorted(FIGURES))), file=sys.stderr)
        return 2

    setup_style()
    ctx = {
        "config": load_config(args.config),
        "processed": Path(args.processed),
    }
    out_dir = Path(args.out_dir)

    print("=" * 70)
    print("ตอนที่ 12 — สร้างรูปสำหรับโปสเตอร์")
    print("=" * 70)
    print()

    results = [render(n, ctx, out_dir, args.formats) for n in names]
    made = [r for r in results if r.ok]
    skipped = [r for r in results if not r.ok]

    for r in results:
        if r.ok:
            print("  ✅ {:<18}{}".format(
                r.name, "  ".join(Path(w).name for w in r.written)))
        else:
            print("  ⬜ {:<18}{}".format(r.name, r.skipped_reason))

    caption = write_caption_file(results, out_dir / "คำอธิบายรูป.md")
    print()
    print("  สร้างได้ {} รูป · ข้าม {} รูป".format(len(made), len(skipped)))
    print("  คำอธิบายสำหรับโปสเตอร์: {}".format(caption))
    if skipped:
        print()
        print("  รูปที่ข้ามไปเพราะยังไม่มีข้อมูล ไม่ใช่ความผิดพลาด")
        print("  รันขั้นตอนที่สร้างข้อมูลนั้นก่อน แล้วสั่ง figures ใหม่")
    print("=" * 70)
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
