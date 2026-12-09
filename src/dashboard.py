# -*- coding: utf-8 -*-
"""
dashboard.py — ตอนที่ 13: หน้าเว็บสำรวจผล เปิดได้โดยไม่ต้องต่อเน็ต

ทำไมต้องเป็นไฟล์เดียวและออฟไลน์
---------------------------------------------------------------------------
ของชิ้นนี้ใช้ที่บูธแข่งขัน ซึ่งเน็ตมักใช้ไม่ได้หรือช้ามาก
ถ้าหน้าเว็บต้องโหลดไลบรารีจากอินเทอร์เน็ต มันจะขึ้นหน้าขาวต่อหน้ากรรมการ

ไฟล์นี้จึงฝัง plotly.js ลงไปในไฟล์ HTML เลย เปิดจากไฟล์ได้ตรง ๆ
ไม่ต้องมีเซิร์ฟเวอร์ ไม่ต้องมีเน็ต คัดลอกใส่แฟลชไดรฟ์ไปเปิดเครื่องไหนก็ได้

🔴 ข้อจำกัดเรื่องขนาดที่ต้องจัดการ
---------------------------------------------------------------------------
    plotly.js ที่ฝังลงไป        ~4.6 MB
    โครงสร้างโมเลกุลหนึ่งตัว    ~19 KB
    ถ้าทำครบ 3,323 ตัว          ~62 MB   <- เกินเพดาน 20 MB มาก

จึงวาดโครงสร้างเฉพาะโมเลกุลอันดับต้น ๆ ซึ่งเป็นกลุ่มที่คนดูจริงที่บูธ
ตัวที่เหลือยังอยู่ในกราฟครบและกดดูค่าตัวเลขได้ แค่ไม่มีรูปโครงสร้าง

และตรวจขนาดไฟล์จริงตอนท้ายเสมอ ถ้าเกินเพดานให้ล้มทันที
ไม่ใช่เขียนไฟล์ยักษ์ออกมาแล้วไปรู้ตัวที่บูธ

สิ่งที่เล่นได้ในหน้าเว็บ
---------------------------------------------------------------------------
    เลื่อนเพดาน VEGFR2    ดูว่าถ้าเข้มงวดขึ้น เหลือสารกี่ตัว
    สลับชุดโครงสร้าง      ดูว่าอันดับเปลี่ยนไหมเมื่อเปลี่ยนโครงสร้างโปรตีน
    เน้นวิธีเลือกสาร      ดูว่าแต่ละวิธีหยิบตัวไหนไปบ้าง
    ชี้ที่จุด             ขึ้นโครงสร้างโมเลกุลและค่าทั้งหมด

ใช้งาน
---------------------------------------------------------------------------
    python -m src.cli dashboard
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import SetupError

MB = 1024 * 1024


@dataclass
class DashboardReport:
    n_molecules: int = 0
    n_structures: int = 0
    n_passing: int = 0
    front_size: int = 0
    baselines: list[str] = field(default_factory=list)
    extra: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    has_second_set: bool = False
    size_bytes: int = 0
    path: str = ""

    @property
    def size_mb(self) -> float:
        return self.size_bytes / MB


# ===========================================================================
# การเตรียมข้อมูล
# ===========================================================================

# ไฟล์ผลของขั้นตอนวิเคราะห์ที่ไม่ได้อยู่ในกราฟหลัก
# แต่เป็นคำตอบของคำถามที่กรรมการถามแน่ ๆ จึงต้องอยู่หน้าเดียวกัน
EXTRA_FILES = {
    "scaffold_baseline": "scaffold_baseline.json",
    "ml_benchmark": "ml_benchmark.json",
    "rspi_alpha": "rspi_alpha.json",
    "novelty": "novelty.json",
    "uncertainty": "uncertainty.json",
}


def missing_extra(processed: Path) -> list[str]:
    """ขั้นตอนวิเคราะห์เพิ่มเติมที่ยังไม่มีไฟล์ผล"""
    return [key for key, name in EXTRA_FILES.items()
            if not (Path(processed) / name).exists()]


def load_extra_results(processed: Path) -> dict[str, Any]:
    """
    อ่านผลการวิเคราะห์เพิ่มเติม ไฟล์ไหนยังไม่มีก็ข้ามไป

    🔴 ไฟล์ที่อ่านไม่ออกต้องล้ม ไม่ใช่ข้ามเงียบ ๆ
    ------------------------------------------------------------------
    ถ้าข้ามไป การ์ดจะหายไปจากหน้าเว็บเหมือนกับว่ายังไม่ได้รันขั้นตอนนั้น
    ทั้งที่รันไปแล้วและผลเสียหาย สองกรณีนี้แยกไม่ออกด้วยตาเปล่า
    แล้วจะไปยืนตอบกรรมการว่า "ยังไม่ได้ทำ" ทั้งที่ทำไปแล้ว
    """
    out: dict[str, Any] = {}
    for key, name in EXTRA_FILES.items():
        path = Path(processed) / name
        if not path.exists():
            continue
        try:
            with open(path, encoding="utf-8") as fh:
                out[key] = json.load(fh)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise SetupError(
                "อ่านไฟล์ผลไม่ออก: {}\n"
                "  {}\n"
                "  ไฟล์เสียหาย ลองรันขั้นตอนที่สร้างไฟล์นี้ใหม่"
                .format(name, exc)) from exc
    return out


def read_ranking(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise SetupError(
            "ไม่พบ {}\n  สร้างก่อนด้วย: python -m src.cli rank".format(path))
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SetupError("{} ว่าง".format(path))
    return rows


def molecule_svg(smiles: str, width: int, height: int) -> str:
    """
    วาดโครงสร้างเป็น SVG ที่ฝังลงหน้าเว็บได้ตรง ๆ

    ตัดส่วนหัว XML ออก เพราะเมื่อฝังใน HTML ส่วนนั้นไม่จำเป็น
    และบางเบราว์เซอร์จะงงถ้ามี <?xml?> อยู่กลางเอกสาร
    """
    import re

    from rdkit import Chem, RDLogger
    from rdkit.Chem.Draw import rdMolDraw2D

    RDLogger.DisableLog("rdApp.*")
    if not (smiles or "").strip():
        return ""
    mol = Chem.MolFromSmiles(smiles)
    # 🔴 MolFromSmiles("") ไม่คืน None แต่คืนโมเลกุลที่มี 0 อะตอม
    # ถ้าไม่ตรวจ จะได้ SVG กรอบเปล่าออกมา ซึ่งกินที่ในไฟล์และแสดงเป็น
    # กล่องว่างบนหน้าเว็บแทนข้อความ "ไม่ได้วาดโครงสร้างของตัวนี้ไว้"
    if mol is None or mol.GetNumAtoms() == 0:
        return ""
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    svg = re.sub(r"<\?xml.*?\?>", "", svg, flags=re.S)
    svg = re.sub(r"<!DOCTYPE.*?>", "", svg, flags=re.S)
    return svg.strip()


def build_points(
    rows: Sequence[Mapping[str, Any]], summary: Mapping[str, Any]
) -> dict[str, Any]:
    """แปลงตารางอันดับเป็นชุดข้อมูลที่หน้าเว็บใช้ได้"""
    def num(row, key, default=0.0):
        try:
            return float(row.get(key, default))
        except (TypeError, ValueError):
            return default

    # 🔴 ทศนิยม 4 ตำแหน่ง ไม่ใช่ 2
    # เปอร์เซ็นไทล์ของซอราเฟนิบคือ 91.2637 ถ้าปัดเหลือ 2 ตำแหน่ง
    # โมเลกุลที่อยู่ติดเส้นจะข้ามฝั่งได้ แล้วจำนวนที่หน้าเว็บนับ
    # จะไม่ตรงกับจำนวนที่ผ่านเกณฑ์จริงในตารางอันดับ
    parent_x = float(summary.get("sorafenib_percentile_craf", 0.0))
    parent_y = float(summary.get("sorafenib_percentile_vegfr2", 0.0))

    points = {
        "id": [], "rank": [], "x": [], "y": [], "rspi": [],
        "craf": [], "vegfr2": [], "group": [], "smiles": [],
        "passes_craf": [], "passes": [],
    }
    for r in rows:
        front = str(r.get("front_rank", "0")) == "1"
        passes = str(r.get("passes", "0")) == "1"
        x = num(r, "percentile_craf")
        y = num(r, "percentile_vegfr2")
        points["id"].append(str(r.get("molecule_id", "")))
        points["rank"].append(int(num(r, "rank", 0)))
        points["x"].append(round(x, 4))
        points["y"].append(round(y, 4))
        points["rspi"].append(round(num(r, "rspi"), 2))
        points["craf"].append(round(num(r, "affinity_craf"), 2))
        points["vegfr2"].append(round(num(r, "affinity_vegfr2"), 2))
        points["group"].append(2 if front else (1 if passes else 0))
        points["smiles"].append(r.get("smiles", ""))
        # ใช้เกณฑ์เดียวกับ rank_results: >= สำหรับ C-RAF
        points["passes_craf"].append(1 if x >= parent_x else 0)
        points["passes"].append(1 if passes else 0)
    points["parent"] = {"x": round(parent_x, 4), "y": round(parent_y, 4)}
    return points


def load_baselines(path: Path, id_to_index: Mapping[str, int]) -> dict[str, list[int]]:
    """
    แปลงผลของตอนที่ 9 เป็นรายการดัชนีจุดในกราฟ

    ใช้ค่า K ที่ใหญ่ที่สุด เพราะที่บูธคนอยากเห็นภาพรวมว่าแต่ละวิธีหยิบ
    กลุ่มไหน ไม่ใช่เทียบ K เล็ก ๆ ซึ่งดูยากบนกราฟ
    """
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    selections = data.get("selections") or []
    if not selections:
        return {}
    k = max(int(s["k"]) for s in selections)

    out: dict[str, list[int]] = {}
    for s in selections:
        if int(s["k"]) != k:
            continue
        name = s["method"]
        if name == "weighted_sum":
            name = "weighted_sum w={:g}".format(s.get("detail", {}).get("weight", 0))
        idx = [id_to_index[str(m)] for m in s["molecule_ids"]
               if str(m) in id_to_index]
        if idx:
            out[name] = idx
    return out


# ===========================================================================
# หน้าเว็บ
# ===========================================================================

PAGE_TEMPLATE = """<!DOCTYPE html>
<html lang="th">
<head>
<meta charset="utf-8">
<title>__TITLE__</title>
<script>__PLOTLY_JS__</script>
<style>
  :root {
    --craf: #1b6ca8; --vegfr2: #c0392b; --parent: #e67e22;
    --front: #16a085; --muted: #95a5a6; --line: #dfe4e6;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: "Segoe UI", Tahoma, sans-serif;
         color: #22313f; background: #f7f9fa; }
  header { padding: 14px 20px; background: #fff; border-bottom: 1px solid var(--line); }
  h1 { margin: 0; font-size: 17px; }
  .sub { color: #7f8c8d; font-size: 12px; margin-top: 3px; }
  .wrap { display: flex; gap: 14px; padding: 14px; align-items: flex-start; }
  .main { flex: 1 1 auto; min-width: 0; background: #fff;
          border: 1px solid var(--line); border-radius: 6px; padding: 10px; }
  .side { flex: 0 0 310px; display: flex; flex-direction: column; gap: 12px; }
  .card { background: #fff; border: 1px solid var(--line);
          border-radius: 6px; padding: 12px; }
  .card h2 { margin: 0 0 8px; font-size: 13px; color: #34495e; }
  #structure { min-height: 165px; display: flex; align-items: center;
               justify-content: center; color: var(--muted); font-size: 12px;
               text-align: center; }
  #structure svg { max-width: 100%; height: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  td { padding: 3px 0; }
  td.k { color: #7f8c8d; }
  td.v { text-align: right; font-variant-numeric: tabular-nums; }
  input[type=range] { width: 100%; }
  .count { font-size: 22px; font-weight: 600; color: var(--craf); }
  .count small { font-size: 12px; font-weight: 400; color: var(--muted); }
  select, button { font: inherit; padding: 5px 7px; width: 100%;
                   border: 1px solid var(--line); border-radius: 4px;
                   background: #fff; }
  .note { font-size: 11px; color: var(--muted); margin-top: 7px; line-height: 1.5; }

  /* แถบผลการวิเคราะห์เพิ่มเติม ตัวเลขล้วน ไม่ต้องอธิบายยาว */
  .results { display: grid; gap: 12px; padding: 0 14px 18px;
             grid-template-columns: repeat(auto-fit, minmax(265px, 1fr)); }
  .results .card h2 { display: flex; justify-content: space-between;
                      align-items: baseline; gap: 8px; }
  .big { font-size: 27px; font-weight: 600; color: var(--craf);
         font-variant-numeric: tabular-nums; line-height: 1.15; }
  .big small { font-size: 12px; font-weight: 400; color: var(--muted); }
  .bars { margin: 9px 0 4px; }
  .bar { display: flex; align-items: center; gap: 7px; font-size: 12px;
         margin-bottom: 5px; }
  .bar .lab { flex: 0 0 86px; color: #7f8c8d; }
  .bar .track { flex: 1 1 auto; height: 13px; background: #eef2f3;
                border-radius: 3px; overflow: hidden; }
  .bar .fill { height: 100%; background: var(--craf); }
  .bar .fill.alt { background: var(--muted); }
  .bar .val { flex: 0 0 48px; text-align: right;
              font-variant-numeric: tabular-nums; }
  .results table td.v { font-variant-numeric: tabular-nums; }
  .tag { font-size: 11px; padding: 1px 6px; border-radius: 9px;
         white-space: nowrap; }
  .tag.win { background: #e8f6f3; color: #0e6655; }
  .tag.same { background: #fdf2e3; color: #9c640c; }
  .warn { font-size: 11px; color: #9c640c; background: #fdf2e3;
          border-radius: 4px; padding: 6px 8px; margin-top: 8px;
          line-height: 1.5; }
</style>
</head>
<body>
<header>
  <h1>__TITLE__</h1>
  <div class="sub">__SUBTITLE__</div>
</header>

<div class="wrap">
  <div class="main"><div id="plot" style="height:620px"></div></div>

  <div class="side">
    <div class="card">
      <h2>โครงสร้างโมเลกุล</h2>
      <div id="structure">ชี้ที่จุดใดจุดหนึ่งในกราฟ</div>
      <table id="info"></table>
    </div>

    <div class="card">
      <h2>เพดาน VEGFR2</h2>
      <input type="range" id="ceiling" min="0" max="100" step="0.01">
      <div class="count"><span id="nleft">-</span>
        <small>สารที่ผ่านเกณฑ์ C-RAF และอยู่ใต้เพดาน <span id="ceilval"></span></small></div>
      <div class="note">เลื่อนไปทางซ้ายคือเข้มงวดขึ้น
        (ยอมให้จับ VEGFR2 ได้น้อยลง) เส้นประสีส้มคือตำแหน่งของซอราเฟนิบ</div>
    </div>

    <div class="card">
      <h2>เน้นวิธีเลือกสาร</h2>
      <select id="baseline"></select>
      <div class="note">ดูว่าแต่ละวิธีหยิบสารกลุ่มไหนไป
        วิธีที่ดีควรกระจุกอยู่มุมขวาล่าง</div>
    </div>

    <div class="card" id="setcard" style="display:none">
      <h2>ชุดโครงสร้างโปรตีน</h2>
      <select id="structureset"></select>
      <div class="note">ถ้าอันดับเปลี่ยนไปมากเมื่อสลับชุด
        แปลว่าผลขึ้นกับโครงสร้างที่เลือกใช้</div>
    </div>
  </div>
</div>

<div class="results" id="results"></div>

<script>
const DATA = __DATA__;

const COLORS = ["#95a5a6", "#1b6ca8", "#16a085"];
const NAMES  = ["อนุพันธ์อื่น", "ผ่านเกณฑ์ทั้งสองข้อ", "อยู่บน Pareto front"];

function activeSet() {
  const sel = document.getElementById("structureset");
  return (sel && sel.value && DATA.sets[sel.value]) ? DATA.sets[sel.value] : DATA.points;
}

// 🔴 ห้ามใช้ hoverinfo:"none"
// มันปิดทั้งป้ายและเหตุการณ์ plotly_hover ทำให้แผงโครงสร้างด้านขวาไม่ทำงาน
// ใช้ hovertemplate แทน ได้ป้ายเล็ก ๆ ให้เห็นทันทีและเหตุการณ์ยังยิงปกติ
function traces(pts, ceiling, highlight) {
  const out = [];
  for (let g = 0; g < 3; g++) {
    const x = [], y = [], ids = [];
    for (let i = 0; i < pts.x.length; i++) {
      if (pts.group[i] !== g) continue;
      if (pts.y[i] > ceiling) continue;
      x.push(pts.x[i]); y.push(pts.y[i]); ids.push(i);
    }
    out.push({
      x: x, y: y, customdata: ids, mode: "markers", type: "scatter",
      name: NAMES[g] + " (" + x.length + ")",
      marker: { size: g === 2 ? 13 : (g === 1 ? 7 : 4),
                color: COLORS[g], opacity: g === 0 ? 0.35 : 0.85,
                line: { width: g === 2 ? 1 : 0, color: "#000" } },
      hovertemplate: "C-RAF %{x:.1f}<br>VEGFR2 %{y:.1f}<extra></extra>"
    });
  }
  if (highlight && highlight.length) {
    const x = [], y = [], ids = [];
    highlight.forEach(function (i) {
      if (pts.y[i] > ceiling) return;
      x.push(pts.x[i]); y.push(pts.y[i]); ids.push(i);
    });
    out.push({
      x: x, y: y, customdata: ids, mode: "markers", type: "scatter",
      name: "วิธีที่เลือก (" + x.length + ")",
      marker: { size: 15, color: "rgba(0,0,0,0)",
                line: { width: 2, color: "#8e44ad" } },
      hovertemplate: "C-RAF %{x:.1f}<br>VEGFR2 %{y:.1f}<extra></extra>"
    });
  }
  out.push({
    x: [pts.parent.x], y: [pts.parent.y], mode: "markers", type: "scatter",
    name: "ซอราเฟนิบ", customdata: [-1],
    marker: { size: 19, symbol: "star", color: "#e67e22",
              line: { width: 1, color: "#000" } },
    hovertemplate: "ซอราเฟนิบ<br>C-RAF %{x:.1f} · VEGFR2 %{y:.1f}<extra></extra>"
  });
  return out;
}

function layout(pts, ceiling) {
  return {
    margin: { l: 62, r: 14, t: 10, b: 54 },
    xaxis: { title: { text: "เปอร์เซ็นไทล์ C-RAF  (สูง = จับแน่น)" },
             range: [-2, 102], zeroline: false },
    yaxis: { title: { text: "เปอร์เซ็นไทล์ VEGFR2  (ต่ำ = เลือกจำเพาะ)" },
             range: [-2, 102], zeroline: false },
    legend: { orientation: "h", y: 1.08, x: 0 },
    shapes: [
      { type: "line", x0: pts.parent.x, x1: pts.parent.x, y0: -2, y1: 102,
        line: { color: "#e67e22", dash: "dash", width: 1 } },
      { type: "line", x0: -2, x1: 102, y0: pts.parent.y, y1: pts.parent.y,
        line: { color: "#e67e22", dash: "dash", width: 1 } },
      { type: "line", x0: -2, x1: 102, y0: ceiling, y1: ceiling,
        line: { color: "#c0392b", width: 1 } }
    ],
    hovermode: "closest"
  };
}

function countPassing(pts, ceiling) {
  // 🔴 ใช้ธง passes ที่มาจากตารางอันดับเป็นตัวตัดสิน ไม่คำนวณใหม่ทั้งหมด
  //
  // ranking.csv ปัดเปอร์เซ็นไทล์เหลือทศนิยม 2 ตำแหน่ง มีอยู่ 4 โมเลกุล
  // ที่ค่าปัดแล้วเท่ากับ 91.26 แต่ค่าจริงเกินระดับของซอราเฟนิบ (91.2637)
  // ถ้าคำนวณใหม่จากค่าที่ปัดแล้ว ทั้งสี่ตัวจะถูกนับว่าผ่าน ทั้งที่ไม่ผ่าน
  // แล้วเลขในหน้าเว็บจะไม่ตรงกับเลขในตารางอันดับและในรายงาน
  //
  // เมื่อเลื่อนเพดานขึ้นเหนือระดับซอราเฟนิบ จึงค่อยนับตัวที่เพิ่มเข้ามาใหม่
  let n = 0;
  for (let i = 0; i < pts.x.length; i++) {
    if (!pts.passes_craf[i]) continue;
    if (pts.y[i] > ceiling) continue;
    if (pts.passes[i]) { n++; continue; }
    if (pts.y[i] > pts.parent.y) n++;      // เพดานสูงกว่าเดิม จึงเพิ่งเข้าเกณฑ์
  }
  return n;
}

function showMolecule(pts, i) {
  const box = document.getElementById("structure");
  const info = document.getElementById("info");
  if (i < 0) {
    box.innerHTML = "<b>ซอราเฟนิบ</b><br>จุดอ้างอิงของเกณฑ์ทั้งหมด";
    info.innerHTML = row("เปอร์เซ็นไทล์ C-RAF", pts.parent.x)
                   + row("เปอร์เซ็นไทล์ VEGFR2", pts.parent.y);
    return;
  }
  const svg = DATA.structures[String(i)];
  box.innerHTML = svg ? svg
    : "ไม่ได้วาดโครงสร้างของตัวนี้ไว้<br>(วาดเฉพาะ "
      + DATA.meta.n_structures + " อันดับแรก เพื่อให้ไฟล์ไม่ใหญ่เกินไป)";
  info.innerHTML =
      row("อันดับ", pts.rank[i])
    + row("RSPI", pts.rspi[i])
    + row("เปอร์เซ็นไทล์ C-RAF", pts.x[i])
    + row("เปอร์เซ็นไทล์ VEGFR2", pts.y[i])
    + row("คะแนน C-RAF", pts.craf[i] + " kcal/mol")
    + row("คะแนน VEGFR2", pts.vegfr2[i] + " kcal/mol");
}

function row(k, v) {
  return "<tr><td class='k'>" + k + "</td><td class='v'>" + v + "</td></tr>";
}

function draw() {
  const pts = activeSet();
  const ceiling = Number(document.getElementById("ceiling").value);
  const sel = document.getElementById("baseline").value;
  const highlight = (sel && DATA.baselines[sel]) ? DATA.baselines[sel] : null;

  document.getElementById("ceilval").textContent = ceiling.toFixed(2);
  document.getElementById("nleft").textContent = countPassing(pts, ceiling);

  Plotly.react("plot", traces(pts, ceiling, highlight), layout(pts, ceiling),
               { displaylogo: false, responsive: true });
}

// 🔴 ผูกตัวรับเหตุการณ์ครั้งเดียวเท่านั้น
// ถ้าผูกใหม่ทุกครั้งที่วาด ตัวรับจะซ้อนกันเรื่อย ๆ ทุกครั้งที่เลื่อนสไลเดอร์
// จนเลื่อนไปสักพักแล้วหน้าเว็บจะหน่วง ซึ่งจะเห็นผลตอนใช้งานจริงที่บูธ
function bindHover() {
  const div = document.getElementById("plot");
  const handler = function (ev) {
    if (!ev.points || !ev.points.length) return;
    const cd = ev.points[0].customdata;
    if (cd !== undefined && cd !== null) showMolecule(activeSet(), cd);
  };
  div.on("plotly_hover", handler);
  div.on("plotly_click", handler);     // บนจอสัมผัสที่บูธ ชี้ไม่ได้ ต้องแตะ
}

(function init() {
  const ceiling = document.getElementById("ceiling");
  // 🔴 ตั้งค่าเริ่มต้นเป็นค่าจริงของซอราเฟนิบ ไม่ปัดเศษ
  // ถ้าปัดลง จำนวนที่แสดงจะน้อยกว่าจำนวนที่ผ่านเกณฑ์จริง แล้วคนดูจะสับสน
  // ว่าทำไมตัวเลขบนหัวเรื่องกับในกล่องไม่ตรงกัน
  ceiling.value = DATA.points.parent.y;
  ceiling.addEventListener("input", draw);

  const base = document.getElementById("baseline");
  base.innerHTML = "<option value=''>— ไม่เน้น —</option>"
    + Object.keys(DATA.baselines).map(function (k) {
        return "<option value='" + k + "'>" + k + "</option>"; }).join("");
  base.addEventListener("change", draw);

  const setNames = Object.keys(DATA.sets);
  if (setNames.length > 1) {
    document.getElementById("setcard").style.display = "";
    const sel = document.getElementById("structureset");
    sel.innerHTML = setNames.map(function (k) {
      return "<option value='" + k + "'>" + k + "</option>"; }).join("");
    sel.addEventListener("change", draw);
  }
  draw();
  bindHover();
  drawResults();
})();

// ===========================================================================
// แถบผลการวิเคราะห์เพิ่มเติม
//
// ขั้นตอนไหนยังไม่ได้รัน การ์ดนั้นก็ไม่ขึ้น ไม่ต้องมีช่องว่างหรือขีดกลาง
// เพราะช่องว่างบนจอทำให้คนดูคิดว่าผลเป็นศูนย์ ไม่ใช่ว่ายังไม่ได้ทำ
// ===========================================================================

function el(tag, cls, html) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (html !== undefined) e.innerHTML = html;
  return e;
}

function pct(x) { return (100 * x).toFixed(1) + "%"; }
function num(x) { return x.toLocaleString("en-US"); }

function card(title, badge) {
  const c = el("div", "card");
  c.appendChild(el("h2", null,
    "<span>" + title + "</span>" + (badge || "")));
  return c;
}

function bar(label, value, alt) {
  const b = el("div", "bar");
  b.appendChild(el("span", "lab", label));
  const track = el("div", "track");
  track.appendChild(el("div", "fill" + (alt ? " alt" : "")))
       .style.width = (100 * value).toFixed(1) + "%";
  b.appendChild(track);
  b.appendChild(el("span", "val", pct(value)));
  return b;
}

function rows(pairs) {
  const t = el("table");
  pairs.forEach(function (p) {
    const tr = el("tr");
    tr.appendChild(el("td", "k", p[0]));
    tr.appendChild(el("td", "v", p[1]));
    t.appendChild(tr);
  });
  return t;
}

function cardScaffold(d) {
  const c = card("การคุมโครงสร้างแกน");
  const bars = el("div", "bars");
  bars.appendChild(bar("คุมแกน", d.constrained.scaffold_kept / d.constrained.n));
  bars.appendChild(bar("ไม่คุมแกน",
    d.unconstrained.scaffold_kept / d.unconstrained.n, true));
  c.appendChild(bars);
  c.appendChild(el("div", "big",
    "+" + (100 * d.retention_gap).toFixed(1)
    + " <small>จุดเปอร์เซ็นต์ ของการคงแกน diaryl urea</small>"));
  return c;
}

function cardMl(d) {
  const best = d.paired_spearman_delta.length
    ? d.paired_spearman_delta[0].best : null;
  const verdict = {};
  d.paired_spearman_delta.forEach(function (p) {
    verdict[p.other] = (p.lo > 0 || p.hi < 0)
      ? "<span class='tag win'>" + best + " ดีกว่า</span>"
      : "<span class='tag same'>ไม่ต่าง</span>";
  });
  const c = card("เทียบโมเดลเรียนรู้ของเครื่อง",
    "<small style='color:#95a5a6;font-weight:400'>Spearman</small>");
  const t = el("table");
  d.results.forEach(function (r) {
    const tr = el("tr");
    tr.appendChild(el("td", "k", r.name));
    tr.appendChild(el("td", "v", r.metrics.spearman.value.toFixed(3)));
    tr.appendChild(el("td", "v", verdict[r.name] || ""));
    t.appendChild(tr);
  });
  c.appendChild(t);
  c.appendChild(el("div", "note",
    num(d.n_molecules) + " โมเลกุล · แบ่ง " + d.n_splits
    + " ส่วนตาม scaffold · bootstrap แบบจับคู่"));
  return c;
}

function cardAlpha(d) {
  const top = d.points.reduce(function (a, b) {
    return b.value > a.value ? b : a; });
  const c = card("RSPI แบบถ่วงน้ำหนัก");
  c.appendChild(el("div", "big",
    top.value.toFixed(3)
    + " <small>Spearman สูงสุด ที่ alpha = " + top.alpha.toFixed(2) + "</small>"));
  c.appendChild(rows([
    ["ช่วง 95%", "[" + top.lo.toFixed(3) + ", " + top.hi.toFixed(3) + "]"],
    ["คู่ที่สูตรเดิมแยกไม่ออก", num(d.n_tie_pairs)],
    ["ใน " + d.n_top_checked + " อันดับแรกที่เงื่อนไขตัดออก", d.n_excluded],
  ]));
  if (!d.recommend_new_alpha) {
    c.appendChild(el("div", "warn",
      "ยังไม่มี alpha ไหนชนะสูตรเดิมออกนอกช่วงความเชื่อมั่น "
      + "ผลหลักจึงรายงานด้วย alpha = 0.50 ตามที่ประกาศไว้"));
  }
  return c;
}

function cardUncertainty(d) {
  const c = card("งบประมาณความไม่แน่นอน");
  c.appendChild(el("div", "big",
    (d.reliability_score * d.reliability_activity).toFixed(2)
    + " <small>สัดส่วนสัญญาณจริงที่เหลือ (R_x x R_y)</small>"));
  const budget = (d.sources || []).filter(function (s) {
    return s.in_budget && s.variance_share !== null; });
  budget.sort(function (a, b) {
    return b.variance_share - a.variance_share; });
  const lines = budget.map(function (s) {
    return [s.label, (s.variance_share * 100).toFixed(0) + "%"]; });
  lines.push(["rho ที่วัดได้", d.rho_observed.toFixed(3)
    + " [" + d.rho_observed_lo.toFixed(3)
    + ", " + d.rho_observed_hi.toFixed(3) + "]"]);
  lines.push(["rho ถ้าวัดแม่นสมบูรณ์ (ประมาณ)", d.rho_true.toFixed(3)]);
  if (d.n_public_ceiling) {
    lines.push(["เพดานข้อมูลสาธารณะ", d.n_public_ceiling + " สาร"]);
  }
  c.appendChild(rows(lines));
  c.appendChild(el("div", "warn",
    "rho ที่แก้การกดแล้วเป็นค่าประมาณที่ยังคร่อมศูนย์ "
    + "ผลการทดสอบสมมติฐาน 3.1 ยังไม่มีนัยสำคัญตามเดิม"));
  return c;
}

function cardNovelty(d) {
  const c = card("ความใหม่เทียบ ChEMBL");
  c.appendChild(el("div", "big",
    num(d.n_library - d.n_exact) + " <small>จาก " + num(d.n_library)
    + " ตัว ไม่ซ้ำกับสารที่มีรายงานแล้ว</small>"));
  c.appendChild(rows([
    ["ซ้ำพอดี", num(d.n_exact) + " ตัว"],
    ["สารอ้างอิงที่เทียบ", num(d.n_known) + " ตัว"],
    ["Tanimoto ใกล้สุด (มัธยฐาน)", d.median_similarity.toFixed(3)],
  ]));
  return c;
}

// 🔴 เป็นฟังก์ชัน ไม่ใช่ const
// init() ถูกเรียกก่อนบรรทัดนี้ ถ้าเก็บรายการไว้ใน const จะได้
//     ReferenceError: Cannot access 'CARDS' before initialization
// แล้วแถบผลทั้งแถบหายไปเงียบ ๆ โดยหน้าอื่นยังทำงานปกติ ไม่มีอะไรฟ้อง
// การประกาศแบบ function ถูกยกขึ้นไปก่อนเสมอ ลำดับจึงไม่สำคัญอีกต่อไป
function cardBuilders() {
  return [
    ["scaffold_baseline", cardScaffold],
    ["ml_benchmark", cardMl],
    ["rspi_alpha", cardAlpha],
    ["novelty", cardNovelty],
    ["uncertainty", cardUncertainty],
  ];
}

function drawResults() {
  const host = document.getElementById("results");
  if (!host) return;
  const extra = DATA.extra || {};
  cardBuilders().forEach(function (pair) {
    const d = extra[pair[0]];
    if (!d) return;                       // ยังไม่ได้รันขั้นตอนนี้
    host.appendChild(pair[1](d));
  });
}
</script>
</body>
</html>
"""


# ===========================================================================
# การประกอบไฟล์
# ===========================================================================

def build_html(
    points: Mapping[str, Any],
    structures: Mapping[int, str],
    baselines: Mapping[str, Sequence[int]],
    sets: Mapping[str, Any],
    title: str,
    subtitle: str,
    extra: Mapping[str, Any] | None = None,
) -> str:
    """
    ประกอบหน้าเว็บเป็นไฟล์เดียว

    🔴 ฝัง plotly.js ลงไปตรง ๆ ไม่ใช่ลิงก์ไปยัง CDN
    ถ้าใช้ลิงก์ หน้าเว็บจะว่างเปล่าเมื่อไม่มีเน็ต ซึ่งคือสถานการณ์ที่บูธ
    """
    from plotly.offline import get_plotlyjs

    payload = {
        "points": points,
        "structures": {str(k): v for k, v in structures.items()},
        "baselines": {k: list(v) for k, v in baselines.items()},
        "sets": dict(sets),
        "meta": {"n_structures": len(structures)},
        "extra": dict(extra or {}),
    }
    data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    # ใช้ replace ไม่ใช่ format/%-formatting เพราะเทมเพลตมีวงเล็บปีกกาของ CSS
    # และ JS เต็มไปหมด ซึ่งจะชนกับไวยากรณ์ของ format ทันที
    html = PAGE_TEMPLATE
    html = html.replace("__PLOTLY_JS__", get_plotlyjs())
    html = html.replace("__DATA__", data_json)
    html = html.replace("__TITLE__", title)
    html = html.replace("__SUBTITLE__", subtitle)
    return html


def check_size(path: Path, limit_mb: float) -> None:
    """
    🔴 ตรวจขนาดจริงเสมอ ไม่ใช่ประมาณเอา

    สเปกกำหนดไม่เกิน 20 MB เพราะไฟล์ใหญ่กว่านั้นเปิดช้าจนใช้ที่บูธไม่ได้
    และคัดลอกใส่แฟลชไดรฟ์ลำบาก ถ้าเกินต้องรู้ตอนนี้ ไม่ใช่ตอนยืนหน้าบูธ
    """
    size = path.stat().st_size
    if size > limit_mb * MB:
        raise SetupError(
            "ไฟล์ที่ได้ใหญ่ {:.1f} MB เกินเพดาน {:.0f} MB\n"
            "  ลดจำนวนโครงสร้างที่วาดด้วย --max-structures แล้วลองใหม่\n"
            "  (ไฟล์: {})".format(size / MB, limit_mb, path))


# ===========================================================================
# CLI
# ===========================================================================

def main(argv: Sequence[str] | None = None) -> int:
    from .db import load_config

    ap = argparse.ArgumentParser(
        prog="python -m src.cli dashboard",
        description="ตอนที่ 13 — หน้าเว็บสำรวจผล เปิดได้โดยไม่ต้องต่อเน็ต")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--out", default="figures/dashboard.html")
    ap.add_argument("--max-structures", type=int, default=300,
                    help="วาดโครงสร้างกี่อันดับแรก (มากขึ้น = ไฟล์ใหญ่ขึ้น)")
    ap.add_argument("--limit-mb", type=float, default=20.0)
    ap.add_argument("--svg-size", type=int, nargs=2, default=[260, 200],
                    metavar=("W", "H"))
    args = ap.parse_args(list(argv) if argv is not None else None)

    config = load_config(args.config)
    processed = Path(args.processed)

    try:
        rows = read_ranking(processed / "ranking.csv")
        summary_path = processed / "ranking_summary.json"
        if not summary_path.exists():
            raise SetupError(
                "ไม่พบ {}\n  สร้างก่อนด้วย: python -m src.cli rank"
                .format(summary_path))
        with open(summary_path, encoding="utf-8") as fh:
            summary = json.load(fh)
    except SetupError as exc:
        print("ยังทำขั้นตอนนี้ไม่ได้: {}".format(exc), file=sys.stderr)
        return 1

    report = DashboardReport(n_molecules=len(rows))
    points = build_points(rows, summary)
    report.n_passing = sum(1 for g in points["group"] if g >= 1)
    report.front_size = sum(1 for g in points["group"] if g == 2)

    print("กำลังวาดโครงสร้าง {:,} อันดับแรก ...".format(args.max_structures))
    width, height = args.svg_size
    structures: dict[int, str] = {}
    order = sorted(range(len(rows)), key=lambda i: points["rank"][i])
    for i in order[:args.max_structures]:
        svg = molecule_svg(points["smiles"][i], width, height)
        if svg:
            structures[i] = svg
    report.n_structures = len(structures)

    # smiles ไม่ต้องส่งไปหน้าเว็บ เปลืองที่และไม่ได้ใช้
    points.pop("smiles", None)

    id_to_index = {mid: i for i, mid in enumerate(points["id"])}
    baselines = load_baselines(processed / "baselines.json", id_to_index)
    report.baselines = sorted(baselines)

    sets = {"{} + {}".format(summary.get("receptor_craf", "set 1"),
                             summary.get("receptor_vegfr2", "")): points}
    report.has_second_set = len(sets) > 1

    title = "{} — ผลการจัดอันดับอนุพันธ์ซอราเฟนิบ".format(
        config.get("project", {}).get("name", "YSC"))
    subtitle = ("อนุพันธ์ {:,} ตัว · ผ่านเกณฑ์ {:,} ตัว · Pareto front {:,} ตัว"
                " · เปิดได้โดยไม่ต้องต่อเน็ต".format(
                    report.n_molecules, report.n_passing, report.front_size))

    try:
        extra = load_extra_results(processed)
    except SetupError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    report.extra = sorted(extra)
    report.missing = missing_extra(processed)

    html = build_html(points, structures, baselines, sets, title, subtitle,
                      extra=extra)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    report.path = str(out)
    report.size_bytes = out.stat().st_size

    try:
        check_size(out, args.limit_mb)
    except SetupError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print()
    print("=" * 70)
    print("ตอนที่ 13 — หน้าเว็บสำรวจผล")
    print("=" * 70)
    print("  {:<40}{:>12,}".format("อนุพันธ์ในกราฟ", report.n_molecules))
    print("  {:<40}{:>12,}".format("วาดโครงสร้างไว้", report.n_structures))
    print("  {:<40}{:>12,}".format("ผ่านเกณฑ์ทั้งสองข้อ", report.n_passing))
    print("  {:<40}{:>12,}".format("อยู่บน Pareto front", report.front_size))
    print("  {:<40}{:>12}".format("วิธีเลือกสารที่เน้นได้",
                                  len(report.baselines) or "-"))
    print("  {:<40}{:>9.1f} MB".format("ขนาดไฟล์ (เพดาน {:.0f} MB)".format(
        args.limit_mb), report.size_mb))
    print("  {:<40}{:>12}".format("ผลวิเคราะห์เพิ่มเติมบนหน้า",
                                  len(report.extra) or "-"))
    for key in report.extra:
        print("      {}".format(key))
    if report.missing:
        # 🔴 เอ่ยชื่อสิ่งที่ยังไม่มี การ์ดที่หายไปเงียบ ๆ
        # แยกไม่ออกจากหน้าที่สมบูรณ์แล้ว
        print()
        print("  ยังไม่มีผลของขั้นตอนเหล่านี้ จึงไม่มีการ์ดบนหน้า")
        for key in report.missing:
            print("      {:<24}python -m src.cli {}".format(
                key, key.replace("_", "-")))
    print()
    print("  {}".format(out))
    print()
    print("  เปิดด้วยการดับเบิลคลิกไฟล์ได้เลย ไม่ต้องต่อเน็ต ไม่ต้องมีเซิร์ฟเวอร์")
    print("=" * 70)
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
