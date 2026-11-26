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
    has_second_set: bool = False
    size_bytes: int = 0
    path: str = ""

    @property
    def size_mb(self) -> float:
        return self.size_bytes / MB


# ===========================================================================
# การเตรียมข้อมูล
# ===========================================================================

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
})();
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

    html = build_html(points, structures, baselines, sets, title, subtitle)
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
    print()
    print("  {}".format(out))
    print()
    print("  เปิดด้วยการดับเบิลคลิกไฟล์ได้เลย ไม่ต้องต่อเน็ต ไม่ต้องมีเซิร์ฟเวอร์")
    print("=" * 70)
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
