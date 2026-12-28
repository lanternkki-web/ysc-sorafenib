# -*- coding: utf-8 -*-
"""สร้าง flowchart ของโครงงานเป็น SVG (รูปทรงมาตรฐาน + ลูกศรมีป้ายกำกับ + ลูปย้อนกลับ)"""
W, H = 2100, 3260
TEAL, INK, LINE, GREY = "#0f766e", "#17212b", "#64748b", "#8b97a5"
AMBER, BLUE, RED = "#b45309", "#1b4b8f", "#9f1239"

out = []
def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

nodes = {}

def text(cx, cy, lines, size=24, fill=INK, weight="400", anchor="middle"):
    lh = size * 1.34
    y0 = cy - (len(lines) - 1) * lh / 2 + size * 0.35
    t = [f'<text x="{cx}" y="{y0:.1f}" text-anchor="{anchor}" font-family="Sarabun" '
         f'font-size="{size}" font-weight="{weight}" fill="{fill}">']
    for i, ln in enumerate(lines):
        t.append(f'<tspan x="{cx}" dy="{0 if i==0 else lh:.1f}">{esc(ln)}</tspan>')
    t.append('</text>')
    out.append("".join(t))

def node(nid, kind, cx, cy, w, h, lines, size=24, accent=None):
    nodes[nid] = dict(cx=cx, cy=cy, w=w, h=h, kind=kind)
    x, y = cx - w / 2, cy - h / 2
    stroke = accent or ("#0f766e" if kind in ("start", "end") else "#9aa6b4")
    fill = {"start": "#0f766e", "end": "#0f766e", "data": "#f3f7fa",
            "proc": "#ffffff", "dec": "#fffaf0", "key": "#f1fbf8",
            "stub": "#fdf2f4", "note": "#fdf8ee"}[kind]
    sw = 3 if kind in ("key", "dec") else 2.2
    if kind in ("start", "end"):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{h/2}" fill="{TEAL}"/>')
        text(cx, cy, lines, size, "#ffffff", "600"); return
    if kind == "data":
        s = 22
        out.append(f'<polygon points="{x+s},{y} {x+w},{y} {x+w-s},{y+h} {x},{y+h}" '
                   f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
    elif kind == "dec":
        out.append(f'<polygon points="{cx},{y} {x+w},{cy} {cx},{y+h} {x},{cy}" '
                   f'fill="{fill}" stroke="{AMBER}" stroke-width="{sw}"/>')
    elif kind == "note":
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" '
                   f'stroke="{AMBER}" stroke-width="2.2" stroke-dasharray="9 6"/>')
    elif kind == "stub":
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" '
                   f'stroke="#d1a0ad" stroke-width="2"/>')
    else:
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="{fill}" '
                   f'stroke="{stroke}" stroke-width="{sw}"/>')
    col = {"stub": RED, "note": "#7a5209"}.get(kind, INK)
    text(cx, cy, lines, size, col, "600" if kind == "key" else "400")

def port(nid, side):
    n = nodes[nid]; cx, cy, w, h = n["cx"], n["cy"], n["w"], n["h"]
    return {"t": (cx, cy - h / 2), "b": (cx, cy + h / 2),
            "l": (cx - w / 2, cy), "r": (cx + w / 2, cy)}[side]

def label(x, y, s, fill=AMBER, size=21, anchor="middle"):
    out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="Sarabun" font-size="{size}" '
               f'font-weight="600" fill="{fill}" paint-order="stroke" stroke="#ffffff" '
               f'stroke-width="6" stroke-linejoin="round">{esc(s)}</text>')

def label_rot(x, y, s, fill=AMBER, size=21):
    out.append(f'<text x="{x}" y="{y}" text-anchor="middle" font-family="Sarabun" font-size="{size}" '
               f'font-weight="600" fill="{fill}" paint-order="stroke" stroke="#ffffff" stroke-width="6" '
               f'stroke-linejoin="round" transform="rotate(-90 {x} {y})">{esc(s)}</text>')

def edge(pts, dash=False, lab=None, labpos=None, col=LINE):
    d = " ".join(f"{p[0]:.0f},{p[1]:.0f}" for p in pts)
    out.append(f'<polyline points="{d}" fill="none" stroke="{col}" stroke-width="2.6" '
               f'{"stroke-dasharray=\'8 6\'" if dash else ""} marker-end="url(#ah)"/>')
    if lab:
        x, y = labpos if labpos else ((pts[0][0] + pts[-1][0]) / 2 + 26, (pts[0][1] + pts[-1][1]) / 2)
        label(x, y, lab, col if col != LINE else AMBER)

def vlink(a, b, lab=None):
    (x1, y1), (x2, y2) = port(a, "b"), port(b, "t")
    if abs(x1 - x2) < 2:
        edge([(x1, y1), (x2, y2)], lab=lab, labpos=(x1 + 24, (y1 + y2) / 2 + 7))
    else:
        my = (y1 + y2) / 2
        edge([(x1, y1), (x1, my), (x2, my), (x2, y2)], lab=lab, labpos=((x1 + x2) / 2, my - 10))

def group(x, y, w, h, title, col=GREY):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="none" '
               f'stroke="{col}" stroke-width="2" stroke-dasharray="3 7"/>')
    out.append(f'<text x="{x+18}" y="{y+34}" font-family="Sarabun" font-size="25" font-weight="700" '
               f'fill="{col}">{esc(title)}</text>')

# ───────────────────────── หัวเรื่อง ─────────────────────────
out.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
out.append(f'<text x="50" y="62" font-family="Sarabun" font-size="44" font-weight="700" fill="{INK}">'
           'ผังการไหลของกระบวนการทำงานและเส้นฐานเปรียบเทียบ</text>')
out.append(f'<text x="50" y="104" font-family="Sarabun" font-size="26" fill="#5b6775">'
           'อนุพันธ์ซอราเฟนิบต่อ C-RAF และ VEGFR2 · ตัวเลขทุกตัวอ่านจากผลที่รันจริงในโครงงาน</text>')
out.append(f'<line x1="50" y1="126" x2="{W-50}" y2="126" stroke="{INK}" stroke-width="3"/>')

# คำอธิบายสัญลักษณ์
lx, ly = 50, 168
out.append(f'<rect x="{lx}" y="{ly}" width="{W-100}" height="62" rx="10" fill="#f6f8fa" stroke="#dde3ea" stroke-width="2"/>')
def legend(x, kind, t):
    cy = ly + 31
    if kind == "proc":
        out.append(f'<rect x="{x}" y="{cy-17}" width="64" height="34" rx="7" fill="#fff" stroke="#9aa6b4" stroke-width="2.2"/>')
    elif kind == "data":
        out.append(f'<polygon points="{x+12},{cy-17} {x+64},{cy-17} {x+52},{cy+17} {x},{cy+17}" fill="#f3f7fa" stroke="#9aa6b4" stroke-width="2.2"/>')
    elif kind == "dec":
        out.append(f'<polygon points="{x+32},{cy-19} {x+64},{cy} {x+32},{cy+19} {x},{cy}" fill="#fffaf0" stroke="{AMBER}" stroke-width="2.2"/>')
    elif kind == "start":
        out.append(f'<rect x="{x}" y="{cy-17}" width="64" height="34" rx="17" fill="{TEAL}"/>')
    elif kind == "note":
        out.append(f'<rect x="{x}" y="{cy-17}" width="64" height="34" rx="7" fill="#fdf8ee" stroke="{AMBER}" stroke-width="2.2" stroke-dasharray="7 5"/>')
    elif kind == "stub":
        out.append(f'<rect x="{x}" y="{cy-17}" width="64" height="34" rx="7" fill="#fdf2f4" stroke="#d1a0ad" stroke-width="2"/>')
    out.append(f'<text x="{x+78}" y="{cy+9}" font-family="Sarabun" font-size="23" fill="#2b3744">{esc(t)}</text>')
legend(76, "start", "เริ่ม / จบ")
legend(330, "data", "ข้อมูลเข้า–ออก")
legend(660, "proc", "กระบวนการ")
legend(960, "dec", "การตัดสินใจ")
legend(1270, "note", "เส้นฐานที่ใช้เทียบ")
legend(1660, "stub", "สิ่งที่ถูกตัดออก")

# ───────────────────────── ส่วนที่ 1: เตรียมข้อมูล ─────────────────────────
C1, C2, C3 = 380, 1050, 1720          # สามคอลัมน์ต้นทาง
node("start", "start", 1050, 288, 1180, 66,
     ["เริ่ม — ออกแบบอนุพันธ์ซอราเฟนิบให้จับ C-RAF ไม่แย่ลง แต่จับ VEGFR2 อ่อนลง"], 26)

node("d1", "data", C1, 404, 440, 78, ["ซอราเฟนิบ (SMILES)", "และแกน diaryl urea ที่ต้องคงไว้"], 23)
node("d2", "data", C2, 404, 460, 78, ["ระเบียน IC₅₀ จาก ChEMBL", "RAF1 5,547 · KDR 16,547 · BRAF 10,930"], 23)
node("d3", "data", C3, 404, 440, 78, ["โครงสร้างโปรตีนจาก PDB 5 โครงสร้าง", "craf_model · 4ASD · 3WZD · 1UWH · 9O0V"], 22)

node("p1", "proc", C1, 540, 430, 92, ["สร้างอนุพันธ์ด้วย CReM", "radius 3 · max_inc 2 · seed 42 → 3,864 ตัว"], 23)
node("p2", "proc", C2, 540, 450, 92, ["คัดกรองระเบียน ChEMBL", "confidence ≥ 9 · wild-type · ไม่ censored · ไม่ซ้ำ"], 22)
node("p3", "proc", C3, 540, 440, 92, ["เตรียมโปรตีน: แยก chain → ลบน้ำและลิแกนด์", "→ เติมไฮโดรเจน pH 7.4 → PDBQT"], 22)

node("x1", "dec", C1, 700, 400, 136, ["ผ่าน Lipinski,", "PAINS และ Brenk?"], 23)
node("s1", "stub", 790, 700, 215, 86, ["ตัดออก", "542 ตัว"], 22)
node("x3", "dec", C3, 700, 400, 136, ["redocking RMSD", "< 2.00 Å?"], 23)
node("s3", "stub", 1300, 700, 320, 100, ["craf_model ไม่มีลิแกนด์ผลึก", "ตรวจด้วย RMSD ไม่ได้ → รายงานเป็นข้อจำกัด"], 20)

node("p4", "data", C1, 866, 430, 86, ["ไลบรารีอนุพันธ์ 3,322 ตัว", "คงแกน diaryl urea 100%"], 23)
node("p5", "data", C2, 866, 470, 92, ["สารอ้างอิงเป้าหมายละ 650 ตัว (แบ่ง 5 ชั้น)", "+ ชุดตรวจจาก IC₅₀ จริง 48 ตัว (เข้ม 43)"], 21)
node("p6", "data", C3, 866, 430, 86, ["รีเซพเตอร์พร้อมใช้", "พร้อมกล่องจับที่ล็อกค่าแล้ว"], 23)

node("p7", "proc", C1, 1000, 430, 86, ["แบ่งชุดก่อนเห็นคะแนน: ground truth 350 ·", "seed set 500 · ที่เหลือ 2,472"], 21)

vlink("start", "d1"); vlink("start", "d2"); vlink("start", "d3")
vlink("d1", "p1"); vlink("d2", "p2"); vlink("d3", "p3")
vlink("p1", "x1"); vlink("p3", "x3")
edge([port("x1", "r"), (port("s1", "l")[0], 700)]); label(790, 634, "ไม่ผ่าน")
edge([port("x3", "l"), (port("s3", "r")[0], 700)]); label(1310, 627, "ไม่ผ่าน")
vlink("x1", "p4", "ผ่าน"); vlink("x3", "p6", "ผ่าน")
vlink("p2", "p5"); vlink("p4", "p7")

# ───────────────────────── ส่วนที่ 2: docking ─────────────────────────
node("q", "key", 1050, 1140, 1360, 92,
     ["สร้างคิวงาน docking บนฐานข้อมูล SQLite — 14,652 งาน",
      "แต่ละงานมี cache_key · run_id · git commit · config_hash จึงย้อนรอยได้ทุกค่า"], 23, TEAL)
node("run", "proc", 1050, 1290, 1180, 86,
     ["รัน AutoDock Vina 1.2.7 · exhaustiveness 8 · seed 42 · 1 เธรดต่องาน",
      "แบ่งงานสองเครื่องด้วย shard แล้วรวมผลด้วย merge-db · รวม 533.3 CPU-hours"], 22)
node("x4", "dec", 1050, 1448, 420, 140, ["งานคำนวณสำเร็จ?"], 24)
node("s4", "stub", 1660, 1448, 420, 96, ["ล้มเหลวถาวร 26 งาน (0.2%)", "บันทึกสาเหตุและรายงานแยก"], 21)
node("sc", "data", 1050, 1612, 900, 82, ["คะแนน docking จริง 14,626 คะแนน (ใช้จัดอันดับเฉพาะค่านี้)"], 24)

edge([port("p7", "b"), (C1, 1070), (560, 1070), (560, 1094)])
edge([port("p5", "b"), (C2, 1094)])
edge([port("p6", "b"), (C3, 1070), (1540, 1070), (1540, 1094)])
vlink("q", "run"); vlink("run", "x4")
edge([port("x4", "r"), (port("s4", "l")[0], 1448)], lab="ไม่สำเร็จ", labpos=(1395, 1434))
vlink("x4", "sc", "สำเร็จ")

# ───────────────────────── ส่วนที่ 3: สามแขน ─────────────────────────
group(40, 1700, 600, 1010, "แขนที่ 1 · เลือกงานคำนวณใต้งบจำกัด", "#6b7684")
group(680, 1700, 760, 1010, "แขนที่ 2 · การจัดอันดับที่เสนอ", TEAL)
group(1480, 1700, 580, 1010, "แขนที่ 3 · ตรวจตัว docking เอง", "#6b7684")

A = 340   # แขน 1
node("a1", "proc", A, 1790, 470, 72, ["เริ่มจาก seed set 500 ตัวที่มีคะแนนแล้ว"], 22)
node("a2", "proc", A, 1894, 470, 78, ["เทรนแบบจำลองแทน (XGBoost ensemble 5 ตัว)"], 22)
node("a3", "proc", A, 2006, 470, 78, ["ทำนายคะแนนและความไม่แน่นอนทั้งคลัง"], 22)
node("a4", "proc", A, 2124, 470, 92, ["เลือก 100 ตัวถัดไปตามกลยุทธ์ที่กำลังทดสอบ"], 22)
node("a5", "proc", A, 2234, 470, 72, ["เปิดคะแนนจริงของ 100 ตัวนั้น"], 22)
node("x5", "dec", A, 2370, 380, 136, ["ใช้งบครบ", "1,000 คะแนนแล้ว?"], 22)
node("a6", "proc", A, 2524, 470, 80, ["วัด recall@20 เทียบเฉลยเต็ม · ทำซ้ำ 10 seed"], 22)
node("n1", "note", A, 2640, 490, 112, ["เส้นฐานในแขนนี้: random · greedy · uncertainty ·",
                                       "UCB · greedy_diverse · ML ล้วน · หลากหลายล้วน ·",
                                       "ridge · RF · LightGBM · XGBoost"], 18)
for a, b in [("a1", "a2"), ("a2", "a3"), ("a3", "a4"), ("a4", "a5"), ("a5", "x5")]:
    vlink(a, b)
vlink("x5", "a6", "ครบแล้ว")
edge([port("x5", "l"), (88, 2370), (88, 1894), (port("a2", "l")[0], 1894)], col=AMBER)
label_rot(72, 2150, "ยังไม่ครบ — วนกลับไปเทรนใหม่", AMBER, 20)
out.append(f'<line x1="{A}" y1="{2564}" x2="{A}" y2="{2588}" stroke="{AMBER}" stroke-width="2.2" stroke-dasharray="8 6"/>')

B = 1060  # แขน 2
node("b1", "proc", B, 1790, 660, 72, ["แปลงคะแนนเป็นเปอร์เซ็นไทล์เทียบสารอ้างอิงของเป้าหมายนั้น"], 21)
node("b2", "proc", B, 1900, 660, 76, ["คำนวณ RSPI = %C-RAF − %VEGFR2 (α = 0.50 ประกาศล่วงหน้า)"], 21)
node("x6", "dec", 960, 2050, 500, 160, ["%C-RAF ≥ 61.46", "และ %VEGFR2 < 91.05?"], 22)
node("s6", "stub", 1330, 2062, 190, 86, ["ตัดออก", "3,146 ตัว"], 21)
node("b3", "proc", B, 2200, 520, 72, ["ผ่านเกณฑ์ 177 จาก 3,323 ตัว"], 22)
node("b4", "key", B, 2310, 640, 80, ["จัดอันดับด้วย Pareto front + crowding (front แรก 4 ตัว)"], 22, TEAL)
node("b5", "data", B, 2424, 640, 76, ["ชุด 20 โมเลกุลที่ผ่านการคัดเลือก (เป็นเซ็ต ไม่ใช่ลำดับ)"], 22)
node("n2", "note", B, 2562, 690, 112, ["เส้นฐานในแขนนี้: สุ่ม · ความคล้ายซอราเฟนิบ · %C-RAF อย่างเดียว ·",
                                       "%VEGFR2 อย่างเดียว · RSPI อย่างเดียว · กรองเงื่อนไขอย่างเดียว ·",
                                       "ผลรวมถ่วงน้ำหนัก 11 ค่า — เลือก 20 ตัวจากคะแนนชุดเดียวกัน"], 18)
for a, b in [("b1", "b2"), ("b2", "x6"), ("b3", "b4"), ("b4", "b5")]:
    vlink(a, b)
edge([port("x6", "r"), (port("s6", "l")[0], 2050)]); label(1330, 1998, "ไม่ผ่าน")
vlink("x6", "b3", "ผ่านทั้งสองข้อ")
out.append(f'<line x1="{B}" y1="{2464}" x2="{B}" y2="{2508}" stroke="{AMBER}" stroke-width="2.2" stroke-dasharray="8 6"/>')

Cc = 1770  # แขน 3
node("c1", "proc", Cc, 1790, 500, 76, ["ชุด DUD-E vgfr2: actives 100 / decoys 900", "dock ด้วยค่าตั้งชุดเดียวกัน"], 21)
node("c2", "proc", Cc, 1902, 500, 76, ["คำนวณ ROC-AUC · PR-AUC", "EF 1/5/20% · BEDROC"], 21)
node("x7", "dec", Cc, 2060, 480, 150, ["ดีกว่าเส้นฐาน", "เดาสุ่มทุกค่า?"], 22)
node("c3", "proc", Cc, 2224, 520, 86, ["สรุปว่าคะแนน docking", "แยกสารออกฤทธิ์ได้จริง"], 22)
node("n3", "note", Cc, 2400, 520, 120, ["เส้นฐานในแขนนี้:", "เดาสุ่ม ROC-AUC 0.500 ·", "PR-AUC 0.100 · EF 1.0 เท่า"], 20)
vlink("c1", "c2"); vlink("c2", "x7"); vlink("x7", "c3", "ดีกว่า")
out.append(f'<line x1="{Cc}" y1="{2267}" x2="{Cc}" y2="{2340}" stroke="{AMBER}" stroke-width="2.2" stroke-dasharray="8 6"/>')

# จากคะแนนจริง → สามแขน
edge([port("sc", "b"), (1050, 1668), (A, 1668), (A, 1754)])
edge([port("sc", "b"), (1050, 1668), (B, 1668), (B, 1754)])
edge([port("sc", "b"), (1050, 1668), (Cc, 1668), (Cc, 1752)])

# ───────────────────────── ส่วนที่ 4: ประเมินและสรุป ─────────────────────────
node("ev", "key", 1050, 2790, 1620, 96,
     ["ประเมินทุกวิธีด้วยเกณฑ์ภายนอกชุดเดียวกัน — ฤทธิ์ IC₅₀ ที่วัดจริง 43 สาร (recall@K, Borda count)",
      "และความคงเส้นคงวาเมื่อสลับโครงสร้าง VEGFR2 จาก 4ASD เป็น 3WZD (Kuncheva index, RBO)"], 22, TEAL)
node("x8", "dec", 1050, 2960, 620, 136, ["ช่วงความเชื่อมั่นของผลต่าง", "ไม่คร่อมศูนย์?"], 23)
node("o1", "proc", 420, 2960, 560, 96, ["รายงานว่าชนะเส้นฐานนั้น", "อย่างมีนัยสำคัญ"], 22)
node("o2", "proc", 1700, 2960, 640, 96, ["รายงานตามจริงว่ายังสรุปไม่ได้", "— ผลที่เกิดขึ้นจริงในงานนี้"], 22)
node("end", "end", 1050, 3140, 1360, 66,
     ["จบ — ชุดโมเลกุลที่เสนอ พร้อมเส้นฐานที่เทียบและข้อจำกัดที่รายงานครบ"], 25)

edge([port("a6", "b"), (A, 2676), (A, 2724), (1050 - 560, 2724), (1050 - 560, 2742)])
edge([port("b5", "b"), (B, 2676), (B, 2724), (1050, 2724), (1050, 2742)])
edge([port("c3", "b"), (Cc, 2676), (Cc, 2724), (1050 + 560, 2724), (1050 + 560, 2742)])
vlink("ev", "x8")
edge([port("x8", "l"), (port("o1", "r")[0], 2960)], lab="ไม่คร่อม", labpos=(700, 2946))
edge([port("x8", "r"), (port("o2", "l")[0], 2960)], lab="คร่อมศูนย์", labpos=(1395, 2946))
edge([port("o1", "b"), (420, 3080), (1050 - 300, 3080), (1050 - 300, 3107)])
edge([port("o2", "b"), (1700, 3080), (1050 + 300, 3080), (1050 + 300, 3107)])

svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
       f'<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
       f'orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="{LINE}"/></marker></defs>'
       + "".join(out) + '</svg>')
open("figures/fig_flowchart.svg", "w", encoding="utf-8").write(svg)
open("figures/fig_flowchart.html", "w", encoding="utf-8").write(
    '<!DOCTYPE html><meta charset="utf-8"><style>*{margin:0;padding:0}body{background:#fff}</style>' + svg)
print("ok", W, H)
