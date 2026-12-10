---
name: run-ysc-sorafenib
description: Build, run, dock, and screenshot the ysc-sorafenib pipeline. Use when asked to run, start, build, test, dock, re-rank, regenerate figures, or screenshot the dashboard of this sorafenib-derivative ranking project.
---

# รันโครงงาน ysc-sorafenib

ท่อคัดกรองอนุพันธ์ซอราเฟนิบ เป็น **CLI ภาษาไพทอน** (`python -m src.cli <คำสั่ง>`)
ที่เขียนผลลงฐานข้อมูล SQLite (`db/ysc.sqlite`) และ `data/processed/`

**ขับด้วย `.claude/skills/run-ysc-sorafenib/driver.py`** ซึ่งรันทุกอย่างบน
**สำเนาที่แยกออกมาใน `/tmp/ysc-scratch`** ฐานข้อมูลจริงจึงไม่ถูกแตะ

> 🔴 **อย่ารัน `python -m src.cli` ตรง ๆ เพื่อ "ลองดู"**
> คำสั่งหลายตัว (`enqueue`, `dock`, `rank`, `evaluate`, `generate`) เขียนทับ
> ผลที่ใช้เวลา docking หลายสิบชั่วโมงกว่าจะได้มา โดยไม่ถามและไม่มีอะไรเตือน
> ใช้ driver หรือส่ง `--config` ที่ชี้ไปสำเนาเสมอ

เส้นทางทั้งหมดในไฟล์นี้นับจากรากของ repo

---

## Prerequisites

**คอนเทนเนอร์คลาวด์ของโครงงานนี้มีแพ็กเกจครบอยู่แล้วใน `python` หลัก**
(รวม rdkit, meeko, gemmi, crem, dimorphite_dl) ตรวจได้ด้วย

```bash
python -c "import rdkit,scipy,numpy,pandas,sklearn,yaml,matplotlib,plotly,psutil,pytest,meeko,crem,gemmi,dimorphite_dl;print('all import OK')"
# all import OK
```

ถ้าได้ `all import OK` ข้ามขั้นลงแพ็กเกจไปที่หัวข้อ Run ได้เลย ตัวอย่างในไฟล์นี้
ใช้ `python` ตรง ๆ (ในคอนเทนเนอร์คือ `/usr/local/bin/python`)

**บนเครื่องเปล่า** ที่ไม่มีแพ็กเกจพวกนี้ ให้สร้าง venv ก่อน แล้วอ่านทุกคำสั่ง
ข้างล่างโดยแทน `python` ด้วย `python`

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install gemmi
```

> 🔴 **`gemmi` ไม่ได้อยู่ใน `requirements.txt` แต่ `meeko` 0.8.0 ต้องใช้**
> ถ้าไม่ลง เทสต์ใน `tests/test_dock.py` จะพัง 5 ข้อด้วย
> `ModuleNotFoundError: No module named 'gemmi'` ซึ่งอ่านแล้วไม่รู้เลยว่า
> ต้นเหตุคือ meeko

> `requirements.txt` เขียนว่า rdkit ต้องลงผ่าน conda-forge เพราะ pip มีปัญหา
> **บนลินุกซ์ pip ใช้ได้ปกติ** คำเตือนนั้นเขียนไว้สำหรับวินโดวส์

### AutoDock Vina (เฉพาะถ้าจะ dock จริง)

`config/config.yaml` ชี้ไป `C:/tools/vina/vina.exe` ซึ่งเป็นเส้นทางบนวินโดวส์
บนลินุกซ์โหลดไบนารีสแตติกมาใช้ได้เลย ไม่ต้องคอมไพล์

```bash
mkdir -p /opt/vina && \
curl -sSL -o /opt/vina/vina \
  https://github.com/ccsb-scripps/AutoDock-Vina/releases/download/v1.2.7/vina_1.2.7_linux_x86_64 && \
chmod +x /opt/vina/vina && /opt/vina/vina --version
# AutoDock Vina v1.2.7
```

driver หา vina จาก `PATH` แล้ว `/opt/vina/vina` เอง ถ้าไม่พบจะข้ามขั้น docking
แทนที่จะล้ม

> บางแซนด์บ็อกซ์ (รวมคอนเทนเนอร์คลาวด์นี้) บล็อกการดาวน์โหลดไบนารี vina —
> `curl` ด้านบนถูกปฏิเสธ ขั้น `dock-one` จึงข้ามไปโดยอัตโนมัติ ส่วนขั้น
> วิเคราะห์ / รูป / dashboard / เทสต์ ยังรันได้ครบ เพราะใช้คะแนน docking ที่
> commit ไว้แล้ว ไม่ต้อง dock ใหม่ ตัวเลขคะแนน vina ในหัวข้อ Gotchas มาจาก
> การรันบนเครื่องที่ลง vina ได้

---

## Run (ทางของ agent) — ใช้ driver

```bash
python .claude/skills/run-ysc-sorafenib/driver.py smoke
```

รันครบทั้งห้าขั้นแล้วสรุปเป็นตาราง ใช้เวลาราว **2 นาทีครึ่ง** บนคอนเทนเนอร์เปล่า
ผลที่ควรได้

```
== สรุป ==
  check       ผ่าน
  dock-one    ผ่าน
  analysis    ผ่าน
  figures     ผ่าน
  tests       ผ่าน
```

แยกรันทีละขั้นได้

| คำสั่ง | ทำอะไร | เวลา |
|---|---|---|
| `driver.py check` | รายงานแพ็กเกจ, vina, จำนวนคะแนนใน db | ทันที |
| `driver.py dock-one` | dock ซอราเฟนิบกับ C-RAF จริงหนึ่งงาน พิมพ์คะแนน | ~27 วิ |
| `driver.py analysis` | `rank` → `evaluate` → `uncertainty` → `novelty` → `braf` บนสำเนา | ~30 วิ |
| `driver.py figures` | 14 รูป + dashboard + ถ่ายภาพหน้าจอ | ~8 วิ |
| `driver.py tests` | `pytest -q` ทั้งชุด | ~52 วิ |

ตัวเลือก: `--scratch DIR` · `--vina PATH` · `--exhaustiveness N`

ผลทุกอย่างไปอยู่ใน `/tmp/ysc-scratch/` — รูปที่
`/tmp/ysc-scratch/figures/fig_*.png` ภาพหน้าจอ dashboard ที่
`/tmp/ysc-scratch/figures/dashboard.png`

### เรียกฟังก์ชันภายในตรง ๆ

PR ส่วนใหญ่แตะโมดูลเดียว ไม่ต้องรันทั้งท่อ เรียกตรงได้เลย

```bash
python -I - <<'EOF'
import sys; sys.path.insert(0, '.')
from src.db import load_config
from src.dock import smiles_to_pdbqt
cfg = load_config('config/config.yaml')
print(len(smiles_to_pdbqt('CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1', cfg)))
EOF
# 3354
```

### รันคำสั่ง CLI เดี่ยว ๆ อย่างปลอดภัย

สร้างสำเนาก่อนด้วย `driver.py analysis` แล้ว **ส่งทั้ง `--config` และ `--out`**
ให้ชี้เข้าสำเนา ถ้าลืม `--out` ไฟล์ผลจริงจะถูกเขียนทับ (ดู Gotchas)

```bash
python -m src.cli uncertainty \
  --config /tmp/ysc-scratch/config.yaml \
  --out /tmp/ysc-scratch/data/processed/uncertainty.json \
  --rounds 200
```

ตรวจทุกครั้งหลังรันคำสั่งตรง ๆ ว่าไม่ได้ไปแตะของจริง

```bash
git status --porcelain data/processed db figures    # ต้องว่าง
```

---

## Run (ทางของคน)

```bash
python -m src.cli doctor     # ตรวจสภาพแวดล้อม
python -m src.cli status     # ความคืบหน้าของคิว docking
```

เปิด dashboard ด้วยการดับเบิลคลิก `figures/dashboard.html` ไม่ต้องต่อเน็ต
ไฟล์ขนาด 11 MB ฝังข้อมูลและ plotly ไว้ในตัว

---

## Gotchas

**การแก้ `paths` ใน config ไม่พอที่จะกันไม่ให้เขียนทับผลจริง**

`argparse` ของแต่ละโมดูลตั้งค่า `--out` เป็นสตริง `"data/processed/..."`
ตรง ๆ **ไม่ได้อ่านจาก `config["paths"]["data_processed"]`** เลย

```bash
grep -c 'default="data/processed' src/*.py | awk -F: '{s+=$2} END {print s}'
# 29
```

ตอนเขียน driver รุ่นแรก แก้แค่ config แล้วคิดว่าปลอดภัย ผลคือรันครั้งเดียว
เขียนทับ `ranking.csv` (5,134 บรรทัด), `ranking_summary.json`,
`braf_supplementary.csv` ของจริงไปเรียบร้อย กู้คืนได้เพราะ commit ไว้แล้ว

```bash
git checkout -- data/processed db figures    # ทางกู้คืน
```

ตอนนี้ driver ส่ง `--out` ทุกตัวเข้าสำเนาเอง และตรวจซ้ำด้วย
`git status --porcelain` หลังรันเสร็จ ถ้ามีอะไรเปลี่ยนจะฟ้องว่า "driver รั่ว"
การตรวจนี้เทียบกับสถานะ *ก่อน* รัน จึงไม่ฟ้องผิดเวลาที่ยังแก้ไฟล์ผลค้างอยู่
(จะบอกจำนวนไฟล์ที่ต่างจาก git อยู่ก่อนแล้วให้เห็น)

**`--scratch` ต้องชี้โฟลเดอร์ที่ลบทิ้งได้ เพราะ driver ลบมันจริง**

driver เรียก `shutil.rmtree` บนโฟลเดอร์ที่ `--scratch` ชี้ จึงมีด่านตรวจ
`guard_scratch()` กันสามกรณี คือเส้นทางตื้นกว่าสามชั้น (`/`, `/tmp`),
เส้นทางที่ครอบ repo หรือโฮมไดเรกทอรี และโฟลเดอร์ที่มีของอยู่แล้วแต่ไม่มี
ไฟล์หมาย `.ysc-scratch` ของ driver เอง ทั้งสามกรณีจะหยุดก่อนลบ

**คะแนน docking ทำซ้ำข้ามเครื่องไม่ได้ และส่วนต่างใหญ่กว่าความละเอียดของอันดับมาก**

ซอราเฟนิบกับ `craf_model` seed 42 — ค่าที่ commit ไว้คือ **−10.841**

| สิ่งที่รัน | คะแนนที่ได้ | ห่างจากค่าที่ commit |
|---|---|---|
| rdkit 2026.09.1 · exhaustiveness 8 | −10.716 | 0.125 |
| rdkit 2026.09.3 · exhaustiveness 8 | −9.950 | **0.891** |
| rdkit 2026.09.1 · exhaustiveness 4 | −9.111 | 1.730 |

การขยับ rdkit แค่ระดับ patch เปลี่ยนคะแนนไป **0.89 kcal/mol** เพราะ ETKDGv3
สร้างโครงสร้างตั้งต้นคนละแบบ ขณะที่งานนี้ใช้ความละเอียดของอันดับ
**0.023 kcal/mol** ระหว่างอันดับที่ติดกัน และความสุ่มของ vina เองคือ 0.25

> 🔴 **ห้ามเอาคะแนนที่ dock จากคนละเครื่องหรือคนละเวอร์ชัน rdkit
> มาปนในการจัดอันดับเดียวกัน** นี่คือเหตุผลที่ `doctor` ตรวจเวอร์ชัน
> และทำไม "rdkit เวอร์ชันไม่ตรง" ไม่ใช่เรื่องเล็ก
>
> การตรึง `rdkit==2026.09.1` ยังเหลือส่วนต่าง 0.125 kcal/mol
> ซึ่งน่าจะมาจากไบนารี vina คนละ build (วินโดวส์ vs ลินุกซ์) — ยังไม่ได้พิสูจน์

**`doctor` ต้องรายงานปัญหาสองข้อบนคอนเทนเนอร์เปล่า** คือ rdkit เวอร์ชันไม่ตรง
(ถ้าลงด้วย pip แบบไม่ตรึง) กับไม่พบ vina ที่เส้นทางวินโดวส์ ทั้งสองไม่ได้
ทำให้ขั้นวิเคราะห์พัง

**`--only` ของ `figures` เป็น `nargs="+"`** เขียน `--only a b` ไม่ใช่
`--only a --only b` แบบหลังจะได้แค่รูปสุดท้าย เงียบ ๆ โดยไม่ฟ้อง

**ถ่ายภาพ dashboard ต้องมี `--virtual-time-budget`** ไม่งั้นได้หน้าขาว
เพราะ plotly วาดกราฟหลังโหลดเสร็จ

```bash
google-chrome --headless --no-sandbox --disable-gpu --hide-scrollbars \
  --window-size=1600,1200 --virtual-time-budget=15000 \
  --screenshot=/tmp/dash.png file:///tmp/ysc-scratch/figures/dashboard.html
```

**ตารางสถานะใน `README.md` ล้าสมัย** เขียนว่า `validation-set`, `evaluate`,
`mmp`, `figures`, `dashboard` ยังไม่ได้รัน แต่ผลของทั้งหมด commit ไว้แล้วใน
`data/processed/` เช่นเดียวกับ `VERSION` ที่เขียนว่า 931 เทสต์ ตอนนี้มี **1,115**

**`uncertainty` ใช้ Monte Carlo** ค่า `required_n` ขยับได้ 1–3 สารต่อการรัน
เพิ่ม `--rounds` ถ้าต้องการให้นิ่งขึ้น driver ใช้ 200 เพื่อความเร็ว
ส่วนตัวเลขที่ใช้ในเล่มรันด้วย 1,000

---

## Troubleshooting

| อาการ | สาเหตุและทางแก้ |
|---|---|
| `ModuleNotFoundError: No module named 'gemmi'` ใน `tests/test_dock.py` | meeko 0.8.0 ต้องใช้แต่ไม่ได้ประกาศไว้ → `pip install gemmi` |
| `ModuleNotFoundError: No module named 'psutil'` ตอนรัน `benchmark`/`doctor` | ลงไม่ครบ → `pip install -r requirements.txt` |
| `ModuleNotFoundError: No module named 'plotly'` ตอน `dashboard` | เหมือนข้างบน |
| `doctor` บอก `ไม่พบ vina ที่ C:/tools/vina/vina.exe` | เส้นทางวินโดวส์ใน config → โหลดไบนารีลินุกซ์ (ดูหัวข้อ Prerequisites) แล้วส่ง `--vina` ให้ driver |
| ภาพหน้าจอ dashboard ออกมาขาวเปล่า | ลืม `--virtual-time-budget` |
| chrome พ่น `SODA language component failed with error: 5` | เสียงรบกวนของ chrome ไม่เกี่ยวกับการถ่ายภาพ ดูบรรทัด `N bytes written to file` แทน |
| คะแนน docking ไม่ตรงกับที่ commit ไว้ | เวอร์ชัน rdkit หรือ exhaustiveness ต่างกัน ดูตารางใน Gotchas |
| `figures` ข้ามรูปพร้อมบอกว่าไม่มีข้อมูล | ไฟล์ผลใน `data/processed/` ขาด → รัน `driver.py analysis` ก่อน |
