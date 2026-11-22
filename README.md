#การจัดอันดับอนุพันธ์ซอราเฟนิบแบบหลายวัตถุประสงค์

Design and Development of a Multi-Objective Ranking Method for Sorafenib
Derivatives against C-RAF and VEGFR2 through Scaffold-Based Molecular Generation

---

## สถานะการพัฒนา

| ข้อ | โมดูล | สถานะ |
|-----|-------|--------|
| 0 | โครงสร้างโปรเจกต์ + `config.yaml` + `src/cli.py` | ✅ เสร็จ |
| 1 | `src/db.py` — คิวงาน + cache + provenance | ✅ เสร็จ |
| 2 | `standardize` / `filters` / `funnel` | ✅ เสร็จ |
| 2 | `generate` (CReM + import CSV เดิม) | ✅ เสร็จ |
| 3 | `select` — MaxMinPicker | ✅ เสร็จ |
| 4 | `etl_chembl` | ✅ เสร็จ |
| 5 | `dock` / `worker` / `benchmark` | ✅ เสร็จ |
| 6 | `surrogate` — RF + ความไม่แน่นอน + delta แบบ conformal | ✅ เสร็จ |
| 7 | `cascade` + active learning — เทียบ 5 กลยุทธ์ | ✅ เสร็จ |
| 8 | `rank` — percentile / RSPI / Pareto | ✅ เสร็จ |
| 9 | `baselines` | ⬜ |
| 10 | `evaluate` | ⬜ |
| 11 | `mmp` | ⬜ |
| 12 | `figures` | ⬜ |
| 13 | `dashboard` | ⬜ |

---

## การติดตั้ง (Windows + Miniforge)

เปิด **Miniforge Prompt** (ไม่ใช่ PowerShell) แล้วรันทีละบรรทัด

```
conda activate ysc
cd C:\YSC-sorafenib
pip install pyyaml psutil pytest
conda install -c conda-forge rdkit=2026.09.1
pip install crem dimorphite-dl
```

## การรันเทสต์

```
cd C:\YSC-sorafenib
python -m pytest -v
```

ผลลัพธ์ที่ถูกต้องคือ `407 passed`

---

## หลักการออกแบบ

1. **พารามิเตอร์ทุกตัวอยู่ใน `config/config.yaml`** ห้ามฮาร์ดโค้ดตัวเลขในโค้ด
2. **ทุกผลลัพธ์ย้อนกลับไปหา `run_id` ได้** ว่ามาจากการรันครั้งไหน โค้ดคอมมิตไหน
   พารามิเตอร์อะไร เวอร์ชันแพ็กเกจอะไร
3. **งานที่ใช้เวลานานต้องรันต่อได้หลังเครื่องดับ** โดยไม่สูญเสียงานที่ทำไปแล้ว
4. **การจัดอันดับและสถิติทั้งหมดใช้คะแนน docking จริงเท่านั้น**
   surrogate model เป็นตัวกรองก่อนหน้า ห้ามนำค่าทำนายไปคิด RSPI

## ⚠️ การใช้งานสองเครื่อง

**ห้าม**วางไฟล์ SQLite ไฟล์เดียวบน OneDrive / Google Drive / network share
แล้วให้สองเครื่องเขียนพร้อมกัน — ไฟล์จะพัง

**ให้ทำแบบนี้แทน** แต่ละเครื่องมีฐานข้อมูลของตัวเอง แบ่งงานกันด้วย shard

```
python -m src.cli dock --shard 0 --of 2
```

```
python -m src.cli dock --shard 1 --of 2
```

ก่อนเริ่ม ต้อง**สร้างคิวงานครั้งเดียวบนเครื่องเดียว** แล้วคัดลอกไฟล์ฐานข้อมูล
ไปอีกเครื่อง เพราะการแบ่ง shard ใช้ `jobs.id % of` ถ้าต่างคนต่าง `enqueue`
จนเลข id เหลื่อมกัน งานบางชิ้นจะไม่มีเครื่องไหนทำเลยโดยไม่มีสัญญาณเตือน

> 🔴 คัดลอกไฟล์ตอนเริ่มครั้งเดียวเท่านั้น **ห้าม**วางไฟล์เดียวไว้บน OneDrive
> หรือ Google Drive แล้วให้สองเครื่องเขียนพร้อมกัน — SQLite ใช้กลไกล็อกไฟล์
> ที่ข้ามเครือข่ายแล้วไม่น่าเชื่อถือ ฐานข้อมูลจะเสียหาย

จบงานแล้วคัดลอกไฟล์ของอีกเครื่องมารวมกันด้วย `src/merge_db.py`

```
python -m src.cli merge-db --inputs db/machine_a.sqlite db/machine_b.sqlite --out db/merged.sqlite
```

รวมด้วย `cache_key` ซึ่งคำนวณจากเนื้อหาของงาน จึงไม่ชนกันข้ามเครื่อง
และก่อนรวมจะตรวจให้สามอย่าง: คิวงานของสองเครื่องเป็นคิวเดียวกันจริง,
ทุกเครื่องใช้ `config` ชุดเดียวกัน, และงานที่ทำซ้ำกันได้คะแนนตรงกัน
ถ้าข้อใดไม่ผ่านจะ**ไม่เขียนไฟล์ผลลัพธ์** เพราะไฟล์ที่รวมผิดดูใช้งานได้ตามปกติ
จนกว่าจะมีคนสังเกตเห็นเอง ซึ่งอาจเป็นตอนนำเสนอ

> `src/merge_results.py` (คำสั่ง `merge`) เป็นคนละตัวกัน — ตัวนั้นรวมไฟล์
> `results.csv` ของ `legacy/dock_runner.py` ซึ่งเป็นสคริปต์รุ่นเก่า
> ผลจาก `dock --shard` เก็บในฐานข้อมูล ต้องใช้ `merge-db` เท่านั้น
