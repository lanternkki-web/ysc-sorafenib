# YSC 2027 — การจัดอันดับอนุพันธ์ซอราเฟนิบแบบหลายวัตถุประสงค์

รหัสโครงงาน **29YCSN00571T** · สาขาวิทยาการคอมพิวเตอร์
(ชีววิทยาเชิงคำนวณและชีวสารสนเทศ)

Design and Development of a Multi-Objective Ranking Method for Sorafenib
Derivatives against C-RAF and VEGFR2 through Scaffold-Based Molecular Generation

---

## สถานะการพัฒนา

| ข้อ | โมดูล | สถานะ |
|-----|-------|--------|
| 0 | โครงสร้างโปรเจกต์ + `config.yaml` | ✅ เสร็จ |
| 1 | `src/db.py` — คิวงาน + cache + provenance | ✅ เสร็จ |
| 2 | `standardize` / `filters` / `funnel` | ✅ เสร็จ |
| 2 | `generate` (CReM + import CSV เดิม) | ⬜ รอดูโค้ดเดิม |
| 3 | `select` — MaxMinPicker | ⬜ |
| 4 | `etl_chembl` | ⬜ |
| 5 | `dock` / `worker` | ⬜ |
| 6 | `surrogate` — ML regression | ⬜ |
| 7 | `cascade` + active learning | ⬜ |
| 8 | `rank` — percentile / RSPI / Pareto | ⬜ |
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

ผลลัพธ์ที่ถูกต้องคือ `83 passed`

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

แล้วรวมผลทีหลังด้วย `src/merge.py` (ใช้ `cache_key` เป็นคีย์รวม จึงไม่ชนกัน)
