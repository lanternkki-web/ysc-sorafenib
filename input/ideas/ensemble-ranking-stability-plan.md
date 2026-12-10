---
title: "Ensemble ranking-stability ฝั่ง VEGFR2 — แผนการทดลอง"
type: plan
created: 2026-12-10
updated: 2026-12-10
status: pre-registered
author: mixed
design: "[[ensemble-ranking-stability-design]]"
---

# Ensemble ranking-stability ฝั่ง VEGFR2 — แผนการทดลอง

> **สำหรับผู้ทำงานอัตโนมัติ:** ใช้ `research-superpowers:executing-research-plan`
> รันแผนนี้ทีละ task (checkbox syntax สำหรับ TodoWrite)

**คำถามวิจัย:** อันดับฝั่ง VEGFR2 ของอนุพันธ์ซอราเฟนิบไวต่อการเลือก
โครงสร้างผลึก (4ASD vs 3WZD) แค่ไหน และ ECR ensemble ทำตัวเป็นตัวกลาง
ที่ทับกับทั้งสองโครงสร้างได้หรือไม่

**Hypothesis (pre-register, แช่แข็งหลังเซ็น):**
การเลือกโครงสร้าง VEGFR2 เปลี่ยนชุด top-20 ของอนุพันธ์อย่างมีนัย —
Kuncheva index @20 ระหว่าง `vegfr2_4asd` กับ `vegfr2_3wzd` มีช่วงความเชื่อมั่น
bootstrap 95% ที่ **ขอบบนต่ำกว่า 0.60** (เห็นพ้องน้อยกว่าครึ่งทางระหว่าง
"บังเอิญ" กับ "เหมือนกันเป๊ะ")

**Falsification Criteria (เกณฑ์ปฏิเสธ):**
ถ้า**ขอบล่าง**ของช่วงความเชื่อมั่น Kuncheva@20 ≥ 0.60 → ปฏิเสธ H:
สองโครงสร้างสอดคล้องกันสูง การเลือกโครงสร้างแทบไม่สำคัญ และ ensemble
ไม่จำเป็น (รายงานผลนี้ตามตรง ถือว่าเป็นผลที่มีความหมาย)

**Stop Criterion:** ข้อมูลครบแล้ว — อนุพันธ์ 3,321 ตัวมีคะแนนทั้งสอง
โครงสร้าง ไม่ต้องเก็บเพิ่ม การวิเคราะห์จบในรอบเดียว (bootstrap 10,000 รอบ)

**Method:** คำนวณ Spearman / RBO / Kuncheva@{20,50,100} ของทุกคู่ใน
{4ASD, 3WZD, ECR, mean-percentile, MIN} พร้อม bootstrap CI (สุ่มทั้งโมเลกุล)
นิยามชุดเลือกทนทาน = top-K ที่ทับกันทั้งสองโครงสร้าง ใช้
`src/consistency.py` + `src/evaluate.py` ที่มีอยู่แล้ว เพิ่มเฉพาะ ECR

**Output target:** book-chapter (หัวข้อใน `docs/ผลและอภิปราย.md`)
**Language:** th

---

## ตัวชี้วัดรอง (รายงานเสมอ ไม่ใช่เกณฑ์ตัดสิน)

- Spearman ρ ของอันดับเต็มระหว่าง 4ASD กับ 3WZD (correlation พื้นฐาน
  กันตีความว่าความสอดคล้องสูงคือผลของ ensemble)
- RBO(4ASD, 3WZD) และ Kuncheva@{50,100}
- สำหรับ ECR: min(Kuncheva@20(ECR,4ASD), Kuncheva@20(ECR,3WZD)) เทียบกับ
  Kuncheva@20(4ASD,3WZD) — วัดพฤติกรรม hedge (exploratory ไม่ frozen)

## Data Sources

- ฐานข้อมูล: `db/ysc.sqlite` — คะแนน docking ของ `vegfr2_4asd` และ
  `vegfr2_3wzd` *on disk, พร้อมใช้* (ไม่ต้อง dock เพิ่ม)
- อนุพันธ์เป้าหมาย: `molecules.source = legacy_import` (3,321 ตัว มีคะแนน
  ครบทั้งสองโครงสร้าง — ตรวจแล้ว)

## Tasks

### Task 1: เขียนฟังก์ชัน ECR + ensemble ranking พร้อมเทสต์ (TDD)
**Files:** `src/ensemble_stability.py`, `tests/test_ensemble_stability.py`

- [ ] เขียนเทสต์ก่อน: `exponential_consensus_ranking(rank_lists)` — คืนคะแนน
      ECR ต่อโมเลกุล, ตรวจว่าอันดับที่ดีทั้งสองโครงสร้างได้คะแนนดีกว่า
- [ ] เขียนเทสต์: `ensemble_scores(scores_by_receptor)` คืน {ecr, mean_pct, min_score}
- [ ] เขียนฟังก์ชันให้ผ่านเทสต์ (ECR = ผลรวม exp(-rank/ (k_frac*N)) ตามสูตร
      Palacio-Rodríguez 2019; mean = ค่าเฉลี่ย percentile; min = คะแนนต่ำสุด)
- [ ] ยืนยัน fail-when-broken: ทำให้ ECR มองข้ามโครงสร้างหนึ่ง → เทสต์ตก

### Task 2: เขียนตัวเทียบความสอดคล้อง + ชุดทนทาน พร้อมเทสต์
**Files:** `src/ensemble_stability.py`, `tests/test_ensemble_stability.py`

- [ ] เขียนเทสต์: `agreement_matrix(rankings, ks, bootstrap_rounds, seed)` คืน
      Spearman/RBO/Kuncheva@K ทุกคู่ พร้อม Interval (ใช้ `evaluate.bootstrap_ci`,
      `consistency` Kuncheva/RBO ที่มีอยู่)
- [ ] เขียนเทสต์: `robust_top_k(ranking_a, ranking_b, k)` คืน intersection
      ของ top-K สองโครงสร้าง (โหลดแบริ่ง: อันดับกลับด้าน → ชุดทนทานเล็กลง)
- [ ] เขียนฟังก์ชันให้ผ่าน

### Task 3: เขียน loader + main + ลงทะเบียน CLI
**Files:** `src/ensemble_stability.py`, `src/cli.py`

- [ ] `load_vegfr2_rankings(db)` ดึงคะแนนอนุพันธ์สองโครงสร้าง (คู่ขนานกับ
      `load_scored_structures` ใน cascade.py)
- [ ] `main(argv)` + `format_report(...)` พิมพ์เมทริกซ์ + ชุดทนทาน + เขียน
      `data/processed/ensemble_stability.json`
- [ ] ลงทะเบียนคำสั่ง `ensemble-stability` ใน `src/cli.py` (ตาราง + dispatch)

### Task 4: รันบนข้อมูลจริง
**Files:** `data/processed/ensemble_stability.json`

- [ ] รัน `python -m src.cli ensemble-stability` บน 3,321 อนุพันธ์
- [ ] ตรวจว่าได้ Kuncheva@20(4ASD,3WZD) พร้อม CI และ ECR agreement
- [ ] บันทึก JSON

### Task 5: เขียนหัวข้อผลในเล่ม พร้อมตัวเลขจริง
**Files:** `docs/ผลและอภิปราย.md`

- [ ] เพิ่มหัวข้อ "ความไวของอันดับ VEGFR2 ต่อการเลือกโครงสร้าง" ใต้ 4.7 หรือ
      ใกล้ ensemble (ความยาวเป้าหมาย ~400–600 คำ เป็นพื้น ไม่ใช่เพดาน)
- [ ] ใส่ตารางเมทริกซ์ + ชุดทนทาน + ผลทดสอบ H (รับ/ปฏิเสธ) ด้วยตัวเลขจริง
- [ ] เพิ่มรูป 1 รูป (scatter percentile 4ASD-vs-3WZD เน้นชุดทนทาน หรือ
      heatmap เมทริกซ์ความสอดคล้อง) ผ่าน `src/figures.py` → `figures/fig_*.png`
- [ ] เขียนข้อจำกัด 2 โครงสร้าง (ห้ามเคลมว่า ensemble เสถียรกว่า) ให้ชัด

## Verification

โครงงานย่อยนี้เสร็จเมื่อ:
- [ ] `pytest tests/test_ensemble_stability.py` ผ่านหมด (รวมโหลดแบริ่งอย่างน้อย 2)
- [ ] `python -m src.cli ensemble-stability` รันจบ เขียน
      `data/processed/ensemble_stability.json`
- [ ] หัวข้อใน `docs/ผลและอภิปราย.md` มีตัวเลขจริง และระบุชัดว่า **รับหรือ
      ปฏิเสธ H** ตาม Falsification Criteria
- [ ] เอกสารระบุข้อจำกัด 2 โครงสร้าง ไม่มีประโยคเคลมว่า ensemble เสถียรกว่า
- [ ] ชุดทดสอบทั้ง repo ยังผ่าน (`pytest -q`)

## Deviations Log

ถ้าขอบเขต/วิธี/ข้อมูลเปลี่ยนหลัง pre-register ให้บันทึกใน
`knowledge/_meta/log.md` (สร้างถ้ายังไม่มี) อ้าง slug `ensemble-ranking-stability`
