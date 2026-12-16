# -*- coding: utf-8 -*-
"""
rank.py — อัลกอริทึมจัดอันดับหลายวัตถุประสงค์ (แก่นของโครงงานฝั่งวิทยาการคอมพิวเตอร์)

ปัญหาที่ต้องแก้
---------------------------------------------------------------------------
เราอยากได้โมเลกุลที่ **จับ C-RAF แน่นขึ้น** และ **จับ VEGFR2 อ่อนลง** พร้อมกัน
สองเป้าหมายนี้ไม่ได้ไปทางเดียวกันเสมอ โมเลกุลที่จับ C-RAF แน่นมักจับ VEGFR2 แน่นด้วย
เพราะ kinase สองตัวนี้มีช่องจับคล้ายกัน

จึงไม่มี "คำตอบที่ดีที่สุด" เพียงคำตอบเดียว แต่มีกลุ่มคำตอบที่แลกกันคนละแบบ
ซึ่งเรียกว่า Pareto front

ทำไมต้องแปลงเป็น percentile ก่อน
---------------------------------------------------------------------------
คะแนน docking ของ C-RAF กับ VEGFR2 เอามาลบกันตรง ๆ ไม่ได้ เพราะเป็นคนละโปรตีน
ขนาดช่องจับต่างกัน การกระจายของคะแนนจึงต่างกัน คะแนน -9 ของโปรตีนหนึ่ง
อาจแปลว่า "ดีมาก" ส่วนอีกโปรตีนอาจแปลว่า "ธรรมดา"

การแปลงเป็น percentile เทียบกับชุดสารอ้างอิง **ของแต่ละเป้าหมายแยกกัน**
ทำให้ตัวเลขทั้งสองอยู่บนมาตรเดียวกัน คือ "อยู่อันดับที่เท่าไรเมื่อเทียบกับสารอื่น"
แล้วจึงนำมาเปรียบเทียบกันได้อย่างมีความหมาย

🔴 ข้อจำกัดที่ต้องระบุในรายงาน: วิธีนี้ทำให้เทียบข้ามเป้าหมายได้ในเชิงอันดับ
แต่ RSPI ที่ได้ไม่ใช่อัตราส่วนความแรงทางชีวเคมีจริง เป็นดัชนีเชิงคำนวณที่นิยามขึ้นเอง
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

Point = tuple[float, float]


# ===========================================================================
# ส่วนที่ 1 : การแปลงคะแนนเป็น percentile
# ===========================================================================

def to_percentile(
    score: float,
    reference_scores: Sequence[float],
) -> float:
    """
    แปลงคะแนน docking หนึ่งค่าเป็น percentile เทียบกับชุดสารอ้างอิง

    🔴 ทิศทางสำคัญมาก: คะแนน Vina **ยิ่งติดลบมากยิ่งจับแน่น**
    ดังนั้นคะแนนที่ต่ำกว่า (ติดลบมากกว่า) ต้องได้ percentile ที่ **สูงกว่า**

    ใช้ midrank เมื่อมีคะแนนเท่ากัน
    ------------------------------------------------------------------
    ถ้ามีสารอ้างอิง 3 ตัวได้คะแนนเท่ากันพอดี แล้วเราให้อันดับแรกหรืออันดับท้าย
    ผลจะขึ้นกับว่าข้อมูลถูกเรียงมาอย่างไร ซึ่งไม่ควรมีผลต่อผลทางวิทยาศาสตร์
    midrank (ให้อันดับเฉลี่ยกับทุกตัวที่เท่ากัน) ตัดปัญหานี้ทิ้ง

    สูตร: 100 * (จำนวนที่แย่กว่า + ครึ่งหนึ่งของจำนวนที่เท่ากัน) / จำนวนทั้งหมด
    """
    n = len(reference_scores)
    if n == 0:
        raise ValueError("ชุดสารอ้างอิงว่าง — แปลง percentile ไม่ได้")

    n_worse = 0      # คะแนนสูงกว่า = จับอ่อนกว่า = แย่กว่า
    n_equal = 0
    for r in reference_scores:
        if r > score:
            n_worse += 1
        elif r == score:
            n_equal += 1
    return 100.0 * (n_worse + 0.5 * n_equal) / n


def to_percentiles(
    scores: Sequence[float],
    reference_scores: Sequence[float],
) -> list[float]:
    """
    แปลงหลายคะแนนพร้อมกัน — เร็วกว่าเรียกทีละตัวมากเมื่อข้อมูลเยอะ

    เรียงชุดอ้างอิงครั้งเดียวแล้วใช้ binary search แทนการวนนับทุกครั้ง
    ลดจาก O(n*m) เหลือ O(m log m + n log m)
    สำหรับไลบรารี 4,009 ตัวเทียบชุดอ้างอิง 650 ตัว ต่างกันหลายสิบเท่า
    """
    import bisect

    ref = sorted(reference_scores)
    n = len(ref)
    if n == 0:
        raise ValueError("ชุดสารอ้างอิงว่าง — แปลง percentile ไม่ได้")

    out: list[float] = []
    for s in scores:
        lo = bisect.bisect_left(ref, s)      # จำนวนที่ "ดีกว่า" (ต่ำกว่า)
        hi = bisect.bisect_right(ref, s)     # ขอบบนของกลุ่มที่เท่ากัน
        n_equal = hi - lo
        n_worse = n - hi
        out.append(100.0 * (n_worse + 0.5 * n_equal) / n)
    return out


def rspi(percentile_craf: float, percentile_vegfr2: float) -> float:
    """
    Relative Selectivity Preference Index — ดัชนีที่นิยามขึ้นเองในโครงงานนี้

        RSPI = percentile_CRAF − percentile_VEGFR2

    ค่าสูง = เอนเอียงไปทาง C-RAF มากกว่า VEGFR2 ซึ่งเป็นสิ่งที่เราต้องการ

    🔴 ต้องระบุในรายงานว่านี่เป็นดัชนีเชิงคำนวณ ไม่ใช่อัตราส่วนความแรงจริง
    เพราะ percentile เป็นอันดับ ไม่ใช่ปริมาณที่ลบกันแล้วมีหน่วยทางเคมี
    """
    return percentile_craf - percentile_vegfr2


#: ตัวหารของตัวตัดสินเสมอ ยิ่งใหญ่ ตัวแก้ไขยิ่งเล็ก
#:
#: 🔴 ต้องเล็กกว่าความต่างจริงที่เล็กที่สุดเสมอ
#: ข้อมูลชุดปัจจุบัน 3,323 โมเลกุล มีช่องว่างระหว่างค่า RSPI ที่ไม่เท่ากัน
#: เล็กสุด 0.01 ส่วนตัวแก้ไขใหญ่สุดคือ 100/1,000,000 = 0.0001
#: ห่างกัน 100 เท่า ถ้าคลังโตขึ้นมาก ช่องว่างจะเล็กลง ต้องตรวจซ้ำ
TIE_BREAK_SCALE = 1_000_000.0


def rspi_ordered(percentile_craf: float, percentile_vegfr2: float) -> float:
    """
    ค่าที่ใช้ **เรียงลำดับ** — RSPI บวกตัวตัดสินเสมอขนาดจิ๋ว

        RSPI_ordered = (craf − vegfr2)
                     + (2·[craf ≥ vegfr2] − 1) · max(craf, vegfr2) / 1,000,000

    🔴 ค่านี้ใช้เรียงลำดับเท่านั้น ห้ามนำไปรายงานแทน rspi()
    ------------------------------------------------------------------
    ถ้าเอาไปใส่ในตาราง ตัวเลขจะมีเศษที่อธิบายทางเคมีไม่ได้ คนอ่านจะถามว่า
    17.91 กับ 17.9100179 ต่างกันตรงไหน ทั้งที่ความต่างนั้นไม่มีความหมาย

    ทำไมต้องมี
    ------------------------------------------------------------------
    RSPI = craf − vegfr2 ทำให้ (90, 40) กับ (60, 10) ได้ค่าเท่ากันเป๊ะ
    ทั้งที่ตัวแรกจับ C-RAF แน่นกว่ามาก เมื่อค่าเท่ากันการเรียงจึงไปตกอยู่กับ
    ลำดับที่โมเลกุลบังเอิญถูกใส่เข้ามา ซึ่งไม่ใช่เหตุผลทางเคมีเลย

    ตัวตัดสินเสมอเลือกตัวที่เปอร์เซ็นไทล์สูงกว่าเมื่อ RSPI เท่ากัน
    เป็นเหตุผลเดียวกับที่นักเคมียาเลือกสารที่แรงกว่าเมื่อความจำเพาะเท่ากัน

    🔴 ตัวเลขที่เคยเขียนไว้ตรงนี้ผิด — แก้แล้วเมื่อ 16 ธ.ค. 2026
    ------------------------------------------------------------------
    เดิมเขียนว่ามีโมเลกุล 1,244 จาก 3,323 ตัว (37.4%) ที่ค่าชนกันเป๊ะ และตัวตัดสิน
    เสมอลดเหลือ 7.8% ตรวจซ้ำแล้วพบว่าสองตัวเลขนั้นวัดกันคนละความละเอียด

        นับบน rspi ที่ปัดเหลือ 2 ตำแหน่งใน ranking.csv   1,279 ตัว = 38.5%
        นับบนค่าเต็มที่ฟังก์ชันนี้ใช้เรียงจริง              278 ตัว =  8.4%
        คู่ที่ (craf, vegfr2) เท่ากันทั้งคู่ — ขีดจำกัด     260 ตัว =  7.8%

    37.4% ทำซ้ำได้เฉพาะบนค่าที่ปัดแล้ว ส่วน 7.8% เป็นค่าเต็ม จึงอ่านเป็นคู่
    ก่อน/หลัง ไม่ได้ ค่าก่อนที่ถูกต้องคือ 8.4% **ตัวตัดสินเสมอจึงมีผลได้มากที่สุด
    0.6 จุด ไม่ใช่ 29.6 จุด** ข้อสรุปเชิงคุณภาพยังถูก คือ D แยกคู่ไม่ได้จริงและ
    ตัวตัดสินเสมอช่วยได้ แต่ขนาดของผลที่เคยอ้างใหญ่เกินจริงราว 50 เท่า
    รายละเอียด: data/processed/section_3_2_tie_survey.json

    🔴 ทิศทางของพจน์นี้ไม่สม่ำเสมอ — ใช้ M3 แทนเมื่อบทที่ 3 สรุป
    ------------------------------------------------------------------
    เมื่อ craf < vegfr2 พจน์กลายเป็น −max(craf, vegfr2)/1e6 = −vegfr2/1e6
    และเมื่อ RSPI เท่ากัน สารที่ craf สูงกว่าย่อมมี vegfr2 สูงกว่าด้วย พจน์จึง
    ยิ่งติดลบ ทำให้สารที่ craf สูงกว่าได้อันดับ **แย่ลง** ตรงข้ามกับเจตนาข้างบน

    ในคลัง 3,322 ตัวมีคู่ที่ RSPI เท่ากันแต่ craf ต่างกันเพียง 9 คู่ และ **ทั้ง 9 คู่
    อยู่ในบริเวณ craf < vegfr2 ทั้งหมด** ฟังก์ชันนี้จึงเรียงสวนทางกับเจตนาครบทุกคู่
    ที่มันมีโอกาสตัดสิน ส่วนบริเวณ craf ≥ vegfr2 ที่ทิศทางถูกต้องนั้นไม่มีคู่ที่
    แยกได้เลยสักคู่

    ผลกระทบจำกัดอยู่ที่ 9 คู่ที่อันดับ 500 ลงไป และไม่มีคู่ใดผ่านเกณฑ์คัดกรอง
    รายชื่อที่คัดเลือกจึงไม่เปลี่ยน แต่ต้องบันทึกว่า **ผลรอบที่ 1 ไม่ใช่ M1 บริสุทธิ์**
    เพราะ rank_results.py เรียกฟังก์ชันนี้จัดอันดับ
    วิธีทดแทนคือ M3 ใน src/rank_methods.py::key_m3 ซึ่งใช้คู่ลำดับ (D, C)
    ตรง ๆ จึงมีทิศทางเดียวกันทั้งโดเมนโดยไม่ต้องพึ่งพจน์จิ๋ว

    ทำไมใช้ Iverson bracket ไม่ใช่ sign()
    ------------------------------------------------------------------
    sign() คืน 0 เมื่อ craf เท่ากับ vegfr2 พอดี ตัวตัดสินเสมอจึงหายไป
    ตรงจุดนั้นพอดี ส่วน (2·[craf ≥ vegfr2] − 1) ให้ +1 เสมอ จึงตัดสินได้ครบ
    ข้อมูลชุดปัจจุบันไม่มีกรณีนี้เลย แต่ชุดถัดไปอาจมี
    """
    c = float(percentile_craf)
    v = float(percentile_vegfr2)
    direction = 2 * (c >= v) - 1
    return (c - v) + direction * max(c, v) / TIE_BREAK_SCALE


def passes_constraints(
    percentile_craf: float,
    percentile_vegfr2: float,
    reference_craf: float,
    reference_vegfr2: float,
) -> bool:
    """
    เงื่อนไขคัดกรองตามข้อเสนอโครงงาน

        percentile_CRAF   >= ของซอราเฟนิบ   (จับ C-RAF ไม่แย่กว่าเดิม)
        percentile_VEGFR2 <  ของซอราเฟนิบ   (จับ VEGFR2 อ่อนลงจริง)

    สังเกตว่าเงื่อนไขแรกเป็น >= แต่เงื่อนไขที่สองเป็น < (ไม่ใช่ <=)
    เพราะเราต้องการให้ VEGFR2 **ลดลงจริง** ไม่ใช่เท่าเดิม
    ส่วน C-RAF แค่ไม่แย่ลงก็พอ
    """
    return (percentile_craf >= reference_craf
            and percentile_vegfr2 < reference_vegfr2)


# ===========================================================================
# ส่วนที่ 2 : Pareto front — สองวิธีที่ต้องให้ผลตรงกันเป๊ะ
# ===========================================================================

def _as_maximization(
    points: Sequence[Point],
    minimize_second: bool = True,
) -> list[Point]:
    """
    แปลงให้เป็นปัญหา "ยิ่งมากยิ่งดี" ทั้งสองแกน

    เป้าหมายจริงคือ C-RAF สูง และ VEGFR2 ต่ำ
    การกลับเครื่องหมายแกนที่สองทำให้อัลกอริทึมทั้งหมดคิดแบบเดียวได้
    ลดโอกาสเขียนผิดจากการต้องจำว่าแกนไหนไปทางไหน
    """
    if not minimize_second:
        return [(float(x), float(y)) for x, y in points]
    return [(float(x), -float(y)) for x, y in points]


def dominates(a: Point, b: Point) -> bool:
    """
    a เหนือกว่า b หรือไม่ (ทั้งสองแกนคิดแบบยิ่งมากยิ่งดี)

    นิยามมาตรฐาน: a ต้องไม่แย่กว่า b ในทุกแกน **และ** ดีกว่าอย่างน้อยหนึ่งแกน
    จุดที่เหมือนกันทุกประการจึงไม่เหนือกว่ากัน — ทั้งคู่อยู่บน front ได้
    """
    return (a[0] >= b[0] and a[1] >= b[1]) and (a[0] > b[0] or a[1] > b[1])


def pareto_naive(points: Sequence[Point], minimize_second: bool = True) -> list[int]:
    """
    หา Pareto front แบบตรงไปตรงมา: เทียบทุกคู่ O(n²)

    อ่านง่ายและเชื่อถือได้ ใช้เป็น "ความจริง" ที่เอาไว้ตรวจว่าวิธีเร็วถูกต้องไหม
    แต่ช้าเกินไปเมื่อ n เป็นหลักหมื่น (n=20,000 ต้องเทียบ 400 ล้านคู่)

    คืนดัชนีของจุดที่ไม่มีใครเหนือกว่า เรียงจากน้อยไปมาก
    """
    pts = _as_maximization(points, minimize_second)
    n = len(pts)
    front: list[int] = []
    for i in range(n):
        if not any(dominates(pts[j], pts[i]) for j in range(n) if j != i):
            front.append(i)
    return front


def pareto_sweep(points: Sequence[Point], minimize_second: bool = True) -> list[int]:
    """
    หา Pareto front แบบกวาดครั้งเดียว O(n log n)

    หลักการ
    ------------------------------------------------------------------
    เรียงจุดตามแกนแรกจากมากไปน้อย แล้วกวาดไปทีละจุด
    เมื่อถึงจุดหนึ่ง จุดที่ผ่านมาแล้วทั้งหมดมีแกนแรก "มากกว่าหรือเท่ากับ" จุดนี้
    ดังนั้นจุดนี้จะถูกเหนือกว่าก็ต่อเมื่อมีจุดก่อนหน้าที่แกนที่สองสูงพอ
    เราจึงจำแค่ค่าสูงสุดของแกนที่สองที่เคยเจอ ไม่ต้องเทียบทุกคู่

    การจัดการค่าที่เท่ากัน (จุดที่พลาดกันบ่อยที่สุด)
    ------------------------------------------------------------------
    จุดที่มีแกนแรกเท่ากันต้องคิดเป็นกลุ่มเดียวกัน ไม่ใช่ไล่ทีละจุด
    เพราะจุดที่แกนแรกเท่ากันไม่ได้เหนือกว่ากันด้วยแกนแรก
    ภายในกลุ่ม จุดที่รอดคือจุดที่แกนที่สองสูงสุดของกลุ่ม (เท่ากันหลายจุดก็รอดหมด)
    และต้องสูงกว่าค่าสูงสุดจากกลุ่มก่อนหน้าด้วย

    ถ้าเขียนแบบไล่ทีละจุดโดยไม่แยกกลุ่ม จุดที่ซ้ำกันเป๊ะจะหายไปหนึ่งตัว
    ซึ่งเป็นบั๊กที่หายากมากเพราะเกิดเฉพาะเมื่อมีค่าซ้ำ
    """
    pts = _as_maximization(points, minimize_second)
    order = sorted(range(len(pts)), key=lambda i: (-pts[i][0], -pts[i][1]))

    front: list[int] = []
    best_y_before = -math.inf          # แกนที่สองสูงสุดจากกลุ่มที่แกนแรกมากกว่า
    i = 0
    while i < len(order):
        # รวบจุดที่แกนแรกเท่ากันเป็นกลุ่มเดียว
        j = i
        x = pts[order[i]][0]
        while j < len(order) and pts[order[j]][0] == x:
            j += 1
        group = order[i:j]
        group_best_y = max(pts[k][1] for k in group)

        for k in group:
            if pts[k][1] == group_best_y and pts[k][1] > best_y_before:
                front.append(k)

        best_y_before = max(best_y_before, group_best_y)
        i = j

    return sorted(front)


def non_dominated_sort(
    points: Sequence[Point], minimize_second: bool = True
) -> list[list[int]]:
    """
    แบ่งจุดทั้งหมดเป็นชั้น ๆ ตามแนวคิด NSGA-II

    ชั้นที่ 1 = Pareto front
    ชั้นที่ 2 = front ที่ได้หลังเอาชั้นที่ 1 ออก
    ...ไปเรื่อย ๆ จนหมด

    ใช้เมื่อจำนวนโมเลกุลบน front ชั้นแรกไม่พอกับ K ที่ต้องการ
    ก็ไล่เอาจากชั้นถัดไปตามลำดับ
    """
    remaining = list(range(len(points)))
    fronts: list[list[int]] = []
    while remaining:
        sub = [points[i] for i in remaining]
        local = pareto_sweep(sub, minimize_second)
        front = sorted(remaining[i] for i in local)
        if not front:                                  # pragma: no cover
            break
        fronts.append(front)
        chosen = set(front)
        remaining = [i for i in remaining if i not in chosen]
    return fronts


def crowding_distance(
    points: Sequence[Point], indices: Sequence[int], minimize_second: bool = True
) -> dict[int, float]:
    """
    ระยะห่างของเพื่อนบ้านบน front (crowding distance ของ NSGA-II)

    ใช้เลือกว่าเมื่อจุดอยู่ชั้นเดียวกัน ควรเอาตัวไหนก่อน
    ตอบ: เอาตัวที่ "อยู่โดดเดี่ยว" ก่อน เพื่อให้ชุดที่เลือกกระจายทั่ว front
    ไม่กระจุกอยู่มุมเดียว

    จุดที่อยู่ปลายสุดของแต่ละแกนได้ค่าอนันต์ เพราะเป็นตัวแทนของสุดขอบ
    ที่ไม่ควรถูกตัดทิ้ง
    """
    pts = _as_maximization(points, minimize_second)
    idx = list(indices)
    dist = {i: 0.0 for i in idx}
    if len(idx) <= 2:
        return {i: math.inf for i in idx}

    for axis in (0, 1):
        ordered = sorted(idx, key=lambda i: pts[i][axis])
        lo = pts[ordered[0]][axis]
        hi = pts[ordered[-1]][axis]
        dist[ordered[0]] = math.inf
        dist[ordered[-1]] = math.inf
        if hi == lo:
            continue
        for rank in range(1, len(ordered) - 1):
            i = ordered[rank]
            if math.isinf(dist[i]):
                continue
            span = pts[ordered[rank + 1]][axis] - pts[ordered[rank - 1]][axis]
            dist[i] += span / (hi - lo)
    return dist


# ===========================================================================
# ส่วนที่ 3 : ตัวชี้วัดคุณภาพของ front
# ===========================================================================

def hypervolume(
    points: Sequence[Point],
    reference: Point,
    minimize_second: bool = True,
) -> float:
    """
    พื้นที่ที่ Pareto front ครอบคลุมเมื่อเทียบกับจุดอ้างอิง

    ทำไมใช้ hypervolume เป็นตัววัดหลัก ไม่ใช่ recall@K
    ------------------------------------------------------------------
    recall@K ตอบว่า "เจอโมเลกุลดีกี่ตัวใน K อันดับแรก" ซึ่งต้องนิยามก่อนว่า
    "ดี" แปลว่าอะไร ซึ่งเป็นการยุบสองเป้าหมายเหลือเกณฑ์เดียวอีกที

    hypervolume วัดตรง ๆ ว่า front ครอบคลุมพื้นที่ที่ดีกว่าจุดอ้างอิงเท่าไร
    โดยไม่ต้องยุบสองเป้าหมายเข้าหากัน จึงตรงกับปัญหาที่เราแก้จริง

    เมื่อใช้ซอราเฟนิบเป็นจุดอ้างอิง ค่า hypervolume มีความหมายตรงตัวว่า
    "พื้นที่ของคำตอบที่ดีกว่าซอราเฟนิบทั้งสองด้าน"

    วิธีคำนวณสำหรับสองมิติ: เรียงตามแกนแรกจากมากไปน้อย แล้วบวกพื้นที่
    สี่เหลี่ยมทีละแถบโดยไม่ให้ซ้อนทับกัน
    """
    pts = _as_maximization(points, minimize_second)
    ref = _as_maximization([reference], minimize_second)[0]

    # เก็บเฉพาะจุดที่ดีกว่าจุดอ้างอิงทั้งสองแกน
    useful = [p for p in pts if p[0] > ref[0] and p[1] > ref[1]]
    if not useful:
        return 0.0

    useful.sort(key=lambda p: (-p[0], -p[1]))
    area = 0.0
    prev_y = ref[1]
    for x, y in useful:
        if y > prev_y:
            area += (x - ref[0]) * (y - prev_y)
            prev_y = y
    return area


def spacing(points: Sequence[Point], indices: Sequence[int],
            minimize_second: bool = True) -> float:
    """
    ความสม่ำเสมอของการกระจายตัวบน front (ค่าน้อย = กระจายสม่ำเสมอกว่า)

    วัดจากส่วนเบี่ยงเบนมาตรฐานของระยะไปยังเพื่อนบ้านที่ใกล้ที่สุด
    front ที่ดีไม่ใช่แค่ครอบคลุมพื้นที่มาก แต่ควรมีตัวเลือกกระจายทั่ว
    ไม่ใช่กระจุกอยู่สองสามจุด
    """
    pts = _as_maximization(points, minimize_second)
    sel = [pts[i] for i in indices]
    if len(sel) < 2:
        return 0.0

    nearest = []
    for i, p in enumerate(sel):
        best = min(abs(p[0] - q[0]) + abs(p[1] - q[1])
                   for j, q in enumerate(sel) if j != i)
        nearest.append(best)
    mean = sum(nearest) / len(nearest)
    var = sum((d - mean) ** 2 for d in nearest) / len(nearest)
    return math.sqrt(var)


# ===========================================================================
# ส่วนที่ 4 : การจัดอันดับแบบครบวงจร
# ===========================================================================

@dataclass
class RankedMolecule:
    """โมเลกุลหนึ่งตัวพร้อมค่าที่คำนวณได้ทั้งหมด"""
    index: int
    percentile_craf: float
    percentile_vegfr2: float
    rspi: float
    passes: bool
    front_rank: int = 0          # 1 = Pareto front ชั้นแรก, 0 = ไม่ได้จัด
    crowding: float = 0.0

    def as_point(self) -> Point:
        return (self.percentile_craf, self.percentile_vegfr2)


def rank_molecules(
    percentiles_craf: Sequence[float],
    percentiles_vegfr2: Sequence[float],
    reference_craf: float,
    reference_vegfr2: float,
    apply_constraints: bool = True,
) -> list[RankedMolecule]:
    """
    จัดอันดับครบวงจร: คำนวณ RSPI -> ตรวจเงื่อนไข -> จัดชั้น Pareto -> crowding

    apply_constraints=False ใช้เมื่อต้องการจัดอันดับจากกลุ่มทั้งหมด
    ซึ่งจำเป็นตอนเทียบกับวิธีพื้นฐาน (ทุกวิธีต้องเลือกจากกลุ่มเดียวกัน)
    """
    if len(percentiles_craf) != len(percentiles_vegfr2):
        raise ValueError("จำนวน percentile ของสองเป้าหมายไม่เท่ากัน")

    molecules = [
        RankedMolecule(
            index=i,
            percentile_craf=float(c),
            percentile_vegfr2=float(v),
            rspi=rspi(float(c), float(v)),
            passes=passes_constraints(float(c), float(v),
                                      reference_craf, reference_vegfr2),
        )
        for i, (c, v) in enumerate(zip(percentiles_craf, percentiles_vegfr2))
    ]

    pool = [m for m in molecules if m.passes] if apply_constraints else list(molecules)
    if not pool:
        return molecules

    points = [m.as_point() for m in pool]
    for rank, front in enumerate(non_dominated_sort(points), start=1):
        dist = crowding_distance(points, front)
        for local_i in front:
            pool[local_i].front_rank = rank
            pool[local_i].crowding = dist[local_i]
    return molecules


def select_top_k(molecules: Sequence[RankedMolecule], k: int) -> list[int]:
    """
    เลือก K ตัวแรกตามกลไก NSGA-II

    ไล่จาก front ชั้นที่ 1 ก่อน ถ้าชั้นนั้นมีไม่ถึง K ก็เอาชั้นถัดไปต่อ
    ภายในชั้นเดียวกันเรียงตาม crowding distance จากมากไปน้อย
    เพื่อให้ได้ชุดที่กระจายทั่ว front ไม่กระจุกอยู่มุมเดียว

    คืนดัชนีของโมเลกุล (อ้างอิง index ในรายการต้นฉบับ)
    """
    ranked = [m for m in molecules if m.front_rank > 0]
    # 🔴 เรียงด้วย rspi_ordered ไม่ใช่ rspi ดิบ
    # ถ้าใช้ rspi ดิบ ตัวที่ค่าชนกันเป๊ะจะเรียงตามลำดับที่บังเอิญใส่เข้ามา
    ranked.sort(key=lambda m: (
        m.front_rank, -m.crowding,
        -rspi_ordered(m.percentile_craf, m.percentile_vegfr2)))
    return [m.index for m in ranked[:k]]


# ===========================================================================
# ส่วนที่ 5 : วัดเวลาจริงของสองเวอร์ชัน (ข้อมูลสำหรับกราฟ complexity)
# ===========================================================================

def make_points(n: int, distribution: str, seed: int = 42) -> list[Point]:
    """
    สร้างข้อมูลทดสอบสองแบบที่ให้ภาพต่างกันมาก

    "random"     จุดกระจายสุ่ม -> จุดส่วนใหญ่ถูกเหนือกว่า front เล็ก
                 เป็นกรณีที่ใกล้เคียงข้อมูลจริงของเรา

    "worst_case" ทุกจุดอยู่บน front — ไม่มีจุดไหนเหนือกว่าจุดไหนเลย
                 วิธี naive จึงต้องเทียบครบทุกคู่จริง ๆ O(n²) แสดงตัวเต็มที่

                 สร้างเป็น (i, i) เพราะเป้าหมายคือ C-RAF สูง + VEGFR2 ต่ำ
                 จุดที่ C-RAF สูงกว่าจึงต้อง VEGFR2 สูงกว่า (แย่กว่า) ด้วย
                 จึงจะแลกกันจริงและไม่มีใครเหนือกว่าใคร

    ต้องวัดทั้งสองแบบเพราะรายงานแค่แบบเดียวจะทำให้เข้าใจผิด
    """
    import random as _random
    rng = _random.Random(seed)
    if distribution == "worst_case":
        return [(float(i), float(i)) for i in range(n)]
    return [(rng.uniform(0, 100), rng.uniform(0, 100)) for _ in range(n)]


def complexity_benchmark(
    sizes: Sequence[int] = (100, 500, 1000, 5000, 20000),
    seed: int = 42,
    include_naive_above: int = 5000,
    distribution: str = "random",
) -> list[dict[str, Any]]:
    """
    วัดเวลาจริงของ pareto_naive เทียบ pareto_sweep ที่ขนาดข้อมูลต่าง ๆ

    ทำไมต้องวัดจริง ไม่ใช่อ้าง O() เฉย ๆ
    ------------------------------------------------------------------
    สัญลักษณ์ O() บอกแค่แนวโน้มเมื่อข้อมูลใหญ่มาก ไม่ได้บอกว่าที่ขนาดจริง
    ของเราเร็วกว่ากี่เท่า ตัวเลขที่วัดได้จริงเป็นหลักฐานที่หนักแน่นกว่ามาก
    และเป็นกราฟที่กรรมการสาย CS อยากเห็น

    ข้าม naive เมื่อข้อมูลใหญ่เกิน include_naive_above เพราะ O(n²) ที่ n=20,000
    ต้องเทียบ 400 ล้านคู่ ใช้เวลาหลายนาทีโดยไม่ได้ข้อมูลเพิ่ม
    """
    import random as _random
    import time as _time

    rows: list[dict[str, Any]] = []

    for n in sizes:
        pts = make_points(n, distribution, seed)

        t0 = _time.perf_counter()
        fast = pareto_sweep(pts)
        t_sweep = _time.perf_counter() - t0

        t_naive: float | None = None
        if n <= include_naive_above:
            t0 = _time.perf_counter()
            slow = pareto_naive(pts)
            t_naive = _time.perf_counter() - t0
            if slow != fast:                           # pragma: no cover
                raise AssertionError(
                    "สองวิธีให้ผลต่างกันที่ n={} — มีบั๊ก".format(n))

        rows.append({
            "n": n,
            "distribution": distribution,
            "sweep_seconds": t_sweep,
            "naive_seconds": t_naive,
            "speedup": (t_naive / t_sweep) if t_naive and t_sweep else None,
            "front_size": len(fast),
        })
    return rows


def format_complexity_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """ตารางผลการวัดที่อ่านง่าย"""
    lines = [
        "{:>8}{:>14}{:>14}{:>12}{:>12}".format(
            "n", "sweep (วิ)", "naive (วิ)", "เร็วกว่า", "ขนาด front"),
        "-" * 62,
    ]
    for r in rows:
        naive = "{:.4f}".format(r["naive_seconds"]) if r["naive_seconds"] else "ข้าม"
        speed = "{:.1f} เท่า".format(r["speedup"]) if r["speedup"] else "-"
        lines.append("{:>8,}{:>14.4f}{:>14}{:>12}{:>12,}".format(
            r["n"], r["sweep_seconds"], naive, speed, r["front_size"]))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    import json
    from pathlib import Path

    ap = argparse.ArgumentParser(
        description="วัดเวลาจริงของ Pareto front สองเวอร์ชัน")
    ap.add_argument("--sizes", type=int, nargs="*",
                    default=[100, 500, 1000, 5000, 20000])
    ap.add_argument("--out", default="data/processed/complexity.json")
    ap.add_argument("--distribution", choices=["random", "worst_case", "both"],
                    default="both")
    args = ap.parse_args(argv)

    print("=" * 62)
    print("วัดเวลาจริง: Pareto front แบบเทียบทุกคู่ เทียบ แบบกวาดครั้งเดียว")
    print("=" * 62)
    print("(ตรวจด้วยว่าสองวิธีให้ผลตรงกันทุกขนาด)\n")

    dists = (["random", "worst_case"] if args.distribution == "both"
             else [args.distribution])
    rows: list[dict[str, Any]] = []
    for dist in dists:
        label = ("ข้อมูลสุ่ม (ใกล้เคียงของจริง)" if dist == "random"
                 else "กรณีแย่ที่สุด (ทุกจุดอยู่บน front)")
        print("\n### {}".format(label))
        part = complexity_benchmark(tuple(args.sizes), distribution=dist)
        print(format_complexity_table(part))
        rows += part

    print()
    print("หมายเหตุสำคัญสำหรับรายงาน:")
    print("  วิธี naive ออกจากลูปทันทีที่เจอจุดที่เหนือกว่า บนข้อมูลสุ่มจุดส่วนใหญ่")
    print("  จึงถูกตัดออกเร็ว ทำให้ช้ากว่าแค่ไม่กี่เท่า ไม่ใช่ n เท่าตามที่ O(n²) บอก")
    print("  แต่ในกรณีแย่ที่สุดที่ไม่มีจุดไหนเหนือกว่าใคร naive ต้องเทียบครบทุกคู่จริง")
    print("  ความต่างจึงโผล่เต็มที่ -> ต้องรายงานทั้งสองกรณี ไม่ใช่เลือกเฉพาะที่ดูดี")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nบันทึกผล -> {}".format(out))
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    import sys
    sys.exit(main())
