# -*- coding: utf-8 -*-
"""
สามวิธีจัดอันดับตาม FixSORA_RSPI_Chapter3.pdf (16 ธ.ค. 2026) และตัวชี้วัดหน้า 6

    M1  Original RSPI       D = C − V
    M2  Weighted RSPI       S = αC − (1 − α)V, α = 0.60
    M3  Lexicographic RSPI  R = (D, C) เรียง D ก่อน ใช้ C ตัดสินเฉพาะเมื่อ D เท่ากัน

ทุกวิธีเรียงจากมากไปน้อย ถ้าเกณฑ์ของวิธีนั้นเท่ากันหมดจึงเรียง InChIKey ตามตัวอักษร
เพื่อให้ได้รายชื่อซ้ำได้ (เอกสารหน้า 3)

🔴 ทำไมต้องคิดด้วย Fraction ไม่ใช่ float
----------------------------------------------------------------------
เอกสารหน้า 2 สั่งว่า "ใช้ค่าก่อนปัดเศษในการจัดอันดับ" ซึ่งบังคับให้การเทียบเท่ากัน
ต้องเป๊ะจริง ถ้าใช้ float ค่า 0.6×90 − 0.4×80 จะได้ 22.000000000000004 ไม่ใช่ 22
กรณีทดสอบหน้า 4 ที่คาดว่า M2 ของสาร A เท่ากับ 22 พอดีจะไม่ผ่าน และที่แย่กว่านั้นคือ
คู่ที่ควรเสมอกันจะกลายเป็นไม่เสมอ ทำให้ Tie Rate ต่ำกว่าความจริงโดยไม่มีใครเห็น

เปอร์เซ็นไทล์จาก to_percentiles() อยู่บนกริด 100k/(2·Nref) เสมอ จึงเป็นจำนวนตรรกยะ
อยู่แล้ว percentile_exact() แปลงค่าที่ปัดเหลือ 2 ตำแหน่งใน ranking.csv กลับเป็นค่าจริง
ได้แบบ 1:1 เพราะกริดห่างกัน ~0.077 จุด ซึ่งกว้างกว่าขั้นการปัด 0.01
"""

from __future__ import annotations

import itertools
from fractions import Fraction
from typing import Any, Callable, Iterable, Mapping, Sequence

__all__ = [
    "ALPHA",
    "percentile_exact",
    "key_m1",
    "key_m2",
    "key_m3",
    "METHOD_KEYS",
    "rank_by",
    "tie_rate",
    "tie_resolution_rate",
    "rank_inversion_rate",
    "overlap_at_k",
]

#: น้ำหนักของ C ใน M2 — เอกสารหน้า 3 กำหนด α = 0.60 "ตามวิธีที่เคยทดลอง"
#: และระบุเองว่ายังไม่มีการยืนยันว่าเหมาะสมที่สุดทางเภสัชศาสตร์
ALPHA = Fraction(3, 5)

Number = int | float | Fraction


def _exact(x: Number) -> Fraction:
    """แปลงเป็น Fraction โดยไม่ทำให้จำนวนเต็มเพี้ยน"""
    return x if isinstance(x, Fraction) else Fraction(x)


def percentile_exact(reported: Number, n_ref: int) -> Fraction:
    """
    คืนค่าเปอร์เซ็นไทล์จริงจากค่าที่ปัดเหลือ 2 ตำแหน่งใน ranking.csv

    to_percentiles() คืนค่า 100 × (n_worse + 0.5·n_equal) / Nref เสมอ
    ตัวเศษจึงเป็นจำนวนเต็มครึ่งหน่วย ค่าที่เป็นไปได้คือ 100k/(2·Nref) เท่านั้น
    ฟังก์ชันนี้หา k ที่ใกล้ที่สุดแล้วคืนค่าตรรกยะนั้น

    ใช้ได้เฉพาะเมื่อ 100/(2·Nref) > 0.01 คือ Nref < 5,000 ซึ่งจริงสำหรับโครงงานนี้
    (Nref = 650 และ 648) ถ้าชุดอ้างอิงโตเกินนั้นการปัดจะไม่ย้อนกลับแบบ 1:1 อีกต่อไป
    """
    if n_ref <= 0:
        raise ValueError("Nref ต้องมากกว่า 0")
    if 100.0 / (2 * n_ref) <= 0.01:
        raise ValueError(
            "Nref = {} ทำให้กริดแคบกว่าขั้นการปัด 0.01 — ย้อนค่าจริงไม่ได้ "
            "ต้องอ่านค่าเต็มจากฐานข้อมูลแทน".format(n_ref)
        )
    k = round(float(reported) * 2 * n_ref / 100.0)
    return Fraction(100 * k, 2 * n_ref)


# ---------------------------------------------------------------------------
# กุญแจเรียงลำดับ — คืน tuple เพื่อให้เทียบแบบ lexicographic ได้ตรง ๆ
# ---------------------------------------------------------------------------

def key_m1(C: Number, V: Number) -> tuple[Fraction]:
    """M1 — D = C − V ค่าเดียว เมื่อ D เท่ากัน M1 ถือว่าคะแนนเท่ากัน"""
    return (_exact(C) - _exact(V),)


def key_m2(C: Number, V: Number) -> tuple[Fraction]:
    """
    M2 — S = αC − (1 − α)V = (3C − 2V)/5

    เมื่อ D = k คงที่ จะได้ S = 0.2C + 0.4k (เอกสารหน้า 3)
    C ที่สูงกว่าจึงได้คะแนนสูงกว่าเมื่อผลต่างเท่ากัน
    แต่น้ำหนักนี้มีผลกับ**ทุก**คู่ ไม่ใช่เฉพาะคู่ที่เสมอ จึงสลับอันดับคู่อื่นได้ด้วย
    """
    c, v = _exact(C), _exact(V)
    return (ALPHA * c - (1 - ALPHA) * v,)


def key_m3(C: Number, V: Number) -> tuple[Fraction, Fraction]:
    """M3 — R = (D, C) เรียง D ก่อน แล้วใช้ C เฉพาะเมื่อ D เท่ากัน"""
    c, v = _exact(C), _exact(V)
    return (c - v, c)


METHOD_KEYS: Mapping[str, Callable[[Number, Number], tuple[Fraction, ...]]] = {
    "M1": key_m1,
    "M2": key_m2,
    "M3": key_m3,
}


# ---------------------------------------------------------------------------
# การจัดอันดับ
# ---------------------------------------------------------------------------

def rank_by(
    records: Sequence[Mapping[str, Any]],
    method: str,
    *,
    c_field: str = "C",
    v_field: str = "V",
    id_field: str = "inchikey",
    average_ties: bool = False,
) -> list[dict[str, Any]]:
    """
    เรียง records ด้วยวิธีที่ระบุ แล้วคืนสำเนาพร้อมฟิลด์ ``position``/``rank_s``

    ``position``
        ตำแหน่งในรายการที่เรียงแล้ว เริ่มจาก 1 ไม่มีค่าซ้ำ — ใช้ตัดรายชื่อ Top-K
        การตัดสินขั้นสุดท้ายใช้ InChIKey ตามเอกสารหน้า 3 เพื่อให้รันซ้ำได้ผลเดิม

    ``rank_s``
        อันดับสำหรับคำนวณสหสัมพันธ์ (Rank(S) ในเอกสารหน้า 7)
        เมื่อ ``average_ties=True`` จะเฉลี่ยอันดับ **เฉพาะเมื่อเกณฑ์ของวิธีนั้น
        เท่ากันครบทุกตัว** คือ M1 ต้อง D เท่ากัน M2 ต้อง S เท่ากัน และ M3 ต้อง
        ทั้ง D และ C เท่ากัน โดยไม่เอา InChIKey มาตัดสิน (เอกสารหน้า 7 ข้อ 2)

        ทิศทาง: คะแนนมากได้เลขอันดับมาก เพื่อให้สอดคล้องกับ Rank(ΔpIC₅₀)
        ที่กำหนดให้ค่ามากได้เลขอันดับมากเช่นกัน

    🔴 ห้ามใช้ ``position`` คำนวณสหสัมพันธ์
    ------------------------------------------------------------------
    ``position`` ตัดเสมอด้วย InChIKey ซึ่งเป็นลำดับตัวอักษร ไม่ใช่ข้อมูลทางเคมี
    ถ้าเอาไปใส่ใน Spearman ค่าที่ได้จะมีส่วนที่มาจากชื่อย่อของสาร
    """
    if method not in METHOD_KEYS:
        raise ValueError("ไม่รู้จักวิธี {} — มีแค่ {}".format(method, sorted(METHOD_KEYS)))
    keyfn = METHOD_KEYS[method]

    scored = []
    for r in records:
        k = keyfn(r[c_field], r[v_field])
        scored.append((k, str(r[id_field]), dict(r)))

    # มากไปน้อยตามเกณฑ์ของวิธี แล้ว InChIKey จากน้อยไปมาก
    scored.sort(key=lambda t: t[1])
    scored.sort(key=lambda t: t[0], reverse=True)

    n = len(scored)
    out: list[dict[str, Any]] = []
    for pos, (k, _ik, rec) in enumerate(scored, start=1):
        rec["position"] = pos
        rec["_key"] = k
        out.append(rec)

    # Rank(S): คะแนนมาก -> เลขอันดับมาก จึงกลับด้านจาก position
    for rec in out:
        rec["rank_s"] = Fraction(n - rec["position"] + 1)

    if average_ties:
        i = 0
        while i < n:
            j = i
            while j + 1 < n and out[j + 1]["_key"] == out[i]["_key"]:
                j += 1
            if j > i:
                avg = sum((out[t]["rank_s"] for t in range(i, j + 1)), Fraction(0)) / (j - i + 1)
                for t in range(i, j + 1):
                    out[t]["rank_s"] = avg
            i = j + 1

    return out


# ---------------------------------------------------------------------------
# ตัวชี้วัดหน้า 6 — ทุกค่ารายงานเป็นร้อยละ ตัวหารเป็นศูนย์ให้คืน None (N/A)
# ---------------------------------------------------------------------------

def _keys(records, method, c_field, v_field):
    keyfn = METHOD_KEYS[method]
    return [keyfn(r[c_field], r[v_field]) for r in records]


def tie_rate(records, method, *, c_field="C", v_field="V") -> float | None:
    """
    TR = 100 × Σ [ng(ng − 1)] / [N(N − 1)]   (เอกสารหน้า 6 ข้อ 1)

    นับคู่แบบ**มีลำดับ** ตามสูตรในเอกสาร จึงไม่หารสองในตัวเศษ
    สำหรับ M3 กลุ่มเดียวกันคือกลุ่มที่ทั้ง D และ C เท่ากัน และไม่เอา InChIKey มานับ
    """
    n = len(records)
    if n < 2:
        return None
    counts: dict[tuple, int] = {}
    for k in _keys(records, method, c_field, v_field):
        counts[k] = counts.get(k, 0) + 1
    num = sum(g * (g - 1) for g in counts.values() if g > 1)
    return 100.0 * num / (n * (n - 1))


def _pairs_by_key(records, method, c_field, v_field):
    """
    กุญแจของทุกระเบียน แปลงเป็น tuple ของจำนวนเต็มก่อนคืน

    การนับคู่ต้องวน N(N−1)/2 คู่ สำหรับคลัง 3,322 ตัวคือ 5.5 ล้านคู่
    การเทียบ Fraction ตรง ๆ ช้ากว่าการเทียบ int หลายเท่า จึงแทนค่าแต่ละมิติ
    ด้วย "ลำดับที่" ของค่านั้นในบรรดาค่าที่ต่างกันทั้งหมดของมิติเดียวกัน

    การแทนนี้รักษาทั้งความเท่ากันและลำดับไว้ครบ เพราะเป็นฟังก์ชันเพิ่มขึ้นเข้ม
    ต่อแต่ละมิติ การเทียบ tuple แบบ lexicographic จึงให้ผลเหมือนเดิมทุกประการ
    """
    ks = _keys(records, method, c_field, v_field)
    if not ks:
        return []
    width = len(ks[0])
    maps = []
    for d in range(width):
        vals = sorted({k[d] for k in ks})
        maps.append({v: i for i, v in enumerate(vals)})
    return [tuple(maps[d][k[d]] for d in range(width)) for k in ks]


def tie_resolution_rate(
    records, new_method, *, c_field="C", v_field="V", baseline="M1"
) -> dict[str, Any]:
    """
    TRR = 100 × R / T   (เอกสารหน้า 6 ข้อ 2)

    T คือจำนวนคู่ที่เสมอใน M1 และ R คือจำนวนคู่จาก T ที่วิธีใหม่แยกได้

    เอกสารสั่งให้รายงานอีกค่าหนึ่งโดยจำกัดตัวหารเฉพาะคู่ที่ C ต่างกัน
    แล้วนับว่ากี่คู่เรียง C สูงกว่าก่อนได้ถูกต้อง — คืนมาในคีย์ ``restricted_*``
    """
    base = _pairs_by_key(records, baseline, c_field, v_field)
    new = _pairs_by_key(records, new_method, c_field, v_field)
    cs = [_exact(r[c_field]) for r in records]

    T = R = T_c = R_c = 0
    for i, j in itertools.combinations(range(len(records)), 2):
        if base[i] != base[j]:
            continue
        T += 1
        separated = new[i] != new[j]
        if separated:
            R += 1
        if cs[i] != cs[j]:
            T_c += 1
            hi, lo = (i, j) if cs[i] > cs[j] else (j, i)
            if new[hi] > new[lo]:
                R_c += 1
    return {
        "tied_pairs_in_baseline": T,
        "pairs_separated": R,
        "trr_pct": (100.0 * R / T) if T else None,
        "restricted_pairs_C_differs": T_c,
        "restricted_pairs_higher_C_ordered_first": R_c,
        "restricted_pct": (100.0 * R_c / T_c) if T_c else None,
    }


def rank_inversion_rate(
    records, new_method, *, c_field="C", v_field="V", baseline="M1"
) -> dict[str, Any]:
    """
    RIR = 100 × I / U   (เอกสารหน้า 6 ข้อ 3)

    U คือจำนวนคู่ที่ D ต่างกัน และ I คือจำนวนคู่จาก U ที่ลำดับกลับด้าน
    เอกสารคาดว่า M3 ได้ RIR = 0% และสั่งให้รายงานแยกด้วยว่ามีกี่คู่ที่เดิมต่างกัน
    แล้วกลายเป็นเสมอ
    """
    base = _pairs_by_key(records, baseline, c_field, v_field)
    new = _pairs_by_key(records, new_method, c_field, v_field)

    U = I = became_tied = 0
    for i, j in itertools.combinations(range(len(records)), 2):
        if base[i] == base[j]:
            continue
        U += 1
        if new[i] == new[j]:
            became_tied += 1
        elif (base[i] > base[j]) != (new[i] > new[j]):
            I += 1
    return {
        "pairs_with_differing_baseline": U,
        "pairs_inverted": I,
        "rir_pct": (100.0 * I / U) if U else None,
        "pairs_that_became_tied": became_tied,
    }


def overlap_at_k(ranked_a, ranked_b, k: int, *, id_field: str = "molecule_id") -> dict[str, Any]:
    """
    Overlap@K = 100 × |Aₖ ∩ Bₖ| / K   (เอกสารหน้า 6 ข้อ 4)

    รับผลจาก rank_by() สองชุด เทียบสมาชิก K อันดับแรก
    คืน ``straddles_k`` ด้วย เพราะเอกสารหน้า 5 ข้อ 3.3 สั่งให้ตรวจว่ากลุ่มที่เสมอกัน
    คร่อมตำแหน่ง K หรือไม่ — ถ้าคร่อม การสลับภายในกลุ่มอาจเปลี่ยนสมาชิกรายชื่อ
    ถ้าไม่คร่อม สมาชิกจะเหมือนเดิมแน่นอนแม้ลำดับภายในจะต่าง
    """
    if k <= 0:
        raise ValueError("K ต้องมากกว่า 0")
    A = {r[id_field] for r in ranked_a[:k]}
    B = {r[id_field] for r in ranked_b[:k]}

    def straddles(ranked):
        if k >= len(ranked):
            return False
        return ranked[k - 1]["_key"] == ranked[k]["_key"]

    return {
        "k": k,
        "overlap_pct": 100.0 * len(A & B) / k,
        "n_shared": len(A & B),
        "entered": sorted(B - A),
        "left": sorted(A - B),
        "tie_group_straddles_k_in_a": straddles(ranked_a),
        "tie_group_straddles_k_in_b": straddles(ranked_b),
    }
