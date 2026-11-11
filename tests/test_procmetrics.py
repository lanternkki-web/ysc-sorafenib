# -*- coding: utf-8 -*-
"""
ทดสอบการวัดเวลา CPU แบบพกพาข้ามระบบปฏิบัติการ

สำคัญเพราะ cpu_seconds คือหน่วยวัดหลักของผลลัพธ์ฝั่งวิทยาการคอมพิวเตอร์
(ประหยัดการคำนวณไปเท่าไรจาก active learning และ cascade)
ถ้าวัดผิด ตัวเลขในรายงานก็ผิดทั้งหมด
"""

from __future__ import annotations

import sys

import pytest

from src.procmetrics import run_with_metrics

# สคริปต์สั้น ๆ ที่กิน CPU จริงประมาณครึ่งวินาที (busy loop ไม่ใช่ sleep)
BURN = (
    "import time\n"
    "t0=time.perf_counter()\n"
    "x=0\n"
    "while time.perf_counter()-t0 < 0.6: x+=1\n"
    "print('burned', x)\n"
)


def test_measures_wall_and_cpu_time():
    res = run_with_metrics([sys.executable, "-c", BURN], cpu_sample_interval=0.05)

    assert res.returncode == 0
    assert res.ok
    assert "burned" in res.stdout
    assert res.wall_seconds >= 0.6
    # busy loop กิน CPU เกือบเต็มเวลา แต่เราสุ่มอ่านจึงได้ค่าต่ำกว่าจริงเล็กน้อย
    assert res.cpu_seconds > 0.2, "วัด CPU time ไม่ได้ (ได้ {})".format(res.cpu_seconds)
    assert res.cpu_seconds <= res.wall_seconds + 0.5


def test_sleep_uses_little_cpu():
    """
    กระบวนการที่แค่ 'รอ' ต้องใช้ CPU น้อยมาก แม้ wall time จะนาน
    พิสูจน์ว่าเราวัด CPU จริง ไม่ได้แอบวัด wall time มาสวมรอย
    """
    res = run_with_metrics(
        [sys.executable, "-c", "import time; time.sleep(0.8)"], cpu_sample_interval=0.05
    )
    assert res.returncode == 0
    assert res.wall_seconds >= 0.8
    assert res.cpu_seconds < 0.3


def test_on_sample_callback_fires():
    """callback นี้จะถูกใช้เป็นจังหวะส่ง heartbeat ตอนรัน vina จริง"""
    samples: list[tuple[float, float]] = []
    run_with_metrics(
        [sys.executable, "-c", BURN],
        cpu_sample_interval=0.05,
        on_sample=lambda w, c: samples.append((w, c)),
    )
    assert len(samples) >= 3
    walls = [w for w, _ in samples]
    assert walls == sorted(walls), "เวลาที่รายงานต้องเดินหน้าเสมอ"


def test_nonzero_exit_code_captured():
    res = run_with_metrics([sys.executable, "-c", "import sys; sys.exit(3)"])
    assert res.returncode == 3
    assert not res.ok


# โปรแกรมลูกที่พ่นข้อความไทยเป็น UTF-8 โดยเจาะจง
#
# จุดสำคัญ 2 อย่างที่ทำให้เทสต์นี้ให้ผลเหมือนกันทุกระบบปฏิบัติการ:
#
# 1) เขียนผ่าน sys.stdout.buffer / sys.stderr.buffer แล้ว .encode("utf-8") เอง
#    ไม่ใช่ sys.stderr.write() เฉย ๆ เพราะ write() จะใช้ encoding ตาม locale
#    ของเครื่อง (Windows ภาษาไทย = cp874) ทำให้ byte ที่ออกมาต่างกันแต่ละเครื่อง
#    การ encode เองคือการบอกชัดว่า "โปรแกรมนี้พ่น UTF-8" ซึ่งคือสัญญาที่เราจะทดสอบ
#
# 2) เขียนข้อความไทยเป็น escape \uXXXX ไม่ใช่อักษรไทยตรง ๆ
#    เพื่อให้ command line ที่ส่งให้ subprocess เป็น ASCII ล้วน
#    (การส่งอักษรไทยผ่าน argument บน Windows เป็นอีกจุดที่ encoding เพี้ยนได้)
_THAI = "พัง"          # "พัง"

CHILD_THAI_STDERR = (
    "import sys\n"
    "sys.stderr.buffer.write('\\u0e1e\\u0e31\\u0e07'.encode('utf-8'))\n"
    "sys.stderr.buffer.flush()\n"
)
CHILD_THAI_STDOUT = (
    "import sys\n"
    "sys.stdout.buffer.write('\\u0e1e\\u0e31\\u0e07'.encode('utf-8'))\n"
    "sys.stdout.buffer.flush()\n"
)


def test_stderr_captured():
    """
    โปรแกรมลูกพ่น UTF-8 ทาง stderr -> ต้องอ่านกลับได้ตรงอักษร

    เทสต์นี้เคย fail บน Windows ทั้งที่ผ่านบน Linux เพราะ run_with_metrics
    เปิดไฟล์รับ output เป็น text mode ซึ่ง Popen ไม่ได้ใช้ ทำให้ encoding
    ของโปรแกรมลูกเป็นตัวกำหนดแทน แก้โดยรับเป็น bytes แล้ว decode UTF-8 เองที่เดียว
    """
    res = run_with_metrics([sys.executable, "-c", CHILD_THAI_STDERR])
    assert res.returncode == 0
    assert _THAI in res.stderr, "อ่าน stderr กลับมาเพี้ยน: {!r}".format(res.stderr)


def test_stdout_utf8_roundtrip():
    """stdout ก็ต้องอ่านกลับได้ตรงเหมือนกัน (ใช้เส้นทางโค้ดเดียวกับ stderr)"""
    res = run_with_metrics([sys.executable, "-c", CHILD_THAI_STDOUT])
    assert res.returncode == 0
    assert _THAI in res.stdout, "อ่าน stdout กลับมาเพี้ยน: {!r}".format(res.stdout)


def test_invalid_bytes_do_not_crash():
    """
    โปรแกรมที่พ่น byte ซึ่ง decode เป็น UTF-8 ไม่ได้ ต้องไม่ทำให้โปรแกรมเราพัง

    สำคัญเพราะถ้า decode แล้วโยน exception เราจะเสียผล docking ที่รันไปแล้ว
    ทั้ง job ทิ้ง เพียงเพราะ log มี byte แปลก ๆ หลุดมาไม่กี่ตัว
    """
    child = (
        "import sys\n"
        "sys.stdout.buffer.write(b'ok')\n"
        "sys.stdout.buffer.write(bytes([0xff, 0xfe]))\n"
        "sys.stdout.buffer.flush()\n"
    )
    res = run_with_metrics([sys.executable, "-c", child])
    assert res.returncode == 0
    assert "ok" in res.stdout          # ส่วนที่ decode ได้ต้องยังอ่านออก


def test_timeout_kills_process():
    res = run_with_metrics(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        cpu_sample_interval=0.05, timeout=0.5,
    )
    assert res.timed_out
    assert not res.ok
    assert res.wall_seconds < 10
