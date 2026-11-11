# -*- coding: utf-8 -*-
"""
procmetrics.py — เรียกโปรแกรมภายนอก (vina) พร้อมวัดเวลาที่ใช้

ทำไมต้องวัดทั้ง wall time และ CPU time
---------------------------------------------------------------------------
wall_seconds = เวลาที่ผ่านไปตามนาฬิกาจริง
cpu_seconds  = เวลาที่ CPU ทำงานจริงให้ process นี้ (รวมทุกคอร์ที่มันใช้)

สองค่านี้ต่างกันมากและใช้คนละเรื่อง:
  - ถ้ารัน 8 process พร้อมกัน wall time ของแต่ละตัวจะดูนานขึ้นเพราะแย่ง CPU กัน
    แต่ cpu_seconds ของแต่ละตัวยังใกล้เคียงเดิม
  - เครื่อง A กับเครื่อง B สเปกต่างกันมาก (4 คอร์ กับ 14 คอร์) การเทียบ wall time
    ข้ามเครื่องจึงไม่ยุติธรรม ต้องใช้ cpu_seconds เป็นหน่วยวัดต้นทุนการคำนวณ

cpu_seconds คือตัวเลขที่เอาไปทำกราฟ "ประหยัดการคำนวณไปกี่เปอร์เซ็นต์"
ของ active learning และ cascade ซึ่งเป็นผลลัพธ์หลักฝั่งวิทยาการคอมพิวเตอร์

ทำไมใช้ psutil ไม่ใช่ os.wait4 / resource.getrusage
---------------------------------------------------------------------------
os.wait4() และ resource.getrusage() ให้ค่า CPU ของ process ลูกแบบแม่นยำ
แต่ "มีเฉพาะบน Linux/macOS" บน Windows ไม่มีเลย โครงงานนี้รันบน Windows
จึงต้องใช้ psutil ซึ่งทำงานได้ทั้งสองระบบ

ข้อแลกเปลี่ยน: psutil อ่านค่า CPU ของ process ที่ "ยังมีชีวิตอยู่" เท่านั้น
พอ process ตายแล้วอ่านไม่ได้ จึงต้องคอยสุ่มอ่านเป็นระยะระหว่างที่มันทำงาน
แล้วเก็บค่าล่าสุดไว้ ค่าที่ได้จึงต่ำกว่าความจริงได้ไม่เกิน 1 ช่วงการสุ่ม
(ตั้งไว้ 0.2 วินาทีใน config) งาน docking ใช้เวลา 30-60 วินาที
ความคลาดเคลื่อนจึงต่ำกว่า 1% ซึ่งยอมรับได้ และสำคัญกว่านั้นคือ
มันคลาดเคลื่อนเท่ากันทั้งสองเครื่อง การเปรียบเทียบจึงยังยุติธรรม
"""

from __future__ import annotations

import io
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import psutil


@dataclass
class ProcResult:
    """ผลการรันโปรแกรมภายนอก 1 ครั้ง"""
    returncode: int
    stdout: str
    stderr: str
    wall_seconds: float
    cpu_seconds: float
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out


def run_with_metrics(
    cmd: Sequence[str],
    cpu_sample_interval: float = 0.2,
    timeout: float | None = None,
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
    on_sample: Callable[[float, float], None] | None = None,
) -> ProcResult:
    """
    รันคำสั่งภายนอกแล้วคืนผลพร้อมเวลาที่ใช้

    on_sample(wall, cpu) ถูกเรียกทุกครั้งที่สุ่มอ่านค่า ใช้เป็นจังหวะส่ง heartbeat
    ไปยังฐานข้อมูลได้พอดี (ลูปเดียวทำสองหน้าที่ ไม่ต้องสร้างเธรดเพิ่ม)

    หมายเหตุ: เขียน stdout/stderr ลงไฟล์ชั่วคราวแทนการใช้ PIPE
    เพราะถ้าใช้ PIPE แล้วไม่คอยอ่านระหว่างทาง buffer ของระบบจะเต็มและ
    process ลูกจะค้างรอตลอดไป (deadlock) ซึ่งเป็นกับดักคลาสสิกของ subprocess
    """
    out_fd, out_path = tempfile.mkstemp(prefix="ysc_out_", suffix=".txt")
    err_fd, err_path = tempfile.mkstemp(prefix="ysc_err_", suffix=".txt")
    os.close(out_fd)
    os.close(err_fd)

    cpu_seconds = 0.0
    timed_out = False
    t0 = time.perf_counter()

    try:
        # เปิดเป็น binary ไม่ใช่ text mode — เหตุผลสำคัญมาก อ่านคำอธิบายใน _read_text()
        with io.open(out_path, "wb") as fout, \
             io.open(err_path, "wb") as ferr:
            proc = subprocess.Popen(
                list(cmd), stdout=fout, stderr=ferr,
                cwd=str(cwd) if cwd else None, env=env,
            )
            try:
                ps = psutil.Process(proc.pid)
            except psutil.NoSuchProcess:
                ps = None

            while True:
                if proc.poll() is not None:
                    break
                if ps is not None:
                    cpu_seconds = max(cpu_seconds, _total_cpu(ps))
                if on_sample is not None:
                    on_sample(time.perf_counter() - t0, cpu_seconds)
                if timeout is not None and (time.perf_counter() - t0) > timeout:
                    timed_out = True
                    proc.kill()          # portable: Windows -> TerminateProcess
                    proc.wait(timeout=10)
                    break
                time.sleep(cpu_sample_interval)

            proc.wait()

        wall_seconds = time.perf_counter() - t0
        stdout = _read_text(out_path)
        stderr = _read_text(err_path)
        return ProcResult(
            returncode=proc.returncode,
            stdout=stdout, stderr=stderr,
            wall_seconds=wall_seconds, cpu_seconds=cpu_seconds,
            timed_out=timed_out,
        )
    finally:
        for p in (out_path, err_path):
            try:
                os.unlink(p)
            except OSError:
                pass


def _total_cpu(ps: psutil.Process) -> float:
    """CPU time ของ process นี้ รวม process ลูกหลานด้วยถ้ามี"""
    total = 0.0
    try:
        t = ps.cpu_times()
        total += t.user + t.system
        for child in ps.children(recursive=True):
            try:
                ct = child.cpu_times()
                total += ct.user + ct.system
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return total
    return total


def _read_text(path: str) -> str:
    """
    อ่าน stdout/stderr ที่โปรแกรมลูกเขียนไว้ กลับมาเป็นข้อความ

    ทำไมต้องอ่านเป็น bytes ก่อนแล้วค่อย decode เอง
    ------------------------------------------------------------------
    เดิมโค้ดนี้เปิดไฟล์รับ output เป็น text mode พร้อม encoding="utf-8"
    ซึ่ง "ไม่มีผลอะไรเลย" เพราะ subprocess.Popen ไม่ได้เขียนผ่าน object ไฟล์ของเรา
    มันเขียนผ่าน file descriptor ดิบ โปรแกรมลูกจึงเป็นคนเลือก encoding เอง:
      - บน Linux ส่วนใหญ่เป็น UTF-8 อยู่แล้ว จึงบังเอิญตรงกัน
      - บน Windows ภาษาไทยเป็น cp874 พออ่านกลับเป็น UTF-8 ข้อความเลยเพี้ยน
        (เช่น "พัง" กลายเป็น "ไฟัง")

    bug นี้ถูกจับได้ตอนน้องรันเทสต์บน Windows แล้ว fail ทั้งที่บน Linux ผ่าน
    ซึ่งเป็นตัวอย่างที่ดีว่าทำไมต้องรันเทสต์บนเครื่องที่ใช้งานจริงด้วย

    วิธีที่ถูกคือรับเป็น bytes แล้ว decode เองที่เดียวตรงนี้ ด้วย errors="replace"
    เพื่อให้ byte ที่ decode ไม่ได้กลายเป็นอักขระแทนที่ แทนที่จะโยน exception
    ทิ้งงาน docking ที่รันไปแล้วหลายสิบวินาที
    (AutoDock Vina พ่นแต่ ASCII อยู่แล้ว ส่วนนี้จึงไม่กระทบคะแนน docking
     แต่ทำให้โค้ดจับ log ของโปรแกรมอื่นได้อย่างปลอดภัยด้วย)
    """
    try:
        with io.open(path, "rb") as fh:
            return fh.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
