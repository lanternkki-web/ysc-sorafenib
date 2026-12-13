# -*- coding: utf-8 -*-
"""ข้อผิดพลาดร่วมสำหรับขั้นตอนที่ยังขาดข้อมูลหรือการเตรียมก่อนรัน"""

from __future__ import annotations


class SetupError(Exception):
    """ระบุสิ่งที่ขาดและคำสั่งที่ต้องรันก่อน."""
