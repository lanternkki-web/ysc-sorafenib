# -*- coding: utf-8 -*-
"""ถาม ChatGPT ผ่าน OpenAI API — ให้ Claude ขอความเห็นที่สองระหว่างทำงาน

ใช้แค่ไลบรารีมาตรฐาน (urllib) ไม่ต้องลงแพ็กเกจเพิ่ม

ตัวอย่าง
    python -m src.ask_gpt "ตรวจสูตร RSPI นี้ให้หน่อย"
    git diff main | python -m src.ask_gpt "รีวิว diff นี้"
    python -m src.ask_gpt --file src/rspi_alpha.py "มีบั๊กไหม"
    python -m src.ask_gpt --list-models

คีย์ API
    - ถ้าบันทึกคีย์ไว้เป็น Network secret ของ api.openai.com
      proxy จะใส่ header Authorization ให้เอง สคริปต์จึงส่งค่าหลอกไป
      (ค่าจริงไม่เคยอยู่ในคอนเทนเนอร์)
    - ถ้าตั้ง OPENAI_API_KEY ไว้ จะใช้ค่านั้น

ตัวแปรแวดล้อม
    OPENAI_MODEL     โมเดลตั้งต้น (ค่าเริ่ม: DEFAULT_MODEL)
    OPENAI_BASE_URL  ค่าเริ่ม https://api.openai.com/v1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_MODEL = "gpt-4o"
DEFAULT_BASE_URL = "https://api.openai.com/v1"
# ค่าหลอก: proxy แทนที่ด้วยคีย์จริงจาก Network secret
PLACEHOLDER_KEY = "sk-proxy-injected"
DEFAULT_SYSTEM = (
    "You are a second reviewer working alongside Claude on a computational "
    "drug-discovery project (sorafenib analogues, docking, ML ranking). "
    "Be concise, concrete, and say plainly when you disagree."
)
MAX_FILE_CHARS = 200_000


class AskGPTError(RuntimeError):
    """ข้อผิดพลาดที่อ่านเข้าใจได้ ไม่ใช่ traceback ดิบ"""


def _base_url() -> str:
    return os.environ.get("OPENAI_BASE_URL", DEFAULT_BASE_URL).rstrip("/")


def _headers() -> dict[str, str]:
    key = os.environ.get("OPENAI_API_KEY") or PLACEHOLDER_KEY
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}


def _request(method: str, path: str, body: dict | None = None, timeout: float = 120) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(_base_url() + path, data=data, headers=_headers(), method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:500]
        hint = {
            401: "คีย์ไม่ถูกต้องหรือยังไม่ได้บันทึก — เพิ่มคีย์ใน Network secrets ของ environment แล้วเปิด session ใหม่",
            403: "ถูกปฏิเสธ — ถ้าข้อความมาจาก proxy แปลว่า api.openai.com ยังไม่ได้รับอนุญาต",
            404: "ไม่พบโมเดลหรือ endpoint — ลอง --list-models แล้วระบุ --model",
            429: "เกินโควตาหรือ rate limit ของบัญชี OpenAI",
        }.get(e.code, "")
        raise AskGPTError(f"OpenAI ตอบ HTTP {e.code}. {hint}\n{detail}".strip()) from None
    except urllib.error.URLError as e:
        raise AskGPTError(f"ติดต่อ OpenAI ไม่ได้: {e.reason}") from None


def build_messages(prompt: str, system: str = DEFAULT_SYSTEM,
                   files: list[Path] | None = None, stdin_text: str | None = None) -> list[dict]:
    parts = [prompt.strip()] if prompt.strip() else []
    for f in files or []:
        text = f.read_text(encoding="utf-8", errors="replace")
        if len(text) > MAX_FILE_CHARS:
            text = text[:MAX_FILE_CHARS] + "\n...[ตัดทอน]"
        parts.append(f"--- file: {f} ---\n{text}")
    if stdin_text and stdin_text.strip():
        parts.append(f"--- stdin ---\n{stdin_text}")
    if not parts:
        raise AskGPTError("ไม่มีคำถาม — ใส่ข้อความเป็นอาร์กิวเมนต์ หรือ pipe ผ่าน stdin")
    msgs = [{"role": "system", "content": system}] if system else []
    msgs.append({"role": "user", "content": "\n\n".join(parts)})
    return msgs


def ask(messages: list[dict], model: str | None = None, temperature: float | None = None) -> str:
    body: dict = {"model": model or os.environ.get("OPENAI_MODEL", DEFAULT_MODEL), "messages": messages}
    if temperature is not None:
        body["temperature"] = temperature
    resp = _request("POST", "/chat/completions", body)
    try:
        return resp["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        raise AskGPTError(f"รูปแบบคำตอบไม่คาดคิด: {json.dumps(resp)[:500]}") from None


def list_models() -> list[str]:
    resp = _request("GET", "/models")
    return sorted(m["id"] for m in resp.get("data", []))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m src.ask_gpt", description="ถาม ChatGPT ผ่าน OpenAI API")
    p.add_argument("prompt", nargs="*", help="คำถาม")
    p.add_argument("--file", "-f", action="append", type=Path, default=[], help="แนบไฟล์ (ใช้ซ้ำได้)")
    p.add_argument("--model", "-m", help=f"โมเดล (ค่าเริ่ม $OPENAI_MODEL หรือ {DEFAULT_MODEL})")
    p.add_argument("--system", default=DEFAULT_SYSTEM, help="system prompt")
    p.add_argument("--temperature", type=float)
    p.add_argument("--list-models", action="store_true", help="แสดงโมเดลที่บัญชีใช้ได้")
    args = p.parse_args(argv)

    try:
        if args.list_models:
            print("\n".join(list_models()))
            return 0
        for f in args.file:
            if not f.is_file():
                raise AskGPTError(f"ไม่พบไฟล์: {f}")
        stdin_text = None if sys.stdin is None or sys.stdin.isatty() else sys.stdin.read()
        msgs = build_messages(" ".join(args.prompt), args.system, args.file, stdin_text)
        print(ask(msgs, args.model, args.temperature))
        return 0
    except AskGPTError as e:
        print(f"ask_gpt: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
