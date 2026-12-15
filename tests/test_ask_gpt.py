# -*- coding: utf-8 -*-
"""เทสต์ src.ask_gpt — ไม่เรียกเครือข่ายจริง"""

from __future__ import annotations

import io
import json
import urllib.error

import pytest

from src import ask_gpt


class _FakeResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture
def captured(monkeypatch):
    calls = []

    def fake_urlopen(req, timeout=None):
        calls.append(req)
        if req.full_url.endswith("/models"):
            payload = {"data": [{"id": "b-model"}, {"id": "a-model"}]}
        else:
            payload = {"choices": [{"message": {"content": "คำตอบ"}}]}
        return _FakeResp(json.dumps(payload).encode())

    monkeypatch.setattr(ask_gpt.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    return calls


def test_ask_sends_model_and_messages(captured):
    msgs = ask_gpt.build_messages("สวัสดี")
    assert ask_gpt.ask(msgs) == "คำตอบ"
    req = captured[0]
    body = json.loads(req.data)
    assert req.full_url == "https://api.openai.com/v1/chat/completions"
    assert body["model"] == ask_gpt.DEFAULT_MODEL
    assert body["messages"][-1] == {"role": "user", "content": "สวัสดี"}
    assert "temperature" not in body


def test_placeholder_key_when_unset(captured):
    ask_gpt.ask(ask_gpt.build_messages("x"))
    assert captured[0].get_header("Authorization") == f"Bearer {ask_gpt.PLACEHOLDER_KEY}"


def test_env_key_and_model(captured, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_MODEL", "env-model")
    ask_gpt.ask(ask_gpt.build_messages("x"))
    assert captured[0].get_header("Authorization") == "Bearer sk-test"
    assert json.loads(captured[0].data)["model"] == "env-model"


def test_build_messages_with_file_and_stdin(tmp_path):
    f = tmp_path / "a.py"
    f.write_text("print(1)", encoding="utf-8")
    msgs = ask_gpt.build_messages("ดูไฟล์", files=[f], stdin_text="diff")
    content = msgs[-1]["content"]
    assert "print(1)" in content and "--- stdin ---\ndiff" in content
    assert msgs[0]["role"] == "system"


def test_build_messages_empty_raises():
    with pytest.raises(ask_gpt.AskGPTError):
        ask_gpt.build_messages("  ", stdin_text="")


def test_list_models_sorted(captured):
    assert ask_gpt.list_models() == ["a-model", "b-model"]


def test_http_error_is_readable(monkeypatch, capsys):
    def boom(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(b'{"error":"bad key"}'))

    monkeypatch.setattr(ask_gpt.urllib.request, "urlopen", boom)
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    assert ask_gpt.main(["hello"]) == 1
    err = capsys.readouterr().err
    assert "HTTP 401" in err and "Traceback" not in err


def test_main_missing_file(capsys, tmp_path):
    assert ask_gpt.main(["--file", str(tmp_path / "nope.txt"), "q"]) == 1
    assert "ไม่พบไฟล์" in capsys.readouterr().err
