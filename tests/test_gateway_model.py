"""Tests for explicitly configured gateway routing."""
import json
from pathlib import Path
import sys
from unittest.mock import patch
import urllib.error

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import llm_classify as llm

MODEL = "r1/claude-zai_g-5.3-flash"
CANDIDATES = [("debug", "diagnose failing tests")]


def test_gateway_classification(monkeypatch, tmp_path):
    key_file = tmp_path / "key"
    key_file.write_text("synthetic-key\n")
    monkeypatch.setenv("SKILL_ROUTER_LLM", "1")
    monkeypatch.setenv("SKILL_ROUTER_LLM_MODEL", MODEL)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://gateway.example/prefix/")
    monkeypatch.setenv("SKILL_ROUTER_LLM_KEY_FILE", str(key_file))
    with patch.object(llm.urllib.request, "build_opener") as opener, \
         patch.object(llm, "complete_json") as legacy:
        request = opener.return_value.open
        response = request.return_value.__enter__.return_value

        def answer(skill):
            return json.dumps({"content": [
                {"type": "thinking", "thinking": "ignore"},
                {"type": "text", "text": json.dumps({"path": "BROKEN", "skills": [skill]})},
            ]}).encode()

        response.read.return_value = answer("debug")
        result = llm.classify("Investigate the test failure", CANDIDATES, ["private-alias"])
        assert result == {"path": "BROKEN", "skills": ["debug"], "reason": "", "provider": "gateway"}
        req, = request.call_args.args
        assert req.full_url == "https://gateway.example/prefix/v1/messages"
        assert req.get_header("X-api-key") == "synthetic-key"
        body = json.loads(req.data)
        assert body["model"] == MODEL
        assert "private-alias" not in body["messages"][0]["content"]
        assert opener.call_args.args[0].redirect_request(None, None, 307, None, {}, "https://other.example") is None

        response.read.return_value = answer("made-up")
        assert llm.classify("Investigate the test failure", CANDIDATES) is None
        request.side_effect = urllib.error.URLError("timeout")
        assert llm.classify("Investigate the test failure", CANDIDATES) is None
        key_file.unlink()
        request.reset_mock()
        assert llm.classify("Investigate the test failure", CANDIDATES) is None
        request.assert_not_called()
        legacy.assert_not_called()


def test_disabled_classifier_does_not_contact_gateway(monkeypatch):
    monkeypatch.setenv("SKILL_ROUTER_LLM", "0")
    monkeypatch.setenv("SKILL_ROUTER_LLM_MODEL", MODEL)
    with patch.object(llm, "_gateway_answer") as gateway:
        assert llm.classify("Investigate the test failure", CANDIDATES) is None
        gateway.assert_not_called()
