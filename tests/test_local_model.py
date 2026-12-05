"""Loopback decision provider and fail-open validation."""
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import llm_classify as llm


@pytest.fixture(autouse=True)
def local_environment(monkeypatch):
    monkeypatch.delenv("SKILL_ROUTER_LLM_MODEL", raising=False)
    monkeypatch.setenv("SKILL_ROUTER_LLM", "1")


def test_local_model_request_and_candidate_validation():
    with patch.object(llm, "_local_config", return_value=("test-model", 18763)), \
         patch.object(llm, "_local_request") as request, \
         patch.object(llm, "complete_json") as remote:
        for content in ('{"path":"BROKEN","skills":null}',
                        '{"path":"BROKEN","skills":["invented"]}',
                        '{"path":"unknown","skills":[]}', None):
            request.return_value = {"choices": [{"message": {"content": content}}]}
            assert llm.classify("Investigate the unit test failure", [("debug", "debugging")]) is None
        request.return_value = None
        assert llm.classify("Investigate the unit test failure", [("debug", "debugging")]) is None
        request.return_value = {"choices": [{"message": {
            "content": '{"path":"BROKEN","skills":["debug"]}'}}]}
        result = llm.classify("Investigate the unit test failure", [("debug", "debugging")])
        assert result["skills"] == ["debug"]
        assert result["provider"] == "local"
        port, endpoint, body = request.call_args.args
        assert (port, endpoint, body["model"]) == (18763, "/v1/chat/completions", "test-model")
        remote.assert_not_called()


@pytest.mark.parametrize("contents", ['{"model":"test-model","port":"18763"}',
                                      '{invalid', '{"model":"test-model","port":true}'])
def test_invalid_local_config_does_not_use_cloud(tmp_path, monkeypatch, contents):
    config = tmp_path / "local-model.json"
    config.write_text(contents, encoding="utf-8")
    monkeypatch.setattr(llm, "LOCAL_CONFIG", config)
    with patch.object(llm, "complete_json") as remote, patch.object(llm, "_local_request") as local:
        assert llm.classify("Investigate the unit test failure", [("debug", "debugging")]) is None
        remote.assert_not_called()
        local.assert_not_called()
    status = llm.status()
    assert status["local_config"] is None
    assert status["local_config_error"]


def test_unreadable_local_config_does_not_use_cloud(tmp_path, monkeypatch):
    config = tmp_path / "local-model.json"
    config.symlink_to(tmp_path / "missing.json")
    monkeypatch.setattr(llm, "LOCAL_CONFIG", config)
    with patch.object(llm, "complete_json") as remote:
        assert llm.classify("Investigate the unit test failure", [("debug", "debugging")]) is None
        remote.assert_not_called()
    assert llm.status()["local_config_error"] == "cannot read local-model.json"


def test_absent_local_config_keeps_legacy_provider(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "LOCAL_CONFIG", tmp_path / "local-model.json")
    with patch.object(llm, "complete_json", return_value={"path": "BROKEN", "skills": ["debug"]}) as remote:
        result = llm.classify("Investigate the unit test failure", [("debug", "debugging")])
    remote.assert_called_once()
    assert result is not None and result["skills"] == ["debug"]


def test_local_readiness_requires_matching_model():
    with patch.object(llm, "_local_request", return_value={"data": [{"id": "test-model"}]}):
        assert llm.local_ready(("test-model", 18763))
        assert not llm.local_ready(("other-model", 18763))
