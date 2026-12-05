"""Loopback decision provider and fail-open validation."""
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import llm_classify as llm


def test_local_model_request_and_candidate_validation():
    with patch.object(llm, "_local_config", return_value=("test-model", 18763)), \
         patch.object(llm, "enabled", return_value=True), \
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


def test_local_readiness_requires_matching_model():
    with patch.object(llm, "_local_request", return_value={"data": [{"id": "test-model"}]}):
        assert llm.local_ready(("test-model", 18763))
        assert not llm.local_ready(("other-model", 18763))
