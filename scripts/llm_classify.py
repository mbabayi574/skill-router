#!/usr/bin/env python3
"""
llm_classify.py — the small-model stage the router calls when lexical
ranking is unsure, and the enrichment call build_index.py makes once per skill.

Why a provider chain and not one SDK:
  - `claude -p` from inside a hook re-enters Claude Code with every hook and
    MCP server of this machine attached. Measured at 3.5 minutes. Unusable.
  - The Anthropic key in Doppler is valid but its billing balance is zero
    (2026-09-07). Tried first anyway; the moment it has credit it wins.
  - Gemini 2.5 Flash-Lite answered the same classification in 0.55 s and is
    the house default for cheap generation (CLAUDE.md economics rule).

Keys come from the environment first, then from
~/.claude/skill_router_cache/env.json which refresh_env.py writes from Doppler
at SessionStart. Nothing here ever calls Doppler itself: a hook that shells
out to a secrets manager on every prompt is a second of latency for nothing.

Set SKILL_ROUTER_LLM_MODEL to use an Anthropic-compatible gateway for routing.
The gateway uses ANTHROPIC_BASE_URL and either SKILL_ROUTER_LLM_KEY_FILE,
ANTHROPIC_AUTH_TOKEN, or ANTHROPIC_API_KEY. It does not change enrichment.
The legacy provider chain caches results under ~/.claude/skill_router_cache/llm/.
Provider failures return None so routing can fall back to lexical matching.

    classify(prompt, candidates) -> {"path": ..., "skills": [...], "reason": ...} | None
    complete_json(prompt)        -> dict | None
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional, Sequence

HOME = Path.home()
CACHE_ROOT = HOME / ".claude" / "skill_router_cache"
ENV_FILE = CACHE_ROOT / "env.json"
LLM_CACHE = CACHE_ROOT / "llm"
LOCAL_CONFIG = HOME / ".claude" / "skill-router" / "local-model.json"
LOCAL_TIMEOUT_S = 2.0
TIMEOUT_S = float(os.environ.get("SKILL_ROUTER_LLM_TIMEOUT", "6"))

ANTHROPIC_MODEL = "claude-haiku-4-5-20251001"
GEMINI_MODEL = "gemini-2.5-flash-lite"

PATHS = ("BROKEN", "BUILD", "OPERATE", "QUESTION")


def enabled() -> bool:
    v = os.environ.get("SKILL_ROUTER_LLM", "1")
    return v not in ("0", "off", "false")


class _LocalConfigError(ValueError):
    """A local backend was selected but its configuration could not be loaded."""


def _local_config() -> tuple[str, int] | None:
    try:
        LOCAL_CONFIG.lstat()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise _LocalConfigError("cannot access local-model.json") from exc
    try:
        data = json.loads(LOCAL_CONFIG.read_text(encoding="utf-8"))
    except OSError as exc:
        raise _LocalConfigError("cannot read local-model.json") from exc
    except (ValueError, RecursionError) as exc:
        raise _LocalConfigError("local-model.json is not valid JSON") from exc
    if isinstance(data, dict):
        model, port = data.get("model"), data.get("port")
        if isinstance(model, str) and model.strip() and type(port) is int and 1 <= port <= 65535:
            return model, port
    raise _LocalConfigError("local-model.json needs a model name and an integer port (1–65535)")


def _local_request(port: int, path: str, body: dict | None = None) -> dict | None:
    # Direct loopback connection: never proxy a prompt or follow redirects.
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=LOCAL_TIMEOUT_S)
    try:
        conn.request("GET" if body is None else "POST", path,
                     body=None if body is None else json.dumps(body),
                     headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status == 200:
            data = json.loads(response.read(65536))
            return data if isinstance(data, dict) else None
    except (OSError, ValueError, http.client.HTTPException):
        pass
    finally:
        conn.close()
    return None


def _local_answer(config: tuple[str, int], prompt: str, max_tokens: int) -> dict | None:
    model, port = config
    data = _local_request(port, "/v1/chat/completions", {
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    })
    if data is None:
        return None
    try:
        text = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None
    return _parse(text) if isinstance(text, str) else None


def local_ready(config: tuple[str, int]) -> bool:
    model, port = config
    data = _local_request(port, "/v1/models") or {}
    entries = data.get("data")
    return isinstance(entries, list) and any(
        isinstance(entry, dict) and entry.get("id") == model for entry in entries)


def gateway_model() -> str:
    return os.environ.get("SKILL_ROUTER_LLM_MODEL", "").strip()


def _gateway_headers() -> dict[str, str]:
    if key_file := os.environ.get("SKILL_ROUTER_LLM_KEY_FILE"):
        try:
            key = Path(key_file).expanduser().read_text(encoding="utf-8").strip()
        except (OSError, ValueError):
            return {}
        return {"x-api-key": key} if key else {}
    if token := os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return {"Authorization": f"Bearer {token}"}
    if api_key := os.environ.get("ANTHROPIC_API_KEY"):
        return {"x-api-key": api_key}
    return {}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Do not forward routing prompts or credentials to a different endpoint.
        return None


def _gateway_answer(model: str, prompt: str) -> dict | None:
    base = os.environ.get("ANTHROPIC_BASE_URL", "").rstrip("/")
    auth = _gateway_headers()
    if not base.startswith("https://") or not auth:
        return None
    body = {"model": model, "max_tokens": 256, "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": prompt}]}
    try:
        req = urllib.request.Request(base + "/v1/messages", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json",
                                              "anthropic-version": "2023-06-01", **auth},
                                     method="POST")
        with urllib.request.build_opener(_NoRedirect()).open(req, timeout=TIMEOUT_S) as response:
            data = json.loads(response.read(65536))
    except (OSError, ValueError, http.client.HTTPException):
        return None
    parts = data.get("content") if isinstance(data, dict) else None
    if not isinstance(parts, list):
        return None
    text = "".join(part["text"] for part in parts if isinstance(part, dict)
                   and part.get("type") == "text" and isinstance(part.get("text"), str))
    return _parse(text)


def _keys() -> dict[str, str]:
    out: dict[str, str] = {}
    for k in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        if os.environ.get(k):
            out[k] = os.environ[k]
    if len(out) < 2 and ENV_FILE.is_file():
        try:
            data = json.loads(ENV_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for k in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
                    if k not in out and isinstance(data.get(k), str) and data[k]:
                        out[k] = data[k]
        except (OSError, ValueError):
            pass
    return out


def _post(url: str, headers: dict, body: dict) -> Optional[dict]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json", **headers},
                                 method="POST")
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
            return json.loads(r.read().decode())
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError):
        return None


def _anthropic(prompt: str, key: str, max_tokens: int) -> Optional[str]:
    data = _post("https://api.anthropic.com/v1/messages",
                 {"x-api-key": key, "anthropic-version": "2023-06-01"},
                 {"model": ANTHROPIC_MODEL, "max_tokens": max_tokens,
                  "messages": [{"role": "user", "content": prompt}]})
    if not data or data.get("type") == "error":
        return None
    parts = data.get("content") or []
    return "".join(p.get("text", "") for p in parts if isinstance(p, dict)) or None


def _gemini(prompt: str, key: str, max_tokens: int) -> Optional[str]:
    data = _post(f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={key}",
                 {},
                 {"contents": [{"parts": [{"text": prompt}]}],
                  "generationConfig": {"responseMimeType": "application/json",
                                       "temperature": 0, "maxOutputTokens": max_tokens}})
    if not data:
        return None
    try:
        return data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError):
        return None


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _parse(text: Optional[str]) -> Optional[dict]:
    if not text:
        return None
    m = _JSON_RE.search(text)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def complete_json(prompt: str, max_tokens: int = 300) -> Optional[dict]:
    """Run `prompt` through the first provider that answers. Cached by prompt hash."""
    if not enabled():
        return None
    h = hashlib.sha1(prompt.encode()).hexdigest()
    cpath = LLM_CACHE / f"{h}.json"
    if cpath.is_file():
        try:
            return json.loads(cpath.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    keys = _keys()
    result: Optional[dict] = None
    provider = None
    if keys.get("ANTHROPIC_API_KEY") and os.environ.get("SKILL_ROUTER_LLM_SKIP_ANTHROPIC") != "1":
        result = _parse(_anthropic(prompt, keys["ANTHROPIC_API_KEY"], max_tokens))
        provider = "anthropic" if result else None
    if result is None and keys.get("GEMINI_API_KEY"):
        result = _parse(_gemini(prompt, keys["GEMINI_API_KEY"], max_tokens))
        provider = "gemini" if result else None
    if result is None:
        return None
    result["_provider"] = provider
    result["_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    try:
        LLM_CACHE.mkdir(parents=True, exist_ok=True)
        cpath.write_text(json.dumps(result))
    except OSError:
        pass
    return result


def classify(prompt: str, candidates: Sequence[tuple[str, str]],
             projects: Sequence[str] = ()) -> Optional[dict]:
    """Pick a path and up to two skills for `prompt` from `candidates`.

    candidates: (skill_name, one-line use_when summary). The model may answer
    with an empty skills list — that is a legitimate "none of these".
    """
    if not candidates or not enabled():
        return None
    model = gateway_model()
    lines = "\n".join(f"- {n}: {d[:140]}" for n, d in candidates[:8])
    proj = f"\nKnown project names: {', '.join(projects[:20])}" if projects and not model else ""
    p = (
        "You route a developer's request to the right installed Claude Code skill.\n"
        "Return JSON only: {\"path\": \"BROKEN|BUILD|OPERATE|QUESTION\", "
        "\"skills\": [\"up to 2 candidate names that truly fit, best first, or empty\"], "
        "\"reason\": \"<12 words\"}\n"
        "BROKEN = something is failing/wrong. BUILD = create something new. OPERATE = improve, "
        "ship, research, configure, review. QUESTION = the user wants an answer, not work.\n"
        f"Candidates:\n{lines}{proj}\n\nRequest: {prompt[:600]}"
    )
    if model:
        out = _gateway_answer(model, p)
        if out is not None:
            out["_provider"] = "gateway"
    else:
        # An explicitly local decision backend must never fall back to a cloud API.
        try:
            config = _local_config()
        except _LocalConfigError:
            return None
        if config is None:
            out = complete_json(p, max_tokens=120)
        else:
            out = _local_answer(config, p, max_tokens=96)
            if out is not None:
                out["_provider"] = "local"
    if not isinstance(out, dict):
        return None
    path = str(out.get("path", "")).upper()
    chosen = out.get("skills")
    if path not in PATHS or not isinstance(chosen, list):
        return None
    names = {n for n, _ in candidates[:8]}
    if any(not isinstance(s, str) or s not in names for s in chosen):
        return None
    skills = list(dict.fromkeys(chosen))[:2]
    return {"path": path, "skills": skills, "reason": str(out.get("reason", ""))[:80],
            "provider": out.get("_provider")}


def status() -> dict:
    keys = _keys()
    model = gateway_model()
    local_config, local_config_error = None, None
    if not model:
        try:
            local_config = _local_config()
        except _LocalConfigError as exc:
            local_config_error = str(exc)
    return {"enabled": enabled(), "gateway_model": model,
            "gateway_configured": bool(model and os.environ.get("ANTHROPIC_BASE_URL", "").startswith("https://")
                                       and _gateway_headers()),
            "anthropic_key": bool(keys.get("ANTHROPIC_API_KEY")),
            "gemini_key": bool(keys.get("GEMINI_API_KEY")),
            "env_file": ENV_FILE.is_file(),
            "local_config": local_config,
            "local_config_error": local_config_error,
            "cache_entries": len(list(LLM_CACHE.glob("*.json"))) if LLM_CACHE.is_dir() else 0}


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--status":
        print(json.dumps(status(), indent=1))
    else:
        text = " ".join(sys.argv[1:]) or sys.stdin.read()
        print(json.dumps(classify(text, [("mac-doctor", "mac restarts, kernel panic, disk"),
                                         ("youtube-manager", "@economicalai shorts pipeline")]), indent=1))
