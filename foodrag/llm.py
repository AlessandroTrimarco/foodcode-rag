"""One function, two runtimes: structured JSON from Claude through the Anthropic API or through Claude Code.

FOODRAG_BACKEND=api          Anthropic Python SDK (ANTHROPIC_API_KEY, or `ant auth login`)
FOODRAG_BACKEND=claude-code  headless `claude -p` with no tools, no MCP servers and no user settings
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile

BACKEND = os.environ.get("FOODRAG_BACKEND", "api")

# Server-side refusal fallback is opted into for the models that support it; Haiku has none.
_FALLBACK_MODELS = ("claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2")


class LLMError(RuntimeError):
    pass


def complete_json(prompt: str, schema: dict, system: str, model: str, effort: str = "low",
                  max_tokens: int = 8000, timeout: int = 300) -> dict:
    schema = {**schema, "additionalProperties": False}
    if BACKEND == "claude-code":
        return _claude_code(prompt, schema, system, model, effort, timeout)
    return _api(prompt, schema, system, model, effort, max_tokens, timeout)


def _api(prompt, schema, system, model, effort, max_tokens, timeout) -> dict:
    import anthropic

    client = anthropic.Anthropic(timeout=timeout)
    kwargs = dict(model=model, max_tokens=max_tokens, system=system,
                  messages=[{"role": "user", "content": prompt}],
                  output_config={"effort": effort, "format": {"type": "json_schema", "schema": _strict(schema)}})
    if model in _FALLBACK_MODELS:
        response = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
    else:
        response = client.messages.create(**kwargs)
    if response.stop_reason == "refusal":
        raise LLMError(f"{model} declined the request")
    if response.stop_reason == "max_tokens":
        raise LLMError(f"{model} ran out of output tokens (max_tokens={max_tokens})")
    text = next((b.text for b in response.content if b.type == "text"), None)
    if text is None:
        raise LLMError(f"{model} returned no text block")
    return json.loads(text)


def _claude_code(prompt, schema, system, model, effort, timeout) -> dict:
    args = ["claude", "-p", "--setting-sources", "", "--tools", "", "--strict-mcp-config",
            "--model", model, "--effort", effort, "--output-format", "json",
            "--json-schema", json.dumps(schema), "--system-prompt", system]
    with tempfile.TemporaryDirectory() as tmp:  # empty working directory: nothing of the caller's leaks in
        r = subprocess.run(args, input=prompt, capture_output=True, text=True, encoding="utf8", cwd=tmp, timeout=timeout)
    if r.returncode != 0:
        raise LLMError(f"claude exited with {r.returncode}: {r.stderr[:300]}")
    out = json.loads(r.stdout)
    if out.get("is_error") or out.get("structured_output") is None:
        raise LLMError(f"claude returned no structured output: {str(out.get('result'))[:300]}")
    return out["structured_output"]


def _strict(schema: dict) -> dict:
    """Structured outputs want additionalProperties: false on every object."""
    if not isinstance(schema, dict):
        return schema
    out = {k: _strict(v) if isinstance(v, (dict, list)) else v for k, v in schema.items()}
    if isinstance(schema.get("items"), dict):
        out["items"] = _strict(schema["items"])
    if out.get("type") == "object":
        out["additionalProperties"] = False
        out["properties"] = {k: _strict(v) for k, v in out.get("properties", {}).items()}
    return out
