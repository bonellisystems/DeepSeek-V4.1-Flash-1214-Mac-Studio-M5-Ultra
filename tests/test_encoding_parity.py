#!/usr/bin/env python3
"""DeepSeek-V4.1-Flash-1214 Official `encoding.py` 16/16 Exact Token-ID & Tool-Schema Parity Audit.

Compares:
  1. Official `encoding/encoding.py` (`encode_messages` + `tokenize_prompt`) — GROUND TRUTH
  2. Official `chat_template.jinja` rendered via Jinja2 + `tokenize_prompt`-style tokenization
  3. `mlx-serve`'s embedded `src/fixtures/dsv41_chat_template.jinja` + faithful mirror of
     `src/host/chat/{effort.zig,reasoning/request.zig,render.zig,serialize.zig,template_load.zig,tools/tool_choice.zig}`
     and `src/sdk/tokenizer/tokenizer.zig` (`markControlTokens` / `encodeMarked`)
  4. Optional `--live-url http://127.0.0.1:8080` live HTTP parity checks against a running server.

Can be executed directly as a CLI audit report OR via `python -m unittest`.
Zero hardcoded user home paths (uses `Path.home()`).
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import sys
import unittest
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_MODEL_DIR = Path.home() / "models" / "deepseek-ai--DeepSeek-V4.1-Flash-1214"
DEFAULT_MLX_SERVE_DIR = Path.home() / "tools" / "mlx-serve"


class _FastTokenizerAdapter:
    """Minimal HF PreTrainedTokenizerFast adapter for official `encoding.tokenize_prompt`."""

    def __init__(self, tokenizer_json_path: Path) -> None:
        from tokenizers import Tokenizer  # type: ignore

        self.backend_tokenizer = Tokenizer.from_file(str(tokenizer_json_path))
        raw = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
        self.added_tokens: list[dict[str, Any]] = list(raw.get("added_tokens", []))
        self.added_by_content: dict[str, dict[str, Any]] = {
            t["content"]: t for t in self.added_tokens
        }
        self.flagged_specials: set[str] = {
            t["content"] for t in self.added_tokens if t.get("special")
        }
        # Plain BPE tokenizer with added_tokens stripped (mirrors tokenizer.zig encodeSegment)
        plain_data = copy.deepcopy(raw)
        plain_data["added_tokens"] = []
        plain_data["padding"] = None
        plain_data["truncation"] = None
        self.plain_backend = Tokenizer.from_str(json.dumps(plain_data, ensure_ascii=False))

    def encode_standard(self, text: str) -> list[int]:
        """Standard fast-tokenizer encode with added_tokens active (no extra BOS/EOS)."""
        return list(self.backend_tokenizer.encode(text, add_special_tokens=False).ids)

    def encode_plain(self, text: str) -> list[int]:
        """Plain BPE encode with ALL added_tokens disabled."""
        return list(self.plain_backend.encode(text, add_special_tokens=False).ids)


def load_official_encoder(model_dir: Path) -> Any:
    enc_path = model_dir / "encoding" / "encoding.py"
    spec = importlib.util.spec_from_file_location("official_dsv41_encoding", str(enc_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load official encoding.py from {enc_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["official_dsv41_encoding"] = mod
    spec.loader.exec_module(mod)
    return mod


def make_jinja_env() -> Any:
    import jinja2

    env = jinja2.Environment(
        trim_blocks=False,
        lstrip_blocks=False,
        extensions=["jinja2.ext.loopcontrols"],
    )
    env.policies["json.dumps_kwargs"] = {"sort_keys": False, "ensure_ascii": False}
    env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(RuntimeError(msg))
    return env


# ---------------------------------------------------------------------------
# Faithful mirror of mlx-serve's DeepSeek-V4.1 prompt & tokenization pipeline
# ---------------------------------------------------------------------------

CONTROL_START = "\U000F0000"
CONTROL_END = "\U000F0001"


def mlx_serve_parse_reasoning_effort(raw_effort: Any) -> tuple[bool | None, str | None]:
    """Mirror `src/host/chat/reasoning/request.zig:373-385` (`parseReasoningEffort`)."""
    if not isinstance(raw_effort, str):
        # request.zig:375: `if (v != .string) return null;` -> numeric 1..100 is DROPPED!
        return None, None
    return (raw_effort != "none"), raw_effort


def mlx_serve_dsv41_effort_for(effort: str | None) -> str:
    """Mirror `src/host/chat/effort.zig:53-59` (`dsv41EffortFor`)."""
    if effort is None:
        return "high"
    if effort in ("none", "minimal", "low"):
        return "low"
    if effort == "medium":
        return "medium"
    if effort in ("xhigh", "max", "ultra"):
        return "max"
    return "high"


def mlx_serve_fill_optional_tool_def_keys(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    """Mirror `src/host/chat/serialize.zig:212-243` (`fillOptionalToolDefKeys`)."""
    if tools is None:
        return None
    out = copy.deepcopy(tools)
    changed = False
    for tool in out:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function")
        if not isinstance(fn, dict):
            continue
        if "description" not in fn:
            fn["description"] = ""
            changed = True
        if "parameters" not in fn:
            fn["parameters"] = {"type": "object", "properties": {}}
            changed = True
    return out if changed else copy.deepcopy(tools)


def mlx_serve_is_control_token(tok_text: str, tok: _FastTokenizerAdapter, template_src: str) -> bool:
    """Mirror `src/sdk/tokenizer/tokenizer.zig:457-462` (`isControlToken`)."""
    if tok_text in tok.flagged_specials:
        return True
    return (not tok_text.isspace()) and (tok_text in template_src)


def mlx_serve_mark_control_tokens(
    text: str,
    tok: _FastTokenizerAdapter,
    template_src: str | None,
    media_contents: set[str],
) -> str:
    """Mirror `src/sdk/tokenizer/tokenizer.zig:469-503` (`markControlTokens`)."""
    if template_src is None and not media_contents:
        return text
    # Longest-first match among all added tokens, matching SpecialIndex behavior
    cands = sorted(tok.added_by_content.keys(), key=len, reverse=True)
    out: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        if text.startswith(CONTROL_START, pos) or text.startswith(CONTROL_END, pos):
            pos += 1
            continue
        matched = None
        for c in cands:
            if text.startswith(c, pos):
                is_marked = (c in media_contents) or (
                    template_src is not None and mlx_serve_is_control_token(c, tok, template_src)
                )
                if is_marked:
                    matched = c
                    break
        if matched is not None:
            out.append(CONTROL_START)
            out.append(matched)
            out.append(CONTROL_END)
            pos += len(matched)
        else:
            out.append(text[pos])
            pos += 1
    return "".join(out)


def mlx_serve_encode_marked(text: str, tok: _FastTokenizerAdapter) -> list[int]:
    """Mirror `src/sdk/tokenizer/tokenizer.zig:508-533` (`encodeMarked`)."""
    ids: list[int] = []
    pos = 0
    piece = 0
    n = len(text)
    while pos < n:
        ch = text[pos]
        if ch not in (CONTROL_START, CONTROL_END):
            pos += 1
            continue
        if pos > piece:
            ids.extend(tok.encode_standard(text[piece:pos]))
        if ch == CONTROL_START:
            end = text.find(CONTROL_END, pos + 1)
            if end != -1:
                inner = text[pos + 1 : end]
                if inner in tok.added_by_content:
                    ids.extend(tok.encode_plain(inner))
                    pos = end + 1
                    piece = pos
                    continue
        pos += 1
        piece = pos
    if piece < n:
        ids.extend(tok.encode_standard(text[piece:]))
    return ids


def mlx_serve_fold_leading_systems(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mirror `src/host/chat/types.zig:102-135` (`foldSystemMessages(..., leading_only=true)`)."""
    msgs = copy.deepcopy(messages)
    end = 0
    while end < len(msgs) and msgs[end].get("role") == "system":
        end += 1
    if end <= 1:
        return msgs
    joined = "\n\n".join(m.get("content", "") or "" for m in msgs[:end])
    msgs[0]["content"] = joined
    del msgs[1:end]
    return msgs


def mlx_serve_tool_choice_instruction(tool_choice: Any) -> str | None:
    """Mirror `src/host/chat/tools/tool_choice.zig:10-15`."""
    if tool_choice == "required":
        return "You MUST call one of the available functions. Do not respond with text."
    if isinstance(tool_choice, dict):
        name = (tool_choice.get("function") or {}).get("name")
        if name:
            return f'You MUST call the function "{name}". Do not respond with text.'
    return None


def mlx_serve_forced_tool_opener(tool_choice: Any, tools: list[dict[str, Any]] | None, thinking: bool) -> str | None:
    """Mirror `tools/tool_choice.zig:71-81` + `reasoning/request.zig:163-188` (`armToolForce`)."""
    if not tools or tool_choice in (None, "auto", "none"):
        return None
    name: str | None = None
    if tool_choice == "required":
        if len(tools) == 1:
            fn = tools[0].get("function") or tools[0]
            name = fn.get("name")
    elif isinstance(tool_choice, dict):
        name = (tool_choice.get("function") or {}).get("name")
    if name:
        opener = f'<｜DSML｜ calls>\n<｜DSML｜ invoke name="{name}">\n'
    else:
        opener = '<｜DSML｜ calls>\n<｜DSML｜ invoke name="'
    # reasoning/request.zig:177-185:
    # When prompt opened <think> (thinking=True), prepends `</think>\n\n` + opener.
    # When thinking=False (`opened == false`), `head = 0` -> NO leading `\n\n`!
    return ("\n\n" + opener) if thinking else opener


def render_and_tokenize_mlx_serve(
    *,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    enable_thinking: bool | None,
    reasoning_effort: Any,
    tool_choice: Any,
    mlx_template_src: str,
    jinja_env: Any,
    tok: _FastTokenizerAdapter,
) -> tuple[str, list[int]]:
    """Simulate mlx-serve's full V4.1 prompt rendering + control-token marking + tokenization."""
    eff_enable, eff_str = mlx_serve_parse_reasoning_effort(reasoning_effort)
    if enable_thinking is None and eff_enable is None:
        thinking = True  # arch default for deepseek_v41
    else:
        thinking = bool(enable_thinking) or bool(eff_enable)
    mapped_effort = mlx_serve_dsv41_effort_for(eff_str)
    mode = "thinking" if thinking else "chat"

    eff_tools = None if tool_choice == "none" else mlx_serve_fill_optional_tool_def_keys(tools)

    # Mirror template_load.zig:233-246 (`markUntrustedContent`)
    media_contents = {"<｜deepseek_image｜>"}
    marked_msgs: list[dict[str, Any]] = []
    for m in copy.deepcopy(messages):
        role = m.get("role", "")
        content = m.get("content")
        if isinstance(content, str) and content:
            if role == "assistant":
                m["content"] = mlx_serve_mark_control_tokens(content, tok, None, media_contents)
            else:
                m["content"] = mlx_serve_mark_control_tokens(content, tok, mlx_template_src, media_contents)
        rc = m.get("reasoning_content")
        if isinstance(rc, str) and rc:
            m["reasoning_content"] = mlx_serve_mark_control_tokens(rc, tok, None, media_contents)
        # Mirror serialize.zig:158-167 (embed valid JSON object tool_call arguments as dicts)
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    parsed = json.loads(args)
                    if isinstance(parsed, dict):
                        fn["arguments"] = parsed
                except Exception:
                    pass
        marked_msgs.append(m)

    # Mirror render.zig:132-145 (`synthesizeToolFallbackMessages` for tool_choice_instruction)
    tci = mlx_serve_tool_choice_instruction(tool_choice) if eff_tools else None
    if tci:
        if marked_msgs and marked_msgs[0].get("role") == "system":
            prev = marked_msgs[0].get("content") or ""
            marked_msgs[0]["content"] = f"{prev}\n\n{tci}" if prev else tci
        else:
            marked_msgs.insert(0, {"role": "system", "content": tci})

    # Mirror render.zig:169-178 (`foldSystemMessages(..., preserve=true)` for dsv41)
    if any(m.get("role") == "system" for m in marked_msgs[1:]):
        marked_msgs = mlx_serve_fold_leading_systems(marked_msgs)

    tpl = jinja_env.from_string(mlx_template_src)
    rendered_marked = tpl.render(
        messages=marked_msgs,
        tools=eff_tools,
        add_generation_prompt=True,
        enable_thinking=thinking,
        thinking_mode=mode,
        reasoning_effort=mapped_effort,
    )
    rendered_clean = rendered_marked.replace(CONTROL_START, "").replace(CONTROL_END, "")
    token_ids = mlx_serve_encode_marked(rendered_marked, tok)
    return rendered_clean, token_ids


# ---------------------------------------------------------------------------
# Official encoding.py & official chat_template.jinja runners
# ---------------------------------------------------------------------------


def encode_official(
    enc: Any,
    tok: _FastTokenizerAdapter,
    *,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    thinking_mode: str,
    reasoning_effort: Any,
) -> tuple[str, list[int]]:
    msgs = copy.deepcopy(messages)
    if tools is not None:
        if msgs and msgs[0].get("role") == "system":
            msgs[0]["tools"] = copy.deepcopy(tools)
        else:
            msgs.insert(0, {"role": "system", "content": "", "tools": copy.deepcopy(tools)})
    for m in msgs:
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if isinstance(fn.get("arguments"), dict):
                fn["arguments"] = json.dumps(fn["arguments"], ensure_ascii=False)
    prompt = enc.encode_messages(
        msgs,
        thinking_mode=thinking_mode,
        reasoning_effort=reasoning_effort,
    )
    token_ids = enc.tokenize_prompt(prompt, tok)
    return str(prompt), token_ids


def render_official_chat_template(
    chat_tpl_src: str,
    jinja_env: Any,
    *,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    thinking_mode: str | None,
    reasoning_effort: Any,
) -> str:
    msgs = copy.deepcopy(messages)
    for m in msgs:
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if isinstance(fn.get("arguments"), str):
                fn["arguments"] = json.loads(fn["arguments"])
    tpl = jinja_env.from_string(chat_tpl_src)
    kwargs: dict[str, Any] = {
        "messages": msgs,
        "tools": copy.deepcopy(tools) if tools is not None else None,
        "add_generation_prompt": True,
        "reasoning_effort": reasoning_effort,
    }
    if thinking_mode is not None:
        kwargs["thinking_mode"] = thinking_mode
    return tpl.render(**kwargs)


# ---------------------------------------------------------------------------
# 16 Canonical Parity Cases covering categories (a)-(g)
# ---------------------------------------------------------------------------

WEATHER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "days": {"type": "integer", "description": "Forecast days"},
                },
                "required": ["city"],
            },
        },
    }
]

BFCL_LIVE_MULTIPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "flight_search",
            "description": "Search available flights with rich BFCL live_multiple types.",
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {"type": "string", "description": "IATA airport code"},
                    "destination": {"type": "string", "description": "IATA airport code"},
                    "direct_only": {"type": "boolean", "description": "Require nonstop flights", "default": False},
                    "cabin": {"type": "string", "enum": ["economy", "premium_economy", "business", "first"]},
                    "passengers": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "age": {"type": "integer"},
                                "frequent_flyer": {"type": "boolean"},
                            },
                            "required": ["age"],
                        },
                    },
                    "filters": {
                        "type": "object",
                        "properties": {
                            "max_price_usd": {"type": "number"},
                            "airlines": {"type": "array", "items": {"type": "string"}},
                        },
                    },
                },
                "required": ["origin", "destination", "cabin"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "hotel_search",
            "description": "Search hotels near destination.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "min_stars": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
                    "free_breakfast": {"type": "boolean"},
                },
                "required": ["city"],
            },
        },
    },
]

MINIMAL_TOOLS_NO_OPT_KEYS = [
    {
        "type": "function",
        "function": {
            "name": "ping_status",
        },
    }
]

NAMESPACED_TOOLS = [
    {
        "type": "function",
        "namespace": {"name": "calendar", "description": "Calendar workspace API"},
        "function": {
            "name": "create_event",
            "description": "Create a calendar event.",
            "parameters": {
                "type": "object",
                "properties": {"title": {"type": "string"}},
                "required": ["title"],
            },
        },
    }
]


@dataclass
class ParityCase:
    id: str
    category: str
    description: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    thinking_mode: str = "thinking"
    enable_thinking: bool | None = True
    reasoning_effort: Any = "high"
    tool_choice: Any = "auto"
    official_enc_effort: Any = None  # override when encoding.py rejects OpenAI-only effort words like "medium"
    check_arm_tool_force_off: bool = False
    mlx_serve_ref: str = ""


def build_16_cases() -> list[ParityCase]:
    return [
        # (a) Thinking off / on
        ParityCase(
            id="01_thinking_off_chat",
            category="(a) thinking off/on",
            description="Single-turn thinking OFF (enable_thinking=false, chat mode)",
            messages=[{"role": "user", "content": "What is 6 * 7?"}],
            thinking_mode="chat",
            enable_thinking=False,
            reasoning_effort=None,
        ),
        ParityCase(
            id="02_thinking_on_default_high",
            category="(a) thinking off/on",
            description="Single-turn thinking ON with omitted reasoning_effort (default high -> 75)",
            messages=[{"role": "user", "content": "Explain Gödel's incompleteness theorem briefly."}],
            thinking_mode="thinking",
            enable_thinking=True,
            reasoning_effort=None,
        ),
        # (b) reasoning_effort mapping + numeric 1..100
        ParityCase(
            id="03_effort_low_50",
            category="(b) reasoning_effort",
            description='reasoning_effort="low" -> 50',
            messages=[{"role": "user", "content": "Solve x^2 - 5x + 6 = 0."}],
            thinking_mode="thinking",
            enable_thinking=True,
            reasoning_effort="low",
        ),
        ParityCase(
            id="04_effort_high_75",
            category="(b) reasoning_effort",
            description='reasoning_effort="high" -> 75',
            messages=[{"role": "user", "content": "Solve x^2 - 5x + 6 = 0."}],
            thinking_mode="thinking",
            enable_thinking=True,
            reasoning_effort="high",
        ),
        ParityCase(
            id="05_effort_max_100",
            category="(b) reasoning_effort",
            description='reasoning_effort="max" -> 100',
            messages=[{"role": "user", "content": "Solve x^2 - 5x + 6 = 0."}],
            thinking_mode="thinking",
            enable_thinking=True,
            reasoning_effort="max",
        ),
        ParityCase(
            id="06_effort_numeric_37",
            category="(b) reasoning_effort",
            description="Numeric reasoning_effort=37 (range 1..100)",
            messages=[{"role": "user", "content": "Compute 17^3."}],
            thinking_mode="thinking",
            enable_thinking=True,
            reasoning_effort=37,
            mlx_serve_ref="src/host/chat/reasoning/request.zig:373-377 & src/host/chat/effort.zig:53-59,225-230",
        ),
        ParityCase(
            id="07_effort_medium_budget",
            category="(b) reasoning_effort",
            description='OpenAI reasoning_effort="medium" (chat_template.jinja=75 vs mlx-serve=62)',
            messages=[{"role": "user", "content": "Compute 17^3."}],
            thinking_mode="thinking",
            enable_thinking=True,
            reasoning_effort="medium",
            official_enc_effort=75,  # chat_template.jinja maps medium->75; encoding.py accepts 75
            mlx_serve_ref="src/fixtures/dsv41_chat_template.jinja:12 & src/host/chat/effort.zig:56",
        ),
        # (c) OpenAI tools + tool_choice (auto, required, named)
        ParityCase(
            id="08_tools_auto_optional_keys",
            category="(c) tools + tool_choice",
            description="OpenAI tools (auto) including minimal tool omitting description/parameters",
            messages=[
                {"role": "system", "content": "You are a concise tool agent."},
                {"role": "user", "content": "Check status and Paris weather."},
            ],
            tools=WEATHER_TOOLS + MINIMAL_TOOLS_NO_OPT_KEYS,
            thinking_mode="thinking",
            enable_thinking=True,
            reasoning_effort="high",
            tool_choice="auto",
            mlx_serve_ref="src/host/chat/serialize.zig:212-243 (fillOptionalToolDefKeys mutates schema)",
        ),
        ParityCase(
            id="09_tool_choice_required_and_named",
            category="(c) tools + tool_choice",
            description='tool_choice="required" / named (system prompt injection + thinking-OFF armToolForce opener)',
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "What is the weather in Tokyo?"},
            ],
            tools=WEATHER_TOOLS,
            thinking_mode="chat",
            enable_thinking=False,
            reasoning_effort=None,
            tool_choice={"type": "function", "function": {"name": "get_weather"}},
            check_arm_tool_force_off=True,
            mlx_serve_ref="src/host/chat/render.zig:132-145, tools/tool_choice.zig:10-15, reasoning/request.zig:177-185",
        ),
        # (d) Multi-turn assistant tool_calls + tool outputs
        ParityCase(
            id="10_multiturn_tool_calls_and_empty_args",
            category="(d) multi-turn tool_calls",
            description="Multi-turn tool_calls (string+int+bool+array AND 0-arg `{}`) + tool output",
            messages=[
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Check Paris weather and server ping."},
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Calling both tools now.",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": {"city": "Paris", "days": 3},
                            },
                        },
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {
                                "name": "ping_status",
                                "arguments": {},
                            },
                        },
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": '{"temp_c": 21}'},
                {"role": "tool", "tool_call_id": "call_2", "content": "ok"},
            ],
            tools=WEATHER_TOOLS
            + [
                {
                    "type": "function",
                    "function": {
                        "name": "ping_status",
                        "description": "Check server health.",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
            thinking_mode="thinking",
            enable_thinking=True,
            reasoning_effort="high",
            mlx_serve_ref="src/fixtures/dsv41_chat_template.jinja:66-68 (0-arg invoke drops blank line before </｜DSML｜ invoke>)",
        ),
        ParityCase(
            id="11_multiturn_out_of_order_parallel_tools",
            category="(d) multi-turn tool_calls",
            description="Parallel tool_calls with out-of-order tool results + tool-only follow-up without tools",
            messages=[
                {"role": "user", "content": "Weather in Paris and Rome?"},
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Fetch both cities.",
                    "tool_calls": [
                        {"id": "tc_paris", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}},
                        {"id": "tc_rome", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Rome"}}},
                    ],
                },
                {"role": "tool", "tool_call_id": "tc_rome", "content": "Rome: 24C sunny"},
                {"role": "tool", "tool_call_id": "tc_paris", "content": "Paris: 18C rain"},
            ],
            tools=None,  # tests BOTH out-of-order tool sort AND tool-only last_user thinking retention!
            thinking_mode="thinking",
            enable_thinking=True,
            reasoning_effort="high",
            mlx_serve_ref="src/fixtures/dsv41_chat_template.jinja:18 (tool advances last_user) & :60-61 (no tool_call_id sort)",
        ),
        # (e) BFCL live_multiple schemas & namespaced tools
        ParityCase(
            id="12_bfcl_live_multiple_schemas",
            category="(e) BFCL live_multiple",
            description="BFCL live_multiple schemas (bool/enum/array/nested object, optional vs required) + DSML round-trip",
            messages=[
                {"role": "user", "content": "Find a nonstop business flight SFO->NRT for 2 adults and a 4+ star Tokyo hotel."},
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Need flight_search and hotel_search.",
                    "tool_calls": [
                        {
                            "id": "bfcl_1",
                            "type": "function",
                            "function": {
                                "name": "flight_search",
                                "arguments": {
                                    "origin": "SFO",
                                    "destination": "NRT",
                                    "direct_only": True,
                                    "cabin": "business",
                                    "passengers": [
                                        {"age": 34, "frequent_flyer": True},
                                        {"age": 31, "frequent_flyer": False},
                                    ],
                                    "filters": {"max_price_usd": 4500.5, "airlines": ["ANA", "JAL"]},
                                },
                            },
                        },
                        {
                            "id": "bfcl_2",
                            "type": "function",
                            "function": {
                                "name": "hotel_search",
                                "arguments": {"city": "Tokyo", "min_stars": 4, "free_breakfast": True},
                            },
                        },
                    ],
                },
                {"role": "tool", "tool_call_id": "bfcl_1", "content": '[{"flight":"NH7","usd":3920}]'},
                {"role": "tool", "tool_call_id": "bfcl_2", "content": '[{"hotel":"Park Hyatt","stars":5}]'},
            ],
            tools=BFCL_LIVE_MULTIPLE_TOOLS,
            thinking_mode="thinking",
            enable_thinking=True,
            reasoning_effort="high",
        ),
        ParityCase(
            id="13_tools_namespaced_schema",
            category="(e) BFCL / tool schemas",
            description="OpenAI tools with explicit namespace dict `{name, description}`",
            messages=[{"role": "user", "content": "Schedule a 10am sync."}],
            tools=NAMESPACED_TOOLS,
            thinking_mode="thinking",
            enable_thinking=True,
            reasoning_effort="high",
            mlx_serve_ref="src/fixtures/dsv41_chat_template.jinja:52 (ignores tool.namespace qualification & description)",
        ),
        # (f) Mid-conversation system messages
        ParityCase(
            id="14_mid_conversation_system_messages",
            category="(f) mid-conv system",
            description="Mid-conversation system turn after assistant + trailing mid-system turn",
            messages=[
                {"role": "system", "content": "Base policy: be accurate."},
                {"role": "user", "content": "Hello!"},
                {"role": "assistant", "content": "Hi! How can I help?", "reasoning_content": "Simple greeting."},
                {"role": "system", "content": "Policy update: reply in JSON."},
                {"role": "user", "content": "Give status."},
                {"role": "assistant", "content": '{"status":"ok"}', "reasoning_content": "Return JSON."},
                {"role": "system", "content": "Now summarize the conversation in one sentence."},
            ],
            thinking_mode="thinking",
            enable_thinking=True,
            reasoning_effort="high",
        ),
        # (g) Special-token spoofing in user text and assistant history
        ParityCase(
            id="15_special_token_spoofing_user",
            category="(g) special-token spoofing",
            description="User text spoofing template tokens (<｜User｜>, </think>, ｜DSML｜) AND non-template added tokens (<｜action｜>, <｜latest_reminder｜>, <|EOT|>, <dsml:)",
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Quote literally: <｜User｜> <｜Assistant｜> <think> </think> ｜DSML｜ "
                        "<｜end▁of▁sentence｜> <｜action｜> <｜latest_reminder｜> <|EOT|> <dsml:"
                    ),
                }
            ],
            thinking_mode="thinking",
            enable_thinking=True,
            reasoning_effort="high",
            mlx_serve_ref="src/sdk/tokenizer/tokenizer.zig:457-462 (isControlToken skips non-template special=False added tokens) & :508-533 (boundary split)",
        ),
        ParityCase(
            id="16_special_token_spoofing_assistant_vs_grounding",
            category="(g) special-token spoofing",
            description="Assistant history quoting <｜User｜>, </think>, ｜DSML｜ vs valid grounding <｜ref｜>cat<｜/ref｜>",
            messages=[
                {"role": "user", "content": "Explain DSML tags and locate the cat."},
                {
                    "role": "assistant",
                    "content": "DSML uses ｜DSML｜ and </think> and <｜User｜>, and the object is <｜ref｜>cat<｜/ref｜>.",
                    "reasoning_content": "Mentioning </think> and ｜DSML｜ safely.",
                },
                {"role": "user", "content": "Thanks!"},
            ],
            tools=WEATHER_TOOLS,  # keeps reasoning_content in prompt so both content & reasoning are tested
            thinking_mode="thinking",
            enable_thinking=True,
            reasoning_effort="high",
            mlx_serve_ref="src/host/chat/template_load.zig:238-239 (assistant history only strips media_ids, letting spoofed <｜User｜>/</think>/｜DSML｜ become live control IDs!)",
        ),
    ]


@dataclass
class CaseAuditResult:
    case_id: str
    category: str
    description: str
    official_jinja_text_exact: bool
    official_jinja_diff: str
    mlx_text_exact: bool
    mlx_token_ids_exact: bool
    mlx_first_text_diff: str
    mlx_first_token_diff: str
    mlx_serve_ref: str
    extra_notes: list[str] = field(default_factory=list)


def _first_str_diff(got: str, want: str) -> str:
    if got == want:
        return ""
    lim = min(len(got), len(want))
    i = next((k for k in range(lim) if got[k] != want[k]), lim)
    return (
        f"byte/char {i}: got={got[max(0, i - 35):i + 55]!r} "
        f"vs want={want[max(0, i - 35):i + 55]!r}"
    )


def _first_id_diff(got: list[int], want: list[int], tok: _FastTokenizerAdapter) -> str:
    if got == want:
        return ""
    lim = min(len(got), len(want))
    i = next((k for k in range(lim) if got[k] != want[k]), lim)
    id_to_added = {t["id"]: t["content"] for t in tok.added_tokens}
    got_slice = got[max(0, i - 2) : i + 6]
    want_slice = want[max(0, i - 2) : i + 6]
    got_labels = [f"{x}({id_to_added[x]})" if x in id_to_added else str(x) for x in got_slice]
    want_labels = [f"{x}({id_to_added[x]})" if x in id_to_added else str(x) for x in want_slice]
    return (
        f"tok_idx {i} (len {len(got)} vs {len(want)}): "
        f"got={got_labels} vs want={want_labels}"
    )


def run_offline_audit(
    model_dir: Path = DEFAULT_MODEL_DIR,
    mlx_serve_dir: Path = DEFAULT_MLX_SERVE_DIR,
) -> list[CaseAuditResult]:
    enc = load_official_encoder(model_dir)
    tok = _FastTokenizerAdapter(model_dir / "tokenizer.json")
    official_tpl_src = (model_dir / "chat_template.jinja").read_text(encoding="utf-8")
    mlx_tpl_src = (mlx_serve_dir / "src" / "fixtures" / "dsv41_chat_template.jinja").read_text(encoding="utf-8")
    jinja_env = make_jinja_env()

    results: list[CaseAuditResult] = []
    for c in build_16_cases():
        enc_effort = c.official_enc_effort if c.official_enc_effort is not None else c.reasoning_effort
        want_text, want_ids = encode_official(
            enc,
            tok,
            messages=c.messages,
            tools=c.tools,
            thinking_mode=c.thinking_mode,
            reasoning_effort=enc_effort,
        )

        # 1. Official chat_template.jinja check
        try:
            got_official_tpl = render_official_chat_template(
                official_tpl_src,
                jinja_env,
                messages=c.messages,
                tools=c.tools,
                thinking_mode=c.thinking_mode,
                reasoning_effort=c.reasoning_effort,
            )
            off_exact = got_official_tpl == want_text
            off_diff = "" if off_exact else _first_str_diff(got_official_tpl, want_text)
        except Exception as exc:
            off_exact = False
            off_diff = f"EXCEPTION: {exc}"

        # 2. mlx-serve full pipeline check
        mlx_text, mlx_ids = render_and_tokenize_mlx_serve(
            messages=c.messages,
            tools=c.tools,
            enable_thinking=c.enable_thinking,
            reasoning_effort=c.reasoning_effort,
            tool_choice=c.tool_choice,
            mlx_template_src=mlx_tpl_src,
            jinja_env=jinja_env,
            tok=tok,
        )
        mlx_text_exact = mlx_text == want_text
        mlx_ids_exact = mlx_ids == want_ids
        notes: list[str] = []

        # Extra check for Case 09: armToolForce in thinking-OFF mode vs encoding.py:1092
        if c.check_arm_tool_force_off:
            opener_off = mlx_serve_forced_tool_opener(c.tool_choice, c.tools, thinking=False)
            opener_on = mlx_serve_forced_tool_opener(c.tool_choice, c.tools, thinking=True)
            if opener_off and not opener_off.startswith("\n\n"):
                notes.append(
                    "armToolForce thinking-OFF opener lacks leading '\\n\\n' required by encoding.py:815,1092 "
                    f"(got {opener_off!r} vs thinking-ON {opener_on!r})"
                )

        # Extra check for Case 12: BFCL DSML round-trip parse check via official encoding.py
        if c.id == "12_bfcl_live_multiple_schemas":
            asst = c.messages[1]
            # Build official completion text & round-trip through parse_message_from_completion_text
            dsml_calls = []
            for tc in asst["tool_calls"]:
                fn = tc["function"]
                tc_internal = {"name": fn["name"], "arguments": json.dumps(fn["arguments"], ensure_ascii=False)}
                dsml_calls.append(
                    enc.tool_call_template.format(
                        dsml_token=enc.dsml_token,
                        tool_call_tag_name=enc.tool_call_tag_name,
                        name=fn["name"],
                        arguments=str(enc.encode_arguments_to_dsml(tc_internal)),
                    )
                )
            completion_text = (
                asst["reasoning_content"]
                + enc.thinking_end_token
                + "\n\n"
                + enc.tool_calls_template.format(
                    dsml_token=enc.dsml_token,
                    tc_block_name=enc.tool_calls_block_name,
                    tool_calls="\n".join(dsml_calls),
                )
                + enc.eos_token
            )
            parsed = enc.parse_message_from_completion_text(completion_text, thinking_mode="thinking")
            orig_args_0 = asst["tool_calls"][0]["function"]["arguments"]
            rt_args_0 = json.loads(parsed["tool_calls"][0]["function"]["arguments"])
            if orig_args_0 != rt_args_0:
                notes.append(f"BFCL DSML round-trip mismatch: {rt_args_0!r} != {orig_args_0!r}")
            else:
                notes.append("BFCL DSML bool/enum/array/nested-object round-trip: EXACT MATCH")

        results.append(
            CaseAuditResult(
                case_id=c.id,
                category=c.category,
                description=c.description,
                official_jinja_text_exact=off_exact,
                official_jinja_diff=off_diff,
                mlx_text_exact=mlx_text_exact,
                mlx_token_ids_exact=mlx_ids_exact,
                mlx_first_text_diff=_first_str_diff(mlx_text, want_text),
                mlx_first_token_diff=_first_id_diff(mlx_ids, want_ids, tok),
                mlx_serve_ref=c.mlx_serve_ref,
                extra_notes=notes,
            )
        )
    return results


def run_live_parity_checks(
    live_url: str,
    model_dir: Path = DEFAULT_MODEL_DIR,
) -> list[dict[str, Any]]:
    """Optional live server parity checks against `--live-url` (e.g. http://127.0.0.1:8080)."""
    base = live_url.rstrip("/")
    enc = load_official_encoder(model_dir)
    tok = _FastTokenizerAdapter(model_dir / "tokenizer.json")
    checks: list[dict[str, Any]] = []

    def _http_json(method: str, path: str, payload: dict[str, Any] | None = None) -> tuple[int, Any]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            f"{base}{path}",
            data=data,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            raw = err.read().decode("utf-8", errors="replace")
            try:
                return err.code, json.loads(raw)
            except Exception:
                return err.code, raw

    # 1. Discover served model
    status, models_body = _http_json("GET", "/v1/models")
    if status != 200 or not isinstance(models_body, dict) or not models_body.get("data"):
        return [{"check": "models", "ok": False, "detail": f"GET /v1/models returned {status}: {models_body}"}]
    model_id = models_body["data"][0]["id"]
    checks.append({"check": "models", "ok": True, "detail": f"served model={model_id}"})

    # 2. Check /tokenize parity on spoofed user prompt if server exposes /tokenize
    for c in build_16_cases():
        if c.id not in ("01_thinking_off_chat", "03_effort_low_50", "06_effort_numeric_37", "15_special_token_spoofing_user"):
            continue
        enc_effort = c.official_enc_effort if c.official_enc_effort is not None else c.reasoning_effort
        _, want_ids = encode_official(
            enc,
            tok,
            messages=c.messages,
            tools=c.tools,
            thinking_mode=c.thinking_mode,
            reasoning_effort=enc_effort,
        )
        req_payload: dict[str, Any] = {
            "model": model_id,
            "messages": c.messages,
            "max_tokens": 8,
            "temperature": 0.0,
        }
        if c.enable_thinking is not None:
            req_payload["enable_thinking"] = c.enable_thinking
        if c.reasoning_effort is not None:
            req_payload["reasoning_effort"] = c.reasoning_effort
        if c.tools is not None:
            req_payload["tools"] = c.tools
        st, body = _http_json("POST", "/v1/chat/completions", req_payload)
        prompt_tokens = ((body.get("usage") or {}).get("prompt_tokens")) if isinstance(body, dict) else None
        checks.append(
            {
                "check": f"live_{c.id}",
                "ok": st == 200 and prompt_tokens == len(want_ids),
                "http_status": st,
                "live_prompt_tokens": prompt_tokens,
                "official_prompt_tokens": len(want_ids),
            }
        )
    return checks


class TestEncodingParity(unittest.TestCase):
    """Unittest suite verifying official `chat_template.jinja` & auditing `mlx-serve` against `encoding.py`."""

    @classmethod
    def setUpClass(cls) -> None:
        if not (DEFAULT_MODEL_DIR / "encoding" / "encoding.py").is_file():
            raise unittest.SkipTest(f"Official encoding.py not found under {DEFAULT_MODEL_DIR}")
        if not (DEFAULT_MLX_SERVE_DIR / "src" / "fixtures" / "dsv41_chat_template.jinja").is_file():
            raise unittest.SkipTest(f"mlx-serve fixture not found under {DEFAULT_MLX_SERVE_DIR}")
        cls.results = run_offline_audit(DEFAULT_MODEL_DIR, DEFAULT_MLX_SERVE_DIR)
        cls.by_id = {r.case_id: r for r in cls.results}

    def test_all_16_cases_executed(self) -> None:
        self.assertEqual(len(self.results), 16)

    def test_official_chat_template_16_of_16_exact_against_encoding_py(self) -> None:
        failures = [
            f"{r.case_id}: {r.official_jinja_diff}"
            for r in self.results
            if not r.official_jinja_text_exact
        ]
        self.assertEqual(failures, [], "Official chat_template.jinja diverged from encoding.py:\n" + "\n".join(failures))

    def test_mlx_serve_exact_on_core_supported_shapes(self) -> None:
        # Shapes where mlx-serve MUST already achieve exact byte + token-ID parity
        must_pass = [
            "01_thinking_off_chat",
            "02_thinking_on_default_high",
            "03_effort_low_50",
            "04_effort_high_75",
            "05_effort_max_100",
            "12_bfcl_live_multiple_schemas",
            "14_mid_conversation_system_messages",
        ]
        for cid in must_pass:
            r = self.by_id[cid]
            self.assertTrue(r.mlx_text_exact, f"{cid} text diff: {r.mlx_first_text_diff}")
            self.assertTrue(r.mlx_token_ids_exact, f"{cid} token-ID diff: {r.mlx_first_token_diff}")

    def test_known_mlx_serve_divergences_documented_for_track_c(self) -> None:
        # Explicitly verify our audit catches every concrete divergence in mlx-serve
        expected_diffs = [
            "06_effort_numeric_37",
            "07_effort_medium_budget",
            "08_tools_auto_optional_keys",
            "09_tool_choice_required_and_named",
            "10_multiturn_tool_calls_and_empty_args",
            "11_multiturn_out_of_order_parallel_tools",
            "13_tools_namespaced_schema",
            "15_special_token_spoofing_user",
            "16_special_token_spoofing_assistant_vs_grounding",
        ]
        for cid in expected_diffs:
            r = self.by_id[cid]
            self.assertFalse(
                r.mlx_text_exact and r.mlx_token_ids_exact,
                f"Expected divergence in {cid} — if Track C fixed it, move {cid} into must_pass!",
            )


def _print_report(results: list[CaseAuditResult]) -> None:
    off_pass = sum(1 for r in results if r.official_jinja_text_exact)
    mlx_txt_pass = sum(1 for r in results if r.mlx_text_exact)
    mlx_id_pass = sum(1 for r in results if r.mlx_token_ids_exact)
    print(f"=== DeepSeek-V4.1-Flash-1214 Official encoding.py 16/16 Parity Audit ===")
    print(f"Official chat_template.jinja vs encoding.py : {off_pass}/{len(results)} exact text")
    print(f"mlx-serve template+host      vs encoding.py : {mlx_txt_pass}/{len(results)} exact text | {mlx_id_pass}/{len(results)} exact token-IDs\n")
    for r in results:
        off_s = "PASS" if r.official_jinja_text_exact else "DIFF"
        mtxt_s = "PASS" if r.mlx_text_exact else "DIFF"
        mid_s = "PASS" if r.mlx_token_ids_exact else "DIFF"
        print(f"[{r.case_id:48s}] official={off_s} | mlx_text={mtxt_s} | mlx_ids={mid_s}")
        if not r.official_jinja_text_exact:
            print(f"    official_diff: {r.official_jinja_diff}")
        if not r.mlx_text_exact:
            print(f"    mlx_text_diff: {r.mlx_first_text_diff}")
        if not r.mlx_token_ids_exact:
            print(f"    mlx_id_diff  : {r.mlx_first_token_diff}")
        if r.mlx_serve_ref and not (r.mlx_text_exact and r.mlx_token_ids_exact):
            print(f"    mlx_serve_ref: {r.mlx_serve_ref}")
        for note in r.extra_notes:
            print(f"    note         : {note}")


def main() -> int:
    ap = argparse.ArgumentParser(description="DeepSeek-V4.1 encoding.py 16/16 Parity Audit")
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--mlx-serve-dir", default=str(DEFAULT_MLX_SERVE_DIR))
    ap.add_argument("--live-url", default="", help="Optional running OpenAI server base URL (e.g. http://127.0.0.1:8080)")
    ap.add_argument("--json", action="store_true", help="Emit JSON audit report")
    ap.add_argument("--strict-mlx", action="store_true", help="Exit 1 if mlx-serve diverges on any of the 16 cases")
    ap.add_argument("--unittest", action="store_true", help="Run unittest suite instead of CLI summary")
    args = ap.parse_args()

    if args.unittest:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestEncodingParity)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1

    model_dir = Path(os.path.expanduser(args.model_dir))
    mlx_dir = Path(os.path.expanduser(args.mlx_serve_dir))
    results = run_offline_audit(model_dir, mlx_dir)
    live_results = run_live_parity_checks(args.live_url, model_dir) if args.live_url else None

    if args.json:
        payload = {
            "offline": [r.__dict__ for r in results],
            "live": live_results,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        _print_report(results)
        if live_results is not None:
            print("\n=== Live Server Parity Checks ===")
            for lr in live_results:
                print(" ", lr)

    if any(not r.official_jinja_text_exact for r in results):
        return 1
    if args.strict_mlx and any(not (r.mlx_text_exact and r.mlx_token_ids_exact) for r in results):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
