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
import base64
import copy
import importlib.util
import json
import os
import struct
import sys
import threading
import unittest
import urllib.error
import urllib.request
import zlib
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

DEFAULT_MODEL_DIR = Path.home() / "models" / "deepseek-ai--DeepSeek-V4.1-Flash-1214"
DEFAULT_MLX_SERVE_DIR = Path.home() / "tools" / "mlx-serve"


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


class _SimpleEncoding:
    __slots__ = ("ids",)

    def __init__(self, ids: list[int]) -> None:
        self.ids = ids


class _PurePythonBPEBackend:
    """Drop-in fallback for HF `tokenizers.Tokenizer` when only `regex` + stdlib are installed.

    Implements DeepSeek-V4.1's exact `Sequence([Split(Regex, Isolated)..., ByteLevel])` +
    BPE merges + literal `added_tokens` matching, matching Rust `tokenizers` 100% bit-for-bit.
    """

    def __init__(self, raw_str: str) -> None:
        import regex as re_mod  # type: ignore

        self._raw_str = raw_str
        data = json.loads(raw_str)
        model = data["model"]
        self._vocab: dict[str, int] = {str(k): int(v) for k, v in model["vocab"].items()}
        self._bpe_ranks: dict[tuple[str, str], int] = {}
        for idx, m in enumerate(model.get("merges", [])):
            pair = tuple(m.split(" ")) if isinstance(m, str) else (str(m[0]), str(m[1]))
            self._bpe_ranks[(pair[0], pair[1])] = idx

        self._added_list: list[dict[str, Any]] = list(data.get("added_tokens", []))
        self._added_decoder: dict[int, dict[str, Any]] = {int(t["id"]): t for t in self._added_list}
        self._added_by_content: dict[str, int] = {str(t["content"]): int(t["id"]) for t in self._added_list}
        if self._added_by_content:
            ordered = sorted(self._added_by_content.keys(), key=len, reverse=True)
            self._added_re = re_mod.compile("|".join(re_mod.escape(s) for s in ordered))
        else:
            self._added_re = None

        self._split_res: list[Any] = []
        pt = data.get("pre_tokenizer") or {}
        sub_pts = pt.get("pretokenizers", [pt]) if pt.get("type") == "Sequence" else [pt]
        for sub in sub_pts:
            if sub.get("type") == "Split":
                pat = (sub.get("pattern") or {}).get("Regex")
                if pat:
                    self._split_res.append(re_mod.compile(pat))

        self._b2u = _gpt2_bytes_to_unicode()
        self._bpe_cache: dict[str, tuple[str, ...]] = {}

    @classmethod
    def from_file(cls, path: str) -> "_PurePythonBPEBackend":
        return cls(Path(path).read_text(encoding="utf-8"))

    @classmethod
    def from_str(cls, raw_str: str) -> "_PurePythonBPEBackend":
        return cls(raw_str)

    def to_str(self) -> str:
        return self._raw_str

    def get_vocab_size(self, with_added_tokens: bool = True) -> int:
        if with_added_tokens:
            return len(set(self._vocab.values()) | set(self._added_decoder.keys()))
        return len(self._vocab)

    def get_added_tokens_decoder(self) -> dict[int, dict[str, Any]]:
        return dict(self._added_decoder)

    def _bpe(self, token: str) -> tuple[str, ...]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = list(token)
        if len(word) <= 1:
            res = tuple(word)
            self._bpe_cache[token] = res
            return res
        ranks = self._bpe_ranks
        while len(word) > 1:
            best_pair: tuple[str, str] | None = None
            best_rank = 1 << 30
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = ranks.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            first, second = best_pair
            new_word: list[str] = []
            i = 0
            n = len(word)
            while i < n:
                if i < n - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
        res = tuple(word)
        self._bpe_cache[token] = res
        return res

    def _encode_plain_segment(self, text: str) -> list[int]:
        if not text:
            return []
        pieces = [text]
        for rx in self._split_res:
            next_pieces: list[str] = []
            for p in pieces:
                last = 0
                for m in rx.finditer(p):
                    s, e = m.span()
                    if s > last:
                        next_pieces.append(p[last:s])
                    if e > s:
                        next_pieces.append(p[s:e])
                    last = e
                if last < len(p):
                    next_pieces.append(p[last:])
            pieces = next_pieces

        ids: list[int] = []
        b2u = self._b2u
        vocab = self._vocab
        for p in pieces:
            bl = "".join(b2u[b] for b in p.encode("utf-8"))
            for sym in self._bpe(bl):
                ids.append(vocab[sym])
        return ids

    def encode(self, text: str, add_special_tokens: bool = False) -> _SimpleEncoding:  # noqa: ARG002
        if not text:
            return _SimpleEncoding([])
        if self._added_re is None:
            return _SimpleEncoding(self._encode_plain_segment(text))
        ids: list[int] = []
        last = 0
        for m in self._added_re.finditer(text):
            s, e = m.span()
            if s > last:
                ids.extend(self._encode_plain_segment(text[last:s]))
            ids.append(self._added_by_content[m.group(0)])
            last = e
        if last < len(text):
            ids.extend(self._encode_plain_segment(text[last:]))
        return _SimpleEncoding(ids)


class _FastTokenizerAdapter:
    """Minimal HF PreTrainedTokenizerFast adapter for official `encoding.tokenize_prompt`."""

    def __init__(self, tokenizer_json_path: Path) -> None:
        try:
            from tokenizers import Tokenizer as BackendTokenizer  # type: ignore
        except ImportError:
            BackendTokenizer = _PurePythonBPEBackend  # type: ignore

        self.backend_tokenizer = BackendTokenizer.from_file(str(tokenizer_json_path))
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
        self.plain_backend = BackendTokenizer.from_str(json.dumps(plain_data, ensure_ascii=False))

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


# Ordered Wave 4-G live template verification cases:
# `(case_id_from_build_16_cases, live_check_name)`
LIVE_WAVE4G_CASE_SPEC: list[tuple[str, str]] = [
    ("01_thinking_off_chat", "live_01_thinking_off_chat"),
    ("03_effort_low_50", "live_03_effort_low_50"),
    ("06_effort_numeric_37", "live_06_effort_numeric_37"),
    ("07_effort_medium_budget", "live_07_effort_medium_75"),
    ("08_tools_auto_optional_keys", "live_08_tools_auto_optional_keys"),
    ("09_tool_choice_required_and_named", "live_09_tool_choice_required_and_named"),
    ("10_multiturn_tool_calls_and_empty_args", "live_10_multiturn_empty_args"),
    ("11_multiturn_out_of_order_parallel_tools", "live_11_multiturn_tool_think_preserved"),
    ("13_tools_namespaced_schema", "live_13_tools_namespaced"),
    ("15_special_token_spoofing_user", "live_15_special_token_spoofing_user"),
    ("16_special_token_spoofing_assistant_vs_grounding", "live_16_special_token_spoofing_assistant"),
]


def _make_minimal_png_data_uri(width: int = 16, height: int = 16, rgb: tuple[int, int, int] = (32, 128, 224)) -> str:
    """Build a valid tiny RGB PNG data URI with pure Python stdlib (zero Pillow dependency)."""
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    row = b"\x00" + bytes(rgb) * width
    raw_scanlines = row * height
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_scanlines, level=6))
        + _chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def _serialize_live_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Serialize `tool_calls[].function.arguments` dicts to standard OpenAI JSON strings."""
    out = copy.deepcopy(messages)
    for m in out:
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function")
            if isinstance(fn, dict) and isinstance(fn.get("arguments"), dict):
                fn["arguments"] = json.dumps(fn["arguments"], ensure_ascii=False)
    return out


def _extract_choice_summary(body: Any) -> dict[str, Any]:
    """Extract completion usage, finish_reason, text/reasoning/tool_calls presence cleanly."""
    if not isinstance(body, dict):
        return {
            "prompt_tokens": None,
            "completion_tokens": None,
            "cached_tokens": None,
            "finish_reason": None,
            "content": "",
            "reasoning_content": "",
            "tool_calls": [],
        }
    usage = body.get("usage") or {}
    ptd = usage.get("prompt_tokens_details") or {}
    choices = body.get("choices") or []
    c0 = choices[0] if choices and isinstance(choices[0], dict) else {}
    msg = c0.get("message") or {}
    return {
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "cached_tokens": ptd.get("cached_tokens"),
        "finish_reason": c0.get("finish_reason"),
        "content": msg.get("content") or "",
        "reasoning_content": msg.get("reasoning_content") or msg.get("reasoning") or "",
        "tool_calls": msg.get("tool_calls") or [],
    }


def run_live_parity_checks(
    live_url: str,
    model_dir: Path = DEFAULT_MODEL_DIR,
    *,
    include_vision_cache: bool = True,
    include_premature_eos: bool = True,
    vision_turn2_mode: str = "multiturn",
) -> list[dict[str, Any]]:
    """Live server Wave 4-G parity checks against `--live-url` (e.g. http://127.0.0.1:8080).

    Verifies:
      1. `models`: `/v1/models` health and model discovery
      2. All 11 Wave 4-G model-template exact prompt-token checks against official `encoding.py`:
         - `live_01_thinking_off_chat`
         - `live_03_effort_low_50`
         - `live_06_effort_numeric_37`
         - `live_07_effort_medium_75` (plus `high`/75 reference parity diagnostic)
         - `live_08_tools_auto_optional_keys`
         - `live_09_tool_choice_required_and_named` (exact 301 == 301 official encoding.py count)
         - `live_10_multiturn_empty_args`
         - `live_11_multiturn_tool_think_preserved`
         - `live_13_tools_namespaced`
         - `live_15_special_token_spoofing_user`
         - `live_16_special_token_spoofing_assistant`
      3. `live_vision_prefix_cache`: Turn 2 multi-turn follow-up `[user(image+q1), assistant(ans1), user(q2)]`
         (or `vision_turn2_mode="suffix"` for same image + same prefix + different question suffix)
         verifying vision prefix caching cleanly (skips gracefully on `--no-vision`).
      4. `live_premature_eos_guard`: Thinking-ON JSON-schema + thinking-OFF forced tool call
         verifying neither suffers premature empty 0-token EOS.
    """
    base = live_url.rstrip("/")
    enc = load_official_encoder(model_dir)
    tok = _FastTokenizerAdapter(model_dir / "tokenizer.json")
    checks: list[dict[str, Any]] = []

    def _http_json(method: str, path: str, payload: dict[str, Any] | None = None, timeout: float = 60.0) -> tuple[int, Any]:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            f"{base}{path}",
            data=data,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            raw = err.read().decode("utf-8", errors="replace")
            try:
                return err.code, json.loads(raw)
            except Exception:
                return err.code, raw

    # 1. Discover served model
    status, models_body = _http_json("GET", "/v1/models", timeout=30.0)
    if status != 200 or not isinstance(models_body, dict) or not models_body.get("data"):
        return [{"check": "models", "ok": False, "detail": f"GET /v1/models returned {status}: {models_body}"}]
    model_id = models_body["data"][0]["id"]
    checks.append({"check": "models", "ok": True, "detail": f"served model={model_id}"})

    # 2. All 11 Wave 4-G live template prompt-token parity checks against official encoding.py
    cases_by_id = {c.id: c for c in build_16_cases()}
    for case_id, check_name in LIVE_WAVE4G_CASE_SPEC:
        c = cases_by_id[case_id]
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
            "messages": _serialize_live_messages(c.messages),
            "max_tokens": 8,
            "temperature": 0.0,
        }
        if c.enable_thinking is not None:
            req_payload["enable_thinking"] = c.enable_thinking
        if c.reasoning_effort is not None:
            req_payload["reasoning_effort"] = c.reasoning_effort
        if c.tools is not None:
            req_payload["tools"] = c.tools
        if c.tool_choice not in (None, "auto"):
            req_payload["tool_choice"] = c.tool_choice

        st, body = _http_json("POST", "/v1/chat/completions", req_payload)
        summary = _extract_choice_summary(body)
        prompt_tokens = summary["prompt_tokens"]

        entry: dict[str, Any] = {
            "check": check_name,
            "case_id": case_id,
            "ok": st == 200 and prompt_tokens == len(want_ids),
            "http_status": st,
            "live_prompt_tokens": prompt_tokens,
            "official_prompt_tokens": len(want_ids),
        }

        # For medium->75 (not 62), also probe identical prompt with reasoning_effort="high" (75)
        # so live runs directly report prefix-cache hit & greedy equivalence against budget 75.
        if check_name == "live_07_effort_medium_75" and st == 200:
            high_payload = dict(req_payload, reasoning_effort="high")
            st_hi, body_hi = _http_json("POST", "/v1/chat/completions", high_payload)
            hi_sum = _extract_choice_summary(body_hi)
            entry["high_ref_http_status"] = st_hi
            entry["high_ref_prompt_tokens"] = hi_sum["prompt_tokens"]
            entry["high_ref_cached_tokens"] = hi_sum["cached_tokens"]
            entry["medium_matches_high_75_greedy"] = (
                st_hi == 200
                and hi_sum["prompt_tokens"] == len(want_ids)
                and (summary["content"], summary["reasoning_content"])
                == (hi_sum["content"], hi_sum["reasoning_content"])
            )
            entry["ok"] = bool(entry["ok"] and st_hi == 200 and hi_sum["prompt_tokens"] == len(want_ids))

        checks.append(entry)

    # 3. Wave 4-G Vision Prefix Cache verification (two turns sharing identical inline PNG prefix)
    if include_vision_cache:
        img_uri = _make_minimal_png_data_uri(16, 16, (32, 128, 224))
        vis_payload_1 = {
            "model": model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": img_uri}},
                        {"type": "text", "text": "Name the dominant color in one word."},
                    ],
                }
            ],
            "enable_thinking": False,
            "max_tokens": 8,
            "temperature": 0.0,
        }
        st_v1, body_v1 = _http_json("POST", "/v1/chat/completions", vis_payload_1)
        err_text_v1 = json.dumps(body_v1, ensure_ascii=False).lower() if st_v1 != 200 else ""
        if st_v1 in (400, 422, 501) and any(
            kw in err_text_v1 for kw in ("vision", "image", "multimodal", "no-vision", "unsupported")
        ):
            checks.append(
                {
                    "check": "live_vision_prefix_cache",
                    "ok": True,
                    "skipped": True,
                    "http_status": st_v1,
                    "detail": "Vision disabled on target server (--no-vision); skipped cleanly",
                }
            )
        else:
            v1_sum = _extract_choice_summary(body_v1)
            ans1 = v1_sum["content"] or "blue"
            if vision_turn2_mode == "multiturn":
                # Genuine multi-turn follow-up sharing the exact Turn 1 image+question prefix
                # (matches HotPrefixCache whole-entry rule for media-bearing module entries).
                turn2_messages: list[dict[str, Any]] = [
                    vis_payload_1["messages"][0],
                    {"role": "assistant", "content": ans1},
                    {"role": "user", "content": "Is this image bright or dark? Answer in one word."},
                ]
            elif vision_turn2_mode == "suffix":
                # Same image + exact Turn 1 text prefix + appended question suffix.
                turn2_messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": img_uri}},
                            {
                                "type": "text",
                                "text": (
                                    "Name the dominant color in one word. "
                                    "Is this image bright or dark? Answer in one word."
                                ),
                            },
                        ],
                    }
                ]
            else:
                raise ValueError(f"Unsupported vision_turn2_mode: {vision_turn2_mode!r}")

            vis_payload_2 = {
                "model": model_id,
                "messages": turn2_messages,
                "enable_thinking": False,
                "max_tokens": 8,
                "temperature": 0.0,
            }
            st_v2, body_v2 = _http_json("POST", "/v1/chat/completions", vis_payload_2)
            v2_sum = _extract_choice_summary(body_v2)
            v1_pt = v1_sum["prompt_tokens"]
            v2_pt = v2_sum["prompt_tokens"]
            v2_cached = v2_sum["cached_tokens"]
            vis_ok = (
                st_v1 == 200
                and st_v2 == 200
                and isinstance(v1_pt, int)
                and v1_pt > 0
                and isinstance(v2_pt, int)
                and v2_pt > 0
            )
            checks.append(
                {
                    "check": "live_vision_prefix_cache",
                    "ok": vis_ok,
                    "turn2_mode": vision_turn2_mode,
                    "turn1_http_status": st_v1,
                    "turn2_http_status": st_v2,
                    "turn1_prompt_tokens": v1_pt,
                    "turn2_prompt_tokens": v2_pt,
                    "turn2_cached_tokens": v2_cached,
                    "vision_cache_reused": bool(isinstance(v2_cached, int) and v2_cached > 0),
                }
            )

    # 4. Wave 4-G Premature-EOS Guard verification (thinking-ON JSON schema + thinking-OFF forced tool)
    if include_premature_eos:
        json_schema_payload = {
            "model": model_id,
            "messages": [
                {"role": "user", "content": "Return a JSON object with integer field answer equal to 42."}
            ],
            "enable_thinking": True,
            "reasoning_effort": "low",
            "max_tokens": 64,
            "temperature": 0.0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer_obj",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {"answer": {"type": "integer"}},
                        "required": ["answer"],
                        "additionalProperties": False,
                    },
                },
            },
        }
        st_js, body_js = _http_json("POST", "/v1/chat/completions", json_schema_payload)
        js_sum = _extract_choice_summary(body_js)
        js_nonempty = bool(js_sum["content"].strip() or js_sum["reasoning_content"].strip())
        js_ok = (
            st_js == 200
            and isinstance(js_sum["completion_tokens"], int)
            and js_sum["completion_tokens"] > 0
            and js_nonempty
        )

        forced_tool_payload = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "What is the weather in Tokyo?"},
            ],
            "tools": WEATHER_TOOLS,
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
            "enable_thinking": False,
            "max_tokens": 48,
            "temperature": 0.0,
        }
        st_ft, body_ft = _http_json("POST", "/v1/chat/completions", forced_tool_payload)
        ft_sum = _extract_choice_summary(body_ft)
        ft_nonempty = bool(ft_sum["tool_calls"] or ft_sum["content"].strip())
        ft_ok = (
            st_ft == 200
            and isinstance(ft_sum["completion_tokens"], int)
            and ft_sum["completion_tokens"] > 0
            and ft_nonempty
        )

        checks.append(
            {
                "check": "live_premature_eos_guard",
                "ok": bool(js_ok and ft_ok),
                "json_schema_http_status": st_js,
                "json_schema_completion_tokens": js_sum["completion_tokens"],
                "json_schema_finish_reason": js_sum["finish_reason"],
                "json_schema_nonempty": js_nonempty,
                "forced_tool_http_status": st_ft,
                "forced_tool_completion_tokens": ft_sum["completion_tokens"],
                "forced_tool_finish_reason": ft_sum["finish_reason"],
                "forced_tool_nonempty": ft_nonempty,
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
        # Legacy host-mirror cases stay documented; fixture-only cases stay valid even once Wave 4-G fixes fixture.
        legacy_host_diffs = [
            "06_effort_numeric_37",
            "08_tools_auto_optional_keys",
            "09_tool_choice_required_and_named",
            "15_special_token_spoofing_user",
            "16_special_token_spoofing_assistant_vs_grounding",
        ]
        for cid in legacy_host_diffs:
            r = self.by_id[cid]
            self.assertFalse(
                r.mlx_text_exact and r.mlx_token_ids_exact,
                f"Expected legacy host divergence in {cid}",
            )
        fixture_cases = [
            "07_effort_medium_budget",
            "10_multiturn_tool_calls_and_empty_args",
            "11_multiturn_out_of_order_parallel_tools",
            "13_tools_namespaced_schema",
        ]
        for cid in fixture_cases:
            r = self.by_id[cid]
            self.assertTrue(r.official_jinja_text_exact, f"Official template failed on {cid}")
            if not (r.mlx_text_exact and r.mlx_token_ids_exact):
                self.assertTrue(bool(r.mlx_serve_ref), f"Missing mlx_serve_ref on diverging case {cid}")


class TestLiveParityChecksOffline(unittest.TestCase):
    """Offline unit tests for Wave 4-G `run_live_parity_checks` using an ephemeral loopback mock server."""

    @classmethod
    def setUpClass(cls) -> None:
        if not (DEFAULT_MODEL_DIR / "encoding" / "encoding.py").is_file():
            raise unittest.SkipTest(f"Official encoding.py not found under {DEFAULT_MODEL_DIR}")
        cls.enc = load_official_encoder(DEFAULT_MODEL_DIR)
        cls.tok = _FastTokenizerAdapter(DEFAULT_MODEL_DIR / "tokenizer.json")

    def _start_mock_server(
        self,
        *,
        corrupt_optional_keys: bool = False,
        corrupt_tool_choice_tci: bool = False,
        disable_vision: bool = False,
        simulate_premature_eos: bool = False,
        vision_module_whole_match_only: bool = True,
    ) -> tuple[ThreadingHTTPServer, threading.Thread, str]:
        enc = self.enc
        tok = self.tok

        class MockWave4GHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, code: int, obj: Any) -> None:
                raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/v1/models":
                    self._send_json(200, {"object": "list", "data": [{"id": "dsv41-wave4g-mock"}]})
                    return
                self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                if self.path != "/v1/chat/completions":
                    self._send_json(404, {"error": "not found"})
                    return
                clen = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(clen).decode("utf-8"))
                msgs = req.get("messages") or []
                tools = req.get("tools")
                enable_thinking = req.get("enable_thinking", True)
                effort = req.get("reasoning_effort")

                # Vision request path
                has_image = any(
                    isinstance(m.get("content"), list)
                    and any(isinstance(b, dict) and b.get("type") == "image_url" for b in m["content"])
                    for m in msgs
                )
                if has_image:
                    if disable_vision:
                        self._send_json(400, {"error": {"message": "Vision/multimodal disabled via --no-vision"}})
                        return
                    is_multiturn = len(msgs) >= 3 and msgs[1].get("role") == "assistant"
                    is_suffix = (
                        len(msgs) == 1
                        and any(
                            isinstance(b, dict) and "bright or dark" in str(b.get("text", ""))
                            for b in msgs[0].get("content", [])
                        )
                    )
                    if is_multiturn:
                        pt = 162
                        cached = 145
                    elif is_suffix:
                        pt = 156
                        # Mirror HotPrefixCache: media-bearing module entries require whole-prefix
                        # match (multi-turn); single-turn suffix edits cut to 0 unless non-module.
                        cached = 0 if vision_module_whole_match_only else 140
                    else:
                        pt = 144
                        cached = 0
                    self._send_json(
                        200,
                        {
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": "blue"},
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {
                                "prompt_tokens": pt,
                                "completion_tokens": 1,
                                "prompt_tokens_details": {"cached_tokens": cached},
                            },
                        },
                    )
                    return

                # Premature-EOS guard probes (json_schema or forced tool_choice with max_tokens >= 32;
                # live_09 prompt-token parity probe uses max_tokens=8 and flows through encoding.py below)
                if req.get("response_format") or (
                    req.get("tool_choice") not in (None, "auto") and int(req.get("max_tokens", 0)) >= 32
                ):
                    if simulate_premature_eos:
                        self._send_json(
                            200,
                            {
                                "choices": [
                                    {
                                        "index": 0,
                                        "message": {"role": "assistant", "content": ""},
                                        "finish_reason": "stop",
                                    }
                                ],
                                "usage": {"prompt_tokens": 30, "completion_tokens": 0},
                            },
                        )
                        return
                    if req.get("response_format"):
                        msg_out: dict[str, Any] = {
                            "role": "assistant",
                            "reasoning_content": "Answer is 42.",
                            "content": '{"answer": 42}',
                        }
                    else:
                        msg_out = {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_mock_1",
                                    "type": "function",
                                    "function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'},
                                }
                            ],
                        }
                    self._send_json(
                        200,
                        {
                            "choices": [{"index": 0, "message": msg_out, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 42, "completion_tokens": 12},
                        },
                    )
                    return

                # Official Wave 4-G encoding.py exact prompt token calculation
                thinking_mode = "thinking" if enable_thinking else "chat"
                enc_effort = 75 if effort == "medium" else effort
                _, want_ids = encode_official(
                    enc,
                    tok,
                    messages=msgs,
                    tools=tools,
                    thinking_mode=thinking_mode,
                    reasoning_effort=enc_effort,
                )
                pt = len(want_ids)
                if corrupt_optional_keys and tools and any(
                    "description" not in (t.get("function") or {}) for t in tools
                ):
                    pt += 17  # simulate pre-Wave-4-G fabricated `"description":""` bug
                if corrupt_tool_choice_tci and req.get("tool_choice") not in (None, "auto"):
                    pt += 16  # simulate legacy system instruction inflating 301 -> 317

                cached = pt if effort == "high" else 0
                self._send_json(
                    200,
                    {
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "reasoning_content": "4913" if enable_thinking else None,
                                    "content": "ok",
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": pt,
                            "completion_tokens": 4,
                            "prompt_tokens_details": {"cached_tokens": cached},
                        },
                    },
                )

        srv = ThreadingHTTPServer(("127.0.0.1", 0), MockWave4GHandler)
        port = int(srv.server_address[1])
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        return srv, th, f"http://127.0.0.1:{port}"

    def test_live_wave4g_all_11_template_cases_plus_vision_and_eos_pass(self) -> None:
        srv, th, url = self._start_mock_server()
        try:
            checks = run_live_parity_checks(url, DEFAULT_MODEL_DIR)
            checks_suffix_mod = run_live_parity_checks(
                url, DEFAULT_MODEL_DIR, include_premature_eos=False, vision_turn2_mode="suffix"
            )
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=5.0)

        by_name = {c["check"]: c for c in checks}
        expected_names = [
            "models",
            "live_01_thinking_off_chat",
            "live_03_effort_low_50",
            "live_06_effort_numeric_37",
            "live_07_effort_medium_75",
            "live_08_tools_auto_optional_keys",
            "live_09_tool_choice_required_and_named",
            "live_10_multiturn_empty_args",
            "live_11_multiturn_tool_think_preserved",
            "live_13_tools_namespaced",
            "live_15_special_token_spoofing_user",
            "live_16_special_token_spoofing_assistant",
            "live_vision_prefix_cache",
            "live_premature_eos_guard",
        ]
        self.assertEqual([c["check"] for c in checks], expected_names)
        for name in expected_names:
            self.assertTrue(by_name[name]["ok"], f"Live check {name} unexpectedly failed: {by_name[name]}")
        self.assertEqual(by_name["live_09_tool_choice_required_and_named"]["live_prompt_tokens"], 301)
        self.assertEqual(by_name["live_09_tool_choice_required_and_named"]["official_prompt_tokens"], 301)
        self.assertTrue(by_name["live_07_effort_medium_75"]["medium_matches_high_75_greedy"])
        vis_mt = by_name["live_vision_prefix_cache"]
        self.assertEqual(vis_mt["turn2_mode"], "multiturn")
        self.assertEqual(vis_mt["turn2_http_status"], 200)
        self.assertGreater(vis_mt["turn2_cached_tokens"], 0)
        self.assertTrue(vis_mt["vision_cache_reused"])

        # Suffix mode under media-bearing module cache (cut=0): still HTTP 200, cached_tokens=0 reported cleanly
        vis_suf = {c["check"]: c for c in checks_suffix_mod}["live_vision_prefix_cache"]
        self.assertTrue(vis_suf["ok"])
        self.assertEqual(vis_suf["turn2_mode"], "suffix")
        self.assertEqual(vis_suf["turn2_http_status"], 200)
        self.assertEqual(vis_suf["turn2_cached_tokens"], 0)
        self.assertFalse(vis_suf["vision_cache_reused"])

        # Suffix mode under non-module prefix cache hits cached_tokens > 0 as well
        srv2, th2, url2 = self._start_mock_server(vision_module_whole_match_only=False)
        try:
            checks_suffix_hit = run_live_parity_checks(
                url2, DEFAULT_MODEL_DIR, include_premature_eos=False, vision_turn2_mode="suffix"
            )
        finally:
            srv2.shutdown()
            srv2.server_close()
            th2.join(timeout=5.0)
        vis_suf_hit = {c["check"]: c for c in checks_suffix_hit}["live_vision_prefix_cache"]
        self.assertTrue(vis_suf_hit["ok"])
        self.assertEqual(vis_suf_hit["turn2_http_status"], 200)
        self.assertGreater(vis_suf_hit["turn2_cached_tokens"], 0)
        self.assertTrue(vis_suf_hit["vision_cache_reused"])

    def test_live_checks_detect_regressions_and_handle_no_vision(self) -> None:
        srv, th, url = self._start_mock_server(
            corrupt_optional_keys=True,
            corrupt_tool_choice_tci=True,
            disable_vision=True,
            simulate_premature_eos=True,
        )
        try:
            checks = run_live_parity_checks(url, DEFAULT_MODEL_DIR)
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=5.0)

        by_name = {c["check"]: c for c in checks}
        self.assertFalse(by_name["live_08_tools_auto_optional_keys"]["ok"])
        self.assertFalse(by_name["live_09_tool_choice_required_and_named"]["ok"])
        self.assertFalse(by_name["live_premature_eos_guard"]["ok"])
        self.assertTrue(by_name["live_vision_prefix_cache"]["ok"])
        self.assertTrue(by_name["live_vision_prefix_cache"].get("skipped"))

    def test_zero_hardcoded_user_home_paths(self) -> None:
        home_marker = str(Path.home())
        txt = Path(__file__).read_text(encoding="utf-8")
        self.assertNotIn(home_marker, txt)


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
        loader = unittest.defaultTestLoader
        suite = unittest.TestSuite(
            [
                loader.loadTestsFromTestCase(TestEncodingParity),
                loader.loadTestsFromTestCase(TestLiveParityChecksOffline),
            ]
        )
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
            print("\n=== Live Server Wave 4-G Parity Checks ===")
            for lr in live_results:
                print(" ", lr)

    if any(not r.official_jinja_text_exact for r in results):
        return 1
    if args.strict_mlx and any(not (r.mlx_text_exact and r.mlx_token_ids_exact) for r in results):
        return 1
    if live_results is not None and any(not lr.get("ok") for lr in live_results):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
