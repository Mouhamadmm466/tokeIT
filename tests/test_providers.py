"""
Tests for all provider adapters.
Each test uses real sample data matching the exact format each tool writes.
"""
from __future__ import annotations

import json
import sqlite3
import textwrap
from datetime import datetime, timezone
from pathlib import Path

import pytest

SINCE = datetime(2026, 1, 1, tzinfo=timezone.utc)


# ─────────────────────────────────────────────────────────────────────
# Claude Code
# ─────────────────────────────────────────────────────────────────────

def _write_claude_jsonl(path: Path, session_id: str, entries: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for entry in entries:
            f.write(json.dumps(entry) + "\n")


def test_claude_code_parses_session(tmp_path: Path) -> None:
    from tokei.providers.claude_code import ClaudeCodeAdapter

    project = tmp_path / "projects" / "-Users-test-myproject"
    project.mkdir(parents=True)
    sid = "abc123-session-id"

    entries = [
        {
            "type": "assistant",
            "timestamp": "2026-03-15T10:00:00.000Z",
            "sessionId": sid,
            "cwd": "/Users/test/myproject",
            "gitBranch": "main",
            "message": {
                "model": "claude-sonnet-4-6",
                "usage": {
                    "input_tokens": 500,
                    "output_tokens": 300,
                    "cache_read_input_tokens": 200,
                    "cache_creation_input_tokens": 100,
                },
            },
        },
        {
            "type": "assistant",
            "timestamp": "2026-03-15T10:05:00.000Z",
            "sessionId": sid,
            "cwd": "/Users/test/myproject",
            "gitBranch": "main",
            "message": {
                "model": "claude-sonnet-4-6",
                "usage": {
                    "input_tokens": 1000,
                    "output_tokens": 500,
                    "cache_read_input_tokens": 800,
                    "cache_creation_input_tokens": 0,
                },
            },
        },
    ]
    _write_claude_jsonl(project / "session1.jsonl", sid, entries)

    adapter = ClaudeCodeAdapter()
    sessions = adapter.scan(since=SINCE, claude_dir=tmp_path / "projects")  # type: ignore[call-arg]

    assert len(sessions) == 1
    s = sessions[0]
    assert s.provider == "claude_code"
    assert s.input_tokens == 1500
    assert s.output_tokens == 800
    assert s.cache_read_tokens == 1000
    assert s.cache_write_tokens == 100
    assert s.model == "claude-sonnet-4"
    assert s.cwd == "/Users/test/myproject"
    assert s.git_branch == "main"


def test_claude_code_skips_non_assistant(tmp_path: Path) -> None:
    from tokei.providers.claude_code import ClaudeCodeAdapter

    project = tmp_path / "-Users-test-proj"
    project.mkdir(parents=True)

    entries = [
        {"type": "user", "timestamp": "2026-03-15T10:00:00Z", "sessionId": "s1", "message": {"content": "hello"}},
        {"type": "ai-title", "timestamp": "2026-03-15T10:00:01Z", "sessionId": "s1"},
        {
            "type": "assistant",
            "timestamp": "2026-03-15T10:01:00Z",
            "sessionId": "s1",
            "cwd": "/test",
            "message": {
                "model": "claude-sonnet-4-6",
                "usage": {"input_tokens": 100, "output_tokens": 50,
                          "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
            },
        },
    ]
    (project / "s.jsonl").write_text("\n".join(json.dumps(e) for e in entries))

    adapter = ClaudeCodeAdapter()
    sessions = adapter.scan(since=SINCE, claude_dir=tmp_path)  # type: ignore[call-arg]
    assert len(sessions) == 1
    assert sessions[0].input_tokens == 100


# ─────────────────────────────────────────────────────────────────────
# Codex CLI
# ─────────────────────────────────────────────────────────────────────

def test_codex_parses_last_token_usage(tmp_path: Path) -> None:
    from tokei.providers.codex import CodexAdapter

    sessions_dir = tmp_path / "sessions" / "2026" / "03" / "15"
    sessions_dir.mkdir(parents=True)
    jsonl = sessions_dir / "rollout-2026-03-15T10-00-00-abc.jsonl"

    entries = [
        {
            "timestamp": "2026-03-15T10:00:00.000Z",
            "type": "session_meta",
            "payload": {
                "id": "abc-session",
                "cwd": "/Users/test/project",
                "model_provider": "openai",
            },
        },
        {
            "timestamp": "2026-03-15T10:01:00.000Z",
            "type": "turn_context",
            "payload": {"model": "gpt-5.4", "effort": "high"},
        },
        # token_count event with nested info.last_token_usage
        {
            "timestamp": "2026-03-15T10:05:00.000Z",
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": {
                    "last_token_usage": {
                        "input_tokens": 12000,
                        "cached_input_tokens": 8000,
                        "output_tokens": 1500,
                        "reasoning_output_tokens": 400,
                    },
                    "total_token_usage": {
                        "input_tokens": 12000,
                        "cached_input_tokens": 8000,
                        "output_tokens": 1500,
                    },
                },
                "rate_limits": {"primary": {"used_percent": 15.0}},
            },
        },
    ]
    jsonl.write_text("\n".join(json.dumps(e) for e in entries))

    adapter = CodexAdapter()
    sessions = adapter.scan(since=SINCE, codex_dir=tmp_path)  # type: ignore[call-arg]

    assert len(sessions) == 1
    s = sessions[0]
    assert s.provider == "codex"
    assert s.model == "gpt-5.4"
    assert s.input_tokens == 12000
    assert s.output_tokens == 1500
    assert s.cache_read_tokens == 8000
    assert s.reasoning_tokens == 400
    assert s.cwd == "/Users/test/project"


def test_codex_skips_session_with_no_usage(tmp_path: Path) -> None:
    from tokei.providers.codex import CodexAdapter

    sessions_dir = tmp_path / "sessions" / "2026" / "03" / "15"
    sessions_dir.mkdir(parents=True)
    jsonl = sessions_dir / "rollout-empty.jsonl"

    entries = [
        {"timestamp": "2026-03-15T10:00:00Z", "type": "session_meta",
         "payload": {"id": "empty-session", "cwd": "/test"}},
        {"timestamp": "2026-03-15T10:01:00Z", "type": "event_msg",
         "payload": {"type": "task_started"}},
    ]
    jsonl.write_text("\n".join(json.dumps(e) for e in entries))

    adapter = CodexAdapter()
    sessions = adapter.scan(since=SINCE, codex_dir=tmp_path)  # type: ignore[call-arg]
    assert len(sessions) == 0


# ─────────────────────────────────────────────────────────────────────
# Gemini CLI
# ─────────────────────────────────────────────────────────────────────

def test_gemini_parses_modern_format(tmp_path: Path) -> None:
    from tokei.providers.gemini import GeminiAdapter

    chat_dir = tmp_path / "tmp" / "uuid-session-1" / "chats"
    chat_dir.mkdir(parents=True)

    data = {
        "sessionId": "uuid-session-1",
        "startTime": "2026-03-15T10:00:00.000Z",
        "lastUpdated": "2026-03-15T10:45:00.000Z",
        "messages": [
            {
                "id": "msg1",
                "timestamp": "2026-03-15T10:05:00.000Z",
                "type": "model",
                "model": "gemini-2.0-flash",
                "tokens": {
                    "input": 1200,
                    "output": 600,
                    "cached": 400,
                    "thoughts": 100,
                    "tool": 0,
                    "total": 2300,
                },
            },
            {
                "id": "msg2",
                "timestamp": "2026-03-15T10:30:00.000Z",
                "type": "model",
                "model": "gemini-2.0-flash",
                "tokens": {
                    "input": 800,
                    "output": 400,
                    "cached": 300,
                    "thoughts": 50,
                    "tool": 0,
                    "total": 1550,
                },
            },
        ],
    }
    (chat_dir / "session.json").write_text(json.dumps(data))

    adapter = GeminiAdapter()
    sessions = adapter.scan(since=SINCE, gemini_dir=tmp_path)  # type: ignore[call-arg]

    assert len(sessions) == 1
    s = sessions[0]
    assert s.provider == "gemini"
    assert s.model == "gemini-2.0-flash"
    # input should have cached subtracted: (1200-400) + (800-300) = 800+500 = 1300
    assert s.input_tokens == 1300
    assert s.output_tokens == 1000
    assert s.cache_read_tokens == 700
    assert s.reasoning_tokens == 150


def test_gemini_skips_empty_session(tmp_path: Path) -> None:
    from tokei.providers.gemini import GeminiAdapter

    chat_dir = tmp_path / "tmp" / "uuid-empty" / "chats"
    chat_dir.mkdir(parents=True)
    data = {
        "sessionId": "uuid-empty",
        "startTime": "2026-03-15T10:00:00Z",
        "lastUpdated": "2026-03-15T10:01:00Z",
        "messages": [],
    }
    (chat_dir / "session.json").write_text(json.dumps(data))

    adapter = GeminiAdapter()
    sessions = adapter.scan(since=SINCE, gemini_dir=tmp_path)  # type: ignore[call-arg]
    assert len(sessions) == 0


# ─────────────────────────────────────────────────────────────────────
# OpenCode
# ─────────────────────────────────────────────────────────────────────

def test_opencode_parses_sqlite(tmp_path: Path) -> None:
    from tokei.providers.opencode import OpenCodeAdapter

    db_path = tmp_path / "opencode.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute("""
        CREATE TABLE session (
            id TEXT PRIMARY KEY,
            directory TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE message (
            id TEXT PRIMARY KEY,
            session_id TEXT,
            data TEXT
        )
    """)

    conn.execute("INSERT INTO session VALUES ('sess-1', '/Users/test/myapp')")
    conn.execute("""INSERT INTO message VALUES ('msg-1', 'sess-1', ?)""", (json.dumps({
        "role": "assistant",
        "modelID": "claude-sonnet-4",
        "providerID": "anthropic",
        "tokens": {
            "input": 3000,
            "output": 1200,
            "reasoning": 200,
            "cache": {"read": 1500, "write": 500},
        },
        "cost": 0.052,
        "time": {"created": 1773568800000, "completed": 1773568860000},
        "path": {"root": "/Users/test/myapp"},
    }),))
    conn.execute("""INSERT INTO message VALUES ('msg-2', 'sess-1', ?)""", (json.dumps({
        "role": "assistant",
        "modelID": "claude-sonnet-4",
        "providerID": "anthropic",
        "tokens": {
            "input": 2000,
            "output": 800,
            "reasoning": 0,
            "cache": {"read": 1000, "write": 0},
        },
        "cost": 0.031,
        "time": {"created": 1773568920000, "completed": 1773568980000},
        "path": {"root": "/Users/test/myapp"},
    }),))
    conn.commit()
    conn.close()

    adapter = OpenCodeAdapter()
    sessions = adapter.scan(since=SINCE, opencode_dir=tmp_path)  # type: ignore[call-arg]

    assert len(sessions) == 1
    s = sessions[0]
    assert s.provider == "opencode"
    assert s.model == "claude-sonnet-4"
    assert s.input_tokens == 5000
    assert s.output_tokens == 2000
    assert s.cache_read_tokens == 2500
    assert s.cache_write_tokens == 500
    assert s.reasoning_tokens == 200
    assert s.cwd == "/Users/test/myapp"


# ─────────────────────────────────────────────────────────────────────
# OpenClaw
# ─────────────────────────────────────────────────────────────────────

def test_openclaw_parses_jsonl(tmp_path: Path) -> None:
    from tokei.providers.openclaw import OpenClawAdapter

    agents_dir = tmp_path / "agents" / "project-abc"
    agents_dir.mkdir(parents=True)

    entries = [
        {"type": "model_change", "timestamp": "2026-03-15T10:00:00Z",
         "model": "claude-opus-4"},
        {"type": "message", "role": "user", "timestamp": "2026-03-15T10:01:00Z",
         "message": {"content": "help me"}},
        {"type": "message", "role": "assistant", "timestamp": "2026-03-15T10:02:00Z",
         "message": {
             "content": "Sure!",
             "usage": {"input": 800, "output": 400, "cache_read": 300, "cache_write": 100},
         }},
        {"type": "message", "role": "assistant", "timestamp": "2026-03-15T10:10:00Z",
         "message": {
             "content": "Done.",
             "usage": {"input": 1200, "output": 600, "cache_read": 500, "cache_write": 0},
         }},
    ]
    (agents_dir / "session-xyz.jsonl").write_text(
        "\n".join(json.dumps(e) for e in entries)
    )

    adapter = OpenClawAdapter()
    sessions = adapter.scan(since=SINCE, openclaw_dir=tmp_path)  # type: ignore[call-arg]

    assert len(sessions) == 1
    s = sessions[0]
    assert s.provider == "openclaw"
    assert s.model == "claude-opus-4"
    assert s.input_tokens == 2000
    assert s.output_tokens == 1000
    assert s.cache_read_tokens == 800
    assert s.cache_write_tokens == 100


# ─────────────────────────────────────────────────────────────────────
# Pi
# ─────────────────────────────────────────────────────────────────────

def test_pi_parses_session_jsonl(tmp_path: Path) -> None:
    from tokei.providers.pi import PiAdapter

    sessions_dir = tmp_path / "sessions" / "-Users-test-myproject"
    sessions_dir.mkdir(parents=True)

    entries = [
        {
            "type": "session",
            "id": "pi-session-001",
            "timestamp": 1773568800000,
            "cwd": "/Users/test/myproject",
            "model": "pi-model-v2",
        },
        {
            "type": "message",
            "role": "user",
            "timestamp": 1773568860000,
            "message": {"content": "write a function"},
        },
        {
            "type": "message",
            "role": "assistant",
            "timestamp": 1773568920000,
            "model": "pi-model-v2",
            "message": {
                "content": "Here is the function...",
                "usage": {
                    "input": 500,
                    "output": 300,
                    "cacheRead": 200,
                    "cacheWrite": 50,
                    "totalTokens": 1050,
                },
            },
        },
    ]
    (sessions_dir / "session-001.jsonl").write_text(
        "\n".join(json.dumps(e) for e in entries)
    )

    adapter = PiAdapter()
    sessions = adapter.scan(since=SINCE, pi_dirs=[tmp_path / "sessions"])  # type: ignore[call-arg]

    assert len(sessions) == 1
    s = sessions[0]
    assert s.provider == "pi"
    assert s.provider_session_id == "pi-session-001"
    assert s.input_tokens == 500
    assert s.output_tokens == 300
    assert s.cache_read_tokens == 200
    assert s.cache_write_tokens == 50
    assert s.cwd == "/Users/test/myproject"


# ─────────────────────────────────────────────────────────────────────
# GitHub Copilot (OTel format)
# ─────────────────────────────────────────────────────────────────────

def test_copilot_parses_otel_jsonl(tmp_path: Path) -> None:
    from tokei.providers.copilot import CopilotAdapter

    otel_file = tmp_path / "copilot.jsonl"
    entries = [
        {
            "traceId": "trace-aaa-111",
            "spanId": "span-001",
            "name": "chat",
            "startTimeUnixNano": 1773568800000000000,
            "attributes": {
                "gen_ai.operation.name": "chat",
                "gen_ai.request.model": "gpt-4o",
                "gen_ai.usage.input_tokens": 1500,
                "gen_ai.usage.output_tokens": 800,
                "gen_ai.usage.cache_read_input_tokens": 600,
                "gen_ai.usage.cache_creation_input_tokens": 200,
            },
        },
        {
            "traceId": "trace-aaa-111",
            "spanId": "span-002",
            "name": "chat",
            "startTimeUnixNano": 1773568860000000000,
            "attributes": {
                "gen_ai.operation.name": "chat",
                "gen_ai.request.model": "gpt-4o",
                "gen_ai.usage.input_tokens": 2000,
                "gen_ai.usage.output_tokens": 900,
                "gen_ai.usage.cache_read_input_tokens": 800,
                "gen_ai.usage.cache_creation_input_tokens": 0,
            },
        },
        # Different trace — different session
        {
            "traceId": "trace-bbb-222",
            "spanId": "span-003",
            "name": "chat",
            "startTimeUnixNano": 1773572400000000000,
            "attributes": {
                "gen_ai.operation.name": "chat",
                "gen_ai.request.model": "claude-3-5-sonnet",
                "gen_ai.usage.input_tokens": 300,
                "gen_ai.usage.output_tokens": 150,
                "gen_ai.usage.cache_read_input_tokens": 0,
                "gen_ai.usage.cache_creation_input_tokens": 0,
            },
        },
    ]
    otel_file.write_text("\n".join(json.dumps(e) for e in entries))

    adapter = CopilotAdapter()
    sessions = adapter.scan(since=SINCE, otel_file=otel_file)  # type: ignore[call-arg]

    assert len(sessions) == 2

    trace_a = next(s for s in sessions if s.provider_session_id == "trace-aaa-111")
    # OTel subtracts cache_read from input: (1500-600)+(2000-800) = 900+1200 = 2100
    assert trace_a.input_tokens == 2100
    assert trace_a.output_tokens == 1700
    assert trace_a.cache_read_tokens == 1400
    assert trace_a.model == "gpt-4o"

    trace_b = next(s for s in sessions if s.provider_session_id == "trace-bbb-222")
    assert trace_b.input_tokens == 300
    assert trace_b.model == "claude-3-5-sonnet"


def test_copilot_skips_non_chat_spans(tmp_path: Path) -> None:
    from tokei.providers.copilot import CopilotAdapter

    otel_file = tmp_path / "copilot.jsonl"
    entries = [
        {
            "traceId": "trace-xxx",
            "spanId": "span-1",
            "name": "embedding",
            "startTimeUnixNano": 1773568800000000000,
            "attributes": {
                "gen_ai.operation.name": "embedding",
                "gen_ai.usage.input_tokens": 500,
            },
        },
    ]
    otel_file.write_text("\n".join(json.dumps(e) for e in entries))

    adapter = CopilotAdapter()
    sessions = adapter.scan(since=SINCE, otel_file=otel_file)  # type: ignore[call-arg]
    assert len(sessions) == 0


# ─────────────────────────────────────────────────────────────────────
# Cursor (CSV format)
# ─────────────────────────────────────────────────────────────────────

def test_cursor_parses_v1_csv(tmp_path: Path) -> None:
    from tokei.providers.cursor import CursorAdapter

    csv_content = textwrap.dedent("""\
        Date,Model,Input (w/ Cache Write),Input (w/o Cache Write),Cache Read,Output Tokens,Total Tokens,Cost,Cost to you
        2026-03-15,claude-3-5-sonnet,5000,4500,1000,2000,8000,0.085,0.085
        2026-03-16,gpt-4o,3000,2800,500,1500,5000,0.042,0.042
    """)
    cache_dir = tmp_path / "cursor-cache"
    cache_dir.mkdir()
    (cache_dir / "usage.csv").write_text(csv_content)

    adapter = CursorAdapter()
    sessions = adapter.scan(since=SINCE, cache_dir=cache_dir)  # type: ignore[call-arg]

    assert len(sessions) == 2

    sonnet = next(s for s in sessions if "sonnet" in s.model)
    assert sonnet.provider == "cursor"
    assert sonnet.output_tokens == 2000
    assert sonnet.cache_read_tokens == 1000
    # input = with_cw - cache_read = 5000 - 1000 = 4000
    assert sonnet.input_tokens == 4000
    # cache_write = with_cw - without_cw = 5000 - 4500 = 500
    assert sonnet.cache_write_tokens == 500

    gpt4o = next(s for s in sessions if "gpt-4o" in s.model)
    assert gpt4o.output_tokens == 1500


def test_cursor_skips_old_entries(tmp_path: Path) -> None:
    from tokei.providers.cursor import CursorAdapter

    csv_content = textwrap.dedent("""\
        Date,Model,Input (w/ Cache Write),Input (w/o Cache Write),Cache Read,Output Tokens,Total Tokens,Cost,Cost to you
        2025-12-01,gpt-4o,1000,900,200,500,1700,0.02,0.02
    """)
    cache_dir = tmp_path / "cursor-cache"
    cache_dir.mkdir()
    (cache_dir / "usage.csv").write_text(csv_content)

    adapter = CursorAdapter()
    # since = 2026-01-01, so 2025-12-01 should be skipped
    sessions = adapter.scan(since=SINCE, cache_dir=cache_dir)  # type: ignore[call-arg]
    assert len(sessions) == 0
