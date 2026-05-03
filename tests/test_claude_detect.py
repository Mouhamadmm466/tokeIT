from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from tokei.claude_detect import DetectedUsage, _normalize_model, scan_transcripts


def _write_jsonl(path: Path, entries: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(e) for e in entries) + "\n")


def _assistant_entry(
    ts: datetime,
    input_tokens: int = 100,
    output_tokens: int = 50,
    cache_read: int = 0,
    cache_write: int = 0,
    model: str = "claude-sonnet-4-6",
) -> dict:
    return {
        "type": "assistant",
        "timestamp": ts.isoformat(),
        "message": {
            "model": model,
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cache_read_input_tokens": cache_read,
                "cache_creation_input_tokens": cache_write,
            },
        },
    }


@pytest.fixture
def fake_claude_dir(tmp_path: Path) -> Path:
    claude_dir = tmp_path / "claude" / "projects"
    claude_dir.mkdir(parents=True)
    return claude_dir


def _setup_project(claude_dir: Path, entries: list[dict]) -> Path:
    project = claude_dir / "-Users-test-project"
    project.mkdir()
    _write_jsonl(project / "session1.jsonl", entries)
    return project


def test_no_claude_dir_returns_empty(tmp_path: Path):
    result = scan_transcripts(
        start_time=datetime.now(timezone.utc) - timedelta(hours=1),
        end_time=datetime.now(timezone.utc),
        claude_dir=tmp_path / "nonexistent",
    )
    assert not result.has_data
    assert result.input_tokens == 0


def test_aggregates_tokens_in_window(tmp_path: Path, fake_claude_dir: Path):
    now = datetime.now(timezone.utc)
    start = now - timedelta(minutes=30)
    end = now

    entries = [
        _assistant_entry(start + timedelta(minutes=5), input_tokens=200, output_tokens=100),
        _assistant_entry(start + timedelta(minutes=15), input_tokens=300, output_tokens=150),
    ]
    _setup_project(fake_claude_dir, entries)

    result = scan_transcripts(start, end, claude_dir=fake_claude_dir)
    assert result.input_tokens == 500
    assert result.output_tokens == 250
    assert result.message_count == 2
    assert result.has_data


def test_excludes_entries_outside_window(tmp_path: Path, fake_claude_dir: Path):
    now = datetime.now(timezone.utc)
    start = now - timedelta(minutes=30)
    end = now

    entries = [
        _assistant_entry(start - timedelta(minutes=10), input_tokens=999),  # before
        _assistant_entry(start + timedelta(minutes=5), input_tokens=100, output_tokens=50),  # inside
        _assistant_entry(end + timedelta(minutes=10), input_tokens=999),  # after
    ]
    _setup_project(fake_claude_dir, entries)

    result = scan_transcripts(start, end, claude_dir=fake_claude_dir)
    assert result.input_tokens == 100
    assert result.output_tokens == 50
    assert result.message_count == 1


def test_aggregates_cache_tokens(tmp_path: Path, fake_claude_dir: Path):
    now = datetime.now(timezone.utc)
    start = now - timedelta(hours=1)

    entries = [
        _assistant_entry(start + timedelta(minutes=5), cache_read=5000, cache_write=2000),
    ]
    _setup_project(fake_claude_dir, entries)

    result = scan_transcripts(start, now, claude_dir=fake_claude_dir)
    assert result.cache_read_tokens == 5000
    assert result.cache_write_tokens == 2000


def test_dominant_model_detection(tmp_path: Path, fake_claude_dir: Path):
    now = datetime.now(timezone.utc)
    start = now - timedelta(hours=1)

    entries = [
        _assistant_entry(start + timedelta(minutes=1), model="claude-sonnet-4-6"),
        _assistant_entry(start + timedelta(minutes=2), model="claude-sonnet-4-6"),
        _assistant_entry(start + timedelta(minutes=3), model="claude-opus-4-7"),
    ]
    _setup_project(fake_claude_dir, entries)

    result = scan_transcripts(start, now, claude_dir=fake_claude_dir)
    assert result.dominant_model == "claude-sonnet-4"  # normalized + majority


def test_skips_non_assistant_entries(tmp_path: Path, fake_claude_dir: Path):
    now = datetime.now(timezone.utc)
    start = now - timedelta(hours=1)

    entries = [
        {"type": "user", "timestamp": (start + timedelta(minutes=1)).isoformat(), "message": {}},
        {"type": "ai-title", "timestamp": (start + timedelta(minutes=2)).isoformat()},
        _assistant_entry(start + timedelta(minutes=5), input_tokens=100, output_tokens=50),
    ]
    _setup_project(fake_claude_dir, entries)

    result = scan_transcripts(start, now, claude_dir=fake_claude_dir)
    assert result.message_count == 1
    assert result.input_tokens == 100


def test_handles_malformed_json_lines(tmp_path: Path, fake_claude_dir: Path):
    now = datetime.now(timezone.utc)
    start = now - timedelta(hours=1)

    project = fake_claude_dir / "-corrupt-project"
    project.mkdir()
    lines = [
        "not valid json\n",
        json.dumps(_assistant_entry(start + timedelta(minutes=5), input_tokens=200)) + "\n",
        "{broken\n",
    ]
    (project / "corrupt.jsonl").write_text("".join(lines))

    result = scan_transcripts(start, now, claude_dir=fake_claude_dir)
    assert result.message_count == 1
    assert result.input_tokens == 200


def test_scans_multiple_project_dirs(tmp_path: Path, fake_claude_dir: Path):
    now = datetime.now(timezone.utc)
    start = now - timedelta(hours=1)

    for proj_name in ["-proj-a", "-proj-b"]:
        proj = fake_claude_dir / proj_name
        proj.mkdir()
        _write_jsonl(
            proj / "sess.jsonl",
            [_assistant_entry(start + timedelta(minutes=5), input_tokens=100)],
        )

    result = scan_transcripts(start, now, claude_dir=fake_claude_dir)
    assert result.input_tokens == 200
    assert result.message_count == 2


def test_normalize_model_aliases():
    assert _normalize_model("claude-sonnet-4-6") == "claude-sonnet-4"
    assert _normalize_model("claude-opus-4-7") == "claude-opus-4"
    assert _normalize_model("claude-haiku-4-5-20251001") == "claude-haiku-4-5"
    assert _normalize_model("some-unknown-model") == "some-unknown-model"
