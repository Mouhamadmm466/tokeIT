from __future__ import annotations

import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tokei.main import app
from tokei.models import SessionStatus
from tokei.storage import StorageManager

runner = CliRunner()


def _invoke(tmp_path: Path, *args: str):
    env = {"TOKE_DATA_DIR": str(tmp_path)}
    return runner.invoke(app, list(args), env=env)


def test_version():
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "toke" in result.output


def test_start_creates_active_session(tmp_path: Path):
    result = _invoke(tmp_path, "start", "--label", "my-feature", "--model", "gpt-4o")
    assert result.exit_code == 0
    storage = StorageManager(str(tmp_path))
    active = storage.get_active()
    assert active is not None
    assert active.label == "my-feature"
    assert active.model == "gpt-4o"


def test_stop_closes_session(tmp_path: Path):
    _invoke(tmp_path, "start", "--label", "test")
    result = _invoke(tmp_path, "stop", "--input", "1000", "--output", "500", "--completion", "completed")
    assert result.exit_code == 0
    storage = StorageManager(str(tmp_path))
    assert storage.get_active() is None
    sessions = storage.list_sessions(status=SessionStatus.STOPPED)
    assert len(sessions) == 1
    s = sessions[0]
    assert s.input_tokens == 1000
    assert s.output_tokens == 500
    assert s.cost_usd is not None
    assert s.efficiency_score is not None


def test_stop_no_active_session_exits_nonzero(tmp_path: Path):
    result = _invoke(tmp_path, "stop")
    assert result.exit_code != 0


def test_status_no_session(tmp_path: Path):
    result = _invoke(tmp_path, "status")
    assert result.exit_code == 0
    assert "No active session" in result.output


def test_status_shows_active(tmp_path: Path):
    _invoke(tmp_path, "start", "--label", "active-work")
    result = _invoke(tmp_path, "status")
    assert result.exit_code == 0
    assert "active-work" in result.output


def test_log_empty(tmp_path: Path):
    result = _invoke(tmp_path, "log")
    assert result.exit_code == 0


def test_log_shows_sessions(tmp_path: Path):
    _invoke(tmp_path, "start", "--label", "feature-a")
    _invoke(tmp_path, "stop", "--input", "500", "--output", "200")
    result = _invoke(tmp_path, "log")
    assert result.exit_code == 0
    # Rich may truncate columns in narrow terminal; check prefix or truncated form
    assert "feature" in result.output or "f…" in result.output


def test_add_creates_session(tmp_path: Path):
    result = _invoke(
        tmp_path, "add",
        "--label", "retro-task",
        "--model", "claude-sonnet-4",
        "--started", "2025-01-15T14:00:00",
        "--duration", "45",
        "--input", "2000",
        "--output", "800",
    )
    assert result.exit_code == 0
    storage = StorageManager(str(tmp_path))
    sessions = storage.list_sessions(label="retro-task")
    assert len(sessions) == 1
    assert sessions[0].input_tokens == 2000


def test_edit_updates_label(tmp_path: Path):
    _invoke(tmp_path, "start", "--label", "old-label")
    _invoke(tmp_path, "stop")
    storage = StorageManager(str(tmp_path))
    sessions = storage.list_sessions()
    session_id = sessions[0].short_id
    result = _invoke(tmp_path, "edit", session_id, "--label", "new-label")
    assert result.exit_code == 0
    updated = storage.get_by_id(session_id)
    assert updated.label == "new-label"


def test_delete_session(tmp_path: Path):
    _invoke(tmp_path, "start", "--label", "to-delete")
    _invoke(tmp_path, "stop")
    storage = StorageManager(str(tmp_path))
    sessions = storage.list_sessions()
    session_id = sessions[0].short_id
    result = _invoke(tmp_path, "delete", session_id, "--yes")
    assert result.exit_code == 0
    assert storage.get_by_id(session_id) is None


def test_export_json(tmp_path: Path):
    _invoke(tmp_path, "start", "--label", "export-test")
    _invoke(tmp_path, "stop", "--input", "100", "--output", "50")
    result = _invoke(tmp_path, "export", "--format", "json")
    assert result.exit_code == 0
    import json
    data = json.loads(result.output)
    assert "sessions" in data


def test_export_csv(tmp_path: Path):
    _invoke(tmp_path, "start", "--label", "csv-test")
    _invoke(tmp_path, "stop", "--input", "100", "--output", "50")
    result = _invoke(tmp_path, "export", "--format", "csv")
    assert result.exit_code == 0
    assert "label" in result.output
    assert "csv-test" in result.output


def test_config_show(tmp_path: Path):
    result = _invoke(tmp_path, "config", "show")
    assert result.exit_code == 0
    assert "default_model" in result.output


def test_config_set_and_verify(tmp_path: Path):
    result = _invoke(tmp_path, "config", "set", "default_model", "gpt-4o")
    assert result.exit_code == 0
    storage = StorageManager(str(tmp_path))
    assert storage.load_config().default_model == "gpt-4o"


def test_pricing_list(tmp_path: Path):
    result = _invoke(tmp_path, "config", "pricing", "list")
    assert result.exit_code == 0
    assert "claude-sonnet" in result.output


def test_abort_marks_session_aborted(tmp_path: Path):
    _invoke(tmp_path, "start", "--label", "to-abort")
    result = _invoke(tmp_path, "abort")
    assert result.exit_code == 0
    storage = StorageManager(str(tmp_path))
    assert storage.get_active() is None
    sessions = storage.list_sessions()
    assert sessions[0].status == SessionStatus.ABORTED


def test_stop_with_auto_detect(tmp_path: Path):
    """When no manual tokens are given, auto-detect should run (and gracefully find nothing in test env)."""
    _invoke(tmp_path, "start", "--label", "auto-detect-test")
    result = _invoke(tmp_path, "stop", "--completion", "completed")
    assert result.exit_code == 0
    storage = StorageManager(str(tmp_path))
    sessions = storage.list_sessions(status=SessionStatus.STOPPED)
    assert len(sessions) == 1
    # tokens may or may not be populated depending on real Claude Code transcripts
    s = sessions[0]
    assert s.status == SessionStatus.STOPPED
    assert s.efficiency_score is not None


def test_stop_no_detect_flag_skips_auto(tmp_path: Path):
    _invoke(tmp_path, "start", "--label", "manual-only")
    result = _invoke(tmp_path, "stop", "--no-detect", "--input", "500", "--output", "200")
    assert result.exit_code == 0
    storage = StorageManager(str(tmp_path))
    s = storage.list_sessions()[0]
    assert s.input_tokens == 500
    assert s.output_tokens == 200
