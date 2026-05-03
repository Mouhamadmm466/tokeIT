from datetime import datetime, timezone

import pytest

from tokei.models import CompletionLevel, Session, SessionStatus


def test_session_defaults():
    s = Session()
    assert s.status == SessionStatus.ACTIVE
    assert s.stopped_at is None
    assert s.total_tokens is None
    assert len(s.short_id) == 8


def test_session_total_tokens():
    s = Session(input_tokens=1000, output_tokens=500)
    assert s.total_tokens == 1500
    assert s.has_token_data is True


def test_session_no_token_data():
    s = Session()
    assert s.total_tokens is None
    assert s.has_token_data is False


def test_session_duration():
    start = datetime(2025, 1, 1, 10, 0, 0, tzinfo=timezone.utc)
    stop = datetime(2025, 1, 1, 10, 30, 0, tzinfo=timezone.utc)
    s = Session(started_at=start, stopped_at=stop, status=SessionStatus.STOPPED)
    assert s.duration_seconds == 1800.0


def test_session_duration_none_when_active():
    s = Session()
    assert s.duration_seconds is None


def test_datetime_string_parsing():
    s = Session(started_at="2025-01-01T10:00:00+00:00")
    assert s.started_at.tzinfo is not None


def test_session_short_id_length():
    s = Session()
    assert len(s.short_id) == 8
    assert s.id.startswith(s.short_id)
