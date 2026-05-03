from __future__ import annotations

import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from tokei.models import CompletionLevel, Session, SessionStatus
from tokei.storage import StorageManager


@pytest.fixture
def tmp_storage(tmp_path: Path) -> StorageManager:
    return StorageManager(data_dir=str(tmp_path))


def make_session(
    label: str = "test-feature",
    model: str = "claude-sonnet-4",
    input_tokens: int = 1000,
    output_tokens: int = 500,
    duration_minutes: int = 30,
    completion: CompletionLevel = CompletionLevel.COMPLETED,
    status: SessionStatus = SessionStatus.STOPPED,
    offset_days: int = 0,
) -> Session:
    started = datetime.now(timezone.utc) - timedelta(days=offset_days, minutes=duration_minutes)
    stopped = started + timedelta(minutes=duration_minutes)
    s = Session(
        label=label,
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        started_at=started,
        stopped_at=stopped if status != SessionStatus.ACTIVE else None,
        completion=completion,
        status=status,
    )
    return s
