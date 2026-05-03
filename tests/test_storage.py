from datetime import datetime, timezone

import pytest

from tokei.models import Session, SessionStatus
from tokei.storage import StorageManager


def test_roundtrip(tmp_storage: StorageManager):
    s = Session(label="test")
    tmp_storage.add_session(s)
    loaded = tmp_storage.get_by_id(s.short_id)
    assert loaded is not None
    assert loaded.id == s.id
    assert loaded.label == "test"


def test_get_active_returns_none_when_empty(tmp_storage: StorageManager):
    assert tmp_storage.get_active() is None


def test_get_active_returns_active_session(tmp_storage: StorageManager):
    active = Session(label="active-work")
    stopped = Session(label="done", status=SessionStatus.STOPPED)
    tmp_storage.add_session(stopped)
    tmp_storage.add_session(active)
    found = tmp_storage.get_active()
    assert found is not None
    assert found.id == active.id


def test_get_active_returns_most_recent_if_multiple(tmp_storage: StorageManager):
    from datetime import timedelta
    s1 = Session(started_at=datetime(2025, 1, 1, 10, tzinfo=timezone.utc))
    s2 = Session(started_at=datetime(2025, 1, 1, 11, tzinfo=timezone.utc))
    tmp_storage.add_session(s1)
    tmp_storage.add_session(s2)
    found = tmp_storage.get_active()
    assert found.id == s2.id


def test_update_session(tmp_storage: StorageManager):
    s = Session(label="original")
    tmp_storage.add_session(s)
    s.label = "updated"
    tmp_storage.update_session(s)
    loaded = tmp_storage.get_by_id(s.short_id)
    assert loaded.label == "updated"


def test_delete_session(tmp_storage: StorageManager):
    s = Session(label="to-delete")
    tmp_storage.add_session(s)
    assert tmp_storage.delete_session(s.id) is True
    assert tmp_storage.get_by_id(s.short_id) is None


def test_delete_nonexistent_returns_false(tmp_storage: StorageManager):
    assert tmp_storage.delete_session("doesnotexist") is False


def test_list_filter_by_label(tmp_storage: StorageManager):
    from tests.conftest import make_session
    tmp_storage.add_session(make_session(label="auth-feature"))
    tmp_storage.add_session(make_session(label="payments"))
    results = tmp_storage.list_sessions(label="auth")
    assert len(results) == 1
    assert results[0].label == "auth-feature"


def test_config_roundtrip(tmp_storage: StorageManager):
    from tokei.models import Config
    config = Config(default_model="gpt-4o", insight_high_cost_usd=2.5)
    tmp_storage.save_config(config)
    loaded = tmp_storage.load_config()
    assert loaded.default_model == "gpt-4o"
    assert loaded.insight_high_cost_usd == 2.5


def test_config_defaults_when_missing(tmp_storage: StorageManager):
    config = tmp_storage.load_config()
    assert config.default_model == "claude-sonnet-4"
