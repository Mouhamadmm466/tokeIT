import pytest

from tokei.models import CompletionLevel, Config, Session, SessionStatus
from tokei.scoring import _clamp, compute_score, score_band
from tests.conftest import make_session


def test_clamp_bounds():
    assert _clamp(200) == 100
    assert _clamp(-10) == 0
    assert _clamp(50) == 50


def test_score_no_token_data_returns_neutral():
    config = Config()
    s = make_session(input_tokens=0, output_tokens=0)
    s.input_tokens = None
    s.output_tokens = None
    score = compute_score(s, config)
    # new weights (no outcome data): 0.30*50 + 0.25*50 + 0.20*100 = 15+12.5+20 = 47.5 (completed)
    assert 35 <= score <= 60


def test_score_high_completion_raises_score():
    config = Config()
    s = make_session(completion=CompletionLevel.COMPLETED)
    score_completed = compute_score(s, config)
    s.completion = CompletionLevel.BLOCKED
    score_blocked = compute_score(s, config)
    assert score_completed > score_blocked


def test_score_in_valid_range():
    config = Config()
    for _ in range(10):
        s = make_session(input_tokens=500, output_tokens=2000, duration_minutes=15)
        score = compute_score(s, config)
        assert 0 <= score <= 100


def test_score_band_mapping():
    assert score_band(95) == "Excellent"
    assert score_band(80) == "Good"
    assert score_band(60) == "Average"
    assert score_band(40) == "Below Average"
    assert score_band(20) == "Poor"


def test_score_zero_duration_neutral():
    from datetime import datetime, timezone
    config = Config()
    now = datetime.now(timezone.utc)
    s = Session(
        input_tokens=1000,
        output_tokens=500,
        started_at=now,
        stopped_at=now,  # zero duration
        status=SessionStatus.STOPPED,
        completion=CompletionLevel.PARTIAL,
    )
    score = compute_score(s, config)
    assert 0 <= score <= 100
