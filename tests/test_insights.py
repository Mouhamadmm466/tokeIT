import pytest

from tokei.insights import run_insights
from tokei.models import CompletionLevel, Config, Session, SessionStatus
from tests.conftest import make_session


def _config(**kwargs) -> Config:
    return Config(**kwargs)


def test_rule_01_high_cost_fires():
    config = _config(insight_high_cost_usd=0.50)
    s = make_session()
    s.cost_usd = 1.00
    insights = run_insights(s, [], config)
    ids = [i.rule_id for i in insights]
    assert "HIGH_COST" in ids


def test_rule_01_below_threshold_no_fire():
    config = _config(insight_high_cost_usd=2.00)
    s = make_session()
    s.cost_usd = 0.10
    insights = run_insights(s, [], config)
    assert "HIGH_COST" not in [i.rule_id for i in insights]


def test_rule_02_high_output_ratio():
    config = _config(insight_high_token_ratio=2.0)
    s = make_session(input_tokens=100, output_tokens=500)
    insights = run_insights(s, [], config)
    assert "HIGH_OUTPUT_RATIO" in [i.rule_id for i in insights]


def test_rule_03_long_session():
    config = _config(insight_long_session_minutes=60.0)
    s = make_session(duration_minutes=120)
    insights = run_insights(s, [], config)
    assert "LONG_SESSION" in [i.rule_id for i in insights]


def test_rule_07_missing_label():
    config = Config()
    s = make_session()
    s.label = None
    insights = run_insights(s, [], config)
    assert "MISSING_LABEL" in [i.rule_id for i in insights]


def test_rule_08_no_token_data():
    config = Config()
    s = make_session()
    s.input_tokens = None
    s.output_tokens = None
    insights = run_insights(s, [], config)
    assert "NO_TOKEN_DATA" in [i.rule_id for i in insights]


def test_rule_04_above_average_needs_history():
    config = Config()
    s = make_session()
    s.cost_usd = 5.0
    # less than 5 sessions in history → should not fire
    insights = run_insights(s, [make_session() for _ in range(3)], config)
    assert "ABOVE_AVERAGE_COST" not in [i.rule_id for i in insights]


def test_rule_04_above_average_fires_with_history():
    config = Config()
    history = []
    for _ in range(10):
        h = make_session()
        h.cost_usd = 0.10
        h.status = SessionStatus.STOPPED
        history.append(h)
    s = make_session()
    s.cost_usd = 5.0
    insights = run_insights(s, history, config)
    assert "ABOVE_AVERAGE_COST" in [i.rule_id for i in insights]


def test_rule_06_streak_improvement():
    config = Config()
    s1, s2, s3 = make_session(), make_session(), make_session()
    s1.efficiency_score = 50.0
    s2.efficiency_score = 60.0
    s3.efficiency_score = 70.0
    for s in [s1, s2, s3]:
        s.status = SessionStatus.STOPPED
    # s3 is "current", history is [s1, s2]
    target = make_session()
    target.efficiency_score = 80.0
    insights = run_insights(target, [s1, s2, s3], config)
    assert "STREAK_IMPROVEMENT" in [i.rule_id for i in insights]


def test_rule_10_cache_savings_claude_only():
    config = Config()
    s = make_session(model="gpt-4o", input_tokens=50_000, output_tokens=1000)
    s.cache_read_tokens = None
    insights = run_insights(s, [], config)
    assert "CACHE_SAVINGS_AVAILABLE" not in [i.rule_id for i in insights]


def test_rule_10_cache_savings_fires_for_claude():
    config = Config()
    s = make_session(model="claude-sonnet-4", input_tokens=50_000, output_tokens=1000)
    s.cache_read_tokens = None
    insights = run_insights(s, [], config)
    assert "CACHE_SAVINGS_AVAILABLE" in [i.rule_id for i in insights]


def test_insights_sorted_by_severity():
    config = _config(insight_high_cost_usd=0.01, insight_long_session_minutes=10.0)
    s = make_session(duration_minutes=60, input_tokens=50_000, output_tokens=500)
    s.cost_usd = 1.0
    s.label = None
    s.cache_read_tokens = None
    insights = run_insights(s, [], config)
    severities = [i.severity.value for i in insights]
    # warnings must come before tips before info
    order = {"warning": 0, "tip": 1, "info": 2}
    for a, b in zip(severities, severities[1:]):
        assert order[a] <= order[b]


def test_broken_rule_does_not_crash():
    """Insight runner must never propagate exceptions from broken rules."""
    from tokei.insights import _RULES, run_insights, Insight
    config = Config()
    s = make_session()

    def bad_rule(session, history, cfg):
        raise RuntimeError("I am broken")

    original = _RULES.copy()
    _RULES.append(bad_rule)
    try:
        insights = run_insights(s, [], config)
        # should not raise
    finally:
        _RULES.pop()
