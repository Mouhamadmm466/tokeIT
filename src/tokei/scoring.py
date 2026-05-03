from __future__ import annotations

from statistics import mean
from typing import Optional

from .models import CompletionLevel, Config, Session


def _clamp(value: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, value))


def _token_efficiency_score(session: Session) -> float:
    if session.total_tokens is None or session.total_tokens == 0:
        return 50.0
    output = session.output_tokens or 0
    ratio = output / session.total_tokens
    raw = (ratio - 0.15) / (0.65 - 0.15)
    return _clamp(raw * 100)


def _time_efficiency_score(session: Session) -> float:
    if session.total_tokens is None or session.duration_seconds is None:
        return 50.0
    duration_minutes = session.duration_seconds / 60.0
    if duration_minutes <= 0:
        return 50.0
    tpm = session.total_tokens / duration_minutes
    raw = (tpm - 200) / (2500 - 200)
    return _clamp(raw * 100)


_COMPLETION_SCORES: dict[CompletionLevel, float] = {
    CompletionLevel.COMPLETED: 100.0,
    CompletionLevel.PARTIAL: 50.0,
    CompletionLevel.BLOCKED: 0.0,
}


def _completion_score(session: Session) -> float:
    return _COMPLETION_SCORES.get(session.completion, 50.0)


def _outcome_score(session: Session, history: list[Session]) -> float:
    """
    Score based on how much was produced per token spent.
    Compares this session's cost_per_commit (or cost_per_line) to historical average.
    Returns 50 (neutral) when no git data is available.
    """
    if not session.has_git_outcome:
        return 50.0

    # Primary signal: cost efficiency relative to personal baseline
    if session.cost_per_commit is not None:
        past = [
            s.cost_per_commit for s in history
            if s.cost_per_commit is not None and s.status.value == "stopped"
        ]
        if len(past) >= 3:
            avg = mean(past)
            if avg > 0:
                # Below average cost = better score
                ratio = session.cost_per_commit / avg
                # ratio 0.5 (50% of avg) → 100, ratio 1.0 (at avg) → 70, ratio 2.0 → 30
                raw = (2.0 - ratio) / (2.0 - 0.5) * 100
                return _clamp(raw)
        # No baseline yet: score based on absolute cost per commit
        # < $0.10/commit = excellent, > $1.00/commit = poor
        cpc = session.cost_per_commit
        raw = (1.0 - cpc) / (1.0 - 0.05) * 100
        return _clamp(raw)

    # Fallback: tokens per line of code
    if session.tokens_per_line is not None:
        tpl = session.tokens_per_line
        # < 10 tpl = excellent, > 200 tpl = poor
        raw = (200 - tpl) / (200 - 10) * 100
        return _clamp(raw)

    # Has git data but no cost — base on commits + files
    if (session.git_commits or 0) >= 1 and session.completion == CompletionLevel.COMPLETED:
        return 80.0

    return 50.0


def compute_score(
    session: Session,
    config: Config,
    history: Optional[list[Session]] = None,
) -> float:
    history = history or []

    has_outcome = session.has_git_outcome
    w1 = config.score_weight_token_efficiency
    w2 = config.score_weight_time_efficiency
    w3 = config.score_weight_completion
    w4 = config.score_weight_outcome if has_outcome else 0.0

    if has_outcome:
        # redistribute remaining weight proportionally when outcome is active
        total_base = w1 + w2 + w3
        scale = (1.0 - w4) / total_base if total_base else 1.0
        w1 *= scale
        w2 *= scale
        w3 *= scale

    score = (
        w1 * _token_efficiency_score(session)
        + w2 * _time_efficiency_score(session)
        + w3 * _completion_score(session)
        + w4 * _outcome_score(session, history)
    )
    return round(_clamp(score), 1)


def score_band(score: float) -> str:
    if score >= 90:
        return "Excellent"
    if score >= 75:
        return "Good"
    if score >= 55:
        return "Average"
    if score >= 35:
        return "Below Average"
    return "Poor"


def compute_goal_progress(
    metric: str,
    sessions: list[Session],
    period_days: int = 7,
) -> Optional[float]:
    """Return the current value for a goal metric over the given period."""
    from datetime import timedelta, timezone
    from datetime import datetime as dt

    cutoff = dt.now(timezone.utc) - timedelta(days=period_days)
    recent = [s for s in sessions if s.status.value == "stopped" and s.started_at >= cutoff]

    if not recent:
        return None

    if metric == "cost_per_session":
        costs = [s.cost_usd for s in recent if s.cost_usd is not None]
        return mean(costs) if costs else None

    if metric == "cost_per_commit":
        values = [s.cost_per_commit for s in recent if s.cost_per_commit is not None]
        return mean(values) if values else None

    if metric == "efficiency_score":
        scores = [s.efficiency_score for s in recent if s.efficiency_score is not None]
        return mean(scores) if scores else None

    if metric == "tokens_per_session":
        totals = [s.total_tokens for s in recent if s.total_tokens is not None]
        return mean(totals) if totals else None

    if metric == "cache_hit_rate":
        rates = [s.cache_hit_rate for s in recent if s.cache_hit_rate is not None]
        return mean(rates) if rates else None

    return None
