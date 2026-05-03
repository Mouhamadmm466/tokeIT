from __future__ import annotations

from datetime import datetime, timedelta, timezone
from enum import Enum
from statistics import mean, stdev
from typing import Optional

from pydantic import BaseModel

from .models import Config, Session, SessionStatus
from .pricing import cheaper_alternatives


class InsightSeverity(str, Enum):
    WARNING = "warning"
    TIP = "tip"
    INFO = "info"


class Insight(BaseModel):
    rule_id: str
    severity: InsightSeverity
    message: str
    detail: Optional[str] = None
    action: Optional[str] = None
    expected_saving: Optional[str] = None


_SEVERITY_ORDER = {
    InsightSeverity.WARNING: 0,
    InsightSeverity.TIP: 1,
    InsightSeverity.INFO: 2,
}

# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _stopped(sessions: list[Session]) -> list[Session]:
    return [s for s in sessions if s.status == SessionStatus.STOPPED]


def _with_tokens(sessions: list[Session]) -> list[Session]:
    return [s for s in sessions if s.has_token_data]


def _with_outcomes(sessions: list[Session]) -> list[Session]:
    return [s for s in sessions if s.has_git_outcome]


def _recent(sessions: list[Session], days: int = 7) -> list[Session]:
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    return [s for s in sessions if s.started_at >= cutoff]


# ------------------------------------------------------------------
# Rules — usage (rules 01–10, existing + improved)
# ------------------------------------------------------------------

def rule_01_high_cost(s: Session, h: list[Session], c: Config) -> Optional[Insight]:
    if s.cost_usd and s.cost_usd > c.insight_high_cost_usd:
        return Insight(
            rule_id="HIGH_COST",
            severity=InsightSeverity.WARNING,
            message=f"Session cost ${s.cost_usd:.4f} — above your ${c.insight_high_cost_usd:.2f} threshold",
            detail="This session cost more than your configured limit.",
            action="Break work into smaller focused sessions or switch to a cheaper model for exploration.",
        )
    return None


def rule_02_high_output_ratio(s: Session, h: list[Session], c: Config) -> Optional[Insight]:
    if s.input_tokens and s.output_tokens and s.input_tokens > 0:
        ratio = s.output_tokens / s.input_tokens
        if ratio > c.insight_high_token_ratio:
            return Insight(
                rule_id="HIGH_OUTPUT_RATIO",
                severity=InsightSeverity.TIP,
                message=f"Output/input token ratio is {ratio:.1f}x",
                detail="Large output relative to input. Fine for boilerplate — review if unexpected.",
            )
    return None


def rule_03_long_session(s: Session, h: list[Session], c: Config) -> Optional[Insight]:
    if s.duration_seconds and s.duration_seconds / 60 > c.insight_long_session_minutes:
        minutes = s.duration_seconds / 60
        return Insight(
            rule_id="LONG_SESSION",
            severity=InsightSeverity.WARNING,
            message=f"Session ran {minutes:.0f} minutes",
            detail="Long sessions accumulate context bloat and higher costs.",
            action="Use /compact or start a fresh session after each major milestone.",
        )
    return None


def rule_04_above_average_cost(s: Session, h: list[Session], c: Config) -> Optional[Insight]:
    recent = [x for x in h[-30:] if x.cost_usd is not None and x.status == SessionStatus.STOPPED]
    if len(recent) < 5 or s.cost_usd is None:
        return None
    avg = mean(x.cost_usd for x in recent)
    if avg <= 0:
        return None
    if s.cost_usd > avg * 1.5:
        pct = int(((s.cost_usd / avg) - 1) * 100)
        return Insight(
            rule_id="ABOVE_AVERAGE_COST",
            severity=InsightSeverity.INFO,
            message=f"Cost is {pct}% above your 30-session average (${avg:.4f})",
        )
    return None


def rule_05_below_average_efficiency(s: Session, h: list[Session], c: Config) -> Optional[Insight]:
    if s.efficiency_score is None:
        return None
    scored = [x for x in h[-30:] if x.efficiency_score is not None and x.status == SessionStatus.STOPPED]
    if len(scored) < 5:
        return None
    avg = mean(x.efficiency_score for x in scored)
    if s.efficiency_score < avg - 15:
        return Insight(
            rule_id="BELOW_AVERAGE_EFFICIENCY",
            severity=InsightSeverity.INFO,
            message=f"Efficiency score {s.efficiency_score:.0f} is below your recent average ({avg:.0f})",
            detail="Common causes: long idle time, blocked tasks, or many back-and-forth exchanges.",
        )
    return None


def rule_06_streak_improvement(s: Session, h: list[Session], c: Config) -> Optional[Insight]:
    scored = [x for x in h if x.efficiency_score is not None and x.status == SessionStatus.STOPPED][-3:]
    if len(scored) < 3:
        return None
    s1, s2, s3 = scored
    if s1.efficiency_score < s2.efficiency_score < s3.efficiency_score:
        return Insight(
            rule_id="STREAK_IMPROVEMENT",
            severity=InsightSeverity.INFO,
            message=f"3-session improvement streak — {s1.efficiency_score:.0f} → {s2.efficiency_score:.0f} → {s3.efficiency_score:.0f}",
        )
    return None


def rule_07_missing_label(s: Session, h: list[Session], c: Config) -> Optional[Insight]:
    if s.label is None:
        return Insight(
            rule_id="MISSING_LABEL",
            severity=InsightSeverity.TIP,
            message="Session has no label",
            action='Use --label to track work by feature. Enables per-feature cost analytics.',
        )
    return None


def rule_08_no_token_data(s: Session, h: list[Session], c: Config) -> Optional[Insight]:
    if not s.has_token_data:
        return Insight(
            rule_id="NO_TOKEN_DATA",
            severity=InsightSeverity.TIP,
            message="No token data recorded",
            action="Add tokens with `toke stop --input N --output N` or `toke detect`.",
        )
    return None


def rule_09_expensive_model(s: Session, h: list[Session], c: Config) -> Optional[Insight]:
    if s.label is None or s.cost_usd is None:
        return None
    label_sessions = [
        x for x in h
        if x.label == s.label and x.status == SessionStatus.STOPPED
        and x.cost_usd is not None and x.model == s.model
    ]
    if len(label_sessions) < 3:
        return None
    avg_cost = mean(x.cost_usd for x in label_sessions)
    if avg_cost < 0.50:
        return None
    alternatives = cheaper_alternatives(s.model)
    if not alternatives:
        return None
    best = alternatives[0]
    return Insight(
        rule_id="EXPENSIVE_MODEL",
        severity=InsightSeverity.TIP,
        message=f"'{s.label}' averaged ${avg_cost:.3f}/session on {s.model}",
        action=f"Consider {best.model} for exploratory work on this feature.",
        expected_saving="~50%+ cost reduction for similar tasks",
    )
    return None


def rule_10_cache_savings(s: Session, h: list[Session], c: Config) -> Optional[Insight]:
    if "claude" not in s.model.lower():
        return None
    if s.input_tokens and s.input_tokens > 10_000 and not s.cache_read_tokens:
        return Insight(
            rule_id="CACHE_SAVINGS_AVAILABLE",
            severity=InsightSeverity.TIP,
            message=f"Large input ({s.input_tokens:,} tokens) with no cache reads",
            action="Enable prompt caching to reduce costs significantly on repeated context.",
        )
    return None


# ------------------------------------------------------------------
# Rules — outcome-based (rules 11–16, new)
# ------------------------------------------------------------------

def rule_11_low_cost_per_commit(s: Session, h: list[Session], c: Config) -> Optional[Insight]:
    """Positive signal: cost per commit is well below historical average."""
    if s.cost_per_commit is None:
        return None
    past = [x.cost_per_commit for x in _with_outcomes(_stopped(h)) if x.cost_per_commit is not None]
    if len(past) < 3:
        return None
    avg = mean(past)
    if s.cost_per_commit < avg * 0.6:
        savings_pct = int((1 - s.cost_per_commit / avg) * 100)
        return Insight(
            rule_id="EFFICIENT_COMMIT",
            severity=InsightSeverity.INFO,
            message=f"${s.cost_per_commit:.3f}/commit — {savings_pct}% below your average (${avg:.3f})",
            detail="This was a highly efficient session. Note what you did differently.",
        )
    return None


def rule_12_high_cost_per_commit(s: Session, h: list[Session], c: Config) -> Optional[Insight]:
    """Warning: cost per commit is significantly above average."""
    if s.cost_per_commit is None:
        return None
    past = [x.cost_per_commit for x in _with_outcomes(_stopped(h)) if x.cost_per_commit is not None]
    if len(past) < 3:
        if s.cost_per_commit > 1.00:
            return Insight(
                rule_id="HIGH_COST_PER_COMMIT",
                severity=InsightSeverity.WARNING,
                message=f"${s.cost_per_commit:.3f}/commit — unusually expensive",
                action="Review whether this task needed this many tokens or if smaller sessions would help.",
            )
        return None
    avg = mean(past)
    if s.cost_per_commit > avg * 2.0:
        overage = int((s.cost_per_commit / avg - 1) * 100)
        return Insight(
            rule_id="HIGH_COST_PER_COMMIT",
            severity=InsightSeverity.WARNING,
            message=f"${s.cost_per_commit:.3f}/commit — {overage}% above your average (${avg:.3f})",
            action="Consider breaking this feature into smaller, more focused sessions.",
            expected_saving=f"~${s.cost_per_commit - avg:.3f} per commit if at average",
        )
    return None


def rule_13_high_retry_rate(s: Session, h: list[Session], c: Config) -> Optional[Insight]:
    """Prompt retries detected in transcript analysis."""
    if s.prompt_retry_count is None or s.conversation_depth is None:
        return None
    if s.conversation_depth > 0:
        retry_rate = s.prompt_retry_count / s.conversation_depth
        if retry_rate > 0.25:
            return Insight(
                rule_id="HIGH_RETRY_RATE",
                severity=InsightSeverity.TIP,
                message=f"High prompt retry rate detected ({s.prompt_retry_count} retries in {s.conversation_depth} exchanges)",
                detail="Repeated similar prompts indicate unclear initial instructions.",
                action="Front-load context: include your goal, constraints, and expected output format in the first message.",
            )
    return None


def rule_14_low_cache_hit_rate(s: Session, h: list[Session], c: Config) -> Optional[Insight]:
    """Cache hit rate dropped significantly from recent average."""
    if s.cache_hit_rate is None or "claude" not in s.model.lower():
        return None
    past_rates = [x.cache_hit_rate for x in _stopped(h) if x.cache_hit_rate is not None and "claude" in x.model.lower()]
    if len(past_rates) < 3:
        return None
    avg_rate = mean(past_rates)
    if s.cache_hit_rate < avg_rate - 0.20 and avg_rate > 0.30:
        est_waste_pct = int((avg_rate - s.cache_hit_rate) * 100)
        return Insight(
            rule_id="LOW_CACHE_HIT_RATE",
            severity=InsightSeverity.WARNING,
            message=f"Cache hit rate dropped to {s.cache_hit_rate:.0%} (your average: {avg_rate:.0%})",
            detail=f"You're re-sending ~{est_waste_pct}% more input tokens than usual.",
            action="Carry prior context forward when starting related sessions. Use /compact instead of starting fresh.",
        )
    return None


def rule_15_no_outcome_tracked(s: Session, h: list[Session], c: Config) -> Optional[Insight]:
    """Nudge user to track outcomes for better scoring."""
    if s.has_git_outcome:
        return None
    stopped_with_outcomes = _with_outcomes(_stopped(h))
    if len(stopped_with_outcomes) < 2:
        return Insight(
            rule_id="NO_OUTCOME_TRACKED",
            severity=InsightSeverity.TIP,
            message="No git outcome detected",
            detail="Link this session to actual work for richer efficiency scoring.",
            action="Run `toke outcome --commits 2 --lines 150` or work inside a git repo for auto-detection.",
        )
    return None


def rule_16_weekly_cost_spike(s: Session, h: list[Session], c: Config) -> Optional[Insight]:
    """Weekly spending is on track to exceed previous week by >50%."""
    now = datetime.now(timezone.utc)
    this_week_sessions = _recent(_stopped(h), days=7)
    last_week_sessions = [
        x for x in _stopped(h)
        if (now - timedelta(days=14)) <= x.started_at < (now - timedelta(days=7))
    ]
    if not this_week_sessions or not last_week_sessions:
        return None
    this_week_cost = sum(x.cost_usd for x in this_week_sessions if x.cost_usd)
    last_week_cost = sum(x.cost_usd for x in last_week_sessions if x.cost_usd)
    if last_week_cost <= 0:
        return None
    if this_week_cost > last_week_cost * 1.5:
        pct = int((this_week_cost / last_week_cost - 1) * 100)
        return Insight(
            rule_id="WEEKLY_COST_SPIKE",
            severity=InsightSeverity.WARNING,
            message=f"This week's spending (${this_week_cost:.2f}) is {pct}% above last week (${last_week_cost:.2f})",
            action="Review your most expensive sessions and identify tasks that could use a cheaper model.",
        )
    return None


# ------------------------------------------------------------------
# Runner
# ------------------------------------------------------------------

_RULES = [
    rule_01_high_cost,
    rule_02_high_output_ratio,
    rule_03_long_session,
    rule_04_above_average_cost,
    rule_05_below_average_efficiency,
    rule_06_streak_improvement,
    rule_07_missing_label,
    rule_08_no_token_data,
    rule_09_expensive_model,
    rule_10_cache_savings,
    rule_11_low_cost_per_commit,
    rule_12_high_cost_per_commit,
    rule_13_high_retry_rate,
    rule_14_low_cache_hit_rate,
    rule_15_no_outcome_tracked,
    rule_16_weekly_cost_spike,
]


def run_insights(
    session: Session,
    history: list[Session],
    config: Config,
) -> list[Insight]:
    results: list[Insight] = []
    for rule in _RULES:
        try:
            insight = rule(session, history, config)
            if insight is not None:
                results.append(insight)
        except Exception:
            pass
    results.sort(key=lambda i: _SEVERITY_ORDER.get(i.severity, 99))
    return results
