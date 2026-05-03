from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box
from rich.text import Text

from .insights import Insight, InsightSeverity
from .models import Session, SessionStatus
from .scoring import score_band

console = Console()


# ------------------------------------------------------------------
# Formatting helpers
# ------------------------------------------------------------------

def fmt_duration(seconds: Optional[float]) -> str:
    if seconds is None:
        return "—"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    return f"{m}m {s:02d}s"


def fmt_tokens(n: Optional[int]) -> str:
    if n is None:
        return "—"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(n)


def fmt_cost(usd: Optional[float]) -> str:
    if usd is None:
        return "—"
    if usd < 0.001:
        return f"${usd:.6f}"
    if usd < 0.01:
        return f"${usd:.4f}"
    return f"${usd:.3f}"


def fmt_score(score: Optional[float], has_token_data: bool = True) -> str:
    if score is None:
        return "—"
    prefix = "" if has_token_data else "~"
    return f"{prefix}{score:.0f}"


def fmt_datetime(dt: Optional[datetime]) -> str:
    if dt is None:
        return "—"
    local = dt.astimezone()
    return local.strftime("%Y-%m-%d %H:%M")


def _score_color(score: Optional[float]) -> str:
    if score is None:
        return "dim"
    if score >= 90:
        return "bright_green"
    if score >= 75:
        return "green"
    if score >= 55:
        return "yellow"
    if score >= 35:
        return "orange3"
    return "red"


def _status_color(status: SessionStatus) -> str:
    return {
        SessionStatus.ACTIVE: "bright_cyan",
        SessionStatus.STOPPED: "dim",
        SessionStatus.ABORTED: "red",
    }.get(status, "white")


# ------------------------------------------------------------------
# Session table
# ------------------------------------------------------------------

def render_session_table(sessions: list[Session], title: str = "Sessions") -> Table:
    table = Table(
        title=title,
        box=box.ROUNDED,
        header_style="bold",
        show_footer=True,
        expand=False,
    )
    table.add_column("ID", style="dim", no_wrap=True)
    table.add_column("Label")
    table.add_column("Model", no_wrap=True)
    table.add_column("Started", no_wrap=True)
    table.add_column("Duration", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("Cost", justify="right")
    table.add_column("Score", justify="right")
    table.add_column("Status")

    total_cost = 0.0
    total_tokens = 0

    for s in sessions:
        score_str = fmt_score(s.efficiency_score, s.has_token_data)
        score_color = _score_color(s.efficiency_score)
        status_color = _status_color(s.status)
        label = s.label or "[dim](none)[/dim]"
        tags_str = f" [dim][{', '.join(s.tags)}][/dim]" if s.tags else ""

        if s.cost_usd:
            total_cost += s.cost_usd
        if s.total_tokens:
            total_tokens += s.total_tokens

        live_duration = None
        if s.status == SessionStatus.ACTIVE:
            live_duration = (datetime.now(timezone.utc) - s.started_at).total_seconds()

        table.add_row(
            s.short_id,
            label + tags_str,
            s.model,
            fmt_datetime(s.started_at),
            fmt_duration(live_duration if s.status == SessionStatus.ACTIVE else s.duration_seconds),
            fmt_tokens(s.total_tokens),
            fmt_cost(s.cost_usd),
            Text(score_str, style=score_color),
            Text(s.status.value, style=status_color),
        )

    table.columns[6].footer = Text(fmt_cost(total_cost), style="bold")
    table.columns[5].footer = Text(fmt_tokens(total_tokens), style="bold")

    return table


# ------------------------------------------------------------------
# Single session summary panel
# ------------------------------------------------------------------

def render_session_panel(session: Session) -> Panel:
    score_color = _score_color(session.efficiency_score)
    band = score_band(session.efficiency_score) if session.efficiency_score is not None else "N/A"

    live_duration = None
    if session.status == SessionStatus.ACTIVE:
        live_duration = (datetime.now(timezone.utc) - session.started_at).total_seconds()

    lines = [
        f"[bold]ID:[/bold]         {session.short_id}  [dim]({session.id})[/dim]",
        f"[bold]Label:[/bold]      {session.label or '(none)'}",
        f"[bold]Model:[/bold]      {session.model}",
        f"[bold]Tags:[/bold]       {', '.join(session.tags) or '(none)'}",
        f"[bold]Started:[/bold]    {fmt_datetime(session.started_at)}",
        f"[bold]Duration:[/bold]   {fmt_duration(live_duration if session.status == SessionStatus.ACTIVE else session.duration_seconds)}",
        "",
        f"[bold]Input tokens:[/bold]   {fmt_tokens(session.input_tokens)}",
        f"[bold]Output tokens:[/bold]  {fmt_tokens(session.output_tokens)}",
        f"[bold]Total tokens:[/bold]   {fmt_tokens(session.total_tokens)}",
        f"[bold]Cost:[/bold]           {fmt_cost(session.cost_usd)}",
        "",
        f"[bold]Completion:[/bold]  {session.completion.value}",
        f"[bold]Score:[/bold]       [{score_color}]{fmt_score(session.efficiency_score, session.has_token_data)} — {band}[/{score_color}]",
    ]

    if session.notes:
        lines += ["", f"[bold]Notes:[/bold] {session.notes}"]

    status_color = _status_color(session.status)
    title = f"[{status_color}] Session {session.short_id} [{session.status.value}][/{status_color}]"
    return Panel("\n".join(lines), title=title, expand=False)


# ------------------------------------------------------------------
# Insights panel
# ------------------------------------------------------------------

_SEVERITY_STYLE = {
    InsightSeverity.WARNING: ("bold red", "Warning"),
    InsightSeverity.TIP: ("bold yellow", "Tip"),
    InsightSeverity.INFO: ("bold cyan", "Info"),
}


def render_insights(insights: list[Insight]) -> None:
    if not insights:
        console.print("[dim]No insights for this session.[/dim]")
        return

    for insight in insights:
        style, label = _SEVERITY_STYLE.get(insight.severity, ("white", "Note"))
        body = f"[{style}][{label}][/{style}] {insight.message}"
        if insight.detail:
            body += f"\n[dim]  {insight.detail}[/dim]"
        console.print(body)


# ------------------------------------------------------------------
# Report panels
# ------------------------------------------------------------------

def render_report_summary(
    sessions: list[Session],
    since_label: str = "",
) -> Panel:
    stopped = [s for s in sessions if s.status == SessionStatus.STOPPED]
    total_cost = sum(s.cost_usd for s in stopped if s.cost_usd)
    total_tokens_val = sum(s.total_tokens for s in stopped if s.total_tokens)
    total_seconds = sum(s.duration_seconds for s in stopped if s.duration_seconds)
    scores = [s.efficiency_score for s in stopped if s.efficiency_score is not None]
    avg_score = sum(scores) / len(scores) if scores else None

    lines = [
        f"[bold]Sessions:[/bold]     {len(stopped)}",
        f"[bold]Total time:[/bold]   {fmt_duration(total_seconds)}",
        f"[bold]Total tokens:[/bold] {fmt_tokens(total_tokens_val)}",
        f"[bold]Total cost:[/bold]   {fmt_cost(total_cost)}",
        f"[bold]Avg score:[/bold]    {fmt_score(avg_score)}",
    ]
    title = f"Summary{' — ' + since_label if since_label else ''}"
    return Panel("\n".join(lines), title=title, expand=False)
