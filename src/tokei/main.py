from __future__ import annotations

import csv
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Annotated, Optional

import typer
from rich.console import Console

from tokei import __version__
from tokei.display import (
    console,
    fmt_cost,
    fmt_datetime,
    fmt_duration,
    fmt_tokens,
    render_insights,
    render_report_summary,
    render_session_panel,
    render_session_table,
)
from tokei.claude_detect import scan_transcripts
from tokei.git import scan_git_outcome
from tokei.insights import run_insights
from tokei.models import (
    CompletionLevel, Config, Goal, Session, SessionStatus, VALID_GOAL_METRICS,
)
from tokei.patterns import analyze_transcript
from tokei.pricing import BUILTIN_PRICING, PricingEntry, calculate_cost, resolve_model
from tokei.provider_sync import sync_all_providers
from tokei.providers import REGISTRY
from tokei.scoring import compute_goal_progress, compute_score
from tokei.storage import StorageManager

app = typer.Typer(
    name="toke",
    help="TokeIT — AI coding performance tracker",
    no_args_is_help=True,
    add_completion=False,
)

config_app = typer.Typer(help="Manage configuration and pricing", no_args_is_help=True)
app.add_typer(config_app, name="config")

DataDirArg = Annotated[Optional[str], typer.Option("--data-dir", envvar="TOKE_DATA_DIR", help="Override data directory")]


def _storage(data_dir: Optional[str]) -> StorageManager:
    return StorageManager(data_dir)


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"toke {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False, "--version", "-v", callback=_version_callback, is_eager=True, help="Show version"
    ),
) -> None:
    pass


# ------------------------------------------------------------------
# toke start
# ------------------------------------------------------------------

@app.command()
def start(
    label: Annotated[Optional[str], typer.Option("--label", "-l", help="Work label (feature/task)")] = None,
    model: Annotated[Optional[str], typer.Option("--model", "-m", help="AI model used")] = None,
    tag: Annotated[Optional[list[str]], typer.Option("--tag", "-t", help="Tag (repeatable)")] = None,
    note: Annotated[Optional[str], typer.Option("--note", "-n", help="Opening note")] = None,
    data_dir: DataDirArg = None,
) -> None:
    """Start a new coding session."""
    storage = _storage(data_dir)
    config = storage.load_config()

    active = storage.get_active()
    if active:
        console.print(
            f"[yellow]Warning:[/yellow] Session [bold]{active.short_id}[/bold] is already active "
            f"(label: {active.label or '(none)'}, started {fmt_datetime(active.started_at)})"
        )
        stop_it = typer.confirm("Stop it first?", default=False)
        if stop_it:
            active.status = SessionStatus.ABORTED
            active.stopped_at = datetime.now(timezone.utc)
            storage.update_session(active)
            console.print(f"[dim]Session {active.short_id} aborted.[/dim]")
        else:
            console.print("[red]Aborted.[/red]")
            raise typer.Exit(1)

    chosen_model = model or config.default_model
    session = Session(
        label=label,
        tags=tag or [],
        model=chosen_model,
        notes=note,
    )
    storage.add_session(session)
    console.print(
        f"[bold green]Started[/bold green] session [bold]{session.short_id}[/bold] "
        f"| model: [cyan]{chosen_model}[/cyan]"
        + (f" | label: [bold]{label}[/bold]" if label else "")
    )


# ------------------------------------------------------------------
# toke stop
# ------------------------------------------------------------------

@app.command()
def stop(
    input_tokens: Annotated[Optional[int], typer.Option("--input", "-i", help="Input tokens used")] = None,
    output_tokens: Annotated[Optional[int], typer.Option("--output", "-o", help="Output tokens used")] = None,
    cache_read: Annotated[Optional[int], typer.Option("--cache-read", help="Cache read tokens (Claude)")] = None,
    cache_write: Annotated[Optional[int], typer.Option("--cache-write", help="Cache write tokens (Claude)")] = None,
    cost_override: Annotated[Optional[float], typer.Option("--cost", help="Override computed cost (USD)")] = None,
    completion: Annotated[CompletionLevel, typer.Option("--completion", "-c", help="Task completion level")] = CompletionLevel.PARTIAL,
    note: Annotated[Optional[str], typer.Option("--note", "-n", help="Closing note")] = None,
    session_id: Annotated[Optional[str], typer.Option("--session", "-s", help="Target session short ID")] = None,
    no_detect: Annotated[bool, typer.Option("--no-detect", help="Skip Claude Code auto-detection")] = False,
    data_dir: DataDirArg = None,
) -> None:
    """Stop the active session and record token usage."""
    storage = _storage(data_dir)
    config = storage.load_config()

    if session_id:
        session = storage.get_by_id(session_id)
        if session is None:
            console.print(f"[red]Session {session_id!r} not found.[/red]")
            raise typer.Exit(1)
    else:
        session = storage.get_active()
        if session is None:
            console.print("[red]No active session. Use `toke start` to begin one.[/red]")
            raise typer.Exit(1)

    stopped_at = datetime.now(timezone.utc)
    session.stopped_at = stopped_at
    session.status = SessionStatus.STOPPED
    session.completion = completion

    manual_tokens = any(v is not None for v in [input_tokens, output_tokens, cache_read, cache_write])

    if manual_tokens or no_detect:
        # manual entry always wins
        if input_tokens is not None:
            session.input_tokens = input_tokens
        if output_tokens is not None:
            session.output_tokens = output_tokens
        if cache_read is not None:
            session.cache_read_tokens = cache_read
        if cache_write is not None:
            session.cache_write_tokens = cache_write
    else:
        # auto-detect from Claude Code transcripts
        detected = scan_transcripts(
            start_time=session.started_at,
            end_time=stopped_at,
        )
        if detected.has_data:
            session.input_tokens = detected.input_tokens
            session.output_tokens = detected.output_tokens
            session.cache_read_tokens = detected.cache_read_tokens or None
            session.cache_write_tokens = detected.cache_write_tokens or None
            if detected.dominant_model and session.model == config.default_model:
                session.model = detected.dominant_model
            console.print(
                f"[dim]Auto-detected {detected.message_count} messages from Claude Code "
                f"({session.input_tokens:,} input / {session.output_tokens:,} output tokens)[/dim]"
            )

    if note:
        existing = session.notes or ""
        session.notes = (existing + "\n" + note).strip()

    # auto-detect git outcome
    if config.git_auto_detect and not no_detect:
        git = scan_git_outcome(since=session.started_at)
        if git and git.has_data:
            session.git_commits = git.commits
            session.git_lines_added = git.lines_added
            session.git_lines_removed = git.lines_removed
            session.git_files_changed = git.files_changed
            session.git_branch = git.branch
            console.print(
                f"[dim]Git: {git.commits} commit(s), +{git.lines_added}/-{git.lines_removed} lines, "
                f"{git.files_changed} file(s)[/dim]"
            )
        elif git:
            session.git_branch = git.branch

    # analyze prompt patterns from transcript
    if not no_detect and session.started_at and stopped_at:
        profile = analyze_transcript(
            start_time=session.started_at,
            end_time=stopped_at,
        )
        if profile.has_data:
            session.prompt_retry_count = profile.retry_count
            session.prompt_avg_input_per_msg = profile.avg_input_per_message
            session.cache_hit_rate = profile.cache_hit_rate
            session.conversation_depth = profile.total_exchanges

    # cost
    if cost_override is not None:
        session.cost_usd = cost_override
        session.cost_overridden = True
    else:
        pricing_entry = resolve_model(session.model, config)
        if pricing_entry:
            session.cost_usd = calculate_cost(session, pricing_entry)
        elif session.has_token_data:
            console.print(f"[yellow]Warning:[/yellow] Unknown model '{session.model}' — cost not calculated.")

    # score (pass history for outcome-relative scoring)
    history = storage.list_sessions(status=SessionStatus.STOPPED)
    session.efficiency_score = compute_score(session, config, history)

    storage.update_session(session)

    console.print(render_session_panel(session))

    # insights
    insights = run_insights(session, history, config)
    if insights:
        console.print()
        render_insights(insights)

    # goal progress
    goals = storage.list_goals()
    if goals:
        _print_goal_progress(goals, history + [session])


# ------------------------------------------------------------------
# toke abort
# ------------------------------------------------------------------

@app.command()
def abort(
    session_id: Annotated[Optional[str], typer.Option("--session", "-s", help="Target session short ID")] = None,
    data_dir: DataDirArg = None,
) -> None:
    """Abort the active session without recording token data."""
    storage = _storage(data_dir)

    session = storage.get_by_id(session_id) if session_id else storage.get_active()
    if session is None:
        console.print("[red]No active session found.[/red]")
        raise typer.Exit(1)

    session.stopped_at = datetime.now(timezone.utc)
    session.status = SessionStatus.ABORTED
    storage.update_session(session)
    console.print(f"[dim]Session {session.short_id} aborted.[/dim]")


# ------------------------------------------------------------------
# toke status
# ------------------------------------------------------------------

@app.command()
def status(
    all_sessions: Annotated[bool, typer.Option("--all", "-a", help="Show last N sessions")] = False,
    n: Annotated[int, typer.Option("--n", help="Number of sessions to show with --all")] = 10,
    data_dir: DataDirArg = None,
) -> None:
    """Show the active session or recent session list."""
    storage = _storage(data_dir)

    if all_sessions:
        sessions = storage.list_sessions(limit=n)
        if not sessions:
            console.print("[dim]No sessions recorded yet.[/dim]")
            return
        console.print(render_session_table(sessions))
        return

    active = storage.get_active()
    if active is None:
        console.print("[dim]No active session. Use [bold]toke start[/bold] to begin.[/dim]")
        return
    console.print(render_session_panel(active))


# ------------------------------------------------------------------
# toke log
# ------------------------------------------------------------------

def _parse_since(since: Optional[str]) -> Optional[datetime]:
    if since is None:
        return None
    since = since.strip().lower()
    if since == "today":
        now = datetime.now(timezone.utc)
        return now.replace(hour=0, minute=0, second=0, microsecond=0)
    if since.endswith("d"):
        days = int(since[:-1])
        return datetime.now(timezone.utc) - timedelta(days=days)
    if since.endswith("h"):
        hours = int(since[:-1])
        return datetime.now(timezone.utc) - timedelta(hours=hours)
    # try ISO date
    try:
        dt = datetime.fromisoformat(since)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        raise typer.BadParameter(f"Cannot parse --since value: {since!r}. Use '7d', '24h', 'today', or ISO date.")


@app.command()
def log(
    label: Annotated[Optional[str], typer.Option("--label", "-l", help="Filter by label (substring)")] = None,
    model: Annotated[Optional[str], typer.Option("--model", "-m", help="Filter by model")] = None,
    tag: Annotated[Optional[str], typer.Option("--tag", "-t", help="Filter by tag")] = None,
    since: Annotated[Optional[str], typer.Option("--since", help="Since date/duration: 7d, 24h, today, ISO")] = None,
    limit: Annotated[int, typer.Option("--limit", help="Max rows")] = 20,
    fmt: Annotated[str, typer.Option("--format", "-f", help="Output format: table|json|csv")] = "table",
    data_dir: DataDirArg = None,
) -> None:
    """List session history with optional filters."""
    storage = _storage(data_dir)
    since_dt = _parse_since(since)
    sessions = storage.list_sessions(label=label, model=model, tag=tag, since_dt=since_dt, limit=limit)

    if not sessions:
        console.print("[dim]No sessions found matching the given filters.[/dim]")
        return

    if fmt == "json":
        data = [s.model_dump(mode="json") for s in sessions]
        typer.echo(json.dumps(data, indent=2, default=str))
        return

    if fmt == "csv":
        writer = csv.DictWriter(
            sys.stdout,
            fieldnames=["id", "label", "model", "started_at", "duration_s",
                        "input_tokens", "output_tokens", "cost_usd", "efficiency_score", "status"],
        )
        writer.writeheader()
        for s in sessions:
            writer.writerow({
                "id": s.short_id,
                "label": s.label or "",
                "model": s.model,
                "started_at": s.started_at.isoformat(),
                "duration_s": s.duration_seconds or "",
                "input_tokens": s.input_tokens or "",
                "output_tokens": s.output_tokens or "",
                "cost_usd": s.cost_usd or "",
                "efficiency_score": s.efficiency_score or "",
                "status": s.status.value,
            })
        return

    console.print(render_session_table(sessions))


# ------------------------------------------------------------------
# toke report
# ------------------------------------------------------------------

@app.command()
def report(
    since: Annotated[str, typer.Option("--since", help="Time window")] = "30d",
    label: Annotated[Optional[str], typer.Option("--label", "-l", help="Scope to label")] = None,
    model: Annotated[Optional[str], typer.Option("--model", "-m", help="Scope to model")] = None,
    group_by: Annotated[str, typer.Option("--group-by", "-g", help="Group by: label|model|day|week")] = "label",
    data_dir: DataDirArg = None,
) -> None:
    """Aggregated usage report."""
    from collections import defaultdict
    from rich.table import Table
    from rich import box as rbox

    storage = _storage(data_dir)
    config = storage.load_config()
    since_dt = _parse_since(since)
    sessions = storage.list_sessions(label=label, model=model, since_dt=since_dt, status=SessionStatus.STOPPED)

    if not sessions:
        console.print("[dim]No stopped sessions found for this period.[/dim]")
        return

    console.print(render_report_summary(sessions, since_label=since))
    console.print()

    # grouping
    groups: dict[str, list[Session]] = defaultdict(list)
    for s in sessions:
        if group_by == "label":
            key = s.label or "(unlabeled)"
        elif group_by == "model":
            key = s.model
        elif group_by == "day":
            key = s.started_at.astimezone().strftime("%Y-%m-%d")
        elif group_by == "week":
            key = "W" + s.started_at.astimezone().strftime("%Y-%W")
        else:
            key = "(all)"
        groups[key].append(s)

    table = Table(
        title=f"Breakdown by {group_by}",
        box=rbox.ROUNDED,
        header_style="bold",
    )
    table.add_column(group_by.capitalize())
    table.add_column("Sessions", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("Cost", justify="right")
    table.add_column("Avg Score", justify="right")
    table.add_column("Total Time", justify="right")

    for key in sorted(groups):
        grp = groups[key]
        total_cost = sum(s.cost_usd for s in grp if s.cost_usd)
        total_tok = sum(s.total_tokens for s in grp if s.total_tokens)
        total_sec = sum(s.duration_seconds for s in grp if s.duration_seconds)
        scores = [s.efficiency_score for s in grp if s.efficiency_score is not None]
        avg_score = sum(scores) / len(scores) if scores else None
        table.add_row(
            key,
            str(len(grp)),
            fmt_tokens(total_tok),
            fmt_cost(total_cost),
            fmt_tokens(int(avg_score)) if avg_score else "—",
            fmt_duration(total_sec),
        )

    console.print(table)

    # top 3 insights from most recent session
    if sessions:
        most_recent = sessions[0]
        config_obj = storage.load_config()
        insights = run_insights(most_recent, sessions[1:], config_obj)[:3]
        if insights:
            console.print()
            console.print("[bold]Top insights[/bold]")
            render_insights(insights)


# ------------------------------------------------------------------
# toke add
# ------------------------------------------------------------------

@app.command()
def add(
    label: Annotated[str, typer.Option("--label", "-l", help="Work label")] = ...,
    model: Annotated[str, typer.Option("--model", "-m", help="AI model")] = ...,
    started: Annotated[str, typer.Option("--started", help="Start datetime (ISO or 'YYYY-MM-DD HH:MM')")] = ...,
    duration: Annotated[int, typer.Option("--duration", "-d", help="Duration in minutes")] = ...,
    input_tokens: Annotated[Optional[int], typer.Option("--input", "-i")] = None,
    output_tokens: Annotated[Optional[int], typer.Option("--output", "-o")] = None,
    cost_override: Annotated[Optional[float], typer.Option("--cost")] = None,
    completion: Annotated[CompletionLevel, typer.Option("--completion", "-c")] = CompletionLevel.COMPLETED,
    note: Annotated[Optional[str], typer.Option("--note", "-n")] = None,
    tag: Annotated[Optional[list[str]], typer.Option("--tag", "-t")] = None,
    data_dir: DataDirArg = None,
) -> None:
    """Retroactively add a completed session."""
    storage = _storage(data_dir)
    config = storage.load_config()

    try:
        started_dt = datetime.fromisoformat(started)
        if not started_dt.tzinfo:
            started_dt = started_dt.replace(tzinfo=timezone.utc)
    except ValueError:
        console.print(f"[red]Cannot parse --started value: {started!r}[/red]")
        raise typer.Exit(1)

    stopped_dt = started_dt + timedelta(minutes=duration)

    session = Session(
        label=label,
        model=model,
        tags=tag or [],
        started_at=started_dt,
        stopped_at=stopped_dt,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        completion=completion,
        status=SessionStatus.STOPPED,
        notes=note,
    )

    if cost_override is not None:
        session.cost_usd = cost_override
        session.cost_overridden = True
    else:
        pricing_entry = resolve_model(model, config)
        if pricing_entry:
            session.cost_usd = calculate_cost(session, pricing_entry)

    session.efficiency_score = compute_score(session, config)
    storage.add_session(session)
    console.print(render_session_panel(session))


# ------------------------------------------------------------------
# toke watch
# ------------------------------------------------------------------

@app.command()
def watch(
    timeout: Annotated[int, typer.Option("--timeout", "-t", help="Inactivity timeout in minutes before auto-closing a session")] = 20,
    install: Annotated[bool, typer.Option("--install", help="Install as a macOS login item (runs at startup)")] = False,
    uninstall: Annotated[bool, typer.Option("--uninstall", help="Remove the macOS login item")] = False,
    data_dir: DataDirArg = None,
) -> None:
    """Auto-track all Claude Code sessions. No toke start/stop needed."""
    import signal
    from rich.live import Live
    from rich.table import Table
    from rich import box as rbox
    from rich.text import Text

    if install:
        _install_launch_agent()
        return
    if uninstall:
        _uninstall_launch_agent()
        return

    storage = _storage(data_dir)
    from tokei.auto_tracker import AutoTracker, ActiveSession

    completed: list[tuple[str, str, str]] = []  # (label, cost, score)

    def on_start(active: ActiveSession) -> None:
        pass  # live display handles rendering

    def on_end(session, active: ActiveSession) -> None:
        label = session.label or active.project_name
        cost = fmt_cost(session.cost_usd) if session.cost_usd else "$0.000"
        score = f"{session.efficiency_score:.0f}" if session.efficiency_score else "—"
        completed.append((label, cost, score))
        if len(completed) > 10:
            completed.pop(0)

    tracker = AutoTracker(
        storage=storage,
        inactivity_minutes=timeout,
        on_session_start=on_start,
        on_session_end=on_end,
    )

    # sync all providers once on startup
    available = [a for a in REGISTRY.available_instances()]
    provider_names = [a.display_name for a in available if a.provider_id != "claude_code"]
    if provider_names:
        console.print(f"[dim]Syncing {', '.join(provider_names)}...[/dim]")
        imported = sync_all_providers(storage, lookback_days=30)
        if imported:
            console.print(f"[dim]Imported {sum(imported.values())} sessions from: {', '.join(imported.keys())}[/dim]")

    def _build_display() -> Table:
        table = Table(box=rbox.MINIMAL, show_header=False, padding=(0, 1))
        table.add_column(width=40)
        table.add_column(justify="right", width=12)
        table.add_column(justify="right", width=10)
        table.add_column(justify="right", width=8)

        active = tracker.active_sessions()

        if not active and not completed:
            table.add_row(
                "[dim]Watching all AI tools — waiting for activity…[/dim]",
                "", "", "",
            )
        else:
            if active:
                for a in active:
                    elapsed = (datetime.now(timezone.utc) - a.started_at).total_seconds()
                    table.add_row(
                        f"[green]● LIVE[/green]  [bold]{a.project_name}[/bold]",
                        f"[dim]{fmt_tokens(a.total_tokens)}[/dim]",
                        f"[dim]{fmt_duration(elapsed)}[/dim]",
                        f"[cyan]{fmt_cost(_estimate_cost(a))}[/cyan]",
                    )

            if completed:
                for label, cost, score in reversed(completed[-5:]):
                    table.add_row(
                        f"  [dim]✓[/dim]  {label}",
                        "",
                        f"[dim]{cost}[/dim]",
                        f"[dim]{score}[/dim]",
                    )

        return table

    def _stop(sig, frame):
        tracker.stop()

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    console.print(f"[bold]toke watch[/bold] [dim]· timeout: {timeout}min · Ctrl+C to stop[/dim]")
    console.print()

    # run tracker in background thread, update display in foreground
    import threading
    t = threading.Thread(target=tracker.start, daemon=True)
    t.start()

    with Live(refresh_per_second=2, console=console) as live:
        while t.is_alive():
            live.update(_build_display())
            time.sleep(0.5)

    console.print("[dim]Watcher stopped.[/dim]")


def _estimate_cost(active) -> Optional[float]:
    """Quick cost estimate for live display."""
    from tokei.pricing import BUILTIN_PRICING, normalize_model_name
    model = active.model or ""
    for entry in BUILTIN_PRICING:
        if normalize_model_name(entry.model) == normalize_model_name(model) or normalize_model_name(model) in [normalize_model_name(a) for a in entry.aliases]:
            inp = (active.input_tokens / 1_000_000) * entry.input_per_1m
            out = (active.output_tokens / 1_000_000) * entry.output_per_1m
            cr = (active.cache_read_tokens / 1_000_000) * entry.cache_read_per_1m
            return round(inp + out + cr, 4)
    return None


def _install_launch_agent() -> None:
    """Install toke watch as a macOS LaunchAgent (runs at login)."""
    import shutil
    import subprocess

    toke_path = shutil.which("toke")
    if not toke_path:
        console.print("[red]Cannot find `toke` in PATH. Install the package first.[/red]")
        raise typer.Exit(1)

    plist_dir = Path.home() / "Library" / "LaunchAgents"
    plist_dir.mkdir(parents=True, exist_ok=True)
    plist_path = plist_dir / "com.tokei.watch.plist"

    log_dir = Path.home() / ".toke" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    plist_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.tokei.watch</string>
    <key>ProgramArguments</key>
    <array>
        <string>{toke_path}</string>
        <string>watch</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>StandardOutPath</key>
    <string>{log_dir}/watch.log</string>
    <key>StandardErrorPath</key>
    <string>{log_dir}/watch.err</string>
</dict>
</plist>
"""
    plist_path.write_text(plist_content)

    try:
        subprocess.run(["launchctl", "load", str(plist_path)], check=True, capture_output=True)
        console.print(f"[green]✓[/green] toke watch installed as a login item.")
        console.print(f"[dim]It will start automatically at login.[/dim]")
        console.print(f"[dim]Logs: {log_dir}/watch.log[/dim]")
    except subprocess.CalledProcessError:
        console.print(f"[green]✓[/green] Plist written to {plist_path}")
        console.print("[dim]Run `launchctl load ~/Library/LaunchAgents/com.tokei.watch.plist` to activate.[/dim]")


def _uninstall_launch_agent() -> None:
    import subprocess

    plist_path = Path.home() / "Library" / "LaunchAgents" / "com.tokei.watch.plist"
    if not plist_path.exists():
        console.print("[dim]No launch agent installed.[/dim]")
        return

    try:
        subprocess.run(["launchctl", "unload", str(plist_path)], capture_output=True)
    except Exception:
        pass

    plist_path.unlink()
    console.print("[green]✓[/green] toke watch login item removed.")


# ------------------------------------------------------------------
# toke edit
# ------------------------------------------------------------------

@app.command()
def edit(
    session_id: Annotated[str, typer.Argument(help="Session short ID or full UUID")],
    label: Annotated[Optional[str], typer.Option("--label", "-l")] = None,
    note: Annotated[Optional[str], typer.Option("--note", "-n")] = None,
    tag: Annotated[Optional[list[str]], typer.Option("--tag", "-t")] = None,
    model: Annotated[Optional[str], typer.Option("--model", "-m")] = None,
    input_tokens: Annotated[Optional[int], typer.Option("--input", "-i")] = None,
    output_tokens: Annotated[Optional[int], typer.Option("--output", "-o")] = None,
    cost_override: Annotated[Optional[float], typer.Option("--cost")] = None,
    data_dir: DataDirArg = None,
) -> None:
    """Edit fields of an existing session."""
    storage = _storage(data_dir)
    config = storage.load_config()

    session = storage.get_by_id(session_id)
    if session is None:
        console.print(f"[red]Session {session_id!r} not found.[/red]")
        raise typer.Exit(1)

    changed_tokens = False

    if label is not None:
        session.label = label
    if note is not None:
        session.notes = note
    if tag is not None:
        session.tags = tag
    if model is not None:
        session.model = model
        changed_tokens = True
    if input_tokens is not None:
        session.input_tokens = input_tokens
        changed_tokens = True
    if output_tokens is not None:
        session.output_tokens = output_tokens
        changed_tokens = True
    if cost_override is not None:
        session.cost_usd = cost_override
        session.cost_overridden = True

    if changed_tokens and not session.cost_overridden:
        pricing_entry = resolve_model(session.model, config)
        if pricing_entry:
            session.cost_usd = calculate_cost(session, pricing_entry)
        session.efficiency_score = compute_score(session, config)

    storage.update_session(session)
    console.print(render_session_panel(session))


# ------------------------------------------------------------------
# toke delete
# ------------------------------------------------------------------

@app.command()
def delete(
    session_id: Annotated[str, typer.Argument(help="Session short ID or full UUID")],
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip confirmation")] = False,
    data_dir: DataDirArg = None,
) -> None:
    """Delete a session."""
    storage = _storage(data_dir)

    session = storage.get_by_id(session_id)
    if session is None:
        console.print(f"[red]Session {session_id!r} not found.[/red]")
        raise typer.Exit(1)

    console.print(render_session_panel(session))
    if not yes:
        confirmed = typer.confirm(f"Delete session {session.short_id}?", default=False)
        if not confirmed:
            console.print("[dim]Cancelled.[/dim]")
            raise typer.Exit()

    storage.delete_session(session.id)
    console.print(f"[green]Session {session.short_id} deleted.[/green]")


# ------------------------------------------------------------------
# toke detect
# ------------------------------------------------------------------

@app.command()
def detect(
    session_id: Annotated[Optional[str], typer.Argument(help="Session short ID (default: most recent stopped)")] = None,
    force: Annotated[bool, typer.Option("--force", "-f", help="Overwrite existing token data")] = False,
    data_dir: DataDirArg = None,
) -> None:
    """Auto-detect token usage from Claude Code transcripts for a session."""
    storage = _storage(data_dir)
    config = storage.load_config()

    if session_id:
        session = storage.get_by_id(session_id)
        if session is None:
            console.print(f"[red]Session {session_id!r} not found.[/red]")
            raise typer.Exit(1)
    else:
        sessions = storage.list_sessions(status=SessionStatus.STOPPED, limit=1)
        if not sessions:
            console.print("[dim]No stopped sessions found.[/dim]")
            raise typer.Exit(1)
        session = sessions[0]

    if session.stopped_at is None:
        console.print("[red]Session has no stop time — stop it first with `toke stop`.[/red]")
        raise typer.Exit(1)

    if session.has_token_data and not force:
        console.print(
            f"[yellow]Session {session.short_id} already has token data "
            f"({session.input_tokens:,} in / {session.output_tokens:,} out). "
            "Use --force to overwrite.[/yellow]"
        )
        raise typer.Exit(1)

    detected = scan_transcripts(
        start_time=session.started_at,
        end_time=session.stopped_at,
    )

    if not detected.has_data:
        console.print(
            f"[yellow]No Claude Code messages found between "
            f"{session.started_at.astimezone().strftime('%H:%M:%S')} and "
            f"{session.stopped_at.astimezone().strftime('%H:%M:%S')}.[/yellow]"
        )
        raise typer.Exit(1)

    session.input_tokens = detected.input_tokens
    session.output_tokens = detected.output_tokens
    session.cache_read_tokens = detected.cache_read_tokens or None
    session.cache_write_tokens = detected.cache_write_tokens or None

    if detected.dominant_model:
        session.model = detected.dominant_model

    pricing_entry = resolve_model(session.model, config)
    if pricing_entry and not session.cost_overridden:
        session.cost_usd = calculate_cost(session, pricing_entry)

    session.efficiency_score = compute_score(session, config)
    storage.update_session(session)

    console.print(
        f"[green]Detected {detected.message_count} messages[/green] "
        f"| {session.input_tokens:,} input / {session.output_tokens:,} output tokens"
    )
    console.print(render_session_panel(session))


# ------------------------------------------------------------------
# toke insights
# ------------------------------------------------------------------

@app.command()
def insights(
    session_id: Annotated[Optional[str], typer.Option("--session", "-s", help="Run against specific session")] = None,
    all_sessions: Annotated[bool, typer.Option("--all", "-a", help="Aggregate across last 30 days")] = False,
    data_dir: DataDirArg = None,
) -> None:
    """Show insights and recommendations."""
    storage = _storage(data_dir)
    config = storage.load_config()

    if session_id:
        target = storage.get_by_id(session_id)
        if target is None:
            console.print(f"[red]Session {session_id!r} not found.[/red]")
            raise typer.Exit(1)
    else:
        sessions = storage.list_sessions(status=SessionStatus.STOPPED, limit=1)
        if not sessions:
            console.print("[dim]No stopped sessions found.[/dim]")
            return
        target = sessions[0]

    history = storage.list_sessions(status=SessionStatus.STOPPED)
    insight_list = run_insights(target, [s for s in history if s.id != target.id], config)

    console.print(f"[bold]Insights for session {target.short_id}[/bold] (label: {target.label or '(none)'})")
    console.print()
    render_insights(insight_list)


# ------------------------------------------------------------------
# toke export
# ------------------------------------------------------------------

@app.command()
def export(
    fmt: Annotated[str, typer.Option("--format", "-f", help="Export format: json|csv")] = "json",
    since: Annotated[Optional[str], typer.Option("--since", help="Time window")] = None,
    output: Annotated[Optional[str], typer.Option("--output", "-o", help="Output file path")] = None,
    data_dir: DataDirArg = None,
) -> None:
    """Export session data as JSON or CSV."""
    storage = _storage(data_dir)
    since_dt = _parse_since(since)
    sessions = storage.list_sessions(since_dt=since_dt)

    if fmt == "csv":
        rows = [
            {
                "id": s.id,
                "short_id": s.short_id,
                "label": s.label or "",
                "model": s.model,
                "tags": "|".join(s.tags),
                "started_at": s.started_at.isoformat(),
                "stopped_at": s.stopped_at.isoformat() if s.stopped_at else "",
                "duration_seconds": s.duration_seconds or "",
                "input_tokens": s.input_tokens or "",
                "output_tokens": s.output_tokens or "",
                "cache_read_tokens": s.cache_read_tokens or "",
                "cache_write_tokens": s.cache_write_tokens or "",
                "cost_usd": s.cost_usd or "",
                "efficiency_score": s.efficiency_score or "",
                "completion": s.completion.value,
                "status": s.status.value,
                "notes": s.notes or "",
            }
            for s in sessions
        ]
        content = ""
        if rows:
            import io
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
            content = buf.getvalue()
    else:
        from tokei.storage import StorageEnvelope
        envelope = StorageEnvelope(sessions=sessions)
        content = envelope.model_dump_json(indent=2)

    if output:
        from pathlib import Path
        Path(output).write_text(content)
        console.print(f"[green]Exported {len(sessions)} sessions to {output}[/green]")
    else:
        typer.echo(content)


# ------------------------------------------------------------------
# toke config
# ------------------------------------------------------------------

@config_app.command("show")
def config_show(
    data_dir: DataDirArg = None,
) -> None:
    """Show current configuration."""
    storage = _storage(data_dir)
    config = storage.load_config()
    console.print_json(config.model_dump_json(indent=2))


_SCALAR_KEYS = {
    "default_model",
    "insight_high_cost_usd",
    "insight_long_session_minutes",
    "score_weight_token_efficiency",
    "score_weight_time_efficiency",
    "score_weight_completion",
    "insight_high_token_ratio",
}


@config_app.command("set")
def config_set(
    key: Annotated[str, typer.Argument(help=f"Config key: {', '.join(sorted(_SCALAR_KEYS))}")],
    value: Annotated[str, typer.Argument(help="New value")],
    data_dir: DataDirArg = None,
) -> None:
    """Set a configuration value."""
    if key not in _SCALAR_KEYS:
        console.print(f"[red]Unknown key {key!r}. Valid keys: {', '.join(sorted(_SCALAR_KEYS))}[/red]")
        raise typer.Exit(1)

    storage = _storage(data_dir)
    config = storage.load_config()
    current = getattr(config, key)

    try:
        if isinstance(current, float):
            parsed = float(value)
        elif isinstance(current, int):
            parsed = int(value)
        else:
            parsed = value
    except ValueError:
        console.print(f"[red]Cannot parse {value!r} as {type(current).__name__}[/red]")
        raise typer.Exit(1)

    setattr(config, key, parsed)

    # validate weights sum
    total_weight = (
        config.score_weight_token_efficiency
        + config.score_weight_time_efficiency
        + config.score_weight_completion
    )
    if abs(total_weight - 1.0) > 0.01:
        console.print(
            f"[yellow]Warning:[/yellow] Scoring weights sum to {total_weight:.2f} (should be 1.0). "
            "Efficiency scores may be inaccurate."
        )

    storage.save_config(config)
    console.print(f"[green]Set[/green] {key} = {parsed}")


@config_app.command("reset")
def config_reset(
    yes: Annotated[bool, typer.Option("--yes", "-y")] = False,
    data_dir: DataDirArg = None,
) -> None:
    """Reset configuration to defaults (session data is preserved)."""
    if not yes:
        confirmed = typer.confirm("Reset config to defaults?", default=False)
        if not confirmed:
            raise typer.Exit()
    storage = _storage(data_dir)
    storage.save_config(Config())
    console.print("[green]Config reset to defaults.[/green]")


pricing_app = typer.Typer(help="Manage model pricing", no_args_is_help=True)
config_app.add_typer(pricing_app, name="pricing")


@pricing_app.command("list")
def pricing_list() -> None:
    """List all known model pricing."""
    from rich.table import Table
    from rich import box as rbox

    table = Table(title="Model Pricing (per 1M tokens)", box=rbox.ROUNDED, header_style="bold")
    table.add_column("Model")
    table.add_column("Input $", justify="right")
    table.add_column("Output $", justify="right")
    table.add_column("Cache Read $", justify="right")
    table.add_column("Cache Write $", justify="right")
    table.add_column("Context", justify="right")

    for entry in BUILTIN_PRICING:
        table.add_row(
            entry.model,
            f"${entry.input_per_1m:.2f}",
            f"${entry.output_per_1m:.2f}",
            f"${entry.cache_read_per_1m:.2f}" if entry.cache_read_per_1m else "—",
            f"${entry.cache_write_per_1m:.2f}" if entry.cache_write_per_1m else "—",
            f"{entry.context_window_k}k" if entry.context_window_k else "—",
        )
    console.print(table)


@pricing_app.command("set")
def pricing_set(
    model_name: Annotated[str, typer.Argument(help="Model name/alias")],
    input_price: Annotated[float, typer.Option("--input", help="Input price per 1M tokens")],
    output_price: Annotated[float, typer.Option("--output", help="Output price per 1M tokens")],
    cache_read: Annotated[float, typer.Option("--cache-read")] = 0.0,
    cache_write: Annotated[float, typer.Option("--cache-write")] = 0.0,
    data_dir: DataDirArg = None,
) -> None:
    """Add or override pricing for a model."""
    storage = _storage(data_dir)
    config = storage.load_config()

    key = model_name.strip().lower().replace(" ", "-")
    config.pricing_overrides[key] = PricingEntry(
        model=key,
        input_per_1m=input_price,
        output_per_1m=output_price,
        cache_read_per_1m=cache_read,
        cache_write_per_1m=cache_write,
    )
    storage.save_config(config)
    console.print(f"[green]Pricing set for {key}: input=${input_price}/1M, output=${output_price}/1M[/green]")


# ------------------------------------------------------------------
# toke outcome
# ------------------------------------------------------------------

@app.command()
def outcome(
    session_id: Annotated[Optional[str], typer.Option("--session", "-s", help="Session short ID (default: most recent stopped)")] = None,
    commits: Annotated[Optional[int], typer.Option("--commits", "-c", help="Number of commits made")] = None,
    lines: Annotated[Optional[int], typer.Option("--lines", "-l", help="Lines of code added")] = None,
    lines_removed: Annotated[Optional[int], typer.Option("--lines-removed", help="Lines removed")] = None,
    files: Annotated[Optional[int], typer.Option("--files", "-f", help="Files changed")] = None,
    description: Annotated[Optional[str], typer.Option("--description", "-d", help="What was built")] = None,
    data_dir: DataDirArg = None,
) -> None:
    """Record what was built in a session (links effort to outcomes)."""
    storage = _storage(data_dir)
    config = storage.load_config()

    if session_id:
        session = storage.get_by_id(session_id)
        if session is None:
            console.print(f"[red]Session {session_id!r} not found.[/red]")
            raise typer.Exit(1)
    else:
        sessions = storage.list_sessions(status=SessionStatus.STOPPED, limit=1)
        if not sessions:
            console.print("[red]No stopped sessions found.[/red]")
            raise typer.Exit(1)
        session = sessions[0]

    if commits is not None:
        session.git_commits = commits
    if lines is not None:
        session.git_lines_added = lines
    if lines_removed is not None:
        session.git_lines_removed = lines_removed
    if files is not None:
        session.git_files_changed = files
    if description is not None:
        session.output_description = description

    # recompute score with new outcome data
    history = storage.list_sessions(status=SessionStatus.STOPPED)
    session.efficiency_score = compute_score(session, config, history)
    storage.update_session(session)

    # show outcome summary
    console.print(f"[green]Outcome recorded[/green] for session [bold]{session.short_id}[/bold]")
    if session.git_commits is not None:
        console.print(f"  Commits:    {session.git_commits}")
    if session.git_lines_added is not None:
        console.print(f"  Lines:      +{session.git_lines_added}/{-(session.git_lines_removed or 0)}")
    if session.git_files_changed is not None:
        console.print(f"  Files:      {session.git_files_changed}")
    if session.cost_per_commit is not None:
        console.print(f"  Cost/commit: [cyan]${session.cost_per_commit:.4f}[/cyan]")
    if session.cost_per_line is not None:
        console.print(f"  Cost/line:   [cyan]${session.cost_per_line:.6f}[/cyan]")
    if description:
        console.print(f"  Built:      {description}")
    console.print(f"  Score:      [bold]{session.efficiency_score}[/bold]/100")


# ------------------------------------------------------------------
# toke goal
# ------------------------------------------------------------------

goal_app = typer.Typer(help="Manage performance goals", no_args_is_help=True)
app.add_typer(goal_app, name="goal")


@goal_app.command("set")
def goal_set(
    metric: Annotated[str, typer.Argument(help=f"Metric: {', '.join(sorted(VALID_GOAL_METRICS))}")],
    target: Annotated[float, typer.Argument(help="Target value")],
    period: Annotated[str, typer.Option("--period", "-p", help="Period: weekly|monthly")] = "weekly",
    data_dir: DataDirArg = None,
) -> None:
    """Set a performance goal."""
    if metric not in VALID_GOAL_METRICS:
        console.print(f"[red]Unknown metric. Valid: {', '.join(sorted(VALID_GOAL_METRICS))}[/red]")
        raise typer.Exit(1)

    storage = _storage(data_dir)
    goal = Goal(metric=metric, target=target, period=period)
    storage.add_goal(goal)
    console.print(
        f"[green]Goal set:[/green] {metric} < {target} ({period})"
    )


@goal_app.command("list")
def goal_list(data_dir: DataDirArg = None) -> None:
    """Show all active goals with current progress."""
    from rich.table import Table
    from rich import box as rbox

    storage = _storage(data_dir)
    goals = storage.list_goals()

    if not goals:
        console.print("[dim]No goals set. Use `toke goal set <metric> <target>`[/dim]")
        return

    sessions = storage.list_sessions(status=SessionStatus.STOPPED)

    table = Table(title="Goals", box=rbox.ROUNDED, header_style="bold")
    table.add_column("Metric")
    table.add_column("Target", justify="right")
    table.add_column("Current", justify="right")
    table.add_column("Period")
    table.add_column("Status", justify="center")

    period_days = {"weekly": 7, "monthly": 30}

    for goal in goals:
        days = period_days.get(goal.period, 7)
        current = compute_goal_progress(goal.metric, sessions, days)
        current_str = f"{current:.3f}" if current is not None else "—"

        if current is None:
            status = "[dim]No data[/dim]"
        elif _goal_is_higher_better(goal.metric):
            status = "[green]✓[/green]" if current >= goal.target else "[red]✗[/red]"
        else:
            status = "[green]✓[/green]" if current <= goal.target else "[red]✗[/red]"

        table.add_row(goal.metric, str(goal.target), current_str, goal.period, status)

    console.print(table)


@goal_app.command("delete")
def goal_delete(
    goal_id: Annotated[str, typer.Argument(help="Goal ID (from goal list)")],
    data_dir: DataDirArg = None,
) -> None:
    """Delete a goal."""
    storage = _storage(data_dir)
    if storage.delete_goal(goal_id):
        console.print(f"[green]Goal {goal_id} deleted.[/green]")
    else:
        console.print(f"[red]Goal {goal_id!r} not found.[/red]")
        raise typer.Exit(1)


def _goal_is_higher_better(metric: str) -> bool:
    return metric in {"efficiency_score", "cache_hit_rate"}


# ------------------------------------------------------------------
# toke review
# ------------------------------------------------------------------

@app.command()
def review(
    week: Annotated[bool, typer.Option("--week", "-w", help="Review the past 7 days")] = False,
    month: Annotated[bool, typer.Option("--month", "-m", help="Review the past 30 days")] = False,
    data_dir: DataDirArg = None,
) -> None:
    """Weekly or monthly performance review with actionable recommendations."""
    from rich.panel import Panel
    from rich.text import Text
    from statistics import mean

    storage = _storage(data_dir)
    config = storage.load_config()

    days = 30 if month else 7
    label = "30-day" if month else "7-day"

    since_dt = datetime.now(timezone.utc) - timedelta(days=days)
    sessions = storage.list_sessions(status=SessionStatus.STOPPED, since_dt=since_dt)

    if not sessions:
        console.print(f"[dim]No sessions in the past {days} days.[/dim]")
        return

    # ── Summary stats ──
    total_cost = sum(s.cost_usd for s in sessions if s.cost_usd)
    total_tokens = sum(s.total_tokens for s in sessions if s.total_tokens)
    total_seconds = sum(s.duration_seconds for s in sessions if s.duration_seconds)
    scores = [s.efficiency_score for s in sessions if s.efficiency_score is not None]
    avg_score = mean(scores) if scores else None

    sessions_with_outcomes = [s for s in sessions if s.has_git_outcome]
    total_commits = sum(s.git_commits or 0 for s in sessions_with_outcomes)
    total_lines = sum(s.git_lines_added or 0 for s in sessions_with_outcomes)
    avg_cpc = (
        mean(s.cost_per_commit for s in sessions_with_outcomes if s.cost_per_commit is not None)
        if sessions_with_outcomes else None
    )

    # ── Header ──
    console.print()
    console.print(f"[bold]Performance Review — past {days} days[/bold]")
    console.print(f"[dim]{len(sessions)} sessions · {fmt_duration(total_seconds)} · {fmt_tokens(total_tokens)} tokens[/dim]")
    console.print()

    # ── What you built ──
    if sessions_with_outcomes:
        console.print("[bold]What you built[/bold]")
        console.print(f"  {total_commits} commits  ·  +{total_lines:,} lines  ·  {len(sessions_with_outcomes)} tracked sessions")
        if avg_cpc:
            console.print(f"  Avg cost/commit: [cyan]${avg_cpc:.3f}[/cyan]")

        labels = list({s.label for s in sessions_with_outcomes if s.label})
        if labels:
            console.print(f"  Features: {', '.join(labels[:5])}")
        console.print()

    # ── Performance ──
    console.print("[bold]Performance[/bold]")
    console.print(f"  Total cost:    [cyan]{fmt_cost(total_cost)}[/cyan]")
    console.print(f"  Avg score:     [{'green' if (avg_score or 0) >= 70 else 'yellow'}]{fmt_score(avg_score) if avg_score else '—'}[/{'green' if (avg_score or 0) >= 70 else 'yellow'}]/100")

    # score trend
    if len(scores) >= 4:
        mid = len(scores) // 2
        recent_avg = mean(scores[:mid])
        older_avg = mean(scores[mid:])
        delta = recent_avg - older_avg
        trend = f"[green]↑ +{delta:.0f} pts[/green]" if delta > 2 else (f"[red]↓ {delta:.0f} pts[/red]" if delta < -2 else "[dim]→ stable[/dim]")
        console.print(f"  Score trend:   {trend}")

    console.print()

    # ── Top 3 recommendations ──
    all_insights: list = []
    for s in sessions[:5]:
        history_for_s = [x for x in sessions if x.id != s.id]
        for ins in run_insights(s, history_for_s, config):
            if not any(i.rule_id == ins.rule_id for i in all_insights):
                all_insights.append(ins)

    all_insights.sort(key=lambda i: {"warning": 0, "tip": 1, "info": 2}.get(i.severity.value, 9))
    top = [i for i in all_insights if i.action][:3]

    if top:
        console.print("[bold]Top recommendations for next week[/bold]")
        for n, ins in enumerate(top, 1):
            console.print(f"  {n}. {ins.message}")
            if ins.action:
                console.print(f"     [dim]→ {ins.action}[/dim]")
            if ins.expected_saving:
                console.print(f"     [cyan]Expected saving: {ins.expected_saving}[/cyan]")
        console.print()

    # ── Goal progress ──
    goals = storage.list_goals()
    if goals:
        console.print("[bold]Goal progress[/bold]")
        all_sessions = storage.list_sessions(status=SessionStatus.STOPPED)
        period_days = {"weekly": 7, "monthly": 30}
        for goal in goals:
            d = period_days.get(goal.period, 7)
            current = compute_goal_progress(goal.metric, all_sessions, d)
            if current is None:
                continue
            is_higher = _goal_is_higher_better(goal.metric)
            met = (current >= goal.target) if is_higher else (current <= goal.target)
            icon = "[green]✓[/green]" if met else "[red]✗[/red]"
            console.print(
                f"  {icon} {goal.metric}: {current:.3f} (target: {goal.target}) [{goal.period}]"
            )


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------

def _print_goal_progress(goals: list, sessions: list) -> None:
    period_days = {"weekly": 7, "monthly": 30}
    any_printed = False
    for goal in goals:
        d = period_days.get(goal.period, 7)
        current = compute_goal_progress(goal.metric, sessions, d)
        if current is None:
            continue
        is_higher = _goal_is_higher_better(goal.metric)
        met = (current >= goal.target) if is_higher else (current <= goal.target)
        icon = "✓" if met else "✗"
        color = "green" if met else "yellow"
        console.print(
            f"[{color}]Goal {icon}[/{color}] {goal.metric}: {current:.3f} / target {goal.target}"
        )
        any_printed = True


def fmt_score(score) -> str:
    if score is None:
        return "—"
    return f"{score:.0f}"


# ------------------------------------------------------------------
# toke providers
# ------------------------------------------------------------------

@app.command()
def providers(
    sync: Annotated[bool, typer.Option("--sync", "-s", help="Import sessions from all detected providers")] = False,
    days: Annotated[int, typer.Option("--days", "-d", help="How many days back to scan when syncing")] = 30,
    data_dir: DataDirArg = None,
) -> None:
    """Show detected AI tools and optionally import their sessions."""
    from rich.table import Table
    from rich import box as rbox

    storage = _storage(data_dir)
    all_adapters = REGISTRY.all_instances()

    table = Table(title="AI Tool Providers", box=rbox.ROUNDED, header_style="bold")
    table.add_column("Tool")
    table.add_column("Status", justify="center")
    table.add_column("Note")

    for adapter in all_adapters:
        available = adapter.is_available()
        status = "[green]Detected[/green]" if available else "[dim]Not found[/dim]"
        note = ""
        if adapter.provider_id == "cursor" and available:
            from tokei.providers.cursor import CursorAdapter
            if not CursorAdapter().is_authenticated():
                note = "[yellow]Run `toke cursor login <token>` to enable[/yellow]"
            else:
                note = "[green]Authenticated[/green]"
        table.add_row(adapter.display_name, status, note)

    console.print(table)

    if sync:
        console.print()
        console.print("[bold]Syncing all providers...[/bold]")
        imported = sync_all_providers(storage, lookback_days=days, verbose=True)
        if imported:
            total = sum(imported.values())
            console.print(f"\n[green]Imported {total} new sessions[/green] from: {', '.join(imported.keys())}")
        else:
            console.print("[dim]No new sessions found.[/dim]")


# ------------------------------------------------------------------
# toke cursor
# ------------------------------------------------------------------

cursor_app = typer.Typer(help="Manage Cursor integration", no_args_is_help=True)
app.add_typer(cursor_app, name="cursor")


@cursor_app.command("login")
def cursor_login(
    token: Annotated[str, typer.Argument(help="WorkosCursorSessionToken cookie value")],
    email: Annotated[str, typer.Option("--email", "-e", help="Your Cursor email (optional, for multi-account)")] = "",
) -> None:
    """Save Cursor authentication token.

    Get your token: cursor.com → open DevTools (F12) → Application
    → Cookies → cursor.com → WorkosCursorSessionToken
    """
    from tokei.providers.cursor import CursorAdapter
    CursorAdapter().login(token=token, email=email)
    console.print("[green]✓[/green] Cursor credentials saved.")
    console.print("[dim]Run `toke cursor refresh` to download your usage data.[/dim]")


@cursor_app.command("refresh")
def cursor_refresh(data_dir: DataDirArg = None) -> None:
    """Download latest Cursor usage data from cursor.com."""
    from tokei.providers.cursor import CursorAdapter
    adapter = CursorAdapter()

    if not adapter.is_authenticated():
        console.print("[red]Not authenticated.[/red] Run `toke cursor login <token>` first.")
        raise typer.Exit(1)

    try:
        count = adapter.refresh()
        console.print(f"[green]✓[/green] Downloaded {count} usage records from cursor.com.")
        console.print("[dim]Run `toke providers --sync` to import them.[/dim]")
    except RuntimeError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)


@cursor_app.command("status")
def cursor_status() -> None:
    """Show Cursor authentication and cache status."""
    from tokei.providers.cursor import CursorAdapter, _CURSOR_CREDENTIALS, _CURSOR_CACHE_DIR
    import json as _json

    adapter = CursorAdapter()

    if adapter.is_authenticated():
        creds = _json.loads(_CURSOR_CREDENTIALS.read_text())
        email = creds.get("email") or "(not set)"
        console.print(f"[green]Authenticated[/green] — email: {email}")
    else:
        console.print("[dim]Not authenticated.[/dim]")

    csv_files = list(_CURSOR_CACHE_DIR.glob("usage*.csv")) if _CURSOR_CACHE_DIR.exists() else []
    if csv_files:
        for f in csv_files:
            import os
            mtime = datetime.fromtimestamp(os.path.getmtime(f)).strftime("%Y-%m-%d %H:%M")
            size = f.stat().st_size
            console.print(f"  Cache: {f.name} — {size:,} bytes — last updated {mtime}")
    else:
        console.print("[dim]No cached data. Run `toke cursor refresh`.[/dim]")
