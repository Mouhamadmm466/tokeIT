from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

from .git import scan_git_outcome
from .models import CompletionLevel, Session, SessionStatus
from .pricing import calculate_cost, resolve_model
from .providers import REGISTRY, DetectedSession
from .scoring import compute_score
from .storage import StorageManager


def sync_all_providers(
    storage: StorageManager,
    lookback_days: int = 30,
    verbose: bool = False,
) -> dict[str, int]:
    """
    Scan all available providers and import new sessions into storage.
    Returns {provider_id: count_imported}.
    """
    config = storage.load_config()
    since = datetime.now(timezone.utc) - timedelta(days=lookback_days)
    history = storage.list_sessions(status=SessionStatus.STOPPED)

    imported: dict[str, int] = {}

    for adapter in REGISTRY.available_instances():
        count = 0
        try:
            detected = adapter.scan(since=since)
        except Exception as exc:
            if verbose:
                print(f"[{adapter.provider_id}] scan error: {exc}")
            continue

        for ds in detected:
            # Skip already-imported sessions
            if ds.provider_session_id and storage.session_exists_by_provider_id(
                ds.provider, ds.provider_session_id
            ):
                continue

            session = _detected_to_session(ds, config, history)
            storage.add_session(session)
            history.append(session)
            count += 1

            if verbose:
                label = session.label or ds.provider_display
                cost_str = f"${session.cost_usd:.4f}" if session.cost_usd is not None else "$—"
                print(f"  [{adapter.display_name}] imported: {label} "
                      f"({session.input_tokens or 0:,}↑ {session.output_tokens or 0:,}↓ "
                      f"{cost_str})")

        if count > 0:
            imported[adapter.provider_id] = count

    return imported


def _detected_to_session(
    ds: DetectedSession,
    config,
    history: list[Session],
) -> Session:
    from .claude_detect import _normalize_model
    model = _normalize_model(ds.model) if ds.model else config.default_model

    session = Session(
        label=ds.cwd.split("/")[-1] if ds.cwd else None,
        model=model,
        started_at=ds.started_at,
        stopped_at=ds.ended_at,
        input_tokens=ds.input_tokens or None,
        output_tokens=ds.output_tokens or None,
        cache_read_tokens=ds.cache_read_tokens or None,
        cache_write_tokens=ds.cache_write_tokens or None,
        status=SessionStatus.STOPPED,
        completion=CompletionLevel.PARTIAL,
        git_branch=ds.git_branch,
        conversation_depth=None,
        provider=ds.provider,
        provider_session_id=ds.provider_session_id,
    )

    # cache hit rate
    if ds.input_tokens and ds.cache_read_tokens:
        total = ds.input_tokens + ds.cache_read_tokens
        session.cache_hit_rate = ds.cache_read_tokens / total if total else None

    # git outcome for non-claude providers too
    if ds.cwd and config.git_auto_detect and ds.provider != "claude_code":
        try:
            git = scan_git_outcome(since=ds.started_at, cwd=ds.cwd)
            if git and git.has_data:
                session.git_commits = git.commits
                session.git_lines_added = git.lines_added
                session.git_lines_removed = git.lines_removed
                session.git_files_changed = git.files_changed
        except Exception:
            pass

    # cost
    pricing_entry = resolve_model(model, config)
    if pricing_entry and session.has_token_data:
        session.cost_usd = calculate_cost(session, pricing_entry)

    # score
    session.efficiency_score = compute_score(session, config, history)

    return session
