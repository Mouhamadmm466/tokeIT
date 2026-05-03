from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional, Callable
from uuid import uuid4

from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler, FileSystemEvent

from .claude_detect import _CLAUDE_DIR, _normalize_model
from .git import scan_git_outcome
from .models import CompletionLevel, Session, SessionStatus
from .pricing import calculate_cost, resolve_model
from .scoring import compute_score
from .storage import StorageManager

INACTIVITY_TIMEOUT_MINUTES = 20
_POLL_INTERVAL_SECONDS = 5


# ------------------------------------------------------------------
# Active session state
# ------------------------------------------------------------------

@dataclass
class ActiveSession:
    claude_session_id: str
    jsonl_path: Path
    cwd: str
    git_branch: Optional[str]
    model: str
    started_at: datetime
    last_activity_at: datetime
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    message_count: int = 0

    @property
    def duration_seconds(self) -> float:
        return (self.last_activity_at - self.started_at).total_seconds()

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def project_name(self) -> str:
        return Path(self.cwd).name if self.cwd else "unknown"


# ------------------------------------------------------------------
# Session tracker
# ------------------------------------------------------------------

class SessionTracker:
    def __init__(
        self,
        storage: StorageManager,
        on_session_start: Optional[Callable[[ActiveSession], None]] = None,
        on_session_end: Optional[Callable[[Session, ActiveSession], None]] = None,
        inactivity_minutes: int = INACTIVITY_TIMEOUT_MINUTES,
    ) -> None:
        self.storage = storage
        self.on_session_start = on_session_start
        self.on_session_end = on_session_end
        self.inactivity_minutes = inactivity_minutes

        self._active: dict[str, ActiveSession] = {}
        self._file_positions: dict[Path, int] = {}
        self._lock = threading.Lock()

    # ---- public API ------------------------------------------------

    def process_file(self, jsonl_path: Path) -> None:
        """Read any new lines appended to a JSONL file and process them."""
        entries = self._read_new_lines(jsonl_path)
        for entry in entries:
            if entry.get("type") == "assistant":
                self._handle_assistant_entry(entry, jsonl_path)

    def close_expired(self) -> list[Session]:
        """Finalize sessions that have been idle past the timeout."""
        cutoff = datetime.now(timezone.utc) - timedelta(minutes=self.inactivity_minutes)
        to_close: list[str] = []

        with self._lock:
            for sid, active in self._active.items():
                if active.last_activity_at < cutoff:
                    to_close.append(sid)

        results: list[Session] = []
        for sid in to_close:
            session = self._finalize(sid)
            if session:
                results.append(session)
        return results

    def close_all(self) -> list[Session]:
        """Force-close all active sessions (called on shutdown)."""
        with self._lock:
            sids = list(self._active.keys())
        results: list[Session] = []
        for sid in sids:
            session = self._finalize(sid)
            if session:
                results.append(session)
        return results

    def active_sessions(self) -> list[ActiveSession]:
        with self._lock:
            return list(self._active.values())

    # ---- internal --------------------------------------------------

    def _read_new_lines(self, path: Path) -> list[dict]:
        last_pos = self._file_positions.get(path, 0)
        try:
            with open(path, encoding="utf-8") as f:
                f.seek(last_pos)
                chunk = f.read()
                self._file_positions[path] = f.tell()
        except (OSError, PermissionError):
            return []

        entries: list[dict] = []
        for line in chunk.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        return entries

    def _handle_assistant_entry(self, entry: dict, jsonl_path: Path) -> None:
        ts_str = entry.get("timestamp", "")
        try:
            ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        except ValueError:
            return

        usage = entry.get("message", {}).get("usage", {})
        model = entry.get("message", {}).get("model", "") or ""
        cwd = entry.get("cwd", "")
        git_branch = entry.get("gitBranch") or None
        claude_sid = entry.get("sessionId") or str(jsonl_path)

        inp = usage.get("input_tokens", 0)
        out = usage.get("output_tokens", 0)
        cr = usage.get("cache_read_input_tokens", 0)
        cw = usage.get("cache_creation_input_tokens", 0)

        with self._lock:
            if claude_sid in self._active:
                active = self._active[claude_sid]
                active.input_tokens += inp
                active.output_tokens += out
                active.cache_read_tokens += cr
                active.cache_write_tokens += cw
                active.message_count += 1
                active.last_activity_at = ts
                if model and not active.model:
                    active.model = model
            else:
                active = ActiveSession(
                    claude_session_id=claude_sid,
                    jsonl_path=jsonl_path,
                    cwd=cwd,
                    git_branch=git_branch,
                    model=model,
                    started_at=ts,
                    last_activity_at=ts,
                    input_tokens=inp,
                    output_tokens=out,
                    cache_read_tokens=cr,
                    cache_write_tokens=cw,
                    message_count=1,
                )
                self._active[claude_sid] = active
                if self.on_session_start:
                    try:
                        self.on_session_start(active)
                    except Exception:
                        pass

    def _finalize(self, claude_session_id: str) -> Optional[Session]:
        with self._lock:
            active = self._active.pop(claude_session_id, None)
        if active is None or active.message_count == 0:
            return None

        config = self.storage.load_config()
        canonical_model = _normalize_model(active.model) if active.model else config.default_model

        # build the session object
        session = Session(
            label=Path(active.cwd).name if active.cwd else None,
            model=canonical_model,
            started_at=active.started_at,
            stopped_at=active.last_activity_at,
            input_tokens=active.input_tokens,
            output_tokens=active.output_tokens,
            cache_read_tokens=active.cache_read_tokens or None,
            cache_write_tokens=active.cache_write_tokens or None,
            status=SessionStatus.STOPPED,
            completion=CompletionLevel.PARTIAL,
            git_branch=active.git_branch,
            conversation_depth=active.message_count,
        )

        # cache hit rate
        total_input_equiv = active.input_tokens + active.cache_read_tokens
        if total_input_equiv > 0:
            session.cache_hit_rate = active.cache_read_tokens / total_input_equiv

        # git outcome
        if active.cwd and config.git_auto_detect:
            try:
                git = scan_git_outcome(since=active.started_at, cwd=active.cwd)
                if git and git.has_data:
                    session.git_commits = git.commits
                    session.git_lines_added = git.lines_added
                    session.git_lines_removed = git.lines_removed
                    session.git_files_changed = git.files_changed
            except Exception:
                pass

        # cost
        pricing_entry = resolve_model(canonical_model, config)
        if pricing_entry:
            session.cost_usd = calculate_cost(session, pricing_entry)

        # score
        history = self.storage.list_sessions(status=SessionStatus.STOPPED)
        session.efficiency_score = compute_score(session, config, history)

        self.storage.add_session(session)

        if self.on_session_end:
            try:
                self.on_session_end(session, active)
            except Exception:
                pass

        return session


# ------------------------------------------------------------------
# File system event handler
# ------------------------------------------------------------------

class _JSOLHandler(FileSystemEventHandler):
    def __init__(self, tracker: SessionTracker) -> None:
        self._tracker = tracker
        super().__init__()

    def on_modified(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        path = Path(str(event.src_path))
        if path.suffix == ".jsonl":
            self._tracker.process_file(path)

    def on_created(self, event: FileSystemEvent) -> None:
        self.on_modified(event)


# ------------------------------------------------------------------
# Main watcher — orchestrates everything
# ------------------------------------------------------------------

class AutoTracker:
    def __init__(
        self,
        storage: StorageManager,
        claude_dir: Optional[Path] = None,
        inactivity_minutes: int = INACTIVITY_TIMEOUT_MINUTES,
        on_session_start: Optional[Callable[[ActiveSession], None]] = None,
        on_session_end: Optional[Callable[[Session, ActiveSession], None]] = None,
    ) -> None:
        self._claude_dir = claude_dir or _CLAUDE_DIR
        self._tracker = SessionTracker(
            storage=storage,
            inactivity_minutes=inactivity_minutes,
            on_session_start=on_session_start,
            on_session_end=on_session_end,
        )
        self._observer: Optional[Observer] = None
        self._stop_event = threading.Event()

    def start(self) -> None:
        """Start watching. Blocks until stop() is called."""
        self._do_initial_scan()

        handler = _JSOLHandler(self._tracker)
        self._observer = Observer()
        self._observer.schedule(handler, str(self._claude_dir), recursive=True)
        self._observer.start()

        try:
            while not self._stop_event.is_set():
                self._tracker.close_expired()
                self._stop_event.wait(timeout=_POLL_INTERVAL_SECONDS)
        finally:
            self._observer.stop()
            self._observer.join()
            self._tracker.close_all()

    def stop(self) -> None:
        self._stop_event.set()

    def active_sessions(self) -> list[ActiveSession]:
        return self._tracker.active_sessions()

    def _do_initial_scan(self) -> None:
        """On startup, fast-forward file positions past existing content.
        This prevents re-importing sessions that are already in sessions.json."""
        if not self._claude_dir.exists():
            return

        existing_ids: set[str] = set()
        try:
            envelope = StorageManager._load_envelope_path(
                self._tracker.storage._sessions_path
            )
            existing_ids = {s.id for s in envelope.sessions}
        except Exception:
            pass

        # Seek to end of all existing JSONL files so we only process NEW lines
        for project_dir in self._claude_dir.iterdir():
            if not project_dir.is_dir():
                continue
            for jsonl_file in project_dir.glob("*.jsonl"):
                try:
                    size = jsonl_file.stat().st_size
                    self._tracker._file_positions[jsonl_file] = size
                except OSError:
                    pass
