from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .base import DetectedSession, ProviderAdapter, REGISTRY

_CLAUDE_DIR = Path.home() / ".claude" / "projects"


@REGISTRY.register
class ClaudeCodeAdapter(ProviderAdapter):
    provider_id = "claude_code"
    display_name = "Claude Code"
    color = "bright_cyan"

    def is_available(self) -> bool:
        return _CLAUDE_DIR.exists()

    def watch_paths(self) -> list[Path]:
        return [_CLAUDE_DIR]

    def scan(self, since: datetime, claude_dir: Optional[Path] = None) -> list[DetectedSession]:
        base = claude_dir or _CLAUDE_DIR
        if not base.exists():
            return []

        if since.tzinfo is None:
            since = since.replace(tzinfo=timezone.utc)

        sessions: dict[str, _SessionState] = {}

        for project_dir in base.iterdir():
            if not project_dir.is_dir():
                continue
            for jsonl_file in project_dir.glob("**/*.jsonl"):
                self._parse_file(jsonl_file, since, sessions)

        results = []
        for state in sessions.values():
            if state.message_count > 0 and state.last_ts > since:
                results.append(state.to_detected())
        return results

    def _parse_file(
        self,
        path: Path,
        since: datetime,
        sessions: dict[str, "_SessionState"],
    ) -> None:
        try:
            with open(path, encoding="utf-8") as f:
                for raw in f:
                    raw = raw.strip()
                    if not raw:
                        continue
                    try:
                        entry = json.loads(raw)
                    except json.JSONDecodeError:
                        continue

                    if entry.get("type") != "assistant":
                        continue

                    ts_str = entry.get("timestamp", "")
                    try:
                        ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
                    except ValueError:
                        continue

                    msg = entry.get("message", {})
                    usage = msg.get("usage", {})
                    model = msg.get("model", "")
                    cwd = entry.get("cwd", "")
                    git_branch = entry.get("gitBranch") or None
                    sid = entry.get("sessionId") or str(path)

                    if sid not in sessions:
                        sessions[sid] = _SessionState(
                            provider_session_id=sid,
                            model=model,
                            cwd=cwd,
                            git_branch=git_branch,
                        )

                    state = sessions[sid]
                    state.add(
                        ts=ts,
                        inp=usage.get("input_tokens", 0),
                        out=usage.get("output_tokens", 0),
                        cr=usage.get("cache_read_input_tokens", 0),
                        cw=usage.get("cache_creation_input_tokens", 0),
                        model=model,
                    )
        except (OSError, PermissionError):
            pass


class _SessionState:
    def __init__(self, provider_session_id: str, model: str, cwd: str, git_branch: Optional[str]) -> None:
        self.provider_session_id = provider_session_id
        self.model = model
        self.cwd = cwd
        self.git_branch = git_branch
        self.first_ts: Optional[datetime] = None
        self.last_ts: datetime = datetime.min.replace(tzinfo=timezone.utc)
        self.input_tokens = 0
        self.output_tokens = 0
        self.cache_read = 0
        self.cache_write = 0
        self.message_count = 0

    def add(self, ts: datetime, inp: int, out: int, cr: int, cw: int, model: str) -> None:
        if self.first_ts is None:
            self.first_ts = ts
        if ts > self.last_ts:
            self.last_ts = ts
        self.input_tokens += inp
        self.output_tokens += out
        self.cache_read += cr
        self.cache_write += cw
        self.message_count += 1
        if model and not self.model:
            self.model = model

    def to_detected(self) -> DetectedSession:
        from ..claude_detect import _normalize_model
        return DetectedSession(
            provider="claude_code",
            provider_display="Claude Code",
            provider_session_id=self.provider_session_id,
            started_at=self.first_ts or self.last_ts,
            ended_at=self.last_ts,
            model=_normalize_model(self.model) if self.model else "claude-sonnet-4",
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cache_read_tokens=self.cache_read,
            cache_write_tokens=self.cache_write,
            cwd=self.cwd,
            git_branch=self.git_branch,
        )
