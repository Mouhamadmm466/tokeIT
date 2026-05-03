from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .base import DetectedSession, ProviderAdapter, REGISTRY

_CODEX_DIR = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex")))


@REGISTRY.register
class CodexAdapter(ProviderAdapter):
    provider_id = "codex"
    display_name = "Codex CLI"
    color = "bright_green"

    def is_available(self) -> bool:
        return (_CODEX_DIR / "sessions").exists()

    def watch_paths(self) -> list[Path]:
        sessions_dir = _CODEX_DIR / "sessions"
        return [sessions_dir] if sessions_dir.exists() else []

    def scan(self, since: datetime, codex_dir: Optional[Path] = None) -> list[DetectedSession]:
        root = codex_dir or _CODEX_DIR
        results = []
        for base in [root / "sessions", root / "archived_sessions"]:
            if base.exists():
                for jsonl_file in base.rglob("*.jsonl"):
                    session = self._parse_file(jsonl_file, since)
                    if session:
                        results.append(session)
        return results

    def _parse_file(self, path: Path, since: datetime) -> Optional[DetectedSession]:
        if since.tzinfo is None:
            since = since.replace(tzinfo=timezone.utc)

        session_id: Optional[str] = None
        cwd: Optional[str] = None
        model = "gpt-5.4"
        first_ts: Optional[datetime] = None
        last_ts: Optional[datetime] = None

        # Codex uses cumulative totals — track the last reported usage
        last_input = last_output = last_cache_read = last_reasoning = 0
        has_usage = False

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

                    ts_str = entry.get("timestamp", "")
                    ts: Optional[datetime] = None
                    if ts_str:
                        try:
                            ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
                        except ValueError:
                            pass

                    if ts:
                        if first_ts is None:
                            first_ts = ts
                        last_ts = ts

                    entry_type = entry.get("type")

                    if entry_type == "session_meta":
                        p = entry.get("payload", {})
                        session_id = p.get("id")
                        cwd = p.get("cwd")

                    elif entry_type == "turn_context":
                        p = entry.get("payload", {})
                        if p.get("model"):
                            model = p["model"]

                    elif entry_type == "event_msg":
                        p = entry.get("payload", {})

                        # token data is nested: payload.info.last_token_usage
                        info = p.get("info") or {}
                        ltu = (
                            info.get("last_token_usage")
                            or info.get("total_token_usage")
                            or p.get("last_token_usage")
                            or p.get("total_token_usage")
                        )
                        if ltu and isinstance(ltu, dict):
                            inp = ltu.get("input_tokens") or ltu.get("input") or 0
                            out = ltu.get("output_tokens") or ltu.get("output") or 0
                            # Codex uses cached_input_tokens
                            cr = (ltu.get("cached_input_tokens")
                                  or ltu.get("cache_read") or ltu.get("cache_read_tokens") or 0)
                            rs = (ltu.get("reasoning_output_tokens")
                                  or ltu.get("reasoning") or ltu.get("reasoning_tokens") or 0)
                            last_input = inp
                            last_output = out
                            last_cache_read = cr
                            last_reasoning = rs
                            has_usage = True

        except (OSError, PermissionError):
            return None

        if not has_usage or first_ts is None or last_ts is None:
            return None

        if last_ts <= since:
            return None

        sid = session_id or path.stem

        return DetectedSession(
            provider="codex",
            provider_display="Codex CLI",
            provider_session_id=sid,
            started_at=first_ts,
            ended_at=last_ts,
            model=model,
            input_tokens=last_input,
            output_tokens=last_output,
            cache_read_tokens=last_cache_read,
            reasoning_tokens=last_reasoning,
            cwd=cwd,
        )
