from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .base import DetectedSession, ProviderAdapter, REGISTRY

_PI_DIRS = [
    Path.home() / ".pi" / "agent" / "sessions",
    Path.home() / ".omp" / "agent" / "sessions",
]


@REGISTRY.register
class PiAdapter(ProviderAdapter):
    provider_id = "pi"
    display_name = "Pi"
    color = "bright_blue"

    def is_available(self) -> bool:
        return any(d.exists() for d in _PI_DIRS)

    def watch_paths(self) -> list[Path]:
        return [d for d in _PI_DIRS if d.exists()]

    def scan(self, since: datetime, pi_dirs: Optional[list[Path]] = None) -> list[DetectedSession]:
        if since.tzinfo is None:
            since = since.replace(tzinfo=timezone.utc)

        results: list[DetectedSession] = []
        for base in (pi_dirs or _PI_DIRS):
            if not base.exists():
                continue
            for jsonl_file in base.rglob("*.jsonl"):
                session = self._parse_file(jsonl_file, since)
                if session:
                    results.append(session)

        return results

    def _parse_file(self, path: Path, since: datetime) -> Optional[DetectedSession]:
        session_id: Optional[str] = None
        model = ""
        cwd: Optional[str] = None
        first_ts: Optional[datetime] = None
        last_ts: Optional[datetime] = None
        total_input = total_output = total_cr = total_cw = 0
        has_data = False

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

                    entry_type = entry.get("type", "")

                    # First line: session header
                    if entry_type == "session":
                        session_id = entry.get("id") or entry.get("sessionId")
                        cwd = entry.get("cwd") or entry.get("workdir")
                        model = entry.get("model", "")
                        ts = self._parse_ts(entry.get("timestamp") or entry.get("createdAt"))
                        if ts:
                            first_ts = ts
                        continue

                    # Subsequent lines: messages
                    if entry_type == "message" and entry.get("role") == "assistant":
                        ts = self._parse_ts(entry.get("timestamp"))
                        usage = entry.get("message", {}).get("usage", {}) or entry.get("usage", {})
                        if usage:
                            inp = usage.get("input") or usage.get("input_tokens") or 0
                            out = usage.get("output") or usage.get("output_tokens") or 0
                            cr = usage.get("cacheRead") or usage.get("cache_read") or 0
                            cw = usage.get("cacheWrite") or usage.get("cache_write") or 0

                            if inp + out > 0:
                                total_input += inp
                                total_output += out
                                total_cr += cr
                                total_cw += cw
                                has_data = True
                                if ts:
                                    if first_ts is None or ts < first_ts:
                                        first_ts = ts
                                    if last_ts is None or ts > last_ts:
                                        last_ts = ts

                        if entry.get("model") and not model:
                            model = entry["model"]

        except (OSError, PermissionError):
            return None

        if not has_data or last_ts is None or last_ts <= since:
            return None

        return DetectedSession(
            provider="pi",
            provider_display="Pi",
            provider_session_id=session_id or path.stem,
            started_at=first_ts or last_ts,
            ended_at=last_ts,
            model=model or "unknown",
            input_tokens=total_input,
            output_tokens=total_output,
            cache_read_tokens=total_cr,
            cache_write_tokens=total_cw,
            cwd=cwd,
        )

    @staticmethod
    def _parse_ts(value: object) -> Optional[datetime]:
        if not value:
            return None
        if isinstance(value, (int, float)):
            v = int(value)
            if v > 1_000_000_000_000:
                v //= 1000
            try:
                return datetime.fromtimestamp(v, tz=timezone.utc)
            except (OSError, ValueError):
                return None
        if isinstance(value, str):
            try:
                return datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                return None
        return None
