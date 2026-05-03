from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .base import DetectedSession, ProviderAdapter, REGISTRY

_OPENCLAW_DIR = Path.home() / ".openclaw"


@REGISTRY.register
class OpenClawAdapter(ProviderAdapter):
    provider_id = "openclaw"
    display_name = "OpenClaw"
    color = "red"

    def is_available(self) -> bool:
        return (_OPENCLAW_DIR / "agents").exists()

    def watch_paths(self) -> list[Path]:
        agents = _OPENCLAW_DIR / "agents"
        return [agents] if agents.exists() else []

    def scan(self, since: datetime, openclaw_dir: Optional[Path] = None) -> list[DetectedSession]:
        if since.tzinfo is None:
            since = since.replace(tzinfo=timezone.utc)

        results: list[DetectedSession] = []
        agents_dir = (openclaw_dir or _OPENCLAW_DIR) / "agents"
        if not agents_dir.exists():
            return results

        for jsonl_file in agents_dir.rglob("*.jsonl"):
            session = self._parse_file(jsonl_file, since)
            if session:
                results.append(session)

        return results

    def _parse_file(self, path: Path, since: datetime) -> Optional[DetectedSession]:
        session_id = path.stem
        model = ""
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

                    ts_str = entry.get("timestamp", "")
                    ts: Optional[datetime] = None
                    if ts_str:
                        try:
                            ts = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
                        except ValueError:
                            pass

                    entry_type = entry.get("type", "")

                    # Model identification entries
                    if entry_type in ("model_change", "custom"):
                        m = entry.get("model") or (entry.get("payload", {}) or {}).get("model")
                        if m and not model:
                            model = m

                    # Assistant messages with usage
                    if entry.get("role") == "assistant" or entry_type == "message":
                        usage = entry.get("message", {}).get("usage", {}) or entry.get("usage", {})
                        if usage:
                            inp = usage.get("input", 0) or usage.get("input_tokens", 0) or 0
                            out = usage.get("output", 0) or usage.get("output_tokens", 0) or 0
                            cr = usage.get("cache_read", 0) or usage.get("cache_read_tokens", 0) or 0
                            cw = usage.get("cache_write", 0) or usage.get("cache_write_tokens", 0) or 0

                            if inp + out > 0:
                                total_input += inp
                                total_output += out
                                total_cr += cr
                                total_cw += cw
                                has_data = True

                                if ts:
                                    if first_ts is None:
                                        first_ts = ts
                                    last_ts = ts

        except (OSError, PermissionError):
            return None

        if not has_data or last_ts is None or last_ts <= since:
            return None

        return DetectedSession(
            provider="openclaw",
            provider_display="OpenClaw",
            provider_session_id=session_id,
            started_at=first_ts or last_ts,
            ended_at=last_ts,
            model=model or "claude-sonnet-4",
            input_tokens=total_input,
            output_tokens=total_output,
            cache_read_tokens=total_cr,
            cache_write_tokens=total_cw,
        )
