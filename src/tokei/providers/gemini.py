from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .base import DetectedSession, ProviderAdapter, REGISTRY

_GEMINI_DIR = Path.home() / ".gemini"


@REGISTRY.register
class GeminiAdapter(ProviderAdapter):
    provider_id = "gemini"
    display_name = "Gemini CLI"
    color = "bright_yellow"

    def is_available(self) -> bool:
        # Check for JSON-based session files (open-source gemini-cli format).
        # The "antigravity" subdirectory uses protobuf (.pb) files which
        # cannot be decoded without the schema — those are excluded.
        for base in [_GEMINI_DIR / "antigravity" / "tmp", _GEMINI_DIR / "tmp"]:
            if base.exists() and any(base.glob("*/chats/*.json")):
                return True
        return False

    def watch_paths(self) -> list[Path]:
        paths = []
        for candidate in [
            _GEMINI_DIR / "antigravity" / "tmp",
            _GEMINI_DIR / "tmp",
        ]:
            if candidate.exists():
                paths.append(candidate)
        return paths

    def scan(self, since: datetime, gemini_dir: Optional[Path] = None) -> list[DetectedSession]:
        if since.tzinfo is None:
            since = since.replace(tzinfo=timezone.utc)

        root = gemini_dir or _GEMINI_DIR
        results: list[DetectedSession] = []

        for base in [root / "antigravity" / "tmp", root / "tmp"]:
            if not base.exists():
                continue

            # Modern format: <uuid>/chats/<file>.json  (exactly 3 path components)
            for json_file in base.glob("*/chats/*.json"):
                session = self._parse_modern(json_file, since)
                if session:
                    results.append(session)

            # Legacy format: session-*.json or session-*.jsonl anywhere
            for legacy in base.glob("**/session-*.json"):
                session = self._parse_legacy(legacy, since)
                if session:
                    results.append(session)

        return results

    def _parse_modern(self, path: Path, since: datetime) -> Optional[DetectedSession]:
        """
        Format: { sessionId, startTime, lastUpdated,
                  messages: [{ id, timestamp, type, model,
                               tokens: { input, output, cached, thoughts, tool, total } }] }
        """
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

        if not isinstance(data, dict):
            return None

        session_id = data.get("sessionId") or path.parent.parent.name
        messages = data.get("messages", [])
        if not messages:
            return None

        # parse timestamps
        started = self._parse_ts(data.get("startTime"))
        last_updated = self._parse_ts(data.get("lastUpdated"))

        if last_updated is None or last_updated <= since:
            return None

        total_input = total_output = total_cached = total_thoughts = 0
        model = ""
        first_ts = last_ts = None

        for msg in messages:
            if msg.get("type") != "model" and msg.get("role") not in ("model", "assistant"):
                if not msg.get("tokens"):
                    continue

            ts = self._parse_ts(msg.get("timestamp"))
            if ts:
                if first_ts is None:
                    first_ts = ts
                last_ts = ts

            tokens = msg.get("tokens", {})
            inp = tokens.get("input", 0) or 0
            out = tokens.get("output", 0) or 0
            cached = tokens.get("cached", 0) or 0
            thoughts = tokens.get("thoughts", 0) or 0

            # Gemini sometimes includes cached in input — normalize
            if inp > 0 and cached > 0:
                inp_exclusive = inp - cached
                if inp_exclusive >= 0:
                    inp = inp_exclusive

            total_input += inp
            total_output += out
            total_cached += cached
            total_thoughts += thoughts

            if msg.get("model") and not model:
                model = msg["model"]

        if total_input + total_output == 0:
            return None

        return DetectedSession(
            provider="gemini",
            provider_display="Gemini CLI",
            provider_session_id=session_id,
            started_at=first_ts or started or last_updated,
            ended_at=last_ts or last_updated,
            model=model or "gemini-2-5-flash",
            input_tokens=total_input,
            output_tokens=total_output,
            cache_read_tokens=total_cached,
            reasoning_tokens=total_thoughts,
        )

    def _parse_legacy(self, path: Path, since: datetime) -> Optional[DetectedSession]:
        """Legacy: { stats: { models: { name: { tokens: { prompt, candidates, cached } } } } }"""
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

        if not isinstance(data, dict):
            return None

        stats = data.get("stats", {})
        models_data = stats.get("models", {})
        if not models_data:
            return None

        total_input = total_output = total_cached = 0
        model = ""

        for model_name, mdata in models_data.items():
            if not model:
                model = model_name
            tokens = mdata.get("tokens", {})
            total_input += tokens.get("prompt", 0) or tokens.get("input", 0) or 0
            total_output += tokens.get("candidates", 0) or tokens.get("output", 0) or 0
            total_cached += tokens.get("cached", 0) or 0

        if total_input + total_output == 0:
            return None

        # Use file modification time as session end
        try:
            mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
        except OSError:
            return None

        if mtime <= since:
            return None

        return DetectedSession(
            provider="gemini",
            provider_display="Gemini CLI",
            provider_session_id=str(path.stem),
            started_at=mtime,
            ended_at=mtime,
            model=model or "gemini-2-5-flash",
            input_tokens=total_input,
            output_tokens=total_output,
            cache_read_tokens=total_cached,
        )

    @staticmethod
    def _parse_ts(value: object) -> Optional[datetime]:
        if not value:
            return None
        if isinstance(value, (int, float)):
            try:
                return datetime.fromtimestamp(value / 1000, tz=timezone.utc)
            except (OSError, ValueError):
                return None
        if isinstance(value, str):
            try:
                return datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                return None
        return None
