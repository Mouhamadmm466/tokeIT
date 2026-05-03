from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .base import DetectedSession, ProviderAdapter, REGISTRY

_OPENCODE_DIR = Path.home() / ".local" / "share" / "opencode"


@REGISTRY.register
class OpenCodeAdapter(ProviderAdapter):
    provider_id = "opencode"
    display_name = "OpenCode"
    color = "bright_magenta"

    def is_available(self) -> bool:
        return any(self._db_paths())

    def scan(self, since: datetime, opencode_dir: Optional[Path] = None) -> list[DetectedSession]:
        if since.tzinfo is None:
            since = since.replace(tzinfo=timezone.utc)

        results: list[DetectedSession] = []
        for db_path in self._db_paths(opencode_dir):
            results.extend(self._scan_db(db_path, since))
        return results

    def _db_paths(self, override: Optional[Path] = None):
        root = override or _OPENCODE_DIR
        for name in ["opencode.db", "opencode-stable.db", "opencode-nightly.db"]:
            p = root / name
            if p.exists():
                yield p

    def _scan_db(self, db_path: Path, since: datetime) -> list[DetectedSession]:
        results: list[DetectedSession] = []
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            conn.row_factory = sqlite3.Row

            # Try modern schema (message + session join)
            try:
                rows = conn.execute("""
                    SELECT m.id, m.session_id, m.data,
                           NULLIF(s.directory, '') AS workspace_root
                    FROM message m
                    LEFT JOIN session s ON s.id = m.session_id
                    WHERE json_extract(m.data, '$.role') = 'assistant'
                      AND json_extract(m.data, '$.tokens') IS NOT NULL
                    ORDER BY m.id, m.session_id
                """).fetchall()
            except sqlite3.OperationalError:
                # Legacy schema without session table
                rows = conn.execute("""
                    SELECT m.id, m.session_id, m.data, NULL AS workspace_root
                    FROM message m
                    WHERE json_extract(m.data, '$.role') = 'assistant'
                      AND json_extract(m.data, '$.tokens') IS NOT NULL
                    ORDER BY m.id, m.session_id
                """).fetchall()

            conn.close()

            # Group by session_id
            sessions: dict[str, list[sqlite3.Row]] = {}
            for row in rows:
                sid = row["session_id"]
                sessions.setdefault(sid, []).append(row)

            for sid, session_rows in sessions.items():
                ds = self._build_session(sid, session_rows, since)
                if ds:
                    results.append(ds)

        except (sqlite3.Error, OSError):
            pass

        return results

    def _build_session(
        self,
        session_id: str,
        rows: list[sqlite3.Row],
        since: datetime,
    ) -> Optional[DetectedSession]:
        total_input = total_output = total_cr = total_cw = total_reasoning = 0
        total_cost = 0.0
        model = provider = ""
        cwd: Optional[str] = None
        first_ts: Optional[datetime] = None
        last_ts: Optional[datetime] = None

        for row in rows:
            try:
                data = json.loads(row["data"])
            except (json.JSONDecodeError, TypeError):
                continue

            tokens = data.get("tokens", {})
            if not tokens:
                continue

            total_input += tokens.get("input", 0) or 0
            total_output += tokens.get("output", 0) or 0
            total_reasoning += tokens.get("reasoning", 0) or 0
            cache = tokens.get("cache", {}) or {}
            total_cr += cache.get("read", 0) or 0
            total_cw += cache.get("write", 0) or 0
            total_cost += data.get("cost", 0) or 0

            if data.get("modelID") and not model:
                model = data["modelID"]
            if data.get("providerID") and not provider:
                provider = data["providerID"]

            t = data.get("time", {}) or {}
            created = t.get("created") or t.get("start")
            if created:
                ts = self._parse_ts(created)
                if ts:
                    if first_ts is None or ts < first_ts:
                        first_ts = ts
                    if last_ts is None or ts > last_ts:
                        last_ts = ts

            if not cwd:
                path_data = data.get("path", {}) or {}
                cwd = path_data.get("root") or row["workspace_root"]

        if total_input + total_output == 0:
            return None
        if last_ts is None or last_ts <= since:
            return None

        return DetectedSession(
            provider="opencode",
            provider_display="OpenCode",
            provider_session_id=session_id,
            started_at=first_ts or last_ts,
            ended_at=last_ts,
            model=model or "unknown",
            input_tokens=total_input,
            output_tokens=total_output,
            cache_read_tokens=total_cr,
            cache_write_tokens=total_cw,
            reasoning_tokens=total_reasoning,
            cwd=cwd,
        )

    @staticmethod
    def _parse_ts(value: object) -> Optional[datetime]:
        if isinstance(value, (int, float)):
            v = int(value)
            # milliseconds if > 1e12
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
