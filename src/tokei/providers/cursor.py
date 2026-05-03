from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .base import DetectedSession, ProviderAdapter, REGISTRY

_CURSOR_CACHE_DIR = Path.home() / ".config" / "tokei" / "cursor-cache"
_CURSOR_CREDENTIALS = Path.home() / ".config" / "tokei" / "cursor-credentials.json"
_CURSOR_EXPORT_URL = "https://cursor.com/api/dashboard/export-usage-events-csv?strategy=tokens"


@REGISTRY.register
class CursorAdapter(ProviderAdapter):
    provider_id = "cursor"
    display_name = "Cursor"
    color = "bright_white"

    def is_available(self) -> bool:
        # Available if cached CSV exists OR credentials exist
        return _CURSOR_CACHE_DIR.exists() or _CURSOR_CREDENTIALS.exists()

    def is_authenticated(self) -> bool:
        return _CURSOR_CREDENTIALS.exists()

    def scan(self, since: datetime, cache_dir: Optional[Path] = None) -> list[DetectedSession]:
        if since.tzinfo is None:
            since = since.replace(tzinfo=timezone.utc)

        csv_path = self._find_cached_csv(cache_dir)
        if not csv_path:
            return []

        return self._parse_csv(csv_path, since)

    def login(self, token: str, email: str = "") -> None:
        """Save Cursor session token for future API calls."""
        _CURSOR_CREDENTIALS.parent.mkdir(parents=True, exist_ok=True)
        _CURSOR_CREDENTIALS.write_text(
            json.dumps({"token": token, "email": email})
        )

    def refresh(self) -> int:
        """Download latest usage CSV from cursor.com. Returns number of rows fetched."""
        if not self.is_authenticated():
            raise RuntimeError(
                "Not authenticated. Run `toke cursor login <token>` first.\n"
                "Get your token from: cursor.com → Settings → General → "
                "open browser DevTools → Application → Cookies → WorkosCursorSessionToken"
            )

        creds = json.loads(_CURSOR_CREDENTIALS.read_text())
        token = creds.get("token", "")
        email = creds.get("email", "")

        import urllib.request
        req = urllib.request.Request(
            _CURSOR_EXPORT_URL,
            headers={"Cookie": f"WorkosCursorSessionToken={token}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                content = resp.read().decode("utf-8")
        except Exception as exc:
            raise RuntimeError(f"Failed to fetch Cursor usage data: {exc}") from exc

        _CURSOR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        suffix = f".{email}" if email else ""
        csv_path = _CURSOR_CACHE_DIR / f"usage{suffix}.csv"
        csv_path.write_text(content)

        lines = content.strip().splitlines()
        return max(0, len(lines) - 1)  # subtract header

    def _find_cached_csv(self, override: Optional[Path] = None) -> Optional[Path]:
        d = override or _CURSOR_CACHE_DIR
        if not d.exists():
            return None
        for f in sorted(d.glob("usage*.csv"), reverse=True):
            return f
        return None

    def _parse_csv(self, csv_path: Path, since: datetime) -> list[DetectedSession]:
        """
        Cursor CSV has three format versions:
        v1: Date, Model, Input (w/ Cache Write), Input (w/o Cache Write), Cache Read, Output Tokens, ...
        v2: adds Kind, Max Mode columns
        v3: adds Cloud Agent ID, Automation ID columns
        """
        results: list[DetectedSession] = []
        try:
            content = csv_path.read_text(encoding="utf-8")
            reader = csv.DictReader(io.StringIO(content))

            for row in reader:
                ds = self._parse_row(row, since)
                if ds:
                    results.append(ds)
        except (OSError, csv.Error):
            pass
        return results

    def _parse_row(self, row: dict, since: datetime) -> Optional[DetectedSession]:
        date_str = row.get("Date", "").strip()
        if not date_str:
            return None

        try:
            date = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError:
            return None

        if date <= since:
            return None

        model = row.get("Model", "").strip() or "unknown"

        def _int(key: str) -> int:
            v = row.get(key, "0") or "0"
            try:
                return int(float(v.replace(",", "")))
            except ValueError:
                return 0

        # v1+ columns (with cache write in input)
        inp_with_cw = _int("Input (w/ Cache Write)")
        inp_without_cw = _int("Input (w/o Cache Write)")
        cache_read = _int("Cache Read")
        output = _int("Output Tokens")

        # Derive: input_exclusive = with_cw - cache_read (approximate)
        if inp_with_cw > 0:
            input_tokens = max(0, inp_with_cw - cache_read)
            cache_write = max(0, inp_with_cw - inp_without_cw) if inp_without_cw > 0 else 0
        else:
            input_tokens = inp_without_cw
            cache_write = 0

        if input_tokens + output == 0:
            return None

        # Use date as both start and end (daily granularity)
        row_id = f"{date_str}:{model}"

        return DetectedSession(
            provider="cursor",
            provider_display="Cursor",
            provider_session_id=row_id,
            started_at=date,
            ended_at=date,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
        )
