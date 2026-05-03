from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


@dataclass
class DetectedUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    models: list[str] = field(default_factory=list)
    message_count: int = 0

    @property
    def dominant_model(self) -> Optional[str]:
        if not self.models:
            return None
        return max(set(self.models), key=self.models.count)

    @property
    def has_data(self) -> bool:
        return self.message_count > 0


_CLAUDE_DIR = Path.home() / ".claude" / "projects"

# Map Claude Code model IDs → tokei canonical names
_MODEL_ALIASES: dict[str, str] = {
    "claude-opus-4-5": "claude-opus-4",
    "claude-opus-4-7": "claude-opus-4",
    "claude-sonnet-4-5": "claude-sonnet-4",
    "claude-sonnet-4-6": "claude-sonnet-4",
    "claude-haiku-4-5-20251001": "claude-haiku-4-5",
    "claude-haiku-4-5": "claude-haiku-4-5",
}


def _normalize_model(raw: str) -> str:
    return _MODEL_ALIASES.get(raw, raw)


def _project_dir_for_cwd(cwd: Optional[str] = None, base: Optional[Path] = None) -> Optional[Path]:
    """Convert a filesystem path to the Claude Code project directory name."""
    path = cwd or os.getcwd()
    # Claude encodes paths as: replace '/' with '-', strip leading '-'
    encoded = path.replace("/", "-").lstrip("-")
    candidate = (base or _CLAUDE_DIR) / f"-{encoded}"
    return candidate if candidate.exists() else None


def _all_jsonl_files(project_dir: Path) -> list[Path]:
    return sorted(project_dir.glob("*.jsonl"))


def scan_transcripts(
    start_time: datetime,
    end_time: datetime,
    cwd: Optional[str] = None,
    claude_dir: Optional[Path] = None,
) -> DetectedUsage:
    """
    Scan Claude Code JSONL transcripts for assistant messages between
    start_time and end_time and aggregate token usage.
    """
    usage = DetectedUsage()

    base = claude_dir or _CLAUDE_DIR
    if not base.exists():
        return usage

    # collect all project dirs to scan (current cwd first, then all others)
    dirs_to_scan: list[Path] = []
    preferred = _project_dir_for_cwd(cwd, base=base)
    if preferred:
        dirs_to_scan.append(preferred)
    # also scan all other projects in case the user has a multi-root setup
    for p in base.iterdir():
        if p.is_dir() and p != preferred:
            dirs_to_scan.append(p)

    # ensure start/end are timezone-aware UTC
    if start_time.tzinfo is None:
        start_time = start_time.replace(tzinfo=timezone.utc)
    if end_time.tzinfo is None:
        end_time = end_time.replace(tzinfo=timezone.utc)

    for project_dir in dirs_to_scan:
        for jsonl_file in _all_jsonl_files(project_dir):
            _scan_file(jsonl_file, start_time, end_time, usage)

    return usage


def _scan_file(
    path: Path,
    start_time: datetime,
    end_time: datetime,
    usage: DetectedUsage,
) -> None:
    try:
        with open(path, encoding="utf-8") as f:
            for raw_line in f:
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                try:
                    entry = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue

                if entry.get("type") != "assistant":
                    continue

                ts_str = entry.get("timestamp")
                if not ts_str:
                    continue

                try:
                    ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
                except ValueError:
                    continue

                if not (start_time <= ts <= end_time):
                    continue

                msg = entry.get("message", {})
                token_data = msg.get("usage", {})

                usage.input_tokens += token_data.get("input_tokens", 0)
                usage.output_tokens += token_data.get("output_tokens", 0)
                usage.cache_read_tokens += token_data.get("cache_read_input_tokens", 0)
                usage.cache_write_tokens += token_data.get("cache_creation_input_tokens", 0)
                usage.message_count += 1

                raw_model = msg.get("model", "")
                if raw_model:
                    usage.models.append(_normalize_model(raw_model))

    except (OSError, PermissionError):
        pass
