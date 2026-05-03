from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .claude_detect import _all_jsonl_files, _CLAUDE_DIR


@dataclass
class PromptProfile:
    """Analysis of the actual conversation quality during a session."""
    message_count: int = 0
    avg_input_per_message: float = 0.0
    cache_hit_rate: float = 0.0
    retry_count: int = 0
    long_message_count: int = 0
    tool_use_count: int = 0
    total_exchanges: int = 0

    @property
    def has_data(self) -> bool:
        return self.message_count > 0

    @property
    def context_bloat_score(self) -> float:
        """0–100: higher means more context bloat detected."""
        if not self.has_data:
            return 0.0
        factors = []
        # long messages indicate large context being sent
        if self.message_count > 0:
            factors.append(min(self.long_message_count / self.message_count, 1.0) * 100)
        # low cache hit rate means context isn't being reused
        factors.append((1.0 - self.cache_hit_rate) * 100)
        return sum(factors) / len(factors) if factors else 0.0

    @property
    def retry_rate(self) -> float:
        if self.message_count == 0:
            return 0.0
        return self.retry_count / self.message_count


def analyze_transcript(
    start_time: datetime,
    end_time: datetime,
    claude_dir: Optional[Path] = None,
) -> PromptProfile:
    """
    Read Claude Code JSONL transcripts for the session window and extract
    prompt quality signals.
    """
    profile = PromptProfile()
    base = claude_dir or _CLAUDE_DIR
    if not base.exists():
        return profile

    if start_time.tzinfo is None:
        start_time = start_time.replace(tzinfo=timezone.utc)
    if end_time.tzinfo is None:
        end_time = end_time.replace(tzinfo=timezone.utc)

    total_input = 0
    total_cache_read = 0
    user_messages: list[str] = []
    assistant_count = 0

    for project_dir in base.iterdir():
        if not project_dir.is_dir():
            continue
        for jsonl_file in _all_jsonl_files(project_dir):
            try:
                with open(jsonl_file, encoding="utf-8") as f:
                    for raw_line in f:
                        raw_line = raw_line.strip()
                        if not raw_line:
                            continue
                        try:
                            entry = json.loads(raw_line)
                        except json.JSONDecodeError:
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

                        entry_type = entry.get("type")

                        if entry_type == "assistant":
                            usage = entry.get("message", {}).get("usage", {})
                            inp = usage.get("input_tokens", 0)
                            cr = usage.get("cache_read_input_tokens", 0)
                            total_input += inp
                            total_cache_read += cr
                            assistant_count += 1

                            # count tool use
                            content = entry.get("message", {}).get("content", [])
                            for block in content:
                                if isinstance(block, dict) and block.get("type") == "tool_use":
                                    profile.tool_use_count += 1

                        elif entry_type == "user":
                            msg = entry.get("message", {})
                            if isinstance(msg, dict):
                                content = msg.get("content", "")
                                if isinstance(content, str):
                                    user_messages.append(content)
                                elif isinstance(content, list):
                                    text = " ".join(
                                        b.get("text", "") for b in content
                                        if isinstance(b, dict) and b.get("type") == "text"
                                    )
                                    user_messages.append(text)
            except (OSError, PermissionError):
                pass

    if assistant_count == 0:
        return profile

    profile.message_count = assistant_count
    profile.avg_input_per_message = total_input / assistant_count if assistant_count else 0.0
    profile.cache_hit_rate = (
        total_cache_read / total_input if total_input > 0 else 0.0
    )
    profile.total_exchanges = len(user_messages)

    # detect retries: very similar consecutive user messages
    profile.retry_count = _count_retries(user_messages)

    # long message: input tokens per message > 10k (likely bloated context)
    profile.long_message_count = max(
        0,
        int(assistant_count * max(0, (profile.avg_input_per_message - 10_000) / 10_000)),
    )

    return profile


def _count_retries(messages: list[str]) -> int:
    """Count messages that look like retries of the previous message."""
    if len(messages) < 2:
        return 0
    retries = 0
    for i in range(1, len(messages)):
        prev = messages[i - 1].lower().strip()
        curr = messages[i].lower().strip()
        if not prev or not curr:
            continue
        # Same first 60 chars = likely a retry/refinement
        if len(prev) > 20 and len(curr) > 20 and prev[:60] == curr[:60]:
            retries += 1
        # Very short follow-up after long message = clarification retry
        elif len(prev) > 200 and len(curr) < 50:
            retries += 1
    return retries
