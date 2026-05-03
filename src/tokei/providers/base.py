from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


@dataclass
class DetectedSession:
    """Normalized session data extracted from any AI tool."""
    provider: str               # canonical id: "claude_code", "cursor", etc.
    provider_display: str       # human name: "Claude Code", "Cursor", etc.
    provider_session_id: str    # unique id within the provider (for dedup)

    started_at: datetime
    ended_at: datetime
    model: str

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0

    cwd: Optional[str] = None
    git_branch: Optional[str] = None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def duration_seconds(self) -> float:
        return (self.ended_at - self.started_at).total_seconds()

    @property
    def dedup_key(self) -> str:
        return f"{self.provider}:{self.provider_session_id}"


class ProviderAdapter(ABC):
    provider_id: str       # snake_case canonical id
    display_name: str      # human-readable name
    color: str = "cyan"    # for CLI display

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if this tool is installed on this machine."""

    @abstractmethod
    def scan(self, since: datetime) -> list[DetectedSession]:
        """Return all sessions that ended after `since`."""

    def watch_paths(self) -> list[Path]:
        """Paths the file watcher should monitor for live updates. Empty = poll only."""
        return []


class _Registry:
    def __init__(self) -> None:
        self._adapters: list[type[ProviderAdapter]] = []

    def register(self, cls: type[ProviderAdapter]) -> type[ProviderAdapter]:
        self._adapters.append(cls)
        return cls

    def all_instances(self) -> list[ProviderAdapter]:
        return [cls() for cls in self._adapters]

    def available_instances(self) -> list[ProviderAdapter]:
        return [a for a in self.all_instances() if a.is_available()]


REGISTRY = _Registry()
