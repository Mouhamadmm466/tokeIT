from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Optional

from .models import (
    Config, Goal, GoalsEnvelope, PatternRecord, PatternsEnvelope,
    Session, SessionStatus, StorageEnvelope,
)

_DEFAULT_DIR = Path.home() / ".toke"
_SESSIONS_FILE = "sessions.json"
_CONFIG_FILE = "config.json"
_PATTERNS_FILE = "patterns.json"
_GOALS_FILE = "goals.json"

STORAGE_WARNING_THRESHOLD = 5_000


def _data_dir(override: Optional[str] = None) -> Path:
    if override:
        return Path(override)
    env = os.environ.get("TOKE_DATA_DIR")
    if env:
        return Path(env)
    return _DEFAULT_DIR


class StorageManager:
    def __init__(self, data_dir: Optional[str] = None) -> None:
        self.dir = _data_dir(data_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._sessions_path = self.dir / _SESSIONS_FILE
        self._config_path = self.dir / _CONFIG_FILE
        self._patterns_path = self.dir / _PATTERNS_FILE
        self._goals_path = self.dir / _GOALS_FILE

    # ------------------------------------------------------------------
    # Config
    # ------------------------------------------------------------------

    def load_config(self) -> Config:
        if not self._config_path.exists():
            return Config()
        try:
            data = json.loads(self._config_path.read_text())
            return Config.model_validate(data)
        except Exception:
            return Config()

    def save_config(self, config: Config) -> None:
        self._atomic_write(self._config_path, config.model_dump_json(indent=2))

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------

    @staticmethod
    def _load_envelope_path(path: Path) -> StorageEnvelope:
        if not path.exists():
            return StorageEnvelope()
        data = json.loads(path.read_text())
        return StorageEnvelope.model_validate(data)

    def load(self) -> StorageEnvelope:
        if not self._sessions_path.exists():
            return StorageEnvelope()
        try:
            data = json.loads(self._sessions_path.read_text())
            envelope = StorageEnvelope.model_validate(data)
            if len(envelope.sessions) > STORAGE_WARNING_THRESHOLD:
                import sys
                print(
                    f"[toke] Warning: {len(envelope.sessions)} sessions stored. "
                    "Consider running `toke export` and pruning old data.",
                    file=sys.stderr,
                )
            return envelope
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load session data from {self._sessions_path}: {exc}"
            ) from exc

    def save(self, envelope: StorageEnvelope) -> None:
        self._atomic_write(self._sessions_path, envelope.model_dump_json(indent=2))

    def get_active(self) -> Optional[Session]:
        envelope = self.load()
        active = [s for s in envelope.sessions if s.status == SessionStatus.ACTIVE]
        if not active:
            return None
        return max(active, key=lambda s: s.started_at)

    def get_by_id(self, short_or_full_id: str) -> Optional[Session]:
        envelope = self.load()
        for session in envelope.sessions:
            if session.id == short_or_full_id or session.id.startswith(short_or_full_id):
                return session
        return None

    def add_session(self, session: Session) -> None:
        envelope = self.load()
        envelope.sessions.append(session)
        self.save(envelope)

    def session_exists_by_provider_id(self, provider: str, provider_session_id: str) -> bool:
        envelope = self.load()
        return any(
            s.provider == provider and s.provider_session_id == provider_session_id
            for s in envelope.sessions
        )

    def update_session(self, updated: Session) -> bool:
        envelope = self.load()
        for i, s in enumerate(envelope.sessions):
            if s.id == updated.id:
                envelope.sessions[i] = updated
                self.save(envelope)
                return True
        return False

    def delete_session(self, session_id: str) -> bool:
        envelope = self.load()
        original_len = len(envelope.sessions)
        envelope.sessions = [
            s for s in envelope.sessions
            if s.id != session_id and not s.id.startswith(session_id)
        ]
        if len(envelope.sessions) == original_len:
            return False
        self.save(envelope)
        return True

    def list_sessions(
        self,
        *,
        label: Optional[str] = None,
        model: Optional[str] = None,
        tag: Optional[str] = None,
        since_dt=None,
        limit: Optional[int] = None,
        status: Optional[SessionStatus] = None,
    ) -> list[Session]:
        envelope = self.load()
        sessions = envelope.sessions

        if label:
            sessions = [s for s in sessions if s.label and label.lower() in s.label.lower()]
        if model:
            sessions = [s for s in sessions if model.lower() in s.model.lower()]
        if tag:
            sessions = [s for s in sessions if tag.lower() in [t.lower() for t in s.tags]]
        if since_dt:
            sessions = [s for s in sessions if s.started_at >= since_dt]
        if status:
            sessions = [s for s in sessions if s.status == status]

        sessions = sorted(sessions, key=lambda s: s.started_at, reverse=True)

        if limit:
            sessions = sessions[:limit]

        return sessions

    # ------------------------------------------------------------------
    # Patterns
    # ------------------------------------------------------------------

    def load_patterns(self) -> PatternsEnvelope:
        if not self._patterns_path.exists():
            return PatternsEnvelope()
        try:
            data = json.loads(self._patterns_path.read_text())
            return PatternsEnvelope.model_validate(data)
        except Exception:
            return PatternsEnvelope()

    def save_patterns(self, envelope: PatternsEnvelope) -> None:
        self._atomic_write(self._patterns_path, envelope.model_dump_json(indent=2))

    def upsert_pattern(self, pattern: PatternRecord) -> None:
        envelope = self.load_patterns()
        for i, p in enumerate(envelope.patterns):
            if p.pattern_id == pattern.pattern_id:
                envelope.patterns[i] = pattern
                self.save_patterns(envelope)
                return
        envelope.patterns.append(pattern)
        self.save_patterns(envelope)

    def get_pattern(self, pattern_id: str) -> Optional[PatternRecord]:
        envelope = self.load_patterns()
        return next((p for p in envelope.patterns if p.pattern_id == pattern_id), None)

    # ------------------------------------------------------------------
    # Goals
    # ------------------------------------------------------------------

    def load_goals(self) -> GoalsEnvelope:
        if not self._goals_path.exists():
            return GoalsEnvelope()
        try:
            data = json.loads(self._goals_path.read_text())
            return GoalsEnvelope.model_validate(data)
        except Exception:
            return GoalsEnvelope()

    def save_goals(self, envelope: GoalsEnvelope) -> None:
        self._atomic_write(self._goals_path, envelope.model_dump_json(indent=2))

    def add_goal(self, goal: Goal) -> None:
        envelope = self.load_goals()
        envelope.goals.append(goal)
        self.save_goals(envelope)

    def delete_goal(self, goal_id: str) -> bool:
        envelope = self.load_goals()
        original = len(envelope.goals)
        envelope.goals = [g for g in envelope.goals if not g.id.startswith(goal_id)]
        if len(envelope.goals) == original:
            return False
        self.save_goals(envelope)
        return True

    def list_goals(self, active_only: bool = True) -> list[Goal]:
        envelope = self.load_goals()
        goals = envelope.goals
        if active_only:
            goals = [g for g in goals if g.active]
        return goals

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _atomic_write(self, path: Path, content: str) -> None:
        tmp_fd, tmp_path = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(tmp_fd, "w") as f:
                f.write(content)
            os.replace(tmp_path, path)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise
