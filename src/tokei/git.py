from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


@dataclass
class GitOutcome:
    lines_added: int = 0
    lines_removed: int = 0
    files_changed: int = 0
    commits: int = 0
    commit_hashes: list[str] = field(default_factory=list)
    branch: Optional[str] = None

    @property
    def has_data(self) -> bool:
        return self.commits > 0 or self.files_changed > 0

    @property
    def net_lines(self) -> int:
        return self.lines_added - self.lines_removed


def _run(cmd: list[str], cwd: str) -> str:
    try:
        result = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result.stdout.strip() if result.returncode == 0 else ""
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return ""


def _is_git_repo(cwd: str) -> bool:
    return bool(_run(["git", "rev-parse", "--git-dir"], cwd))


def _current_branch(cwd: str) -> Optional[str]:
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd)
    return branch if branch and branch != "HEAD" else None


def _commits_since(cwd: str, since: datetime) -> list[str]:
    since_iso = since.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    output = _run(
        ["git", "log", f"--since={since_iso}", "--pretty=format:%H", "--no-merges"],
        cwd,
    )
    return [h.strip() for h in output.splitlines() if h.strip()]


def _diff_stats_for_commits(cwd: str, commit_hashes: list[str]) -> tuple[int, int, int]:
    """Returns (lines_added, lines_removed, files_changed) for a list of commits."""
    if not commit_hashes:
        return 0, 0, 0

    added = removed = files = 0
    seen_files: set[str] = set()

    for sha in commit_hashes:
        output = _run(
            ["git", "show", "--stat", "--format=", sha],
            cwd,
        )
        for line in output.splitlines():
            line = line.strip()
            if not line:
                continue
            # "src/foo.py | 12 ++---"
            if "|" in line:
                parts = line.split("|")
                fname = parts[0].strip()
                seen_files.add(fname)
                stat_part = parts[1].strip() if len(parts) > 1 else ""
                plusses = stat_part.count("+")
                minuses = stat_part.count("-")
                added += plusses
                removed += minuses

        files = len(seen_files)

    return added, removed, files


def scan_git_outcome(since: datetime, cwd: Optional[str] = None) -> Optional[GitOutcome]:
    """
    Scan the git repo in cwd for commits and diff stats since the given datetime.
    Returns None if not in a git repo or git is not available.
    """
    import os
    repo_dir = cwd or os.getcwd()

    if not _is_git_repo(repo_dir):
        return None

    branch = _current_branch(repo_dir)
    hashes = _commits_since(repo_dir, since)

    if not hashes:
        # No commits — but check for uncommitted changes as a fallback
        diff_output = _run(["git", "diff", "--stat", "HEAD"], repo_dir)
        if not diff_output:
            return GitOutcome(branch=branch)

        added = removed = files = 0
        seen: set[str] = set()
        for line in diff_output.splitlines():
            if "|" in line:
                parts = line.split("|")
                seen.add(parts[0].strip())
                stat = parts[1].strip() if len(parts) > 1 else ""
                added += stat.count("+")
                removed += stat.count("-")
        return GitOutcome(
            lines_added=added,
            lines_removed=removed,
            files_changed=len(seen),
            commits=0,
            branch=branch,
        )

    la, lr, fc = _diff_stats_for_commits(repo_dir, hashes)
    return GitOutcome(
        lines_added=la,
        lines_removed=lr,
        files_changed=fc,
        commits=len(hashes),
        commit_hashes=hashes,
        branch=branch,
    )
