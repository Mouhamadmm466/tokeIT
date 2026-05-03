from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .base import DetectedSession, ProviderAdapter, REGISTRY

_COPILOT_OTEL = Path(
    os.environ.get("COPILOT_OTEL_FILE_EXPORTER_PATH",
                   str(Path.home() / ".copilot" / "otel" / "copilot.jsonl"))
)


@REGISTRY.register
class CopilotAdapter(ProviderAdapter):
    provider_id = "copilot"
    display_name = "GitHub Copilot"
    color = "white"

    def is_available(self) -> bool:
        # Only available if the OTEL log file itself exists.
        # ~/.copilot/ existing alone means only the IDE extension is installed,
        # not the CLI which produces token logs.
        return _COPILOT_OTEL.exists() and _COPILOT_OTEL.stat().st_size > 0

    def watch_paths(self) -> list[Path]:
        return [_COPILOT_OTEL.parent] if _COPILOT_OTEL.parent.exists() else []

    def scan(self, since: datetime, otel_file: Optional[Path] = None) -> list[DetectedSession]:
        if since.tzinfo is None:
            since = since.replace(tzinfo=timezone.utc)
        path = otel_file or _COPILOT_OTEL
        if not path.exists():
            return []

        # Group OTel spans by traceId
        spans: dict[str, list[dict]] = {}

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

                    # Only process chat spans
                    op = (entry.get("attributes") or {}).get("gen_ai.operation.name", "")
                    name = entry.get("name", "")
                    if op != "chat" and not name.startswith("chat"):
                        continue

                    trace_id = entry.get("traceId", "")
                    span_id = entry.get("spanId", "")
                    if not trace_id:
                        continue

                    dedup = f"{trace_id}:{span_id}"
                    spans.setdefault(trace_id, []).append({**entry, "_dedup": dedup})

        except (OSError, PermissionError):
            return []

        # Aggregate per trace
        results: list[DetectedSession] = []
        seen_dedup: set[str] = set()

        for trace_id, trace_spans in spans.items():
            total_input = total_output = total_cr = total_cw = total_reasoning = 0
            model = ""
            first_ts: Optional[datetime] = None
            last_ts: Optional[datetime] = None

            for span in trace_spans:
                dedup = span["_dedup"]
                if dedup in seen_dedup:
                    continue
                seen_dedup.add(dedup)

                attrs = span.get("attributes") or {}

                # Parse timestamp: OTel uses [seconds, nanoseconds]
                start = span.get("startTimeUnixNano") or span.get("startTime")
                ts = self._parse_otel_ts(start)
                if ts:
                    if first_ts is None:
                        first_ts = ts
                    last_ts = ts

                inp = attrs.get("gen_ai.usage.input_tokens", 0) or 0
                out = attrs.get("gen_ai.usage.output_tokens", 0) or 0
                cr = attrs.get("gen_ai.usage.cache_read_input_tokens", 0) or 0
                cw = attrs.get("gen_ai.usage.cache_creation_input_tokens", 0) or 0
                rs = attrs.get("gen_ai.usage.reasoning_output_tokens", 0) or 0

                # OTel sometimes reports input inclusive of cache_read — subtract
                if inp > 0 and cr > 0:
                    inp = max(0, inp - cr)

                total_input += inp
                total_output += out
                total_cr += cr
                total_cw += cw
                total_reasoning += rs

                if attrs.get("gen_ai.request.model") and not model:
                    model = attrs["gen_ai.request.model"]

            if total_input + total_output == 0:
                continue
            if last_ts is None or last_ts <= since:
                continue

            results.append(DetectedSession(
                provider="copilot",
                provider_display="GitHub Copilot",
                provider_session_id=trace_id,
                started_at=first_ts or last_ts,
                ended_at=last_ts,
                model=model or "gpt-4o",
                input_tokens=total_input,
                output_tokens=total_output,
                cache_read_tokens=total_cr,
                cache_write_tokens=total_cw,
                reasoning_tokens=total_reasoning,
            ))

        return results

    @staticmethod
    def _parse_otel_ts(value: object) -> Optional[datetime]:
        if not value:
            return None
        if isinstance(value, list) and len(value) >= 1:
            # [seconds, nanoseconds]
            seconds = value[0]
            try:
                return datetime.fromtimestamp(seconds, tz=timezone.utc)
            except (OSError, ValueError):
                return None
        if isinstance(value, (int, float)):
            v = int(value)
            # nanoseconds
            if v > 1_000_000_000_000_000_000:
                v //= 1_000_000_000
            elif v > 1_000_000_000_000:
                v //= 1_000
            try:
                return datetime.fromtimestamp(v, tz=timezone.utc)
            except (OSError, ValueError):
                return None
        return None
