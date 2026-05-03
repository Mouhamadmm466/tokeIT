from __future__ import annotations

from typing import Optional

from .models import Config, PricingEntry, Session

# Pricing as of May 2026 — override via `toke config pricing set`
BUILTIN_PRICING: list[PricingEntry] = [
    # Anthropic Claude
    PricingEntry(
        model="claude-opus-4",
        aliases=["opus-4", "opus", "claude-opus"],
        input_per_1m=15.00,
        output_per_1m=75.00,
        cache_read_per_1m=1.50,
        cache_write_per_1m=18.75,
        context_window_k=200,
    ),
    PricingEntry(
        model="claude-sonnet-4",
        aliases=["sonnet-4", "sonnet", "claude-sonnet", "claude-sonnet-4-6", "claude-sonnet-3-7"],
        input_per_1m=3.00,
        output_per_1m=15.00,
        cache_read_per_1m=0.30,
        cache_write_per_1m=3.75,
        context_window_k=200,
    ),
    PricingEntry(
        model="claude-haiku-4-5",
        aliases=["haiku", "haiku-4-5", "haiku-3-5", "claude-haiku"],
        input_per_1m=0.80,
        output_per_1m=4.00,
        cache_read_per_1m=0.08,
        cache_write_per_1m=1.00,
        context_window_k=200,
    ),
    # OpenAI
    PricingEntry(
        model="gpt-4o",
        aliases=["gpt4o", "4o"],
        input_per_1m=2.50,
        output_per_1m=10.00,
        context_window_k=128,
    ),
    PricingEntry(
        model="gpt-4o-mini",
        aliases=["4o-mini"],
        input_per_1m=0.15,
        output_per_1m=0.60,
        context_window_k=128,
    ),
    PricingEntry(
        model="o3",
        aliases=["openai-o3"],
        input_per_1m=2.00,
        output_per_1m=8.00,
        context_window_k=200,
    ),
    PricingEntry(
        model="o4-mini",
        aliases=["openai-o4-mini"],
        input_per_1m=1.10,
        output_per_1m=4.40,
        context_window_k=200,
    ),
    # Google Gemini
    PricingEntry(
        model="gemini-2-5-pro",
        aliases=["gemini-pro", "gemini-2.5-pro", "gemini"],
        input_per_1m=1.25,
        output_per_1m=10.00,
        context_window_k=1000,
    ),
    PricingEntry(
        model="gemini-2-5-flash",
        aliases=["gemini-flash", "gemini-2.5-flash"],
        input_per_1m=0.15,
        output_per_1m=0.60,
        context_window_k=1000,
    ),
]


def normalize_model_name(name: str) -> str:
    return name.strip().lower().replace(" ", "-").replace("_", "-")


def _normalize(name: str) -> str:
    return name.strip().lower().replace(" ", "-").replace("_", "-")


def resolve_model(name: str, config: Config) -> Optional[PricingEntry]:
    key = _normalize(name)

    # user overrides take priority
    if key in config.pricing_overrides:
        return config.pricing_overrides[key]
    for override_key, entry in config.pricing_overrides.items():
        if key in [_normalize(a) for a in entry.aliases]:
            return entry

    # builtin table
    for entry in BUILTIN_PRICING:
        if _normalize(entry.model) == key:
            return entry
        if key in [_normalize(a) for a in entry.aliases]:
            return entry

    return None


def calculate_cost(session: Session, entry: PricingEntry) -> float:
    cost = 0.0
    if session.input_tokens:
        cost += (session.input_tokens / 1_000_000) * entry.input_per_1m
    if session.output_tokens:
        cost += (session.output_tokens / 1_000_000) * entry.output_per_1m
    if session.cache_read_tokens:
        cost += (session.cache_read_tokens / 1_000_000) * entry.cache_read_per_1m
    if session.cache_write_tokens:
        cost += (session.cache_write_tokens / 1_000_000) * entry.cache_write_per_1m
    return round(cost, 6)


def cheaper_alternatives(model_name: str) -> list[PricingEntry]:
    entry = next(
        (e for e in BUILTIN_PRICING if _normalize(e.model) == _normalize(model_name)), None
    )
    if entry is None:
        return []
    ref_avg = (entry.input_per_1m + entry.output_per_1m) / 2
    return [
        e for e in BUILTIN_PRICING
        if (e.input_per_1m + e.output_per_1m) / 2 < ref_avg * 0.5
        and _normalize(e.model) != _normalize(model_name)
    ]
