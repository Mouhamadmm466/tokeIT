import pytest

from tokei.models import Config, Session
from tokei.pricing import BUILTIN_PRICING, calculate_cost, resolve_model


def test_resolve_by_exact_name():
    config = Config()
    entry = resolve_model("claude-sonnet-4", config)
    assert entry is not None
    assert entry.model == "claude-sonnet-4"


def test_resolve_by_alias():
    config = Config()
    entry = resolve_model("sonnet", config)
    assert entry is not None
    assert entry.model == "claude-sonnet-4"


def test_resolve_case_insensitive():
    config = Config()
    entry = resolve_model("GPT-4O", config)
    assert entry is not None
    assert entry.model == "gpt-4o"


def test_resolve_unknown_returns_none():
    config = Config()
    assert resolve_model("some-unknown-model-xyz", config) is None


def test_resolve_user_override_takes_priority():
    from tokei.models import PricingEntry
    config = Config()
    config.pricing_overrides["claude-sonnet-4"] = PricingEntry(
        model="claude-sonnet-4",
        input_per_1m=99.0,
        output_per_1m=99.0,
    )
    entry = resolve_model("claude-sonnet-4", config)
    assert entry.input_per_1m == 99.0


def test_calculate_cost_basic():
    config = Config()
    entry = resolve_model("claude-sonnet-4", config)
    session = Session(input_tokens=1_000_000, output_tokens=1_000_000)
    cost = calculate_cost(session, entry)
    # $3/1M input + $15/1M output = $18
    assert abs(cost - 18.0) < 0.0001


def test_calculate_cost_zero_tokens():
    config = Config()
    entry = resolve_model("claude-sonnet-4", config)
    session = Session()
    cost = calculate_cost(session, entry)
    assert cost == 0.0


def test_calculate_cost_with_cache():
    config = Config()
    entry = resolve_model("claude-sonnet-4", config)
    session = Session(
        input_tokens=0,
        output_tokens=0,
        cache_read_tokens=1_000_000,
        cache_write_tokens=1_000_000,
    )
    cost = calculate_cost(session, entry)
    # $0.30 read + $3.75 write = $4.05
    assert abs(cost - 4.05) < 0.0001


def test_all_builtin_models_resolvable():
    config = Config()
    for entry in BUILTIN_PRICING:
        found = resolve_model(entry.model, config)
        assert found is not None, f"Could not resolve builtin model: {entry.model}"
