"""Spend_Gate tests."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pipeline.errors import SpendNotApproved
from pipeline.spend_gate import ENV_VAR, approved, require_approved

LISTED = [None, "", "0", "true", "yes", " 1", "1 ", "1"]

values = st.one_of(st.none(), st.sampled_from(LISTED), st.text())
others = st.dictionaries(st.text().filter(lambda k: k != ENV_VAR), st.text(), max_size=5)


# Feature: commit-pipeline, Property 19: The Spend_Gate passes only for the string "1"
@given(others=others, value=values)
def test_gate_passes_only_for_the_string_1(others: dict[str, str], value: str | None) -> None:
    env = dict(others)
    if value is not None:
        env[ENV_VAR] = value
    before = dict(env)

    expected = value == "1"
    assert approved(env) is expected
    if expected:
        require_approved(env)
    else:
        with pytest.raises(SpendNotApproved) as info:
            require_approved(env)
        assert ENV_VAR in str(info.value)
        assert "1" in str(info.value)
    assert env == before


@pytest.mark.parametrize("value", [None, "", "0", "true", "yes", " 1", "1 "])
def test_listed_values_fail(value: str | None) -> None:
    env = {} if value is None else {ENV_VAR: value}
    assert not approved(env)
    with pytest.raises(SpendNotApproved):
        require_approved(env)
