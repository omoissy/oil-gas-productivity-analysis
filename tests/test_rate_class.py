from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from rate_class import UPPER_BOUNDS, boe_per_well_day, rate_class

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"

production = st.floats(min_value=0, max_value=1e9, allow_nan=False)
days = st.floats(min_value=1e-3, max_value=1e7, allow_nan=False)
whole = st.integers(min_value=0, max_value=10**9)


def test_matches_every_producing_row_of_the_data():
    df = pd.read_csv(SCRIPTS / "all-years-states.csv")
    oil = df[df.oil_wells_dayson > 0]
    gas = df[df.gas_wells_dayson > 0]
    from_oil = rate_class(oil.oil_prod_BBL, oil.ADgas_prod_MCF, oil.oil_wells_dayson)
    from_gas = rate_class(gas.conden_prod_BBL, gas.NAgas_prod_MCF, gas.gas_wells_dayson)
    assert (from_oil == oil.rate_class).all()
    assert (from_gas == gas.rate_class).all()
    assert len(oil) + len(gas) > 0


@given(production, production, days)
def test_class_is_the_bracket_its_rate_falls_in(liquids, gas, d):
    k = int(rate_class(liquids, gas, d))
    rate = float(boe_per_well_day(liquids, gas, d))
    assert 1 <= k <= 22
    assert rate <= (UPPER_BOUNDS[k - 1] if k <= 21 else np.inf)
    assert rate > (UPPER_BOUNDS[k - 2] if k >= 2 else -np.inf)


@given(production, production, production, days)
def test_more_production_never_lowers_the_class(liquids, gas, extra, d):
    assert rate_class(liquids + extra, gas, d) >= rate_class(liquids, gas, d)
    assert rate_class(liquids, gas + extra, d) >= rate_class(liquids, gas, d)


@given(whole, st.integers(min_value=1, max_value=10**7))
def test_six_mcf_of_gas_counts_as_one_barrel(barrels, d):
    assert rate_class(barrels, 0, d) == rate_class(0, 6 * barrels, d)


@pytest.mark.parametrize("bad_days", [0, -1, float("nan"), float("inf")])
def test_rejects_days_that_are_not_positive(bad_days):
    with pytest.raises(ValueError):
        rate_class(10, 10, bad_days)
