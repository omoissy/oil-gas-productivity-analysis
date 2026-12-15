"""EIA rate class of a group of wells, worked out from its production.

EIA puts each well in one of 22 rate classes by how much it produces per
day it was on production, in barrels of oil equivalent (BOE), counting
6 thousand cubic feet (MCF) of gas as one barrel. For oil wells that is
oil plus associated gas; for gas wells it is condensate plus
non-associated gas. Every row of all-years-states.csv that has any
production days matches this rule, so rate class is a function of the
production columns, not something a model needs to learn from them.
"""

import numpy as np

MCF_PER_BOE = 6

# Upper bound of rate classes 1 to 21 in BOE per well per day. A value
# equal to a bound belongs to the lower class; anything above the last
# bound is class 22.
UPPER_BOUNDS = (1, 2, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 100, 200, 400, 800, 1600, 3200, 6400, 12800)


def boe_per_well_day(liquids_bbl, gas_mcf, well_days):
    """Barrels of oil equivalent per well per production day."""
    liquids_bbl, gas_mcf, well_days = (np.asarray(v, dtype=float) for v in (liquids_bbl, gas_mcf, well_days))
    if np.any(well_days <= 0) or np.any(~np.isfinite(well_days)):
        raise ValueError("well_days must be finite and greater than 0")
    if np.any(liquids_bbl < 0) or np.any(gas_mcf < 0):
        raise ValueError("production cannot be negative")
    return (liquids_bbl + gas_mcf / MCF_PER_BOE) / well_days


def rate_class(liquids_bbl, gas_mcf, well_days):
    """EIA rate class, 1 to 22, for production over a number of well-days."""
    return np.searchsorted(UPPER_BOUNDS, boe_per_well_day(liquids_bbl, gas_mcf, well_days), side="left") + 1
