"""Small helpers shared by several test files."""
from gridstore.storage import Storage


def lossless(**changes) -> Storage:
    """A 1 MW / 1 MWh storage without any losses or costs. Pass keyword arguments to change a value."""
    values = dict(name="t", power_mw=1, duration_h=1, round_trip_eff=1.0, self_discharge_per_day=0.0,
                  degradation_eur_per_mwh=0.0, soc_start=0.0)
    return Storage(**{**values, **changes})
