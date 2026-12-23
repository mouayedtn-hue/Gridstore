"""The result of one planning day."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SIMULTANEOUS_TOLERANCE_MW = 1e-7


@dataclass(frozen=True)
class DispatchPlan:
    """One value per hour: charge power, discharge power and the charge level at the end of the hour."""
    charge_mw: np.ndarray
    discharge_mw: np.ndarray
    soc_mwh: np.ndarray

    @property
    def charges_and_discharges_together(self) -> bool:
        """True if the plan charges and discharges in the same hour, which a real store cannot do."""
        both = (self.charge_mw > SIMULTANEOUS_TOLERANCE_MW) & (self.discharge_mw > SIMULTANEOUS_TOLERANCE_MW)
        return bool(both.any())
