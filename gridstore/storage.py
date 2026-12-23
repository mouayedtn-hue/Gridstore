"""Storage technologies and their physical/economic parameters.

All preset numbers are ROUGH, ILLUSTRATIVE literature-style values, not vendor data.
Every one can be changed in the GUI. Replace them with sourced values before drawing conclusions about real plants.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Storage:
    name: str
    power_mw: float                  # max charge and discharge power (grid side)
    duration_h: float                # hours at full power -> energy = power * duration
    round_trip_eff: float            # 0..1, share of energy you get back
    self_discharge_per_day: float    # fraction of stored energy lost per day
    degradation_eur_per_mwh: float   # wear cost per MWh moved (charge + discharge)
    soc_min: float = 0.0
    soc_max: float = 1.0
    soc_start: float = 0.5
    description: str = ""
    max_cycles_per_day: float | None = None   # warranty-style limit on discharged energy / capacity

    def __post_init__(self):
        if self.power_mw <= 0 or self.duration_h <= 0:
            raise ValueError("power and duration must be positive")
        if not 0 < self.round_trip_eff <= 1:
            raise ValueError("round_trip_eff must be in (0, 1]")
        if not 0 <= self.self_discharge_per_day < 1:
            raise ValueError("self_discharge_per_day must be in [0, 1)")
        if not 0 <= self.soc_min < self.soc_max <= 1:
            raise ValueError("need 0 <= soc_min < soc_max <= 1")
        if self.max_cycles_per_day is not None and self.max_cycles_per_day <= 0:
            raise ValueError("max_cycles_per_day must be positive or None")
        if not self.soc_min <= self.soc_start <= self.soc_max:
            raise ValueError("soc_start must lie between soc_min and soc_max")

    @property
    def energy_mwh(self) -> float:
        return self.power_mw * self.duration_h

    @property
    def eff_charge(self) -> float:      # losses split evenly between charging and discharging
        return math.sqrt(self.round_trip_eff)

    @property
    def eff_discharge(self) -> float:
        return math.sqrt(self.round_trip_eff)

    @property
    def self_discharge_per_h(self) -> float:
        return 1 - (1 - self.self_discharge_per_day) ** (1 / 24)


def _p(name, dur, rte, sd, deg, desc, soc_min=0.0) -> Storage:
    return Storage(name, 1.0, dur, rte, sd, deg, soc_min=soc_min, description=desc)


PRESETS: dict[str, Storage] = {s.name: s for s in [
    _p("Lithium-ion battery", 2, 0.88, 0.0005, 4.0,
       "Fast, efficient, wears with cycling. Typical for grid batteries.", soc_min=0.05),
    _p("Vanadium flow battery", 4, 0.72, 0.001, 1.5,
       "Lower efficiency but long life; power and energy scale separately.", soc_min=0.05),
    _p("Pumped hydro", 8, 0.78, 0.0, 1.0,
       "Mature and huge; needs special geography."),
    _p("Compressed air (adiabatic)", 8, 0.60, 0.005, 1.5,
       "Air stored in caverns; heat is recovered."),
    _p("Hydrogen (power-to-power)", 48, 0.35, 0.002, 3.0,
       "Electrolyser + tank + fuel cell. Very long duration, big losses.", soc_min=0.05),
    _p("Thermal storage (power-to-power)", 12, 0.45, 0.03, 1.0,
       "Hot-material storage reconverted to electricity; heat leaks over time."),
]}
