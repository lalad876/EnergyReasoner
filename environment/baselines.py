"""Simple rule controllers for smoke tests and early baselines.

The rule here is deliberately simple: absorb renewable surplus, discharge to
serve load when the buy price is above a threshold.  It is a sanity check for
the simulator, not the final rule baseline.  In particular, ``run_rule_baseline``
passes actual exogenous values to the controller, so it is a perfect-information
rule; a forecast-based baseline should pass forecast values to the controller
instead while the environment still uses actuals.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .battery import BatteryModel, BatteryState
from .config import ScenarioConfig
from .microgrid import EpisodeResult, MicrogridEnv, ScenarioArrays


@dataclass
class RuleController:
    """Self-consumption rule with a price threshold for discharging."""

    config: ScenarioConfig
    discharge_price_quantile: float = 0.60

    def __post_init__(self) -> None:
        if not 0.0 <= self.discharge_price_quantile <= 1.0:
            raise ValueError(
                "discharge_price_quantile must be in [0, 1], "
                f"got {self.discharge_price_quantile!r}"
            )
        self.battery = BatteryModel(self.config.battery)

    def act(
        self,
        state: BatteryState,
        pv_kw: float,
        wind_kw: float,
        load_kw: float,
        price_buy_eur_per_kwh: float,
        price_threshold_eur_per_kwh: float,
    ) -> float:
        """Return a battery power request in kW."""
        p_min, p_max = self.battery.power_bounds(state)
        net_load_kw = load_kw - pv_kw - wind_kw

        if net_load_kw < 0.0:
            # Renewable surplus: absorb it rather than export/curtail.
            return max(0.0, min(-net_load_kw, p_max))

        if net_load_kw > 0.0 and price_buy_eur_per_kwh >= price_threshold_eur_per_kwh:
            # Expensive import: discharge up to the local net load.
            return -max(0.0, min(net_load_kw, -p_min))

        return 0.0


def run_rule_baseline(
    scenario: ScenarioArrays,
    config: ScenarioConfig | None = None,
    start_idx: int = 0,
    length: int = 24,
    initial_soc: float | None = None,
    price_threshold_eur_per_kwh: float | None = None,
) -> EpisodeResult:
    """Run the perfect-information rule for ``length`` hours.

    ``price_threshold_eur_per_kwh`` should normally be computed on the training
    split.  If omitted, the median buy price of the supplied scenario is used,
    which is convenient for smoke tests but would leak information on a test
    split.
    """
    config = config or ScenarioConfig()
    env = MicrogridEnv(
        scenario,
        config,
        start_idx=start_idx,
        initial_soc=initial_soc,
    )

    if price_threshold_eur_per_kwh is None:
        valid_prices = scenario.price_buy_eur_per_kwh[scenario.valid_mask]
        price_threshold_eur_per_kwh = float(np.median(valid_prices))

    controller = RuleController(config)
    steps = []
    for _ in range(length):
        if env.done:
            break
        t = env.t
        assert env.state is not None
        action = controller.act(
            state=env.state,
            pv_kw=float(scenario.pv_kw[t]),
            wind_kw=float(scenario.wind_kw[t]),
            load_kw=float(scenario.load_kw[t]),
            price_buy_eur_per_kwh=float(
                scenario.price_buy_eur_per_kwh[t]
            ),
            price_threshold_eur_per_kwh=price_threshold_eur_per_kwh,
        )
        steps.append(env.step(action))

    return EpisodeResult.from_steps(steps, initial_soc=env.initial_soc)


__all__ = ["RuleController", "run_rule_baseline"]
