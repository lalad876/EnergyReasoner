"""EnergyReasoner microgrid environment."""

from .baselines import RuleController, run_rule_baseline
from .battery import BatteryModel, BatteryState, BatteryStepInfo
from .config import BatteryConfig, RewardConfig, ScenarioConfig
from .microgrid import EpisodeResult, MicrogridEnv, ScenarioArrays, StepResult

__all__ = [
    "BatteryConfig",
    "BatteryModel",
    "BatteryState",
    "BatteryStepInfo",
    "DPBaselineResult",
    "DPSolution",
    "EpisodeResult",
    "MicrogridEnv",
    "RewardConfig",
    "RuleController",
    "ScenarioArrays",
    "ScenarioConfig",
    "StepResult",
    "TouPeriod",
    "TouTariff",
    "apply_tou_tariff",
    "run_dp_baseline",
    "run_rule_baseline",
    "slice_by_time",
    "solve_dp",
]

_DP_EXPORTS = {
    "DPBaselineResult",
    "DPSolution",
    "run_dp_baseline",
    "slice_by_time",
    "solve_dp",
}
_TARIFF_EXPORTS = {"TouPeriod", "TouTariff", "apply_tou_tariff"}


def __getattr__(name: str):
    """Load DP/tariff helpers lazily to keep ``python -m environment.dp`` clean."""
    if name in _DP_EXPORTS:
        from . import dp

        return getattr(dp, name)
    if name in _TARIFF_EXPORTS:
        from . import tariffs

        return getattr(tariffs, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
