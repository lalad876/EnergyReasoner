"""Forecasting and forecast-to-policy utilities."""

__all__ = [
    "DEFAULT_ACTION_LEVELS",
    "DEFAULT_BLOCK_HOURS",
    "DEFAULT_HORIZON_HOURS",
    "ForecastProvider",
    "ForecastThresholdPolicy",
    "ForecastV0",
    "ForecastWindow",
    "PolicyObservation",
    "QuantileForecast",
    "RollingBlock",
    "RollingResult",
    "SeasonalNaiveForecaster",
    "available_origins",
    "build_policy_observation",
    "evaluate_forecast_v0",
    "fit_forecast_v0",
    "run_rolling_policy",
]

_POLICY_EXPORTS = {
    "DEFAULT_ACTION_LEVELS",
    "DEFAULT_BLOCK_HOURS",
    "DEFAULT_HORIZON_HOURS",
    "ForecastProvider",
    "ForecastThresholdPolicy",
    "ForecastWindow",
    "PolicyObservation",
    "RollingBlock",
    "RollingResult",
    "SeasonalNaiveForecaster",
    "build_policy_observation",
    "run_rolling_policy",
}

_FORECAST_V0_EXPORTS = {
    "ForecastV0",
    "QuantileForecast",
    "available_origins",
    "evaluate_forecast_v0",
    "fit_forecast_v0",
}


def __getattr__(name: str):
    """Load modules lazily so ``python -m ...`` does not import them twice."""
    if name in _POLICY_EXPORTS:
        from . import policy_interface

        return getattr(policy_interface, name)
    if name in _FORECAST_V0_EXPORTS:
        from . import forecast_v0

        return getattr(forecast_v0, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
