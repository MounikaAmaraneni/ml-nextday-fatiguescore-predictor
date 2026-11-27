"""Pure functions behind the Predict page (no Streamlit, no HTTP), so they can be unit-tested."""

LOW_BELOW = 4.0
HIGH_FROM = 7.0


def band(score: float) -> str:
    """Fatigue level for a 1-10 score: Low below 4, Moderate below 7, otherwise High."""
    if score < LOW_BELOW:
        return "Low"
    if score < HIGH_FROM:
        return "Moderate"
    return "High"


def tips(inputs: dict[str, float]) -> list[str]:
    """Plain advice for the habits that push fatigue up in this data."""
    out = []
    sleep = inputs["total_sleep_hours"]
    if sleep < 7:
        out.append(
            f"You slept {sleep:g} h. Aim for 7 to 9 hours tonight: sleep duration is the "
            "strongest predictor in this model."
        )
    if inputs["sleep_latency_min"] > 30:
        out.append(
            "It took you a while to fall asleep. A steady wind-down routine and a dark, cool "
            "room can help."
        )
    if inputs["bedtime_phone_minutes"] > 60:
        out.append("Cut phone use in the last 30 to 60 minutes before bed.")
    if inputs["screen_brightness_pct"] > 70 and inputs["bedtime_phone_minutes"] > 15:
        out.append("If you use your phone at night, lower the brightness or use night mode.")
    if inputs["caffeine_post_5pm_mg"] > 100:
        out.append("Keep evening caffeine low. Try decaf after mid-afternoon.")
    if inputs["physical_activity_min"] < 30:
        out.append("Add some daytime physical activity, around 30 minutes.")
    return out or ["Your habits look healthy. Keep your sleep schedule consistent."]


def what_if_scenarios(inputs: dict[str, float]) -> dict[str, dict[str, float]]:
    """One change per habit that is not yet at the recommended level, plus all of them together."""
    scenarios = {}
    if inputs["total_sleep_hours"] < 8:
        scenarios["Sleep 8 hours"] = {"total_sleep_hours": 8.0}
    if inputs["bedtime_phone_minutes"] > 30:
        scenarios["Phone 30 min or less before bed"] = {"bedtime_phone_minutes": 30.0}
    if inputs["caffeine_post_5pm_mg"] > 0:
        scenarios["No caffeine after 5 pm"] = {"caffeine_post_5pm_mg": 0.0}
    if inputs["sleep_latency_min"] > 15:
        scenarios["Fall asleep within 15 min"] = {"sleep_latency_min": 15.0}
    if len(scenarios) > 1:
        scenarios["All of the above"] = {
            k: v for change in scenarios.values() for k, v in change.items()
        }
    return scenarios


def build_records(
    inputs: dict[str, float], medians: dict[str, float]
) -> tuple[list[dict[str, float]], list[str], list[str]]:
    """Records to score besides the user's own: one per what-if scenario, one per input.

    Each "driver" record is the user's inputs with a single input swapped for the training
    median. Returns (records, scenario names, driver feature names), in matching order.
    """
    scenarios = what_if_scenarios(inputs)
    drivers = list(medians)
    records = [{**inputs, **change} for change in scenarios.values()]
    records += [{**inputs, feature: medians[feature]} for feature in drivers]
    return records, list(scenarios), drivers


def read_scores(
    base: float, scores: list[float], scenario_names: list[str], drivers: list[str]
) -> tuple[dict[str, float], dict[str, float]]:
    """Split the scores for `build_records` into (what-if scores, driver effects).

    A driver effect is the user's score minus the score with that input at the training
    median: positive means this input raises predicted fatigue compared with a typical person.
    """
    what_if = dict(zip(scenario_names, scores[: len(scenario_names)], strict=True))
    swapped = scores[len(scenario_names) :]
    return what_if, {f: base - s for f, s in zip(drivers, swapped, strict=True)}


def out_of_range(inputs: dict[str, float], stats: dict[str, dict[str, float]]) -> list[str]:
    """Inputs outside the min/max seen in training (the model has never seen such values)."""
    return [
        f for f, v in inputs.items() if f in stats and not stats[f]["min"] <= v <= stats[f]["max"]
    ]
