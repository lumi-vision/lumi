"""Fit a one-split policy using the measured cost of both verification routes."""
from math import isfinite

FEATURES = ("coverage", "temporal_change", "red_change")


def recommend(model, features):
    feature = model["feature"]
    if feature is None:
        return model["left"]
    value = features[feature]
    if not isfinite(value):
        return "region_first"
    return model["left"] if value <= model["threshold"] else model["right"]


def outcome(row, route):
    if route == "full_only":
        return row["full_pass"], row["full_seconds"]
    elapsed = row["region_seconds"]
    if row["region_pass"]:
        elapsed += row["full_seconds"]
    return row["region_pass"] and row["full_pass"], elapsed


def fit(rows):
    if not rows:
        raise ValueError("No measured examples")
    def best_action(part):
        baseline = sum(outcome(r, "region_first")[1] for r in part)
        direct = sum(r["full_seconds"] for r in part)
        if any(r["full_pass"] and not r["region_pass"] for r in part):
            return "region_first", baseline
        return ("full_only", direct) if direct < baseline else ("region_first", baseline)

    action, best = best_action(rows)
    model = dict(feature=None, threshold=None, left=action, right=action)
    for feature in FEATURES:
        values = sorted({r[feature] for r in rows})
        for a, b in zip(values, values[1:]):
            threshold = (a + b) / 2
            parts = ([r for r in rows if r[feature] <= threshold],
                     [r for r in rows if r[feature] > threshold])
            if min(len({r["source"] for r in part}) for part in parts) < 2:
                continue
            (left, cost_l), (right, cost_r) = map(best_action, parts)
            if left != right and cost_l + cost_r < best:
                best = cost_l + cost_r
                model = dict(feature=feature, threshold=threshold, left=left, right=right)
    return model


def evaluate(rows, model):
    baseline = planned = always_full = 0.0
    discrepancies = skipped = full_checks = 0
    for row in rows:
        expected, seconds = outcome(row, "region_first")
        route = recommend(model, row)
        result, cost = outcome(row, route)
        baseline += seconds
        planned += cost + row["feature_seconds"]
        always_full += row["full_seconds"]
        skipped += route == "full_only"
        full_checks += route == "full_only" or row["region_pass"]
        discrepancies += expected != result
    return dict(candidates=len(rows), omitted_region_checks=skipped, full_checks=full_checks,
                different_decisions=discrepancies, baseline_seconds=baseline,
                planned_seconds=planned, always_full_seconds=always_full)
