"""Audit persisted preprocessing artifacts without fitting a model or changing data."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from .split_integrity import TIMING_SENSITIVE_FEATURES, exclude_crossing_runs, positive_runs


def audit_leakage(root):
    """Return reproducible technical checks and explicitly unresolved provenance risks."""
    root = Path(root)
    folder = root / "data" / "processed"
    record = json.loads((folder / "preprocessing_metadata.json").read_text(encoding="utf-8"))
    source = pd.read_csv(root / record["source"])
    source.insert(0, "source_row_id", np.arange(len(source)))
    source["timestamp"] = pd.to_datetime(source["timestamp"], format="%m/%d/%Y %H:%M")
    original = source.set_index("source_row_id", drop=False)
    parts = {name: pd.read_csv(folder / f"{name}.csv", parse_dates=["timestamp"])
             for name in ("train", "validation", "test")}
    features = record["model_feature_columns"]
    medians = record["training_medians"]
    target = record["target"]
    results = []

    def check(name, passed, detail):
        results.append({"check": name, "status": "PASS" if passed else "FAIL", "detail": detail})

    check("Original source hash", hashlib.sha256((root / record["source"]).read_bytes()).hexdigest()
          == record["source_sha256"], "Original CSV matches recorded SHA-256.")
    forbidden = {target, "source_row_id", "timestamp", "turbine_id", *record["dropped_predictors"]}
    check("Explicit model input allowlist", not forbidden.intersection(features)
          and len(features) == len(set(features)), "Target, IDs, timestamp, and generator speed are excluded.")
    ids = pd.concat([p["source_row_id"] for p in parts.values()], ignore_index=True)
    retained, expected_exclusions = exclude_crossing_runs(
        source, pd.Timestamp(record["validation_start_inclusive"]), pd.Timestamp(record["test_start_inclusive"]))
    exclusions = pd.read_csv(folder / "excluded_boundary_sequences.csv", parse_dates=["timestamp"])
    check("Every source row accounted for", ids.is_unique
          and set(ids) == set(retained["source_row_id"])
          and exclusions["source_row_id"].is_unique
          and set(exclusions["source_row_id"]) == set(expected_exclusions["source_row_id"])
          and not set(ids).intersection(exclusions["source_row_id"])
          and len(ids) + len(exclusions) == len(source),
          "Every source row appears in one retained partition or the independently reproduced exclusion manifest.")
    excluded_source = original.loc[exclusions["source_row_id"]].reset_index(drop=True)
    check("Excluded rows preserve source labels and timestamps",
          exclusions[target].equals(excluded_source[target])
          and exclusions["timestamp"].equals(excluded_source["timestamp"])
          and exclusions["turbine_id"].equals(excluded_source["turbine_id"]),
          "Excluded observations remain traceable; only complete crossing positive runs are excluded.")
    check("Timing-sensitive fields excluded", not set(TIMING_SENSITIVE_FEATURES).intersection(features)
          and all(not set(TIMING_SENSITIVE_FEATURES).intersection(p.columns) for p in parts.values()),
          "All six unverified history/counter features are absent from both model inputs and prepared CSVs.")
    proxy_rows = positive_runs(source).set_index("source_row_id")
    memberships = []
    for name, part in parts.items():
        positive_ids = part.loc[part[target].eq(1), "source_row_id"]
        memberships.append(pd.DataFrame({"run": proxy_rows.loc[positive_ids, "proxy_run_id"].to_numpy(),
                                         "partition": name}))
    membership = pd.concat(memberships, ignore_index=True)
    check("No retained positive proxy run spans partitions",
          bool(membership.groupby("run")["partition"].nunique().le(1).all()),
          "Checked with run IDs from the complete original source, not resegmented after exclusions.")
    for left, right in (("train", "validation"), ("validation", "test")):
        check(f"Strict chronology: {left}/{right}", parts[left]["timestamp"].max() < parts[right]["timestamp"].min(),
              "Every earlier-partition timestamp precedes every later-partition timestamp.")
    keys = pd.concat([p[["turbine_id", "timestamp"]] for p in parts.values()], ignore_index=True)
    check("No repeated turbine/time keys", not keys.duplicated().any(), "No turbine/timestamp key occurs twice.")
    actual_train = original.loc[parts["train"]["source_row_id"]]
    median_ok = all(np.isclose(actual_train[c].median(), value, rtol=0, atol=1e-12)
                    for c, value in medians.items())
    check("Imputation values reproduce training-only medians", median_ok,
          "Recomputed from source rows assigned to training, without validation/test rows.")
    expected_indicators = [c for c in medians if actual_train[c].isna().any()]
    check("Missing indicator schema learned from training", expected_indicators == record["indicator_sources"],
          "Indicator source columns match training missingness only.")

    expected_order = record["metadata_columns_not_for_model_input"] + features + [target]
    source_columns = list(medians)
    for name, part in parts.items():
        raw = original.loc[part["source_row_id"]].reset_index(drop=True)
        check(f"{name}: expected schema", part.columns.tolist() == expected_order,
              "Audit metadata and label are stored separately from the model allowlist.")
        metadata_ok = (part["timestamp"].equals(raw["timestamp"])
                       and part["turbine_id"].equals(raw["turbine_id"])
                       and part[target].equals(raw[target]))
        check(f"{name}: labels and metadata preserved", metadata_ok, "Checked against original source row IDs.")
        wanted = raw[source_columns].fillna(pd.Series(medians)).to_numpy(dtype=float)
        found = part[source_columns].to_numpy(dtype=float)
        check(f"{name}: only training-median fills", np.allclose(wanted, found, rtol=1e-12, atol=1e-12),
              "Observed readings preserved within CSV round-trip precision; missing values use fixed training medians.")
        indicators_ok = all(np.array_equal(part[f"{c}_missing"], raw[c].isna().astype(int))
                            for c in record["indicator_sources"])
        check(f"{name}: missing indicators preserved", indicators_ok, "Flags reflect pre-imputation missingness.")
        check(f"{name}: finite numeric inputs", all(pd.api.types.is_numeric_dtype(part[c]) for c in features)
              and np.isfinite(part[features].to_numpy()).all(), "No missing, infinite, or text model inputs.")

    # Exact predictor-vector overlap is a diagnostic, not proof of event independence.
    fingerprints = {name: set(pd.util.hash_pandas_object(part[features], index=False).tolist())
                    for name, part in parts.items()}
    overlaps = []
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        count = len(fingerprints[left] & fingerprints[right])
        overlaps.append({"partitions": f"{left}/{right}", "shared_feature_fingerprints": count})
        check(f"No exact predictor-vector overlap: {left}/{right}", count == 0,
              f"{count} shared full predictor fingerprints. Near-duplicates are not ruled out.")

    continuations = []
    for left_name, right_name in (("train", "validation"), ("validation", "test")):
        left = parts[left_name].sort_values("timestamp").groupby("turbine_id").tail(1).set_index("turbine_id")
        right = parts[right_name].sort_values("timestamp").groupby("turbine_id").head(1).set_index("turbine_id")
        for turbine in left.index.intersection(right.index):
            a, b = left.loc[turbine], right.loc[turbine]
            if a[target] == b[target] == 1 and b["timestamp"] - a["timestamp"] == pd.Timedelta(minutes=10):
                continuations.append({"boundary": f"{left_name}/{right_name}", "turbine_id": turbine,
                                      "before": a["timestamp"].isoformat(), "after": b["timestamp"].isoformat()})
    check("No adjacent boundary continuation", not continuations,
          "No retained positive readings continue directly across either chronological boundary.")
    quarantine = [c for c in ("prior_fault_count", "hours_since_last_maintenance", "component_age_days",
                              "operating_hours_total", "cumulative_energy_MWh", "load_cycles") if c in features]
    issues = [
        {"risk": "Label provenance", "status": "UNRESOLVED",
         "detail": "Class meaning, label assignment time, and label-generation formula are undocumented."},
        {"risk": "Prediction-time availability", "status": "UNRESOLVED",
         "detail": "All sensor timestamps need provenance; maintenance/history counters are especially sensitive to post-fault updates."},
        {"risk": "Fault sequences across holdouts", "status": "PROXY-RUN CROSSING ADDRESSED",
         "detail": f"Complete crossing positive runs excluded ({len(exclusions)} rows); true event independence is still unverified without event IDs."},
        {"risk": "Label-informed exclusion", "status": "DISCLOSED",
         "detail": "Fixed rule uses labels only to exclude complete crossing runs. Exclusions change case mix; recall applies to the retained population. No threshold/model scores selected the rule."},
        {"risk": "Prior full-dataset exploration", "status": "DISCLOSED",
         "detail": "EDA examined the full dataset before splitting. Test is a retrospective holdout, not a never-inspected final dataset. No model or threshold has been tuned."},
    ]
    return {"technical_checks_passed": all(r["status"] == "PASS" for r in results),
            "leakage_free_certified": False, "model_readiness": "Two requested mitigations verified; label and sensor provenance remain unverified",
            "checks": results, "unresolved_risks": issues, "boundary_continuations": continuations,
            "exact_predictor_overlap": overlaps,
            "timing_sensitive_features_for_review": quarantine,
            "timing_sensitive_features_removed": TIMING_SENSITIVE_FEATURES,
            "excluded_boundary_sequence_rows": len(exclusions),
            "provisional_conservative_feature_columns": [c for c in features if c not in quarantine],
            "conservative_list_note": "Six timing-sensitive fields removed; remaining sensor timing and label provenance still require documentation.",
            "data_modified": False, "model_fitted": False}
