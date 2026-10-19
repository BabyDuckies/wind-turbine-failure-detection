"""Deterministic sequence exclusions for the approved chronological holdouts."""
import pandas as pd

TIMING_SENSITIVE_FEATURES = [
    "prior_fault_count", "hours_since_last_maintenance", "component_age_days",
    "operating_hours_total", "cumulative_energy_MWh", "load_cycles",
]


def positive_runs(source, target="failure", cadence_minutes=10):
    """Return source rows with proxy run IDs; missing intervals break sequences."""
    rows = source.sort_values(["turbine_id", "timestamp"]).copy()
    continues = (rows["turbine_id"].eq(rows["turbine_id"].shift())
                 & rows[target].eq(rows[target].shift())
                 & rows["timestamp"].diff().eq(pd.Timedelta(minutes=cadence_minutes)))
    rows["proxy_run_id"] = (~continues).cumsum().astype(int)
    return rows.loc[rows[target].eq(1)].copy()


def exclude_crossing_runs(source, validation_start, test_start):
    """Exclude entire positive runs touching multiple fixed chronological partitions.

    Labels are used for split hygiene, never model selection. These contiguous
    runs are proxies, not independently documented fault-event identifiers.
    """
    positives = positive_runs(source)
    positives["original_partition"] = "test"
    positives.loc[positives["timestamp"] < test_start, "original_partition"] = "validation"
    positives.loc[positives["timestamp"] < validation_start, "original_partition"] = "train"
    counts = positives.groupby("proxy_run_id")["original_partition"].nunique()
    crossing_ids = counts.index[counts > 1]
    excluded = positives.loc[positives["proxy_run_id"].isin(crossing_ids)].copy()
    excluded["exclusion_reason"] = "Complete positive sequence crossing a fixed split boundary"
    retained = source.loc[~source["source_row_id"].isin(excluded["source_row_id"])].copy()
    return retained, excluded
