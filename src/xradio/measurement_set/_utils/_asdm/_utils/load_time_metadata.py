"""Nominal partition times from the ASDM Main table.

This is the fast path for ``time_source="metadata"``: it avoids opening the
BDFs and reconstructs one integration grid per Main row from the row midpoint,
interval and number of integrations.
"""

import numpy as np
import pandas as pd

from xradio._utils.logging import xradio_logger
from xradio.measurement_set._utils._asdm._utils.metadata_tables import (
    exp_asdm_table_to_df,
)
from xradio.measurement_set._utils._asdm._utils.time import convert_time_asdm_to_unix

_MAIN_ATTRS = [
    "time",
    "interval",
    "numIntegration",
    "scanNumber",
    "subscanNumber",
    "configDescriptionId",
    "fieldId",
    "execBlockId",
    "BDFPath",
]

_PARTITION_KEYS = [
    "scanNumber",
    "subscanNumber",
    "configDescriptionId",
    "fieldId",
    "execBlockId",
]


def _to_seconds(value) -> float:
    """Convert an ASDM time/interval cell (nanoseconds) to seconds."""
    if hasattr(value, "get"):
        value = value.get()
    elif hasattr(value, "value"):
        value = value.value
    return float(value) / 1e9


def load_times_from_partition_metadata(
    asdm,
    partition_descr: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Nominal times, durations and BDF time ranges of a partition.

    The Main table gives the midpoint and duration of each scheduled period,
    plus the number of integrations. Each integration is assumed to be
    uniformly spaced inside that period.

    Returns the same tuple as the BDF-based loader:
    ``(time_centers, durations, actual_times, actual_durations,
    time_indices_by_bdf)``.
    """
    main_df = exp_asdm_table_to_df(asdm, "Main", _MAIN_ATTRS)

    selected = pd.Series(True, index=main_df.index)
    for key in _PARTITION_KEYS:
        if key in partition_descr and key in main_df.columns:
            selected &= main_df[key].isin(np.atleast_1d(partition_descr[key]))
    main_df = main_df.loc[selected].copy()
    main_df["_time_seconds"] = main_df["time"].apply(_to_seconds)
    main_df = main_df.sort_values("_time_seconds")

    if main_df.empty:
        raise RuntimeError("No Main rows found for this partition")

    centers = []
    durations = []
    time_indices_by_bdf = {"bdf_names": [], "bdf_start": []}
    time_index = 0
    for _, row in main_df.iterrows():
        num_integrations = int(row["numIntegration"])
        interval = _to_seconds(row["interval"])
        midpoint = row["_time_seconds"]
        delta = interval / num_integrations
        start = midpoint - interval / 2
        integration_centers = start + delta / 2 + np.arange(num_integrations) * delta

        centers.append(integration_centers)
        durations.append(np.full(num_integrations, delta, dtype="float64"))
        time_indices_by_bdf["bdf_names"].append(str(row["BDFPath"]))
        time_indices_by_bdf["bdf_start"].append(time_index)
        time_index += num_integrations

    time_indices_by_bdf["bdf_start"].append(time_index)

    time_centers = convert_time_asdm_to_unix(np.concatenate(centers))
    durations = np.concatenate(durations)
    xradio_logger().debug(
        f"Reconstructed {len(time_centers)} nominal times from Main metadata"
    )
    return time_centers, durations, time_centers, durations, time_indices_by_bdf
