import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def main_table_df():
    return pd.DataFrame(
        {
            "time": [200e9, 100e9, 300e9],
            "interval": [20e9, 10e9, 10e9],
            "numIntegration": [4, 2, 1],
            "scanNumber": [1, 1, 2],
            "subscanNumber": [1, 1, 1],
            "configDescriptionId": ["ConfigDescription_0"] * 3,
            "fieldId": ["Field_0"] * 3,
            "dataDescriptionId": ["DataDescription_0"] * 3,
            "execBlockId": ["ExecBlock_0"] * 3,
            "BDFPath": ["bdf_2", "bdf_1", "bdf_other_scan"],
        }
    )


def test_load_times_from_partition_metadata(main_table_df, monkeypatch):
    from xradio.measurement_set._utils._asdm._utils import load_time_metadata

    monkeypatch.setattr(
        load_time_metadata,
        "exp_asdm_table_to_df",
        lambda asdm, table, attrs: main_table_df,
    )

    centers, durations, actual_times, actual_durations, indices = (
        load_time_metadata.load_times_from_partition_metadata(
            object(), {"scanNumber": [1]}
        )
    )

    # Rows are sorted by time: 100 s (2 integrations) then 200 s (4).
    expected_centers = (
        np.array([97.5, 102.5, 192.5, 197.5, 202.5, 207.5]) - 3_506_716_800
    )
    np.testing.assert_allclose(centers, expected_centers)
    np.testing.assert_allclose(durations, [5.0] * 6)
    np.testing.assert_allclose(actual_times, centers)
    np.testing.assert_allclose(actual_durations, durations)
    assert indices == {"bdf_names": ["bdf_1", "bdf_2"], "bdf_start": [0, 2, 6]}


def test_load_times_from_partition_metadata_empty(main_table_df, monkeypatch):
    from xradio.measurement_set._utils._asdm._utils import load_time_metadata

    monkeypatch.setattr(
        load_time_metadata,
        "exp_asdm_table_to_df",
        lambda asdm, table, attrs: main_table_df,
    )

    with pytest.raises(RuntimeError, match="No Main rows"):
        load_time_metadata.load_times_from_partition_metadata(
            object(), {"scanNumber": [99]}
        )
