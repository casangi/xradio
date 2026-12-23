import numpy as np
import pytest
import xarray as xr

from xradio.measurement_set._utils._msv2.create_antenna_xds import (
    create_antenna_xds,
    create_gain_curve_xds,
)
from xradio.measurement_set.schema import AntennaXds, GainCurveXds
from xradio.schema.check import check_dataset


def test_create_antenna_xds_empty(ms_empty_required):
    with pytest.raises(KeyError, match="No variable named"):
        _antenna_xds = create_antenna_xds(
            ms_empty_required.fname,
            0,
            np.arange(0, 11),
            list(range(0, 2)),
            "ALMA",
            xr.DataArray(),
        )


def test_create_antenna_xds_minimal_wrong_antenna_ids(ms_minimal_required):
    with pytest.raises(ValueError, match="conflicting sizes for dimension"):
        _antenna_xds = create_antenna_xds(
            ms_minimal_required.fname,
            0,
            np.arange(0, 10),
            [],  # np.arange(0, 2),
            "ALMA",
            xr.DataArray(),
        )


def test_create_antenna_xds_minimal_wrong_feed_ids(ms_minimal_required):
    with pytest.raises(RuntimeError, match="FEED_ID"):
        _antenna_xds = create_antenna_xds(
            ms_minimal_required.fname,
            0,
            np.arange(0, 5),
            np.arange(0, 0),
            "ALMA",
            xr.DataArray(),
        )


def test_create_antenna_xds_minimal(ms_minimal_required):
    antenna_xds = create_antenna_xds(
        ms_minimal_required.fname,
        0,
        np.arange(0, 5),
        np.arange(0, 2),
        "ALMA",
        xr.DataArray(),
    )

    check_dataset(antenna_xds, AntennaXds)
    assert len(antenna_xds.coords["antenna_name"]) == len(
        ms_minimal_required.descr["ANTENNA"]
    )


def test_create_antenna_xds_minimal_other_telescope(ms_minimal_required):
    antenna_xds = create_antenna_xds(
        ms_minimal_required.fname,
        0,
        np.arange(0, 5),
        np.arange(0, 2),
        "test_telescope",
        xr.DataArray(),
    )

    check_dataset(antenna_xds, AntennaXds)
    assert len(antenna_xds.coords["antenna_name"]) == len(
        ms_minimal_required.descr["ANTENNA"]
    )


def test_create_antenna_xds_misbehaved(ms_minimal_misbehaved):
    antenna_xds = create_antenna_xds(
        ms_minimal_misbehaved.fname,
        0,
        np.arange(0, 5),
        np.arange(0, 2),
        "ALMA",
        partition_polarization=xr.DataArray(["XX", "YY"]),
    )

    check_dataset(antenna_xds, AntennaXds)
    assert len(antenna_xds.coords["antenna_name"]) == len(
        ms_minimal_misbehaved.descr["ANTENNA"]
    )


def test_create_antenna_xds_without_opt(ms_minimal_without_opt):
    antenna_xds = create_antenna_xds(
        ms_minimal_without_opt.fname,
        0,
        np.arange(0, 5),
        np.arange(0, 2),
        "ALMA",
        partition_polarization=xr.DataArray(["XX", "YY"]),
    )

    check_dataset(antenna_xds, AntennaXds)
    assert len(antenna_xds.coords["antenna_name"]) == len(
        ms_minimal_without_opt.descr["ANTENNA"]
    )


@pytest.mark.parametrize(
    "pol_types, dtype",
    [
        (np.array([["X", "Y"], ["X", "Y"]]), "<U1"),
        (np.array([["R", "L"], ["R", "L"]], dtype=object), "<U1"),
        (np.full((2, 2), np.nan), "<U32"),  # an empty POLARIZATION_TYPE column
    ],
)
def test_extract_feed_info_polarization_types(monkeypatch, pol_types, dtype):
    """
    The polarization types of the FEED rows are kept when they are strings
    and cast to str otherwise.
    """
    from xradio.measurement_set._utils._msv2 import create_antenna_xds as module

    n_ant = len(pol_types)

    def load_feed(in_file, table_name, **kwargs):
        dims = ("SPECTRAL_WINDOW_ID", "ANTENNA_ID")
        return xr.Dataset(
            {
                "RECEPTOR_ANGLE": ((*dims, "receptor"), np.zeros((1, n_ant, 2))),
                "NUM_RECEPTORS": (dims, np.full((1, n_ant), 2.0)),
                "POLARIZATION_TYPE": ((*dims, "receptor"), pol_types[None]),
                "TIME": (dims, np.zeros((1, n_ant))),
            },
            coords={"ANTENNA_ID": np.arange(n_ant), "SPECTRAL_WINDOW_ID": [-1]},
            attrs={"other": {"msv2": {"ctds_attrs": {"column_descriptions": {}}}}},
        )

    monkeypatch.setattr(module, "load_generic_table", load_feed)
    _, coords = module.extract_feed_info("x.ms", np.arange(n_ant), [0], 0)

    pol_type = coords["polarization_type"]
    assert pol_type.dims == ("antenna_name", "receptor_label")
    assert pol_type.dtype == dtype
    np.testing.assert_array_equal(pol_type.values, pol_types.astype(str))


def test_extract_feed_info_antenna_without_feed_row(monkeypatch):
    """
    An antenna id without a FEED row raises the KeyError of the sel of the
    antenna ids, as before, also when the check of the row count misses it
    (here a FEED with as many rows as antenna ids; with python -O, any FEED).
    """
    from xradio.measurement_set._utils._msv2 import create_antenna_xds as module

    def load_feed(in_file, table_name, **kwargs):
        dims = ("SPECTRAL_WINDOW_ID", "ANTENNA_ID")
        return xr.Dataset(
            {
                "RECEPTOR_ANGLE": ((*dims, "receptor"), np.zeros((1, 3, 2))),
                "NUM_RECEPTORS": (dims, np.full((1, 3), 2.0)),
                "POLARIZATION_TYPE": ((*dims, "receptor"), np.full((1, 3, 2), "X")),
                "TIME": (dims, np.zeros((1, 3))),
            },
            coords={"ANTENNA_ID": [0, 1, 5], "SPECTRAL_WINDOW_ID": [-1]},
            attrs={"other": {"msv2": {"ctds_attrs": {"column_descriptions": {}}}}},
        )

    monkeypatch.setattr(module, "load_generic_table", load_feed)
    with pytest.raises(KeyError, match="not all values found in index 'ANTENNA_ID'"):
        module.extract_feed_info("x.ms", np.arange(3), [0], 0)


def test_create_gain_curve_xds_minimal(ms_minimal_required):
    # The generated GAIN_CURVE has one row per antenna, all at the same (valid)
    # epoch. TIME used to be written as 1e12 into an int32 column, which
    # overflowed and gave platform/compiler-dependent, even per-row different,
    # values (osx-arm64 casacore 3.8.2).
    antenna_xds = create_antenna_xds(
        ms_minimal_required.fname,
        0,
        np.arange(0, 5),
        np.arange(0, 2),
        "ALMA",
        xr.DataArray(),
    )
    gain_curve_xds = create_gain_curve_xds(ms_minimal_required.fname, 0, antenna_xds)

    # The synthetic table has no units for the interval and the sensitivity
    issues = check_dataset(gain_curve_xds, GainCurveXds)
    assert {issue.path_str() for issue in issues} == {
        f"data_vars['{name}'].attrs['{attr}']"
        for name in ("GAIN_CURVE_INTERVAL", "GAIN_CURVE_SENSITIVITY")
        for attr in ("type", "units")
    }
    np.testing.assert_array_equal(gain_curve_xds.coords["poly_term"], [0, 1])
    assert gain_curve_xds.attrs["measured_date"].startswith("2025-05-01T01:01")
