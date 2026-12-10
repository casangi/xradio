"""Component tests for the BDF loaders using real BDF files.

This is the first version of a component test for the BDF loading modules. It
loads times, visibilities/spectrum and flags from a selection of small real
BDFs that cover the main layouts, and checks partial/slice/integer selections
against full loads where the arrays are small enough.

The BDFs are external test data. A case is skipped when its file is not present
on the machine.
"""

import os

import numpy as np
import pandas as pd
import pyasdm
import pytest

# id, path, SPW, whether a full read is small enough, whether flags are absent
BDF_CASES = [
    pytest.param(
        {
            "path": "/home/fedemp/asdm_telcal_unit/uid___A002_X11b94a6_X119b/ASDMBinary/uid___A002_X11b94a6_X119c",
            "spw": 0,
            "full_read": True,
            "flags_absent": False,
        },
        id="x119c_cross_auto_1chan",
    ),
    pytest.param(
        {
            "path": "/home/fedemp/asdm_telcal_unit/uid___A002_X9bb85e_Xcb/ASDMBinary/uid___A002_X9bb85e_Xfe",
            "spw": 0,
            "full_read": True,
            "flags_absent": False,
        },
        id="x9bb85e_cross_auto_128chan",
    ),
    pytest.param(
        {
            "path": "/home/fedemp/asdm_telcal_unit/uid___A002_X11b94a6_X119b/ASDMBinary/uid___A002_X11b94a6_X119e",
            "spw": 0,
            "full_read": True,
            "flags_absent": False,
        },
        id="x119e_packed_wvr",
    ),
    pytest.param(
        {
            "path": "/home/fedemp/asdm_telcal_unit/uid___A002_Xac5575_X4086/ASDMBinary/uid___A002_Xac5575_X4089",
            "spw": 0,
            "full_read": True,
            "flags_absent": False,
        },
        id="x4089_packed_wvr_many_ant",
    ),
    pytest.param(
        {
            "path": "/home/fedemp/b/casatestdata/sdm/AutocorrASDM/ASDMBinary/uid___A002_X50e0c2_X2ea",
            "spw": 0,
            "full_read": True,
            "flags_absent": True,
        },
        id="x2ea_packed_autocorr_no_flags",
    ),
    pytest.param(
        {
            "path": "/home/fedemp/asdm_telcal_unit/uid___A002_X105b2f1_Xa2/ASDMBinary/uid___A002_X105b2f1_Xa8",
            "spw": 0,
            "full_read": False,
            "flags_absent": False,
        },
        id="x105b2f1_radiometer_bin_axis",
    ),
    pytest.param(
        {
            "path": "/home/fedemp/asdm_telcal_unit/uid___A002_X11b94a6_X119b/ASDMBinary/uid___A002_X11b94a6_X120f",
            "spw": 0,
            "full_read": True,
            "flags_absent": False,
        },
        id="x120f_auto_only_multispw",
    ),
    pytest.param(
        {
            "path": "/home/fedemp/asdm_benchmark2025/2015.1.00665.S/rawdata/uid___A002_Xae4720_X57fe/ASDMBinary/uid___A002_Xae4720_X5903",
            "spw": 0,
            "full_read": False,
            "flags_absent": False,
        },
        id="xae4720_mixed_channels_auto",
    ),
    pytest.param(
        {
            "path": "/home/fedemp/asdm_telcal_unit/uid___A002_Xdd9420_X617/ASDMBinary/uid___A002_Xdd9420_X7b0",
            "spw": 0,
            "full_read": True,
            "flags_absent": False,
        },
        id="xdd9420_3pol",
    ),
    pytest.param(
        {
            "path": "/home/fedemp/asdm_bdfs/uid___A002_Xb08ef9_X64c6",
            "spw": 4,
            "full_read": False,
            "flags_absent": False,
        },
        id="xb08ef9_multispw_per_baseband_flags",
    ),
]

PARTIAL_SLICE = (slice(0, 2), slice(0, 2), slice(0, 2), slice(0, 1))
# Flags are expanded from one value per SPW, so keep the frequency slice within
# the first channel.
FLAG_PARTIAL_SLICE = (slice(0, 2), slice(0, 2), slice(0, 1), slice(0, 1))
FULL_SLICE = (slice(None), slice(None), slice(None), slice(None))


def _require(case):
    if not os.path.exists(case["path"]):
        pytest.skip(f"BDF test data not available: {case['path']}")


def _load_vis(case, array_slice):
    from xradio.measurement_set._utils._asdm._utils._bdf.robust_load_data_flags import (
        load_visibilities_from_bdf,
    )

    return load_visibilities_from_bdf(case["path"], case["spw"], array_slice)


def _load_flags(case, array_slice):
    from xradio.measurement_set._utils._asdm._utils._bdf.robust_load_data_flags import (
        load_flags_from_bdf,
    )

    return load_flags_from_bdf(case["path"], case["spw"], array_slice)


@pytest.mark.parametrize("case", BDF_CASES)
def test_bdf_times(case):
    _require(case)
    from xradio.measurement_set._utils._asdm._utils._bdf.load_time import (
        load_times_from_partition_bdfs,
    )

    centers, durations, actual_times, actual_durations, time_indices = (
        load_times_from_partition_bdfs([case["path"]], pd.DataFrame())
    )

    assert len(centers) > 0
    assert np.isfinite(centers).all()
    assert (durations > 0).all()
    assert len(actual_times) == len(centers)
    assert len(actual_durations) == len(centers)
    assert time_indices["bdf_start"] == [0, len(centers)]

    reader = pyasdm.bdf.BDFReader()
    reader.open(case["path"])
    try:
        header = reader.getHeader()
        num_time = header.getNumTime() if header.getDimensionality() == 0 else 1
    finally:
        reader.close()
    assert len(centers) % max(int(num_time), 1) == 0


@pytest.mark.parametrize("case", BDF_CASES)
def test_bdf_visibilities(case):
    _require(case)

    visibilities = _load_vis(case, PARTIAL_SLICE)

    assert visibilities is not None
    assert visibilities.ndim == 4
    assert visibilities.size > 0
    assert np.issubdtype(visibilities.dtype, np.floating) or np.issubdtype(
        visibilities.dtype, np.complexfloating
    )

    if case["full_read"]:
        full = _load_vis(case, FULL_SLICE)
        np.testing.assert_array_equal(visibilities, full[PARTIAL_SLICE])


@pytest.mark.parametrize("case", BDF_CASES)
def test_bdf_flags(case):
    _require(case)

    flags = _load_flags(case, FLAG_PARTIAL_SLICE)

    assert flags is not None
    assert flags.dtype == np.dtype("bool")
    if case["flags_absent"]:
        assert not flags.any()
    if case["full_read"]:
        full = _load_flags(case, FULL_SLICE)
        np.testing.assert_array_equal(flags, full[FLAG_PARTIAL_SLICE])


@pytest.mark.parametrize("case", BDF_CASES)
def test_bdf_non_zero_slices_and_integer_selection(case):
    _require(case)
    if not case["full_read"]:
        pytest.skip("full read is too large for this case")

    full = _load_vis(case, FULL_SLICE)

    baseline_and_frequency = _load_vis(
        case, (slice(0, 1), slice(1, 3), slice(1, 3), slice(0, 1))
    )
    np.testing.assert_array_equal(baseline_and_frequency, full[0:1, 1:3, 1:3, 0:1])

    integer_selection = _load_vis(case, (slice(0, 1), 0, 0, 0))
    np.testing.assert_array_equal(
        np.squeeze(integer_selection), np.squeeze(full[0:1, 0, 0, 0])
    )

    if full.shape[0] >= 3:
        time_selection = _load_vis(
            case, (slice(1, 3), slice(None), slice(None), slice(None))
        )
        np.testing.assert_array_equal(time_selection, full[1:3])
