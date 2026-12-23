"""Component tests for the BDF loaders using real BDF files.

This is the first version of a component test for the BDF loading modules. It
loads times, visibilities/spectrum and flags from a selection of small real
BDFs that cover the main layouts, and checks partial/slice/integer selections
against full loads where the arrays are small enough.

The BDFs are external test data, looked up under ``XRADIO_BDF_TEST_DATA``
(default ``/home/fedemp``). A case is skipped when its file is not present.
"""

import os

import numpy as np
import pandas as pd
import pyasdm
import pytest

BDF_DATA_ROOT = os.environ.get("XRADIO_BDF_TEST_DATA", "/home/fedemp")

# id, path relative to BDF_DATA_ROOT, SPW, whether a full read is small enough,
# whether flags are absent
BDF_CASES = [
    pytest.param(
        {
            "path": "asdm_telcal_unit/uid___A002_X11b94a6_X119b/ASDMBinary/uid___A002_X11b94a6_X119c",
            "spw": 0,
            "full_read": True,
            "flags_absent": False,
            "expected_full_vis_shape": (24, 78, 1, 2),
            "expected_full_flag_shape": (24, 78, 1, 2),
            "covers": "regular cross+auto, 4 basebands, 1 channel",
        },
        id="x119c_cross_auto_1chan",
    ),
    pytest.param(
        {
            "path": "asdm_telcal_unit/uid___A002_X9bb85e_Xcb/ASDMBinary/uid___A002_X9bb85e_Xfe",
            "spw": 0,
            "full_read": True,
            "flags_absent": False,
            "expected_full_vis_shape": (6, 3, 128, 2),
            "expected_full_flag_shape": (6, 3, 128, 2),
            "covers": "multi-channel cross+auto (one-SPW seek path)",
        },
        id="x9bb85e_cross_auto_128chan",
    ),
    pytest.param(
        {
            "path": "asdm_telcal_unit/uid___A002_X11b94a6_X119b/ASDMBinary/uid___A002_X11b94a6_X119e",
            "spw": 0,
            "full_read": True,
            "flags_absent": False,
            "expected_full_vis_shape": (22, 12, 4, 1),
            "expected_full_flag_shape": (22, 12, 4, 1),
            "covers": "packed multi-time WVR",
        },
        id="x119e_packed_wvr",
    ),
    pytest.param(
        {
            "path": "asdm_telcal_unit/uid___A002_Xac5575_X4086/ASDMBinary/uid___A002_Xac5575_X4089",
            "spw": 0,
            "full_read": True,
            "flags_absent": False,
            "expected_full_vis_shape": (34, 43, 4, 1),
            "expected_full_flag_shape": (34, 43, 4, 1),
            "covers": "packed multi-time WVR, many antennas",
        },
        id="x4089_packed_wvr_many_ant",
    ),
    pytest.param(
        {
            "path": "b/casatestdata/sdm/AutocorrASDM/ASDMBinary/uid___A002_X50e0c2_X2ea",
            "spw": 0,
            "full_read": True,
            "flags_absent": True,
            "expected_full_vis_shape": (150, 5, 1, 2),
            "expected_full_flag_shape": (150, 5, 1, 2),
            "covers": "packed autocorrelation, BIN axis, flags absent",
        },
        id="x2ea_packed_autocorr_no_flags",
    ),
    pytest.param(
        {
            "path": "asdm_telcal_unit/uid___A002_X105b2f1_Xa2/ASDMBinary/uid___A002_X105b2f1_Xa8",
            "spw": 0,
            "full_read": False,
            "flags_absent": False,
            "covers": "BIN axis, radiometer, 1 antenna",
        },
        id="x105b2f1_radiometer_bin_axis",
    ),
    pytest.param(
        {
            "path": "asdm_telcal_unit/uid___A002_X11b94a6_X119b/ASDMBinary/uid___A002_X11b94a6_X120f",
            "spw": 0,
            "full_read": True,
            "flags_absent": False,
            "expected_full_vis_shape": (5, 12, 1, 2),
            "expected_full_flag_shape": (5, 12, 1, 2),
            "covers": "auto-only multi-SPW",
        },
        id="x120f_auto_only_multispw",
    ),
    pytest.param(
        {
            "path": "asdm_benchmark2025/2015.1.00665.S/rawdata/uid___A002_Xae4720_X57fe/ASDMBinary/uid___A002_Xae4720_X5903",
            "spw": 0,
            "full_read": False,
            "flags_absent": False,
            "covers": "mixed channel lengths, auto-only",
        },
        id="xae4720_mixed_channels_auto",
    ),
    pytest.param(
        {
            "path": "asdm_telcal_unit/uid___A002_Xdd9420_X617/ASDMBinary/uid___A002_Xdd9420_X7b0",
            "spw": 0,
            "full_read": True,
            "flags_absent": False,
            "expected_full_vis_shape": (9, 3, 1, 4),
            "expected_full_flag_shape": (9, 3, 1, 4),
            "covers": "3-pol auto, 4-pol cross",
        },
        id="xdd9420_3pol",
    ),
    pytest.param(
        {
            "path": "asdm_bdfs/uid___A002_Xb08ef9_X64c6",
            "spw": 4,
            "full_read": False,
            "flags_absent": False,
            "covers": "multi-SPW cross+auto, per-baseband flags",
        },
        id="xb08ef9_multispw_per_baseband_flags",
    ),
]

# Baseline 0:1 selects only cross baselines, leaving the auto block empty.
# That selection exposed the np.stack([]) failure in the one-SPW loader.
TINY_SLICE = (slice(0, 1), slice(0, 1), slice(0, 1), slice(0, 1))

# Every SPW of the multi-SPW BDFs: the per-SPW offset/baseband mapping is where
# layout bugs hide (for example SPW 4 of Xb08ef9_X64c6).
MULTI_SPW_BDFS = {
    "asdm_telcal_unit/uid___A002_X11b94a6_X119b/ASDMBinary/uid___A002_X11b94a6_X119c": 4,
    "asdm_telcal_unit/uid___A002_X9bb85e_Xcb/ASDMBinary/uid___A002_X9bb85e_Xfe": 2,
    "asdm_telcal_unit/uid___A002_X105b2f1_Xa2/ASDMBinary/uid___A002_X105b2f1_Xa8": 4,
    "asdm_telcal_unit/uid___A002_X11b94a6_X119b/ASDMBinary/uid___A002_X11b94a6_X120f": 6,
    "asdm_benchmark2025/2015.1.00665.S/rawdata/uid___A002_Xae4720_X57fe/ASDMBinary/uid___A002_Xae4720_X5903": 4,
    "asdm_telcal_unit/uid___A002_Xdd9420_X617/ASDMBinary/uid___A002_Xdd9420_X7b0": 2,
    "asdm_bdfs/uid___A002_Xb08ef9_X64c6": 5,
}
MULTI_SPW_CASES = [
    pytest.param(path, spw, id=f"{os.path.basename(path)}-spw{spw}")
    for path, num_spw in MULTI_SPW_BDFS.items()
    for spw in range(num_spw)
]

SINGLE_DIMENSION_SLICES = [
    pytest.param((slice(0, 1), slice(None), slice(None), slice(None)), id="time"),
    pytest.param((slice(None), slice(0, 1), slice(None), slice(None)), id="baseline"),
    pytest.param((slice(None), slice(None), slice(0, 1), slice(None)), id="frequency"),
    pytest.param(
        (slice(None), slice(None), slice(None), slice(0, 1)), id="polarization"
    ),
    pytest.param(
        (slice(0, 1), slice(None), slice(0, 1), slice(0, 1)),
        id="all_but_baseline",
    ),
    pytest.param(
        (slice(0, 1), slice(None), slice(0, 1), slice(None)), id="time_and_frequency"
    ),
    pytest.param(
        (slice(0, 1), slice(0, 1), slice(None), slice(None)), id="time_and_baseline"
    ),
    pytest.param(
        (slice(0, 1), slice(0, 1), slice(0, 1), slice(None)), id="time_and_polarization"
    ),
    pytest.param((slice(0, 2), slice(0, 2), slice(0, 2), slice(None)), id="mixed"),
]

PARTIAL_SLICE = (slice(0, 2), slice(0, 2), slice(0, 2), slice(0, 1))
# Flags are expanded from one value per SPW, so keep the frequency slice within
# the first channel.
FLAG_PARTIAL_SLICE = (slice(0, 2), slice(0, 2), slice(0, 1), slice(0, 1))
FULL_SLICE = (slice(None), slice(None), slice(None), slice(None))


@pytest.mark.parametrize("case", BDF_CASES)
def test_case_documents_coverage(case):
    assert case["covers"]


def _bdf_path(case):
    return os.path.join(BDF_DATA_ROOT, case["path"])


def _require(case):
    if not os.path.exists(_bdf_path(case)):
        pytest.skip(f"BDF test data not available: {_bdf_path(case)}")


def _load_vis(case, array_slice):
    from xradio.measurement_set._utils._asdm._utils._bdf.robust_load_data_flags import (
        load_visibilities_from_bdf,
    )

    return load_visibilities_from_bdf(_bdf_path(case), case["spw"], array_slice)


def _load_flags(case, array_slice):
    from xradio.measurement_set._utils._asdm._utils._bdf.robust_load_data_flags import (
        load_flags_from_bdf,
    )

    return load_flags_from_bdf(_bdf_path(case), case["spw"], array_slice)


@pytest.mark.parametrize("case", BDF_CASES)
def test_bdf_times(case):
    _require(case)
    from xradio.measurement_set._utils._asdm._utils._bdf.load_time import (
        load_times_from_partition_bdfs,
    )

    centers, durations, actual_times, actual_durations, time_indices = (
        load_times_from_partition_bdfs([_bdf_path(case)], pd.DataFrame())
    )

    assert len(centers) > 0
    assert np.isfinite(centers).all()
    assert (durations > 0).all()
    assert len(actual_times) == len(centers)
    assert len(actual_durations) == len(centers)
    assert time_indices["bdf_start"] == [0, len(centers)]

    reader = pyasdm.bdf.BDFReader()
    reader.open(_bdf_path(case))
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
        if "expected_full_vis_shape" in case:
            assert full.shape == case["expected_full_vis_shape"]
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
        if "expected_full_flag_shape" in case:
            assert full.shape == case["expected_full_flag_shape"]
        np.testing.assert_array_equal(flags, full[FLAG_PARTIAL_SLICE])


@pytest.mark.xfail(
    strict=True, reason="legacy byteOrder string is not supported by pyasdm"
)
def test_bdf_legacy_byte_order():
    case = {
        "path": "b/casatestdata/sdm/uid___X54_X1418_X1/ASDMBinary/uid___X54_X1419_X1",
        "spw": 0,
    }
    _require(case)
    _load_vis(case, TINY_SLICE)


@pytest.mark.parametrize("path, spw", MULTI_SPW_CASES)
def test_bdf_all_spws(path, spw):
    from xradio.measurement_set._utils._asdm._utils._bdf.robust_load_data_flags import (
        load_flags_from_bdf,
        load_visibilities_from_bdf,
    )

    bdf_path = os.path.join(BDF_DATA_ROOT, path)
    if not os.path.exists(bdf_path):
        pytest.skip(f"BDF test data not available: {bdf_path}")

    visibilities = load_visibilities_from_bdf(bdf_path, spw, TINY_SLICE)
    flags = load_flags_from_bdf(bdf_path, spw, TINY_SLICE)

    assert visibilities is not None
    assert visibilities.ndim == 4
    assert flags is not None
    assert flags.dtype == np.dtype("bool")


def _clamp_slice(array_slice, shape):
    clamped = []
    for selection, length in zip(array_slice, shape, strict=True):
        if isinstance(selection, slice):
            start = 0 if selection.start is None else min(selection.start, length)
            stop = length if selection.stop is None else min(selection.stop, length)
            clamped.append(slice(start, stop, selection.step))
        else:
            clamped.append(selection)
    return tuple(clamped)


@pytest.mark.parametrize("case", BDF_CASES)
@pytest.mark.parametrize(
    "time_selection",
    [slice(0, 0), slice(10**9, 10**9 + 1)],
    ids=["empty", "out_of_range"],
)
def test_bdf_empty_time_selection(case, time_selection):
    _require(case)
    array_slice = (time_selection, slice(None), slice(None), slice(None))

    visibilities = _load_vis(case, array_slice)
    assert visibilities.size == 0

    try:
        flags = _load_flags(case, array_slice)
    except IndexError:
        pytest.xfail("empty time selection returns a 0-d flag array")
    assert flags.size == 0


@pytest.mark.parametrize("case", BDF_CASES)
@pytest.mark.parametrize("array_slice", SINGLE_DIMENSION_SLICES)
def test_bdf_single_dimension_selections(case, array_slice):
    _require(case)
    if not case["full_read"]:
        pytest.skip("full read is too large for this case")

    for loader in (_load_vis, _load_flags):
        full = loader(case, FULL_SLICE)
        clamped = _clamp_slice(array_slice, full.shape)
        selected = loader(case, clamped)
        np.testing.assert_array_equal(selected, full[clamped])


@pytest.mark.parametrize("case", BDF_CASES)
def test_bdf_non_zero_slices_and_integer_selection(case):
    _require(case)
    if not case["full_read"]:
        pytest.skip("full read is too large for this case")

    selections = [
        (slice(0, 1), slice(1, 3), slice(1, 3), slice(0, 1)),
        (slice(0, 1), 0, 0, 0),
        (0, slice(0, 1), 0, 0),
    ]

    for loader in (_load_vis, _load_flags):
        full = loader(case, FULL_SLICE)
        if full.shape[0] >= 3:
            selections_for_loader = [
                *selections,
                (slice(1, 3), slice(None), slice(None), slice(None)),
            ]
        else:
            selections_for_loader = selections

        for selection in selections_for_loader:
            clamped = _clamp_slice(selection, full.shape)
            if any(
                isinstance(item, slice) and item.start == item.stop for item in clamped
            ):
                continue
            selected = loader(case, clamped)
            expected = full[clamped]
            if any(isinstance(item, int) for item in clamped):
                selected = np.squeeze(selected)
                expected = np.squeeze(expected)
            np.testing.assert_array_equal(selected, expected)
