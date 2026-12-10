from pathlib import Path

import numpy as np
import pytest


@pytest.mark.parametrize(
    "tab_name, expected_result",
    [
        ("ms_minimal_required", True),
        ("ms_tab_nonexistent", False),
        ("generic_antenna_xds_min", False),
    ],
)
def test_table_exists(tab_name, expected_result, request):
    from xradio.measurement_set._utils._msv2._tables.read import table_exists

    fixture = request.getfixturevalue(tab_name)
    fname = fixture.fname if isinstance(fixture, tuple) else fixture
    assert table_exists(fname) == expected_result


@pytest.mark.parametrize(
    "times, to_datetime, expected_result",
    [
        (
            np.array([0, 1_900_000_000.36]),
            True,
            np.array(
                ["1858-11-17T00:00:00.0", "1919-02-01T17:46:40.359999895"],
                dtype="datetime64[ns]",
            ),
        ),
        (np.array([10]), True, np.array([], dtype="datetime64[ns]")),
        (
            np.array([5_000_000_000.1234]),
            True,
            np.array(["2017-04-27T08:53:20.123399734"], dtype="datetime64[ns]"),
        ),
        (
            np.array([10_000_000_000]),
            True,
            np.array(["2175-10-06T17:46:40.000000000"], dtype="datetime64[ns]"),
        ),
        (
            np.array([0, 1_900_000_000.36]),
            False,
            np.array(
                [-3.5067168e09, -1.60671679964e09],
                dtype="float64",
            ),
        ),
        (np.array([10]), False, np.array([], dtype="float64")),
        (
            np.array([5_000_000_000.12345]),
            False,
            np.array([1.4932832001234502e09], dtype="float64"),
        ),
        (
            np.array([10_000_000_000]),
            False,
            np.array([6.4932832e09], dtype="float64"),
        ),
    ],
)
def test_convert_casacore_time(times, to_datetime, expected_result):
    from xradio.measurement_set._utils._msv2._tables.read import convert_casacore_time

    assert all(convert_casacore_time(times, to_datetime) == expected_result)


@pytest.mark.parametrize(
    "times, expected_result",
    [
        (
            np.array([0, 50000]),
            np.array(
                ["1858-11-17T00:00:00.0", "1995-10-10T00:00:00.0"],
                dtype="datetime64[ns]",
            ),
        ),
        (
            np.array([58000.123]),
            np.array(["2017-09-04T02:57:07.200000048"], dtype="datetime64[ns]"),
        ),
        (
            np.array([70000.34]),
            np.array(["2050-07-13T08:09:35.999999523"], dtype="datetime64[ns]"),
        ),
    ],
)
def test_convert_mjd_time(times, expected_result, request):
    from xradio.measurement_set._utils._msv2._tables.read import convert_mjd_time

    assert all(convert_mjd_time(times) == expected_result)


@pytest.mark.parametrize(
    "times, expected_result",
    [
        (np.array([5.123456789e09]), np.array([59299.268391])),
        (
            np.array([5.05366344e09, 5.05366345e09, 5.05366369e09, 5.05366426e09]),
            np.array([58491.475, 58491.47511574, 58491.47789352, 58491.48449074]),
        ),
    ],
)
def test_convert_casacore_time_to_mjd(times, expected_result):
    from xradio.measurement_set._utils._msv2._tables.read import (
        convert_casacore_time_to_mjd,
    )

    np.testing.assert_array_almost_equal(
        convert_casacore_time_to_mjd(times), expected_result
    )


def test_extract_table_attributes_main(ms_minimal_required):
    from xradio.measurement_set._utils._msv2._tables.read import (
        extract_table_attributes,
    )

    res = extract_table_attributes(ms_minimal_required.fname)
    assert all(entry in res for entry in ["MS_VERSION", "column_descriptions", "info"])
    assert all(sub in res["info"] for sub in ["type", "subType", "readme"])
    assert len(res["column_descriptions"]) == 22
    columns = ["TIME", "DATA_DESC_ID", "ANTENNA1", "ANTENNA2", "WEIGHT"]
    assert all([col in res["column_descriptions"] for col in columns])


def test_extract_table_attributes_of_an_open_table(ms_minimal_required):
    """The attributes of the table passed, opened by the caller, are those of
    the table opened by name."""
    from xradio.measurement_set._utils._msv2._tables.read import (
        extract_table_attributes,
    )
    from xradio.measurement_set._utils._msv2._tables.table_query import open_table_ro

    msname = ms_minimal_required.fname
    with open_table_ro(msname) as main_table:
        np.testing.assert_equal(
            extract_table_attributes(msname, main_table),
            extract_table_attributes(msname),
        )


# Tolerances used in min/max TaQL queries
tol_eps = np.finfo(np.float64).eps * 4
tol_interval = 0.1e9 / 4


@pytest.mark.parametrize(
    "in_min_max, expected_result",
    [
        ((0, 1.6e9), (0, 2.0e9)),
        ((0, 2.3e9), (0, 2.3e9)),
    ],
)
def test_find_projected_min_max_table(ms_minimal_required, in_min_max, expected_result):
    from xradio.measurement_set._utils._msv2._tables.read import (
        find_projected_min_max_table,
    )

    res = find_projected_min_max_table(
        in_min_max, ms_minimal_required.fname, "POINTING", "TIME"
    )
    np.testing.assert_array_almost_equal(res, expected_result)


# example from casatestdata/.../alma_ephemobj_icrs.ms, largely truncated
mjd_ephemeris_uranus = np.array(
    [57362.97916667, 57362.99305556, 57363.00694444, 57363.02083333, 57363.03472222]
)
# example from casatestdata/.../titan-one-baseline-one-timestamp.ms, largely truncated
mjd_ephemeris_titan = np.array(
    [56090.0, 56091.0, 56092.0, 56093.0, 56094.0, 56095.0, 56096.0]
)
# example from casatestdata/.../uid___A002_X1c6e54_X223-thinned.ms
time_pointing_ngc3256 = np.array(
    [
        4808345570.024,
        4808345606.024,
        4808345606.024,
        4808345642.024,
        4808345675.024,
        4808345702.024,
        4808345705.024,
        4808345720.024,
        4808345735.024,
        4808345735.024,
        4808345765.024,
        4808345765.024,
        4808345777.024,
        4808345777.024,
    ]
)


@pytest.mark.parametrize(
    "in_min_max, in_array, expected_result",
    [
        ((0, 4.6e9), (np.array([5e9])), (0, 5.0e9)),
        ((0, 4.3e9), (np.array([4e9])), (0, 4.3e9)),
        (
            (4.95e9, 5.3e9),
            np.array([4.9e9, 5.0e9]),
            (4.9e9 - tol_interval, 5.3e9 + tol_interval),
        ),
        (
            (3.88e9, 4.1e9),
            np.array([3.8e9, 3.9e9, 4.0e9]),
            (3.8e9 - tol_interval, 4.1e9 + tol_interval),
        ),
        (
            (3.88e9, 4.0e9),
            np.array([3.8e9, 3.9e9, 4.0e9]),
            (3.8e9 - tol_interval, 4.0e9 + tol_interval),
        ),
        (
            (58491.475746944445, 58491.4852313889),
            np.array([58491.47222222, 58491.48611111]),
            (58491.46875, 58491.489583),
        ),
        (
            (57363.0023961111, 57363.00245944445),
            mjd_ephemeris_uranus,
            (57362.989583, 57363.010417),
        ),
        (
            (57363.0023961111, 57363.00811111),
            mjd_ephemeris_uranus,
            (57362.989583, 57363.024306),
        ),
        (
            (56093.97593833323, 56093.97593833345),
            mjd_ephemeris_titan,
            (56092.75, 56094.25),
        ),
        (
            (56092.97, 56095.99),
            mjd_ephemeris_titan,
            (56091.75, 56096.25),
        ),
        (
            (4808345861.784, 4808346243.816),
            time_pointing_ngc3256,
            (4808345777.024, 4808346243.816),
        ),
        (
            (4808345661.784, 4808345843.816),
            time_pointing_ngc3256,
            (4808345642.024, 4808345843.816),
        ),
        (
            (4808345699.064, 4808345744.424),
            time_pointing_ngc3256,
            (4808345675.024, 4808345765.024),
        ),
        (
            (4808345000.064, 4808345744.424),
            time_pointing_ngc3256,
            (4808345000.064, 4808345765.024),
        ),
        (
            (4808345699.064, 4808345744.424),
            time_pointing_ngc3256,
            (4808345675.024, 4808345765.024),
        ),
    ],
)
def test_find_projected_min_max_array(in_min_max, in_array, expected_result):
    from xradio.measurement_set._utils._msv2._tables.read import (
        find_projected_min_max_array,
    )

    res = find_projected_min_max_array(in_min_max, in_array)
    np.set_printoptions(precision=13)
    np.set_printoptions(formatter={"float": "{: 0.3f}".format})
    np.testing.assert_array_almost_equal(res, expected_result)


def test_make_taql_where_between_min_max_empty(ms_empty_required):
    from xradio.measurement_set._utils._msv2._tables.read import (
        make_taql_where_between_min_max,
    )

    res = make_taql_where_between_min_max(
        (0, 10), ms_empty_required.fname, "POINTING", "TIME"
    )

    assert res is None


@pytest.mark.parametrize(
    "in_min_max, expected_result",
    [
        ((0, 1.0e9), f"where TIME >= {-tol_eps} AND TIME <= {2e9 + tol_eps}"),
        ((0, 3.0e9), f"where TIME >= {-tol_eps} AND TIME <= {3e9 + tol_eps}"),
    ],
)
def test_make_taql_where_between_min_max(
    ms_minimal_required, in_min_max, expected_result
):
    from xradio.measurement_set._utils._msv2._tables.read import (
        make_taql_where_between_min_max,
    )

    res = make_taql_where_between_min_max(
        in_min_max, ms_minimal_required.fname, "POINTING", "TIME"
    )

    assert res == expected_result


def test_extract_table_attributes_ant(ms_minimal_required):
    from xradio.measurement_set._utils._msv2._tables.read import (
        extract_table_attributes,
    )

    res = extract_table_attributes(str(Path(ms_minimal_required.fname) / "ANTENNA"))
    assert len(res) == 2
    assert "column_descriptions" in res
    assert "info" in res
    assert len(res["column_descriptions"]) == 8
    cols = ["DISH_DIAMETER", "FLAG_ROW", "MOUNT", "NAME", "OFFSET", "POSITION"]
    assert all([col in res["column_descriptions"] for col in cols])
    assert all(sub in res["info"] for sub in ["type", "subType", "readme"])


def test_add_units_measures(msv4_xds_min):
    from xradio.measurement_set._utils._msv2._tables.read import add_units_measures

    col_descr = {"column_descriptions": {}}
    xds_vars = {
        "UVW": msv4_xds_min.UVW,
        "time": msv4_xds_min.time,
    }
    res = add_units_measures(xds_vars, col_descr)

    assert res["UVW"].attrs == xds_vars["UVW"].attrs
    assert res["time"].attrs == xds_vars["time"].attrs


def test_add_units_measures_dubious_units(msv4_xds_min):
    from xradio.measurement_set._utils._msv2._tables.read import add_units_measures

    col_descr = {
        "column_descriptions": {
            "UVW": {"keywords": {}},
            "TIME": {"keywords": {"QuantumUnits": "dubious/units"}},
            "DATA": {"keywords": {"QuantumUnits": (None, None)}},
            "TIME_CENTROID": {"keywords": {"QuantumUnits": (3.1,)}},
        },
    }
    xds_vars = {
        "time": msv4_xds_min.time,
        "DATA": msv4_xds_min.VISIBILITY,
        "TIME_CENTROID": msv4_xds_min.TIME_CENTROID,
    }

    res = add_units_measures(xds_vars, col_descr)
    assert res["time"].attrs == xds_vars["time"].attrs
    assert res["DATA"].attrs == xds_vars["DATA"].attrs
    assert res["TIME_CENTROID"].attrs == xds_vars["TIME_CENTROID"].attrs


def test_get_pad_value_in_tablerow_column(ms_minimal_required):
    from xradio.measurement_set._utils._msv2._tables.read import (
        get_pad_value,
        get_pad_value_in_tablerow_column,
    )
    from xradio.measurement_set._utils._msv2._tables.table_query import open_table_ro

    with open_table_ro(ms_minimal_required.fname + "/POLARIZATION") as tb_tool:
        trows = tb_tool.row([], exclude=True)[0:12]
        val_corr_type = get_pad_value_in_tablerow_column(trows, "CORR_TYPE")
        assert val_corr_type == get_pad_value(np.int32)

        val_corr_prod = get_pad_value_in_tablerow_column(trows, "CORR_PRODUCT")
        assert val_corr_prod == get_pad_value(np.int32)

        with pytest.raises(RuntimeError, match="unexpected type"):
            val_num_corr = get_pad_value_in_tablerow_column(trows, "NUM_CORR")
            assert val_num_corr == get_pad_value(np.int32)
        with pytest.raises(RuntimeError, match="unexpected type"):
            val_flag_row = get_pad_value_in_tablerow_column(trows, "FLAG_ROW")
            assert val_flag_row == get_pad_value(np.int32)


def test_get_pad_value_uvw(msv4_xds_min):
    from xradio.measurement_set._utils._msv2._tables.read import get_pad_value

    res = get_pad_value(msv4_xds_min.data_vars["UVW"].dtype)

    assert np.isnan(res)
    assert np.isnan(get_pad_value(np.float64))


def test_get_pad_value_n_polynomial(pointing_xds_min):
    from xradio._utils.list_and_array import get_pad_value

    res = get_pad_value(pointing_xds_min.coords["antenna_name"].dtype)

    assert res == get_pad_value(str)
    assert get_pad_value(np.str_) == ""
    assert get_pad_value(np.dtype("<U10")) == ""
    if hasattr(np.dtypes, "StringDType"):
        assert get_pad_value(np.dtypes.StringDType()) == ""


def test_get_pad_value_baseline_id(msv4_xds_min):
    from xradio._utils.list_and_array import get_pad_value

    res = get_pad_value(msv4_xds_min.coords["baseline_id"].dtype)

    assert res == get_pad_value(np.int64)


def test_tiled_putcol_startrow(tmp_path: Path) -> None:
    """Test putcol writes to tiled columns with startrow > 0 correctly.

    Verify that putcol writes to a tiled column when startrow > 0,
    leaving preceding rows untouched.
    """
    from xradio._utils._casacore.tables import open_table_rw
    from xradio.testing.measurement_set.msv2_io import gen_minimal_ms

    fname, descr = gen_minimal_ms(str(tmp_path / "test_tiled_startrow.ms"))

    nchans = descr["nchans"]
    npols = descr["npols"]
    nrows = descr["nrows_per_ddi"] * descr["nddis"]

    # DATA is a TiledColumnStMan column in any standard MS
    with open_table_rw(fname) as tb:
        # Check if column is tiled via column descriptor (works across all backends)
        col_desc = tb.getcoldesc("DATA")
        is_tiled = col_desc.get("dataManagerType") == "TiledColumnStMan"
        assert is_tiled, "DATA must be tiled for this test to be meaningful"
        original_data = tb.getcol("DATA")  # shape (nrows, nchans, npols)

        # Write a distinctive sentinel block at rows [startrow, startrow+chunk).
        # Use the second half to guarantee startrow > 0.
        chunk = max(1, nrows // 2)
        startrow = nrows - chunk

        sentinel = np.full((chunk, nchans, npols), 999.0, dtype=np.float32)
        tb.putcol("DATA", sentinel, startrow=startrow, nrow=chunk)

        result = tb.getcol("DATA")

    # Rows before startrow must be untouched
    np.testing.assert_array_equal(result[:startrow], original_data[:startrow])
    # Rows [startrow, startrow+chunk) must carry the sentinel value
    np.testing.assert_array_equal(result[startrow:], sentinel)


def test_redimension_ms_subtable_source(generic_source_xds_min):
    import xarray as xr

    from xradio.measurement_set._utils._msv2._tables.read import redimension_ms_subtable

    res = redimension_ms_subtable(generic_source_xds_min, "SOURCE")
    assert isinstance(res, xr.Dataset)
    src_coords = ["SOURCE_ID", "TIME", "SPECTRAL_WINDOW_ID", "PULSAR_ID"]
    assert all([coord in res.coords for coord in src_coords])


def test_redimension_ms_subtable_phase_cal(generic_phase_cal_xds_min):
    import xarray as xr

    from xradio.measurement_set._utils._msv2._tables.read import redimension_ms_subtable

    res = redimension_ms_subtable(generic_phase_cal_xds_min, "PHASE_CAL")
    assert isinstance(res, xr.Dataset)
    src_coords = ["ANTENNA_ID", "TIME", "SPECTRAL_WINDOW_ID"]
    assert all([coord in res.coords for coord in src_coords])


PHASE_CAL_KEYS = ["ANTENNA_ID", "TIME", "SPECTRAL_WINDOW_ID"]


def phase_cal_rows_xds(key_dtype=np.int32, time_dtype=np.float64, shuffle=False):
    """A dataset of PHASE_CAL rows, one for every antenna, time and spectral
    window, in that order or shuffled."""
    import xarray as xr

    rng = np.random.default_rng(0)
    keys = np.meshgrid(
        np.array([0, 3, 7], dtype=key_dtype),
        np.array([4.5e9, 4.6e9], dtype=time_dtype),
        np.array([1, 2], dtype=key_dtype),
        indexing="ij",
    )
    nrows = keys[0].size
    order = rng.permutation(nrows) if shuffle else np.arange(nrows)
    ant, time, spw = (key.ravel()[order] for key in keys)
    xds = xr.Dataset(
        {
            "PHASE_CAL": (
                ("row", "dim_1", "dim_2"),
                rng.normal(size=(nrows, 2, 3)) + 1j,
                {"units": "V"},
            ),
            "CABLE_CAL": ("row", rng.normal(size=nrows)),
            "NUM_TONES": ("row", np.arange(nrows, dtype=np.int32)),
            "FLAG": (("row", "dim_1"), rng.random((nrows, 2)) < 0.5),
        },
        coords={
            "ANTENNA_ID": ("row", ant, {"type": "id"}),
            "TIME": ("row", time, {"units": "s"}),
            "SPECTRAL_WINDOW_ID": ("row", spw),
            "INTERVAL": ("row", np.full(nrows, 10.0)),
        },
        attrs={"other": {"msv2": {}}},
    )
    xds["CABLE_CAL"].encoding = {"dtype": "float32"}
    return xds


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize(
    "key_dtype, time_dtype",
    [(np.int32, np.float64), (np.uint32, np.float32), (np.int64, np.float64)],
)
def test_redimension_ms_subtable_full_product(key_dtype, time_dtype, shuffle):
    """
    Rows with every combination of the keys once are unstacked without
    set_index() and unstack(), into the dataset these give: the same values,
    dtypes, order, coordinates, indexes (of 64 bits), attributes and
    encodings, in arrays of its own.
    """
    import xarray as xr

    from xradio.measurement_set._utils._msv2._tables import read as read_module

    xds = phase_cal_rows_xds(key_dtype, time_dtype, shuffle)
    original = xds.copy(deep=True)
    expected = (
        xds.set_index(row=PHASE_CAL_KEYS)
        .drop_duplicates("row")
        .unstack("row")
        .transpose(*PHASE_CAL_KEYS, ...)
    )

    assert read_module._unstack_full_product(xds, PHASE_CAL_KEYS) is not None
    res = read_module.redimension_ms_subtable(xds, "PHASE_CAL")

    xr.testing.assert_identical(res, expected)
    xr.testing.assert_identical(xds, original)
    assert list(res.variables) == list(expected.variables)
    assert list(res.coords) == list(expected.coords)
    assert res.encoding == expected.encoding
    for name, var in res.variables.items():
        assert var.dtype == expected[name].dtype, name
        assert var.encoding == expected[name].encoding, name
        if name in PHASE_CAL_KEYS:
            assert res.indexes[name].dtype == expected.indexes[name].dtype
        else:
            assert var.values.flags.c_contiguous, name
            assert not np.shares_memory(var.values, xds[name].values), name


def phase_cal_sparse_rows_xds(rows, shuffle=False):
    """A dataset of PHASE_CAL rows that are not every combination of the keys
    once: with a combination duplicated, the first row repeated, the first
    row missing or a NaN time."""
    xds = phase_cal_rows_xds(shuffle=shuffle)
    if rows == "duplicated":  # (and another missing: as many rows as combinations)
        spw = xds.SPECTRAL_WINDOW_ID.values.copy()
        spw[1] = spw[0]
        xds = xds.assign_coords(SPECTRAL_WINDOW_ID=("row", spw))
    elif rows == "repeated":  # (more rows than combinations)
        xds = xds.isel(row=[0, *range(xds.sizes["row"])])
    elif rows == "missing":
        xds = xds.isel(row=slice(1, None))
    else:
        xds = xds.assign_coords(TIME=xds.TIME.where(xds.NUM_TONES != 4))
    return xds


@pytest.mark.parametrize("rows", ["duplicated", "repeated", "missing", "nan_time"])
def test_redimension_ms_subtable_not_full_product(rows):
    """Rows with duplicated or missing combinations of the keys, or NaN keys,
    are not unstacked as a full product; rows with NaN keys are left to
    set_index(), drop_duplicates() and unstack()."""
    from xradio.measurement_set._utils._msv2._tables import read as read_module

    xds = phase_cal_sparse_rows_xds(rows)

    assert read_module._unstack_full_product(xds, PHASE_CAL_KEYS) is None
    if rows == "nan_time":
        assert read_module._unstack_sparse_product(xds, PHASE_CAL_KEYS) is None


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("rows", ["duplicated", "repeated", "missing"])
def test_redimension_ms_subtable_sparse_product(rows, shuffle, monkeypatch):
    """
    Rows with duplicated or missing combinations of the keys are unstacked
    without set_index() and unstack(), into the dataset that these and the
    retyping of the data variables give: the same values, dtypes, order,
    coordinates, indexes, attributes, encodings and memory layouts (whether
    unstack() fills, reshapes or only reorders the rows; xarray before 2026.12
    fills and transposes the rows it now reshapes, which these reshape).
    """
    import xarray as xr

    from xradio.measurement_set._utils._msv2._tables import read as read_module

    xds = phase_cal_sparse_rows_xds(rows, shuffle)
    xds["NUM_TONES"].encoding = {"dtype": "int16"}
    xds["CODE"] = ("row", np.array([f"c{row}" for row in range(xds.sizes["row"])]))
    original = xds.copy(deep=True)

    assert read_module._unstack_sparse_product(xds, PHASE_CAL_KEYS) is not None
    res = read_module.redimension_ms_subtable(xds, "PHASE_CAL")
    monkeypatch.setattr(read_module, "_unstack_sparse_product", lambda *args: None)
    expected = read_module.redimension_ms_subtable(xds, "PHASE_CAL")

    assert "row" not in expected.dims
    xr.testing.assert_identical(res, expected)
    xr.testing.assert_identical(xds, original)
    assert list(res.variables) == list(expected.variables)
    assert list(res.coords) == list(expected.coords)
    assert res.encoding == expected.encoding
    for name, var in res.variables.items():
        assert var.dtype == expected[name].dtype, name
        assert var.encoding == expected[name].encoding, name
        if name in PHASE_CAL_KEYS:
            assert res.indexes[name].dtype == expected.indexes[name].dtype
        elif (
            expected[name].values.flags.c_contiguous
            or not var.values.flags.c_contiguous
        ):
            # (not a full product that older xarray fills and transposes)
            assert var.values.strides == expected[name].values.strides, name


@pytest.mark.parametrize(
    "dtype",
    [
        *(np.bool_, np.int8, np.int16, np.int32, np.int64),
        *(np.uint8, np.uint16, np.uint32, np.uint64),
        *(np.float32, np.float64, np.complex64, np.complex128),
        *("datetime64[ns]", "timedelta64[ns]", "U3", "S3", object),
    ],
)
def test_redimension_ms_subtable_sparse_product_dtypes(dtype, monkeypatch):
    """
    Variables of every dtype are unstacked with the dtypes and fill values of
    set_index(), drop_duplicates() and unstack() where combinations of the
    keys have no row: a data variable cast back to its dtype, a coordinate
    not, the same values bit for bit (as Python objects in object arrays,
    where the cells without a row share one fill value).
    """
    import xarray as xr

    from xradio.measurement_set._utils._msv2._tables import read as read_module

    # (two combinations missing: their cells share one fill value)
    xds = phase_cal_sparse_rows_xds("missing").isel(row=slice(1, None))
    column = ("row", np.arange(xds.sizes["row"]).astype(dtype))
    xds = xds.assign(VALUE=column).assign_coords(LABEL=column)

    assert read_module._unstack_sparse_product(xds, PHASE_CAL_KEYS) is not None
    res = read_module.redimension_ms_subtable(xds, "PHASE_CAL")
    monkeypatch.setattr(read_module, "_unstack_sparse_product", lambda *args: None)
    expected = read_module.redimension_ms_subtable(xds, "PHASE_CAL")

    xr.testing.assert_identical(res, expected)
    for name in ("VALUE", "LABEL"):
        values, expected_values = res[name].values, expected[name].values
        assert values.dtype == expected_values.dtype, name
        if values.dtype == object:
            assert list(map(type, values.flat)) == list(map(type, expected_values.flat))
            fills, expected_fills = (
                {id(value) for value in array.flat if value != value}  # (NaN)
                for array in (values, expected_values)
            )
            assert len(fills) == len(expected_fills) == 1, name
        else:
            assert values.tobytes() == expected_values.tobytes(), name


@pytest.mark.parametrize("with_data", [False, True])
def test_redimension_ms_subtable_too_many_combinations(with_data, monkeypatch):
    """
    Keys with more combinations than an array can hold are left to
    set_index() and unstack(): these unstack the key columns alone, and with
    a data variable, which cannot be unstacked, the rows are left as they
    are, with a warning.
    """
    import types

    import xarray as xr

    from xradio.measurement_set._utils._msv2._tables import read as read_module

    keys = ["ANTENNA1", "ANTENNA2", "FEED_ID", "SPECTRAL_WINDOW_ID", "TIME"]
    n_rows = 6400  # (6400**5 combinations, more than 2**63)
    xds = xr.Dataset(
        coords={key: ("row", np.arange(n_rows) + i) for i, key in enumerate(keys)}
    )
    if with_data:
        xds["OFFSET"] = ("row", np.ones(n_rows))
    warnings = []
    logger = types.SimpleNamespace(warning=warnings.append)
    monkeypatch.setattr(read_module, "xradio_logger", lambda: logger)

    assert read_module._unstack_sparse_product(xds, keys) is None
    res = read_module.redimension_ms_subtable(xds, "FREQ_OFFSET")
    assert len(warnings) == (1 if with_data else 0)
    monkeypatch.setattr(read_module, "_unstack_sparse_product", lambda *args: None)
    expected = read_module.redimension_ms_subtable(xds, "FREQ_OFFSET")

    xr.testing.assert_identical(res, expected)
    if with_data:
        xr.testing.assert_identical(res, xds)
    else:
        assert dict(res.sizes) == dict.fromkeys(keys, n_rows)


def unstacked_by_set_index(xds, subt_name, monkeypatch):
    """redimension_ms_subtable() with set_index(), drop_duplicates() and
    unstack() alone, and its warnings."""
    import types

    from xradio.measurement_set._utils._msv2._tables import read as read_module

    warnings = []
    logger = types.SimpleNamespace(warning=warnings.append)
    with monkeypatch.context() as patch:
        patch.setattr(read_module, "xradio_logger", lambda: logger)
        patch.setattr(read_module, "_unstack_full_product", lambda *args: None)
        patch.setattr(read_module, "_unstack_sparse_product", lambda *args: None)
        return read_module.redimension_ms_subtable(xds, subt_name), warnings


def left_to_set_index_xds(case):
    """A sub-table that the unstacks without set_index() and unstack() cannot
    make, its name and its keys."""
    import xarray as xr

    if case == "big_endian_keys":
        return phase_cal_rows_xds(key_dtype=">i4"), "PHASE_CAL", PHASE_CAL_KEYS
    if case == "key_dimension":
        xds = phase_cal_rows_xds().assign(X=("ANTENNA_ID", np.arange(3.0)))
        return xds, "PHASE_CAL", PHASE_CAL_KEYS
    if case == "void_fill":
        xds = phase_cal_sparse_rows_xds("missing")
        xds = xds.assign(V=("row", np.zeros(xds.sizes["row"], "V4")))
        return xds, "PHASE_CAL", PHASE_CAL_KEYS
    # (3000**5 combinations, fewer than 2**63, of 8 values of 8 bytes: more)
    keys = ["ANTENNA1", "ANTENNA2", "FEED_ID", "SPECTRAL_WINDOW_ID", "TIME"]
    xds = xr.Dataset(
        {"OFFSET": (("row", "dim_1"), np.ones((3000, 8)))},
        coords={key: ("row", np.arange(3000) + i) for i, key in enumerate(keys)},
    )
    return xds, "FREQ_OFFSET", keys


@pytest.mark.parametrize(
    "case", ["big_endian_keys", "key_dimension", "void_fill", "too_many_bytes"]
)
def test_redimension_ms_subtable_left_to_set_index(case, monkeypatch):
    """
    The unstacks without set_index() and unstack() leave to these the
    sub-tables they cannot make, which these cannot make either (they warn,
    and leave the rows as they are): keys in non-native byte order (pandas
    cannot factorize them), a dimension named as a key, cells to fill in a
    data variable of a void dtype (astype() cannot cast them back to it),
    filled arrays of more bytes than an array can hold.
    """
    import types

    import xarray as xr

    from xradio.measurement_set._utils._msv2._tables import read as read_module

    xds, subt_name, key_dims = left_to_set_index_xds(case)
    expected, expected_warnings = unstacked_by_set_index(xds, subt_name, monkeypatch)
    warnings = []
    logger = types.SimpleNamespace(warning=warnings.append)
    monkeypatch.setattr(read_module, "xradio_logger", lambda: logger)

    assert read_module._unstack_full_product(xds, key_dims) is None
    assert read_module._unstack_sparse_product(xds, key_dims) is None
    res = read_module.redimension_ms_subtable(xds, subt_name)

    xr.testing.assert_identical(res, expected)
    xr.testing.assert_identical(res, xds)
    assert len(warnings) == len(expected_warnings) == 1


@pytest.mark.parametrize(
    "fast_path", ["_unstack_full_product", "_unstack_sparse_product"]
)
def test_redimension_ms_subtable_fast_path_fails(fast_path, monkeypatch):
    """An error of the unstacks without set_index() and unstack() is a bug:
    it is raised, not hidden by these making the dataset again or by their
    warning."""
    import types

    from xradio.measurement_set._utils._msv2._tables import read as read_module

    def fail(xds, key_dims):
        raise IndexError("index 7 is out of bounds")

    warnings = []
    logger = types.SimpleNamespace(warning=warnings.append)
    monkeypatch.setattr(read_module, "xradio_logger", lambda: logger)
    monkeypatch.setattr(read_module, fast_path, fail)
    xds = phase_cal_sparse_rows_xds("missing")

    with pytest.raises(IndexError, match="index 7 is out of bounds"):
        read_module.redimension_ms_subtable(xds, "PHASE_CAL")
    assert not warnings


@pytest.mark.parametrize(
    "fast_path", ["_unstack_full_product", "_unstack_sparse_product"]
)
def test_redimension_ms_subtable_fast_path_out_of_memory(fast_path, monkeypatch):
    """Arrays too large for memory in an unstack without set_index() and
    unstack() leave the sub-table to these, which need as much memory (and
    warn if they cannot have it)."""
    import xarray as xr

    from xradio.measurement_set._utils._msv2._tables import read as read_module

    def out_of_memory(xds, key_dims):
        raise MemoryError("Unable to allocate 566. TiB")

    xds = phase_cal_sparse_rows_xds("missing")
    expected, _ = unstacked_by_set_index(xds, "PHASE_CAL", monkeypatch)
    monkeypatch.setattr(read_module, fast_path, out_of_memory)
    res = read_module.redimension_ms_subtable(xds, "PHASE_CAL")

    assert "row" not in expected.dims
    xr.testing.assert_identical(res, expected)


def test_is_ephem_subtable_ms(ms_minimal_required):
    from xradio.measurement_set._utils._msv2._tables.read import is_ephem_subtable

    res = is_ephem_subtable(ms_minimal_required.fname)
    assert res is False


def test_add_ephemeris_vars(ms_minimal_required):
    import xarray as xr

    from xradio.measurement_set._utils._msv2._tables.read import add_ephemeris_vars

    # would need an ephem_xds fixture
    ephem_xds = xr.Dataset(data_vars={"MJD": ("row", np.array([]))})
    res = add_ephemeris_vars(
        Path(ms_minimal_required.fname) / "FIELD" / "EPHEM0_f0.tab", ephem_xds
    )
    assert res
    assert all(
        [xvar in res.data_vars for xvar in ["ephemeris_row_id", "ephemeris_id", "time"]]
    )


def test_is_nested_ms_empty():
    from xradio.measurement_set._utils._msv2._tables.read import is_nested_ms

    with pytest.raises(KeyError, match="other"):
        res = is_nested_ms({})
        assert res is False


def test_is_nested_ms_ant(ms_minimal_required):
    from xradio.measurement_set._utils._msv2._tables.read import (
        extract_table_attributes,
        is_nested_ms,
    )

    ctds_attrs = extract_table_attributes(ms_minimal_required.fname)
    attrs = {"other": {"msv2": {"ctds_attrs": ctds_attrs}}}

    res = is_nested_ms(attrs)
    assert res is True


def test_is_nested_ms_ms_min(ms_minimal_required):
    from xradio.measurement_set._utils._msv2._tables.read import (
        extract_table_attributes,
        is_nested_ms,
    )

    ctds_attrs = extract_table_attributes(ms_minimal_required.fname)
    attrs = {"other": {"msv2": {"ctds_attrs": ctds_attrs}}}

    res = is_nested_ms(attrs)
    assert res is True


def test_load_generic_table_antenna(ms_minimal_required):
    import xarray as xr

    from xradio.measurement_set._utils._msv2._tables.read import load_generic_table

    res = load_generic_table(ms_minimal_required.fname, "ANTENNA")
    assert res
    assert type(res) is xr.Dataset
    assert all([dim in res.dims for dim in ["row", "dim_1"]])


def test_load_generic_table_feed(ms_minimal_required):
    import xarray as xr

    from xradio.measurement_set._utils._msv2._tables.read import load_generic_table

    res = load_generic_table(ms_minimal_required.fname, "FEED")
    assert res
    assert type(res) is xr.Dataset
    assert all(
        [
            dim in res.dims
            for dim in ["ANTENNA_ID", "SPECTRAL_WINDOW_ID", "dim_1", "dim_2", "dim_3"]
        ]
    )


def test_load_generic_table_polarization(ms_minimal_required):
    import xarray as xr

    from xradio.measurement_set._utils._msv2._tables.read import load_generic_table

    res = load_generic_table(ms_minimal_required.fname, "POLARIZATION")
    assert res
    assert type(res) is xr.Dataset
    assert all([dim in res.dims for dim in ["row", "dim_1", "dim_2"]])


@pytest.mark.parametrize(
    "input_name, expected_additional_columns",
    [
        (
            "ms_minimal_required",
            ["NUM_LINES", "TRANSITION", "REST_FREQUENCY", "SYSVEL"],
        ),
        ("ms_minimal_misbehaved", []),
    ],
)
def test_load_generic_table_source(input_name, expected_additional_columns, request):
    import xarray as xr

    from xradio.measurement_set._utils._msv2._tables.read import load_generic_table

    fixture = request.getfixturevalue(input_name)
    input_path = fixture.fname

    res = load_generic_table(input_path, "SOURCE")
    assert res
    assert type(res) is xr.Dataset
    assert all(
        [
            dim in res.dims
            for dim in [
                "SOURCE_ID",
                "TIME",
                "SPECTRAL_WINDOW_ID",
                "dim_1",
                "dim_2",
                "dim_3",
            ]
        ]
    )
    assert all(
        [
            xvar in res.data_vars
            for xvar in ["NAME", "CALIBRATION_GROUP", "DIRECTION", "PROPER_MOTION"]
            + expected_additional_columns
        ]
    )


def test_load_generic_table_state(ms_minimal_required):
    import xarray as xr

    from xradio.measurement_set._utils._msv2._tables.read import load_generic_table

    res = load_generic_table(ms_minimal_required.fname, "STATE")
    assert res
    assert type(res) is xr.Dataset
    assert all([dim in res.dims for dim in ["row"]])
    assert all(
        [
            xvar in res.data_vars
            for xvar in ["CAL", "LOAD", "SIG", "SUB_SCAN", "OBS_MODE"]
        ]
    )


def test_load_generic_table_pointing(ms_minimal_required):
    import xarray as xr

    from xradio.measurement_set._utils._msv2._tables.read import load_generic_table

    res = load_generic_table(ms_minimal_required.fname, "POINTING")
    assert res
    assert type(res) is xr.Dataset
    assert all([dim in res.dims for dim in ["TIME", "ANTENNA_ID", "dim_1", "dim_2"]])
    assert all(
        [
            xvar in res.data_vars
            for xvar in [
                "DIRECTION",
                "INTERVAL",
                "NAME",
                "NUM_POLY",
                "TARGET",
                "TIME_ORIGIN",
                "TRACKING",
            ]
        ]
    )


def test_load_generic_table_ephem(ms_minimal_required):
    import xarray as xr

    from xradio.measurement_set._utils._msv2._tables.read import load_generic_table

    res = load_generic_table(ms_minimal_required.fname, "FIELD/EPHEM0_FIELDNAME.tab")
    exp_attrs = {
        "other": {
            "msv2": {
                "bad_cols": [],
                "ctds_attrs": {
                    "column_descriptions": {
                        "MJD": {
                            "valueType": "double",
                            "dataManagerType": "StandardStMan",
                            "dataManagerGroup": "StandardStMan",
                            "option": 0,
                            "maxlen": 0,
                            "comment": "comment...",
                            "keywords": {
                                "QuantumUnits": ["s"],
                                "MEASINFO": {"type": "epoch", "Ref": "bogus MJD"},
                            },
                        }
                    },
                    "info": {"readme": "", "subType": "", "type": ""},
                },
            }
        }
    }
    assert isinstance(res, xr.Dataset)
    assert all([dim in res.dims for dim in ["ephemeris_row_id", "ephemeris_id"]])
    assert "time" in res.data_vars
    assert res.data_vars["time"].size == 1
    for key, val in exp_attrs["other"]["msv2"].items():
        key in res.attrs["other"]["msv2"] and val == res.attrs["other"]["msv2"][key]


def test_load_generic_table_weather(ms_minimal_required):
    import xarray as xr

    from xradio.measurement_set._utils._msv2._tables.read import load_generic_table

    res = load_generic_table(ms_minimal_required.fname, "WEATHER")
    assert res
    assert type(res) is xr.Dataset
    assert all([dim in res.dims for dim in ["ANTENNA_ID", "TIME"]])
    assert all([var in res.data_vars for var in ["H2O"]])


def test_load_generic_cols_state(ms_minimal_required):
    import xarray as xr

    from xradio.measurement_set._utils._msv2._tables.read import load_generic_cols
    from xradio.measurement_set._utils._msv2._tables.table_query import open_table_ro

    subt_state = str(Path(ms_minimal_required.fname) / "STATE")
    with open_table_ro(subt_state) as tb_tool:
        ignore_cols = ["FLAG_ROW"]
        res = load_generic_cols(
            ms_minimal_required.fname, tb_tool, timecols=["TIME"], ignore=ignore_cols
        )
        assert res
        assert isinstance(res, tuple)
        assert res[0] == {}
        assert all([col not in res[1] for col in ignore_cols])
        assert all(
            [var in res[1] for var in ["LOAD", "OBS_MODE", "REF", "SIG", "SUB_SCAN"]]
        )
        assert all([isinstance(val, xr.DataArray) for val in res[1].values()])


def test_load_generic_cols_spw(ms_minimal_required):
    import xarray as xr

    from xradio.measurement_set._utils._msv2._tables.read import load_generic_cols
    from xradio.measurement_set._utils._msv2._tables.table_query import open_table_ro

    subt_state = str(Path(ms_minimal_required.fname) / "SPECTRAL_WINDOW")
    with open_table_ro(subt_state) as tb_tool:
        ignore_cols = ["FLAG_ROW"]
        res = load_generic_cols(
            ms_minimal_required.fname, tb_tool, timecols=["TIME"], ignore=ignore_cols
        )
        assert res
        assert isinstance(res, tuple)
        assert res[0] == {}
        assert all([col not in res[1] for col in ignore_cols])
        expected_vars = [
            "CHAN_FREQ",
            "REF_FREQUENCY",
            "EFFECTIVE_BW",
            "RESOLUTION",
            "FREQ_GROUP",
            "FREQ_GROUP_NAME",
            "IF_CONV_CHAIN",
            "NAME",
            "NET_SIDEBAND",
            "NUM_CHAN",
            "TOTAL_BANDWIDTH",
        ]
        assert all([var in res[1] for var in expected_vars])
        assert all([isinstance(val, xr.DataArray) for val in res[1].values()])


def test_read_flat_col_chunk_time(ms_minimal_required):
    from xradio.measurement_set._utils._msv2._tables.read import read_flat_col_chunk

    res = read_flat_col_chunk(ms_minimal_required.fname, "TIME", (10,), [0, 1, 5], 0, 0)
    assert isinstance(res, np.ndarray)
    assert res.shape == (3,)
    assert np.all(res >= 1e9)


def test_read_flat_col_chunk_sigma(ms_minimal_required):
    from xradio.measurement_set._utils._msv2._tables.read import read_flat_col_chunk

    npols = ms_minimal_required.descr["npols"]
    res = read_flat_col_chunk(
        ms_minimal_required.fname, "SIGMA", (10, npols), [4, 5, 8, 9], 0, 0
    )
    assert isinstance(res, np.ndarray)
    assert res.shape == (4, npols)
    assert np.all(res == 1)


def test_read_flat_col_chunk_flag(ms_minimal_required):
    from xradio.measurement_set._utils._msv2._tables.read import read_flat_col_chunk

    npols = ms_minimal_required.descr["npols"]
    nchans = ms_minimal_required.descr["nchans"]
    res = read_flat_col_chunk(
        ms_minimal_required.fname, "FLAG", (10, nchans, npols), [0, 1, 2], 0, 0
    )
    assert isinstance(res, np.ndarray)
    assert res.shape == (3, nchans, npols)
    assert np.all(~res)


DDI0_PARTITION = {"DATA_DESC_ID": [0], "OBS_MODE": ["scan_intent#subscan_intent"]}


def _ddi0_main_rows(main_tb, max_elems=None):
    """The DDI 0 partition rows of an MS and their time / baseline indices."""
    from xradio.measurement_set._utils._msv2._tables.read_rows import MainTableRows
    from xradio.measurement_set._utils._msv2.conversion import calc_indx_for_row_split
    from xradio.measurement_set._utils._msv2.partition_queries import (
        partition_main_rows,
    )

    kwargs = {} if max_elems is None else {"max_elems": max_elems}
    main_rows = MainTableRows(
        main_tb, partition_main_rows(main_tb, DDI0_PARTITION), **kwargs
    )
    tidxs, bidxs, ant1, _ant2, utime = calc_indx_for_row_split(main_rows)
    return main_rows, tidxs, bidxs, (len(utime), len(ant1))


@pytest.mark.parametrize(
    "col", ["DATA", "FLAG", "UVW", "TIME_CENTROID", "EXPOSURE", "WEIGHT", "SIGMA"]
)
def test_read_col_conversion_numpy_matches_taql_reference(
    ms_minimal_required, col, taql_main_reference
):
    """The row reads give exactly the values of a TaQL selection's getcol
    (same dtype, pads and grid), also with tiny read calls."""
    from xradio.measurement_set._utils._msv2._tables.read import (
        read_col_conversion_numpy,
    )
    from xradio.measurement_set._utils._msv2._tables.table_query import open_table_ro

    fname = ms_minimal_required.fname
    try:
        expected = taql_main_reference(fname, DDI0_PARTITION, col)
    except RuntimeError:
        expected = None  # e.g. undefined WEIGHT cells: the column is skipped

    with open_table_ro(fname) as main_tb:
        for max_elems in (2**26, 5):
            main_rows, tidxs, bidxs, cshape = _ddi0_main_rows(main_tb, max_elems)
            if expected is None:
                with pytest.raises(RuntimeError):
                    read_col_conversion_numpy(main_rows, col, cshape, tidxs, bidxs)
                continue
            data = read_col_conversion_numpy(main_rows, col, cshape, tidxs, bidxs)
            assert data.dtype == expected.dtype
            assert data.shape == expected.shape
            # bit-identical, including the NaN pads of the missing cells
            assert data.tobytes() == expected.tobytes()


@pytest.mark.parametrize("time_chunksize", [1, 7, 1000])
@pytest.mark.parametrize("col", ["DATA", "FLAG"])
def test_read_col_conversion_dask_matches_numpy(
    ms_minimal_required, col, time_chunksize
):
    import dask.array as da

    from xradio.measurement_set._utils._msv2._tables.read import (
        read_col_conversion_dask,
        read_col_conversion_numpy,
    )
    from xradio.measurement_set._utils._msv2._tables.table_query import open_table_ro

    fname = ms_minimal_required.fname
    with open_table_ro(fname) as main_tb:
        main_rows, tidxs, bidxs, cshape = _ddi0_main_rows(main_tb)
        expected = read_col_conversion_numpy(main_rows, col, cshape, tidxs, bidxs)
        lazy = read_col_conversion_dask(
            main_rows, col, cshape, tidxs, bidxs, time_chunksize
        )
        assert isinstance(lazy, da.Array)
        assert (
            lazy.chunks[0] == da.core.normalize_chunks(time_chunksize, (cshape[0],))[0]
        )
        assert lazy.chunks[1:] == tuple((n,) for n in expected.shape[1:])
        data = lazy.compute(scheduler="synchronous")
    assert data.dtype == expected.dtype
    # missing cells padded as in the numpy path (FLAG False, NaN visibilities)
    assert data.tobytes() == expected.tobytes()


def _graph_arrays(obj, found=None, visited=None, depth=0):
    """numpy arrays (by base array id) reachable from a dask graph's values."""
    found = {} if found is None else found
    visited = set() if visited is None else visited
    if depth > 12 or id(obj) in visited:
        return found
    visited.add(id(obj))
    if isinstance(obj, np.ndarray):
        base = obj
        while isinstance(base.base, np.ndarray):
            base = base.base
        found[id(base)] = base
        return found
    if isinstance(obj, dict):
        children = list(obj.values())
    elif isinstance(obj, list | tuple | set):
        children = list(obj)
    elif isinstance(obj, str | bytes | int | float | type(None)):
        return found
    else:
        children = [
            getattr(obj, slot)
            for slot in getattr(type(obj), "__slots__", ())
            if hasattr(obj, slot)
        ] + [
            getattr(obj, attr)
            for attr in ("args", "kwargs", "value")
            if hasattr(obj, attr)
        ]
    for child in children:
        _graph_arrays(child, found, visited, depth + 1)
    return found


def test_read_col_conversion_dask_shares_row_indices(ms_minimal_required):
    """
    parallel_mode="time": the blocks of all large columns share one graph key
    with the partition's row / time / baseline indices; the graphs hold no
    per-block or per-column copies of them (that was 16 bytes per row and
    column, kept until to_zarr returns).
    """
    import dask

    from xradio.measurement_set._utils._msv2._tables.read import (
        read_col_conversion_dask,
    )
    from xradio.measurement_set._utils._msv2._tables.read_rows import TimeChunkRows
    from xradio.measurement_set._utils._msv2._tables.table_query import open_table_ro

    fname = ms_minimal_required.fname
    with open_table_ro(fname) as main_tb:
        main_rows, tidxs, bidxs, cshape = _ddi0_main_rows(main_tb)
        lazy = {
            col: read_col_conversion_dask(main_rows, col, cshape, tidxs, bidxs, 2)
            for col in ("DATA", "FLAG")
        }
        # the partition's own index arrays (by base array, as _graph_arrays)
        held = set(_graph_arrays([main_rows.rows, tidxs, bidxs]))
        found = {}
        for array in lazy.values():
            graph = dict(array.__dask_graph__())
            shared = [
                value
                for key, value in graph.items()
                if isinstance(key, str) and key.startswith("TimeChunkRows")
            ]
            assert len(shared) == 1
            _graph_arrays(graph, found)
        keys = [set(dict(array.__dask_graph__())) for array in lazy.values()]
        shared_keys = {
            k for k in keys[0] & keys[1] if str(k).startswith("TimeChunkRows")
        }
        assert len(shared_keys) == 1  # one key for both columns
        extra = sum(a.nbytes for k, a in found.items() if k not in held)
        n_chunks = len(lazy["DATA"].chunks[0])
        # chunk bounds only (+ 8 bytes per row for rows not in time order)
        assert extra <= 16 * (n_chunks + 1) + 8 * main_rows.nrows()
        chunk_rows = main_rows.time_chunk_rows(
            tidxs, bidxs, lazy["DATA"].chunks[0], cshape[1]
        )
        assert isinstance(chunk_rows, TimeChunkRows)
        if chunk_rows.order is None:
            assert extra <= 16 * (n_chunks + 1)
        computed = dask.compute(*lazy.values(), scheduler="threads", num_workers=2)
    assert all(isinstance(value, np.ndarray) for value in computed)


# --- sub-table cache --------------------------------------------------------------


def _assert_xds_bit_identical(a, b):
    """Same variables (and order), dims, dtypes, bits, indexes and attrs."""
    assert list(a.variables) == list(b.variables)
    assert dict(a.sizes) == dict(b.sizes)
    assert set(a.xindexes) == set(b.xindexes)
    assert repr(a.attrs) == repr(b.attrs)
    for name, var_a in a.variables.items():
        var_b = b.variables[name]
        assert var_a.dims == var_b.dims, name
        assert var_a.dtype == var_b.dtype, name
        if var_a.dtype == object:
            np.testing.assert_array_equal(var_a.values, var_b.values, err_msg=name)
        else:
            assert (
                np.ascontiguousarray(var_a.values).tobytes()
                == np.ascontiguousarray(var_b.values).tobytes()
            ), name
        assert repr(var_a.attrs) == repr(var_b.attrs), name


def _load_both_ways(path, tname, **kwargs):
    """load_generic_table without and with an active sub-table cache (twice: the
    second call of a memoized table is a memo hit)."""
    from xradio.measurement_set._utils._msv2._tables.read import load_generic_table
    from xradio.measurement_set._utils._msv2._tables.subtable_cache import (
        SubtableCache,
        activate_subtable_cache,
    )

    def load():
        try:
            return load_generic_table(path, tname, **kwargs)
        except Exception as exc:
            return f"{type(exc).__name__}: {exc}"

    expected = load()
    cache = SubtableCache()
    with activate_subtable_cache(cache):
        actual = [load(), load()]
    return expected, actual, cache


@pytest.mark.parametrize(
    "ms_fixture", ["ms_minimal_required", "ms_minimal_misbehaved", "ms_empty_complete"]
)
def test_load_generic_table_cached_identical(ms_fixture, request):
    """Every sub-table of the generated MSs (incl. misbehaving, variable-shape
    columns) loads identically with the vectorized loader and the memo."""
    from xradio.measurement_set._utils._msv2.subtables import subt_rename_ids

    fname = request.getfixturevalue(ms_fixture).fname
    tnames = sorted(
        str(p.parent.relative_to(fname)) for p in Path(fname).glob("*/table.dat")
    ) + sorted(
        str(p.parent.relative_to(fname))
        for p in Path(fname).glob("FIELD/EPHEM*/table.dat")
    )
    assert tnames
    for tname in tnames:
        kwargs = {}
        if tname in subt_rename_ids:
            kwargs["rename_ids"] = subt_rename_ids[tname]
        if tname in ("POINTING", "SYSCAL", "WEATHER", "PHASE_CAL"):
            kwargs["timecols"] = ["TIME"]
        if "EPHEM" in tname:
            kwargs["timecols"] = ["MJD"]
        expected, actual, _ = _load_both_ways(fname, tname, **kwargs)
        for result in actual:
            if isinstance(expected, str):
                assert result == expected, tname
            else:
                _assert_xds_bit_identical(expected, result)


@pytest.fixture(scope="module")
def generic_cols_table(tmp_path_factory):
    """
    A table with the column kinds load_generic_cols handles: scalars of every
    value type (tables.row() gives Python scalars), fixed and variable-shape
    arrays, undefined cells, string arrays, an IncrementalStMan and a
    TiledShapeStMan array.
    """
    from xradio._utils._casacore.backend import tables

    path = str(tmp_path_factory.mktemp("generic_cols") / "GENERIC")
    nrows = 12
    desc = tables.maketabdesc(
        [
            tables.makescacoldesc("ANTENNA_ID", 0),
            tables.makescacoldesc("TIME", 0.0),
            tables.makescacoldesc("S_FLOAT", 0.0, valuetype="float"),
            tables.makescacoldesc("S_SHORT", 0, valuetype="short"),
            tables.makescacoldesc("S_UCHAR", 0, valuetype="uchar"),
            tables.makescacoldesc("S_BOOL", False),
            tables.makescacoldesc("S_COMPLEX", 0j, valuetype="complex"),
            tables.makescacoldesc("S_STRING", ""),
            tables.makearrcoldesc("A_FIXED", 0.0, shape=[2, 3], valuetype="float"),
            tables.makearrcoldesc("A_VAR", 0.0, ndim=1),
            tables.makearrcoldesc("A_UNDEF", 0.0, ndim=1),
            tables.makearrcoldesc("A_STRING", "", ndim=1),
            tables.makearrcoldesc(
                "A_ISM",
                0,
                ndim=1,
                valuetype="int",
                datamanagertype="IncrementalStMan",
                datamanagergroup="ISM",
            ),
            tables.makearrcoldesc(
                "A_TSM",
                0j,
                ndim=2,
                valuetype="complex",
                datamanagertype="TiledShapeStMan",
                datamanagergroup="TSM",
            ),
        ]
    )
    rng = np.random.default_rng(7)
    with tables.table(path, desc, nrow=nrows, readonly=False, ack=False) as tb:
        tb.putcol("ANTENNA_ID", np.arange(nrows, dtype=np.int32) % 3)
        tb.putcol("TIME", 5e9 + np.arange(nrows) * 1.5)
        tb.putcol("S_FLOAT", rng.normal(size=nrows).astype(np.float32))
        tb.putcol("S_SHORT", np.arange(nrows, dtype=np.int16) - 5)
        tb.putcol("S_UCHAR", np.arange(nrows, dtype=np.uint8) + 200)
        tb.putcol("S_BOOL", rng.random(nrows) < 0.5)
        tb.putcol("S_COMPLEX", (rng.normal(size=nrows) + 1j).astype(np.complex64))
        tb.putcol("S_STRING", np.array([f"name{'x' * (r % 4)}" for r in range(nrows)]))
        tb.putcol("A_FIXED", rng.normal(size=(nrows, 2, 3)).astype(np.float32))
        for row in range(nrows):
            tb.putcell("A_VAR", row, rng.normal(size=2 + row % 3))
            if row % 4:
                tb.putcell("A_UNDEF", row, rng.normal(size=3))
            tb.putcell("A_STRING", row, np.array(["a", f"b{row}"]))
            tb.putcell("A_ISM", row, np.full(2, row // 4, dtype=np.int32))
            tb.putcell("A_TSM", row, np.full((2, 2), row + 1j, dtype=np.complex64))
    return path


@pytest.mark.parametrize(
    "where", [None, "where ANTENNA_ID IN [1, 2]", "where ROWID() IN [0, 3, 7]"]
)
def test_load_generic_cols_vectorized_matches_row_loader(generic_cols_table, where):
    from xradio.measurement_set._utils._msv2._tables.read import (
        load_generic_cols,
        load_generic_cols_vectorized,
    )
    from xradio.measurement_set._utils._msv2._tables.table_query import (
        open_query,
        open_table_ro,
    )

    with open_table_ro(generic_cols_table) as gtable:
        with open_query(gtable, f"select * from $gtable {where or ''}") as tb_tool:
            expected = load_generic_cols(
                generic_cols_table, tb_tool, ["TIME"], ["S_UCHAR"]
            )
            actual = load_generic_cols_vectorized(
                generic_cols_table, tb_tool, ["TIME"], ["S_UCHAR"]
            )
    for exp, act in zip(expected, actual, strict=True):
        assert list(exp) == list(act)  # same variables, same order
        for name in exp:
            assert exp[name].dims == act[name].dims, name
            assert exp[name].dtype == act[name].dtype, name
            np.testing.assert_array_equal(exp[name].values, act[name].values)
    assert "S_UCHAR" not in actual[1]
    assert actual[1]["S_FLOAT"].dtype == np.float64  # as tables.row() gives it
    assert actual[1]["S_SHORT"].dtype == np.int64
    assert actual[1]["A_FIXED"].dtype == np.float32


def test_getcol_as_tablerow_stack_falls_back_to_rows(generic_cols_table):
    """Columns that getcol cannot give as row() would (varying shape, undefined
    cells, string arrays, tiled storage) are left to tables.row()."""
    from xradio.measurement_set._utils._msv2._tables.read import (
        find_loadable_cols,
        getcol_as_tablerow_stack,
    )
    from xradio.measurement_set._utils._msv2._tables.table_query import open_table_ro

    with open_table_ro(generic_cols_table) as tb_tool:
        storage = {
            col: dm["TYPE"]
            for dm in tb_tool.getdminfo().values()
            for col in dm["COLUMNS"]
        }
        vectorized = {
            col: getcol_as_tablerow_stack(tb_tool, col, col_type, storage.get(col))
            is not None
            for col, col_type in find_loadable_cols(tb_tool, []).items()
        }
    assert {col for col, ok in vectorized.items() if not ok} == {
        "A_VAR",
        "A_UNDEF",
        "A_STRING",
        "A_TSM",
    }


class _ReadCallSpy:
    """Table proxy recording the elements read by every getcol / getcolnp call."""

    def __init__(self, tb):
        self._tb = tb
        self.calls = []

    def __getattr__(self, name):
        return getattr(self._tb, name)

    def getcol(self, col, *args, **kwargs):
        values = self._tb.getcol(col, *args, **kwargs)
        size = len(values) if isinstance(values, list) else np.asarray(values).size
        self.calls.append(("getcol", col, args, size))
        return values

    def getcolnp(self, col, out, *args):
        self.calls.append(("getcolnp", col, args, out.size))
        return self._tb.getcolnp(col, out, *args)


@pytest.mark.parametrize("max_elems", [None, 7, 1])
@pytest.mark.parametrize("where", [None, "where ANTENNA_ID IN [1, 2]"])
def test_load_generic_cols_vectorized_reads_are_bounded(
    generic_cols_table, max_elems, where, monkeypatch
):
    """
    Every column read of the vectorized loader covers at most
    SUBTABLE_READ_MAX_ELEMS elements (python-casacore #130; at least one row),
    with a range (never one unbounded whole-column getcol), and the result
    is still that of the row() loader.
    """
    from xradio.measurement_set._utils._msv2._tables import read as read_module
    from xradio.measurement_set._utils._msv2._tables.table_query import (
        open_query,
        open_table_ro,
    )

    if max_elems is not None:
        monkeypatch.setattr(read_module, "SUBTABLE_READ_MAX_ELEMS", max_elems)
    limit = read_module.SUBTABLE_READ_MAX_ELEMS
    with open_table_ro(generic_cols_table) as gtable:
        with open_query(gtable, f"select * from $gtable {where or ''}") as tb_tool:
            expected = read_module.load_generic_cols(
                generic_cols_table, tb_tool, ["TIME"], ["S_UCHAR"]
            )
            spy = _ReadCallSpy(tb_tool)
            actual = read_module.load_generic_cols_vectorized(
                generic_cols_table, spy, ["TIME"], ["S_UCHAR"]
            )
            nrows = tb_tool.nrows()
    for exp, act in zip(expected, actual, strict=True):
        assert list(exp) == list(act)
        for name in exp:
            assert exp[name].dtype == act[name].dtype, name
            np.testing.assert_array_equal(exp[name].values, act[name].values)
    assert spy.calls
    for kind, col, args, size in spy.calls:
        assert len(args) >= 2, (kind, col, args)  # startrow, nrow given
        assert args[1] < nrows or nrows == 1, (kind, col, args)  # not all rows
        # at most max_elems elements, or one row
        assert size <= limit or args[1] == 1, (kind, col, args, size)


def test_getcol_as_tablerow_stack_raises_memory_error(generic_cols_table, monkeypatch):
    """A MemoryError is not turned into a row() read (which needs more memory)."""
    from xradio.measurement_set._utils._msv2._tables import read as read_module
    from xradio.measurement_set._utils._msv2._tables.table_query import open_table_ro

    def fail(*args, **kwargs):
        raise MemoryError("no memory")

    monkeypatch.setattr(read_module, "read_column_rows", fail)
    with open_table_ro(generic_cols_table) as tb_tool:
        for col, col_type, manager in (
            ("TIME", "double", "StandardStMan"),
            ("A_FIXED", "float", "StandardStMan"),
        ):
            with pytest.raises(MemoryError):
                read_module.getcol_as_tablerow_stack(tb_tool, col, col_type, manager)
    with pytest.raises(MemoryError):
        read_module.load_sorted_column(generic_cols_table, "TIME")

    def other_error(*args, **kwargs):
        raise RuntimeError("cannot read")

    monkeypatch.setattr(read_module, "read_column_rows", other_error)
    assert read_module.load_sorted_column(generic_cols_table, "TIME") is None
    with open_table_ro(generic_cols_table) as tb_tool:
        assert (
            read_module.getcol_as_tablerow_stack(
                tb_tool, "TIME", "double", "StandardStMan"
            )
            is None
        )


def test_load_generic_table_memoized(ms_minimal_required):
    """Memoized sub-tables are loaded once per cache, other tables every time."""
    expected, actual, cache = _load_both_ways(ms_minimal_required.fname, "ANTENNA")
    for result in actual:
        _assert_xds_bit_identical(expected, result)
    assert cache.stats["memo_misses"] == 1 and cache.stats["memo_hits"] == 1
    actual[0]["POSITION"].values[:] = 0  # callers own their copies
    _assert_xds_bit_identical(expected, actual[1])

    _, _, cache = _load_both_ways(ms_minimal_required.fname, "POINTING")
    assert cache.stats["memo_misses"] == 0 and cache.stats["memo_hits"] == 0


def test_load_generic_table_memo_of_selections(ms_minimal_required):
    """A memoized sub-table loaded with a selection is memoized by selection."""
    from xradio.measurement_set._utils._msv2._tables.read import load_generic_table
    from xradio.measurement_set._utils._msv2._tables.subtable_cache import (
        SubtableCache,
        activate_subtable_cache,
    )

    fname = ms_minimal_required.fname
    selections = [{"rows": 0}, {"rows": 1}, {"select": {"ANTENNA_ID": 1}}]
    expected = [load_generic_table(fname, "FEED", **kwargs) for kwargs in selections]
    assert not expected[0].identical(expected[1])
    cache = SubtableCache()
    with activate_subtable_cache(cache):
        for _ in range(2):
            for kwargs, xds in zip(selections, expected, strict=True):
                actual = load_generic_table(fname, "FEED", **kwargs)
                _assert_xds_bit_identical(xds, actual)
    assert cache.stats["memo_misses"] == 3 and cache.stats["memo_hits"] == 3


@pytest.mark.parametrize(
    "rows, select, expected",
    [
        (None, None, ()),
        (None, {}, ()),
        (2, None, (("ROWID()", (2,)),)),
        (np.array([0, 2, 3], dtype=np.int32), None, (("ROWID()", (0, 2, 3)),)),
        (
            [3, 1],
            {"ANTENNA_ID": np.array([1, -1]), "SPECTRAL_WINDOW_ID": np.uint8(0)},
            (
                ("ROWID()", (3, 1)),
                ("ANTENNA_ID", (1, -1)),
                ("SPECTRAL_WINDOW_ID", (0,)),
            ),
        ),
        ([], {"FEED_ID": np.array([], dtype=int)}, (("ROWID()", ()), ("FEED_ID", ()))),
    ],
)
def test_selection_terms(rows, select, expected):
    """The terms of a selection: Python ints, in the order given."""
    from xradio.measurement_set._utils._msv2._tables.read import _selection_terms

    terms = _selection_terms(rows, select)
    assert terms == expected
    assert all(type(value) is int for _, values in terms for value in values)


@pytest.mark.parametrize(
    "rows, select",
    [([1.5], None), (None, {"ANTENNA_ID": ["1"]}), (None, {"S_BOOL": True})],
)
def test_selection_terms_not_integers(rows, select):
    from xradio.measurement_set._utils._msv2._tables.read import _selection_terms

    with pytest.raises(TypeError, match="are not integers"):
        _selection_terms(rows, select)


@pytest.mark.parametrize(
    "taql_where, terms, antenna_id_col, expected",
    [
        (None, (), "ANTENNA_ID", ""),
        ("where TIME > 3", (), "ANTENNA_ID", "where TIME > 3"),
        (None, (("ROWID()", (0, 2)),), "ANTENNA_ID", "where (ROWID() IN [0,2])"),
        (
            "where TIME >= 1 AND TIME <= 2",
            (("ANTENNA_ID", (1, -1)), ("SPECTRAL_WINDOW_ID", (0,))),
            "ANTENNA_ID",
            "where TIME >= 1 AND TIME <= 2 AND (ANTENNA_ID IN [1,-1])"
            " AND (SPECTRAL_WINDOW_ID IN [0])",
        ),
        (
            None,
            (("ANTENNA_ID", (1, 3)), ("NS_WX_STATION_ID", (3,))),
            "NS_WX_STATION_ID",
            "where (NS_WX_STATION_ID IN [1,3]) AND (NS_WX_STATION_ID IN [3])",
        ),
    ],
)
def test_taql_where(taql_where, terms, antenna_id_col, expected):
    """The TaQL where of a selection."""
    from xradio.measurement_set._utils._msv2._tables.read import _taql_where

    assert _taql_where(taql_where, terms, antenna_id_col) == expected


def _load_selected_and_with_taql(monkeypatch, path, tname, **kwargs):
    """load_generic_table with a cache of two partitions: rows selected in
    memory (and how many selections were), and read with TaQL."""
    from xradio.measurement_set._utils._msv2._tables import read as read_module
    from xradio.measurement_set._utils._msv2._tables.subtable_cache import (
        SubtableCache,
        activate_subtable_cache,
    )

    def load():
        cache = SubtableCache(n_partitions=2)
        with activate_subtable_cache(cache):
            try:
                xds = read_module.load_generic_table(path, tname, **kwargs)
            except Exception as exc:
                xds = f"{type(exc).__name__}: {exc}"
        return xds, cache.stats["rows_selected"]

    selected = load()
    with monkeypatch.context() as patch:
        patch.setattr(read_module, "_load_selected_rows", lambda *args: None)
        with_taql = load()
    assert with_taql[1] == 0
    return selected, with_taql[0]


@pytest.mark.parametrize("ignore", [[], ["S_UCHAR", "A_STRING"]])
@pytest.mark.parametrize(
    "selection, expected_rows",
    [
        ({}, list(range(12))),
        ({"rows": 5}, [5]),
        ({"rows": 40}, []),
        ({"rows": [0, 4, 8]}, [0, 4, 8]),  # S_STRING values of one length
        ({"rows": [7, 1, 3, 3]}, [1, 3, 7]),
        ({"rows": [0, 3]}, [0, 3]),  # A_VAR cells of one shape
        ({"rows": [1, 2, 3]}, [1, 2, 3]),  # A_UNDEF cells all defined
        ({"rows": [1, 2, 4, 5, 7], "select": {"ANTENNA_ID": [1, 2]}}, [1, 2, 4, 5, 7]),
        ({"rows": [0, 1, 2, 3], "select": {"ANTENNA_ID": [2, 0]}}, [0, 2, 3]),
        ({"select": {"ANTENNA_ID": 7}}, []),
        ({"select": {"ANTENNA_ID": [2, 0], "S_SHORT": [-5, 0, 3]}}, [0, 5, 8]),
    ],
)
def test_load_generic_table_selects_rows_in_memory(
    generic_cols_table, selection, expected_rows, ignore, monkeypatch
):
    """
    With a sub-table cache, the rows of a selection are taken from the table
    read whole: the dataset of the TaQL selection (string itemsizes, padding
    and undefined cells of the selected rows, dtypes, attrs).
    """
    import os

    path, name = os.path.split(generic_cols_table)
    (actual, n_selected), expected = _load_selected_and_with_taql(
        monkeypatch, path, name, timecols=["TIME"], ignore=ignore, **selection
    )
    assert n_selected == 1
    _assert_xds_bit_identical(expected, actual)
    if expected_rows:
        assert (actual["S_SHORT"].values + 5).tolist() == expected_rows
    else:
        assert not actual.variables


@pytest.mark.parametrize(
    "selection, ignore, expected_rows",
    [
        ({"select": {"ANTENNA_ID": [1]}}, ["ANTENNA_ID"], [1, 4, 7, 10]),  # not loaded
        ({"select": {"S_FLOAT": 1}}, [], []),  # not a column of integers
        ({"select": {"S_BOOL": 1}}, [], "where (S_BOOL IN [1])"),  # (a TaQL error)
        ({"taql_where": " where (TIME > 5e9)"}, [], list(range(1, 12))),
        (
            {"taql_where": "where TIME > 5e9", "select": {"ANTENNA_ID": [1]}},
            [],
            [1, 4, 7, 10],
        ),
    ],
)
def test_load_generic_table_selection_with_taql(
    generic_cols_table, selection, ignore, expected_rows, monkeypatch
):
    """Selections that cannot be made in memory, and those with a TaQL where,
    are read with TaQL: the rows they select (or the error of the TaQL where)."""
    import os

    path, name = os.path.split(generic_cols_table)
    (actual, n_selected), expected = _load_selected_and_with_taql(
        monkeypatch, path, name, ignore=ignore, **selection
    )
    assert n_selected == 0
    if isinstance(expected_rows, str):
        assert actual == expected
        assert expected.startswith("RuntimeError: Error in TaQL command")
        assert expected_rows in expected
    else:
        _assert_xds_bit_identical(expected, actual)
        if expected_rows:
            assert (actual["S_SHORT"].values + 5).tolist() == expected_rows
        else:
            assert not actual.variables


@pytest.mark.parametrize(
    "selection, col",
    [
        ({"rows": []}, "ROWID()"),
        ({"rows": 1, "select": {"ANTENNA_ID": []}}, "ANTENNA_ID"),
    ],
)
def test_load_generic_table_selection_without_values(
    generic_cols_table, selection, col, monkeypatch, tmp_path
):
    """A selection without values raises a RuntimeError, as TaQL has no empty
    list, with a cache too, but for an empty table (an empty dataset)."""
    import os

    from xradio._utils._casacore.backend import tables

    path, name = os.path.split(generic_cols_table)
    (actual, n_selected), expected = _load_selected_and_with_taql(
        monkeypatch, path, name, **selection
    )
    assert n_selected == 0
    assert actual == expected == f"RuntimeError: No values to select for {col}"

    desc = tables.maketabdesc([tables.makescacoldesc("ANTENNA_ID", 0)])
    tables.table(
        str(tmp_path / "EMPTY"), desc, nrow=0, readonly=False, ack=False
    ).close()
    (actual, n_selected), expected = _load_selected_and_with_taql(
        monkeypatch, str(tmp_path), "EMPTY", **selection
    )
    assert n_selected == 0
    assert not actual.variables and not expected.variables


def test_load_generic_table_taql_where_and_selection(generic_cols_table):
    """With a TaQL where and a selection, the rows that both select."""
    import os

    from xradio.measurement_set._utils._msv2._tables.read import load_generic_table

    path, name = os.path.split(generic_cols_table)
    actual = load_generic_table(
        path,
        name,
        taql_where="where TIME > 5e9 + 4",  # rows 3 to 11
        rows=[1, 2, 3, 4, 5, 6, 7],
        select={"ANTENNA_ID": [1, 2]},  # not rows 3 and 6
    )
    _assert_xds_bit_identical(load_generic_table(path, name, rows=[4, 5, 7]), actual)


@pytest.mark.parametrize(
    "kind, select, ignore, n_selected, expected_ids",
    [
        ("importasdm", None, [], 1, [0, 1, 2, 3, 4]),
        ("importasdm", {"ANTENNA_ID": [1, 3]}, [], 1, [1, 3]),
        ("importasdm", {"ANTENNA_ID": [-1]}, [], 1, []),
        ("importasdm", {"NS_WX_STATION_ID": [1, 3]}, [], 1, [1, 3]),
        ("importasdm", {"ANTENNA_ID": [1, 3]}, ["NS_WX_STATION_ID"], 0, [1, 3]),
        ("importasdm", None, ["NS_WX_STATION_ID"], 0, [0, 1, 2, 3, 4]),
        ("standard", None, [], 1, [0, 1, 2, 3, 4]),
        ("standard", {"ANTENNA_ID": [1, 3]}, [], 1, [1, 3]),
    ],
)
def test_load_generic_table_selects_weather_rows_in_memory(
    ms_minimal_required,
    kind,
    select,
    ignore,
    n_selected,
    expected_ids,
    tmp_path,
    monkeypatch,
):
    """
    WEATHER rows are selected in memory too (but with NS_WX_STATION_ID not
    loaded). In importasdm's tables (ANTENNA_ID -1), the ANTENNA_ID of the
    dataset, which selections of ANTENNA_ID select, is NS_WX_STATION_ID.
    """
    import os
    import shutil

    from xradio._utils._casacore.backend import tables
    from xradio.measurement_set._utils._msv2.subtables import subt_rename_ids

    path = str(tmp_path / "WEATHER")
    shutil.copytree(os.path.join(ms_minimal_required.fname, "WEATHER"), path)
    with tables.table(path, readonly=False, ack=False) as tb:
        station_ids = tb.getcol("NS_WX_STATION_ID")
        if kind == "standard":
            tb.putcol("ANTENNA_ID", station_ids)
            tb.removecols(["NS_WX_STATION_ID", "NS_WX_STATION_POSITION"])
    (actual, selected), expected = _load_selected_and_with_taql(
        monkeypatch,
        str(tmp_path),
        "WEATHER",
        timecols=["TIME"],
        ignore=ignore,
        rename_ids=subt_rename_ids["WEATHER"],
        select=select,
    )
    assert selected == n_selected
    _assert_xds_bit_identical(expected, actual)
    assert sorted(station_ids.tolist()) == [0, 1, 2, 3, 4]
    if expected_ids:
        assert actual["ANTENNA_ID"].values.tolist() == expected_ids
    else:
        assert not actual.variables


@pytest.mark.parametrize("ms_fixture", ["ms_minimal_required", "ms_minimal_misbehaved"])
def test_load_generic_table_selected_rows_identical(ms_fixture, request, monkeypatch):
    """The selections of every sub-table of the generated MSs are the same in
    memory as with TaQL."""
    import os

    from xradio.measurement_set._utils._msv2._tables.table_query import open_table_ro
    from xradio.measurement_set._utils._msv2.subtables import subt_rename_ids

    fname = request.getfixturevalue(ms_fixture).fname
    tnames = sorted(
        str(p.parent.relative_to(fname)) for p in Path(fname).glob("*/table.dat")
    )
    n_selected = 0
    for tname in tnames:
        with open_table_ro(os.path.join(fname, tname)) as tb_tool:
            nrows = tb_tool.nrows()
            has_antenna_id = "ANTENNA_ID" in tb_tool.colnames()
        selections = [{}, {"rows": 0}, {"rows": range(0, nrows, 2)}]
        if has_antenna_id:
            selections.append({"select": {"ANTENNA_ID": [0, 2]}})
        for selection in selections:
            (actual, selected), expected = _load_selected_and_with_taql(
                monkeypatch,
                fname,
                tname,
                timecols=["TIME"],
                rename_ids=subt_rename_ids.get(tname),
                **selection,
            )
            n_selected += selected
            if isinstance(expected, str):
                assert actual == expected, (tname, selection)
            else:
                _assert_xds_bit_identical(expected, actual)
    assert n_selected > len(tnames)


def test_read_subtable_rows_bounds(
    generic_cols_table, ms_minimal_required, monkeypatch
):
    """Tables read whole for selections: not too many rows, bytes or cells read
    row by row (known before any value is read, but for strings), neither
    MS-like nor POINTING tables with rows; an empty table."""
    import os

    from xradio.measurement_set._utils._msv2._tables import read as read_module
    from xradio.measurement_set._utils._msv2._tables.table_query import open_table_ro

    stack, stacked = read_module._subtable_column, []
    monkeypatch.setattr(
        read_module,
        "_subtable_column",
        lambda tb_tool, col, *args: stacked.append(col) or stack(tb_tool, col, *args),
    )
    table_rows = read_module.read_subtable_rows(generic_cols_table, [])
    assert table_rows.nrows == 12 and table_rows.nbytes > 0
    assert isinstance(table_rows.columns["S_STRING"], list)
    row_cols = {"A_VAR", "A_UNDEF", "A_STRING", "A_TSM"}
    assert {col for col, data in table_rows.columns.items() if data is None} == row_cols
    assert [set(row) for row in table_rows.trows] == [row_cols] * 12
    assert stacked and not row_cols & set(stacked)

    with monkeypatch.context() as patch:
        patch.setattr(read_module, "SUBTABLE_SELECT_MAX_BYTES", table_rows.nbytes)
        assert read_module.read_subtable_rows(generic_cols_table, []) is not None
        patch.setattr(read_module, "SUBTABLE_SELECT_MAX_BYTES", table_rows.nbytes - 1)
        assert read_module.read_subtable_rows(generic_cols_table, []) is None
        stacked.clear()
        patch.setattr(read_module, "SUBTABLE_SELECT_MAX_BYTES", 1)
        assert read_module.read_subtable_rows(generic_cols_table, []) is None
        assert stacked == []

    monkeypatch.setattr(read_module, "SUBTABLE_SELECT_MAX_ROW_CELLS", 4 * 12)
    assert read_module.read_subtable_rows(generic_cols_table, []) is not None
    stacked.clear()
    monkeypatch.setattr(read_module, "SUBTABLE_SELECT_MAX_ROW_CELLS", 4 * 12 - 1)
    assert read_module.read_subtable_rows(generic_cols_table, []) is None
    assert stacked == []
    assert read_module.read_subtable_rows(generic_cols_table, ["A_VAR"]) is not None
    with monkeypatch.context() as patch:
        # a column read row by row although its cells are of one shape
        patch.setattr(
            read_module,
            "_subtable_column",
            lambda tb_tool, col, *args: (
                None if col == "A_FIXED" else stack(tb_tool, col, *args)
            ),
        )
        assert read_module.read_subtable_rows(generic_cols_table, ["A_VAR"]) is None
        table_rows = read_module.read_subtable_rows(
            generic_cols_table, ["A_VAR", "A_UNDEF"]
        )
        assert table_rows.columns["A_FIXED"] is None
        assert [set(row) for row in table_rows.trows] == [
            {"A_STRING", "A_TSM", "A_FIXED"}
        ] * 12
    monkeypatch.setattr(read_module, "SUBTABLE_SELECT_MAX_ROWS", 11)
    assert read_module.read_subtable_rows(generic_cols_table, ["A_VAR"]) is None

    fname = ms_minimal_required.fname
    with monkeypatch.context() as patch:
        for limit in ["ROWS", "ROW_CELLS", "BYTES"]:
            patch.setattr(read_module, f"SUBTABLE_SELECT_MAX_{limit}", 2**40)
        stacked.clear()
        assert read_module.read_subtable_rows(fname, []) is None  # looks like an MS
        assert stacked == []
    with open_table_ro(os.path.join(fname, "POINTING")) as tb_tool:
        assert tb_tool.nrows() > 0
    assert read_module.read_subtable_rows(os.path.join(fname, "POINTING"), []) is None
    empty = read_module.read_subtable_rows(os.path.join(fname, "FLAG_CMD"), [])
    assert empty.nrows == 0 and empty.columns is None
    assert empty.cc_attrs == read_module.extract_table_attributes(
        os.path.join(fname, "FLAG_CMD")
    )


def test_read_subtable_rows_reads_columns_whole(generic_cols_table, monkeypatch):
    """
    A table read whole for selections is read without TaQL, every column
    not read row by row with one getcol() of the whole column: the values
    of the bounded reads of getcol_as_tablerow_stack() (of a scalar string
    column, as a list).
    """
    import contextlib

    from xradio.measurement_set._utils._msv2._tables import read as read_module
    from xradio.measurement_set._utils._msv2._tables.table_query import open_table_ro

    spies = []

    @contextlib.contextmanager
    def open_spied(infile):
        with open_table_ro(infile) as tb_tool:
            spies.append(_ReadCallSpy(tb_tool))
            yield spies[-1]

    monkeypatch.setattr(read_module, "open_table_ro", open_spied)
    monkeypatch.setattr(read_module, "open_query", None)
    table_rows = read_module.read_subtable_rows(generic_cols_table, ["S_SHORT"])
    stacked = {
        "ANTENNA_ID",
        "TIME",
        "S_FLOAT",
        "S_UCHAR",
        "S_BOOL",
        "S_COMPLEX",
        "S_STRING",
        "A_FIXED",
        "A_ISM",
    }
    assert {col for col, data in table_rows.columns.items() if data is not None} == (
        stacked
    )
    assert sorted((kind, col, args) for kind, col, args, _ in spies[0].calls) == (
        sorted(("getcol", col, ()) for col in stacked)
    )
    with open_table_ro(generic_cols_table) as tb_tool:
        for col in stacked:
            expected = read_module.getcol_as_tablerow_stack(
                tb_tool, col, table_rows.col_types[col], "StandardStMan"
            )
            actual = np.stack(table_rows.columns[col])
            assert actual.dtype == expected.dtype, col
            np.testing.assert_array_equal(actual, expected)


def test_read_subtable_rows_record_column(tmp_path, monkeypatch):
    """
    A table with a record column but SOURCE_MODEL is not read whole: the TaQL
    selections of load_generic_table() fail on it, with a sub-table cache too.
    """
    from xradio._utils._casacore.backend import tables
    from xradio.measurement_set._utils._msv2._tables import read as read_module

    def record_coldesc(name):
        desc = {"valueType": "record", "option": 0, "maxlen": 0, "comment": ""}
        return {"name": name, "desc": {**desc, "keywords": {}}}

    for tname, records in [
        ("WITH_SOURCE_MODEL", ["SOURCE_MODEL"]),
        ("WITH_RECORD", ["SOURCE_MODEL", "OTHER_RECORD"]),
    ]:
        desc = tables.maketabdesc(
            [tables.makescacoldesc("ANTENNA_ID", 0)]
            + list(map(record_coldesc, records))
        )
        with tables.table(
            str(tmp_path / tname), desc, nrow=3, readonly=False, ack=False
        ) as tb:
            tb.putcol("ANTENNA_ID", np.arange(3, dtype=np.int32))

    select = {"ANTENNA_ID": [1]}
    (actual, selected), expected = _load_selected_and_with_taql(
        monkeypatch, str(tmp_path), "WITH_SOURCE_MODEL", select=select
    )
    assert selected == 1
    _assert_xds_bit_identical(expected, actual)
    assert read_module.read_subtable_rows(str(tmp_path / "WITH_RECORD"), []) is None
    (actual, selected), expected = _load_selected_and_with_taql(
        monkeypatch, str(tmp_path), "WITH_RECORD", select=select
    )
    assert selected == 0
    assert actual == expected and "OTHER_RECORD is an unknown column" in expected


def test_selected_rows_of_a_cache(generic_cols_table, monkeypatch):
    """
    A table is read whole once per cache and ignored columns (with one
    partition, at its second load), and every selection gets values and
    attrs of its own; a table that cannot be read whole is read with TaQL.
    """
    import os

    from xradio.measurement_set._utils._msv2._tables import read as read_module
    from xradio.measurement_set._utils._msv2._tables.subtable_cache import (
        SubtableCache,
        activate_subtable_cache,
    )

    path, name = os.path.split(generic_cols_table)

    def load(cache, ignore=()):
        with activate_subtable_cache(cache):
            return read_module.load_generic_table(
                path, name, timecols=["TIME"], ignore=list(ignore)
            )

    with monkeypatch.context() as patch:
        patch.setattr(read_module, "_load_selected_rows", lambda *args: None)
        expected = {
            ignore: load(SubtableCache(n_partitions=2), ignore)
            for ignore in [(), ("S_STRING",)]
        }

    cache = SubtableCache(n_partitions=2)
    first = load(cache)
    first["S_FLOAT"].values[:] = 0
    first.attrs["other"]["msv2"]["ctds_attrs"].clear()
    _assert_xds_bit_identical(expected[()], load(cache))
    _assert_xds_bit_identical(expected[("S_STRING",)], load(cache, ("S_STRING",)))
    assert cache.stats["rows_selected"] == 3 and cache.stats["value_builds"] == 2

    cache = SubtableCache(n_partitions=1)
    for n_selected in [0, 1]:
        _assert_xds_bit_identical(expected[()], load(cache))
        assert cache.stats["rows_selected"] == n_selected
    assert cache.stats["value_deferred"] == 1

    def cannot_read(*args):
        raise RuntimeError("cannot read")

    monkeypatch.setattr(read_module, "_subtable_row_cols", cannot_read)
    cache = SubtableCache(n_partitions=2)
    _assert_xds_bit_identical(expected[()], load(cache))
    assert cache.stats["rows_selected"] == 0


def test_where_rows():
    """The rows that match every term (ANTENNA_ID of the column given), None
    for a column not of integers."""
    from xradio.measurement_set._utils._msv2._tables.read import (
        SubtableRows,
        _where_rows,
    )

    table_rows = SubtableRows(
        {},
        4,
        columns={
            "A_ID": np.array([0, 1, 1, 2]),
            "ANTENNA_ID": np.full(4, -1),
            "F_ID": np.zeros(4),
            "R_ID": None,
        },
    )
    terms = (("A_ID", (1, 2)), ("ROWID()", (0, 2, 3)))
    assert _where_rows(table_rows, terms, "ANTENNA_ID").tolist() == [2, 3]
    terms = (("ANTENNA_ID", (2, 0)),)
    assert _where_rows(table_rows, terms, "A_ID").tolist() == [0, 3]
    assert _where_rows(table_rows, terms, "ANTENNA_ID").tolist() == []
    for col in ["F_ID", "R_ID", "X_ID"]:
        assert _where_rows(table_rows, ((col, (0,)),), "ANTENNA_ID") is None
        assert _where_rows(table_rows, (("ANTENNA_ID", (0,)),), col) is None


@pytest.mark.parametrize(
    "min_max",
    [(0, 1e10), (4.8e9, 4.8e9), (1e9, 2e9), (6e9, 7e9), (5e9 + 2, 5e9 + 6.1)],
)
def test_find_projected_min_max_table_cached(generic_cols_table, min_max):
    import os

    from xradio.measurement_set._utils._msv2._tables.read import (
        find_projected_min_max_table,
    )
    from xradio.measurement_set._utils._msv2._tables.subtable_cache import (
        SubtableCache,
        activate_subtable_cache,
    )

    path, name = os.path.split(generic_cols_table)
    expected = find_projected_min_max_table(min_max, path, name, "TIME")
    for n_partitions in (2, 1):
        cache = SubtableCache(n_partitions=n_partitions)
        with activate_subtable_cache(cache):
            for _ in range(3):
                assert (
                    find_projected_min_max_table(min_max, path, name, "TIME")
                    == expected
                )
        assert cache.stats["value_builds"] == 1
        # a cache of one partition reads the first request per partition
        assert cache.stats["value_deferred"] == (n_partitions == 1)


def test_find_projected_min_max_table_cached_errors(
    generic_cols_table, ms_empty_required
):
    """Columns that cannot be projected fail as without cache (S_BOOL: fewer than
    two non-zero values... here: an empty table and a missing column)."""
    import os

    from xradio.measurement_set._utils._msv2._tables.read import (
        find_projected_min_max_table,
    )
    from xradio.measurement_set._utils._msv2._tables.subtable_cache import (
        SubtableCache,
        activate_subtable_cache,
    )

    def project(cache, *args):
        with activate_subtable_cache(cache):
            try:
                return find_projected_min_max_table(*args)
            except Exception as exc:
                return type(exc).__name__

    path, name = os.path.split(generic_cols_table)
    for args in [
        ((0, 1e10), ms_empty_required.fname, "POINTING", "TIME"),  # no rows
        ((0, 1e10), path, name, "NO_SUCH_COLUMN"),
        (None, path, name, "TIME"),
    ]:
        assert project(SubtableCache(n_partitions=2), *args) == project(None, *args)
