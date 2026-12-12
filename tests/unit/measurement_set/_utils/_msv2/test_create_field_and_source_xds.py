import os

import numpy as np
import pytest
import xarray as xr

from xradio.measurement_set._utils._msv2.create_field_and_source_xds import (
    create_field_and_source_xds,
)
from xradio.measurement_set.schema import FieldSourceXds
from xradio.schema.check import check_dataset


def test_create_field_and_source_xds_empty(ms_empty_required):
    with pytest.raises(AttributeError, match="no attribute"):
        _field_and_source_xds = create_field_and_source_xds(
            ms_empty_required.fname,
            np.array(0),
            0,
            np.arange(0, 100),
            False,
            (0, 1e10),
            False,
        )


def test_create_field_and_source_xds_minimal_wrong_field_ids(ms_empty_required):
    with pytest.raises(AttributeError, match="no attribute"):
        _field_and_source_xds = create_field_and_source_xds(
            ms_empty_required.fname,
            np.arange(0, 100),
            0,
            np.arange(0, 100),
            False,
            (0, 1e10),
            False,
        )


def get_expected_field_xds_type(descr):
    if descr["params"]["misbehave"]:
        return "field_and_source"
    else:
        return "field_and_source_ephemeris"


def test_create_field_and_source_xds_minimal(ms_minimal_required):
    field_and_source_xds, source_id, num_lines, field_names = (
        create_field_and_source_xds(
            ms_minimal_required.fname,
            np.arange(0, 1),
            0,
            np.arange(0, 1),
            False,
            (0, 1e10),
            True,
        )
    )

    assert source_id == [0]
    assert num_lines == 3
    assert field_names == np.array(["NGC3031_0"])
    check_dataset(field_and_source_xds, FieldSourceXds)
    assert field_and_source_xds.attrs["type"] == get_expected_field_xds_type(
        ms_minimal_required.descr
    )


def test_create_field_and_source_xds_observer_position_metres(
    ms_minimal_required, tmp_path
):
    """
    OBSERVER_POSITION (ephemeris fields) holds plain float64 metres, not an
    astropy Quantity: the dataset equals what zarr gives back (the values
    written are unchanged).
    """
    field_and_source_xds, *_ = create_field_and_source_xds(
        ms_minimal_required.fname,
        np.arange(0, 1),
        0,
        np.arange(0, 1),
        False,
        (0, 1e10),
        True,
    )
    position = field_and_source_xds["OBSERVER_POSITION"].variable
    assert type(position.data) is np.ndarray
    assert position.dtype == np.float64
    assert position.dims == ("cartesian_pos_label",)
    assert position.attrs["units"] == "m"
    # an ITRS position on the Earth's surface, in metres
    assert 6.3e6 < np.linalg.norm(position.values) < 6.4e6
    store = str(tmp_path / "field_and_source.zarr")
    field_and_source_xds.to_zarr(store)
    with xr.open_zarr(store) as back:
        xr.testing.assert_identical(back["OBSERVER_POSITION"].variable, position)


def test_create_field_and_source_xds_misbehaved(ms_minimal_misbehaved):
    field_and_source_xds, source_id, num_lines, field_names = (
        create_field_and_source_xds(
            ms_minimal_misbehaved.fname,
            np.arange(0, 1),
            0,
            np.arange(0, 1),
            False,
            (0, 1e10),
            True,
        )
    )

    assert source_id == [0]
    assert num_lines == 0
    assert field_names == np.array(["NGC3031_0"])
    check_dataset(field_and_source_xds, FieldSourceXds)
    assert field_and_source_xds.attrs["type"] == get_expected_field_xds_type(
        ms_minimal_misbehaved.descr
    )


@pytest.mark.parametrize(
    "field_id, expected_field_names, expected_source_names",
    [
        (
            np.array([1, 0, 1]),
            np.array(["NGC3031_1", "NGC3031_0", "NGC3031_1"]),
            ["test_source_name_0", "Unknown_5"],
        ),
        (np.array(1), np.array("NGC3031_1"), ["Unknown"]),
    ],
)
def test_create_field_and_source_xds_field_names(
    ms_minimal_misbehaved, field_id, expected_field_names, expected_source_names
):
    """
    The field_names are those of the field_id, in their order (also repeated,
    and as a 0-d array for a scalar field_id); the field_name and source_name
    coordinates are those of the unique field_id (the source of the last field
    is missing from the SOURCE table).
    """
    field_and_source_xds, _, _, field_names = create_field_and_source_xds(
        ms_minimal_misbehaved.fname,
        field_id,
        0,
        np.arange(field_id.size),
        False,
        (0, 1e10),
        True,
    )

    assert type(field_names) is np.ndarray
    assert field_names.shape == field_id.shape
    assert field_names.dtype == field_and_source_xds["field_name"].dtype
    np.testing.assert_array_equal(field_names, expected_field_names)
    np.testing.assert_array_equal(
        field_and_source_xds["field_name"], np.unique(expected_field_names)
    )
    np.testing.assert_array_equal(
        field_and_source_xds["source_name"], expected_source_names
    )
    check_dataset(field_and_source_xds, FieldSourceXds)


def test_create_field_and_source_xds_without_opt(ms_minimal_without_opt):
    field_and_source_xds, source_id, num_lines, field_names = (
        create_field_and_source_xds(
            ms_minimal_without_opt.fname,
            np.arange(0, 1),
            0,
            np.arange(0, 1),
            False,
            (0, 1e10),
            True,
        )
    )

    assert source_id == [0]
    assert num_lines == 0
    assert field_names == np.array(["NGC3031_0"])
    check_dataset(field_and_source_xds, FieldSourceXds)
    assert field_and_source_xds.attrs["type"] == get_expected_field_xds_type(
        ms_minimal_without_opt.descr
    )


def test_extract_source_info_without_sources(ms_minimal_required, monkeypatch):
    """
    Fields without a source (SOURCE_ID -1 in FIELD, as in LOFAR and VLBI
    MSs): no source variables, the source_name "Unknown" for every field and
    no lines, without a read of the SOURCE table (which this MS has).
    """
    from xradio.measurement_set._utils._msv2 import (
        create_field_and_source_xds as field_and_source,
    )

    def fail(*args, **kwargs):
        raise AssertionError("SOURCE read")

    assert os.path.isdir(os.path.join(ms_minimal_required.fname, "SOURCE"))
    monkeypatch.setattr(field_and_source, "load_generic_table", fail)
    data_vars, coords, num_lines = field_and_source.extract_source_info(
        ms_minimal_required.fname, np.array([-1, -1]), 0, False
    )

    assert data_vars == {}
    assert list(coords) == ["source_name"]
    dims, source_name = coords["source_name"]
    assert dims == "field_name"
    np.testing.assert_array_equal(source_name, ["Unknown", "Unknown"])
    assert num_lines == 0


def test_pad_missing_sources():
    from xradio.measurement_set._utils._msv2.create_field_and_source_xds import (
        pad_missing_sources,
    )

    # Prepare minimum needed for padding of source_ids
    some_string = "some_string"
    source_xds = xr.Dataset(
        data_vars={
            "VAR1": (["SOURCE_ID"], [some_string]),
        },
        coords={
            "SOURCE_ID": ("SOURCE_ID", [0]),
        },
        attrs={"other": {"msv2": {}}},
    )
    unique_source_ids = np.array([0, 3])
    res = pad_missing_sources(source_xds, unique_source_ids)
    assert "SOURCE_ID" in res.dims
    assert all(res.SOURCE_ID.values == unique_source_ids)
    assert all(res.VAR1 == [some_string, "Unknown"])
