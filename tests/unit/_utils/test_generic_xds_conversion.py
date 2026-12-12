import numpy as np
import xarray as xr

from xradio._utils.schema import (
    convert_generic_xds_to_xradio_schema,
    generic_xds_to_xradio_variables,
)


def make_generic_xds():
    descriptions = {
        "POSITION": {
            "keywords": {
                "QuantumUnits": ["m", "m", "m"],
                "MEASINFO": {"type": "position", "Ref": "ITRF"},
            }
        },
        "DISH_DIAMETER": {"keywords": {"QuantumUnits": ["m"]}},
        "TYPE": {"keywords": {}},
        "NAME": {"keywords": {}},
    }
    generic_xds = xr.Dataset(
        {
            "POSITION": (("row", "dim_1"), np.arange(6.0).reshape(2, 3)),
            "DISH_DIAMETER": ("row", [12.0, 7.0]),
            "TYPE": ("row", ["GROUND-BASED", "GROUND-BASED"]),
        },
        coords={"NAME": ("row", ["DA41", "CM01"])},
        attrs={
            "other": {"msv2": {"ctds_attrs": {"column_descriptions": descriptions}}}
        },
    )
    return generic_xds


TO_NEW_DATA_VARIABLES = {
    "DISH_DIAMETER": ["ANTENNA_DISH_DIAMETER", ["antenna_name"]],
    "POSITION": ["ANTENNA_POSITION", ["antenna_name", "cartesian_pos_label"]],
    "TYPE": ["ANTENNA_TYPE", ["antenna_name"]],
}
TO_NEW_COORDS = {"NAME": ["antenna_name", ["antenna_name"]]}


def test_convert_generic_xds_to_xradio_schema():
    """
    The data variables are added to ``msv4_xds`` in place, in the order of
    the generic variables, with the measure of their column (if any); the
    coordinates are assigned to the returned dataset only.
    """
    generic_xds = make_generic_xds()
    msv4_xds = xr.Dataset(attrs={"type": "antenna"})
    out = convert_generic_xds_to_xradio_schema(
        generic_xds, msv4_xds, TO_NEW_DATA_VARIABLES, TO_NEW_COORDS
    )

    names = ["ANTENNA_POSITION", "ANTENNA_DISH_DIAMETER", "ANTENNA_TYPE"]
    assert list(msv4_xds.data_vars) == names and not msv4_xds.coords
    assert list(out.data_vars) == names and list(out.coords) == ["antenna_name"]
    assert out.attrs == {"type": "antenna"}
    assert out["ANTENNA_POSITION"].attrs == {
        "type": "location",
        "units": "m",
        "frame": "ITRS",
    }
    assert out["ANTENNA_DISH_DIAMETER"].attrs == {"type": "quantity", "units": "m"}
    assert out["ANTENNA_TYPE"].attrs == {} and out["antenna_name"].attrs == {}
    np.testing.assert_array_equal(out["ANTENNA_POSITION"], generic_xds["POSITION"])
    np.testing.assert_array_equal(out["antenna_name"], ["DA41", "CM01"])


def test_generic_xds_to_xradio_variables():
    """
    The converted columns as Variables (on the generic arrays, with the
    measure of their column as attrs), in the order of the generic variables;
    they make the dataset of convert_generic_xds_to_xradio_schema().
    """
    generic_xds = make_generic_xds()
    data_vars, coords = generic_xds_to_xradio_variables(
        generic_xds, TO_NEW_DATA_VARIABLES, TO_NEW_COORDS
    )

    assert list(data_vars) == [
        "ANTENNA_POSITION",
        "ANTENNA_DISH_DIAMETER",
        "ANTENNA_TYPE",
    ]
    assert list(coords) == ["antenna_name"]
    assert all(
        type(var) is xr.Variable for var in [*data_vars.values(), *coords.values()]
    )
    assert data_vars["ANTENNA_POSITION"].dims == ("antenna_name", "cartesian_pos_label")
    assert data_vars["ANTENNA_POSITION"].data is generic_xds["POSITION"].data
    assert data_vars["ANTENNA_DISH_DIAMETER"].attrs == {
        "type": "quantity",
        "units": "m",
    }
    assert data_vars["ANTENNA_TYPE"].attrs == {} and coords["antenna_name"].attrs == {}
    xds = xr.Dataset(data_vars, coords, {"type": "antenna"})
    expected = convert_generic_xds_to_xradio_schema(
        generic_xds,
        xr.Dataset(attrs={"type": "antenna"}),
        TO_NEW_DATA_VARIABLES,
        TO_NEW_COORDS,
    )
    xr.testing.assert_identical(xds, expected)


def test_generic_xds_to_xradio_variables_isel():
    """
    With isel, the converted columns are taken at the given positions of their
    generic dimensions, as generic_xds.isel(isel) would take them (dimensions
    a column does not have are ignored).
    """
    generic_xds = make_generic_xds()
    isel = {"row": np.array([1, 0, 1]), "dim_1": np.array([2, 0])}
    data_vars, coords = generic_xds_to_xradio_variables(
        generic_xds, TO_NEW_DATA_VARIABLES, TO_NEW_COORDS, isel=isel
    )

    expected = generic_xds_to_xradio_variables(
        generic_xds.isel(isel), TO_NEW_DATA_VARIABLES, TO_NEW_COORDS
    )
    for got, want in zip((data_vars, coords), expected, strict=True):
        assert list(got) == list(want)
        for name in want:
            xr.testing.assert_identical(got[name], want[name])
    np.testing.assert_array_equal(
        data_vars["ANTENNA_POSITION"], [[5.0, 3.0], [2.0, 0.0], [5.0, 3.0]]
    )
    np.testing.assert_array_equal(coords["antenna_name"], ["CM01", "DA41", "CM01"])
