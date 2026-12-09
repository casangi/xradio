import numpy as np
import xarray as xr

from xradio._utils.schema import convert_generic_xds_to_xradio_schema


def test_convert_generic_xds_to_xradio_schema():
    """
    The data variables are added to ``msv4_xds`` in place, in the order of
    the generic variables, with the measure of their column (if any); the
    coordinates are assigned to the returned dataset only.
    """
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
    msv4_xds = xr.Dataset(attrs={"type": "antenna"})
    out = convert_generic_xds_to_xradio_schema(
        generic_xds,
        msv4_xds,
        {
            "DISH_DIAMETER": ["ANTENNA_DISH_DIAMETER", ["antenna_name"]],
            "POSITION": ["ANTENNA_POSITION", ["antenna_name", "cartesian_pos_label"]],
            "TYPE": ["ANTENNA_TYPE", ["antenna_name"]],
        },
        {"NAME": ["antenna_name", ["antenna_name"]]},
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
