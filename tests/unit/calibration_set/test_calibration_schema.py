"""Tests of the calibration dataset schemas.

The catalogue below restates every calibration type independently of
``xradio.calibration_set.schema``, so that a change to a type (its
quantities, dimensions, units or Jones structure) has to be made in both
places. Do not generate either from the other.
"""

import numpy as np
import pytest
import xarray as xr

from xradio.calibration_set import schema as cal
from xradio.schema.check import _DATASET_TYPES, check_dataset, check_datatree
from xradio.schema.dataclass import xarray_dataclass_to_dataset_schema

POL = ("time", "antenna_name", "frequency", "receptor_label")
UNPOL = ("time", "antenna_name", "frequency")
JONES = (*POL, "parameter_label")

# type: (schema, {quantity: (dims, units)}, FLAG dims, jones_structure)
CATALOGUE = {
    "phenomenological_gain_calibration": (
        cal.PhenomenologicalGainXds,
        {"GAIN": (JONES, "dimensionless")},
        UNPOL,
        "full",
    ),
    "antenna_gain_calibration": (
        cal.AntennaGainXds,
        {"GAIN": (POL, "dimensionless")},
        UNPOL,
        "diagonal",
    ),
    "tropospheric_gain_calibration": (
        cal.TroposphericGainXds,
        {"GAIN": (UNPOL, "dimensionless")},
        UNPOL,
        "scalar",
    ),
    "opacity_calibration": (
        cal.OpacityXds,
        {"OPACITY": (UNPOL, "dimensionless")},
        UNPOL,
        None,
    ),
    "bandpass_calibration": (
        cal.BandpassXds,
        {"GAIN": (POL, "dimensionless")},
        UNPOL,
        "diagonal",
    ),
    "leakage_calibration": (
        cal.LeakageXds,
        {"GAIN": (POL, "dimensionless")},
        UNPOL,
        "off_diagonal",
    ),
    "delay_calibration": (
        cal.DelayXds,
        {"PHASE": (POL, "rad"), "DELAY": (POL, "s")},
        UNPOL,
        None,
    ),
    "antenna_positions_calibration": (
        cal.AntennaPositionsXds,
        {
            "ANTENNA_POSITION_OFFSET": (
                ("time", "antenna_name", "cartesian_pos_label"),
                "m",
            )
        },
        ("time", "antenna_name"),
        None,
    ),
    "fringe_fit_calibration": (
        cal.FringeFitXds,
        {
            "PHASE": (POL, "rad"),
            "DELAY": (POL, "s"),
            "RATE": (POL, "dimensionless"),
            "DISPERSIVE_DELAY": (UNPOL, "s"),
        },
        UNPOL,
        None,
    ),
    "dd_phenomenological_gain_calibration": (
        cal.DirectionDependentPhenomenologicalGainXds,
        {"GAIN": (("direction", *JONES), "dimensionless")},
        ("direction", *UNPOL),
        "full",
    ),
    "ionosphere_calibration": (
        cal.IonosphereXds,
        {
            "TOTAL_ELECTRON_CONTENT": (
                ("direction", "time", "antenna_name"),
                "/m^2",
            )
        },
        ("direction", "time", "antenna_name"),
        None,
    ),
}

SIZES = {
    "direction": 3,
    "time": 4,
    "antenna_name": 5,
    "frequency": 6,
    "receptor_label": 2,
    "parameter_label": 2,
    "cartesian_pos_label": 3,
}


def _coord(name: str) -> xr.DataArray:
    """A coordinate as a calibration solve would write it."""
    size = SIZES[name]
    if name == "time":
        return xr.DataArray(
            1.7e9 + 60.0 * np.arange(size),
            dims="time",
            attrs={
                "type": "time",
                "units": "s",
                "scale": "utc",
                "format": "unix",
                "integration_time": {
                    "data": 60.0,
                    "dims": [],
                    "attrs": {"type": "quantity", "units": "s"},
                },
            },
        )
    if name == "frequency":
        hertz = {"type": "spectral_coord", "units": "Hz", "observer": "TOPO"}
        return xr.DataArray(
            1.0e9 + 1.0e6 * np.arange(size),
            dims="frequency",
            attrs={
                **hertz,
                "spectral_window_name": "spw_0",
                "reference_frequency": {"data": 1.0e9, "dims": [], "attrs": hertz},
                "channel_width": {
                    "data": 1.0e6,
                    "dims": [],
                    "attrs": {"type": "quantity", "units": "Hz"},
                },
            },
        )
    values = {
        "direction": np.arange(size),
        "antenna_name": np.array([f"ant{index}" for index in range(size)]),
        "receptor_label": np.array(["pol_0", "pol_1"]),
        "parameter_label": np.array(["X", "Y"]),
        "cartesian_pos_label": np.array(["x", "y", "z"]),
    }[name]
    return xr.DataArray(values, dims=name)


def make_calibration_xds(cal_type: str) -> xr.Dataset:
    """A calibration dataset of one type, built from the catalogue."""
    _, quantities, flag_dims, jones_structure = CATALOGUE[cal_type]
    data_vars = {}
    for name, (dims, units) in quantities.items():
        shape = tuple(SIZES[dim] for dim in dims)
        if name == "GAIN":
            values, attrs = np.ones(shape, dtype=np.complex64), {"units": units}
        else:
            values, attrs = np.zeros(shape), {"type": "quantity", "units": units}
        data_vars[name] = xr.DataArray(values, dims=dims, attrs=attrs)
    data_vars["FLAG"] = xr.DataArray(
        np.zeros(tuple(SIZES[dim] for dim in flag_dims), dtype=bool), dims=flag_dims
    )
    dims = {dim for var in data_vars.values() for dim in var.dims}
    attrs = {
        "schema_version": cal.CALIBRATION_SCHEMA_VERSION,
        "creator": {"software_name": "xradio", "version": "test"},
        "creation_date": "2026-12-10T00:00:00.000",
        "type": cal_type,
    }
    if jones_structure is not None:
        attrs["jones_structure"] = jones_structure
    coords = {dim: _coord(dim) for dim in dims}
    if "receptor_label" in dims:
        coords["polarization_type"] = (
            ("antenna_name", "receptor_label"),
            np.array([["X", "Y"]] * SIZES["antenna_name"]),
        )
    return xr.Dataset(data_vars, coords, attrs)


@pytest.mark.parametrize("cal_type", CATALOGUE)
def test_schema_matches_catalogue(cal_type):
    schema_cls, quantities, flag_dims, jones_structure = CATALOGUE[cal_type]
    schema = xarray_dataclass_to_dataset_schema(schema_cls)
    required = {var.name: var for var in schema.data_vars if not var.optional}
    assert list(required) == [*quantities, "FLAG"]
    for name, (dims, units) in quantities.items():
        assert required[name].dimensions == [list(dims)], name
        (units_attr,) = (a for a in required[name].attributes if a.name == "units")
        assert units_attr.literal == [units], name
    assert required["FLAG"].dimensions == [list(flag_dims)]
    assert required["FLAG"].dtypes == ["|b1"]
    # As in the measurement set schema, receptors come with their polarizations
    coords = {coord.name for coord in schema.coordinates if not coord.optional}
    has_receptors = any("receptor_label" in dims for dims, _ in quantities.values())
    assert ("polarization_type" in coords) == has_receptors
    attrs = {attr.name: attr for attr in schema.attributes}
    assert attrs["type"].literal == [cal_type]
    if jones_structure is None:
        assert "jones_structure" not in attrs
    else:
        assert attrs["jones_structure"].literal == [jones_structure]
    assert _DATASET_TYPES[cal_type] is schema


def test_catalogue_covers_every_schema():
    schemas = [entry[0] for entry in CATALOGUE.values()]
    assert schemas == list(cal.CALIBRATION_DATASET_SCHEMAS)


@pytest.mark.parametrize("cal_type", CATALOGUE)
def test_calibration_dataset_conforms(cal_type):
    xds = make_calibration_xds(cal_type)
    issues = check_dataset(xds, CATALOGUE[cal_type][0])
    assert not issues, str(issues)


def test_datatree_of_calibration_datasets_conforms():
    tree = xr.DataTree.from_dict(
        {cal_type: make_calibration_xds(cal_type) for cal_type in CATALOGUE}
    )
    issues = check_datatree(tree)
    assert not issues, str(issues)


@pytest.mark.parametrize(
    "change",
    [
        "phase_in_degrees",
        "flag_per_receptor",
        "transposed_delay",
        "missing_flag",
        "other_type",
    ],
)
def test_violations_are_reported(change):
    xds = make_calibration_xds("fringe_fit_calibration")
    if change == "phase_in_degrees":
        xds.PHASE.attrs["units"] = "deg"
    elif change == "flag_per_receptor":
        xds["FLAG"] = xds.FLAG.expand_dims(receptor_label=2, axis=-1)
    elif change == "transposed_delay":
        xds["DELAY"] = xds.DELAY.transpose("receptor_label", ...)
    elif change == "missing_flag":
        xds = xds.drop_vars("FLAG")
    elif change == "other_type":
        xds.attrs["type"] = "delay_calibration"
    assert check_dataset(xds, cal.FringeFitXds)
