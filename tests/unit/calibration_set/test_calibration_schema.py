"""Tests of the calibration dataset schemas.

The catalogue below restates every calibration type independently of
``xradio.calibration_set.schema``, so that a change to a type (its
quantities, dimensions, units or Jones structure) has to be made in both
places. Do not generate either from the other.
"""

from typing import NamedTuple

import numpy as np
import pytest
import xarray as xr

from xradio.calibration_set import schema as cal
from xradio.schema.check import _DATASET_TYPES, check_dataset, check_datatree
from xradio.schema.dataclass import xarray_dataclass_to_dataset_schema
from xradio.schema.export import export_schema_json_file, import_schema_json_file

ANT = ("time", "antenna_name")
UNPOL = (*ANT, "frequency")
POL = (*UNPOL, "receptor_label")
JONES = (*POL, "parameter_label")


class Entry(NamedTuple):
    schema: type
    quantities: dict  # name: (dimensions without direction, units)
    flag_dims: tuple  # also the dimensions of SNR
    jones_structure: str | None = None
    directional: bool = True  # may have a direction dimension first


CATALOGUE = {
    "phenomenological_gain_calibration": Entry(
        cal.PhenomenologicalGainXds, {"GAIN": (JONES, "dimensionless")}, POL, "full"
    ),
    "antenna_gain_calibration": Entry(
        cal.AntennaGainXds, {"GAIN": (POL, "dimensionless")}, POL, "diagonal"
    ),
    "tropospheric_gain_calibration": Entry(
        cal.TroposphericGainXds, {"GAIN": (UNPOL, "dimensionless")}, UNPOL, "scalar"
    ),
    "opacity_calibration": Entry(
        cal.OpacityXds, {"OPACITY": (UNPOL, "dimensionless")}, UNPOL
    ),
    "bandpass_calibration": Entry(
        cal.BandpassXds, {"GAIN": (POL, "dimensionless")}, POL, "diagonal"
    ),
    "leakage_calibration": Entry(
        cal.LeakageXds, {"GAIN": (POL, "dimensionless")}, POL, "off_diagonal"
    ),
    "delay_calibration": Entry(
        cal.DelayXds, {"PHASE": (POL, "rad"), "DELAY": (POL, "s")}, POL
    ),
    "antenna_positions_calibration": Entry(
        cal.AntennaPositionsXds,
        {"ANTENNA_POSITION_OFFSET": ((*ANT, "cartesian_pos_label"), "m")},
        ANT,
        directional=False,
    ),
    "fringe_fit_calibration": Entry(
        cal.FringeFitXds,
        {
            "PHASE": (POL, "rad"),
            "DELAY": (POL, "s"),
            "RATE": (POL, "dimensionless"),
            "DISPERSIVE_DELAY": (UNPOL, "s"),
        },
        POL,
    ),
    "ionosphere_calibration": Entry(
        cal.IonosphereXds, {"TOTAL_ELECTRON_CONTENT": (ANT, "/m^2")}, ANT
    ),
}

# Optional data variables of the dataset bases, the same for every type
BASE_DATA_VARS = {
    "TIME_CENTROID",
    "CENTER_DIRECTION",
    "FREQUENCY_CENTROID",
    "EFFECTIVE_CHANNEL_WIDTH",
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


def _quantity(dims: tuple, units: str) -> xr.DataArray:
    shape = tuple(SIZES[dim] for dim in dims)
    return xr.DataArray(
        np.zeros(shape), dims=dims, attrs={"type": "quantity", "units": units}
    )


def make_calibration_xds(cal_type: str, complete: bool = False) -> xr.Dataset:
    """A calibration dataset of one type, built from the catalogue. A
    complete dataset has the errors and SNR, and directions if its type
    allows them."""
    entry = CATALOGUE[cal_type]
    lead = ("direction",) if complete and entry.directional else ()
    data_vars = {}
    for name, (dims, units) in entry.quantities.items():
        dims = (*lead, *dims)
        if name == "GAIN":
            shape = tuple(SIZES[dim] for dim in dims)
            gain = np.ones(shape, dtype=np.complex64)
            data_vars[name] = xr.DataArray(gain, dims=dims, attrs={"units": units})
        else:
            data_vars[name] = _quantity(dims, units)
        if complete:
            data_vars[f"{name}_ERROR"] = _quantity(dims, units)
    flag_dims = (*lead, *entry.flag_dims)
    shape = tuple(SIZES[dim] for dim in flag_dims)
    data_vars["FLAG"] = xr.DataArray(np.zeros(shape, dtype=bool), dims=flag_dims)
    if complete:
        data_vars["SNR"] = _quantity(flag_dims, "dimensionless")
    dims = {dim for var in data_vars.values() for dim in var.dims}
    attrs = {
        "schema_version": cal.CALIBRATION_SCHEMA_VERSION,
        "creator": {"software_name": "xradio", "version": "test"},
        "creation_date": "2026-12-10T00:00:00.000",
        "type": cal_type,
    }
    if entry.jones_structure is not None:
        attrs["jones_structure"] = entry.jones_structure
    coords = {dim: _coord(dim) for dim in dims}
    if "receptor_label" in dims:
        coords["polarization_type"] = (
            ("antenna_name", "receptor_label"),
            np.array([["X", "Y"]] * SIZES["antenna_name"]),
        )
    return xr.Dataset(data_vars, coords, attrs)


def _units(var) -> list:
    return next(attr.literal for attr in var.attributes if attr.name == "units")


@pytest.mark.parametrize("cal_type", CATALOGUE)
def test_schema_matches_catalogue(cal_type):
    entry = CATALOGUE[cal_type]
    schema = xarray_dataclass_to_dataset_schema(entry.schema)
    data_vars = {var.name: var for var in schema.data_vars}

    def alternatives(dims):
        return [list(dims), ["direction", *dims]] if entry.directional else [list(dims)]

    required = [name for name, var in data_vars.items() if not var.optional]
    assert required == [*entry.quantities, "FLAG"]
    optional = [
        name
        for name, var in data_vars.items()
        if var.optional and name not in BASE_DATA_VARS
    ]
    assert optional == [*(f"{name}_ERROR" for name in entry.quantities), "SNR"]
    for name, (dims, units) in entry.quantities.items():
        for var_name in (name, f"{name}_ERROR"):
            assert data_vars[var_name].dimensions == alternatives(dims), var_name
            assert _units(data_vars[var_name]) == [units], var_name
        # Errors are real, also those of complex gains
        assert data_vars[f"{name}_ERROR"].dtypes == ["<f8"], name
    # One FLAG per receptor, over the dimensions of the quantities except
    # those indexing the components of one solution; SNR alike
    quantity_dims = [dim for dims, _ in entry.quantities.values() for dim in dims]
    components = ("parameter_label", "cartesian_pos_label")
    solution_dims = [dim for dim in quantity_dims if dim not in components]
    assert entry.flag_dims == tuple(dict.fromkeys(solution_dims))
    for name in ("FLAG", "SNR"):
        assert data_vars[name].dimensions == alternatives(entry.flag_dims), name
    assert data_vars["FLAG"].dtypes == ["|b1"]
    assert _units(data_vars["SNR"]) == ["dimensionless"]
    # As in the measurement set schema, receptors come with their polarizations
    coords = {coord.name: coord for coord in schema.coordinates}
    has_receptors = "receptor_label" in quantity_dims
    assert ("polarization_type" in coords) == has_receptors
    if has_receptors:
        assert not coords["polarization_type"].optional
    assert (
        coords["direction"].optional if entry.directional else "direction" not in coords
    )
    attrs = {attr.name: attr for attr in schema.attributes}
    assert attrs["type"].literal == [cal_type]
    if entry.jones_structure is None:
        assert "jones_structure" not in attrs
    else:
        assert attrs["jones_structure"].literal == [entry.jones_structure]
    assert _DATASET_TYPES[cal_type] is schema


def test_catalogue_covers_every_schema():
    schemas = [entry.schema for entry in CATALOGUE.values()]
    assert schemas == list(cal.CALIBRATION_DATASET_SCHEMAS)


@pytest.mark.parametrize("complete", [False, True], ids=["minimal", "complete"])
@pytest.mark.parametrize("cal_type", CATALOGUE)
def test_calibration_dataset_conforms(cal_type, complete):
    xds = make_calibration_xds(cal_type, complete)
    issues = check_dataset(xds, CATALOGUE[cal_type].schema)
    assert not issues, str(issues)


def test_datatree_of_calibration_datasets_conforms():
    tree = xr.DataTree.from_dict(
        {
            f"{cal_type}_{variant}": make_calibration_xds(cal_type, complete)
            for cal_type in CATALOGUE
            for variant, complete in (("minimal", False), ("complete", True))
        }
    )
    issues = check_datatree(tree)
    assert not issues, str(issues)


@pytest.mark.parametrize("cal_type", CATALOGUE)
def test_exported_schema_checks_the_same(tmp_path, cal_type):
    """The JSON export of a schema accepts and rejects what the schema does."""
    export_schema_json_file(CATALOGUE[cal_type].schema, tmp_path / "schema.json")
    schema = import_schema_json_file(tmp_path / "schema.json")
    for complete in (False, True):
        issues = check_dataset(make_calibration_xds(cal_type, complete), schema)
        assert not issues, str(issues)
    xds = make_calibration_xds(cal_type)
    assert check_dataset(xds.drop_vars("FLAG"), schema)


@pytest.mark.parametrize(
    "cal_type, change",
    [
        ("fringe_fit_calibration", "phase_in_degrees"),
        ("fringe_fit_calibration", "flag_per_antenna"),
        ("fringe_fit_calibration", "transposed_delay"),
        ("fringe_fit_calibration", "missing_flag"),
        ("fringe_fit_calibration", "other_type"),
        ("antenna_gain_calibration", "complex_gain_error"),
        ("antenna_positions_calibration", "position_per_direction"),
    ],
)
def test_violations_are_reported(cal_type, change):
    xds = make_calibration_xds(cal_type, complete=True)
    if change == "phase_in_degrees":
        xds.PHASE.attrs["units"] = "deg"
    elif change == "flag_per_antenna":
        xds["FLAG"] = xds.FLAG.any("receptor_label")
    elif change == "transposed_delay":
        xds["DELAY"] = xds.DELAY.transpose("receptor_label", ...)
    elif change == "missing_flag":
        xds = xds.drop_vars("FLAG")
    elif change == "other_type":
        xds.attrs["type"] = "delay_calibration"
    elif change == "complex_gain_error":
        xds["GAIN_ERROR"] = xds.GAIN_ERROR.astype(np.complex64)
    elif change == "position_per_direction":
        offset = xds.ANTENNA_POSITION_OFFSET.expand_dims(direction=SIZES["direction"])
        xds["ANTENNA_POSITION_OFFSET"] = offset
    assert check_dataset(xds, CATALOGUE[cal_type].schema)
