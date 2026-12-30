"""Unit tests for the antenna response model schema."""

import json
from dataclasses import KW_ONLY
from math import factorial, pi, sqrt
from typing import Literal

import numpy as np
import pytest
import xarray as xr

from xradio._utils.dict_helpers import make_quantity
from xradio.antenna_response_model import (
    AntennaResponseModelXdsBase,
    ZernikePolynomialCoefficientsXds,
    check_arm,
    check_zpc,
    open_antenna_response_model,
)
from xradio.antenna_response_model.schema import (
    ZPC_SCHEMA_VERSION,
    ZernikeAxisRatioArray,
    ZernikeRadiusArray,
    _zernike_nm,
)
from xradio.schema.bases import xarray_dataset_schema
from xradio.schema.check import SchemaIssues, check_datatree
from xradio.schema.typing import Attr, Data

COEFFICIENTS = "ZERNIKE_POLYNOMIAL_COEFFICIENTS"
RADIUS = "ZERNIKE_RADIUS"
AXIS_RATIO = "ZERNIKE_AXIS_RATIO"
BASE = {"coefficients": COEFFICIENTS, "zernike_radius": RADIUS}
ELEVATIONS = [0.5, 0.9, pi / 2]
N, M = [0, 1, 1, 2, 4], [0, -1, 1, 0, 0]
PARALLEL_HANDS = ["RR", "LL", "XX", "YY"]


def make_zpc_xds(**changes) -> xr.Dataset:
    """A valid dataset. ``changes`` replace or add constructor arguments."""
    arguments = {
        "frequency": [1.0e9, 1.5e9],
        "polarization": ["XX", "XY", "YX", "YY"],
        "coefficient": [0, 1, 2, 4, 12],
        RADIUS: [6.0, 6.0],
        "schema_version": ZPC_SCHEMA_VERSION,
        "telescope_name": "ALMA",
        "creator": {"software_name": "test", "version": "0.0.0"},
        "data_groups": {"base": dict(BASE)},
        "normalization": "jones_beam_center",
        "dish_diameter": make_quantity(12.0, "m"),
        "max_radius_1ghz": make_quantity(0.068, "rad"),
        **changes,
    }
    if COEFFICIENTS not in arguments:
        dims = ("elevation", "frequency", "polarization", "coefficient")
        shape = [len(arguments[dim]) for dim in dims if dim in arguments]
        coefficients = np.random.default_rng(0).normal(size=shape) + 0j
        coefficients[..., 0] = [p[0] == p[1] for p in arguments["polarization"]]
        coefficients[..., 0] /= pi
        arguments[COEFFICIENTS] = coefficients
    return ZernikePolynomialCoefficientsXds(**arguments)


def on_axis(xx, xy, yx, yy) -> np.ndarray:
    """Coefficients of index 0 alone with this Jones matrix on the beam axis"""
    return np.array([[[xx], [xy], [yx], [yy]]] * 2, dtype=complex) / pi


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param(
            {
                "antenna_type": "DA",
                "antenna_names": ["DA41", "DA65"],
                "blockage_diameter": make_quantity(0.75, "m"),
                "band": "band3",
                "model_method": "physical_optics",
                "provenance": {"rows": [1, 2.0, None, {"verified": True}]},
                "radial_order": N,
                "azimuthal_frequency": M,
                "elevation": ELEVATIONS,
                RADIUS: np.full((3, 2), 6.0),
                AXIS_RATIO: np.full((3, 2), 0.9),
                "data_groups": {"base": {**BASE, "zernike_axis_ratio": AXIS_RATIO}},
            },
            id="full",
        ),
        pytest.param({}, id="no_optional_field"),
        pytest.param({"polarization": ["XX", "YY"]}, id="linear_parallel_hands"),
        pytest.param({"polarization": ["RR", "LL"]}, id="circular_parallel_hands"),
        pytest.param({"polarization": ["RR", "RL", "LR", "LL"]}, id="circular"),
        *(pytest.param({"polarization": [hand]}, id=hand) for hand in PARALLEL_HANDS),
        pytest.param({"coefficient": [0]}, id="index_0_alone"),
        pytest.param({"coefficient": [0, 66, 230, 1000, 5000]}, id="high_indices"),
        pytest.param({"elevation": ELEVATIONS}, id="elevation_of_coefficients"),
        pytest.param({"blockage_diameter": make_quantity(0.0, "m")}, id="no_blockage"),
        pytest.param(
            {
                "coefficient": [0],
                "normalization": "first_parallel_hand",
                COEFFICIENTS: on_axis(1, 0.1j, -0.1, 0.7j),
            },
            id="first_parallel_hand",
        ),
        pytest.param(
            {
                "coefficient": [0],
                "normalization": "none",
                COEFFICIENTS: on_axis(5, 1j, 1, 4j),
            },
            id="no_normalization",
        ),
        pytest.param(
            {
                "data_vars": {RADIUS + "_HOLOGRAPHY": ZernikeRadiusArray([6.1, 6.2])},
                "data_groups": {
                    "base": BASE,
                    "holography": {**BASE, "zernike_radius": RADIUS + "_HOLOGRAPHY"},
                },
            },
            id="second_data_group",
        ),
    ],
)
def test_valid(changes):
    assert not check_zpc(make_zpc_xds(**changes))


def test_further_type_without_the_zernike_roles():
    """The base class asks for the role that all types share, not for a radius"""

    @xarray_dataset_schema
    class _ModelXds(AntennaResponseModelXdsBase):
        TERMS: Data[Literal["frequency"], float]
        _: KW_ONLY
        type: Attr[Literal["extension:model.test"]] = "extension:model.test"
        domain: Attr[Literal["test"]] = "test"
        basis: Attr[Literal["test"]] = "test"

    arguments = {
        "frequency": [1.0e9],
        "TERMS": [1.0],
        "schema_version": "0.0.1",
        "telescope_name": "ALMA",
        "creator": {"software_name": "test", "version": "0.0.0"},
    }
    _ModelXds(**arguments, data_groups={"base": {"coefficients": "TERMS"}})
    with pytest.raises(SchemaIssues, match="'coefficients'.*missing"):
        _ModelXds(**arguments, data_groups={"base": {}})


def test_constructor():
    zpc_xds = make_zpc_xds()
    assert zpc_xds.attrs["type"] == "zernike_polynomial_coefficients"
    assert zpc_xds.attrs["domain"] == "aperture"
    assert zpc_xds.attrs["basis"] == "zernike_osa"
    assert zpc_xds.attrs["aperture_frame"] == "altaz"
    assert zpc_xds.frequency.attrs["observer"] == "TOPO"
    with pytest.raises(SchemaIssues, match="'coefficient' is missing"):
        make_zpc_xds(coefficient=None, **{COEFFICIENTS: zpc_xds[COEFFICIENTS].values})


@pytest.mark.parametrize(
    "name",
    [
        "schema_version",
        "telescope_name",
        "creator",
        "data_groups",
        "type",
        "domain",
        "basis",
        "aperture_frame",
        "normalization",
        "dish_diameter",
        "max_radius_1ghz",
    ],
)
def test_missing_attribute(name):
    zpc_xds = make_zpc_xds(blockage_diameter=make_quantity(0.75, "m"))
    del zpc_xds.attrs[name]
    (issue,) = check_zpc(zpc_xds)
    assert issue.path == [("attrs", name)]
    assert issue.message == "Non-optional attribute is missing!"


@pytest.mark.parametrize(
    "kind, name",
    [
        ("coords", "frequency"),
        ("coords", "polarization"),
        ("coords", "coefficient"),
        ("coords", "elevation"),
        ("data_vars", COEFFICIENTS),
        ("data_vars", RADIUS),
    ],
)
def test_missing_variable(kind, name):
    (issue,) = check_zpc(make_zpc_xds(elevation=ELEVATIONS).drop_vars(name))
    assert issue.path == [(kind, name)]
    assert f"'{name}' is missing" in issue.message


@pytest.mark.parametrize(
    "name, value, inner_path, message",
    [
        ("schema_version", "0.0.2", [], "Schema version 0.0.2 is newer than 0.0.1"),
        ("schema_version", "v1", [], "Schema version is not a semantic version"),
        ("type", "spherical_harmonic_coefficients", [], "Disallowed literal value!"),
        ("domain", "image", [], "Disallowed literal value!"),
        ("basis", "zernike_noll", [], "Disallowed literal value!"),
        ("aperture_frame", "sky", [], "Disallowed literal value!"),
        ("normalization", "peak", [], "Disallowed literal value!"),
        ("model_method", "guess", [], "Disallowed literal value!"),
        ("dish_diameter", make_quantity(0.0, "m"), [], "finite and positive!"),
        ("max_radius_1ghz", make_quantity(np.nan, "rad"), [], "finite and positive!"),
        ("max_radius_1ghz", make_quantity(np.inf, "rad"), [], "finite and positive!"),
        ("blockage_diameter", make_quantity(12.0, "m"), [], "smaller than dish_diam"),
        ("blockage_diameter", make_quantity(-0.75, "m"), [], "must not be negative"),
        ("dish_diameter", make_quantity(np.array(-1.0), "m"), [], "and positive!"),
        ("dish_diameter", 12.0, [], "float is not an xarray.DataArray!"),
        (
            "max_radius_1ghz",
            make_quantity(3.9, "deg"),
            [("attrs", "units")],
            "Disallowed literal value!",
        ),
        ("telescope_name", "", [], "Value must not be empty!"),
        ("antenna_type", "", [], "Value must not be empty!"),
        ("antenna_names", "ea25", [], "str is not a list!"),
        ("antenna_names", [], [], "Names must not be empty, with at least one!"),
        ("antenna_names", ["ea25", ""], [], "Names must not be empty"),
        ("band", "", [], "Value must not be empty!"),
        (
            "provenance",
            {"a": [1, np.int64(2)]},
            [("", "a"), ("", "1")],
            "Not a JSON value",
        ),
        ("provenance", {"a": (0.0, 0.1)}, [("", "a")], "Not a JSON value"),
        ("provenance", {"a": np.nan}, [("", "a")], "Not a JSON value"),
        ("provenance", {"a": {1: "b"}}, [("", "a")], "Keys must be strings!"),
        (
            "creator",
            {"software_name": "test", "version": "0.0.0", "commit": np.int64(3)},
            [("", "commit")],
            "Not a JSON value",
        ),
    ],
)
def test_attribute_fault(name, value, inner_path, message):
    (issue,) = check_zpc(make_zpc_xds().assign_attrs({name: value}))
    assert issue.path == [("attrs", name), *inner_path]
    assert message in issue.message


@pytest.mark.parametrize(
    "name, value", [("observer", "lsrk"), ("observer", None), ("units", "MHz")]
)
def test_frequency_attribute_fault(name, value):
    zpc_xds = make_zpc_xds()
    zpc_xds.frequency.attrs[name] = value
    (issue,) = check_zpc(zpc_xds)
    assert issue.path == [("coords", "frequency"), ("attrs", name)]


@pytest.mark.parametrize(
    "name, values, message",
    [
        ("frequency", [1.5e9, 1.0e9], "strictly increasing"),
        ("frequency", [1.0e9, 1.0e9], "strictly increasing"),
        ("frequency", [0.0, 1.0e9], "positive"),
        ("frequency", [1.0e9, np.inf], "finite"),
        ("frequency", [], "with at least one!"),
        ("polarization", ["XX", "YY", "XY", "YX"], "elements of one Jones matrix"),
        ("polarization", ["XX", "XY", "YY"], "elements of one Jones matrix"),
        ("polarization", ["RR", "XX"], "elements of one Jones matrix"),
        ("polarization", ["XY"], "elements of one Jones matrix"),
        ("polarization", ["I", "Q", "U", "V"], "elements of one Jones matrix"),
        ("coefficient", [0, 2, 1, 4, 12], "must strictly increase!"),
        ("coefficient", [0, 1, 1, 4, 12], "must strictly increase!"),
        ("coefficient", [-1, 0, 1, 2, 3], "must not be negative"),
        ("coefficient", [1, 2, 3, 4, 5], "Index 0 is missing"),
        ("elevation", [0.5, 0.5, 0.9], "must strictly increase"),
        ("elevation", [0.0, 0.5, 0.9], "0 < elevation"),
        ("elevation", [0.5, 0.9, 1.6], "<= pi/2 (radians)!"),
        ("elevation", [], "must strictly increase"),
    ],
)
def test_coordinate_fault(name, values, message):
    zpc_xds = make_zpc_xds(elevation=ELEVATIONS).isel({name: slice(len(values))})
    zpc_xds = zpc_xds.assign_coords({name: (name, values, zpc_xds[name].attrs)})
    (issue,) = check_zpc(zpc_xds)
    assert issue.path == [("coords", name)]
    assert issue.found == values
    assert message in issue.message


@pytest.mark.parametrize(
    "n, m, name, message",
    [
        (N, None, "azimuthal_frequency", "is missing: 'radial_order' needs it!"),
        (None, M, "radial_order", "is missing: 'azimuthal_frequency' needs it!"),
        ([0, 1, 1, 2, 3], M, "radial_order", "do not agree with the index"),
        (N, [0, 1, -1, 0, 0], "azimuthal_frequency", "do not agree with the index"),
    ],
)
def test_order_fault(n, m, name, message):
    zpc_xds = make_zpc_xds()
    if n is not None:
        zpc_xds.coords["radial_order"] = ("coefficient", n)
    if m is not None:
        zpc_xds.coords["azimuthal_frequency"] = ("coefficient", m)
    (issue,) = check_zpc(zpc_xds)
    assert issue.path == [("coords", name)]
    assert message in issue.message


@pytest.mark.parametrize(
    "data_groups, path, message",
    [
        (
            {"second": BASE},
            [("attrs", "data_groups"), ("", "base")],
            "Non-optional attribute is missing!",
        ),
        (
            {"base": {"zernike_radius": RADIUS}},
            [("attrs", "data_groups"), ("", "base"), ("", "coefficients")],
            "Non-optional attribute is missing!",
        ),
        (
            {"base": {**BASE, "eta": RADIUS}},
            [("attrs", "data_groups['base']")],
            "Unknown data group role 'eta'!",
        ),
        (
            {"base": BASE, "second": {**BASE, "coefficients": "ZPC"}},
            [("data_vars", "ZPC")],
            "references a missing data variable!",
        ),
        (
            {"base": BASE, "second": {**BASE, "zernike_axis_ratio": RADIUS}},
            [("data_vars", RADIUS)],
            "names this data variable as its 'zernike_axis_ratio', but it is not a "
            "version of ZERNIKE_AXIS_RATIO!",
        ),
    ],
)
def test_data_group_fault(data_groups, path, message):
    (issue,) = check_zpc(make_zpc_xds().assign_attrs(data_groups=data_groups))
    assert issue.path == path
    assert message in issue.message


def with_value(name, at, value, **attrs):
    """Change of one element of a data variable, and of attributes"""

    def change(zpc_xds):
        zpc_xds[name].values[at] = value
        return zpc_xds.assign_attrs(attrs)

    return change


def with_version(name, role, factor):
    """Change that adds a second version of a data variable, ``factor`` times
    the first one, and a data group that names it"""

    def change(zpc_xds):
        zpc_xds[name + "_B"] = zpc_xds[name] * factor
        zpc_xds[name + "_B"].attrs = zpc_xds[name].attrs
        zpc_xds.attrs["data_groups"]["second"] = {**BASE, role: name + "_B"}
        return zpc_xds

    return change


def with_axis_ratio(values):
    """Change that adds an axis ratio to the data group"""

    def change(zpc_xds):
        zpc_xds.attrs["data_groups"]["base"]["zernike_axis_ratio"] = AXIS_RATIO
        return zpc_xds.assign({AXIS_RATIO: ZernikeAxisRatioArray(values)})

    return change


@pytest.mark.parametrize(
    "change, path, message",
    [
        (
            lambda xds: xds.assign_coords(coefficient=xds["coefficient"] * 1.0),
            [("coords", "coefficient"), ("dtype", None)],
            "Wrong numpy dtype",
        ),
        (
            lambda xds: xds.assign({COEFFICIENTS: xds[COEFFICIENTS].astype("c8")}),
            [("data_vars", COEFFICIENTS), ("dtype", None)],
            "Wrong numpy dtype",
        ),
        (
            lambda xds: xds.assign(
                {RADIUS: xds[RADIUS] * xr.ones_like(xds.polarization, float)}
            ),
            [("data_vars", RADIUS), ("dims", None)],
            "Superfluous coordinate 'polarization'?",
        ),
        (
            lambda xds: xds.assign({AXIS_RATIO: ZernikeAxisRatioArray([1.0, 1.0])}),
            [("data_vars", AXIS_RATIO)],
            "No data group names this data variable as its 'zernike_axis_ratio'!",
        ),
        (
            lambda xds: xds.assign({RADIUS + "_B": xds[RADIUS]}),
            [("data_vars", RADIUS + "_B")],
            "No data group names this data variable as its 'zernike_radius'!",
        ),
        (
            lambda xds: xds.transpose(..., "coefficient", "polarization"),
            [("data_vars", COEFFICIENTS), ("dims", None)],
            "Dimensions are in the wrong order!",
        ),
        (
            lambda xds: with_axis_ratio(np.ones((3, 2)))(xds).assign(
                {name: xds[name][0].variable for name in (COEFFICIENTS, RADIUS)}
            ),
            [("data_vars", AXIS_RATIO)],
            "Data variable depends on the elevation, but the coefficients of data "
            "group 'base' do not!",
        ),
        (
            lambda xds: xds.assign({COEFFICIENTS: xds[COEFFICIENTS][0].variable}),
            [("data_vars", RADIUS)],
            "Data variable depends on the elevation, but the coefficients of data "
            "group 'base' do not!",
        ),
        (
            lambda xds: xds.assign(
                {name: xds[name][0].variable for name in (COEFFICIENTS, RADIUS)}
            ),
            [("coords", "elevation")],
            "No data variable depends on the elevation!",
        ),
        (
            with_axis_ratio([1.0, 0.0]),
            [("data_vars", AXIS_RATIO)],
            "Values must be finite and positive!",
        ),
        (
            with_value(RADIUS, (0, 1), 0.0),
            [("data_vars", RADIUS)],
            "Values must be finite and positive!",
        ),
        (
            with_version(RADIUS, "zernike_radius", np.inf),
            [("data_vars", RADIUS + "_B")],
            "Values must be finite and positive!",
        ),
        (
            with_value(COEFFICIENTS, (0, 0, 0, 1), np.inf),
            [("data_vars", COEFFICIENTS)],
            "Coefficients must be finite: leave out a frequency without a model!",
        ),
        (
            with_value(COEFFICIENTS, (0, 1, 3), 0.0, normalization="none"),
            [("data_vars", COEFFICIENTS)],
            "A parallel hand is 0 on the beam axis",
        ),
        # A parallel hand at one frequency, a cross hand at one elevation
        (
            with_value(COEFFICIENTS, (slice(None), 1, 3, 0), -1 / pi),
            [("data_vars", COEFFICIENTS)],
            "Jones matrix on the beam axis must be the identity for normalization "
            "'jones_beam_center': pi times the coefficients of index 0 are off by up "
            "to 2.0e+00, allowed are 1e-09!",
        ),
        (
            with_value(COEFFICIENTS, (2, slice(None), 1, 0), 1e-6 / pi),
            [("data_vars", COEFFICIENTS)],
            "are off by up to 1.0e-06",
        ),
        (
            with_version(COEFFICIENTS, "coefficients", 2.0),
            [("data_vars", COEFFICIENTS + "_B")],
            "Jones matrix on the beam axis must be the identity",
        ),
        (
            with_value(
                COEFFICIENTS, (2, 1, 0, 0), -1 / pi, normalization="first_parallel_hand"
            ),
            [("data_vars", COEFFICIENTS)],
            "First parallel hand on the beam axis must be 1 for normalization "
            "'first_parallel_hand': pi times the coefficients of index 0 are off by "
            "up to 2.0e+00, allowed are 1e-09!",
        ),
    ],
)
def test_variable_fault(change, path, message):
    zpc_xds = make_zpc_xds(elevation=ELEVATIONS, **{RADIUS: np.full((3, 2), 6.0)})
    (issue,) = check_zpc(change(zpc_xds))
    assert issue.path == path
    assert message in issue.message


def test_normalization_tolerance():
    zpc_xds = make_zpc_xds()
    zpc_xds[COEFFICIENTS].values[0, 0, 0] += 1e-12
    assert not check_zpc(zpc_xds)


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda xds: xr.Dataset(), id="empty"),
        pytest.param(
            lambda xds: xds.rename(
                {
                    COEFFICIENTS: "ZPC",
                    RADIUS: "ETA",
                    "frequency": "chan",
                    "polarization": "pol",
                    "coefficient": "coef_indx",
                }
            ),
            id="old_names",
        ),
        pytest.param(lambda xds: xds.isel(polarization=0), id="scalar_polarization"),
        pytest.param(
            lambda xds: xds.assign_attrs(
                data_groups={"base": {**BASE, "coefficients": [COEFFICIENTS]}},
                normalization=["none"],
                telescope_name=np.array(["ALMA", "EVLA"]),
            ),
            id="wrong_attribute_types",
        ),
    ],
)
def test_broken_dataset_gives_issues(change):
    assert check_zpc(change(make_zpc_xds()))


def make_arm_xdt() -> xr.DataTree:
    """A valid store with two nodes"""
    arm_xdt = xr.DataTree.from_dict(
        {
            "/alma_band3_66term": make_zpc_xds(),
            "/alma_band3_sparse": make_zpc_xds(elevation=ELEVATIONS),
        }
    )
    arm_xdt.attrs["default_node"] = "alma_band3_66term"
    return arm_xdt


def test_check_arm():
    arm_xdt = make_arm_xdt()
    assert not check_arm(arm_xdt)

    arm_xdt["alma_band3_sparse"].attrs["domain"] = "image"
    (issue,) = check_arm(arm_xdt)
    assert issue.path == [("", "/alma_band3_sparse"), ("attrs", "domain")]

    with pytest.raises(TypeError, match="Expected xarray.DataTree"):
        check_arm(make_zpc_xds())


@pytest.mark.parametrize(
    "dataset_type", ["antenna", "extension:gains.quartical", "unknown", ["list"], None]
)
def test_node_of_another_type(dataset_type):
    arm_xdt = make_arm_xdt()
    arm_xdt["alma_band3_sparse"].attrs["type"] = dataset_type
    (issue,) = check_arm(arm_xdt)
    assert issue.path == [("", "/alma_band3_sparse")]
    assert issue.message == "A node must be an antenna response model!"


def test_node_that_is_not_one_dataset():
    arm_xdt = make_arm_xdt()
    arm_xdt["empty"] = xr.DataTree()
    arm_xdt["alma_band3_66term/child"] = xr.DataTree(make_zpc_xds()[[]])
    assert [issue.path for issue in check_arm(arm_xdt)] == [
        [("", "/alma_band3_66term")],
        [("", "/empty")],
    ]


@pytest.mark.parametrize(
    "nodes, default_node, path, message",
    [
        ([], None, [("", "/")], "The store holds no model!"),
        (
            ["/a/b"],
            "a",
            [("", "/a")],
            "A node must be one model dataset, without child nodes!",
        ),
        (
            ["/a"],
            None,
            [("attrs", "default_node")],
            "Attribute must name a node of the store!",
        ),
        (
            ["/a"],
            "b",
            [("attrs", "default_node")],
            "Attribute must name a node of the store!",
        ),
    ],
)
def test_store_fault(nodes, default_node, path, message):
    arm_xdt = xr.DataTree.from_dict({node: make_zpc_xds() for node in nodes})
    arm_xdt.attrs["default_node"] = default_node
    (issue,) = check_arm(arm_xdt)
    assert issue.path == path
    assert issue.message == message


def test_store_round_trip(tmp_path):
    path = tmp_path / "alma_band3.arm.zarr"
    arm_xdt = make_arm_xdt()
    arm_xdt.to_zarr(path, zarr_format=3)
    for metadata in (path / "zarr.json", path / "alma_band3_sparse" / "zarr.json"):
        assert json.loads(metadata.read_text())["zarr_format"] == 3

    opened = open_antenna_response_model(path)
    xr.testing.assert_identical(opened, arm_xdt)
    assert not check_arm(opened)


def test_flat_store(tmp_path):
    path = tmp_path / "alma_band3.arm.zarr"
    make_zpc_xds().to_zarr(path, zarr_format=3)
    arm_xdt = open_antenna_response_model(path)
    assert not check_datatree(arm_xdt)
    assert [issue.message for issue in check_arm(arm_xdt)] == [
        "The root must not hold data variables or coordinates!",
        "The store holds no model!",
    ]


def zernike_osa(index, x, y) -> np.ndarray:
    """Function of the basis, from the formulas of the Conventions page"""
    n, m = (int(order) for order in _zernike_nm(index))
    k = abs(m)
    rho, theta = np.hypot(x, y), np.arctan2(y, x)
    radial = sum(
        (-1) ** s
        * factorial(n - s)
        / (factorial(s) * factorial((n + k) // 2 - s) * factorial((n - k) // 2 - s))
        * rho ** (n - 2 * s)
        for s in range((n - k) // 2 + 1)
    )
    norm = sqrt(n + 1) if m == 0 else sqrt(2 * (n + 1))
    return norm * radial * (np.cos(k * theta) if m >= 0 else np.sin(k * theta))


def test_basis():
    # Quadrature over the disc, exact for the products of the first 66 terms
    nodes, weights = np.polynomial.legendre.leggauss(12)
    rho, theta = np.meshgrid(np.sqrt((nodes + 1) / 2), np.arange(24) * pi / 12)
    x, y = rho * np.cos(theta), rho * np.sin(theta)
    terms = np.array([zernike_osa(index, x, y) for index in range(66)])
    gram = np.einsum("ial,jal,l->ij", terms, terms, weights / 2) / theta.shape[0]
    np.testing.assert_allclose(gram, np.eye(66), rtol=0, atol=1e-12)

    first_terms = [
        np.ones_like(x),
        2 * y,
        2 * x,
        2 * sqrt(6) * x * y,
        sqrt(3) * (2 * rho**2 - 1),
        sqrt(6) * (x**2 - y**2),
    ]
    np.testing.assert_allclose(terms[:6], first_terms, rtol=0, atol=1e-12)


def test_zernike_nm():
    orders = [(n, m) for n in range(200) for m in range(-n, n + 1, 2)]
    orders += [(10**7, m) for m in (-(10**7), 0, 10**7)]
    n, m = np.array(orders).T
    np.testing.assert_array_equal(_zernike_nm((n * (n + 2) + m) // 2), (n, m))
