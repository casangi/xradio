"""
Schema of the antenna response model datasets.

An antenna response model describes the complex voltage response of one type of
antenna, or of single antennas, with the coefficients of basis functions. The
first type holds the illumination of the aperture as coefficients of Zernike
polynomials (``zpc_xds``). A store is an ``xarray.DataTree`` with one model
dataset in each node (see :py:func:`check_arm`). The ``data_groups`` attribute
of a dataset maps roles to data variables, which can appear in several versions
with an underscore separated suffix. The ``schema_version`` attribute holds the
version of the schema of the type, ``ZPC_SCHEMA_VERSION``.

The rules for the frame, the basis, the Jones matrices, the normalization, the
elevation and the frequency are on the
:ref:`Conventions page <antenna response model conventions>`.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import KW_ONLY
from typing import Literal

import numpy
import xarray

from xradio.schema.bases import (
    dict_schema,
    xarray_dataarray_schema,
    xarray_dataset_schema,
)
from xradio.schema.check import (
    SchemaIssue,
    SchemaIssues,
    check_dataset,
    register_dataset_check,
)
from xradio.schema.coordinates import FrequencyCoordArrayBase
from xradio.schema.dataclass import (
    xarray_dataclass_to_dataset_schema,
    xarray_dataclass_to_dict_schema,
)
from xradio.schema.dimensions import Frequency, Polarization
from xradio.schema.info import (
    CreatorDictBase,
    GenericDataGroupDict,
    SchemaVersionAttrs,
    VersionedArrayBase,
    check_data_groups,
    check_schema_version,
    matching_data_var_names,
)
from xradio.schema.measures import (
    PolarizationArray,
    Quantity,
    QuantityInMetersArray,
    QuantityInRadiansArray,
    UnitsMeters,
    UnitsRadians,
)
from xradio.schema.polarization import CIRCULAR_CORRELATIONS, LINEAR_CORRELATIONS
from xradio.schema.typing import Attr, Coord, Coordof, Data, Dataof

ZPC_SCHEMA_VERSION = "0.0.1"
""" Current version of the Zernike polynomial coefficients schema (semantic
versioning, see the documentation's schema versioning section). The
documentation takes it from here. """

# Dimensions
Coefficient = Literal["coefficient"]
""" Terms of the basis (see :py:class:`CoefficientCoordArray`). """
Elevation = Literal["elevation"]
""" Pointing elevation (see :py:class:`ElevationCoordArray`). """

AllowedNormalizations = Literal["jones_beam_center", "first_parallel_hand", "none"]
""" Scale of the coefficients at each frequency and elevation.
``jones_beam_center``: the Jones matrix on the beam axis is the identity, by
multiplication with its inverse from the left. ``first_parallel_hand``: the
first parallel hand is 1 on the axis, with one factor for all planes. ``none``:
one unknown matrix, multiplied from the left. See
:ref:`Conventions <antenna response model conventions>`. """

AllowedModelMethods = Literal["ray_traced", "physical_optics", "holography"]
""" How a model was made.
``ray_traced``: geometrical optics of the reflectors with a model of the feed.
``physical_optics``: simulation of the currents on the reflectors.
``holography``: fit to holography data. For coefficients from a publication
give the method of the publication, and cite it in ``provenance``. """


# Coordinates / Axes
@xarray_dataarray_schema
class FrequencyCoordArray(FrequencyCoordArrayBase):
    """Frequency coordinate of the antenna response models, in the rest frame
    of the antenna."""

    data: Data[Frequency, float]
    """ Frequencies of the rows of the model, positive and strictly increasing.
    A frequency without a model is left out. """

    _: KW_ONLY
    observer: Attr[Literal["TOPO"]] = "TOPO"
    """ Spectral reference frame. Should be ``"TOPO"``, the rest frame of the
    antenna. """


@xarray_dataarray_schema
class CoefficientCoordArray:
    """Index of each term of the Zernike basis."""

    data: Data[Coefficient, numpy.int64]
    """ OSA/ANSI single index j = (n (n + 2) + m) / 2. The indices are not
    negative, strictly increase and include 0. """


@xarray_dataarray_schema
class ElevationCoordArray:
    """Pointing elevations of a model that depends on the elevation."""

    data: Data[Elevation, float]
    """ Pointing elevation of each set of coefficients, in radians, strictly
    increasing, 0 < elevation <= pi/2. """

    type: Attr[Quantity] = "quantity"
    """ Coordinate type. Should be ``"quantity"``. """
    units: Attr[UnitsRadians] = "rad"
    """ Units to associate with axis. """


# Info dicts
@dict_schema
class CreatorDict(CreatorDictBase):
    """Software that wrote the dataset."""

    software_name: str
    """ Name of the software that wrote the dataset. """


@dict_schema
class ProvenanceDict:
    """Source and processing of the model in free form, with JSON values: source
    data and their elevation, method, steps to the antenna frame and to the
    basis of the receptors, receptor angle, offsets of the beam centre and of
    the centre of the disc, rule of the valid radius, and what was not verified.
    No key is required."""


@dict_schema
class DataGroupDict(GenericDataGroupDict):
    """Defines one version of a model. Keys are the roles, values are the names
    of the data variables that fill them. Each type of model adds its roles."""

    coefficients: str
    """ Name of the coefficients variable of the group, for example
    'ZERNIKE_POLYNOMIAL_COEFFICIENTS'. """


@dict_schema
class DataGroupsDict:
    """Dictionary of data group dictionaries. A 'base' data group is mandatory.
    Additional data groups can be added with different names. All groups share
    the coordinates and the attributes of the dataset."""

    base: DataGroupDict
    """ The default version of the model. """


@dict_schema
class ZernikeDataGroupDict(DataGroupDict):
    """Defines one version of a Zernike model. Keys are the roles, values are
    the names of the data variables that fill them. Keys that the schema does
    not list are not allowed."""

    zernike_radius: str
    """ Name of the radius variable of the group, for example
    'ZERNIKE_RADIUS'. """
    zernike_axis_ratio: str | None
    """ Name of the axis ratio variable of the group, for example
    'ZERNIKE_AXIS_RATIO'. Without it the ratio is 1. """


@dict_schema
class ZernikeDataGroupsDict(DataGroupsDict):
    """Dictionary of the data group dictionaries of a Zernike model. A 'base'
    data group is mandatory. Additional data groups can be added with different
    names. All groups share the coordinates and the attributes of the dataset.

    A data variable can have several versions, named with an underscore and a
    suffix, for example ``ZERNIKE_RADIUS_HOLOGRAPHY``. At least one group must
    name each of them. Give other data, for example the errors of the
    coefficients, a name that does not start with the name of a data variable of
    the schema."""

    base: ZernikeDataGroupDict
    """ The default version of the model. """


# Data variables
@xarray_dataarray_schema
class ZernikePolynomialCoefficientsArray(VersionedArrayBase):
    """Coefficients of the illumination of the aperture in the Zernike basis,
    for each frequency and each element of the Jones matrix."""

    data: Data[
        tuple[Frequency, Polarization, Coefficient]
        | tuple[Elevation, Frequency, Polarization, Coefficient],
        numpy.complex128,
    ]
    """ Complex coefficients c_j, all finite. The attribute ``normalization``
    of the dataset gives the scale. The voltage on the beam axis is pi c_0. """


@xarray_dataarray_schema
class ZernikeRadiusArray(VersionedArrayBase):
    """Radius of the unit disc of the Zernike basis on the aperture."""

    data: Data[Frequency | tuple[Elevation, Frequency], float]
    """ Distance from the centre of the disc to rho = 1, along x, in meters. """

    _: KW_ONLY
    type: Attr[Quantity] = "quantity"
    """ Array type. Should be ``"quantity"``. """
    units: Attr[UnitsMeters] = "m"
    """ Units to associate with the radius. """


@xarray_dataarray_schema
class ZernikeAxisRatioArray(VersionedArrayBase):
    """Axis ratio of the disc of the Zernike basis on the aperture."""

    data: Data[Frequency | tuple[Elevation, Frequency], float]
    """ Radius of the disc along y (elevation) divided by the radius along x
    (azimuth), without unit. """


# Data Sets
@dataclasses.dataclass(init=True, repr=False, eq=False, frozen=True)
class AntennaResponseModelXdsBase(SchemaVersionAttrs):
    """Base of the antenna response model datasets: the coordinate and the
    attributes that all types share. Each type fixes ``type``, ``domain`` and
    ``basis``, declares the roles of its ``data_groups``, and adds its
    coordinates and data variables."""

    frequency: Coordof[FrequencyCoordArray]
    """ Frequencies of the model, in Hz, in the rest frame of the antenna
    (observer 'TOPO'). Before you evaluate the model at a frequency in another
    frame, for example of an LSRK image, convert that frequency to TOPO (see
    :ref:`Conventions <antenna response model conventions>`). """
    telescope_name: Attr[str]
    """ Name of the telescope as its measurement sets give it, for example
    'EVLA' or 'ALMA'. """
    creator: Attr[CreatorDict]
    """ Software that wrote the dataset, and its version. """
    data_groups: Attr[DataGroupsDict]
    """ Versions of the model on the same coordinates. The group 'base' is
    required. """

    _: KW_ONLY
    type: Attr[str] = None
    """ Dataset type, fixed by each type of model. """
    domain: Attr[str] = None
    """ Where the functions of the basis are defined, for example on the
    aperture or on the sky, fixed by each type of model. """
    basis: Attr[str] = None
    """ Functions of the expansion, fixed by each type of model. """
    provenance: Attr[ProvenanceDict] | None = None
    """ Source and processing of the model in free form. """


@xarray_dataset_schema
class ZernikePolynomialCoefficientsXds(AntennaResponseModelXdsBase):
    """Zernike polynomial coefficients of the complex illumination of the
    aperture of one antenna type, or of single antennas, for each frequency and
    each element of the Jones matrix. The Fourier transform of the illumination
    is the voltage pattern of the antenna (see
    :ref:`Conventions <antenna response model conventions>`)."""

    # --- Required Coordinates ---
    polarization: Coordof[PolarizationArray]
    """ Elements of the Jones matrix in row order: RR, RL, LR, LL or XX, XY,
    YX, YY, or one or both parallel hands. The plane pq is the response of
    receptor p to polarization q, in the basis of the receptors, which is fixed
    to the antenna. These are not correlations. """
    coefficient: Coordof[CoefficientCoordArray]
    """ OSA/ANSI single index j of each term: 0 and the other indices of the
    fit, in increasing order. An index that is absent has the coefficient 0. """

    # --- Required data variables ---
    ZERNIKE_POLYNOMIAL_COEFFICIENTS: Dataof[ZernikePolynomialCoefficientsArray]
    """ Complex coefficients of the illumination of the aperture (multiple
    versions allowed). """
    ZERNIKE_RADIUS: Dataof[ZernikeRadiusArray]
    """ Radius of the unit disc of the polynomials on the aperture, along x, in
    meters (multiple versions allowed). It can differ from half the dish
    diameter. A published scale eta of the diameter gives
    eta dish_diameter / 2. """

    # --- Required Attributes ---
    data_groups: Attr[ZernikeDataGroupsDict]
    normalization: Attr[AllowedNormalizations]
    """ Scale of the coefficients (see :py:data:`AllowedNormalizations`).
    ``jones_beam_center``: the Jones matrix on the beam axis is the identity, by
    multiplication with its inverse from the left. ``first_parallel_hand``: the
    first parallel hand is 1 on the axis, with one factor for all planes.
    ``none``: one unknown matrix, multiplied from the left. """
    dish_diameter: Attr[QuantityInMetersArray]
    """ Nominal diameter of the main reflector, in meters. The transform to the
    beam uses ``ZERNIKE_RADIUS`` and not this value. """
    max_radius_1ghz: Attr[QuantityInRadiansArray]
    """ Radius from the beam centre, in radians at 1 GHz, out to which the
    model describes the beam. It scales as 1 / frequency. The model says
    nothing beyond it. For data with the same angular size at all frequencies
    it is the smallest product of their radius and the frequency in GHz. The
    producer records in ``provenance`` how it was found. """

    # --- Optional Coordinates ---
    elevation: Coordof[ElevationCoordArray] | None = None
    """ Pointing elevation of each set of coefficients. A model without this
    dimension is used at all elevations. """
    radial_order: Coord[Coefficient, numpy.int64] | None = None
    """ Radial order n of each term. Optional, together with
    ``azimuthal_frequency``. """
    azimuthal_frequency: Coord[Coefficient, numpy.int64] | None = None
    """ Azimuthal frequency m of each term: ``m >= 0`` for ``cos(m theta)``,
    ``m < 0`` for ``sin(|m| theta)``. Optional, together with
    ``radial_order``. """

    # --- Optional data variables ---
    ZERNIKE_AXIS_RATIO: Dataof[ZernikeAxisRatioArray] | None = None
    """ Radius of the disc along y (elevation) divided by the radius along x
    (azimuth) (multiple versions allowed). Without it the disc is a circle. A
    consumer that ignores it gets a wrong beam. """

    # --- Optional Attributes ---
    antenna_type: Attr[str] | None = None
    """ Type of the antennas that the model describes, for a telescope with
    several types, for example 'DA' for the antennas DA41 to DA65 of ALMA.
    Without it the model holds for all antennas of the telescope. """
    antenna_names: Attr[list[str]] | None = None
    """ Names of the antennas that the model describes, for a model of single
    antennas, for example from holography. A name has no station: 'ea25' and not
    'ea25_W08'. """
    blockage_diameter: Attr[QuantityInMetersArray] | None = None
    """ Diameter of the central blockage that the model assumes, in meters. The
    coefficients already contain its effect: its shadow and that of the support
    legs are part of the illumination. """
    band: Attr[str] | None = None
    """ Receiver band: the letters that the telescope uses, for example 'Ku', or
    ``band`` and the number, for example 'band3' for Band 3 of ALMA. """
    model_method: Attr[AllowedModelMethods] | None = None
    """ How the model was made (see :py:data:`AllowedModelMethods`). """

    # --- Fixed Attributes ---
    _: KW_ONLY
    type: Attr[Literal["zernike_polynomial_coefficients"]] = (
        "zernike_polynomial_coefficients"
    )
    """ Dataset type. Should be ``"zernike_polynomial_coefficients"``. """
    domain: Attr[Literal["aperture"]] = "aperture"
    """ Where the functions of the basis are defined. Should be ``"aperture"``:
    the coefficients describe the illumination of the aperture. Coefficients of
    a fit to the beam on the sky, for example those of eidos, are not of this
    type. """
    basis: Attr[Literal["zernike_osa"]] = "zernike_osa"
    """ Functions of the expansion. Should be ``"zernike_osa"``: the normalized
    Zernike polynomials of the Conventions page, with theta from +x towards
    +y. """
    aperture_frame: Attr[Literal["altaz"]] = "altaz"
    """ Axes of x and y. Should be ``"altaz"``, the frame of a voltage pattern
    image: +x towards increasing azimuth, +y towards increasing elevation,
    parallel to l and m. The origin of x and y is the centre of the disc, the
    origin of l and m the beam centre. """


# Data variable and its array schema, by data group role
_DATA_GROUP_ROLES = {
    "coefficients": (
        "ZERNIKE_POLYNOMIAL_COEFFICIENTS",
        ZernikePolynomialCoefficientsArray,
    ),
    "zernike_radius": ("ZERNIKE_RADIUS", ZernikeRadiusArray),
    "zernike_axis_ratio": ("ZERNIKE_AXIS_RATIO", ZernikeAxisRatioArray),
}

_POLARIZATION_LABELS = [
    list(CIRCULAR_CORRELATIONS),
    list(LINEAR_CORRELATIONS),
    ["RR", "LL"],
    ["XX", "YY"],
    ["RR"],
    ["LL"],
    ["XX"],
    ["YY"],
]

#: Schemas of the models that a node of a store can hold, by dataset type. A
#: further type derives from AntennaResponseModelXdsBase, adds its roles to the
#: dictionaries of the data groups and gets an entry here, a value check
#: (register_dataset_check), a section for its basis on the Conventions page and
#: an entry in scripts/export_schema.py, the Makefile and
#: tests/unit/schema/test_export.py.
_MODEL_SCHEMAS = {
    ZernikePolynomialCoefficientsXds.type: ZernikePolynomialCoefficientsXds
}

#: Largest allowed error of the response on the beam axis
_NORMALIZATION_TOLERANCE = 1e-9


def _zernike_nm(index) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Radial order n and azimuthal frequency m of Zernike polynomials.

    :param index: OSA/ANSI single indices j = (n (n + 2) + m) / 2
    :returns: n and m of each index
    """

    index = numpy.asarray(index, dtype=numpy.int64)
    n = numpy.floor((numpy.sqrt(8.0 * index + 1) - 1) / 2).astype(numpy.int64)
    return n, 2 * index - n * (n + 2)


def check_zpc(zpc_xds: xarray.Dataset) -> SchemaIssues:
    """Check a Zernike polynomial coefficients dataset against its schema.

    The same as :py:func:`~xradio.schema.check.check_dataset` with
    :py:class:`ZernikePolynomialCoefficientsXds`. Besides the structure it
    checks the data groups, the order and the range of the values, that
    ``creator`` and ``provenance`` hold JSON values, and that the response on
    the beam axis is the one that ``normalization`` states. For this it reads the
    data variables. It cannot find a wrong frame, a wrong basis, a
    multiplication from the right, a factor that ``none`` does not allow, or a
    value in another unit than it states.

    :param zpc_xds: Dataset to check
    :returns: :py:class:`~xradio.schema.check.SchemaIssues` found
    """

    return check_dataset(zpc_xds, ZernikePolynomialCoefficientsXds)


def check_arm(arm_xdt: xarray.DataTree) -> SchemaIssues:
    """Check an antenna response model store.

    The root must hold no data, and its attribute ``default_node`` must name
    one of the nodes. Each node must be one model dataset, which is checked
    with :py:func:`~xradio.schema.check.check_dataset`.

    :param arm_xdt: Store to check
    :returns: :py:class:`~xradio.schema.check.SchemaIssues` found
    :raises TypeError: If ``arm_xdt`` is not a DataTree
    """

    if not isinstance(arm_xdt, xarray.DataTree):
        raise TypeError(
            f"check_arm: Expected xarray.DataTree, but got {type(arm_xdt)}!"
        )
    issues = SchemaIssues()
    names = list(arm_xdt.children)
    if arm_xdt.has_data:
        issues.add(
            _issue("", "/", "The root must not hold data variables or coordinates!")
        )
    if not names:
        issues.add(_issue("", "/", "The store holds no model!"))
    for name, node in arm_xdt.children.items():
        dataset_type = node.attrs.get("type")
        if not node.has_data or node.children:
            issues.add(
                _issue(
                    "",
                    f"/{name}",
                    "A node must be one model dataset, without child nodes!",
                )
            )
        elif not isinstance(dataset_type, str) or dataset_type not in _MODEL_SCHEMAS:
            issues.add(
                _issue(
                    "",
                    f"/{name}",
                    "A node must be an antenna response model!",
                    dataset_type,
                    list(_MODEL_SCHEMAS),
                )
            )
        else:
            # The dimensions of the root have been reported
            issues += check_dataset(
                node.dataset, _MODEL_SCHEMAS[dataset_type], set(arm_xdt.dims)
            ).at_path("", f"/{name}")
    default_node = arm_xdt.attrs.get("default_node")
    if names and not (isinstance(default_node, str) and default_node in names):
        issues.add(
            _issue(
                "attrs",
                "default_node",
                "Attribute must name a node of the store!",
                default_node,
                names,
            )
        )
    return issues


def _check_zpc_values(zpc_xds: xarray.Dataset) -> SchemaIssues:
    """Check the rules that the schema classes cannot express.

    :param zpc_xds: Dataset, which can have the issues that check_dataset
        reports
    :returns: Schema issues found
    """

    issues = check_schema_version(zpc_xds, ZPC_SCHEMA_VERSION)
    issues += check_data_groups(
        zpc_xds,
        ZernikePolynomialCoefficientsXds,
        {role: schema for role, (_, schema) in _DATA_GROUP_ROLES.items()},
    )
    issues += _check_coordinates(zpc_xds)
    issues += _check_data_group_names(zpc_xds)
    issues += _check_attribute_values(zpc_xds)
    issues += _check_data_var_values(zpc_xds)
    return issues


def _issue(
    kind: str, name: str, message: str, found=None, expected=None
) -> SchemaIssue:
    """Schema issue of one coordinate, data variable, attribute or node."""

    return SchemaIssue([(kind, name)], message, found, expected)


def _coordinate_values(
    zpc_xds: xarray.Dataset, name: str, kind: str, dim: str | None = None
) -> numpy.ndarray | None:
    """Values of a coordinate, or None if it is absent or check_dataset
    reports it.

    :param zpc_xds: Dataset
    :param name: Name of the coordinate
    :param kind: Kind of its numpy dtype
    :param dim: Its dimension, by default the one with its name
    :returns: Values
    """

    # Not coords.get(), which gives a dimension without coordinate an index
    if name not in zpc_xds.coords:
        return None
    coord = zpc_xds.coords[name]
    if coord.dims != (dim or name,) or coord.dtype.kind != kind:
        return None
    return coord.values


def _attribute_value(zpc_xds: xarray.Dataset, name: str, types):
    """Value of an attribute, or None if it is absent or check_dataset reports
    its type.

    :param zpc_xds: Dataset
    :param name: Name of the attribute
    :param types: Allowed types
    :returns: Value
    """

    value = zpc_xds.attrs.get(name)
    return value if isinstance(value, types) and not isinstance(value, bool) else None


def _quantity_value(zpc_xds: xarray.Dataset, name: str) -> float | None:
    """Value of a quantity attribute, or None if it is absent or check_dataset
    reports it.

    :param zpc_xds: Dataset
    :param name: Name of the attribute
    :returns: Value
    """

    quantity = zpc_xds.attrs.get(name)
    if isinstance(quantity, xarray.DataArray):
        quantity = quantity.to_dict()
    value = quantity.get("data") if isinstance(quantity, dict) else None
    if isinstance(value, numpy.ndarray) and value.ndim == 0:
        value = value.item()
    return value if isinstance(value, float) else None


def _versions(zpc_xds: xarray.Dataset, name: str) -> list[str]:
    """Names of the versions of a data variable that a dataset has.

    :param zpc_xds: Dataset
    :param name: Name of the data variable in the schema
    :returns: Names
    """

    schema = xarray_dataclass_to_dataset_schema(ZernikePolynomialCoefficientsXds)
    (data_var_schema,) = (ref for ref in schema.data_vars if ref.name == name)
    return matching_data_var_names(zpc_xds.data_vars, data_var_schema)


def _check_coordinates(zpc_xds: xarray.Dataset) -> SchemaIssues:
    """Check the values of the coordinates.

    :param zpc_xds: Dataset
    :returns: Schema issues found
    """

    issues = SchemaIssues()

    frequency = _coordinate_values(zpc_xds, "frequency", "f")
    if frequency is not None and not (
        frequency.size
        and numpy.isfinite(frequency).all()
        and (frequency > 0).all()
        and (numpy.diff(frequency) > 0).all()
    ):
        issues.add(
            _issue(
                "coords",
                "frequency",
                "Frequencies must be finite, positive and strictly increasing, with "
                "at least one!",
                frequency.tolist(),
            )
        )

    polarization = _coordinate_values(zpc_xds, "polarization", "U")
    if polarization is not None and polarization.tolist() not in _POLARIZATION_LABELS:
        issues.add(
            _issue(
                "coords",
                "polarization",
                "Polarization labels must be the elements of one Jones matrix, or "
                "one or both of its parallel hands, in this order!",
                polarization.tolist(),
                _POLARIZATION_LABELS,
            )
        )

    issues += _check_index(zpc_xds)

    elevation = _coordinate_values(zpc_xds, "elevation", "f")
    if "elevation" in zpc_xds.dims and "elevation" not in zpc_xds.coords:
        issues.add(
            _issue("coords", "elevation", "Required coordinate 'elevation' is missing!")
        )
    elif elevation is not None and not (
        elevation.size
        and (elevation > 0).all()
        and (elevation <= math.pi / 2).all()
        and (numpy.diff(elevation) > 0).all()
    ):
        issues.add(
            _issue(
                "coords",
                "elevation",
                "Elevations must strictly increase, with 0 < elevation <= pi/2 "
                "(radians)!",
                elevation.tolist(),
            )
        )
    return issues


def _check_index(zpc_xds: xarray.Dataset) -> SchemaIssues:
    """Check the index of the terms and the orders n and m that belong to it.

    :param zpc_xds: Dataset
    :returns: Schema issues found
    """

    issues = SchemaIssues()
    index = _coordinate_values(zpc_xds, "coefficient", "i")
    valid = index is not None and (index >= 0).all() and (numpy.diff(index) > 0).all()
    if index is not None and not valid:
        issues.add(
            _issue(
                "coords",
                "coefficient",
                "Indices must not be negative and must strictly increase!",
                index.tolist(),
            )
        )
    elif valid and 0 not in index:
        issues.add(
            _issue(
                "coords",
                "coefficient",
                "Index 0 is missing: it alone sets the response on the beam axis!",
                index.tolist(),
            )
        )

    orders = ("radial_order", "azimuthal_frequency")
    for name, other in (orders, orders[::-1]):
        if name not in zpc_xds.coords and other in zpc_xds.coords:
            issues.add(
                _issue(
                    "coords",
                    name,
                    f"Coordinate '{name}' is missing: '{other}' needs it!",
                )
            )
    if valid:
        for name, expected in zip(orders, _zernike_nm(index), strict=True):
            values = _coordinate_values(zpc_xds, name, "i", "coefficient")
            if values is not None and not numpy.array_equal(values, expected):
                issues.add(
                    _issue(
                        "coords",
                        name,
                        "Values do not agree with the index j = (n (n + 2) + m) / 2!",
                        values.tolist(),
                        [expected.tolist()],
                    )
                )
    return issues


def _check_data_group_names(zpc_xds: xarray.Dataset) -> SchemaIssues:
    """Check that the data groups name each version of the data variables, and
    that the variables of a group fit together.

    :param zpc_xds: Dataset
    :returns: Schema issues found
    """

    issues = SchemaIssues()
    data_groups = _attribute_value(zpc_xds, "data_groups", dict) or {}
    groups = {
        group_name: {
            role: name for role, name in group.items() if isinstance(name, str)
        }
        for group_name, group in data_groups.items()
        if isinstance(group, dict)
    }

    group_schema = xarray_dataclass_to_dict_schema(ZernikeDataGroupDict)
    required_roles = {
        attr.name for attr in group_schema.attributes if not attr.optional
    }
    for role, (canonical_name, _) in _DATA_GROUP_ROLES.items():
        named = [group.get(role) for group in groups.values()]
        # The group or the required role that is absent has been reported
        if role in required_roles and ("base" not in groups or None in named):
            continue
        versions = _versions(zpc_xds, canonical_name)
        for name in versions:
            if name not in named:
                issues.add(
                    _issue(
                        "data_vars",
                        name,
                        f"No data group names this data variable as its '{role}'!",
                    )
                )
        for name in dict.fromkeys(named):
            if name in zpc_xds.data_vars and name not in versions:
                issues.add(
                    _issue(
                        "data_vars",
                        name,
                        f"A data group names this data variable as its '{role}', but "
                        f"it is not a version of {canonical_name}!",
                    )
                )

    def depends_on_elevation(name):
        return name in zpc_xds.data_vars and "elevation" in zpc_xds[name].dims

    if (
        "elevation" in zpc_xds.dims
        and _versions(zpc_xds, "ZERNIKE_POLYNOMIAL_COEFFICIENTS")
        and not any(depends_on_elevation(name) for name in zpc_xds.data_vars)
    ):
        issues.add(
            _issue("coords", "elevation", "No data variable depends on the elevation!")
        )
    for group_name, group in groups.items():
        coefficients = group.get("coefficients")
        if coefficients not in zpc_xds.data_vars or depends_on_elevation(coefficients):
            continue
        for role in _DATA_GROUP_ROLES:
            if depends_on_elevation(name := group.get(role)):
                issues.add(
                    _issue(
                        "data_vars",
                        name,
                        "Data variable depends on the elevation, but the coefficients "
                        f"of data group '{group_name}' do not!",
                    )
                )
    return issues


def _check_attribute_values(zpc_xds: xarray.Dataset) -> SchemaIssues:
    """Check the values of the attributes that have no vocabulary.

    :param zpc_xds: Dataset
    :returns: Schema issues found
    """

    issues = SchemaIssues()
    for name in ("dish_diameter", "max_radius_1ghz"):
        value = _quantity_value(zpc_xds, name)
        if value is not None and not 0 < value < math.inf:
            issues.add(
                _issue("attrs", name, "Value must be finite and positive!", value)
            )
    blockage = _quantity_value(zpc_xds, "blockage_diameter")
    dish = _quantity_value(zpc_xds, "dish_diameter")
    if blockage is not None and not (
        blockage >= 0 and (dish is None or not dish > 0 or blockage < dish)
    ):
        issues.add(
            _issue(
                "attrs",
                "blockage_diameter",
                "Value must not be negative and must be smaller than dish_diameter!",
                blockage,
            )
        )
    for name in ("telescope_name", "antenna_type", "band"):
        if _attribute_value(zpc_xds, name, str) == "":
            issues.add(_issue("attrs", name, "Value must not be empty!"))
    antenna_names = _attribute_value(zpc_xds, "antenna_names", list)
    if antenna_names is not None and (not antenna_names or "" in antenna_names):
        issues.add(
            _issue(
                "attrs",
                "antenna_names",
                "Names must not be empty, with at least one!",
                antenna_names,
            )
        )
    for name in ("creator", "provenance"):
        issues += _check_json(_attribute_value(zpc_xds, name, dict)).at_path(
            "attrs", name
        )
    return issues


def _check_json(value) -> SchemaIssues:
    """Check that a Zarr store can hold a value and gives it back unchanged.

    :param value: Value, with its elements if it is a dictionary or a list
    :returns: Schema issues found, with the path from this value
    """

    issues = SchemaIssues()
    if isinstance(value, dict):
        for key, element in value.items():
            if isinstance(key, str):
                issues += _check_json(element).at_path("", key)
            else:
                issues.add(SchemaIssue([], "Keys must be strings!", key))
    elif isinstance(value, list):
        for index, element in enumerate(value):
            issues += _check_json(element).at_path("", str(index))
    elif not (
        value is None
        or isinstance(value, str | int)
        or (isinstance(value, float) and math.isfinite(value))
    ):
        issues.add(
            SchemaIssue(
                [],
                "Not a JSON value: use str, int, finite float, bool, None, and lists "
                "and dictionaries of them!",
                value,
            )
        )
    return issues


def _check_data_var_values(zpc_xds: xarray.Dataset) -> SchemaIssues:
    """Check the values of each version of the data variables, and the scale of
    the coefficients against the ``normalization``.

    :param zpc_xds: Dataset
    :returns: Schema issues found
    """

    issues = SchemaIssues()
    for name in _versions(zpc_xds, "ZERNIKE_RADIUS") + _versions(
        zpc_xds, "ZERNIKE_AXIS_RATIO"
    ):
        values = zpc_xds[name].values
        if values.dtype.kind == "f" and not (
            numpy.isfinite(values).all() and (values > 0).all()
        ):
            issues.add(_issue("data_vars", name, "Values must be finite and positive!"))

    labels = _coordinate_values(zpc_xds, "polarization", "U")
    index = _coordinate_values(zpc_xds, "coefficient", "i")
    # Other labels and indices have been reported
    planes_known = (
        labels is not None
        and labels.tolist() in _POLARIZATION_LABELS
        and index is not None
        and index[:1].tolist() == [0]
        and (numpy.diff(index) > 0).all()
    )
    normalization = _attribute_value(zpc_xds, "normalization", str)
    for name in _versions(zpc_xds, "ZERNIKE_POLYNOMIAL_COEFFICIENTS"):
        coefficients = zpc_xds[name]
        if coefficients.dtype.kind != "c":
            continue
        values = coefficients.values
        if not numpy.isfinite(values).all():
            issues.add(
                _issue(
                    "data_vars",
                    name,
                    "Coefficients must be finite: leave out a frequency without a "
                    "model!",
                )
            )
            continue
        if not planes_known or coefficients.dims[-2:] != (
            "polarization",
            "coefficient",
        ):
            continue
        on_axis = math.pi * values[..., 0]
        parallel = numpy.array([label[0] == label[1] for label in labels])
        if (on_axis[..., parallel] == 0).any():
            issues.add(
                _issue(
                    "data_vars",
                    name,
                    "A parallel hand is 0 on the beam axis: leave out a frequency "
                    "without a model!",
                )
            )
            continue
        if normalization == "jones_beam_center":
            error = on_axis - parallel
            rule = "Jones matrix on the beam axis must be the identity"
        elif normalization == "first_parallel_hand":
            error = on_axis[..., 0] - 1
            rule = "First parallel hand on the beam axis must be 1"
        else:
            continue
        largest = numpy.abs(error).max(initial=0)
        if largest > _NORMALIZATION_TOLERANCE:
            issues.add(
                _issue(
                    "data_vars",
                    name,
                    f"{rule} for normalization '{normalization}': pi times the "
                    f"coefficients of index 0 are off by up to {largest:.1e}, "
                    f"allowed are {_NORMALIZATION_TOLERANCE:.0e}!",
                )
            )
    return issues


# check_dataset, check_datatree and the constructor run the value checks
register_dataset_check(ZernikePolynomialCoefficientsXds, _check_zpc_values)
