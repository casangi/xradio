"""
Schemas of the xradio calibration datasets.

A calibration dataset holds the solutions of one calibration solve, of one
calibration type: for example the bandpass, or the phases, delays and rates
of a fringe fit. Each calibration type has its own dataset schema, which
fixes its ``type`` attribute (for example ``"bandpass_calibration"``), so
that :py:func:`~xradio.schema.check.check_datatree` checks every calibration
dataset of a data tree against the schema of its type. The schemas share the
coordinates, the sampling arrays and the attributes defined here, and the
quantities of :py:mod:`xradio.schema.measures`. The catalogue
(:py:data:`CALIBRATION_DATASET_SCHEMAS`) covers the range of shapes that
calibration data takes, without being exhaustive. An application can declare
a calibration type that it lacks as an extension dataset (see the schema
documentation), deriving its schema from :py:class:`CalibrationXdsBase`.

The datasets follow these conventions:

* One data variable per calibrated quantity, named for the quantity, for
  example ``GAIN``, or ``PHASE``, ``DELAY`` and ``RATE``. Each has one
  ``units`` attribute, fixed by its schema, and exactly the dimensions on
  which the quantity depends. Quantities of different units are never stacked
  into one data variable.
* A missing dimension and a dimension of length one are different: a
  quantity without a ``frequency`` dimension does not depend on frequency,
  while one whose ``frequency`` dimension has length one has a single
  solution for the band (as a delay does).
* Dimensions are ordered ``direction``, ``time``, ``antenna_name``,
  ``frequency``, ``receptor_label``, then the label dimension of the
  components of a quantity: ``parameter_label`` or ``cartesian_pos_label``.
* ``receptor_label`` holds receptor positions, as the ``receptor_label`` of
  the ``antenna_xds`` of the calibrated measurement sets, and
  ``polarization_type`` the polarization of the receptor at each position,
  as in the ``antenna_xds``.
* A Jones matrix is a ``GAIN`` over ``receptor_label`` (rows: the receptor
  at each position) and ``parameter_label`` (columns: the nominal
  polarizations ``X`` and ``Y``, or ``R`` and ``L``, to which each receptor
  responds). Its element ``(receptor_label=pos, parameter_label=p)`` is the
  response of the receptor at position ``pos`` to polarization ``p``. The
  layout is row major: with the rows named by their polarizations,
  flattening the two dimensions gives the elements in the order of the
  correlations of the measurement set ``polarization`` coordinate, for
  example ``XX``, ``XY``, ``YX``, ``YY``. The ``jones_structure`` attribute
  says which elements of the matrix a ``GAIN`` holds.
* One boolean ``FLAG`` per dataset marks whole solutions bad. It has the
  dimensions that the quantities of the dataset have, except
  ``receptor_label``, ``parameter_label`` and ``cartesian_pos_label``: these
  index the components of one solution, which is unusable if one of them is.
* ``direction`` indexes the directions (facets) within one field of view of
  a direction-dependent calibration. Only the direction-dependent calibration
  types have it.

These conventions and the catalogue are translated from the gain-skeletons
demonstrator (https://github.com/JSKenyon/gain-skeletons), following the
correspondence of VIPER-CalSchemaSynthesis
(https://github.com/dessmalljive/VIPER-CalSchemaSynthesis), with the units,
measures and coordinates of the xradio schemas.
"""

from __future__ import annotations

import dataclasses
from dataclasses import KW_ONLY
from typing import Literal

import numpy

from xradio.measurement_set.schema import (
    QuantityInPerSquareMetersArray,
    UnitsDimensionless,
)
from xradio.schema.bases import (
    dict_schema,
    xarray_dataarray_schema,
    xarray_dataset_schema,
)
from xradio.schema.coordinates import (
    AntennaNameArrayBase,
    FrequencyCoordArrayBase,
    ReceptorLabelArrayBase,
    ScanArrayBase,
    TimeCoordArrayBase,
)
from xradio.schema.dimensions import (
    ZD,
    AntennaName,
    CartesianPosLabel,
    Frequency,
    ReceptorLabel,
    SkyDirLabel,
    Time,
)
from xradio.schema.info import CreatorDictBase, SchemaVersionAttrs
from xradio.schema.measures import (
    AllowedSpectralCoordFrames,
    FrequencySamplingArrayBase,
    QuantityArrayBase,
    QuantityInHertzArray,
    QuantityInMetersArray,
    QuantityInRadiansArray,
    QuantityInSecondsArray,
    SkyCoordArray,
    SpectralCoordArray,
    TimeSamplingArrayBase,
)
from xradio.schema.typing import Attr, Coord, Coordof, Data, Dataof

CALIBRATION_SCHEMA_VERSION = "0.0.1"
""" Current version of the calibration schemas (semantic versioning).
Calibration datasets carry it in their ``schema_version`` attribute. """

# Dimensions
Direction = Literal["direction"]
""" Direction dimension: the directions (facets) within one field of view of
a direction-dependent calibration. """
ParameterLabel = Literal["parameter_label"]
""" Labels of the components of one calibrated quantity, such as the columns
of a Jones matrix. """


# Coordinates
@xarray_dataarray_schema
class TimeCoordArray(TimeCoordArrayBase):
    """Time coordinate of the calibration datasets: the midpoint of the time
    interval of each solution. See also
    :py:class:`~xradio.schema.measures.TimeArray`."""

    integration_time: Attr[QuantityInSecondsArray] = None
    """ The nominal solution interval. Units of seconds. """


@xarray_dataarray_schema
class FrequencyCoordArray(FrequencyCoordArrayBase):
    """Frequency coordinate of the calibration datasets: the center of the
    frequency interval of each solution, a channel for channel-resolved
    solutions or the band for one solution per band (a ``frequency``
    dimension of length one), with ``channel_width`` the width of the
    interval."""

    spectral_window_name: Attr[str]
    """ Name of the spectral window of the calibrated data, as the
    ``spectral_window_name`` of its frequency coordinate. """
    reference_frequency: Attr[SpectralCoordArray]
    """ The frequency at which a parameterised frequency dependence has the
    value of its offset: the phase ramp of a delay, for example, is
    ``PHASE + 2 * pi * DELAY * (frequency - reference_frequency)``. """

    _: KW_ONLY

    channel_width: Attr[QuantityInHertzArray]
    """ The width of the frequency interval of each solution. """
    observer: Attr[AllowedSpectralCoordFrames]
    """ Spectral reference frame of the frequencies, as the ``observer`` of the
    frequency coordinate of the calibrated data (typically ``"TOPO"``). """


@xarray_dataarray_schema
class AntennaNameArray(AntennaNameArrayBase):
    """Antenna name coordinate of the calibration datasets: the names of the
    calibrated antennas, as in the ``antenna_xds`` of the calibrated
    measurement sets."""


@xarray_dataarray_schema
class ReceptorLabelArray(ReceptorLabelArrayBase):
    """Receptor label coordinate of the calibration datasets: the positions
    of the receptors of the feed of each antenna (the rows of a Jones
    matrix). The labels are those of the ``receptor_label`` coordinate of the
    ``antenna_xds`` of the calibrated measurement sets, and the
    ``polarization_type`` coordinate gives the polarization of the receptor
    at each position for each antenna. The labels are positions, for example
    ``pol_0`` and ``pol_1``, not polarizations, so that they are the same for
    linear and circular feeds."""

    data: Data[ReceptorLabel, str]
    """ Receptor positions, as in the ``antenna_xds``. """
    long_name: Attr[str] | None = "Receptor label"


@xarray_dataarray_schema
class ParameterLabelArray:
    """Parameter label coordinate: the labels of the components of one
    calibrated quantity. For a Jones matrix, the columns, labelled by the
    nominal polarizations to which each receptor responds (``X`` and ``Y``
    for linear feeds, ``R`` and ``L`` for circular feeds). It never labels
    different quantities: each quantity is a data variable of its own."""

    data: Data[ParameterLabel, str]
    """ Component labels. """
    long_name: Attr[str] | None = "Parameter label"


@xarray_dataarray_schema
class DirectionCoordArray:
    """Direction coordinate of the direction-dependent calibration datasets:
    an index of the directions (facets) within one field of view. The optional
    ``CENTER_DIRECTION`` data variable gives the sky coordinates of each
    direction."""

    data: Data[Direction, numpy.int64 | numpy.int32]
    """ Direction index. """
    long_name: Attr[str] | None = "Direction index"


# Calibrated quantities. The quantities in units that the xradio schemas
# share (radians, seconds, meters and electrons per square meter) are the
# quantity arrays of xradio.schema.measures and xradio.measurement_set.schema.
@xarray_dataarray_schema
class GainArray:
    """Complex gains: elements of the Jones matrices of the antennas. Which
    elements a dataset holds is given by its ``jones_structure`` attribute."""

    data: Data[ZD, numpy.complex64 | numpy.complex128]
    """ Complex gain. """
    units: Attr[UnitsDimensionless] = "dimensionless"
    """ Units of the gains. Should be ``"dimensionless"``. """


@xarray_dataarray_schema
class QuantityDimensionlessArray(QuantityArrayBase):
    """
    Quantity without units, such as a delay rate or an optical depth
    """

    units: Attr[UnitsDimensionless]


@xarray_dataarray_schema
class SolutionFlagArray:
    """Solution flags: ``True`` marks a whole solution bad, every component
    of every calibrated quantity of the dataset at that point."""

    data: Data[ZD, bool]
    """ Solution flag. """
    long_name: Attr[str] | None = "Solution flag"


# Sampling data variables
@xarray_dataarray_schema
class TimeSamplingArray(TimeSamplingArrayBase):
    """Time sampling of the solutions, such as the ``TIME_CENTROID`` of the
    data from which each solution was derived, which includes the effects of
    missing data unlike the ``time`` coordinate."""

    data: Data[tuple[Time] | tuple[Time, AntennaName], float]
    """ Time centroid of the data of each solution (of each antenna). """
    time: Coordof[TimeCoordArray]
    antenna_name: Coordof[AntennaNameArray] | None = None


@xarray_dataarray_schema
class FrequencyCentroidArray(FrequencySamplingArrayBase):
    """Frequency centroid of the data from which each solution was derived,
    which includes the effects of missing data unlike the ``frequency``
    coordinate."""

    data: Data[tuple[Frequency] | tuple[Time, AntennaName, Frequency], float]
    """ Frequency centroid of the data of each solution (of each antenna). """
    frequency: Coordof[FrequencyCoordArray]
    time: Coordof[TimeCoordArray] | None = None
    antenna_name: Coordof[AntennaNameArray] | None = None


@xarray_dataarray_schema
class EffectiveChannelWidthArray(FrequencySamplingArrayBase):
    """Effective width of the frequency interval of each solution, which
    includes the effects of missing data unlike ``channel_width``."""

    data: Data[tuple[Frequency] | tuple[Time, AntennaName, Frequency], float]
    """ Effective frequency width of the data of each solution (of each
    antenna). """
    frequency: Coordof[FrequencyCoordArray]
    time: Coordof[TimeCoordArray] | None = None
    antenna_name: Coordof[AntennaNameArray] | None = None


@xarray_dataarray_schema
class ScanArray(ScanArrayBase):
    """Scan name coordinate of the calibration datasets: the scan of the data
    of each solution."""


# Information
@dict_schema
class CreatorDict(CreatorDictBase):
    """Software that created the calibration dataset."""


# Dataset bases
@dataclasses.dataclass(init=True, repr=False, eq=False, frozen=True)
class CalibrationXdsBase(SchemaVersionAttrs):
    """Base of the calibration dataset schemas: what every calibration
    dataset holds besides its calibrated quantities and their coordinates.
    Each calibration type derives its schema from it (or from
    :py:class:`SpectralCalibrationXdsBase`), adding its coordinates, its
    quantities, its ``FLAG`` and its ``type``."""

    _: KW_ONLY

    creator: Attr[CreatorDict]
    """ Creator information (software, version). """
    creation_date: Attr[str]
    """ Date the calibration dataset was created. Format: YYYY-MM-DDTHH:mm:ss.SSS (ISO 8601). """
    description: Attr[str] | None = None
    """ Description of the calibration solutions. """
    reference_antenna: Attr[str] | None = None
    """ Name of the reference antenna, if the solve used one. """

    field_name: Coord[Time, str] | None = None
    """ Field name of each solution, if each solution derives from the data
    of one field. """
    scan_name: Coordof[ScanArray] | None = None
    """ Scan name of each solution, if each solution derives from the data of
    one scan. """

    TIME_CENTROID: Dataof[TimeSamplingArray] | None = None
    """ The time centroid of the data of each solution, which includes the
    effects of missing data unlike the ``time`` coordinate. """


@dataclasses.dataclass(init=True, repr=False, eq=False, frozen=True)
class SpectralCalibrationXdsBase(CalibrationXdsBase):
    """Base of the schemas of the calibration types with a ``frequency``
    dimension: :py:class:`CalibrationXdsBase` with the frequency sampling of
    the solutions."""

    _: KW_ONLY

    FREQUENCY_CENTROID: Dataof[FrequencyCentroidArray] | None = None
    """ The frequency centroid of the data of each solution, which includes
    the effects of missing data unlike the ``frequency`` coordinate. """
    EFFECTIVE_CHANNEL_WIDTH: Dataof[EffectiveChannelWidthArray] | None = None
    """ The width of the frequency interval of each solution, which includes
    the effects of missing data unlike ``channel_width``. """


# Calibration types, direction independent
@xarray_dataset_schema
class PhenomenologicalGainXds(SpectralCalibrationXdsBase):
    """General Jones matrix of each antenna, which describes its response
    without attributing it to a physical cause (conventionally ``J``):
    ``GAIN`` holds every element of the matrix, the rows on
    ``receptor_label`` and the columns on ``parameter_label``."""

    time: Coordof[TimeCoordArray]
    antenna_name: Coordof[AntennaNameArray]
    frequency: Coordof[FrequencyCoordArray]
    receptor_label: Coordof[ReceptorLabelArray]
    polarization_type: Coord[tuple[AntennaName, ReceptorLabel], str]
    """ Polarization type to which the receptor at each position responds
    (``"X"``, ``"Y"``, ``"R"`` or ``"L"``), as in the ``antenna_xds``. """
    parameter_label: Coordof[ParameterLabelArray]
    """ The nominal polarizations to which each receptor responds, the
    columns of the Jones matrix, for example ``["X", "Y"]`` or
    ``["R", "L"]``. """

    GAIN: Data[
        tuple[Time, AntennaName, Frequency, ReceptorLabel, ParameterLabel],
        GainArray,
    ]
    """ Jones matrix elements: the response of the receptor at each position
    to each nominal polarization. """
    FLAG: Data[tuple[Time, AntennaName, Frequency], SolutionFlagArray]
    """ Solution flags. """

    _: KW_ONLY

    type: Attr[Literal["phenomenological_gain_calibration"]] = (
        "phenomenological_gain_calibration"
    )
    """ Type of dataset. Should be ``"phenomenological_gain_calibration"``. """
    jones_structure: Attr[Literal["full"]] = "full"
    """ ``GAIN`` holds every element of the Jones matrix. """


@xarray_dataset_schema
class AntennaGainXds(SpectralCalibrationXdsBase):
    """Electronic gain (conventionally ``G``): one complex gain per receptor,
    the diagonal of the Jones matrix, usually one solution per band (a
    ``frequency`` dimension of length one)."""

    time: Coordof[TimeCoordArray]
    antenna_name: Coordof[AntennaNameArray]
    frequency: Coordof[FrequencyCoordArray]
    receptor_label: Coordof[ReceptorLabelArray]
    polarization_type: Coord[tuple[AntennaName, ReceptorLabel], str]
    """ Polarization type to which the receptor at each position responds
    (``"X"``, ``"Y"``, ``"R"`` or ``"L"``), as in the ``antenna_xds``. """

    GAIN: Data[tuple[Time, AntennaName, Frequency, ReceptorLabel], GainArray]
    """ Complex gain of each receptor. """
    FLAG: Data[tuple[Time, AntennaName, Frequency], SolutionFlagArray]
    """ Solution flags. """

    _: KW_ONLY

    type: Attr[Literal["antenna_gain_calibration"]] = "antenna_gain_calibration"
    """ Type of dataset. Should be ``"antenna_gain_calibration"``. """
    jones_structure: Attr[Literal["diagonal"]] = "diagonal"
    """ ``GAIN`` holds the diagonal of the Jones matrix. """


@xarray_dataset_schema
class TroposphericGainXds(SpectralCalibrationXdsBase):
    """Tropospheric gain (conventionally ``T``): one complex gain per
    antenna, the same for all its receptors (a scalar Jones matrix), so
    without a ``receptor_label`` dimension."""

    time: Coordof[TimeCoordArray]
    antenna_name: Coordof[AntennaNameArray]
    frequency: Coordof[FrequencyCoordArray]

    GAIN: Data[tuple[Time, AntennaName, Frequency], GainArray]
    """ Complex gain of each antenna. """
    FLAG: Data[tuple[Time, AntennaName, Frequency], SolutionFlagArray]
    """ Solution flags. """

    _: KW_ONLY

    type: Attr[Literal["tropospheric_gain_calibration"]] = (
        "tropospheric_gain_calibration"
    )
    """ Type of dataset. Should be ``"tropospheric_gain_calibration"``. """
    jones_structure: Attr[Literal["scalar"]] = "scalar"
    """ ``GAIN`` is a scalar Jones matrix. """


@xarray_dataset_schema
class OpacityXds(SpectralCalibrationXdsBase):
    """Atmospheric opacity: the optical depth of the atmosphere. It does not
    depend on polarization, so it has no ``receptor_label`` dimension."""

    time: Coordof[TimeCoordArray]
    antenna_name: Coordof[AntennaNameArray]
    frequency: Coordof[FrequencyCoordArray]

    OPACITY: Data[tuple[Time, AntennaName, Frequency], QuantityDimensionlessArray]
    """ Optical depth. """
    FLAG: Data[tuple[Time, AntennaName, Frequency], SolutionFlagArray]
    """ Solution flags. """

    _: KW_ONLY

    type: Attr[Literal["opacity_calibration"]] = "opacity_calibration"
    """ Type of dataset. Should be ``"opacity_calibration"``. """


@xarray_dataset_schema
class BandpassXds(SpectralCalibrationXdsBase):
    """Bandpass (conventionally ``B``): one complex gain per receptor, the
    diagonal of the Jones matrix, resolved in frequency."""

    time: Coordof[TimeCoordArray]
    antenna_name: Coordof[AntennaNameArray]
    frequency: Coordof[FrequencyCoordArray]
    receptor_label: Coordof[ReceptorLabelArray]
    polarization_type: Coord[tuple[AntennaName, ReceptorLabel], str]
    """ Polarization type to which the receptor at each position responds
    (``"X"``, ``"Y"``, ``"R"`` or ``"L"``), as in the ``antenna_xds``. """

    GAIN: Data[tuple[Time, AntennaName, Frequency, ReceptorLabel], GainArray]
    """ Complex gain of each receptor and channel. """
    FLAG: Data[tuple[Time, AntennaName, Frequency], SolutionFlagArray]
    """ Solution flags. """

    _: KW_ONLY

    type: Attr[Literal["bandpass_calibration"]] = "bandpass_calibration"
    """ Type of dataset. Should be ``"bandpass_calibration"``. """
    jones_structure: Attr[Literal["diagonal"]] = "diagonal"
    """ ``GAIN`` holds the diagonal of the Jones matrix. """


@xarray_dataset_schema
class LeakageXds(SpectralCalibrationXdsBase):
    """Polarization leakage (conventionally ``D``): the off-diagonal elements
    of the Jones matrix, the response of the receptor at each position to the
    other polarization, resolved in frequency."""

    time: Coordof[TimeCoordArray]
    antenna_name: Coordof[AntennaNameArray]
    frequency: Coordof[FrequencyCoordArray]
    receptor_label: Coordof[ReceptorLabelArray]
    polarization_type: Coord[tuple[AntennaName, ReceptorLabel], str]
    """ Polarization type to which the receptor at each position responds
    (``"X"``, ``"Y"``, ``"R"`` or ``"L"``), as in the ``antenna_xds``. """

    GAIN: Data[tuple[Time, AntennaName, Frequency, ReceptorLabel], GainArray]
    """ Leakage of each receptor and channel: the off-diagonal element of
    its row of the Jones matrix. """
    FLAG: Data[tuple[Time, AntennaName, Frequency], SolutionFlagArray]
    """ Solution flags. """

    _: KW_ONLY

    type: Attr[Literal["leakage_calibration"]] = "leakage_calibration"
    """ Type of dataset. Should be ``"leakage_calibration"``. """
    jones_structure: Attr[Literal["off_diagonal"]] = "off_diagonal"
    """ ``GAIN`` holds the off-diagonal elements of the Jones matrix. """


@xarray_dataset_schema
class DelayXds(SpectralCalibrationXdsBase):
    """Delay (conventionally ``K``): a phase offset and a delay per receptor,
    which together give the phase ramp
    ``PHASE + 2 * pi * DELAY * (frequency - reference_frequency)`` across the
    band. One ramp is solved per band, so the ``frequency`` dimension has
    length one."""

    time: Coordof[TimeCoordArray]
    antenna_name: Coordof[AntennaNameArray]
    frequency: Coordof[FrequencyCoordArray]
    receptor_label: Coordof[ReceptorLabelArray]
    polarization_type: Coord[tuple[AntennaName, ReceptorLabel], str]
    """ Polarization type to which the receptor at each position responds
    (``"X"``, ``"Y"``, ``"R"`` or ``"L"``), as in the ``antenna_xds``. """

    PHASE: Data[
        tuple[Time, AntennaName, Frequency, ReceptorLabel], QuantityInRadiansArray
    ]
    """ Phase at the reference frequency. """
    DELAY: Data[
        tuple[Time, AntennaName, Frequency, ReceptorLabel], QuantityInSecondsArray
    ]
    """ Delay: the slope of the phase ramp, divided by ``2 * pi``. """
    FLAG: Data[tuple[Time, AntennaName, Frequency], SolutionFlagArray]
    """ Solution flags. """

    _: KW_ONLY

    type: Attr[Literal["delay_calibration"]] = "delay_calibration"
    """ Type of dataset. Should be ``"delay_calibration"``. """


@xarray_dataset_schema
class AntennaPositionsXds(CalibrationXdsBase):
    """Antenna position corrections: an offset of the position of each
    antenna, which depends on neither frequency nor polarization, so it has
    neither a ``frequency`` nor a ``receptor_label`` dimension."""

    time: Coordof[TimeCoordArray]
    antenna_name: Coordof[AntennaNameArray]

    ANTENNA_POSITION_OFFSET: Data[
        tuple[Time, AntennaName, CartesianPosLabel], QuantityInMetersArray
    ]
    """ Offset to add to the geocentric position of each antenna
    (``ANTENNA_POSITION`` of the ``antenna_xds``). """
    FLAG: Data[tuple[Time, AntennaName], SolutionFlagArray]
    """ Solution flags. """

    cartesian_pos_label: Coord[CartesianPosLabel, str] = ("x", "y", "z")
    """ Labels of the components of the offsets, typically ``("x", "y", "z")``. """

    _: KW_ONLY

    type: Attr[Literal["antenna_positions_calibration"]] = (
        "antenna_positions_calibration"
    )
    """ Type of dataset. Should be ``"antenna_positions_calibration"``. """


@xarray_dataset_schema
class FringeFitXds(SpectralCalibrationXdsBase):
    """Fringe fit: the phase, delay and delay rate of each receptor, and the
    dispersive delay of each antenna, from one solve. The dispersive delay
    does not depend on polarization, so it has no ``receptor_label``
    dimension."""

    time: Coordof[TimeCoordArray]
    antenna_name: Coordof[AntennaNameArray]
    frequency: Coordof[FrequencyCoordArray]
    receptor_label: Coordof[ReceptorLabelArray]
    polarization_type: Coord[tuple[AntennaName, ReceptorLabel], str]
    """ Polarization type to which the receptor at each position responds
    (``"X"``, ``"Y"``, ``"R"`` or ``"L"``), as in the ``antenna_xds``. """

    PHASE: Data[
        tuple[Time, AntennaName, Frequency, ReceptorLabel], QuantityInRadiansArray
    ]
    """ Phase at the time of the solution and the reference frequency. """
    DELAY: Data[
        tuple[Time, AntennaName, Frequency, ReceptorLabel], QuantityInSecondsArray
    ]
    """ Delay: the slope of the phase across frequency, divided by
    ``2 * pi``. """
    RATE: Data[
        tuple[Time, AntennaName, Frequency, ReceptorLabel],
        QuantityDimensionlessArray,
    ]
    """ Delay rate: the time derivative of the delay. """
    DISPERSIVE_DELAY: Data[tuple[Time, AntennaName, Frequency], QuantityInSecondsArray]
    """ Dispersive delay: the group delay of a dispersive medium such as the
    ionosphere, which scales as the inverse square of the frequency, at the
    reference frequency. """
    FLAG: Data[tuple[Time, AntennaName, Frequency], SolutionFlagArray]
    """ Solution flags. """

    _: KW_ONLY

    type: Attr[Literal["fringe_fit_calibration"]] = "fringe_fit_calibration"
    """ Type of dataset. Should be ``"fringe_fit_calibration"``. """


# Calibration types, direction dependent
@xarray_dataset_schema
class DirectionDependentPhenomenologicalGainXds(SpectralCalibrationXdsBase):
    """Direction-dependent general Jones matrix: a
    :py:class:`PhenomenologicalGainXds` with a ``direction`` dimension first,
    which indexes the directions (facets) within one field of view."""

    direction: Coordof[DirectionCoordArray]
    time: Coordof[TimeCoordArray]
    antenna_name: Coordof[AntennaNameArray]
    frequency: Coordof[FrequencyCoordArray]
    receptor_label: Coordof[ReceptorLabelArray]
    polarization_type: Coord[tuple[AntennaName, ReceptorLabel], str]
    """ Polarization type to which the receptor at each position responds
    (``"X"``, ``"Y"``, ``"R"`` or ``"L"``), as in the ``antenna_xds``. """
    parameter_label: Coordof[ParameterLabelArray]
    """ The nominal polarizations to which each receptor responds, the
    columns of the Jones matrix, for example ``["X", "Y"]`` or
    ``["R", "L"]``. """

    GAIN: Data[
        tuple[Direction, Time, AntennaName, Frequency, ReceptorLabel, ParameterLabel],
        GainArray,
    ]
    """ Jones matrix elements in each direction. """
    FLAG: Data[tuple[Direction, Time, AntennaName, Frequency], SolutionFlagArray]
    """ Solution flags. """

    sky_dir_label: Coord[SkyDirLabel, str] | None = None
    """ Coordinate labels of sky directions (typically shape 2 and 'ra', 'dec'). """
    CENTER_DIRECTION: Data[tuple[Direction], SkyCoordArray] | None = None
    """ Sky coordinates of the center of each direction. """

    _: KW_ONLY

    type: Attr[Literal["dd_phenomenological_gain_calibration"]] = (
        "dd_phenomenological_gain_calibration"
    )
    """ Type of dataset. Should be ``"dd_phenomenological_gain_calibration"``. """
    jones_structure: Attr[Literal["full"]] = "full"
    """ ``GAIN`` holds every element of the Jones matrix. """


@xarray_dataset_schema
class IonosphereXds(CalibrationXdsBase):
    """Ionospheric total electron content in each direction, which depends on
    neither frequency nor polarization, so it has neither a ``frequency`` nor
    a ``receptor_label`` dimension."""

    direction: Coordof[DirectionCoordArray]
    time: Coordof[TimeCoordArray]
    antenna_name: Coordof[AntennaNameArray]

    TOTAL_ELECTRON_CONTENT: Data[
        tuple[Direction, Time, AntennaName], QuantityInPerSquareMetersArray
    ]
    """ Column density of electrons along the line of sight. """
    FLAG: Data[tuple[Direction, Time, AntennaName], SolutionFlagArray]
    """ Solution flags. """

    sky_dir_label: Coord[SkyDirLabel, str] | None = None
    """ Coordinate labels of sky directions (typically shape 2 and 'ra', 'dec'). """
    CENTER_DIRECTION: Data[tuple[Direction], SkyCoordArray] | None = None
    """ Sky coordinates of the center of each direction. """

    _: KW_ONLY

    type: Attr[Literal["ionosphere_calibration"]] = "ionosphere_calibration"
    """ Type of dataset. Should be ``"ionosphere_calibration"``. """


CALIBRATION_DATASET_SCHEMAS = (
    PhenomenologicalGainXds,
    AntennaGainXds,
    TroposphericGainXds,
    OpacityXds,
    BandpassXds,
    LeakageXds,
    DelayXds,
    AntennaPositionsXds,
    FringeFitXds,
    DirectionDependentPhenomenologicalGainXds,
    IonosphereXds,
)
""" The calibration dataset schemas of xradio, direction independent ones
first. """
