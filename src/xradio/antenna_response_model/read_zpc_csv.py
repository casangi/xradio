from __future__ import annotations

import importlib.metadata
import os
from collections.abc import Sequence

import numpy
import xarray

from xradio._utils.dict_helpers import make_quantity
from xradio.antenna_response_model.schema import (
    _POLARIZATION_LABELS,
    ZPC_SCHEMA_VERSION,
    ZernikePolynomialCoefficientsXds,
    _zernike_nm,
)
from xradio.schema.polarization import CASACORE_STOKES_TYPES

_COLUMNS = ("stokes", "freq", "ind", "real", "imag")

# Functions of the published set that are sums of functions of the textbook set
_PUBLISHED_SUMS = {
    23: {3: 75 / 8, 10: -65 / 4, 11: 15 / 8, 21: -15 / 8, 22: -5 / 4, 23: 3 / 8},
    39: {
        3: -49 / 4,
        10: 35 / 2,
        11: -35 / 4,
        21: -147 / 16,
        22: 49 / 8,
        23: -49 / 16,
        36: 7 / 4,
        37: -21 / 16,
        38: 7 / 8,
        39: 9 / 16,
    },
    53: {
        2: -63 / 16,
        8: -9 / 2,
        9: 9,
        18: -81 / 32,
        19: 81 / 16,
        32: -3 / 4,
        33: 3 / 2,
        35: -21 / 4,
        50: -3 / 32,
        51: 3 / 16,
        53: 11 / 32,
        54: 63 / 32,
    },
}
_LAST_PUBLISHED = 65


def read_zpc_csv(
    csv_name: str,
    telescope_name: str,
    dish_diameter: float,
    max_radius_1ghz: float,
    *,
    polynomials: str,
    x_axis: str,
    zernike_radius: float | Sequence[float] | None = None,
    frequency_unit_to_hertz: float = 1.0e6,
    antenna_type: str | None = None,
    blockage_diameter: float | None = None,
) -> xarray.Dataset:
    """Read a table of Zernike coefficients in the CSV format of Sekhar et al. (2022, AJ 163, 87) as a ``zpc_xds``.

    The coefficients are converted exactly to the basis ``zernike_osa`` and to the antenna
    frame (see :ref:`Conventions <antenna response model conventions>`). Their scale stays
    as published (``normalization='none'``): change it to ``jones_beam_center``, as described
    there, before you interpolate the model. The cross hands of a table can also hold a phase
    between the receptors, which this step does not remove. A table does not record its
    polynomials, its axes and, in some cases, its aperture scale, so these are arguments.

    Parameters
    ----------
    csv_name : str
        Path of the table, with one row for each frequency, correlation and polynomial. A
        line that starts with ``#`` names the columns: ``stokes, freq, ind, real, imag`` and
        optionally the scale of the aperture, ``eta``, or ``etax`` and ``etay`` along ``x_t``
        and ``y_t``. Without this line the columns have this order, and a sixth column is
        ``eta``. ``stokes`` is the casacore code (5 to 8 for RR, RL, LR, LL; 9 to 12 for XX,
        XY, YX, YY).
    telescope_name : str
        Name of the telescope as its measurement sets give it, for example 'EVLA'.
    dish_diameter : float
        Nominal diameter of the main reflector, in meters.
    max_radius_1ghz : float
        Radius from the beam centre, in radians at 1 GHz, out to which the model describes
        the beam.
    polynomials : str
        Functions of the table, with ``x_t = rho sin(t)`` and ``y_t = rho cos(t)``.
        ``'textbook'``: ``R(rho) cos(m t)`` for ``m >= 0`` and ``R(rho) sin(|m| t)`` for
        ``m < 0``, with the ``R`` and the index of ``zernike_osa``, as in the tables of
        AstroVIPER 0.0.42 and later. ``'published'``: the same, but the functions 23, 39 and
        53 are sums of several of these, as in the tables of plumber, SIRIUS and AstroVIPER
        up to 0.0.41. The files have the same names, and the check cannot find a wrong
        choice.
    x_axis : str
        Direction of ``x_t``: ``'azimuth'`` (EVLA S band) or ``'elevation'`` (EVLA L band,
        MeerKAT L band). The other axis is ``y_t``. Both increase with their angle.
    zernike_radius : float | Sequence[float] | None, optional
        Radius of the unit disc along azimuth, in meters, one value or one for each
        frequency in increasing order. By default the scale of the table along azimuth
        times ``dish_diameter / 2``. A table without a scale needs this argument. If
        ``etax`` and ``etay`` differ, their ratio is ``ZERNIKE_AXIS_RATIO``, also with
        this argument.
    frequency_unit_to_hertz : float, optional
        Hz per unit of the ``freq`` column. By default 1e6, for a table in MHz.
    antenna_type : str | None, optional
        Type of the antennas that the model describes.
    blockage_diameter : float | None, optional
        Diameter of the central blockage, in meters.

    Returns
    -------
    xarray.Dataset
        Zernike polynomial coefficients dataset.
    """
    if polynomials not in ("published", "textbook"):
        raise ValueError(
            f"polynomials must be 'published' or 'textbook', not {polynomials!r}"
        )
    if x_axis not in ("azimuth", "elevation"):
        raise ValueError(f"x_axis must be 'azimuth' or 'elevation', not {x_axis!r}")

    names, rows = _read_table(csv_name)
    if names is None:
        if rows.shape[1] not in (5, 6):
            raise ValueError(
                f"{csv_name} has {rows.shape[1]} columns and no header; "
                "expected stokes, freq, ind, real, imag and optionally eta"
            )
        names = list(_COLUMNS) + ["eta"] * (rows.shape[1] == 6)
    if len(names) != rows.shape[1]:
        raise ValueError(
            f"{csv_name} names {len(names)} columns in its header but has {rows.shape[1]}"
        )
    missing = [name for name in _COLUMNS if name not in names]
    if missing:
        raise ValueError(f"{csv_name} has no column {', '.join(missing)}")
    if len(set(names)) != len(names) or {"eta", "etax"} <= set(names):
        raise ValueError(f"{csv_name} names a column twice, or both eta and etax")
    column = {name: rows[:, names.index(name)] for name in names}

    frequency, i_frequency = numpy.unique(column["freq"], return_inverse=True)
    codes, i_code = numpy.unique(column["stokes"], return_inverse=True)
    index, i_index = numpy.unique(column["ind"], return_inverse=True)
    if (codes % 1 != 0).any() or (index % 1 != 0).any():
        raise ValueError(f"{csv_name} has non-integer stokes or ind values")
    codes, index = codes.astype(int), index.astype(int)
    polarization = [CASACORE_STOKES_TYPES.get(code) for code in codes.tolist()]
    if polarization not in _POLARIZATION_LABELS:
        raise ValueError(
            f"{csv_name} has Stokes codes {codes.tolist()}; expected 5 to 8 or 9 to 12, "
            "or one or both parallel hands of one set"
        )
    if index[0] < 0:
        raise ValueError(f"{csv_name} has negative polynomial indices")
    if polynomials == "published" and index[-1] > _LAST_PUBLISHED:
        raise ValueError(
            f"{csv_name} has polynomial indices above {_LAST_PUBLISHED}, which the "
            "published polynomials do not have"
        )

    shape = (frequency.size, codes.size, index.size)
    flat = numpy.ravel_multi_index((i_frequency, i_code, i_index), shape)
    if numpy.unique(flat).size != flat.size:
        raise ValueError(
            f"{csv_name} has more than one row for a frequency, correlation and polynomial"
        )
    if flat.size != numpy.prod(shape):
        raise ValueError(
            f"{csv_name} has no row for some frequencies, correlations and polynomials; "
            "a missing row is not a zero"
        )
    if index[0] != 0:
        raise ValueError(
            f"{csv_name} has no polynomial 0, which sets the response on the beam axis"
        )
    order = numpy.argsort(flat)
    column = {name: values[order].reshape(shape) for name, values in column.items()}

    if ("etax" in column) != ("etay" in column):
        raise ValueError(f"{csv_name} has only one of the etax and etay columns")
    if "eta" in column:
        scales, radius_source = ("eta", "eta"), "eta of the table"
    elif "etax" in column:
        scales = ("etax", "etay") if x_axis == "azimuth" else ("etay", "etax")
        radius_source = "etax and etay of the table"
    elif zernike_radius is not None:
        scales = ()
    else:
        raise ValueError(f"{csv_name} has no aperture scale; give zernike_radius")
    axis_ratio = None
    if scales:
        if any((column[name] != column[name][:, :1, :1]).any() for name in scales):
            raise ValueError(
                f"{csv_name} has an aperture scale that varies within a frequency"
            )
        eta_x, eta_y = (column[name][:, 0, 0] for name in scales)
        radius = eta_x * dish_diameter / 2
        if (eta_x != eta_y).any():
            axis_ratio = eta_y / eta_x
    if zernike_radius is not None:
        n_radius = numpy.size(zernike_radius)
        if n_radius not in (1, frequency.size):
            raise ValueError(
                f"zernike_radius has {n_radius} values; expected one, or one for each "
                f"of the {frequency.size} frequencies"
            )
        radius = numpy.full(frequency.size, zernike_radius, dtype=float)
        radius_source = "argument of the reader"

    coefficients, index = _to_zernike_osa(
        column["real"] + 1j * column["imag"], index, polynomials, x_axis
    )
    data_group = {
        "coefficients": "ZERNIKE_POLYNOMIAL_COEFFICIENTS",
        "zernike_radius": "ZERNIKE_RADIUS",
    }
    if axis_ratio is not None:
        data_group["zernike_axis_ratio"] = "ZERNIKE_AXIS_RATIO"
    return ZernikePolynomialCoefficientsXds(
        frequency=frequency * frequency_unit_to_hertz,
        polarization=polarization,
        coefficient=index,
        ZERNIKE_POLYNOMIAL_COEFFICIENTS=coefficients,
        ZERNIKE_RADIUS=radius,
        ZERNIKE_AXIS_RATIO=axis_ratio,
        schema_version=ZPC_SCHEMA_VERSION,
        telescope_name=telescope_name,
        creator={
            "software_name": "xradio",
            "version": importlib.metadata.version("xradio"),
        },
        data_groups={"base": data_group},
        provenance={
            "file": os.path.basename(csv_name),
            "format": "CSV table of Sekhar et al. 2022, AJ 163, 87",
            "polynomials": polynomials,
            "x_axis": x_axis,
            "zernike_radius": radius_source,
            "normalization": "scale of the table",
            "max_radius_1ghz": "argument of the reader",
        },
        normalization="none",
        dish_diameter=make_quantity(float(dish_diameter), "m"),
        max_radius_1ghz=make_quantity(float(max_radius_1ghz), "rad"),
        antenna_type=antenna_type,
        blockage_diameter=(
            None
            if blockage_diameter is None
            else make_quantity(float(blockage_diameter), "m")
        ),
    )


def _read_table(csv_name: str) -> tuple[list[str] | None, numpy.ndarray]:
    """Column names from the first comment line before the data that holds a
    comma (None without one), and the data rows."""
    names, values = None, []
    with open(csv_name) as csv_file:
        for number, line in enumerate(csv_file, 1):
            stripped = line.strip()
            if stripped.startswith("#"):
                if names is None and not values and "," in stripped:
                    names = [name.strip().lower() for name in stripped[1:].split(",")]
            elif stripped:
                try:
                    values.append([float(value) for value in stripped.split(",")])
                except ValueError as error:
                    raise ValueError(f"{csv_name}, line {number}: {error}") from None
    if not values or len({len(row) for row in values}) != 1:
        raise ValueError(f"{csv_name} has no rows or rows of different lengths")
    return names, numpy.array(values)


def _to_zernike_osa(
    coefficients: numpy.ndarray, index: numpy.ndarray, polynomials: str, x_axis: str
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Coefficients (last axis) and indices in the basis ``zernike_osa`` and the
    antenna frame, sorted by index."""
    if polynomials == "published":
        sums = numpy.eye(_LAST_PUBLISHED + 1)
        for published, terms in _PUBLISHED_SUMS.items():
            sums[published, list(terms)] = list(terms.values())
        sums = sums[index]
        index = numpy.flatnonzero(sums.any(axis=0))
        coefficients = coefficients @ sums[:, index]

    n, m = _zernike_nm(index)
    coefficients = coefficients / numpy.sqrt((n + 1) * numpy.where(m == 0, 1, 2))
    if x_axis == "azimuth":
        # The angle t of the table is 90 degrees minus theta
        odd = m % 2 == 1
        sign = numpy.where(abs(m) % 4 < 2, 1, -1)
        coefficients = coefficients * numpy.where(odd | (m >= 0), sign, -sign)
        m = numpy.where(odd, -m, m)
    index = (n * (n + 2) + m) // 2
    order = numpy.argsort(index)
    return coefficients[..., order], index[order]
