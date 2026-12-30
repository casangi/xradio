"""Unit tests for reading the Zernike coefficient tables (``xradio.antenna_response_model.read_zpc_csv``)."""

import importlib.metadata
import math

import numpy as np
import pytest
import xarray as xr

from xradio._utils.dict_helpers import make_quantity
from xradio.antenna_response_model import check_zpc, read_zpc_csv

COLUMNS = "#stokes,freq,ind,real,imag"
N_M = [(n, m) for n in range(11) for m in range(-n, n + 1, 2)]


def table(codes=(5, 6, 7, 8), index=(0, 1, 4), scales=((1.0,), (1.25,))):
    """Rows with random coefficients at two frequencies, each with its scales"""
    rng = np.random.default_rng(0)
    return [
        (code, frequency, j, *rng.normal(size=2).tolist(), *scale)
        for frequency, scale in zip((2052.0, 2948.0), scales, strict=True)
        for code in codes
        for j in index
    ]


def read(tmp_path, rows, header=COLUMNS + ",eta", **arguments):
    path = tmp_path / "table.csv"
    lines = [header] * (header is not None)
    lines += [",".join(str(value) for value in row) for row in rows]
    path.write_text("\n".join(lines))
    arguments = {"polynomials": "textbook", "x_axis": "azimuth"} | arguments
    return read_zpc_csv(str(path), "EVLA", 25, 0.0149, **arguments)


def polynomial(j, rho, angle):
    n, m = N_M[j]
    k = abs(m)
    radial = sum(
        (-1) ** s
        * math.comb(n - s, s)
        * math.comb(n - 2 * s, (n - k) // 2 - s)
        * rho ** (n - 2 * s)
        for s in range((n - k) // 2 + 1)
    )
    return radial * (np.cos(m * angle) if m >= 0 else np.sin(k * angle))


def published_sums(x, y):
    """Functions 23, 39 and 53 of the published tables"""
    return [
        12 * x * y
        + 40 * (x**3 * y - x * y**3)
        + 30 * (x**5 * y + 2 * x**3 * y**3 - x * y**5),
        -20 * x * y
        + 120 * (x**3 * y + x * y**3)
        - 210 * (x**5 * y + 2 * x**3 * y**3 + x * y**5)
        - 112 * (x**7 * y - 3 * x**5 * y**3 - 3 * x**3 * y**5 - x * y**7),
        -8 * (y**7 - 21 * x**2 * y**5 + 35 * x**4 * y**3 - 7 * x**6 * y)
        + 9 * (y**9 - 20 * x**2 * y**7 + 14 * x**4 * y**5)
        - 63 * (4 * x**6 * y**3 + x**8 * y),
    ]


@pytest.mark.parametrize(
    "codes, labels",
    [
        ((5, 6, 7, 8), ["RR", "RL", "LR", "LL"]),
        ((9, 10, 11, 12), ["XX", "XY", "YX", "YY"]),
        ((5, 8), ["RR", "LL"]),
        ((9, 12), ["XX", "YY"]),
        ((12,), ["YY"]),
    ],
)
def test_coordinates(tmp_path, codes, labels):
    zpc_xds = read(tmp_path, table(codes=codes))
    assert not check_zpc(zpc_xds)
    assert zpc_xds.polarization.values.tolist() == labels
    assert zpc_xds.frequency.values.tolist() == [2.052e9, 2.948e9]
    assert zpc_xds.frequency.attrs["observer"] == "TOPO"


@pytest.mark.parametrize(
    "change, header, arguments",
    [
        (lambda row: row, None, {}),
        (
            lambda row: [f" {v} " for v in row],
            " # Stokes , freq,ind , real,imag, eta",
            {},
        ),
        (lambda row: row[::-1], "#eta,imag,real,ind,freq,stokes", {}),
        (lambda row: row, f"# Table 2\n\n{COLUMNS},eta\n# one row, one term", {}),
        (
            lambda row: (row[0], row[1] * 1e6, *row[2:]),
            COLUMNS + ",eta",
            {"frequency_unit_to_hertz": 1.0},
        ),
    ],
    ids=["no header", "spaces", "order of the columns", "other comments", "Hz"],
)
def test_forms(tmp_path, change, header, arguments):
    rows = table()
    shuffled = np.random.default_rng(1).permutation(len(rows))
    zpc_xds = read(tmp_path, [change(rows[i]) for i in shuffled], header, **arguments)
    xr.testing.assert_identical(zpc_xds, read(tmp_path, rows))


@pytest.mark.parametrize("x_axis", ["azimuth", "elevation"])
@pytest.mark.parametrize("polynomials", ["textbook", "published"])
def test_aperture(tmp_path, polynomials, x_axis):
    rows = table(index=range(66))
    zpc_xds = read(tmp_path, rows, polynomials=polynomials, x_axis=x_axis)

    rng = np.random.default_rng(2)
    rho, theta = np.sqrt(rng.uniform(size=100)), rng.uniform(0, 2 * np.pi, 100)
    x_t, y_t = rho * np.cos(theta), rho * np.sin(theta)
    if x_axis == "elevation":
        x_t, y_t = y_t, x_t
    functions = [polynomial(j, rho, np.arctan2(x_t, y_t)) for j in range(66)]
    if polynomials == "published":
        functions[23], functions[39], functions[53] = published_sums(x_t, y_t)
    expected = np.array([complex(*row[3:5]) for row in rows]).reshape(2, 4, 66)
    expected = expected @ np.array(functions)

    norm = [math.sqrt((n + 1) * (1 if m == 0 else 2)) for n, m in N_M]
    basis = [norm[j] * polynomial(j, rho, theta) for j in zpc_xds.coefficient.values]
    aperture = zpc_xds.ZERNIKE_POLYNOMIAL_COEFFICIENTS.values @ np.array(basis)
    np.testing.assert_allclose(
        aperture, expected, rtol=0, atol=1e-12 * abs(expected).max()
    )


@pytest.mark.parametrize(
    "ind, index, sign",
    [(1, 2, 1), (2, 1, 1), (5, 5, -1), (6, 9, -1), (9, 6, -1), (10, 10, -1)],
)
def test_single_term_with_x_towards_azimuth(tmp_path, ind, index, sign):
    rows = [(code, 2052.0, j, 1.0, 0.0, 1.0) for code in (5, 8) for j in (0, ind)]
    zpc_xds = read(tmp_path, rows)
    assert zpc_xds.coefficient.values.tolist() == [0, index]
    np.testing.assert_allclose(
        zpc_xds.ZERNIKE_POLYNOMIAL_COEFFICIENTS.values[0, :, 1],
        sign / math.sqrt(2 * (N_M[ind][0] + 1)),
    )


@pytest.mark.parametrize(
    "ind, polynomials, x_axis, index",
    [
        ((0, 1, 4), "textbook", "azimuth", [0, 2, 4]),
        ((0, 1, 4), "published", "elevation", [0, 1, 4]),
        (
            (0, 23, 39, 53),
            "published",
            "elevation",
            [0, 2, 3, *range(8, 12), 18, 19, *range(21, 24), 32, 33, *range(35, 40)]
            + [50, 51, 53, 54],
        ),
        ((0, 66), "textbook", "elevation", [0, 66]),
    ],
)
def test_indices(tmp_path, ind, polynomials, x_axis, index):
    zpc_xds = read(tmp_path, table(index=ind), polynomials=polynomials, x_axis=x_axis)
    assert zpc_xds.coefficient.values.tolist() == index


@pytest.mark.parametrize(
    "names, scales, arguments, radius, axis_ratio, source",
    [
        (",eta", ((1.0,), (1.25,)), {}, [12.5, 15.625], None, "eta of the table"),
        (
            ",etax,etay",
            ((1.0, 1.0), (1.25, 1.25)),
            {},
            [12.5, 15.625],
            None,
            "etax and etay of the table",
        ),
        (
            ",etax,etay",
            ((1.0, 1.0), (1.25, 1.5)),
            {"x_axis": "azimuth"},
            [12.5, 15.625],
            [1.0, 1.2],
            "etax and etay of the table",
        ),
        (
            ",etax,etay",
            ((1.0, 1.0), (1.25, 1.5)),
            {"x_axis": "elevation"},
            [12.5, 18.75],
            [1.0, 1.25 / 1.5],
            "etax and etay of the table",
        ),
        (
            ",etax,etay",
            ((1.0, 1.0), (1.25, 1.5)),
            {"zernike_radius": 13},
            [13.0, 13.0],
            [1.0, 1.2],
            "argument of the reader",
        ),
        (
            "",
            ((), ()),
            {"zernike_radius": [13.0, 14.0]},
            [13.0, 14.0],
            None,
            "argument of the reader",
        ),
    ],
)
def test_radius(tmp_path, names, scales, arguments, radius, axis_ratio, source):
    zpc_xds = read(tmp_path, table(scales=scales), COLUMNS + names, **arguments)
    np.testing.assert_allclose(zpc_xds.ZERNIKE_RADIUS, radius)
    assert ("ZERNIKE_AXIS_RATIO" in zpc_xds) == (axis_ratio is not None)
    if axis_ratio is not None:
        np.testing.assert_allclose(zpc_xds.ZERNIKE_AXIS_RATIO, axis_ratio)
    assert zpc_xds.attrs["provenance"]["zernike_radius"] == source


def test_attributes(tmp_path):
    zpc_xds = read(tmp_path, table())
    assert zpc_xds.attrs["normalization"] == "none"
    assert zpc_xds.attrs["creator"] == {
        "software_name": "xradio",
        "version": importlib.metadata.version("xradio"),
    }
    assert zpc_xds.attrs["provenance"] == {
        "file": "table.csv",
        "format": "CSV table of Sekhar et al. 2022, AJ 163, 87",
        "polynomials": "textbook",
        "x_axis": "azimuth",
        "zernike_radius": "eta of the table",
        "normalization": "scale of the table",
        "max_radius_1ghz": "argument of the reader",
    }
    assert zpc_xds.attrs["dish_diameter"] == make_quantity(25.0, "m")
    assert zpc_xds.attrs["max_radius_1ghz"] == make_quantity(0.0149, "rad")
    optional = {"antenna_type", "antenna_names", "blockage_diameter", "band"}
    assert not (optional | {"model_method"}) & set(zpc_xds.attrs)

    for diameter in (0, 1):
        zpc_xds = read(tmp_path, table(), antenna_type="DV", blockage_diameter=diameter)
        assert zpc_xds.attrs["antenna_type"] == "DV"
        assert zpc_xds.attrs["blockage_diameter"] == make_quantity(diameter, "m")


def changed(row, column, value):
    """The table with another value in one row"""
    rows = [list(row) for row in table()]
    rows[row][column] = value
    return rows


NO_SCALE = table(scales=((), ()))
TWO_SCALES = table(scales=((1.0, 1.0), (1.0, 1.0)))
SCALE_BY_HAND = [(*row[:5], 1.0 + 0.1 * (row[0] == 8)) for row in table()]


@pytest.mark.parametrize(
    "rows, header, arguments, message",
    [
        ([], COLUMNS, {}, "has no rows or rows of different lengths"),
        ([*table(), (5, 1.0)], None, {}, "has no rows or rows of different lengths"),
        (TWO_SCALES, None, {}, "has 7 columns and no header; expected stokes, freq"),
        (NO_SCALE, COLUMNS + ",eta", {}, "names 6 columns in its header but has 5"),
        (NO_SCALE, "#stokes,freq,ind,eta,etax", {}, "has no column real, imag"),
        (changed(0, 0, 5.5), None, {}, "has non-integer stokes or ind values"),
        (changed(0, 2, 0.5), None, {}, "has non-integer stokes or ind values"),
        (table(codes=(1, 2, 3, 4)), None, {}, r"has Stokes codes \[1, 2, 3, 4\]; exp"),
        (table(codes=(5, 6, 8)), None, {}, r"has Stokes codes \[5, 6, 8\]; expected"),
        (table(codes=(5, 12)), None, {}, r"has Stokes codes \[5, 12\]; expected 5 to"),
        (table(index=(-1, 0)), None, {}, "has negative polynomial indices"),
        (
            table(index=(0, 66)),
            None,
            {"polynomials": "published"},
            "has polynomial indices above 65, which the published",
        ),
        (table() + table()[:1], None, {}, "has more than one row for a frequency"),
        (table()[:-1], None, {}, "has no row for some frequencies"),
        (table(index=(1, 4)), None, {}, "has no polynomial 0, which sets the response"),
        (table(), COLUMNS + ",etay", {}, "has only one of the etax and etay columns"),
        (table(), COLUMNS + ",real", {}, "names a column twice, or both eta and etax"),
        (TWO_SCALES, COLUMNS + ",eta,etax", {}, "twice, or both eta and etax"),
        ([COLUMNS[1:].split(",")], None, {}, "table.csv, line 1: could not convert"),
        (changed(1, 5, 1.5), None, {}, "has an aperture scale that varies within a fr"),
        (SCALE_BY_HAND, None, {}, "has an aperture scale that varies within a freque"),
        (NO_SCALE, None, {}, "has no aperture scale; give zernike_radius"),
        (
            table(),
            None,
            {"zernike_radius": [12.5, 12.5, 12.5]},
            "^zernike_radius has 3 values; expected one, or one for each of the 2 freq",
        ),
        (
            table(),
            None,
            {"polynomials": "osa"},
            "^polynomials must be 'published' or 'textbook', not 'osa'",
        ),
        (
            table(),
            None,
            {"x_axis": "x"},
            "^x_axis must be 'azimuth' or 'elevation', not 'x'",
        ),
    ],
)
def test_errors(tmp_path, rows, header, arguments, message):
    with pytest.raises(ValueError, match=message):
        read(tmp_path, rows, header, **arguments)


@pytest.mark.parametrize(
    "arguments", [{"polynomials": "textbook"}, {"x_axis": "azimuth"}]
)
def test_polynomials_and_x_axis_are_required(arguments):
    with pytest.raises(TypeError, match="missing 1 required keyword-only argument"):
        read_zpc_csv("table.csv", "EVLA", 25.0, 0.0149, **arguments)
