"""
Fixtures of the MSv2 tests: generated MSs for the MSv2 xarray backend
(engine ``xradio_msv2``), shared by its test modules.

The MSs are generated once per session; tests only read them (a test that
writes into an MS works on a copy).
"""

import os
import shutil

import numpy as np
import pytest


def pytest_configure(config):
    # (registered here, not in pyproject.toml: pytest runs with --strict-markers)
    config.addinivalue_line(
        "markers",
        "slow: slow tests on downloaded MSs, run only with XRADIO_SLOW_TESTS=1",
    )


# The variants of backend_ms (see make_backend_ms)
BACKEND_MS_VARIANTS = (
    "dense",
    "sparse_dup",
    "baseline_major",
    "time_descending",
    "shuffled",
    "rich",
    "wsp_partial",
    "no_weight",
    "single_dish",
    "narrow_tiles",
    "single_dish_corrected",
)
# Rows per time and times per DDI of the generated MSs (5 antennas, 10
# baselines, 300 rows per DDI)
N_ANTENNAS = 5
N_BASELINES = 10
N_TIMES = 30
# Channels of SPW 1 in the "narrow_tiles" variant (16 in SPW 0)
N_CHANNELS_SPW1_NARROW = 24
# Tile shapes (Fortran order: pol, chan, rows) of the TiledShapeStMan columns
# of the "narrow_tiles" variant: tiles of fewer channels than the cells
# (channel-sliced reads), but MODEL_DATA (tiles of all channels)
NARROW_TILE_SHAPES = {
    "DATA": (2, 3, 7),
    "CORRECTED_DATA": (2, 5, 11),
    "FLAG": (2, 4, 13),
    "WEIGHT_SPECTRUM": (1, 4, 7),
    "MODEL_DATA": (2, N_CHANNELS_SPW1_NARROW, 7),
}


def _add_tiled_shape_column(main_tb, col, values, tile_rows, rows=None):
    """Add a TiledShapeStMan column (2-D cells) and write ``values`` into it;
    only ``rows`` (all by default) are written, the other cells stay
    undefined."""
    from xradio._utils._casacore.backend import tables

    valuetype = {"b": "boolean", "f": "float", "c": "complex"}[values.dtype.kind]
    desc = tables.makearrcoldesc(
        col,
        values.flat[0],
        ndim=2,
        valuetype=valuetype,
        datamanagertype="TiledShapeStMan",
        datamanagergroup=f"TSM_{col}",
    )
    cell = values.shape[1:]
    main_tb.addcols(
        tables.maketabdesc([desc]),
        dminfo={
            "TYPE": "TiledShapeStMan",
            "NAME": f"TSM_{col}",
            "SPEC": {
                "DEFAULTTILESHAPE": np.array([cell[1], cell[0], tile_rows], np.int32)
            },
        },
    )
    if rows is None:
        main_tb.putcol(col, values)
        return
    for row in rows:
        main_tb.putcell(col, int(row), values[row])


def _add_narrow_tiled_column(main_tb, col, blocks, tile_shape):
    """Add a TiledShapeStMan column of 2-D cells stored in tiles of
    ``tile_shape`` (Fortran order) and write ``blocks``: (first row, values)
    of consecutive rows, whose cells may have different shapes (one
    hypercube per cell shape)."""
    from xradio._utils._casacore.backend import tables

    first = blocks[0][1]
    valuetype = {"b": "boolean", "f": "float", "c": "complex"}[first.dtype.kind]
    desc = tables.makearrcoldesc(
        col,
        first.flat[0],
        ndim=2,
        valuetype=valuetype,
        datamanagertype="TiledShapeStMan",
        datamanagergroup=f"TSM_{col}",
    )
    main_tb.addcols(
        tables.maketabdesc([desc]),
        dminfo={
            "TYPE": "TiledShapeStMan",
            "NAME": f"TSM_{col}",
            "SPEC": {"DEFAULTTILESHAPE": np.array(tile_shape, np.int32)},
        },
    )
    for row0, values in blocks:
        main_tb.putcol(col, values, startrow=row0, nrow=len(values))


def _write_narrow_tiles(msname: str, main_tb, ddi: np.ndarray, rng) -> None:
    """
    The MAIN columns of the "narrow_tiles" variant: DATA, CORRECTED_DATA,
    FLAG, WEIGHT_SPECTRUM and MODEL_DATA in TiledShapeStMan columns with the
    tiles of NARROW_TILE_SHAPES, the rows of SPW 1 with
    N_CHANNELS_SPW1_NARROW channels (two hypercubes per column).
    """
    from xradio._utils._casacore.backend import tables

    with tables.table(os.path.join(msname, "DATA_DESCRIPTION"), ack=False) as dd_tb:
        spw_of_ddi = dd_tb.getcol("SPECTRAL_WINDOW_ID")
    n_pol = main_tb.getcell("DATA", 0).shape[1]
    n_chan = main_tb.getcell("DATA", 0).shape[0]
    # (columns of a TiledColumnStMan cannot be removed one by one)
    main_tb.removecols(["DATA", "CORRECTED_DATA"])
    main_tb.removecols(["FLAG"])
    blocks = {col: [] for col in NARROW_TILE_SHAPES}
    for d in np.unique(ddi):
        rows = np.flatnonzero(ddi == d)
        row0, n_rows = int(rows[0]), rows.size
        chans = N_CHANNELS_SPW1_NARROW if spw_of_ddi[d] == 1 else n_chan
        shape = (n_rows, chans, n_pol)
        for col in ("DATA", "CORRECTED_DATA", "MODEL_DATA"):
            values = rng.normal(size=shape) + 1j * rng.normal(size=shape)
            blocks[col].append((row0, values.astype(np.complex64)))
        blocks["FLAG"].append((row0, rng.random(shape) < 0.3))
        weights = rng.random(shape).astype(np.float32)
        blocks["WEIGHT_SPECTRUM"].append((row0, weights))
    for col, tile_shape in NARROW_TILE_SHAPES.items():
        _add_narrow_tiled_column(main_tb, col, blocks[col], tile_shape)


def _grid_indices(variant: str, pos: np.ndarray, ddi: np.ndarray, rng) -> tuple:
    """Time and baseline index of every row (``pos``: row index in its DDI)."""
    if variant in ("single_dish", "single_dish_corrected"):
        return pos // N_ANTENNAS, pos % N_ANTENNAS
    if variant == "baseline_major":
        return pos % N_TIMES, pos // N_TIMES
    if variant == "time_descending":
        return N_TIMES - 1 - pos // N_BASELINES, pos % N_BASELINES
    if variant == "shuffled":
        shuffled = pos.copy()
        for d in np.unique(ddi):
            in_ddi = ddi == d
            shuffled[in_ddi] = rng.permutation(pos[in_ddi])
        return shuffled // N_BASELINES, shuffled % N_BASELINES
    tidx, bidx = pos // N_BASELINES, pos % N_BASELINES
    if variant in ("sparse_dup", "narrow_tiles"):
        # 10% of the rows to 3 extra, sparsely filled times (empty cells), and
        # some rows on the (time, baseline) of the row before (duplicated cells)
        nrows = pos.size
        moved = rng.choice(nrows, nrows // 10, replace=False)
        tidx[moved] = N_TIMES + rng.integers(0, 3, moved.size)
        dup = np.concatenate(
            [
                rng.choice(np.flatnonzero((pos > 0) & (ddi == d)), 4, replace=False)
                for d in np.unique(ddi)
            ]
        )
        tidx[dup], bidx[dup] = tidx[dup - 1], bidx[dup - 1]
    return tidx, bidx


def _rewrite_pointing(msname: str, time0: float, rng) -> None:
    """A POINTING table with rows of every antenna at times around those of
    MAIN (one row per antenna and second, plus a few outside)."""
    from xradio._utils._casacore.backend import tables

    times = time0 - 3.0 + np.arange(N_TIMES + 40, dtype=float)
    antennas = np.arange(N_ANTENNAS, dtype=np.int32)
    ant_col = np.tile(antennas, times.size)
    time_col = np.repeat(times, antennas.size)
    nrows = ant_col.size
    with tables.table(
        os.path.join(msname, "POINTING"), readonly=False, ack=False
    ) as tbl:
        tables.taql("DELETE FROM $tbl").close()
        tbl.addrows(nrows)
        tbl.putcol("ANTENNA_ID", ant_col)
        tbl.putcol("TIME", time_col)
        tbl.putcol("INTERVAL", np.ones(nrows))
        tbl.putcol("NAME", np.repeat("test_pointing", nrows))
        tbl.putcol("NUM_POLY", np.zeros(nrows, np.int32))
        tbl.putcol("TIME_ORIGIN", time_col)
        direction = np.deg2rad([28.98, 34.03]) + 0.01 * rng.random((nrows, 1, 2))
        tbl.putcol("DIRECTION", direction)
        tbl.putcol("TARGET", direction + 0.001)
        tbl.putcol("TRACKING", np.ones(nrows, bool))


def make_backend_ms(msname: str, variant: str, seed: int = 0) -> str:
    """
    Generate an MS (gen_test_ms: 2 SPWs x 2 polarization setups = 4 DDIs of
    300 rows, 16 channels, 2 correlations, 5 antennas) and rewrite its MAIN
    rows with random values for one of BACKEND_MS_VARIANTS. All variants
    have increasing frequencies in SPW 0 and decreasing ones in SPW 1, and
    DATA, CORRECTED_DATA (TiledColumnStMan), FLAG, WEIGHT, UVW,
    TIME_CENTROID and EXPOSURE.

    - "dense": every (time, baseline) once, time-major rows (30 times x 10
      baselines per DDI).
    - "sparse_dup": as "dense" with 10% of the rows on 3 extra sparse times
      and some duplicated (time, baseline) cells.
    - "baseline_major", "time_descending", "shuffled": other row orders.
    - "rich": several fields, scans and states (STATE_ID=-1 in scan 3, two
      OBS_MODEs), DATA and CORRECTED_DATA in TiledShapeStMan, MODEL_DATA in
      StandardStMan (three data groups), WEIGHT_SPECTRUM (TiledShapeStMan)
      and a POINTING row per antenna and second.
    - "wsp_partial": WEIGHT_SPECTRUM with undefined cells in the middle of
      every DDI (the converter falls back to WEIGHT).
    - "no_weight": undefined WEIGHT cells and no CORRECTED_DATA, DATA in
      TiledShapeStMan (WEIGHT=1 fallback).
    - "single_dish": FLOAT_DATA (TiledShapeStMan), autocorrelations only, a
      POINTING row per antenna and second.
    - "single_dish_corrected": "single_dish" with the complex CORRECTED_DATA
      and MODEL_DATA that CASA's calibration adds next to FLOAT_DATA, whose
      real parts are twice and half FLOAT_DATA (nonzero imaginary parts):
      CORRECTED_DATA in tiles of 4 channels (channel-sliced reads),
      MODEL_DATA in tiles of all channels.
    - "narrow_tiles": the grid of "sparse_dup" (padded and duplicated
      cells), SPW 1 with N_CHANNELS_SPW1_NARROW channels, and DATA,
      CORRECTED_DATA, FLAG, WEIGHT_SPECTRUM in TiledShapeStMan columns whose
      tiles have fewer channels than the cells (NARROW_TILE_SHAPES; two
      hypercubes per column, one per cell shape), MODEL_DATA in tiles of all
      channels.

    Returns
    -------
    str
        ``msname``.
    """
    from xradio._utils._casacore.backend import tables
    from xradio.testing.measurement_set.msv2_io import default_ms_descr, gen_test_ms

    if variant not in BACKEND_MS_VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}")
    gen_test_ms(
        msname,
        descr=dict(default_ms_descr, data_cols=["DATA", "CORRECTED_DATA"]),
        opt_tables=True,
        vlbi_tables=False,
        required_only=True,
        misbehave=False,
    )
    rng = np.random.default_rng(seed + BACKEND_MS_VARIANTS.index(variant))
    with tables.table(msname, readonly=False, ack=False) as main_tb:
        nrows = main_tb.nrows()
        ddi = main_tb.getcol("DATA_DESC_ID")
        assert np.all(np.diff(ddi) >= 0)
        pos = np.arange(nrows) - np.searchsorted(ddi, ddi)  # row index in its DDI
        tidx, bidx = _grid_indices(variant, pos, ddi, rng)
        if variant in ("single_dish", "single_dish_corrected"):
            ant1 = ant2 = np.arange(N_ANTENNAS)
        else:
            ant1, ant2 = np.triu_indices(N_ANTENNAS, 1)
        time0 = main_tb.getcell("TIME", 0)
        main_tb.putcol("TIME", time0 + tidx.astype(float))
        main_tb.putcol("TIME_CENTROID", time0 + tidx + rng.random(nrows) * 0.1)
        main_tb.putcol("ANTENNA1", ant1[bidx].astype(np.int32))
        main_tb.putcol("ANTENNA2", ant2[bidx].astype(np.int32))
        main_tb.putcol("EXPOSURE", rng.random(nrows))
        main_tb.putcol("UVW", rng.normal(size=(nrows, 3)))
        cell = main_tb.getcell("DATA", 0).shape
        visibilities = {
            col: (
                rng.normal(size=(nrows,) + cell) + 1j * rng.normal(size=(nrows,) + cell)
            ).astype(np.complex64)
            for col in ("DATA", "CORRECTED_DATA")
        }
        main_tb.putcol("FLAG", rng.random((nrows,) + cell) < 0.3)
        if variant != "no_weight":
            main_tb.putcol("WEIGHT", rng.random((nrows, cell[1])).astype(np.float32))
        weights = rng.random((nrows,) + cell).astype(np.float32)
        if variant in ("single_dish", "single_dish_corrected"):
            main_tb.removecols(["DATA", "CORRECTED_DATA"])
            spectra = visibilities["DATA"].real.copy()
            _add_tiled_shape_column(main_tb, "FLOAT_DATA", spectra, 7)
            if variant == "single_dish_corrected":
                imag = 1j * visibilities["CORRECTED_DATA"].imag
                _add_narrow_tiled_column(
                    main_tb,
                    "CORRECTED_DATA",
                    [(0, (2 * spectra + imag).astype(np.complex64))],
                    (cell[1], 4, 7),
                )
                model = (spectra / 2 - imag).astype(np.complex64)
                _add_tiled_shape_column(main_tb, "MODEL_DATA", model, 7)
        elif variant == "rich":
            # (columns of a TiledColumnStMan cannot be removed one by one)
            main_tb.removecols(["DATA", "CORRECTED_DATA"])
            _add_tiled_shape_column(main_tb, "DATA", visibilities["DATA"], 7)
            _add_tiled_shape_column(
                main_tb, "CORRECTED_DATA", visibilities["CORRECTED_DATA"], 5
            )
            model = (weights + 1j * weights[:, ::-1]).astype(np.complex64)
            desc = tables.makearrcoldesc("MODEL_DATA", 0j, ndim=2, valuetype="complex")
            main_tb.addcols(tables.maketabdesc([desc]))  # StandardStMan
            main_tb.putcol("MODEL_DATA", model)
            _add_tiled_shape_column(main_tb, "WEIGHT_SPECTRUM", weights, 7)
            main_tb.putcol("FIELD_ID", ((tidx // 5) % 2).astype(np.int32))
            scan = 1 + np.minimum(tidx // 10, 2)
            main_tb.putcol("SCAN_NUMBER", scan.astype(np.int32))
            main_tb.putcol(
                "STATE_ID",
                np.select([scan == 1, scan == 2], [0, 1], -1).astype(np.int32),
            )
        elif variant == "narrow_tiles":
            _write_narrow_tiles(msname, main_tb, ddi, rng)
        elif variant == "no_weight":
            main_tb.removecols(["DATA", "CORRECTED_DATA"])
            _add_tiled_shape_column(main_tb, "DATA", visibilities["DATA"], 7)
        else:
            for col, values in visibilities.items():
                main_tb.putcol(col, values)
            if variant == "wsp_partial":
                defined = np.flatnonzero((pos < 100) | (pos >= 110))
                _add_tiled_shape_column(main_tb, "WEIGHT_SPECTRUM", weights, 7, defined)
    with tables.table(
        os.path.join(msname, "SPECTRAL_WINDOW"), readonly=False, ack=False
    ) as spw_tb:
        n_chan = spw_tb.getcol("CHAN_FREQ").shape[1]
        increasing = 1.0e9 + 1.0e6 * np.arange(n_chan)
        spw_tb.putcell("CHAN_FREQ", 0, increasing)
        spw_tb.putcell("CHAN_FREQ", 1, increasing[::-1] + 1.0e8)
        if variant == "narrow_tiles":
            n_chan1 = N_CHANNELS_SPW1_NARROW
            widths = np.full(n_chan1, spw_tb.getcell("CHAN_WIDTH", 1)[0])
            spw_tb.putcell("NUM_CHAN", 1, n_chan1)
            spw_tb.putcell("CHAN_FREQ", 1, 1.1e9 - 1.0e6 * np.arange(n_chan1))
            for col in ("CHAN_WIDTH", "EFFECTIVE_BW", "RESOLUTION"):
                spw_tb.putcell(col, 1, widths)
            spw_tb.putcell("TOTAL_BANDWIDTH", 1, float(widths.sum()))
    if variant == "rich":
        with tables.table(
            os.path.join(msname, "STATE"), readonly=False, ack=False
        ) as st:
            st.putcol(
                "OBS_MODE",
                np.array(["CALIBRATE_PHASE#ON_SOURCE", "OBSERVE_TARGET#ON_SOURCE"]),
            )
    if variant in ("rich", "single_dish", "single_dish_corrected"):
        _rewrite_pointing(msname, time0, rng)
    return msname


# The MAIN columns that make_per_column_dm_copy gives a data manager each
# (IncrementalStMan or StandardStMan, as in CASA split outputs)
PER_COLUMN_DM_COLUMNS = {
    "DATA_DESC_ID": "StandardStMan",
    "FIELD_ID": "IncrementalStMan",
    "SCAN_NUMBER": "IncrementalStMan",
    "STATE_ID": "IncrementalStMan",
    "OBSERVATION_ID": "IncrementalStMan",
    "ANTENNA1": "StandardStMan",
    "ANTENNA2": "StandardStMan",
    "FLAG_ROW": "StandardStMan",
    "TIME": "IncrementalStMan",
}


def make_per_column_dm_copy(msname: str, copy_name: str) -> str:
    """
    A deep copy of an MS (values and sub-tables) whose MAIN key columns
    (PER_COLUMN_DM_COLUMNS) have a data manager each, as in CASA split
    outputs (e.g. SNR_G55_10s.split.ms). The MSs of make_backend_ms hold them
    in one StandardStMan shared with other columns (as e.g.
    small_meerkat.ms).

    Returns
    -------
    str
        ``copy_name``.
    """
    tables = pytest.importorskip(
        "casacore.tables", reason="the copy needs python-casacore's copy(dminfo=)"
    )

    with tables.table(msname, ack=False) as main_tb:
        dminfo = {}
        for info in main_tb.getdminfo().values():
            columns = [c for c in info["COLUMNS"] if c not in PER_COLUMN_DM_COLUMNS]
            if columns:
                dminfo[f"*{len(dminfo) + 1}"] = dict(info, COLUMNS=columns)
        for column, dm_type in PER_COLUMN_DM_COLUMNS.items():
            dminfo[f"*{len(dminfo) + 1}"] = {
                "TYPE": dm_type,
                "NAME": column,
                "SPEC": {},
                "COLUMNS": [column],
            }
        main_tb.copy(copy_name, deep=True, valuecopy=True, dminfo=dminfo).close()
    return copy_name


# The DyscoStMan of add_dysco_column (casacore's specification of it)
DYSCO_DMINFO = {
    "TYPE": "DyscoStMan",
    "NAME": "Dysco",
    "SPEC": {
        "dataBitCount": 10,
        "weightBitCount": 12,
        "distribution": "TruncatedGaussian",
        "normalization": "AF",
        "studentTNu": 0.0,
        "distributionTruncation": 2.5,
    },
}


def add_dysco_column(msname: str, column: str, source: str) -> str:
    """
    Add ``column`` to the MAIN table of an MS in a DyscoStMan (DYSCO_DMINFO:
    lossy compression of visibilities; its flush tells casacore nothing, so
    the lock file of MAIN does not change when it is written), with the
    values of ``source``.

    Returns
    -------
    str
        ``msname``.
    """
    from xradio._utils._casacore.backend import tables

    with tables.table(msname, readonly=False, ack=False) as main_tb:
        values = main_tb.getcol(source)
        desc = tables.makearrcoldesc(
            column,
            values.flat[0],
            ndim=values.ndim - 1,
            shape=list(values.shape[1:]),
            valuetype="complex",
            datamanagertype="DyscoStMan",
            datamanagergroup=DYSCO_DMINFO["NAME"],
            options=5,  # (Direct | FixedShape: Dysco stores no other columns)
        )
        main_tb.addcols(tables.maketabdesc([desc]), dminfo=DYSCO_DMINFO)
        main_tb.putcol(column, values)
    return msname


def file_states(path: str) -> dict[str, tuple[int, int]]:
    """(size, mtime_ns) of every file under ``path`` but the table.lock
    files (lock requests rewrite them), by relative path."""
    states = {}
    for dirpath, _, filenames in os.walk(path):
        for filename in filenames:
            if filename == "table.lock":
                continue
            file_path = os.path.join(dirpath, filename)
            stat = os.stat(file_path)
            states[os.path.relpath(file_path, path)] = (stat.st_size, stat.st_mtime_ns)
    return states


@pytest.fixture(scope="session")
def backend_ms(tmp_path_factory):
    """
    ``backend_ms(variant)``: the path of a generated MS of one of
    BACKEND_MS_VARIANTS (made on first use, see make_backend_ms). Read only:
    tests that write into an MS copy it first (ms_copy). At the end of the
    session, a file of these MSs that changed fails the session.
    """
    base = tmp_path_factory.mktemp("msv2_backend_ms")
    paths: dict[str, str] = {}
    states: dict[str, dict] = {}

    def get(variant: str) -> str:
        if variant not in paths:
            paths[variant] = make_backend_ms(str(base / f"{variant}.ms"), variant)
            states[variant] = file_states(paths[variant])
        return paths[variant]

    yield get
    changed = {
        variant: sorted(
            set(file_states(paths[variant]).items()) ^ set(states[variant].items())
        )
        for variant in paths
    }
    shutil.rmtree(base, ignore_errors=True)
    changed = {variant: files for variant, files in changed.items() if files}
    assert not changed, f"Tests wrote into the session MSs: {changed}"


# The layouts of ms_copy: the MAIN key columns in one StandardStMan (as
# generated), or in a data manager each (make_per_column_dm_copy)
MS_COPY_LAYOUTS = ("shared", "per_column")


@pytest.fixture
def ms_copy(backend_ms, tmp_path):
    """
    ``ms_copy(variant, layout="shared", name=None)``: a copy in ``tmp_path``
    of a generated MS (backend_ms), which the test may write into. Layouts
    (MS_COPY_LAYOUTS): "shared" (a file copy, modification times kept) or
    "per_column" (make_per_column_dm_copy); or "dysco": as "shared", with
    MODEL_DATA added in a DyscoStMan (add_dysco_column, of DATA's values).
    """

    def copy(variant: str, layout: str = "shared", name: str | None = None) -> str:
        target = str(tmp_path / (name or f"{variant}_{layout}.ms"))
        if layout in ("shared", "dysco"):
            shutil.copytree(backend_ms(variant), target, symlinks=True)
            if layout == "dysco":
                add_dysco_column(target, "MODEL_DATA", "DATA")
        elif layout == "per_column":
            make_per_column_dm_copy(backend_ms(variant), target)
        else:
            raise ValueError(f"Unknown layout {layout!r}")
        return target

    return copy


@pytest.fixture(autouse=True)
def _msv2_partition_cache_off(monkeypatch):
    """The partition cache of the MSv2 backend is off in these tests (the
    default of partition_cache=None): opening an MS never uses partitions of
    an earlier open. Tests of the cache pass partition_cache explicitly.
    The reads keep MAIN open also just after a write that its lock file does
    not count (the generated MSs were written just now:
    KEPT_MAIN_RECENT_CHANGE_NS 0).
    The MAIN tables kept open by the reads of a test are closed after it,
    and the bands of tiles they keep and the trees of its opens forgotten."""
    from xradio.measurement_set._utils._msv2 import backend_arrays
    from xradio.measurement_set._utils._msv2.backend_arrays import (
        KEPT_MAIN,
        SHARED_BANDS,
    )
    from xradio.measurement_set._utils._msv2.backend_open import TREE_MEMO

    monkeypatch.setenv("XRADIO_MSV2_PARTITION_CACHE", "off")
    monkeypatch.setattr(backend_arrays, "KEPT_MAIN_RECENT_CHANGE_NS", 0)
    yield
    KEPT_MAIN.close_all()
    SHARED_BANDS.clear()
    TREE_MEMO.clear()
