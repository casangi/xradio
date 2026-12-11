import subprocess
import sys
import textwrap

import numpy as np
import pytest

from xradio._utils._casacore.backend import BACKEND, tables
from xradio.measurement_set._utils._msv2._tables import read_rows as rr

needs_in_place_reads = pytest.mark.skipif(
    not rr.backend_has_in_place_reads(),
    reason="tests python-casacore's in-place reads (getcolnp, selectrows), "
    "which the arcae shim lacks",
)
NROWS = 200
NCHAN = 6
NPOL = 2
# rows of the TSM_UNDEF column that are written (the others stay undefined)
UNDEF_DEFINED_ROWS = np.r_[0:10, 20:NROWS]
# sentinel values that no row of the test table holds
SENTINEL = {
    np.dtype(np.complex64): np.complex64(-123456 - 654321j),
    np.dtype(np.bool_): True,
    np.dtype(np.float32): np.float32(-1.5e30),
    np.dtype(np.float64): -1.5e300,
    np.dtype(np.int32): np.int32(-987654),
}


@pytest.fixture(scope="module")
def rows_table(tmp_path_factory):
    """
    A small casacore table with row-dependent values in scalar, fixed-shape
    (StandardStMan) and variable-shape (TiledShapeStMan) columns, plus a
    TiledShapeStMan column with undefined cells. Yields (path, reference values).
    """
    path = str(tmp_path_factory.mktemp("read_rows") / "rows.tab")
    desc = tables.maketabdesc(
        [
            tables.makescacoldesc("SCALAR_INT", 0, valuetype="int"),
            tables.makescacoldesc("SCALAR_DOUBLE", 0.0),
            tables.makescacoldesc("NAME", "none"),
            tables.makearrcoldesc("SSM_WEIGHT", 0.0, shape=[NPOL], valuetype="float"),
            tables.makearrcoldesc(
                "TSM_DATA",
                0j,
                ndim=2,
                valuetype="complex",
                datamanagertype="TiledShapeStMan",
                datamanagergroup="TSMData",
            ),
            tables.makearrcoldesc(
                "TSM_FLAG",
                False,
                ndim=2,
                valuetype="boolean",
                datamanagertype="TiledShapeStMan",
                datamanagergroup="TSMFlag",
            ),
            tables.makearrcoldesc(
                "TSM_UNDEF",
                0j,
                ndim=2,
                valuetype="complex",
                datamanagertype="TiledShapeStMan",
                datamanagergroup="TSMUndef",
            ),
        ]
    )
    rng = np.random.default_rng(42)
    rows = np.arange(NROWS)
    chan_pol = np.arange(NCHAN)[:, None] * 10 + np.arange(NPOL)[None, :]
    ref = {
        "SCALAR_INT": (rows * 3 - 7).astype(np.int32),
        "SCALAR_DOUBLE": rows * 0.25 + 1e9,
        "NAME": np.array([f"row{r}" for r in rows]),
        "SSM_WEIGHT": rng.random((NROWS, NPOL)).astype(np.float32),
        "TSM_DATA": (
            (rows[:, None, None] + 1) * 1000 + chan_pol[None] + 1j * rows[:, None, None]
        ).astype(np.complex64),
        "TSM_FLAG": rng.random((NROWS, NCHAN, NPOL)) < 0.5,
    }
    tb = tables.table(path, desc, nrow=NROWS, readonly=False, ack=False)
    try:
        for col, values in ref.items():
            tb.putcol(col, values)
        for row in UNDEF_DEFINED_ROWS:
            tb.putcell("TSM_UNDEF", int(row), ref["TSM_DATA"][row])
    finally:
        tb.close()
    yield path, ref


@pytest.fixture
def rows_tb(rows_table):
    path, ref = rows_table
    tb = tables.table(path, readonly=True, ack=False)
    yield tb, ref
    tb.close()


def sentinel_buffer(shape, dtype):
    dtype = np.dtype(dtype)
    return np.full(shape, SENTINEL[dtype], dtype=dtype)


ROW_SELECTIONS = {
    "all": np.arange(NROWS),
    "one_row": np.array([17]),
    "few_runs": np.r_[3:40, 50:51, 60:120, 199:200],
    # 100 runs of one row: more than FRAGMENTED_RUNS, read with selectrows
    "fragmented": np.arange(0, NROWS, 2),
    "random": np.sort(np.random.default_rng(1).choice(NROWS, 77, replace=False)),
}


@pytest.mark.parametrize(
    "rows",
    [
        np.array([], dtype=np.int64),
        np.array([5]),
        np.arange(10),
        np.array([0, 1, 2, 7, 8, 20]),
        np.array([1, 3, 5, 7]),
    ],
)
def test_rows_to_runs_round_trip(rows):
    starts, lengths = rr.rows_to_runs(rows)
    assert starts.dtype == np.int64 and lengths.dtype == np.int64
    assert np.all(lengths > 0)
    # runs are maximal: consecutive runs are separated by a gap
    assert np.all(starts[1:] > starts[:-1] + lengths[:-1])
    np.testing.assert_array_equal(rr.runs_to_rows(starts, lengths), rows)


def test_runs_to_rows_shape_mismatch():
    with pytest.raises(ValueError, match="differ in shape"):
        rr.runs_to_rows(np.array([0, 5]), np.array([3]))


def group_row_runs(row_group, n_groups):
    """(starts, lengths) of every group, from group_row_runs_flat."""
    run_starts, run_lengths, bounds = rr.group_row_runs_flat(row_group, n_groups)
    assert bounds.size == n_groups + 1 and bounds[0] == 0
    assert bounds[-1] == run_starts.size == run_lengths.size
    return [
        (run_starts[lo:hi], run_lengths[lo:hi])
        for lo, hi in zip(bounds[:-1], bounds[1:], strict=True)
    ]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_group_row_runs_matches_per_group_selection(seed):
    rng = np.random.default_rng(seed)
    n_groups = 7
    # runs of equal groups with gaps (-1 = no group), like MAIN rows of partitions
    row_group = np.repeat(rng.integers(-1, n_groups, 60), rng.integers(1, 9, 60))
    runs = group_row_runs(row_group, n_groups)
    assert len(runs) == n_groups
    for group, (starts, lengths) in enumerate(runs):
        np.testing.assert_array_equal(
            rr.runs_to_rows(starts, lengths), np.flatnonzero(row_group == group)
        )
        np.testing.assert_array_equal(
            (starts, lengths), rr.rows_to_runs(np.flatnonzero(row_group == group))
        )


def test_group_row_runs_empty():
    assert group_row_runs(np.array([], dtype=np.int64), 0) == []
    runs = group_row_runs(np.full(5, -1), 2)
    assert [r[0].size for r in runs] == [0, 0]


@pytest.mark.parametrize("selection", ROW_SELECTIONS)
@pytest.mark.parametrize(
    "col", ["SCALAR_INT", "SCALAR_DOUBLE", "SSM_WEIGHT", "TSM_DATA", "TSM_FLAG"]
)
@pytest.mark.parametrize("max_elems", [rr.DEFAULT_MAX_ELEMS, 25, 1])
def test_read_rows_matches_reference(rows_tb, selection, col, max_elems):
    tb, ref = rows_tb
    rows = ROW_SELECTIONS[selection]
    expected = ref[col][rows]
    out = sentinel_buffer(expected.shape, rr.column_dtype(tb, col))
    stats = rr.read_rows(tb, col, rows, out, max_elems=max_elems)
    np.testing.assert_array_equal(out, expected)

    cell_elems = int(np.prod(expected.shape[1:])) or 1
    rows_per_call = max(1, max_elems // cell_elems)
    starts, lengths = rr.rows_to_runs(rows)
    if starts.size <= rr.FRAGMENTED_RUNS and rows_per_call >= rows.size:
        # one call per run, but never one call over the whole column (one call
        # for several runs where the table reads rows: has_row_reads)
        whole_column = rows.size == NROWS
        if starts.size > 1 and rr.has_row_reads(tb, out, starts.size):
            assert stats["calls"] == 1
        else:
            assert stats["calls"] == starts.size + whole_column
        assert stats.get("selectrows_calls", 0) == 0
    if selection == "fragmented" and rows_per_call > rr.FRAGMENTED_RUNS:
        assert bool(stats.get("selectrows_calls")) == rr.has_in_place_reads(tb)
    if max_elems < rr.DEFAULT_MAX_ELEMS and starts.size <= rr.FRAGMENTED_RUNS:
        # max_elems caps every call
        assert stats["calls"] >= int(np.ceil(rows.size / rows_per_call))


@needs_in_place_reads
def test_read_rows_max_elems_bounds_every_call(rows_tb, monkeypatch):
    tb, ref = rows_tb
    calls = []

    class SpyTable:
        """Records the number of rows of every get*np call."""

        def __getattr__(self, name):
            return getattr(tb, name)

        def getcolnp(self, col, out, *args):
            calls.append(out.size)
            return tb.getcolnp(col, out, *args)

        def selectrows(self, rows):
            ref_tb = tb.selectrows(rows)
            calls.append(("selectrows", len(rows)))
            return ref_tb

    max_elems = 5 * NCHAN * NPOL
    rows = np.r_[0:150]
    out = sentinel_buffer((rows.size, NCHAN, NPOL), np.complex64)
    rr.read_rows(SpyTable(), "TSM_DATA", rows, out, max_elems=max_elems)
    np.testing.assert_array_equal(out, ref["TSM_DATA"][rows])
    assert calls and all(c <= max_elems for c in calls)
    assert len(calls) == 30


@pytest.mark.parametrize("selection", ["all", "few_runs", "fragmented", "one_row"])
@pytest.mark.parametrize(
    "chan, pol",
    [(slice(1, 4), None), (None, slice(1, 2)), (slice(5, 6), slice(0, 1))],
)
@pytest.mark.parametrize("max_elems", [7, rr.DEFAULT_MAX_ELEMS])
def test_read_rows_cell_slice(rows_tb, selection, chan, pol, max_elems):
    tb, ref = rows_tb
    rows = ROW_SELECTIONS[selection]
    expected = ref["TSM_DATA"][rows][
        :, chan if chan else slice(None), pol if pol else slice(None)
    ]
    out = sentinel_buffer(expected.shape, np.complex64)
    stats = rr.read_rows(
        tb, "TSM_DATA", rows, out, chan=chan, pol=pol, max_elems=max_elems
    )
    np.testing.assert_array_equal(out, expected)
    if selection == "fragmented" and max_elems == rr.DEFAULT_MAX_ELEMS:
        assert bool(stats.get("selectrows_calls")) == rr.has_in_place_reads(tb)


@pytest.mark.parametrize(
    "chan", [slice(-1, 2), slice(2, 2), slice(0, 4, 2), slice(None, 3)]
)
def test_read_rows_rejects_bad_slices(rows_tb, chan):
    tb, _ = rows_tb
    with pytest.raises(ValueError, match="slice"):
        rr.read_rows(
            tb,
            "TSM_DATA",
            np.arange(2),
            np.empty((2, 2, NPOL), np.complex64),
            chan=chan,
        )


@pytest.mark.parametrize(
    "rows, out_kind, error",
    [
        (np.array([3, 2]), "ok", ValueError),  # not sorted
        (np.array([2, 2]), "ok", ValueError),  # not unique
        (np.array([1, 2]), "complex128", TypeError),  # hidden-temporary dtype
        (np.array([1, 2]), "fortran", ValueError),
        (np.array([1, 2]), "unaligned", ValueError),  # silently not filled
        (np.array([1, 2]), "too_short", ValueError),
        (np.array([1, NROWS]), "ok", IndexError),
    ],
)
def test_read_rows_rejects_bad_arguments(rows_tb, rows, out_kind, error):
    tb, _ = rows_tb
    shape = (rows.size, NCHAN, NPOL)
    if out_kind == "ok":
        out = np.empty(shape, np.complex64)
    elif out_kind == "complex128":
        out = np.empty(shape, np.complex128)
    elif out_kind == "fortran":
        out = np.empty(shape, np.complex64, order="F")
    elif out_kind == "unaligned":
        nbytes = int(np.prod(shape)) * 8
        out = np.frombuffer(bytearray(nbytes + 1), dtype=np.complex64, offset=1)
        out = out.reshape(shape)
        assert not out.flags.aligned
    elif out_kind == "too_short":
        out = np.empty((rows.size - 1, NCHAN, NPOL), np.complex64)
    with pytest.raises(error):
        rr.read_rows(tb, "TSM_DATA", rows, out)


@pytest.mark.parametrize("max_elems", [0, rr.MAX_ELEMS_LIMIT + 1])
def test_read_rows_rejects_max_elems(rows_tb, max_elems):
    tb, _ = rows_tb
    with pytest.raises(ValueError, match="max_elems"):
        rr.read_rows(
            tb,
            "TSM_DATA",
            np.arange(2),
            np.empty((2, NCHAN, NPOL), np.complex64),
            max_elems=max_elems,
        )


def test_read_rows_slice_needs_2d_cells(rows_tb):
    tb, _ = rows_tb
    with pytest.raises(ValueError, match="2-D"):
        rr.read_rows(
            tb,
            "SSM_WEIGHT",
            np.arange(2),
            np.empty((2, 1), np.float32),
            chan=slice(0, 1),
        )


def test_read_rows_undefined_cells(rows_tb):
    tb, ref = rows_tb
    defined = np.r_[0:10]
    out = sentinel_buffer((defined.size, NCHAN, NPOL), np.complex64)
    rr.read_rows(tb, "TSM_UNDEF", defined, out)
    np.testing.assert_array_equal(out, ref["TSM_DATA"][defined])
    for rows in (np.r_[5:15], np.r_[12:13], np.r_[0:NROWS:3]):
        out = np.empty((rows.size, NCHAN, NPOL), np.complex64)
        with pytest.raises(RuntimeError):
            rr.read_rows(tb, "TSM_UNDEF", rows, out)


def test_read_rows_whole_column_with_undefined_cells_raises(rows_table, tmp_path):
    """
    casacore's whole-column read path crashes (SIGSEGV) on a TiledShapeStMan
    column with undefined cells. read_rows must never take it: run in a
    subprocess so that a regression does not take the test session down.
    """
    path, _ = rows_table
    one_row = str(tmp_path / "one_row.tab")
    code = textwrap.dedent(
        f"""
        import numpy as np
        from xradio._utils._casacore.backend import tables
        from xradio.measurement_set._utils._msv2._tables.read_rows import read_rows

        def check(tb, nrows):
            out = np.empty((nrows, {NCHAN}, {NPOL}), np.complex64)
            try:
                read_rows(tb, "TSM_UNDEF", np.arange(nrows), out)
            except RuntimeError:
                print("raised")

        tb = tables.table({path!r}, ack=False)
        check(tb, tb.nrows())
        tb.close()
        desc = tables.maketabdesc([tables.makearrcoldesc(
            "TSM_UNDEF", 0j, ndim=2, valuetype="complex",
            datamanagertype="TiledShapeStMan", datamanagergroup="G")])
        tb = tables.table({one_row!r}, desc, nrow=1, readonly=False, ack=False)
        check(tb, 1)
        tb.close()
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.split() == ["raised", "raised"]


def test_read_rows_to_grid_whole_column_with_undefined_cells_raises(
    rows_table, tmp_path
):
    """
    The same guard on the direct (no temporary) path of read_rows_to_grid: a
    partition of all rows mapped to consecutive cells is one direct segment
    over the whole column. Run in a subprocess (a regression is a SIGSEGV).
    """
    path, _ = rows_table
    one_row = str(tmp_path / "one_row.tab")
    code = textwrap.dedent(
        f"""
        import numpy as np
        from xradio._utils._casacore.backend import tables
        from xradio.measurement_set._utils._msv2._tables import read_rows as rr

        def check(tb, nrows):
            plan = rr.make_row_grid_plan(np.arange(nrows), np.arange(nrows), nrows, 1)
            assert plan.direct_lengths.tolist() == [nrows]
            grid = np.empty((nrows, 1, {NCHAN}, {NPOL}), np.complex64)
            try:
                rr.read_rows_to_grid(tb, "TSM_UNDEF", plan, grid)
            except RuntimeError:
                print("raised")

        tb = tables.table({path!r}, ack=False)
        check(tb, tb.nrows())
        tb.close()
        desc = tables.maketabdesc([tables.makearrcoldesc(
            "TSM_UNDEF", 0j, ndim=2, valuetype="complex",
            datamanagertype="TiledShapeStMan", datamanagergroup="G")])
        tb = tables.table({one_row!r}, desc, nrow=1, readonly=False, ack=False)
        check(tb, 1)
        tb.close()
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.split() == ["raised", "raised"]


def test_read_column_rows(rows_tb):
    tb, ref = rows_tb
    rows = ROW_SELECTIONS["few_runs"]
    for col in ("SCALAR_INT", "SCALAR_DOUBLE", "SSM_WEIGHT", "TSM_DATA", "NAME"):
        values = rr.read_column_rows(tb, col, rows)
        np.testing.assert_array_equal(values, ref[col][rows])
        if col != "NAME":  # strings: per-run getcol fallback
            # the dtype python-casacore's getcol returns
            assert values.dtype == tb.getcol(col, 0, 2).dtype


def make_plan_case(seed, nt=9, nb=6, keep=0.8, n_dup=0, shuffle_cells=False):
    """
    Rows (ascending, runs separated by gaps) and their grid cells for a
    partition of the test table: time-major cells (or shuffled ones, as for a
    baseline-major MS), some cells missing, optionally duplicated cells.
    """
    rng = np.random.default_rng(seed)
    cells = np.arange(nt * nb)
    if shuffle_cells:
        cells = rng.permutation(cells)
    cells = cells[rng.random(cells.size) < keep]
    if n_dup:
        src = rng.integers(0, cells.size, n_dup)
        cells = np.insert(cells, rng.integers(0, cells.size, n_dup), cells[src])
    n = cells.size
    gaps = rng.random(n) < 0.15
    rows = np.cumsum(1 + gaps * rng.integers(1, 4, n)) - 1 + rng.integers(0, 5)
    assert rows[-1] < NROWS
    return rows, cells, nt, nb


def test_make_row_grid_plan_direct_and_scatter():
    rows = np.r_[10:40, 50:52, 60:80]
    gidx = np.r_[0:30, 100:102, 30:50]
    plan = rr.make_row_grid_plan(rows, gidx, 120, min_direct_rows=16)
    np.testing.assert_array_equal(plan.direct_offsets, [0, 32])
    np.testing.assert_array_equal(plan.direct_lengths, [30, 20])
    np.testing.assert_array_equal(plan.scatter_idx, [30, 31])
    assert not plan.grid_is_full
    assert plan.n_duplicate_rows == 0
    # a jump in grid index (with consecutive rows) also ends a direct segment
    plan = rr.make_row_grid_plan(np.arange(40), np.r_[0:20, 40:60], 60)
    np.testing.assert_array_equal(plan.direct_lengths, [20, 20])
    full = rr.make_row_grid_plan(np.arange(20), np.arange(20), 20)
    assert full.grid_is_full and full.scatter_idx.size == 0
    # segments shorter than min_direct_rows are batched through the scatter path
    short = rr.make_row_grid_plan(np.arange(12), np.arange(12), 12)
    assert short.grid_is_full and short.scatter_idx.size == 12


def test_make_row_grid_plan_duplicates_are_scattered():
    rows = np.arange(40)
    gidx = np.r_[0:20, 19:38]  # row 20 duplicates the cell of row 19
    gidx = np.r_[gidx, 5]  # row 39 duplicates the cell of row 5
    plan = rr.make_row_grid_plan(rows, gidx, 38, min_direct_rows=1)
    assert plan.n_duplicate_rows == 4
    scattered = set(plan.scatter_idx.tolist())
    assert {5, 19, 20, 39} <= scattered
    direct = set(
        np.concatenate(
            [
                np.arange(o, o + n)
                for o, n in zip(plan.direct_offsets, plan.direct_lengths, strict=True)
            ]
        ).tolist()
    )
    assert not direct & {5, 19, 20, 39}
    assert direct | scattered == set(range(40))
    assert plan.grid_is_full


def test_make_row_grid_plan_rejects():
    with pytest.raises(IndexError):
        rr.make_row_grid_plan(np.arange(3), np.array([0, 1, 9]), 9)
    with pytest.raises(ValueError):
        rr.make_row_grid_plan(np.arange(3), np.arange(2), 9)
    with pytest.raises(ValueError):
        rr.make_row_grid_plan(np.array([2, 1, 3]), np.arange(3), 9)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("n_dup", [0, 5])
@pytest.mark.parametrize("shuffle_cells", [False, True])
@pytest.mark.parametrize("col", ["TSM_DATA", "TSM_FLAG", "SSM_WEIGHT", "SCALAR_DOUBLE"])
@pytest.mark.parametrize(
    "max_elems, max_tmp_bytes",
    [(rr.DEFAULT_MAX_ELEMS, rr.DEFAULT_MAX_TMP_BYTES), (40, 200)],
)
def test_read_rows_to_grid_matches_fancy_assignment(
    rows_tb, seed, n_dup, shuffle_cells, col, max_elems, max_tmp_bytes
):
    tb, ref = rows_tb
    rows, gidx, nt, nb = make_plan_case(seed, n_dup=n_dup, shuffle_cells=shuffle_cells)
    values = ref[col][rows]
    dtype = rr.column_dtype(tb, col)
    # reference: the TaQL path's numpy fancy assignment of all rows (last wins)
    expected = sentinel_buffer((nt, nb) + values.shape[1:], dtype)
    expected[gidx // nb, gidx % nb] = values

    plan = rr.make_row_grid_plan(rows, gidx, nt * nb, min_direct_rows=4)
    grid = sentinel_buffer(expected.shape, dtype)
    stats = rr.read_rows_to_grid(
        tb, col, plan, grid, max_elems=max_elems, max_tmp_bytes=max_tmp_bytes
    )
    np.testing.assert_array_equal(grid, expected)
    assert stats.get("direct_rows", 0) + stats.get("scatter_rows", 0) == rows.size
    assert stats.get("max_tmp_bytes", 0) <= max(
        max_tmp_bytes, int(np.prod(values.shape[1:])) * dtype.itemsize
    )
    if n_dup:
        assert plan.n_duplicate_rows > 0


class RowOrderSpy:
    """
    Table proxy that records the base-table rows of every get*np call, in call
    order (selectrows reference tables included).
    """

    def __init__(self, tb):
        self._tb = tb
        self.rows_read: list[np.ndarray] = []

    def __getattr__(self, name):
        return getattr(self._tb, name)

    def _record(self, args, nrow_total):
        startrow, nrow = (args + (0, nrow_total))[:2]
        self.rows_read.append(np.arange(startrow, startrow + nrow))

    def getcolnp(self, col, out, *args):
        self._record(args, out.shape[0])
        return self._tb.getcolnp(col, out, *args)

    def getcolslicenp(self, col, out, blc, trc, inc, *args):
        self._record(args, out.shape[0])
        return self._tb.getcolslicenp(col, out, blc, trc, inc, *args)

    def selectrows(self, rows):
        spy = self

        class RefSpy:
            def __init__(self, ref):
                self._ref = ref

            def __getattr__(self, name):
                return getattr(self._ref, name)

            def getcolnp(self, col, out, *args):
                spy.rows_read.append(np.asarray(rows, dtype=np.int64))
                return self._ref.getcolnp(col, out, *args)

            def getcolslicenp(self, col, out, *args):
                spy.rows_read.append(np.asarray(rows, dtype=np.int64))
                return self._ref.getcolslicenp(col, out, *args)

        return RefSpy(self._tb.selectrows(rows))


# bytes of one TSM_DATA cell
DATA_ROW_BYTES = NCHAN * NPOL * 8


def assert_one_ascending_pass(spy, rows, max_elems=rr.DEFAULT_MAX_ELEMS):
    """Every call reads ascending rows, after those of the previous call (each
    table row at most once), every partition row is read, and at most
    MAX_GAP_FRACTION of the partition rows are other (bridged) rows. Returns
    the number of bridged rows read."""
    read_order = np.concatenate(spy.rows_read)
    assert np.all(np.diff(read_order) > 0)
    assert np.isin(rows, read_order).all()
    extra = read_order.size - rows.size
    assert extra <= rr.MAX_GAP_FRACTION * rows.size
    assert max(r.size for r in spy.rows_read) * NCHAN * NPOL <= max(
        max_elems, NCHAN * NPOL
    )
    return extra


@needs_in_place_reads
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("n_dup", [0, 5])
@pytest.mark.parametrize("max_tmp_bytes", [rr.DEFAULT_MAX_TMP_BYTES, 200])
@pytest.mark.parametrize("min_read_bytes", [0, 6 * DATA_ROW_BYTES, None])
def test_read_rows_to_grid_reads_rows_in_one_ascending_pass(
    rows_tb, seed, n_dup, max_tmp_bytes, min_read_bytes
):
    """
    Direct segments and the other rows are read interleaved, in row order: a
    pass over the direct segments followed by a second pass over the scattered
    rows reads the tiles that hold both twice (one row-slab tile cache). With
    min_read_bytes 0 every direct segment is read straight into the grid, with
    6 rows the longer ones, by default none here (all through the temporary).
    """
    tb, ref = rows_tb
    rows, gidx, nt, nb = make_plan_case(seed, n_dup=n_dup)
    plan = rr.make_row_grid_plan(rows, gidx, nt * nb, min_direct_rows=4)
    assert plan.direct_lengths.size and plan.scatter_idx.size  # both kinds
    # scattered rows lie between direct segments
    first_direct = plan.direct_offsets[0]
    assert (plan.scatter_idx > first_direct).any()
    spy = RowOrderSpy(tb)
    grid = sentinel_buffer((nt, nb, NCHAN, NPOL), np.complex64)
    kw = {} if min_read_bytes is None else {"min_read_bytes": min_read_bytes}
    stats = rr.read_rows_to_grid(
        spy, "TSM_DATA", plan, grid, max_tmp_bytes=max_tmp_bytes, **kw
    )
    extra = assert_one_ascending_pass(spy, rows)
    assert stats.get("gap_rows", 0) == extra
    assert stats.get("direct_rows", 0) + stats.get("scatter_rows", 0) == rows.size
    if min_read_bytes is None:  # default: the segments here are all short
        assert stats.get("direct_rows", 0) == 0
    elif min_read_bytes == 0:
        assert stats["direct_rows"] == plan.direct_lengths.sum()
    expected = sentinel_buffer(grid.shape, np.complex64)
    expected[gidx // nb, gidx % nb] = ref["TSM_DATA"][rows]
    np.testing.assert_array_equal(grid, expected)


@needs_in_place_reads
@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("n_dup", [0, 7])
@pytest.mark.parametrize("shuffle_cells", [False, True])
@pytest.mark.parametrize("max_elems", [rr.DEFAULT_MAX_ELEMS, 40])
@pytest.mark.parametrize(
    "max_tmp_bytes, min_read_bytes",
    [
        (rr.DEFAULT_MAX_TMP_BYTES, None),
        (30 * DATA_ROW_BYTES, 10 * DATA_ROW_BYTES),
        (7 * DATA_ROW_BYTES, 3 * DATA_ROW_BYTES),
        (DATA_ROW_BYTES, 0),
    ],
)
def test_read_rows_to_grid_read_planning(
    rows_tb, seed, n_dup, shuffle_cells, max_elems, max_tmp_bytes, min_read_bytes
):
    """
    Partitions with gaps of every size (bridged or not), duplicated cells and
    shuffled cells, read with temporaries and minimum read sizes from one row
    up: the grid is the fancy assignment of all rows (the last row wins), the
    table is read in one ascending pass, every call within max_elems, and the
    rows read beyond the partition are bounded.
    """
    tb, ref = rows_tb
    rng = np.random.default_rng(seed)
    # runs of 1-40 rows separated by gaps of 1-6 rows
    lengths = rng.integers(1, 41, 12)
    gaps = rng.integers(1, 7, 12)
    starts = np.cumsum(gaps + np.r_[0, lengths[:-1]]) - gaps[0] + rng.integers(0, 3)
    rows = rr.runs_to_rows(starts, lengths)
    rows = rows[rows < NROWS]
    nb = 7
    nt = -(-(rows.size + n_dup) // nb) + 1
    cells = np.arange(nt * nb)
    if shuffle_cells:
        cells = rng.permutation(cells)
    cells = np.sort(rng.choice(cells.size, rows.size, replace=False))
    cells = rng.permutation(cells) if shuffle_cells else cells
    if n_dup:
        cells[rng.integers(0, rows.size, n_dup)] = cells[
            rng.integers(0, rows.size, n_dup)
        ]
    plan = rr.make_row_grid_plan(rows, cells, nt * nb, min_direct_rows=2)
    spy = RowOrderSpy(tb)
    grid = sentinel_buffer((nt, nb, NCHAN, NPOL), np.complex64)
    kw = {} if min_read_bytes is None else {"min_read_bytes": min_read_bytes}
    stats = rr.read_rows_to_grid(
        spy,
        "TSM_DATA",
        plan,
        grid,
        max_elems=max_elems,
        max_tmp_bytes=max_tmp_bytes,
        **kw,
    )
    expected = sentinel_buffer(grid.shape, np.complex64)
    expected[cells // nb, cells % nb] = ref["TSM_DATA"][rows]
    np.testing.assert_array_equal(grid, expected)
    extra = assert_one_ascending_pass(spy, rows, max_elems)
    assert stats.get("gap_rows", 0) == extra
    assert stats.get("direct_rows", 0) + stats.get("scatter_rows", 0) == rows.size
    assert stats.get("max_tmp_bytes", 0) <= max(max_tmp_bytes, DATA_ROW_BYTES)


@pytest.fixture(scope="module")
def small_tiles_table(tmp_path_factory):
    """A TiledShapeStMan column with 16-row tiles (one tile per row-slab)."""
    path = str(tmp_path_factory.mktemp("small_tiles") / "tiles.tab")
    nrows = 2048
    desc = tables.maketabdesc(
        [
            tables.makearrcoldesc(
                "DATA",
                0j,
                ndim=2,
                valuetype="complex",
                datamanagertype="TiledShapeStMan",
                datamanagergroup="TiledData",
            )
        ]
    )
    dminfo = {
        "*1": {
            "NAME": "TiledData",
            "TYPE": "TiledShapeStMan",
            "SPEC": {"DEFAULTTILESHAPE": np.array([NPOL, NCHAN, 16], dtype=np.int32)},
            "COLUMNS": ["DATA"],
        }
    }
    tb = tables.table(path, desc, dminfo=dminfo, nrow=nrows, readonly=False, ack=False)
    try:
        values = np.arange(nrows * NCHAN * NPOL, dtype=np.float32).reshape(
            nrows, NCHAN, NPOL
        )
        tb.putcol("DATA", values.astype(np.complex64))
    finally:
        tb.close()
    return path, nrows


def _rchar() -> int:
    with open("/proc/self/io") as io_file:
        for line in io_file:
            if line.startswith("rchar:"):
                return int(line.split()[1])
    raise RuntimeError("no rchar in /proc/self/io")


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="needs /proc/self/io (Linux)"
)
def test_read_rows_to_grid_reads_each_tile_once(small_tiles_table):
    """
    Bytes read for a partition that mixes direct and scattered rows inside the
    same tiles equal those of one ascending read of the same rows (they were
    about 2x with a direct pass followed by a scatter pass).
    """
    path, nrows = small_tiles_table
    # In every block of 24 rows, rows 0-19 map to consecutive cells (a direct
    # segment) and rows 20-23 to their cells in reverse order (scattered), so
    # the 16-row tiles hold both kinds of rows.
    rows = np.arange(nrows)
    gidx = rows.copy()
    tail = rows % 24 >= 20
    gidx[tail] = (rows[tail] // 24) * 24 + 43 - rows[tail] % 24
    plan = rr.make_row_grid_plan(rows, gidx, nrows, min_direct_rows=8)
    assert plan.direct_lengths.size > 10 and plan.scatter_idx.size > 10

    def measure(read):
        # usernoread, as the converter opens MAIN: with the default (auto)
        # locking every call also reads the lock file (about 325 bytes)
        lock = {"option": "usernoread"}
        with tables.table(path, readonly=True, ack=False, lockoptions=lock) as tb:
            before = _rchar()
            read(tb)
            return _rchar() - before

    grid = np.empty((nrows, 1, NCHAN, NPOL), np.complex64)
    rows_path = measure(lambda tb: rr.read_rows_to_grid(tb, "DATA", plan, grid))
    out = np.empty((nrows, NCHAN, NPOL), np.complex64)
    one_pass = measure(lambda tb: rr.read_rows(tb, "DATA", rows, out))
    # a direct pass followed by a scatter pass read 1.3x here
    assert rows_path <= one_pass + 64
    np.testing.assert_array_equal(grid.reshape(out.shape)[gidx], out)


def test_read_rows_to_grid_dtype_differs_scatters(rows_tb):
    tb, ref = rows_tb
    rows, gidx, nt, nb = make_plan_case(3, keep=1.0)
    plan = rr.make_row_grid_plan(rows, gidx, nt * nb)
    grid = np.zeros((nt, nb, NCHAN, NPOL), np.complex128)
    stats = rr.read_rows_to_grid(tb, "TSM_DATA", plan, grid)
    expected = np.zeros_like(grid)
    expected[gidx // nb, gidx % nb] = ref["TSM_DATA"][rows]
    np.testing.assert_array_equal(grid, expected)
    assert stats.get("direct_rows", 0) == 0


def test_read_rows_to_grid_minimum_read_size(rows_tb):
    """
    All rows of the table, time-major with a baseline missing at some times (as
    3c391): the direct segments are short, so they are read through the
    temporary in calls of a whole temporary, and copied into the grid as
    slices; only direct segments of at least min_read_bytes are read straight
    into the grid.
    """
    tb, ref = rows_tb
    nb = 10
    keep = np.ones((NROWS // 8, nb), dtype=bool)
    keep[3::4, 6] = False  # the 7th baseline missing at every 4th time
    gidx = np.flatnonzero(keep.ravel())[:NROWS]
    rows = np.arange(gidx.size)
    nt = int(gidx[-1]) // nb + 1
    plan = rr.make_row_grid_plan(rows, gidx, nt * nb, min_direct_rows=4)
    assert plan.direct_lengths.max() < 40 and plan.scatter_idx.size == 0
    expected = np.zeros((nt, nb, NCHAN, NPOL), np.complex64)
    expected[gidx // nb, gidx % nb] = ref["TSM_DATA"][rows]
    reads = {}
    for name, kw in {
        "temporary": {"max_tmp_bytes": 50 * DATA_ROW_BYTES},
        "slices": {
            "max_tmp_bytes": 50 * DATA_ROW_BYTES,
            "min_read_bytes": 40 * DATA_ROW_BYTES,
        },
        "all_direct": {"max_tmp_bytes": 50 * DATA_ROW_BYTES, "min_read_bytes": 0},
    }.items():
        spy = RowOrderSpy(tb)
        grid = np.zeros_like(expected)
        stats = rr.read_rows_to_grid(spy, "TSM_DATA", plan, grid, **kw)
        np.testing.assert_array_equal(grid, expected)
        assert_one_ascending_pass(spy, rows)
        reads[name] = ([r.size for r in spy.rows_read], stats)
    calls, stats = reads["temporary"]
    assert calls == [50] * (rows.size // 50) + (
        [rows.size % 50] if rows.size % 50 else []
    )
    assert stats.get("direct_rows", 0) == 0 and stats["scatter_rows"] == rows.size
    # with a minimum read size of 0, one call per direct segment, as before
    calls, stats = reads["all_direct"]
    assert len(calls) == plan.direct_lengths.size
    assert stats["direct_rows"] == rows.size


def test_read_rows_to_grid_slice_copies(rows_tb, monkeypatch):
    """Direct segments read through the temporary are copied into the grid as
    slices (here every segment of at least 8 rows), the rest scattered; with
    duplicated cells the last row still wins."""
    tb, ref = rows_tb
    monkeypatch.setattr(rr, "MIN_SLICE_COPY_BYTES", 8 * DATA_ROW_BYTES)
    for seed in range(5):
        rows, gidx, nt, nb = make_plan_case(seed, nt=15, nb=9, keep=0.95, n_dup=4)
        plan = rr.make_row_grid_plan(rows, gidx, nt * nb, min_direct_rows=4)
        assert (plan.direct_lengths >= 8).any()
        grid = sentinel_buffer((nt, nb, NCHAN, NPOL), np.complex64)
        rr.read_rows_to_grid(tb, "TSM_DATA", plan, grid, max_tmp_bytes=1000)
        expected = sentinel_buffer(grid.shape, np.complex64)
        expected[gidx // nb, gidx % nb] = ref["TSM_DATA"][rows]
        np.testing.assert_array_equal(grid, expected)


def test_read_rows_to_grid_last_row_wins_around_slice_copies(rows_tb, monkeypatch):
    """
    In one temporary batch, the rows scattered before, between and after the
    slice-copied direct segments keep the order of the rows: of duplicated
    (time, baseline) cells the last row wins, also for the duplicates that
    are both scattered before the first slice copy (rows 0 and 2) and for
    duplicates on either side of a slice copy (rows 1 and 17, 3 and 31).
    """
    tb, ref = rows_tb
    monkeypatch.setattr(rr, "MIN_SLICE_COPY_BYTES", 8 * DATA_ROW_BYTES)
    nt, nb = 6, 10
    gidx = np.r_[[3, 7, 3, 9], 20:32, [40, 7], 45:58, [9, 58]]
    rows = 50 + np.arange(gidx.size)
    plan = rr.make_row_grid_plan(rows, gidx, nt * nb, min_direct_rows=4)
    np.testing.assert_array_equal(plan.direct_offsets, [4, 18])
    np.testing.assert_array_equal(plan.direct_lengths, [12, 13])
    assert plan.n_duplicate_rows == 6
    grid = sentinel_buffer((nt, nb, NCHAN, NPOL), np.complex64)
    stats = rr.read_rows_to_grid(
        tb, "TSM_DATA", plan, grid, min_read_bytes=100 * DATA_ROW_BYTES
    )
    # one temporary: both direct segments slice-copied from it
    assert stats.get("direct_rows", 0) == 0 and stats["scatter_rows"] == rows.size
    expected = sentinel_buffer(grid.shape, np.complex64)
    expected[gidx // nb, gidx % nb] = ref["TSM_DATA"][rows]  # the last row wins
    np.testing.assert_array_equal(grid, expected)
    for cell, row in ((3, 2), (7, 17), (9, 31)):
        np.testing.assert_array_equal(
            grid[cell // nb, cell % nb], ref["TSM_DATA"][rows[row]]
        )


@needs_in_place_reads
def test_read_rows_to_grid_bridges_small_gaps(rows_tb, monkeypatch):
    """
    Gaps of other rows between long runs are read (and discarded) with them,
    in one call; gaps over MAX_GAP_FRACTION of the shorter run or over
    MAX_GAP_BYTES are not, and short runs then go through one selectrows call.
    """
    tb, ref = rows_tb

    def read(rows, **kw):
        # cells in reverse row order: no direct segment, all rows through the
        # temporary
        cells = np.arange(rows.size)[::-1]
        plan = rr.make_row_grid_plan(rows, cells, rows.size)
        spy = RowOrderSpy(tb)
        grid = np.zeros((rows.size, 1, NCHAN, NPOL), np.complex64)
        stats = rr.read_rows_to_grid(spy, "TSM_DATA", plan, grid, **kw)
        np.testing.assert_array_equal(grid[cells, 0], ref["TSM_DATA"][rows])
        assert_one_ascending_pass(spy, rows)
        return spy.rows_read, stats

    # gaps of 2 and 1 rows between runs of 60+ rows: one call over rows 0-199
    rows = np.r_[0:60, 62:130, 131:199]
    calls, stats = read(rows)
    assert [(c[0], c.size) for c in calls] == [(0, 199)]
    assert stats["gap_rows"] == 3 and stats.get("selectrows_calls", 0) == 0
    # 19 runs of 8 rows with gaps of 2 (over 1/8 of a run): one selectrows call
    # of the partition rows only
    rows = rr.runs_to_rows(np.arange(0, 190, 10), np.full(19, 8))
    calls, stats = read(rows)
    assert len(calls) == 1 and stats["selectrows_calls"] == 1
    assert stats.get("gap_rows", 0) == 0
    # with a minimum read size of one row, one call per run
    calls, stats = read(rows, min_read_bytes=DATA_ROW_BYTES)
    assert [c.size for c in calls] == [8] * 19
    # gaps over MAX_GAP_BYTES are not bridged
    monkeypatch.setattr(rr, "MAX_GAP_BYTES", DATA_ROW_BYTES)
    calls, stats = read(np.r_[0:60, 62:130, 131:199], min_read_bytes=DATA_ROW_BYTES)
    assert stats.get("gap_rows", 0) == 1  # only the 1-row gap
    assert [(c[0], c.size) for c in calls] == [(0, 60), (62, 137)]
    # (a temporary of only a few pieces is read with one call per piece, even
    # if they are shorter than the minimum read size)
    calls, stats = read(np.r_[0:60, 62:130, 131:199])
    assert [(c[0], c.size) for c in calls] == [(0, 60), (62, 137)]
    assert stats.get("selectrows_calls", 0) == 0


def test_read_rows_to_grid_bridge_fallback(rows_tb, monkeypatch):
    """A bridged gap over undefined cells (or cells of another shape) makes the
    read fail: the partition rows are read again without it, and no other gap
    of the column is bridged."""
    tb, ref = rows_tb
    monkeypatch.setattr(rr, "MAX_GAP_FRACTION", 1.0)
    # rows 10-19 of TSM_UNDEF are undefined; the gap 150-151 is defined
    rows = np.r_[0:10, 20:150, 152:NROWS]
    plan = rr.make_row_grid_plan(rows, np.arange(rows.size), rows.size)
    spy = RowOrderSpy(tb)
    grid = np.zeros((rows.size, 1, NCHAN, NPOL), np.complex64)
    stats = rr.read_rows_to_grid(
        spy, "TSM_UNDEF", plan, grid, max_tmp_bytes=100 * DATA_ROW_BYTES
    )
    np.testing.assert_array_equal(grid[:, 0], ref["TSM_DATA"][rows])
    assert stats["bridge_fallbacks"] == 1 and stats.get("gap_rows", 0) == 0
    # the failed call (the first temporary, rows 0-99), then the partition
    # rows only (the gap 150-151 is not bridged either)
    np.testing.assert_array_equal(spy.rows_read[0], np.arange(100))
    np.testing.assert_array_equal(np.concatenate(spy.rows_read[1:]), rows)
    # a partition row that cannot be read still raises
    rows = np.r_[0:15, 20:NROWS]
    plan = rr.make_row_grid_plan(rows, np.arange(rows.size), rows.size)
    grid = np.zeros((rows.size, 1, NCHAN, NPOL), np.complex64)
    with pytest.raises(RuntimeError):
        rr.read_rows_to_grid(tb, "TSM_UNDEF", plan, grid)


@needs_in_place_reads
def test_read_rows_to_grid_bridge_fallback_other_shape(tmp_path):
    """A bridged gap over cells of another shape (rows of another DDI in a
    TiledShapeStMan column) fails to read; the partition rows are read again
    without it."""
    path = str(tmp_path / "shapes.tab")
    desc = tables.maketabdesc(
        [
            tables.makearrcoldesc(
                "DATA",
                0j,
                ndim=2,
                valuetype="complex",
                datamanagertype="TiledShapeStMan",
                datamanagergroup="TSMData",
            )
        ]
    )
    nrows, other = 200, np.r_[100:104]
    with tables.table(path, desc, nrow=nrows, readonly=False, ack=False) as tb:
        values = (np.arange(nrows * NCHAN * NPOL) + 0.5j).reshape(nrows, NCHAN, NPOL)
        for row in range(nrows):
            cell = values[row, :3] if row in other else values[row]
            tb.putcell("DATA", row, cell.astype(np.complex64))
    rows = np.setdiff1d(np.arange(nrows), other)
    plan = rr.make_row_grid_plan(rows, np.arange(rows.size), rows.size)
    with tables.table(path, ack=False) as tb:
        spy = RowOrderSpy(tb)
        grid = np.zeros((rows.size, 1, NCHAN, NPOL), np.complex64)
        stats = rr.read_rows_to_grid(spy, "DATA", plan, grid)
    np.testing.assert_array_equal(grid[:, 0], values[rows].astype(np.complex64))
    assert stats["bridge_fallbacks"] == 1 and stats.get("gap_rows", 0) == 0
    # the bridged call (rows 0-198: never the whole column), then the
    # partition rows
    np.testing.assert_array_equal(spy.rows_read[0], np.arange(nrows - 1))
    np.testing.assert_array_equal(np.concatenate(spy.rows_read[1:]), rows)


class GetcolSpy:
    """Table proxy with the read API of the arcae shim (no in-place reads) that
    records the rows of every getcol (getcolslice, getcolrows) call."""

    def __init__(self, tb):
        self._tb = tb
        self.rows_read: list[np.ndarray] = []

    def __getattr__(self, name):
        if name in rr.IN_PLACE_READ_METHODS:
            raise AttributeError(name)
        method = getattr(self._tb, name)
        if name != rr.ROW_READ_METHOD:
            return method

        def getcolrows(col, rownrs, *cells):
            self.rows_read.append(np.asarray(rownrs))
            return method(col, rownrs, *cells)

        return getcolrows

    def getcol(self, col, startrow, nrow):
        self.rows_read.append(np.arange(startrow, startrow + nrow))
        return self._tb.getcol(col, startrow, nrow)

    def getcolslice(self, col, blc, trc, inc, startrow, nrow):
        self.rows_read.append(np.arange(startrow, startrow + nrow))
        return self._tb.getcolslice(col, blc, trc, inc, startrow, nrow)


def test_read_rows_to_grid_without_in_place_reads_bridges_fixed_shapes_only(
    rows_tb,
):
    """Without in-place reads (arcae) gaps are bridged in columns of a fixed
    cell shape only: arcae's read of a bridged gap of cells of another shape
    fails with a TypeError or IndexError, not casacore's RuntimeError."""
    tb, ref = rows_tb
    rows = np.r_[0:60, 62:130, 131:199]
    plan = rr.make_row_grid_plan(rows, np.arange(rows.size)[::-1], rows.size)
    # (one getcolrows call for the runs of TSM_DATA where the table has it)
    tsm_calls = (
        [(0, 196)]
        if hasattr(tb, rr.ROW_READ_METHOD)
        else [(0, 60), (62, 68), (131, 68)]
    )
    for col, calls, gap_rows in (
        ("SSM_WEIGHT", [(0, 199)], 3),
        ("TSM_DATA", tsm_calls, 0),
    ):
        spy = GetcolSpy(tb)
        grid = np.zeros((rows.size, 1) + ref[col].shape[1:], ref[col].dtype)
        stats = rr.read_rows_to_grid(spy, col, plan, grid)
        np.testing.assert_array_equal(grid[::-1, 0], ref[col][rows])
        assert [(c[0], c.size) for c in spy.rows_read] == calls
        assert stats.get("gap_rows", 0) == gap_rows


@pytest.mark.parametrize("chan", [None, slice(1, 4)])
def test_read_rows_without_in_place_reads_bounds_every_getcol(
    rows_tb, monkeypatch, chan
):
    """Without in-place reads (arcae) the runs are read with getcolrows calls
    (getcol calls of every run where the table has no getcolrows) of at most
    GETCOL_MAX_BYTES of the cells read (of a channel range only, with sliced
    reads), in one ascending pass."""
    tb, ref = rows_tb
    monkeypatch.setattr(rr, "GETCOL_MAX_BYTES", 7 * DATA_ROW_BYTES)
    rows = ROW_SELECTIONS["few_runs"]
    expected = ref["TSM_DATA"][rows][:, chan or slice(None)]
    spy = GetcolSpy(tb)
    # rows of 7 whole cells per call, or of 14 cells of 3 of the 6 channels
    step = 14 if chan is not None and rr.has_sliced_reads(spy) else 7
    out = sentinel_buffer(expected.shape, np.complex64)
    stats = rr.read_rows(spy, "TSM_DATA", rows, out, chan=chan)
    np.testing.assert_array_equal(out, expected)
    np.testing.assert_array_equal(np.concatenate(spy.rows_read), rows)
    if hasattr(tb, rr.ROW_READ_METHOD):  # one getcolrows for the runs
        runs = [rows.size]
    else:
        runs = rr.rows_to_runs(rows)[1].tolist()
    sizes = [min(step, n - r0) for n in runs for r0 in range(0, n, step)]
    assert [c.size for c in spy.rows_read] == sizes
    assert stats["calls"] == len(spy.rows_read)


def test_read_rows_to_grid_without_in_place_reads_bounds_every_getcol(
    rows_tb, monkeypatch
):
    """Without in-place reads (arcae) the reads of a grid, bridged or not,
    are getcol or getcolrows calls of at most GETCOL_MAX_BYTES, in one
    ascending pass."""
    tb, ref = rows_tb
    monkeypatch.setattr(rr, "GETCOL_MAX_BYTES", 7 * DATA_ROW_BYTES)
    rows = np.r_[0:60, 62:130, 131:199]
    plan = rr.make_row_grid_plan(rows, np.arange(rows.size)[::-1], rows.size)
    for col, read_order, sizes in (
        # fixed cell shape (8 bytes): gaps bridged, 84 rows per call
        ("SSM_WEIGHT", np.arange(199), [84, 84, 31]),
        # variably shaped: no gap bridged, 7 rows per call
        (
            "TSM_DATA",
            rows,
            [7] * 28
            if hasattr(tb, rr.ROW_READ_METHOD)  # one getcolrows of the pieces
            else [7] * 8 + [4] + ([7] * 9 + [5]) * 2,
        ),
    ):
        spy = GetcolSpy(tb)
        grid = np.zeros((rows.size, 1) + ref[col].shape[1:], ref[col].dtype)
        stats = rr.read_rows_to_grid(spy, col, plan, grid)
        np.testing.assert_array_equal(grid[::-1, 0], ref[col][rows])
        np.testing.assert_array_equal(np.concatenate(spy.rows_read), read_order)
        assert [c.size for c in spy.rows_read] == sizes
        assert stats["calls"] == len(sizes)


def test_row_reads_only_for_runs_below_max_run_bytes(rows_tb, monkeypatch):
    """Without in-place reads (arcae) the runs of scattered rows are read with
    one getcolrows call while they average fewer than ROW_READ_MAX_RUN_BYTES,
    else with getcol calls of every run (read_rows and read_rows_to_grid)."""
    tb, ref = rows_tb
    rows = ROW_SELECTIONS["few_runs"]
    starts, lengths = rr.rows_to_runs(rows)
    run_bytes = rows.size * DATA_ROW_BYTES / starts.size
    per_run = list(zip(starts.tolist(), lengths.tolist(), strict=True))
    one_call = [(int(rows[0]), rows.size)] if hasattr(tb, rr.ROW_READ_METHOD) else None
    # grid in reversed row order: every row read through the temporary
    plan = rr.make_row_grid_plan(rows, np.arange(rows.size)[::-1], rows.size)
    for max_run_bytes, calls in ((run_bytes, per_run), (run_bytes + 1, one_call)):
        monkeypatch.setattr(rr, "ROW_READ_MAX_RUN_BYTES", max_run_bytes)
        spy = GetcolSpy(tb)
        out = sentinel_buffer(ref["TSM_DATA"][rows].shape, np.complex64)
        rr.read_rows(spy, "TSM_DATA", rows, out)
        grid = np.zeros((rows.size, 1) + out.shape[1:], np.complex64)
        rr.read_rows_to_grid(spy, "TSM_DATA", plan, grid)
        np.testing.assert_array_equal(out, ref["TSM_DATA"][rows])
        np.testing.assert_array_equal(grid[::-1, 0], ref["TSM_DATA"][rows])
        assert [(int(c[0]), c.size) for c in spy.rows_read] == 2 * (calls or per_run)


def test_tmp_pieces():
    """Runs joined across bridged gaps, cut at the temporary's size, trimmed
    to partition rows, never across a direct segment (barrier)."""
    rows = np.r_[0:40, 41:80, 90:95, 200:230]
    pieces = rr._tmp_pieces(rows, None, 8, 1000, bridge=True)
    # the 1-row gap is bridged (1 <= 39 / 8), the 10-row one is not
    np.testing.assert_array_equal(pieces.row0, [0, 90, 200])
    np.testing.assert_array_equal(pieces.row1, [80, 95, 230])
    np.testing.assert_array_equal(pieces.idx0, [0, 79, 84])
    np.testing.assert_array_equal(pieces.idx1, [79, 84, 114])
    assert not pieces.barrier.any()
    # cut at 32 table rows (the window 32-63 of the bridged span, then 64-79)
    pieces = rr._tmp_pieces(rows, None, 8, 32, bridge=True)
    np.testing.assert_array_equal(pieces.row0, [0, 32, 64, 90, 200])
    np.testing.assert_array_equal(pieces.row1, [32, 64, 80, 95, 230])
    # no bridging
    pieces = rr._tmp_pieces(rows, None, 8, 1000, bridge=False)
    np.testing.assert_array_equal(pieces.row0, [0, 41, 90, 200])
    # a direct segment between rows 39 and 41 (positions jump): not bridged
    pos = np.r_[0:40, 50:89, 89:94, 94:124]
    pieces = rr._tmp_pieces(rows, pos, 8, 1000, bridge=True)
    np.testing.assert_array_equal(pieces.row0, [0, 41, 90, 200])
    np.testing.assert_array_equal(pieces.barrier, [False, True, False, False])
    batches, largest = rr._tmp_batches(pieces, 1000)
    assert batches == [(0, 1), (1, 4)] and largest == 39 + 5 + 30
    batches, largest = rr._tmp_batches(pieces, 40)
    assert batches == [(0, 1), (1, 2), (2, 4)] and largest == 40


def test_read_rows_to_grid_channel_slice(rows_tb):
    tb, ref = rows_tb
    rows, gidx, nt, nb = make_plan_case(1)
    plan = rr.make_row_grid_plan(rows, gidx, nt * nb)
    grid = sentinel_buffer((nt, nb, 2, NPOL), np.complex64)
    rr.read_rows_to_grid(tb, "TSM_DATA", plan, grid, chan=slice(2, 4), max_elems=8)
    expected = sentinel_buffer((nt, nb, 2, NPOL), np.complex64)
    expected[gidx // nb, gidx % nb] = ref["TSM_DATA"][rows][:, 2:4, :]
    np.testing.assert_array_equal(grid, expected)


class SliceSpy:
    """Table proxy that records the polarizations (first, last) of every
    sliced read (getcolslice, getcolslicenp, ROW_READ_METHOD), also of the
    tables selectrows makes."""

    def __init__(self, tb, pols=None):
        self._tb = tb
        self.pols = [] if pols is None else pols

    def __getattr__(self, name):
        method = getattr(self._tb, name)
        if name == "selectrows":
            return lambda *args: SliceSpy(method(*args), self.pols)
        if name == "getcolslicenp":

            def read(col, out, blc, trc, *args):
                self.pols.append((blc[-1], trc[-1]))
                return method(col, out, blc, trc, *args)

        elif name == "getcolslice":

            def read(col, blc, trc, *args):
                self.pols.append((blc[-1], trc[-1]))
                return method(col, blc, trc, *args)

        elif name == rr.ROW_READ_METHOD:

            def read(col, rownrs, *cells):
                self.pols.append((cells[0][-1], cells[1][-1]))
                return method(col, rownrs, *cells)

        else:
            return method
        return read


@pytest.mark.parametrize("col", ["TSM_DATA", "TSM_FLAG"])
@pytest.mark.parametrize(
    "case", ["one_run", "whole_table", "runs_and_direct_segments", "fragmented"]
)
def test_read_rows_to_grid_reads_all_polarizations(rows_tb, col, case):
    """With ``cell_pols``, a range of fewer polarizations is read with all of
    them and taken from them, in every way of reading a grid (one run of
    shuffled cells, a whole table, runs with direct segments, which are not
    read straight into the grid then, scattered rows): the same values as
    the range alone."""
    tb, ref = rows_tb
    rng = np.random.default_rng(7)
    if case == "one_run":
        rows = np.arange(10, 60)
    elif case == "whole_table":
        rows = np.arange(NROWS)
    elif case == "fragmented":
        rows = np.arange(0, NROWS, 3)
    if case == "runs_and_direct_segments":
        rows, gidx, nt, nb = make_plan_case(3)
        plan = rr.make_row_grid_plan(rows, gidx, nt * nb, min_direct_rows=2)
    else:
        nt, nb = rows.size + 5, 1
        gidx = rng.permutation(nt)[: rows.size]
        plan = rr.make_row_grid_plan(rows, gidx, nt * nb)
    chan = slice(1, 4)
    for pol in range(NPOL):
        expected = sentinel_buffer((nt, nb, 3, 1), ref[col].dtype)
        expected[gidx // nb, gidx % nb] = ref[col][rows][:, chan, pol : pol + 1]
        for cell_pols, read in ((0, (pol, pol)), (NPOL, (0, NPOL - 1))):
            spy = SliceSpy(tb)
            grid = sentinel_buffer(expected.shape, expected.dtype)
            stats = rr.read_rows_to_grid(
                spy,
                col,
                plan,
                grid,
                chan=chan,
                pol=slice(pol, pol + 1),
                min_read_bytes=0,
                cell_pols=cell_pols,
            )
            np.testing.assert_array_equal(grid, expected)
            assert spy.pols and set(spy.pols) == {read}, (pol, cell_pols)
            if cell_pols:
                assert "direct_rows" not in stats
    # all the polarizations: read as they are
    spy = SliceSpy(tb)
    grid = sentinel_buffer((nt, nb, 3, NPOL), ref[col].dtype)
    rr.read_rows_to_grid(
        spy, col, plan, grid, chan=chan, pol=slice(0, NPOL), cell_pols=NPOL
    )
    assert grid[gidx // nb, gidx % nb].tolist() == ref[col][rows][:, chan].tolist()
    assert set(spy.pols) == {(0, NPOL - 1)}


def test_read_rows_to_grid_one_run_without_in_place_reads(rows_tb):
    """Without in-place reads (arcae) the cells of one run of rows are read
    straight into their (shuffled) cells, without a temporary, with getcol
    calls of the run; of a whole table, of all its rows but the last, then
    the last."""
    tb, ref = rows_tb
    for rows in (np.arange(10, 60), np.arange(NROWS)):
        ncells = rows.size + 5
        gidx = np.random.default_rng(1).permutation(ncells)[: rows.size]
        plan = rr.make_row_grid_plan(rows, gidx, ncells)
        spy = GetcolSpy(tb)
        grid = sentinel_buffer((ncells, 1, NCHAN, NPOL), np.complex64)
        stats = rr.read_rows_to_grid(spy, "TSM_DATA", plan, grid)
        expected = sentinel_buffer(grid.shape, np.complex64)
        expected[gidx, 0] = ref["TSM_DATA"][rows]
        np.testing.assert_array_equal(grid, expected)
        assert "max_tmp_bytes" not in stats and stats["scatter_rows"] == rows.size
        whole = int(rows.size == NROWS)
        calls = [(int(rows[0]), rows.size - whole)] + [(NROWS - 1, 1)] * whole
        assert [(int(r[0]), r.size) for r in spy.rows_read] == calls
        assert stats["calls"] == len(calls)


@pytest.mark.parametrize("col", ["TSM_DATA", "TSM_FLAG"])
def test_read_run_cells(rows_tb, monkeypatch, col):
    """Without in-place reads (arcae) read_run_cells reads the range of the
    cells of a run of rows, of the column's dtype, with one getcolslice call
    if it holds at most GETCOL_MAX_BYTES, else with calls of at most
    GETCOL_MAX_BYTES of the cells read (of the range alone, with sliced
    reads); of a whole table, with calls of all its rows but the last, then
    the last (never the whole column)."""
    tb, ref = rows_tb
    chan, pol = slice(1, 4), slice(0, NPOL)

    def read(row0, nrow):
        spy = GetcolSpy(tb)
        values = rr.read_run_cells(spy, col, row0, nrow, chan, pol)
        np.testing.assert_array_equal(
            values, ref[col][row0 : row0 + nrow, chan, pol], strict=True
        )
        return spy, [(int(r[0]), r.size) for r in spy.rows_read]

    # a whole table, which fits: all its rows but the last, then the last
    assert read(0, NROWS)[1] == [(0, NROWS - 1), (NROWS - 1, 1)]
    # (7 rows of the range: 3 channels of every polarization)
    monkeypatch.setattr(rr, "GETCOL_MAX_BYTES", 7 * 3 * NPOL * ref[col].itemsize)
    # a run that fits: one getcolslice call
    assert read(30, 7)[1] == [(30, 7)]
    # a longer run: calls of 7 rows of the range (sliced reads), else of 3 rows
    # of whole cells (of twice the bytes)
    spy, calls = read(30, 50)
    step = 7 if rr.has_sliced_reads(spy) else 3
    assert calls == [(30 + r, min(step, 50 - r)) for r in range(0, 50, step)]


@pytest.mark.parametrize("col", ["TSM_DATA", "TSM_FLAG"])
@pytest.mark.parametrize(
    "case", ["one_run", "whole_table", "fragmented", "runs_and_direct_segments"]
)
@pytest.mark.parametrize(
    "chan, pol, cell_pols",
    [
        (None, None, 0),
        (slice(1, 5), slice(0, NPOL), 0),
        (slice(0, 3), slice(1, 2), 0),
        (slice(2, 6), slice(0, 1), NPOL),
    ],
)
def test_read_rows_to_grid_reverse_channels(
    rows_tb, monkeypatch, col, case, chan, pol, cell_pols
):
    """With ``reverse_channels`` the channels of every cell go into the grid
    in reverse order, in every way of reading a grid (one run of shuffled
    cells, a whole table, scattered rows, runs with direct segments, copied
    as slices, and duplicated cells, the last row winning; whole cells,
    ranges of channels and polarizations, a range of polarizations taken
    from all of them; temporaries of a few rows; a grid of another dtype):
    the values read in order, reversed. No row is read straight into the
    grid."""
    tb, ref = rows_tb
    monkeypatch.setattr(rr, "MIN_SLICE_COPY_BYTES", 1)  # (every direct segment)
    if case == "runs_and_direct_segments":
        rows, gidx, nt, nb = make_plan_case(2, nt=15, nb=9, keep=0.95, n_dup=5)
    else:
        rows = {
            "one_run": np.arange(10, 60),
            "whole_table": np.arange(NROWS),
            "fragmented": np.arange(0, NROWS, 3),
        }[case]
        nt, nb = rows.size + 5, 1
        gidx = np.random.default_rng(3).permutation(nt)[: rows.size]
    plan = rr.make_row_grid_plan(rows, gidx, nt * nb, min_direct_rows=2)
    values = ref[col][rows][:, chan or slice(None), pol or slice(None)]
    expected = sentinel_buffer((nt, nb) + values.shape[1:], values.dtype)
    expected[gidx // nb, gidx % nb] = values[:, ::-1]
    dtypes = [values.dtype] + ([np.dtype(np.complex128)] if col == "TSM_DATA" else [])
    for dtype in dtypes:
        for max_elems, max_tmp_bytes in (
            (rr.DEFAULT_MAX_ELEMS, rr.DEFAULT_MAX_TMP_BYTES),
            (40, 200),
        ):
            grid = expected.astype(dtype)
            grid[gidx // nb, gidx % nb] = SENTINEL[values.dtype]
            stats = rr.read_rows_to_grid(
                tb,
                col,
                plan,
                grid,
                chan=chan,
                pol=pol,
                max_elems=max_elems,
                max_tmp_bytes=max_tmp_bytes,
                min_read_bytes=0,
                cell_pols=cell_pols,
                reverse_channels=True,
            )
            np.testing.assert_array_equal(grid, expected.astype(dtype))
            assert "direct_rows" not in stats


def test_read_rows_to_grid_reverse_channels_needs_2d_cells(rows_tb):
    tb, _ = rows_tb
    grid = np.empty((4, 1, NPOL), np.float32)
    for nrows in [4, 0]:
        plan = rr.make_row_grid_plan(np.arange(nrows), np.arange(nrows), 4)
        with pytest.raises(ValueError, match="2-D"):
            rr.read_rows_to_grid(tb, "SSM_WEIGHT", plan, grid, reverse_channels=True)
    with pytest.raises(ValueError, match="dst_cells"):
        rr._read_cells_getcol(tb, "SSM_WEIGHT", grid, None, 0, 4, reverse=True)


def _assign_cells_cases(dtype, rng):
    """(name, dst, the key of its view, index, src) of assign_cells."""

    def make(*shape, dt=dtype):
        dt = np.dtype(dt)
        if dt == np.bool_:
            return rng.random(shape) < 0.5
        size = int(np.prod(shape)) * dt.itemsize  # any bits (NaNs, -0.0)
        return rng.integers(0, 256, size, dtype=np.uint8).view(dt).reshape(shape)

    cells = np.array([7, 2, 2, 9, 0, 5, 7])  # repeated cells: the last wins
    k = cells.size
    rev, whole = (slice(None), slice(None, None, -1)), ()
    cases = [
        ("dst reversed", (10, 6, 2), rev, cells, make(k, 6, 2)),
        ("src reversed", (10, 6, 2), whole, cells, make(k, 6, 2)[:, ::-1]),
        ("both reversed", (10, 6, 2), rev, cells, make(k, 6, 2)[:, ::-1]),
        ("slice", (10, 6, 2), rev, slice(2, 9), make(7, 6, 2)),
        ("cells and channels", (10, 6, 2), rev, (cells, slice(1, 4)), make(k, 3, 2)),
        ("polarization range", (10, 6, 2), rev, cells, make(k, 6, 4)[..., 1:3]),
        ("polarization step", (10, 6, 2), rev, cells, make(k, 6, 4)[..., ::2]),
        ("one polarization", (10, 6, 1), rev, cells, make(k, 6, 1)),
        ("broadcast", (10, 6, 2), rev, cells, make(6, 2)),
        ("no cells", (10, 6, 2), rev, cells[:0], make(0, 6, 2)),
        ("1-D cells", (10, 2), whole, cells, make(k, 2)),
        ("scalars", (10,), whole, cells, make(k)),
    ]
    for name, shape, view, index, src in cases:
        yield name, make(*shape), view, index, src
    if np.dtype(dtype).kind == "c":
        src = (rng.normal(size=(k, 6, 2)) + 1j).astype(dtype)  # (finite values)
        yield "cast", make(10, 6, 2, dt=np.complex128), rev, cells, src


@pytest.mark.parametrize(
    "dtype", [np.complex64, np.float64, np.int32, np.int16, np.bool_]
)
def test_assign_cells_is_assignment(dtype):
    """assign_cells(dst, index, src) is ``dst[index] = src``, bit for bit:
    with the channels of either reversed, int arrays (repeated cells, none),
    slices and tuples of them as index, a range, one or a step of
    polarizations, broadcasting, 1-D and scalar cells, a cast."""
    rng = np.random.default_rng(11)
    for name, base, view, index, src in _assign_cells_cases(dtype, rng):
        got, expected = base.copy(), base.copy()
        rr.assign_cells(got[view], index, src)
        expected[view][index] = src
        assert got.tobytes() == expected.tobytes(), name


def test_read_rows_to_grid_rejects_wrong_grid(rows_tb):
    tb, _ = rows_tb
    plan = rr.make_row_grid_plan(np.arange(4), np.arange(4), 4)
    with pytest.raises(ValueError):
        rr.read_rows_to_grid(
            tb, "TSM_DATA", plan, np.empty((3, 1, NCHAN, NPOL), np.complex64)
        )


def test_main_table_rows(rows_tb):
    tb, ref = rows_tb
    rows = ROW_SELECTIONS["few_runs"]
    part = rr.MainTableRows(tb, rows)
    assert part.nrows() == rows.size
    assert part.colnames() == tb.colnames()
    assert part.rownumbers() == rows.tolist()
    assert part.isscalarcol("SCALAR_INT") and not part.isscalarcol("TSM_DATA")
    np.testing.assert_array_equal(part.getcol("TSM_DATA"), ref["TSM_DATA"][rows])
    np.testing.assert_array_equal(
        part.getcol("SCALAR_INT", 0, -1), ref["SCALAR_INT"][rows]
    )
    np.testing.assert_array_equal(
        part.getcol("SCALAR_DOUBLE", 5, 7), ref["SCALAR_DOUBLE"][rows[5:12]]
    )
    assert part.getcell("SCALAR_DOUBLE", 3) == tb.getcell("SCALAR_DOUBLE", int(rows[3]))
    assert part.iscelldefined("TSM_DATA", 0)
    assert part.name() == tb.name()

    tidxs = np.arange(rows.size) // 4
    bidxs = np.arange(rows.size) % 4
    shape = (int(tidxs.max()) + 1, 4)
    plan = part.grid_plan(tidxs, bidxs, shape)
    assert part.grid_plan(tidxs, bidxs, shape) is plan
    with pytest.raises(ValueError):
        part.grid_plan(tidxs[:-1], bidxs[:-1], shape)
    part.close()
    with pytest.raises(IndexError):
        rr.MainTableRows(tb, np.array([0, NROWS]))
    with pytest.raises(ValueError):
        rr.MainTableRows(tb, np.array([3, 1]))


def test_main_table_rows_plans_follow_new_index_arrays(rows_tb):
    """
    The cached plans are keyed by the index arrays themselves, not by their
    id(): a new array that reuses a freed array's id must not get the stale
    plan (which would scatter the data into the wrong cells).
    """
    tb, _ = rows_tb
    nt, nb = 4, 10
    part = rr.MainTableRows(tb, np.arange(nt * nb))
    times = [np.repeat(np.arange(nt), nb), np.repeat(np.arange(nt)[::-1], nb)]
    baselines = np.tile(np.arange(nb), nt)
    n_stale = 0
    for trial in range(100):
        tidxs = times[trial % 2].copy()
        bidxs = baselines.copy()
        plan = part.grid_plan(tidxs, bidxs, (nt, nb))
        n_stale += not np.array_equal(plan.gidx, tidxs * nb + bidxs)
        assert part.grid_plan(tidxs, bidxs, (nt, nb)) is plan
        # freed in reverse order: the next copies typically get the same ids
        del plan
        del bidxs
        del tidxs
    assert n_stale == 0
    for trial in range(50):
        tidxs = np.repeat(np.roll(np.arange(nt), trial), nb)
        bidxs = np.tile(np.arange(nb), nt)
        chunk_rows = part.time_chunk_rows(tidxs, bidxs, (3, 1), nb)
        assert part.time_chunk_rows(tidxs, bidxs, (3, 1), nb) is chunk_rows
        assert chunk_rows.tidxs is tidxs
        del tidxs, bidxs, chunk_rows
    # equal values in a new array: a new plan (arrays may change in between)
    tidxs, bidxs = np.repeat(np.arange(nt), nb), np.tile(np.arange(nb), nt)
    plan = part.grid_plan(tidxs, bidxs, (nt, nb))
    assert part.grid_plan(tidxs.copy(), bidxs, (nt, nb)) is not plan
    assert part.grid_plan(tidxs.tolist(), bidxs, (nt, nb)).gidx.size == nt * nb
    part.release_plans()
    assert part._grid_plan is None and part._time_chunk_rows is None


# the scalar columns of the test table that SharedMainColumns reads
SHARED_COLUMNS = ["SCALAR_INT", "SCALAR_DOUBLE"]


class GetcolTable:
    """
    ``tb`` without in-place reads (as the arcae shim), its getcol calls
    recorded; ``returned`` changes what they return.
    """

    def __init__(self, tb):
        self._tb = tb
        self.calls = []
        self.returned = lambda values: values

    def __getattr__(self, name):
        if name in rr.IN_PLACE_READ_METHODS:
            raise AttributeError(name)
        return getattr(self._tb, name)

    def getcol(self, col, startrow=0, nrow=-1, rowincr=1):
        self.calls.append((col, startrow, nrow))
        return self.returned(self._tb.getcol(col, startrow, nrow, rowincr))


def test_read_scalar_column(rows_tb):
    """
    All rows of a scalar column in an array of its dtype: read in place
    (read_row_range), or with one getcol of the whole column from a table
    without in-place reads, which raises for values of another dtype or shape.
    """
    tb, ref = rows_tb
    table = GetcolTable(tb)
    for read_from in (tb, table):
        for col in SHARED_COLUMNS:
            values = rr.read_scalar_column(read_from, col)
            assert values.dtype == rr.column_dtype(tb, col)
            np.testing.assert_array_equal(values, ref[col])
        with pytest.raises(TypeError, match="NAME"):
            rr.read_scalar_column(read_from, "NAME")
    assert table.calls == [(col, 0, -1) for col in SHARED_COLUMNS]
    for returned in (
        lambda values: values.astype(np.int64),
        lambda values: values[:, None],
    ):
        table.returned = returned
        with pytest.raises(TypeError, match="Column SCALAR_INT read as"):
            rr.read_scalar_column(table, "SCALAR_INT")


class ScalarColumnsTable(GetcolTable):
    """
    ``GetcolTable`` that reads several scalar columns with one call (as the
    arcae shim's ``getscalarcols``), those calls recorded too; ``together``
    changes what they return.
    """

    def __init__(self, tb):
        super().__init__(tb)
        self.together = lambda values: values

    def getscalarcols(self, cols):
        self.calls.append(("getscalarcols", list(cols)))
        values = {col: self._tb.getcol(col) for col in cols if self.isscalarcol(col)}
        return self.together(values)


def test_read_scalar_columns(rows_tb):
    """
    All rows of several scalar columns of a table that reads them together
    (the arcae shim), as read_scalar_column reads each, without the columns
    that it does not have or cannot read so; none for other tables.
    """
    tb, ref = rows_tb
    values = rr.read_scalar_columns(
        tb, ["SCALAR_INT", "NAME", "MISSING", "SCALAR_DOUBLE"]
    )
    if hasattr(tb, "getscalarcols"):
        assert list(values) == SHARED_COLUMNS
        for col in SHARED_COLUMNS:
            np.testing.assert_array_equal(values[col], ref[col], strict=True)
    else:
        assert values == {}


def spy_column_reads(monkeypatch):
    """
    The columns read for all the rows of a table (``read_scalar_column``,
    which only SharedMainColumns calls) and per partition
    (``read_column_rows``), in the order of the reads (that return).
    """
    reads = {"shared": [], "partition": []}

    def spy_on(kind, read):
        def spy(table, col, *args, **kwargs):
            values = read(table, col, *args, **kwargs)
            reads[kind].append(col)
            return values

        return spy

    monkeypatch.setattr(
        rr, "read_scalar_column", spy_on("shared", rr.read_scalar_column)
    )
    monkeypatch.setattr(
        rr, "read_column_rows", spy_on("partition", rr.read_column_rows)
    )
    return reads


@pytest.mark.parametrize("selection", ["all", "one_row", "few_runs", "fragmented"])
def test_main_table_rows_shared_columns(rows_tb, selection, monkeypatch):
    """
    While shared columns of its table are active, MainTableRows.getcol of a
    scalar column takes a copy of the partition's rows from them (the values
    and dtype of a read of its own), each column read once for all the
    partitions; the other columns are read per partition.
    """
    tb, ref = rows_tb
    rows = ROW_SELECTIONS[selection]
    cols = SHARED_COLUMNS + ["NAME", "SSM_WEIGHT", "TSM_DATA"]
    dtypes = {col: rr.MainTableRows(tb, rows).getcol(col).dtype for col in cols}
    start, n = rows.size // 3, (rows.size + 1) // 2
    reads = spy_column_reads(monkeypatch)
    shared = rr.SharedMainColumns(tb)
    with rr.activate_shared_columns(shared) as active:
        assert active is shared
        for part in (rr.MainTableRows(tb, rows), rr.MainTableRows(tb, rows)):
            for col in cols:
                values = part.getcol(col)
                np.testing.assert_array_equal(values, ref[col][rows])
                assert values.dtype == dtypes[col]
                np.testing.assert_array_equal(
                    part.getcol(col, start, n), ref[col][rows[start : start + n]]
                )
            for col in SHARED_COLUMNS:
                values = part.getcol(col)
                assert not np.shares_memory(values, shared.column(col))
                values[...] = 0
                np.testing.assert_array_equal(part.getcol(col), ref[col][rows])
                empty = part.getcol(col, 0, 0)
                assert empty.shape == (0,) and empty.dtype == dtypes[col]
    assert reads["shared"] == SHARED_COLUMNS
    assert reads["partition"] == 2 * [col for col in cols[2:] for _ in range(2)]
    for col in SHARED_COLUMNS:
        assert not shared.column(col).flags.writeable
        np.testing.assert_array_equal(shared.column(col), ref[col])
    assert shared.column("NAME") is None and shared.column("TSM_DATA") is None


def test_shared_columns_read_together(rows_tb, monkeypatch):
    """
    The SharedMainColumns of a table that reads several scalar columns with
    one call read those of SHARED_COLUMN_NAMES so at the first request, into
    the values and dtypes of read_scalar_column. The columns that this read
    does not give as it would (or all, if it fails) are read with
    read_scalar_column, once.
    """
    tb, ref = rows_tb
    rows = ROW_SELECTIONS["few_runs"]
    monkeypatch.setattr(
        rr, "SHARED_COLUMN_NAMES", ("SCALAR_DOUBLE", "NAME", "SCALAR_INT", "MISSING")
    )

    def fail(values):
        raise OSError("simulated read failure")

    def int64(values):
        return {col: values.astype(np.int64) for col, values in values.items()}

    reads = spy_column_reads(monkeypatch)
    for together, read_alone in (
        (lambda values: values, []),
        (lambda values: {"SCALAR_INT": values["SCALAR_INT"]}, ["SCALAR_DOUBLE"]),
        (int64, ["SCALAR_INT", "SCALAR_DOUBLE"]),
        (fail, ["SCALAR_INT", "SCALAR_DOUBLE"]),
    ):
        table = ScalarColumnsTable(tb)
        table.together = together
        reads["shared"].clear()
        shared = rr.SharedMainColumns(table)
        with rr.activate_shared_columns(shared):
            for _ in range(2):
                part = rr.MainTableRows(table, rows)
                for col in SHARED_COLUMNS:
                    np.testing.assert_array_equal(
                        part.getcol(col), ref[col][rows], strict=True
                    )
        assert table.calls == [
            ("getscalarcols", ["SCALAR_DOUBLE", "NAME", "SCALAR_INT"]),
            *((col, 0, -1) for col in read_alone),
        ]
        assert reads == {"shared": read_alone, "partition": []}
        for col in SHARED_COLUMNS:
            assert not shared.column(col).flags.writeable


def test_shared_columns_serve_their_table_in_their_block(
    rows_table, rows_tb, monkeypatch
):
    """
    Shared columns serve the reads of their table (handle) only, while the
    ``with`` block that activates them is active (not in a block within it
    that activates None).
    """
    path, _ = rows_table
    tb, _ = rows_tb
    part = rr.MainTableRows(tb, ROW_SELECTIONS["few_runs"])
    reads = spy_column_reads(monkeypatch)
    other = tables.table(path, readonly=True, ack=False)
    try:
        part.getcol("SCALAR_INT")
        with rr.activate_shared_columns(rr.SharedMainColumns(tb)):
            rr.MainTableRows(other, part.rows).getcol("SCALAR_INT")
            with rr.activate_shared_columns(None) as active:
                assert active is None
                part.getcol("SCALAR_INT")
            assert reads == {"shared": [], "partition": ["SCALAR_INT"] * 3}
            part.getcol("SCALAR_INT")
        part.getcol("SCALAR_INT")
    finally:
        other.close()
    assert reads == {"shared": ["SCALAR_INT"], "partition": ["SCALAR_INT"] * 4}


def test_shared_columns_failed_read_falls_back(rows_tb, monkeypatch):
    """
    A column whose shared read fails is read per partition (that meet their
    own errors), without another shared read.
    """
    tb, ref = rows_tb
    rows = ROW_SELECTIONS["fragmented"]
    failed = []

    def failing_read(table, col, *args, **kwargs):
        failed.append(col)
        raise OSError("simulated read failure")

    monkeypatch.setattr(rr, "read_scalar_column", failing_read)
    shared = rr.SharedMainColumns(tb)
    with rr.activate_shared_columns(shared):
        for _ in range(2):
            np.testing.assert_array_equal(
                rr.MainTableRows(tb, rows).getcol("SCALAR_INT"),
                ref["SCALAR_INT"][rows],
            )
    assert failed == ["SCALAR_INT"] and shared.column("SCALAR_INT") is None


@pytest.mark.parametrize("selection", ["all", "fragmented"])
def test_shared_columns_rows_beyond_the_shared_read(rows_tb, selection, monkeypatch):
    """
    Rows of a partition beyond those of a shared column (of a table that has
    lost rows since the partition was made) are read by the partition: the
    error of a read without shared columns, not fewer values.
    """
    tb, _ = rows_tb
    part = rr.MainTableRows(tb, ROW_SELECTIONS[selection])
    monkeypatch.setattr(tb, "nrows", lambda: NROWS // 2)
    read = rr.read_scalar_column  # (a whole getcol does not ask for nrows)
    monkeypatch.setattr(
        rr, "read_scalar_column", lambda table, col: read(table, col)[: NROWS // 2]
    )
    with rr.activate_shared_columns(rr.SharedMainColumns(tb)) as shared:
        with pytest.raises(IndexError, match="out of range"):
            part.getcol("SCALAR_INT")
        assert shared.column("SCALAR_INT").size == NROWS // 2


def test_shared_columns_conditions(rows_tb, monkeypatch):
    """
    The scalar columns of MAIN are shared by two partitions or more of half
    of its rows or more, in a table of at most SHARED_COLUMNS_MAX_ROWS rows.
    """
    tb, _ = rows_tb
    shared = rr.shared_columns(tb, 2, NROWS // 2)
    assert isinstance(shared, rr.SharedMainColumns) and shared.table is tb
    assert rr.shared_columns(tb, 1, NROWS) is None
    assert rr.shared_columns(tb, 3, NROWS // 2 - 1) is None
    monkeypatch.setattr(rr, "SHARED_COLUMNS_MAX_ROWS", NROWS - 1)
    assert rr.shared_columns(tb, 2, NROWS) is None


@pytest.mark.parametrize("time_ordered", [True, False])
@pytest.mark.parametrize("time_chunks", [(1,) * 9, (4, 4, 1), (9,)])
def test_time_chunk_rows_matches_per_chunk_selection(time_ordered, time_chunks):
    rng = np.random.default_rng(7)
    nt, nb = 9, 5
    cells = np.flatnonzero(rng.random(nt * nb) < 0.7)
    if not time_ordered:  # baseline-major rows
        cells = cells[np.lexsort((cells // nb, cells % nb))]
    rows = np.sort(rng.choice(1000, cells.size, replace=False))
    tidxs, bidxs = cells // nb, cells % nb
    chunk_rows = rr.TimeChunkRows(rows, tidxs, bidxs, time_chunks, nb)
    assert chunk_rows.n_chunks == len(time_chunks)
    assert (chunk_rows.order is None) == (time_ordered or len(time_chunks) == 1)
    # the per-chunk arrays the time reader used to build for every column
    bounds = np.cumsum((0,) + time_chunks)
    chunk_of_row = np.searchsorted(bounds, tidxs, side="right") - 1
    for k in range(len(time_chunks)):
        idx = np.flatnonzero(chunk_of_row == k)
        rows_k, gidx_k = chunk_rows.chunk(k)
        np.testing.assert_array_equal(rows_k, rows[idx])
        np.testing.assert_array_equal(
            gidx_k, (tidxs[idx] - bounds[k]) * nb + bidxs[idx]
        )
        assert np.all(np.diff(rows_k) > 0)
    with pytest.raises(ValueError):
        rr.TimeChunkRows(rows, tidxs[:-1], bidxs, time_chunks, nb)


@pytest.mark.parametrize("time_ordered", [True, False])
@pytest.mark.parametrize("time_chunks", [(1,) * 9, (4, 4, 1), (9,)])
@pytest.mark.parametrize("contiguous", [True, False])
def test_time_chunk_rows_n_runs(time_ordered, time_chunks, contiguous):
    """n_runs is the sum of the row runs of every chunk's (ascending) rows."""
    rng = np.random.default_rng(3)
    nt, nb = 9, 5
    cells = np.flatnonzero(rng.random(nt * nb) < 0.7)
    if not time_ordered:  # baseline-major rows
        cells = cells[np.lexsort((cells // nb, cells % nb))]
    if contiguous:
        rows = np.arange(cells.size) + 17
    else:
        rows = np.sort(rng.choice(1000, cells.size, replace=False))
    chunk_rows = rr.TimeChunkRows(rows, cells // nb, cells % nb, time_chunks, nb)
    expected = 0
    for k in range(len(time_chunks)):
        rows_k, _ = chunk_rows.chunk(k)
        if rows_k.size:
            expected += int(np.count_nonzero(np.diff(rows_k) != 1)) + 1
    assert chunk_rows.n_runs() == expected
    empty = np.empty(0, dtype=np.int64)
    assert rr.TimeChunkRows(empty, empty, empty, time_chunks, nb).n_runs() == 0


def test_is_plain_table(rows_table, tmp_path):
    """A table opened from its path is plain; a selection (query, TaQL) is
    not, also one stored as a reference table."""
    path, _ = rows_table
    ref = str(tmp_path / "ref.tab")
    with tables.table(path, ack=False) as tb:
        assert rr.is_plain_table(tb)
        for name in ("", ref):
            with tb.query("SCALAR_INT > 0", name=name) as sel:
                assert not rr.is_plain_table(sel), name
        with tables.taql("select from $tb where SCALAR_INT > 0") as sel:
            assert not rr.is_plain_table(sel)
    with tables.table(ref, ack=False) as tb:
        assert not rr.is_plain_table(tb)


# --- in-place reads ----------------------------------------------------------------


def test_has_in_place_reads(rows_tb):
    tb, _ = rows_tb
    # python-casacore reads in place, the arcae shim does not
    in_place = BACKEND != "arcae"
    assert rr.has_in_place_reads(tb) == rr.has_in_place_reads(tables.table) == in_place
    assert rr.backend_has_in_place_reads() == in_place
    # both read a channel / polarization range alone; casatools does not (its
    # getcolslice takes Fortran-order corners)
    assert rr.has_sliced_reads(tb) and rr.has_sliced_reads(tables.table)
    assert not rr.has_sliced_reads(type("Casatools", (), {"getcolslice": None}))


def test_read_row_range(rows_tb):
    tb, ref = rows_tb
    out = sentinel_buffer((NROWS,), np.int32)
    stats = rr.read_row_range(tb, "SCALAR_INT", 0, NROWS, out, max_elems=64)
    np.testing.assert_array_equal(out, ref["SCALAR_INT"])
    # bounded calls, never the whole column
    assert stats["calls"] == 4
    out = sentinel_buffer((5, NCHAN, NPOL), np.complex64)
    rr.read_row_range(tb, "TSM_DATA", 30, 5, out)
    np.testing.assert_array_equal(out, ref["TSM_DATA"][30:35])
    with pytest.raises(IndexError):
        rr.read_row_range(tb, "SCALAR_INT", 190, 20, np.zeros(20, np.int32))
    with pytest.raises(ValueError, match="rows along its first axis"):
        rr.read_row_range(tb, "SCALAR_INT", 0, 20, np.zeros(10, np.int32))
    assert rr.read_row_range(tb, "SCALAR_INT", 0, 0, np.zeros(0, np.int32)) == {}


def test_read_rows_other_cell_shape_raises(rows_tb):
    """A buffer of another cell shape than the cells' raises RuntimeError
    (getcolnp checks the shape)."""
    tb, _ = rows_tb
    for cell_shape in ((NCHAN, 1), (NPOL, NCHAN), (NCHAN * NPOL,)):
        out = np.zeros((5,) + cell_shape, np.complex64)
        with pytest.raises(RuntimeError):
            rr.read_rows(tb, "TSM_DATA", np.arange(5), out)


@needs_in_place_reads
def test_read_rows_one_row_table(tmp_path):
    """The cell of a one-row table is read through a selectrows reference
    table of the row (a getcolnp of its row would be casacore's whole-column
    read), also a channel / polarization range of it and string cells."""
    path = str(tmp_path / "one_row.tab")
    desc = tables.maketabdesc(
        [
            tables.makearrcoldesc("DATA", 0j, shape=[NCHAN, NPOL], valuetype="complex"),
            tables.makescacoldesc("NAME", "none"),
            tables.makescacoldesc("SCALAR_INT", 0),
        ]
    )
    cell = (np.arange(NCHAN * NPOL) + 1j).reshape(NCHAN, NPOL).astype(np.complex64)
    with tables.table(path, desc, nrow=1, readonly=False, ack=False) as tb:
        tb.putcell("DATA", 0, cell)
        tb.putcell("NAME", 0, "only")
        tb.putcell("SCALAR_INT", 0, 7)
    with tables.table(path, ack=False) as tb:
        out = np.zeros((1, NCHAN, NPOL), np.complex64)
        stats = rr.read_rows(tb, "DATA", np.array([0]), out)
        np.testing.assert_array_equal(out[0], cell)
        assert stats == {"calls": 1, "selectrows_calls": 1}
        out = np.zeros((1, 2, 1), np.complex64)
        rr.read_rows(tb, "DATA", [0], out, chan=slice(1, 3), pol=slice(1, 2))
        np.testing.assert_array_equal(out[0], cell[1:3, 1:2])
        assert list(rr.read_column_rows(tb, "NAME", np.array([0]))) == ["only"]
        values = rr.read_column_rows(tb, "SCALAR_INT", np.array([0]))
        assert values.dtype == np.int32 and values.tolist() == [7]
