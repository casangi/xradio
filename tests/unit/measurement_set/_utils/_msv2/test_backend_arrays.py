"""Tests of the lazy arrays of the MSv2 xarray backend (backend_arrays.py)."""

import builtins
import collections
import contextlib
import copy
import dataclasses
import os
import pickle
import shutil
import subprocess
import sys
import threading
import time
import uuid

import cloudpickle
import dask
import numpy as np
import pytest
import xarray as xr

from xradio._utils._casacore.backend import BACKEND, tables
from xradio.measurement_set._utils._msv2 import backend_arrays, conversion, stream_write
from xradio.measurement_set._utils._msv2._tables.read_rows import ColumnStorage
from xradio.measurement_set._utils._msv2.backend_arrays import (
    INDEX_MEMO,
    ColumnTiling,
    MSv2BackendArray,
    MSv2MainColumnArray,
    OnesArray,
    PartitionIndex,
    _IndexEntry,
    _IndexMemo,
    apply_outer_post,
    index_token,
    normalize_outer_key,
    repeat_channels,
)
from xradio.measurement_set._utils._msv2.backend_errors import (
    MSv2ChangedError,
    MSv2ReadError,
)
from xradio.measurement_set._utils._msv2.partition_queries import (
    create_partitions_with_main_rows,
)

tile_cache_bounds = pytest.mark.skipif(
    BACKEND == "arcae",
    reason="the tile cache bounds need python-casacore (arcae bounds its own)",
)

# --- the base class (cases adapted from the ASDM backend's tests) ------------

DIMS = ("time", "baseline_id", "frequency", "polarization")
SHAPE = (7, 6, 8, 2)


def reference_values(shape=SHAPE, dtype=np.float64) -> np.ndarray:
    """Values that encode their position (every element distinct)."""
    values = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
    if np.dtype(dtype).kind == "c":
        values = values + 1j * (values + 0.5)
    return values.astype(dtype)


def check_normalised_key(key, shape):
    """One slice(start, stop, 1) per dim, Python ints, 0 <= start < stop <= len."""
    assert isinstance(key, tuple)
    assert len(key) == len(shape)
    for dim_key, dim_len in zip(key, shape, strict=True):
        assert isinstance(dim_key, slice)
        assert type(dim_key.start) is int and type(dim_key.stop) is int
        assert dim_key.step == 1
        assert 0 <= dim_key.start < dim_key.stop <= dim_len


class FakeArray(MSv2BackendArray):
    """Backend array whose loader returns blocks of a reference array, recording
    the keys it receives."""

    def __init__(self, values: np.ndarray, dtype=None, loader_dtype=None):
        super().__init__(values.shape, values.dtype if dtype is None else dtype)
        self.values = values if loader_dtype is None else values.astype(loader_dtype)
        self.keys = []

    def _raw_indexing_method(self, key):
        check_normalised_key(key, self.shape)
        self.keys.append(key)
        return self.values[key].copy()


def lazy_variable(backend_array, dims=DIMS) -> xr.Variable:
    return xr.Variable(dims, xr.core.indexing.LazilyIndexedArray(backend_array))


LAZY_KEYS = {
    "int_time": {"time": 4},
    "int_negative": {"baseline_id": -1},
    "time_step2": {"time": slice(None, None, 2)},
    "time_step3_from1": {"time": slice(1, None, 3)},
    "time_reversed": {"time": slice(None, None, -1)},
    "time_neg_step": {"time": slice(6, 1, -3)},
    "neg_step_to_start": {"frequency": slice(7, None, -3)},
    "empty": {"time": slice(4, 4)},
    "empty_reversed": {"frequency": slice(2, 5, -1)},
    "list": {"time": [6, 0, 3]},
    "bl_step": {"baseline_id": slice(1, None, 3)},
    "freq_int_first": {"frequency": 0},
    "freq_int_last": {"frequency": 7},
    "pol_int": {"polarization": 1},
    "ints_all": {"time": 3, "baseline_id": 2, "frequency": 5, "polarization": 0},
    "mixed": {
        "time": slice(1, 7, 2),
        "baseline_id": slice(3, 6),
        "frequency": slice(2, 7, 2),
        "polarization": -1,
    },
    "list_repeated": {"time": [3, 3, 0]},
    "lists_outer": {"time": [5, 1], "frequency": [2, 7, 2], "polarization": [1]},
}


def outer_numpy(values, dims, isel):
    """numpy indexing of ``values`` with ``isel`` (lists as xarray's outer
    indexing: every dimension on its own)."""
    for axis in reversed(range(len(dims))):
        key = isel.get(dims[axis], slice(None))
        values = np.take(values, np.arange(values.shape[axis])[key], axis=axis)
    return values


@pytest.mark.parametrize(
    "key, shape, expected_selections, expected_post, result_shape",
    [
        (
            (slice(None), 3, slice(2, 5), -1),
            SHAPE,
            ([0, 1, 2, 3, 4, 5, 6], [3], [2, 3, 4], [1]),
            [slice(None), 0, slice(None), 0],
            (7, 3),
        ),
        (
            (slice(None, None, 2), slice(6, 1, -3)),
            (7, 8),
            ([0, 2, 4, 6], [3, 6]),
            [slice(None), slice(None, None, -1)],
            (4, 2),
        ),
        (
            (slice(3, 3),),
            (7, 8),
            ([], [0, 1, 2, 3, 4, 5, 6, 7]),
            [slice(None), slice(None)],
            (0, 8),
        ),
        (
            (np.int64(2), slice(None, None, -1)),
            (7, 8),
            ([2], [0, 1, 2, 3, 4, 5, 6, 7]),
            [0, slice(None, None, -1)],
            (8,),
        ),
        (
            (np.array([6, 0, 3, 0]), [-1, 2]),
            (7, 8),
            ([0, 3, 6], [2, 7]),
            [[2, 0, 1, 0], [1, 0]],
            (4, 2),
        ),
        (
            (np.array([1, 4, 5]),),
            (7, 8),
            ([1, 4, 5], [0, 1, 2, 3, 4, 5, 6, 7]),
            [slice(None), slice(None)],
            (3, 8),
        ),
    ],
)
def test_normalize_outer_key(
    key, shape, expected_selections, expected_post, result_shape
):
    selections, post, got_shape = normalize_outer_key(key, shape)
    assert [s.tolist() for s in selections] == list(expected_selections)
    assert all(s.dtype == np.int64 for s in selections)
    assert [p.tolist() if isinstance(p, np.ndarray) else p for p in post] == (
        expected_post
    )
    assert got_shape == result_shape
    reference = reference_values(shape)
    if 0 not in result_shape:
        read = reference[np.ix_(*selections)]
        expected = reference
        full_key = tuple(key) + (slice(None),) * (len(shape) - len(key))
        for axis in reversed(range(len(shape))):  # outer, from the last axis
            expected = np.take(expected, np.arange(shape[axis])[full_key[axis]], axis)
        np.testing.assert_array_equal(apply_outer_post(read, post), expected)


def test_normalize_outer_key_slices_of_step_one_are_views(monkeypatch):
    """The indices of a slice of step 1 or -1 are a read-only view of
    INDICES; of other steps, or beyond INDICES, a new array."""
    key = (slice(1, 5), slice(6, 1, -1), slice(0, 7, 2))
    selections, post, _ = normalize_outer_key(key, (7, 8, 7))
    assert [s.tolist() for s in selections] == [
        [1, 2, 3, 4],
        [2, 3, 4, 5, 6],
        [0, 2, 4, 6],
    ]
    assert post == [slice(None), slice(None, None, -1), slice(None)]
    views = [np.shares_memory(s, backend_arrays.INDICES) for s in selections]
    assert views == [True, True, False]
    assert not selections[0].flags.writeable and not selections[1].flags.writeable
    monkeypatch.setattr(backend_arrays, "INDICES", backend_arrays.INDICES[:4])
    (selected,), _, _ = normalize_outer_key((slice(1, 5),), (7,))
    assert selected.tolist() == [1, 2, 3, 4] and selected.dtype == np.int64
    assert not np.shares_memory(selected, backend_arrays.INDICES)


@pytest.mark.parametrize(
    "key, error",
    [
        ((7,), IndexError),
        ((-8,), IndexError),
        ((0, 0, 0), IndexError),
        ((np.array([0, 7]),), IndexError),
        ((np.array([0.5]),), TypeError),
        ((np.array([[0, 1]]),), TypeError),
        ((None,), TypeError),
    ],
)
def test_normalize_outer_key_errors(key, error):
    with pytest.raises(error):
        normalize_outer_key(key, (7, 8))


def test_MSv2BackendArray_base():
    backend_array = MSv2BackendArray((2, 3), np.float32)
    assert backend_array.shape == (2, 3)
    assert backend_array.dtype == np.dtype("float32")
    with pytest.raises(NotImplementedError):
        backend_array._raw_indexing_method((slice(0, 1, 1), slice(0, 2, 1)))
    with pytest.raises(NotImplementedError):
        lazy_variable(backend_array, ("a", "b")).values  # noqa: B018
    with pytest.raises(TypeError):
        MSv2BackendArray(None, np.float32)
    with pytest.raises(ValueError, match="negative"):
        MSv2BackendArray((2, -1), np.float32)


@pytest.mark.parametrize("key_name", list(LAZY_KEYS))
@pytest.mark.parametrize("dtype", [np.float64, np.complex64, bool])
def test_lazy_indexing_matches_numpy(key_name, dtype):
    """Every xarray selection (ints, steps, negative steps, empty, lists, mixed)
    gives the values, shape and dtype of numpy indexing of the full array, and
    the loader only receives normalised step-1 slices."""
    reference = reference_values(dtype=dtype)
    fake = FakeArray(reference)
    isel = LAZY_KEYS[key_name]
    expected = outer_numpy(reference, DIMS, isel)
    result = lazy_variable(fake).isel(isel)
    assert result.shape == expected.shape
    values = result.values
    assert values.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(values, expected)
    if 0 in expected.shape:
        assert fake.keys == []
    else:
        assert len(fake.keys) == 1


def test_outer_keys_are_applied_without_xarray_decomposition(monkeypatch):
    """Basic and outer indexers of integers and slices of positive step are
    applied by _getitem_outer alone, without xarray's decomposition
    (explicit_indexing_adapter); other indexers are decomposed by xarray,
    which applies a negative step to the values read as a view. The values
    are numpy's."""
    reference = reference_values()
    fake = FakeArray(reference)
    adapted = []
    adapter = xr.core.indexing.explicit_indexing_adapter
    indexing = xr.core.indexing

    def spy(key, *args):
        adapted.append(type(key))
        return adapter(key, *args)

    monkeypatch.setattr(indexing, "explicit_indexing_adapter", spy)
    basic = indexing.BasicIndexer((2, slice(1, 6, 2), slice(None), 1))
    np.testing.assert_array_equal(fake[basic], reference[2, 1:6:2, :, 1])
    outer = indexing.OuterIndexer((slice(4, None), slice(1, 3), 5, slice(None)))
    np.testing.assert_array_equal(fake[outer], reference[4:, 1:3, 5])
    assert adapted == []
    basic = indexing.BasicIndexer((2, slice(5, 0, -2), slice(None), slice(None)))
    values = fake[basic]
    np.testing.assert_array_equal(values, reference[2, 5:0:-2])
    assert values.strides[0] < 0  # (a view: no copy of the values read)
    outer = indexing.OuterIndexer(
        (np.array([4, 1, 4]), slice(1, 3), slice(None), slice(None))
    )
    np.testing.assert_array_equal(fake[outer], reference[[4, 1, 4]][:, 1:3])
    vectorized = indexing.VectorizedIndexer(
        (np.array([4, 1]), np.array([0, 5]), slice(None), slice(None))
    )
    np.testing.assert_array_equal(fake[vectorized], reference[[4, 1], [0, 5]])
    assert adapted == [
        indexing.BasicIndexer,
        indexing.OuterIndexer,
        indexing.VectorizedIndexer,
    ]


def test_lazy_indexing_loads_only_the_bounding_block():
    fake = FakeArray(reference_values())
    values = (
        lazy_variable(fake)
        .isel(time=5, baseline_id=slice(4, 0, -2), frequency=[6, 3])
        .values
    )
    np.testing.assert_array_equal(values, fake.values[5, 4:0:-2][:, [6, 3]])
    assert fake.keys == [
        (slice(5, 6, 1), slice(2, 5, 1), slice(3, 7, 1), slice(0, 2, 1))
    ]


@pytest.mark.parametrize(
    "chunks",
    [
        {"time": 3},
        {"baseline_id": 4},
        {"frequency": 3},
        {"polarization": 1},
        {"time": 2, "baseline_id": 5, "frequency": 3},
    ],
)
def test_dask_chunks_match_numpy(chunks):
    reference = reference_values(dtype=np.complex64)
    fake = FakeArray(reference)
    chunked = lazy_variable(fake).chunk(chunks)
    np.testing.assert_array_equal(chunked.values, reference)
    np.testing.assert_array_equal(
        chunked[2, 1:5, ::-3, 0].values, reference[2, 1:5, ::-3, 0]
    )


def test_cast_to_declared_dtype_and_writeable():
    """The result always has the declared dtype and is a writeable array,
    even when the loader returns a read-only view."""
    reference = reference_values(dtype=np.float32)
    fake = FakeArray(reference, dtype=np.complex64)
    values = lazy_variable(fake).isel(time=slice(0, 3)).values
    assert values.dtype == np.complex64
    np.testing.assert_array_equal(values.real, reference[0:3])
    np.testing.assert_array_equal(values.imag, 0.0)

    class ReadOnlyFake(FakeArray):
        def _raw_indexing_method(self, key):
            block = super()._raw_indexing_method(key)
            return np.broadcast_to(block, block.shape)

    values = lazy_variable(ReadOnlyFake(reference)).values
    assert values.flags.writeable
    values[0, 0, 0, 0] = -1.0


def test_complex_values_for_real_dtype_are_rejected():
    fake = FakeArray(reference_values(dtype=np.complex64), dtype=np.float32)
    with pytest.raises(TypeError, match="complex"):
        lazy_variable(fake).values  # noqa: B018


def test_loader_with_wrong_shape_is_an_error():
    class WrongShape(FakeArray):
        def _raw_indexing_method(self, key):
            return super()._raw_indexing_method(key)[:, :1]

    with pytest.raises(RuntimeError, match="expected"):
        lazy_variable(WrongShape(reference_values())).isel(time=0).values  # noqa: B018


def test_loader_exceptions_propagate():
    class Failing(FakeArray):
        def _raw_indexing_method(self, key):
            raise NotImplementedError("not supported")

    with pytest.raises(NotImplementedError, match="not supported"):
        lazy_variable(Failing(reference_values())).isel(time=0).values  # noqa: B018


# --- PartitionIndex: rows of a block, memo -----------------------------------


def _synthetic_index(tidxs, bidxs, shape, rows=None, path="/no/such.ms"):
    """A PartitionIndex whose memo entry holds the given (time, baseline)
    indices (rows 10, 11, ... by default)."""
    tidxs, bidxs = np.asarray(tidxs), np.asarray(bidxs)
    if rows is None:
        rows = 10 + np.arange(tidxs.size)
    starts, lengths = backend_arrays.rows_to_runs(np.asarray(rows))
    index = PartitionIndex(path, starts, lengths, 10**6, shape, "token")
    INDEX_MEMO.put(index.memo_key(), _IndexEntry(rows, tidxs, bidxs, shape[0]))
    return index, np.asarray(rows)


def _brute_force_select(rows, tidxs, bidxs, t0, t1, b0, b1):
    keep = (tidxs >= t0) & (tidxs < t1) & (bidxs >= b0) & (bidxs < b1)
    return rows[keep], (tidxs[keep] - t0) * (b1 - b0) + (bidxs[keep] - b0)


SELECT_LAYOUTS = {
    "time_ordered": lambda nt, nb: (
        np.repeat(np.arange(nt), nb),
        np.tile(np.arange(nb), nt),
    ),
    "reversed": lambda nt, nb: (
        np.repeat(np.arange(nt)[::-1], nb),
        np.tile(np.arange(nb), nt),
    ),
    "baseline_major": lambda nt, nb: (
        np.tile(np.arange(nt), nb),
        np.repeat(np.arange(nb), nt),
    ),
    "interleaved": lambda nt, nb: (
        np.repeat(np.arange(nt), nb).reshape(nt // 2, 2, nb).transpose(1, 0, 2).ravel(),
        np.tile(np.arange(nb), nt),
    ),
    "sparse": lambda nt, nb: (
        np.repeat(np.arange(nt), nb)[::3],
        np.tile(np.arange(nb), nt)[::3],
    ),
    "empty": lambda nt, nb: (np.empty(0, np.int64), np.empty(0, np.int64)),
}


@pytest.mark.parametrize("layout", list(SELECT_LAYOUTS))
@pytest.mark.parametrize(
    "window", [(0, 8, 0, 5), (2, 5, 0, 5), (0, 8, 1, 3), (3, 4, 4, 5), (7, 8, 0, 1)]
)
def test_partition_index_select_matches_brute_force(layout, window):
    nt, nb = 8, 5
    tidxs, bidxs = SELECT_LAYOUTS[layout](nt, nb)
    index, rows = _synthetic_index(tidxs, bidxs, (nt, nb))
    try:
        got_rows, got_cells = index.select(*window)
        exp_rows, exp_cells = _brute_force_select(rows, tidxs, bidxs, *window)
        assert np.all(np.diff(got_rows) > 0)  # one ascending pass
        np.testing.assert_array_equal(got_rows, exp_rows)
        np.testing.assert_array_equal(got_cells, exp_cells)
    finally:
        backend_arrays.clear_index_memo()


@pytest.mark.parametrize("layout", list(SELECT_LAYOUTS))
@pytest.mark.parametrize(
    "times, baselines",
    [([0, 3, 7], [0, 1, 2, 3, 4]), ([1, 2, 6], [4, 0]), ([5], [1, 3]), ([2, 4], [2])],
)
def test_partition_index_select_outer_matches_brute_force(layout, times, baselines):
    nt, nb = 8, 5
    tidxs, bidxs = SELECT_LAYOUTS[layout](nt, nb)
    index, rows = _synthetic_index(tidxs, bidxs, (nt, nb))
    times, baselines = np.asarray(times), np.sort(np.asarray(baselines))
    try:
        got_rows, got_cells, positions = index.select_outer(times, baselines)
        keep = np.isin(tidxs, times) & np.isin(bidxs, baselines)
        exp_cells = np.searchsorted(times, tidxs[keep]) * baselines.size + (
            np.searchsorted(baselines, bidxs[keep])
        )
        assert np.all(np.diff(got_rows) > 0)  # one ascending pass
        np.testing.assert_array_equal(got_rows, rows[keep])
        np.testing.assert_array_equal(got_cells, exp_cells)
        np.testing.assert_array_equal(rows[positions], got_rows)
    finally:
        backend_arrays.clear_index_memo()


def test_index_memo_lru_by_bytes():
    memo = _IndexMemo(max_bytes=1)
    entries = [
        _IndexEntry(np.arange(10), np.arange(10), np.zeros(10), 10) for _ in "ab"
    ]
    memo.put("a", entries[0])
    assert len(memo) == 1 and "a" in memo  # the most recent entry is always kept
    memo.put("b", entries[1])
    assert len(memo) == 1 and "b" in memo and "a" not in memo
    assert memo.stats["evictions"] == 1
    memo = _IndexMemo(max_bytes=entries[0].nbytes * 2)
    memo.put("a", entries[0])
    memo.put("b", entries[1])
    assert memo.get("a") is entries[0]  # now the most recent
    memo.put("c", _IndexEntry(np.arange(10), np.arange(10), np.zeros(10), 10))
    assert "a" in memo and "b" not in memo and "c" in memo
    assert memo.nbytes == 2 * entries[0].nbytes
    memo.clear()
    assert len(memo) == 0 and memo.nbytes == 0


def _exit_code(pid):
    """The exit code of a fork child (killed if it runs for 60 s: deadlocked)."""
    deadline = time.monotonic() + 60
    while not (done := os.waitpid(pid, os.WNOHANG))[0]:
        if time.monotonic() > deadline:
            os.kill(pid, 9)
            done = os.waitpid(pid, 0)
            break
        time.sleep(0.05)
    return os.waitstatus_to_exitcode(done[1])


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded")
def test_index_memo_is_reset_in_a_fork_child():
    """A fork child starts with an empty memo and a lock it can take, also
    when another thread of the parent held the memo lock at the fork."""
    index, _ = _synthetic_index([0, 1], [0, 0], (2, 1))
    try:
        assert len(INDEX_MEMO) >= 1
        with INDEX_MEMO._lock:
            pid = os.fork()
            if pid == 0:  # child
                ok = len(INDEX_MEMO) == 0 and INDEX_MEMO._lock.acquire(timeout=5)
                os._exit(0 if ok else 1)
        assert _exit_code(pid) == 0
        assert index.memo_key() in INDEX_MEMO  # the parent keeps its memo
    finally:
        backend_arrays.clear_index_memo()


# --- MSv2MainColumnArray on generated MSs -------------------------------------


@contextlib.contextmanager
def built_partition(msname, idx=0, scheme=(), **kw):
    """build_partition (MAIN columns deferred) of partition ``idx``."""
    partitions, runs = create_partitions_with_main_rows(msname, list(scheme))
    with conversion.build_partition(
        msname,
        partitions[idx],
        main_row_runs=runs[idx],
        defer_main_columns=True,
        **kw,
    ) as built:
        yield built


def lazy_and_reference(msname, idx=0, scheme=(), **kw):
    """
    The lazy data variables of a partition (MSv2MainColumnArray / OnesArray,
    with the channels of a decreasing SPW in reverse order, as the converter
    writes them) and the values the converter reads for them
    (read_deferred_variables), by name. The arrays know the channel tiling of
    their columns, as when the MS is opened.
    """
    with built_partition(msname, idx, scheme, **kw) as built:
        index = PartitionIndex.seed(os.path.abspath(msname), built, uuid.uuid4().hex)
        xds = built.ms_xdt.to_dataset(inherit=False)
        lazy = {}
        for name, spec in built.deferred.items():
            if name not in xds.data_vars:
                continue
            var = xds.variables[name]
            if spec.col is None:
                array = OnesArray(var.shape)
            else:
                array = MSv2MainColumnArray.from_spec(
                    index,
                    spec,
                    var.shape,
                    var.dtype,
                    node="node",
                    storage=built.main_rows.column_storage(spec.col),
                    reverse_channels=built.reverse_frequency
                    and "frequency" in var.dims
                    and not spec.frequency_constant,
                )
            lazy[name] = lazy_variable(array, var.dims)
        reference = xds.copy()
        stream_write.read_deferred_variables(
            reference,
            built.deferred,
            built.main_rows,
            built.tidxs,
            built.bidxs,
            built.reverse_frequency,
        )
    return lazy, {name: reference[name].variable for name in lazy}, index


def assert_same_values(got: np.ndarray, expected: np.ndarray, where=""):
    assert got.dtype == expected.dtype, where
    assert got.shape == expected.shape, where
    assert got.tobytes() == expected.tobytes(), where


def _selections(variable):
    nt = variable.sizes["time"]
    bdim = variable.dims[1]
    nb = variable.sizes[bdim]
    sels = [
        {},
        {"time": slice(1, None, 3)},
        {"time": nt // 2},
        {"time": slice(nt - 1, None, -2)},
        {bdim: [nb - 1, 0, nb // 2]},
        {"time": slice(2, 7), bdim: slice(1, None, 2)},
    ]
    if "frequency" in variable.dims:
        sels += [{"frequency": slice(1, None)}, {"frequency": 3, "time": [4, 1]}]
    return sels


# (partition index: DDIs 2 and 3 have the decreasing frequencies of SPW 1)
VALUE_CASES = [
    ("dense", 0),
    ("dense", 2),
    ("sparse_dup", 3),
    ("baseline_major", 1),
    ("time_descending", 2),
    ("shuffled", 0),
    (
        "wsp_partial",
        3,
    ),  # WEIGHT_CORRECTED from the WEIGHT column (tiled along frequency)
    ("no_weight", 0),  # WEIGHT=1
    ("rich", 5),  # WEIGHT_SPECTRUM, MODEL_DATA (StandardStMan), TSM data
]


@pytest.mark.parametrize("variant, idx", VALUE_CASES)
def test_values_equal_the_converter_reads(backend_ms, variant, idx):
    """
    Every lazy data variable (whole, and for steps, reversed steps, scalars,
    baseline lists, frequency slices on reversed SPWs) equals the values the
    converter reads into its MSv4, bit for bit, also through dask chunks.
    """
    msname = backend_ms(variant)
    lazy, reference, _ = lazy_and_reference(msname, idx)
    expected_names = {"VISIBILITY", "FLAG", "WEIGHT", "UVW", "TIME_CENTROID"}
    assert expected_names <= set(lazy)
    for name, variable in lazy.items():
        ref = reference[name]
        for sel in _selections(variable):
            assert_same_values(
                variable.isel(sel).values, ref.isel(sel).values, f"{name} {sel}"
            )
        chunked = variable.chunk({"time": 4})
        with dask.config.set(scheduler="threads"):
            assert_same_values(chunked.values, ref.values, f"{name} chunked")
    if variant == "sparse_dup":  # padded cells: NaN and FLAG=False
        flag, vis = reference["FLAG"].values, reference["VISIBILITY"].values
        assert np.isnan(vis).any() and not flag[np.isnan(vis)].any()
    if variant == "no_weight":
        assert isinstance(lazy["WEIGHT"]._data.array, OnesArray) and np.all(
            lazy["WEIGHT"].values == 1
        )
    if variant == "wsp_partial":
        assert lazy["WEIGHT_CORRECTED"]._data.array.col == "WEIGHT"


@pytest.mark.parametrize("scheduler", ["threads", "synchronous"])
@pytest.mark.parametrize(
    "chunks",
    [{"frequency": 3, "polarization": 1}, {"frequency": 5, "time": 7}],
)
def test_repeated_weights_read_once_per_block(ms_copy, monkeypatch, chunks, scheduler):
    """
    A weight repeated along frequency (WEIGHT from SIGMA, WEIGHT_CORRECTED
    from WEIGHT) gives the values the converter reads, bit for bit, in dask
    chunks of channels and polarizations: its cells are read and converted
    for one channel, with arcae once per block of times for all its chunks
    (SHARED_BANDS, none left once all are taken; the converted cells hold
    only their own bytes, which the store counts), else once per chunk. A
    read returns a writable array of the selected channels.
    """
    msname = ms_copy("dense")
    rng = np.random.default_rng(0)
    _update_main(
        msname, "SIGMA", lambda v: (rng.random(v.shape) + 0.05).astype(v.dtype)
    )
    lazy, reference, _ = lazy_and_reference(msname, 2)
    assert (reference["WEIGHT"].values != 1).any()  # (1 / SIGMA**2)
    reads, published = [], []
    read_grid = backend_arrays.read_grid
    publish = backend_arrays._SharedBands.publish

    def spy(table, col, plan, shape, *args, transform, **kwargs):
        def converted(grid):
            values = transform(grid)
            reads.append((col, shape[2:], values.shape[2:]))
            return values

        return read_grid(table, col, plan, shape, *args, transform=converted, **kwargs)

    def spy_publish(self, key, band, values):
        published.append(values)
        return publish(self, key, band, values)

    monkeypatch.setattr(backend_arrays, "read_grid", spy)
    monkeypatch.setattr(backend_arrays._SharedBands, "publish", spy_publish)
    for name, col in (("WEIGHT", "SIGMA"), ("WEIGHT_CORRECTED", "WEIGHT")):
        reads.clear()
        array = lazy[name]._data.array
        assert array.repeated and array.col == col
        chunked = lazy[name].chunk(chunks)
        with dask.config.set(scheduler=scheduler, num_workers=4):
            got = chunked.values
        assert_same_values(got, reference[name].values, f"{name} {chunks}")
        assert set(reads) == {(col, array.cell_shape, (1,) + array.cell_shape)}, name
        n_chunks = [len(c) for c in chunked.chunks]
        expected = n_chunks[0] if BACKEND == "arcae" else np.prod(n_chunks)
        assert len(reads) == expected, name
        assert len(backend_arrays.SHARED_BANDS) == 0, name
        assert not backend_arrays.SHARED_BANDS._left, name
    assert bool(published) == (BACKEND == "arcae")
    assert all(_holds_only_its_values(values) for values in published)
    key = xr.core.indexing.BasicIndexer(
        (slice(2, 5), slice(None), slice(3, 12), slice(1, 2))
    )
    for name in ("WEIGHT", "WEIGHT_CORRECTED"):
        values = lazy[name]._data.array[key]
        assert values.shape == (3, 10, 9, 1) and values.flags.writeable
        assert_same_values(values, reference[name].values[2:5, :, 3:12, 1:2], name)


def test_repeated_arrays_have_the_shape_of_their_cells(backend_ms):
    """A repeated array has the shape (time, baseline, frequency, pol) of
    its cells (pol) repeated along frequency."""
    lazy, _, _ = lazy_and_reference(backend_ms("dense"), 0)
    array = lazy["WEIGHT"]._data.array
    args = (array.index, array.col, array.name)
    for shape in (array.shape[:3] + (3,), array.shape[:3]):
        with pytest.raises(ValueError, match="repeated along frequency"):
            MSv2MainColumnArray(
                *args, shape, array.dtype, array.grid_dtype, (2,), repeated=True
            )


def test_repeated_weights_shared_only_with_a_bound_and_few_channels(
    backend_ms, monkeypatch
):
    """The cells of a repeated weight are not shared (SHARED_BANDS) by the
    reads of some of its channels or polarizations with the bound 0, nor in
    blocks of fewer rows than the array has channels (a band's flags of the
    values no read needed yet, one per channel and polarization, would
    outweigh its values): every read converts its own."""
    lazy, reference, _ = lazy_and_reference(backend_ms("dense"), 2)
    claims = []
    claim = backend_arrays._SharedBands.claim

    def spy(self, key, *args):
        claims.append(key)
        return claim(self, key, *args)

    monkeypatch.setattr(backend_arrays._SharedBands, "claim", spy)
    array = lazy["WEIGHT"]._data.array
    key = xr.core.indexing.BasicIndexer(
        (slice(2, 5), slice(None), slice(3, 12), slice(1, 2))
    )
    with monkeypatch.context() as patch:
        patch.setattr(backend_arrays.SHARED_BANDS, "max_bytes", 0)
        values = array[key]
    assert_same_values(values, reference["WEIGHT"].values[2:5, :, 3:12, 1:2], "WEIGHT")
    assert claims == []
    one = reference["WEIGHT"].values[:, :, :1]
    # (as many channels as rows in a block of one time and 10 baselines: shared)
    for n_chan, shared in ((10, BACKEND == "arcae"), (11, False)):
        claims.clear()
        wide = MSv2MainColumnArray(
            array.index,
            array.col,
            array.name,
            array.shape[:2] + (n_chan,) + array.shape[3:],
            array.dtype,
            array.grid_dtype,
            array.cell_shape,
            array.transform,
            repeated=True,
        )
        for t in range(3):
            key = xr.core.indexing.BasicIndexer(
                (slice(t, t + 1), slice(None), slice(0, 3), slice(None))
            )
            expected = np.repeat(one[t : t + 1], 3, axis=2)
            assert_same_values(wide[key], expected, f"WEIGHT {n_chan}")
        assert len(claims) == (3 if shared else 0), n_chan


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n_pol", [1, 2, 3, 4])
def test_repeat_channels(dtype, n_pol):
    """repeat_channels gives the values of np.repeat along the channels, bit
    for bit (NaN included), in a new writable C-contiguous array, for cells
    of any size (items of 4 to 32 bytes) and non-contiguous input."""
    one = reference_values((4, 3, 1, 2 * n_pol), dtype)[..., ::2]
    one[0, 1, 0, 0] = np.nan
    got = repeat_channels(one, 5)
    expected = np.repeat(one, 5, axis=2)
    assert got.dtype == dtype and got.shape == expected.shape
    assert got.flags.c_contiguous and got.flags.writeable
    assert got.tobytes() == expected.tobytes()


def test_reads_hold_bounded_time_sub_blocks(backend_ms, monkeypatch):
    """A block is read in time sub-blocks of whole cells of at most
    SUB_BLOCK_BYTES (at least one time), with the same values."""
    lazy, reference, _ = lazy_and_reference(backend_ms("shuffled"), 0)
    monkeypatch.setattr(backend_arrays, "SUB_BLOCK_BYTES", 3 * 10 * 16 * 2 * 8 * 2)
    shapes = []
    read_grid = backend_arrays.read_grid

    def spy(table, col, plan, shape, *args, **kwargs):
        shapes.append(shape)
        return read_grid(table, col, plan, shape, *args, **kwargs)

    monkeypatch.setattr(backend_arrays, "read_grid", spy)
    for name in ("VISIBILITY", "WEIGHT", "TIME_CENTROID"):
        shapes.clear()
        assert_same_values(lazy[name].values, reference[name].values, name)
        array = lazy[name]._data.array
        bound = max(1, backend_arrays.SUB_BLOCK_BYTES // (10 * array._cell_bytes()))
        assert len(shapes) == -(-30 // bound) and max(s[0] for s in shapes) <= bound
    shapes.clear()
    lazy["VISIBILITY"].isel(time=5).values  # noqa: B018
    assert [s[0] for s in shapes] == [1]


# (partition 3 of "narrow_tiles": SPW 1, 24 decreasing channels)
@pytest.mark.parametrize(
    "variant, idx", [("sparse_dup", 0), ("narrow_tiles", 0), ("narrow_tiles", 3)]
)
def test_sliced_reads_of_ranges_go_into_the_result(
    backend_ms, monkeypatch, variant, idx
):
    """Sliced reads (of tiled columns) of a range of channels and a range of
    polarizations read their time sub-blocks straight into the result (no
    take_from_block; the channels of a decreasing SPW in reverse order),
    cells without a row padded as by the converter; other selections, and
    reads of whole cells, take theirs from what was read."""
    lazy, reference, _ = lazy_and_reference(backend_ms(variant), idx)
    taken = []
    take_from_block = backend_arrays.take_from_block

    def spy(*args):
        taken.append(args[0].shape)
        return take_from_block(*args)

    monkeypatch.setattr(backend_arrays, "take_from_block", spy)
    monkeypatch.setattr(backend_arrays, "SUB_BLOCK_BYTES", 5000)
    for sel, direct in (
        ({"frequency": slice(2, 7), "polarization": slice(1, 2)}, True),
        ({"frequency": slice(3, 13, 4)}, False),
    ):
        for name in ("VISIBILITY", "FLAG"):
            taken.clear()
            assert_same_values(
                lazy[name].isel(sel).values,
                reference[name].isel(sel).values,
                f"{name} {sel}",
            )
            sliced = lazy[name]._data.array.tiling.channels and BACKEND != "casatools"
            assert (taken == []) == bool(direct and sliced), (name, sel)


def _c_contiguous(values: np.ndarray) -> bool:
    """C-contiguous, no axis (of more than one element) reversed."""
    return values.flags.c_contiguous and all(
        stride >= 0
        for stride, n in zip(values.strides, values.shape, strict=True)
        if n > 1
    )


# (partitions with the decreasing channels of SPW 1; variables constant along
# frequency: WEIGHT, WEIGHT_CORRECTED repeated from the WEIGHT column)
@pytest.mark.parametrize(
    "variant, idx, constant",
    [
        ("sparse_dup", 3, {"WEIGHT", "WEIGHT_CORRECTED"}),
        ("rich", 5, {"WEIGHT"}),
        ("narrow_tiles", 3, {"WEIGHT"}),
    ],
)
def test_decreasing_spws_are_read_in_increasing_frequency(
    backend_ms, variant, idx, constant
):
    """
    The channels of a decreasing SPW go into the result in increasing
    frequency as they are read (``reverse_channels``, not for variables
    constant along frequency): the values of whole cells (StandardStMan and
    tiled columns, padded and duplicated cells), of ranges of channels and
    polarizations (sliced reads), of steps, a list and one channel, and the
    blocks of dask chunks of channels and polarizations (shared bands), are
    C-contiguous arrays, not reversed views, with the converter's values.
    (xarray takes unsorted or repeated indices from what is read with
    numpy, whose result need not be C-contiguous.)
    """
    lazy, reference, _ = lazy_and_reference(backend_ms(variant), idx)
    for name, variable in lazy.items():
        along = "frequency" in variable.dims
        reverse = getattr(variable._data.array, "reverse_channels", False)
        assert reverse == (along and name not in constant), name
        sels = [{}, {"time": slice(2, 9)}]
        if along:
            sels += [
                {"frequency": slice(2, 9)},
                {"frequency": slice(2, 9), "polarization": slice(1, 2)},
                {"frequency": slice(3, 13, 4)},
                {"frequency": [1, 5, 9]},
                {"frequency": slice(4, 5)},
            ]
        for sel in sels:
            got = variable.isel(sel).values
            assert_same_values(got, reference[name].isel(sel).values, f"{name} {sel}")
            assert _c_contiguous(got), (name, sel)
        chunked = variable.chunk(
            {"frequency": 5, "polarization": 1} if along else {"time": 7}
        )
        with dask.config.set(scheduler="threads", num_workers=4):
            blocks = dask.compute(*chunked.data.to_delayed().ravel())
            assert_same_values(chunked.values, reference[name].values, name)
        assert all(map(_c_contiguous, blocks)), name


@pytest.mark.parametrize("variant", ["dense", "sparse_dup"])
def test_read_plans_are_kept_by_the_index(backend_ms, monkeypatch, variant):
    """The reads of the channel and polarization blocks of a (time, baseline)
    block, of every column, share one read plan, kept (read-only) by the
    index of the partition; other selections of times or baselines than
    ranges are planned per read; the plans are dropped when they would take
    more than READ_PLANS_MAX_FACTOR times the bytes of the index."""
    lazy, reference, _ = lazy_and_reference(backend_ms(variant), 0)
    planned = []
    make_row_grid_plan = backend_arrays.make_row_grid_plan

    def spy(*args, **kwargs):
        planned.append(args[2])
        return make_row_grid_plan(*args, **kwargs)

    monkeypatch.setattr(backend_arrays, "make_row_grid_plan", spy)
    selections = (
        {"frequency": slice(0, 4)},
        {"frequency": slice(4, 9), "polarization": slice(1, 2)},
        {},
    )
    for sel in selections:
        for name in ("VISIBILITY", "FLAG", "UVW"):
            own = {dim: k for dim, k in sel.items() if dim in lazy[name].dims}
            assert_same_values(
                lazy[name].isel(own).values, reference[name].isel(own).values, sel
            )
    entry = lazy["VISIBILITY"]._data.array.index.entry()
    assert len(planned) == 1 and len(entry.plans) == 1
    (plan,) = entry.plans.values()
    assert not plan.grid.rows.flags.writeable and not plan.positions.flags.writeable
    assert entry.plans_nbytes == plan.nbytes
    assert (plan.cells_without_rows is None) == plan.grid.grid_is_full
    sel = {"time": [0, 2]}
    assert_same_values(
        lazy["VISIBILITY"].isel(sel).values, reference["VISIBILITY"].isel(sel).values
    )
    assert len(planned) == 2 and len(entry.plans) == 1
    monkeypatch.setattr(backend_arrays, "READ_PLANS_MAX_FACTOR", 0)
    sel = {"time": slice(1, 3)}
    assert_same_values(
        lazy["VISIBILITY"].isel(sel).values, reference["VISIBILITY"].isel(sel).values
    )
    assert len(planned) == 3 and len(entry.plans) == 1


def test_memo_key_of_a_partition_index_is_made_once(backend_ms, monkeypatch):
    """The INDEX_MEMO key of a partition index is made at its first use and
    kept, not pickled: every process makes its own."""
    lazy, _, _ = lazy_and_reference(backend_ms("dense"), 0)
    index = lazy["VISIBILITY"]._data.array.index
    key = index.memo_key()
    monkeypatch.setattr(
        backend_arrays.os.path, "realpath", lambda path: pytest.fail(path)
    )
    assert index.memo_key() is key
    copied = pickle.loads(pickle.dumps(index))
    assert "_memo_key" not in index.__getstate__() and copied._memo_key is None
    monkeypatch.undo()
    assert copied.memo_key() == key


def test_main_kept_open_between_reads(ms_copy, monkeypatch):
    """With arcae, the reads of a tree share one MAIN handle (KEPT_MAIN, by
    the open token of the tree), which is never compared with the MS on
    disk: a flushed write of a data column leaves it open for the reads of
    the tree; the reads of another tree (another open token) read with a
    handle of their own, which reads the new values, and keep the first one
    (the most recently used of the other trees of the MS); a failed read
    closes its handle; at most max_tables are kept (the least recently used
    closed). Other backends open and close MAIN per read."""
    msname, other = ms_copy("dense"), ms_copy("dense", name="other.ms")
    lazy, reference, _ = lazy_and_reference(msname, 0)
    kept = backend_arrays.KEPT_MAIN
    opened = []
    open_kept_main = backend_arrays._open_kept_main

    def spy(path):
        opened.append(open_kept_main(path))
        return opened[-1]

    monkeypatch.setattr(backend_arrays, "_open_kept_main", spy)
    for sel in ({"frequency": slice(0, 4)}, {"frequency": slice(4, 9)}, {}):
        assert_same_values(
            lazy["VISIBILITY"].isel(sel).values,
            reference["VISIBILITY"].isel(sel).values,
            sel,
        )
    if BACKEND != "arcae":
        assert opened == [] and len(kept) == 0
        return
    assert len(opened) == 1 and len(kept) == 1
    with tables.table(msname, readonly=False, ack=False) as table:
        table.putcol("DATA", table.getcol("DATA") * 2)
    lazy["VISIBILITY"].values  # noqa: B018
    assert len(opened) == 1 and not opened[0]._closed
    lazy, reference, _ = lazy_and_reference(msname, 0)  # (a new open)
    doubled = reference["VISIBILITY"].values
    assert_same_values(lazy["VISIBILITY"].values, doubled)
    assert len(opened) == 2 and len(kept) == 2
    assert not opened[0]._closed and not opened[1]._closed

    def failing(*args, **kwargs):
        raise OSError("simulated read failure")

    with monkeypatch.context() as patch:
        patch.setattr(backend_arrays, "read_grid", failing)
        with pytest.raises(MSv2ReadError, match="simulated"):
            lazy["VISIBILITY"].values  # noqa: B018
    assert opened[1]._closed and len(kept) == 1
    assert_same_values(lazy["VISIBILITY"].values, doubled)
    assert len(opened) == 3 and len(kept) == 2
    monkeypatch.setattr(kept, "max_tables", 1)
    lazy_other, _, _ = lazy_and_reference(other, 0)
    lazy_other["VISIBILITY"].values  # noqa: B018
    assert len(opened) == 4 and len(kept) == 1
    assert opened[0]._closed and opened[2]._closed and not opened[3]._closed


@pytest.mark.skipif(BACKEND != "arcae", reason="MAIN is kept with arcae")
def test_trees_of_one_ms_read_at_once_keep_a_main_each(ms_copy, monkeypatch):
    """With arcae, the trees of one MS (other open tokens: other opens) read
    at once keep a MAIN handle each: a handle opened for a tree, by a read
    or by an open of the MS, closes the handles of the other trees that no
    read uses (the next read of such a tree opens one again; a read keeps
    the most recently used of them), not one that reads use."""
    msname = ms_copy("dense")
    path = os.path.abspath(msname)
    first, reference, _ = lazy_and_reference(msname, 0)
    second, _, _ = lazy_and_reference(msname, 0)
    token, other = (
        _lazy_array(lazy["VISIBILITY"], (MSv2MainColumnArray,)).index.open_token
        for lazy in (first, second)
    )
    assert token != other
    kept = backend_arrays.KEPT_MAIN
    opened = []
    open_kept_main = backend_arrays._open_kept_main

    def spy(ms_path):
        opened.append(open_kept_main(ms_path))
        return opened[-1]

    monkeypatch.setattr(backend_arrays, "_open_kept_main", spy)
    expected = reference["VISIBILITY"].values
    assert_same_values(first["VISIBILITY"].values, expected)
    assert len(opened) == 1
    with kept.table(path, token) as (table, used):  # (a read of the first tree)
        assert table is opened[0] and used == token
        assert_same_values(second["VISIBILITY"].values, expected)
        assert len(opened) == 2 and len(kept) == 2
        with kept.opened_ahead(path, "the token of a third tree"):
            pass
        assert len(opened) == 3 and len(kept) == 2
        assert not opened[0]._closed and opened[1]._closed
        assert_same_values(first["VISIBILITY"].values, expected)
    assert_same_values(second["VISIBILITY"].values, expected)
    assert len(opened) == 4 and len(kept) == 2
    assert opened[2]._closed and not opened[0]._closed and not opened[3]._closed


@pytest.mark.skipif(BACKEND != "arcae", reason="MAIN is kept with arcae")
def test_reads_of_trees_of_one_ms_keep_two_mains(ms_copy, monkeypatch):
    """With arcae, a process that reads trees of an MS without opening it (a
    dask or multiprocessing worker) keeps two MAIN handles of the MS for
    them: a read that opens the handle of a tree closes those of the other
    trees of the MS that no read uses but the most recently used, not those
    of another MS, nor one that a read uses (kept until a later handle of
    the MS is opened once its reads ended)."""
    path, other = (
        os.path.abspath(ms_copy("dense", name=name)) for name in ("a.ms", "b.ms")
    )
    kept = backend_arrays.KEPT_MAIN
    opened = []
    open_kept_main = backend_arrays._open_kept_main

    def spy(ms_path):
        opened.append(open_kept_main(ms_path))
        return opened[-1]

    monkeypatch.setattr(backend_arrays, "_open_kept_main", spy)
    with kept.table(other, "a tree of the other MS"):
        pass
    for token in ("first", "second", "third"):
        with kept.table(path, token) as (table, used):
            assert table is opened[-1] and used == token
        assert len(kept) == min(len(opened), 3)
    assert [handle._closed for handle in opened] == [False, True, False, False]
    with kept.table(path, "first") as (table, _):  # (a read under way)
        assert opened[2]._closed and not opened[3]._closed
        with kept.table(path, "second"):
            assert len(opened) == 6 and len(kept) == 4
        assert not table._closed
    assert len(kept) == 4 and not table._closed
    with kept.table(path, "fourth"):
        pass
    assert len(kept) == 3 and table._closed and opened[3]._closed
    assert not opened[0]._closed and not opened[5]._closed
    assert not opened[6]._closed


@pytest.mark.skipif(BACKEND != "arcae", reason="MAIN is kept with arcae")
def test_trees_read_in_turn_keep_their_mains(ms_copy, monkeypatch):
    """With arcae, a read that opens the MAIN handle of a tree keeps the idle
    handle of the other tree of the MS used most recently, however long ago
    it was read: two trees read in turn (A - B on a worker of one thread,
    say) open MAIN once each, also with a pause of a second between their
    reads; the read of a third tree closes the handle of the first (not
    the most recently used) and keeps that of the second."""
    path = os.path.abspath(ms_copy("dense"))
    kept = backend_arrays.KEPT_MAIN
    opened = []
    open_kept_main = backend_arrays._open_kept_main

    def spy(ms_path):
        opened.append(open_kept_main(ms_path))
        return opened[-1]

    monkeypatch.setattr(backend_arrays, "_open_kept_main", spy)
    for i, token in enumerate(("first", "second") * 3):
        if i == 1:
            time.sleep(1.1)
        with kept.table(path, token) as (table, used):
            assert used == token
    assert len(opened) == 2 and len(kept) == 2
    with kept.table(path, "third"):
        pass
    assert [handle._closed for handle in opened] == [True, False, False]
    assert len(kept) == 2


@pytest.mark.skipif(BACKEND != "arcae", reason="MAIN is kept with arcae")
def test_the_open_of_an_ms_keeps_no_idle_main_of_another_tree(ms_copy, monkeypatch):
    """With arcae, the open of an MS keeps no MAIN handle of another tree of
    the MS that no read uses, also of one whose read ended while the open
    counted the free file descriptors (_spare_fds, between its two holds
    of the lock)."""
    path = os.path.abspath(ms_copy("dense"))
    kept = backend_arrays.KEPT_MAIN
    spare_fds = backend_arrays._spare_fds

    def read_meanwhile(ms_path):
        with kept.table(ms_path, "an earlier tree"):
            pass
        return spare_fds(ms_path)

    monkeypatch.setattr(backend_arrays, "_spare_fds", read_meanwhile)
    with kept.opened_ahead(path, "a new tree"):
        pass
    assert list(kept._entries) == [(path, "a new tree")]


def test_main_opened_ahead_by_the_open(ms_copy, monkeypatch):
    """With arcae, the open of an MS opens its MAIN for the reads of the tree
    (KEPT_MAIN, by its open token) while it builds the tree, and waits for
    it; the reads of the tree use it, also after a write of the MS (never
    looked for). A new open of the MS opens MAIN again, for its own tree
    (the handle of the earlier tree is closed); one that raises closes the
    MAIN it opened. If MAIN cannot be opened then, the reads open it. Other
    backends open nothing ahead."""
    from xradio.measurement_set._utils._msv2 import backend_open

    msname = ms_copy("dense")
    kept = backend_arrays.KEPT_MAIN
    opened = []
    open_kept_main = backend_arrays._open_kept_main

    def spy(path):
        time.sleep(0.2)  # (slower than the build: the open waits for it)
        opened.append(open_kept_main(path))
        return opened[-1]

    monkeypatch.setattr(backend_arrays, "_open_kept_main", spy)
    tree = xr.open_datatree(msname, engine="xradio_msv2", cache=False)
    if BACKEND != "arcae":
        tree["dense_shared_0"].VISIBILITY.values  # noqa: B018
        assert opened == [] and len(kept) == 0
        return
    assert len(opened) == 1 and len(kept) == 1 and not opened[0]._closed
    vis = tree["dense_shared_0"].VISIBILITY.values
    with tables.table(msname, readonly=False, ack=False) as table:
        table.putcol("DATA", table.getcol("DATA") * 2)
    tree["dense_shared_0"].VISIBILITY.values  # noqa: B018
    assert len(opened) == 1
    tree = xr.open_datatree(msname, engine="xradio_msv2", cache=False)
    assert len(opened) == 2 and opened[0]._closed and not opened[1]._closed
    assert_same_values(tree["dense_shared_0"].VISIBILITY.values, vis * 2)
    assert len(opened) == 2

    def failing(*args, **kwargs):
        raise ValueError("simulated open failure")

    with monkeypatch.context() as patch:
        patch.setattr(backend_open, "open_partition", failing)
        with pytest.raises(RuntimeError, match="simulated open failure"):
            xr.open_datatree(msname, engine="xradio_msv2", on_partition_error="raise")
    assert len(opened) == 3 and opened[1]._closed and opened[2]._closed
    assert len(kept) == 0

    def failing_once(path):
        monkeypatch.setattr(backend_arrays, "_open_kept_main", spy)
        raise OSError("simulated table open failure")

    monkeypatch.setattr(backend_arrays, "_open_kept_main", failing_once)
    tree = xr.open_datatree(msname, engine="xradio_msv2", cache=False)
    assert len(opened) == 3 and len(kept) == 0
    assert_same_values(tree["dense_shared_0"].VISIBILITY.values, vis * 2)
    assert len(opened) == 4 and len(kept) == 1


def test_main_opened_ahead_only_with_room(ms_copy, monkeypatch):
    """With arcae, the open of an MS does not open its MAIN ahead if that
    would close the kept MAIN of another MS (KEPT_MAIN's bound), nor if the
    process would have fewer file descriptors free than MAIN takes, nor
    without a thread to open it in: the first read opens it."""
    if BACKEND != "arcae":
        pytest.skip("MAIN is kept with arcae")
    kept = backend_arrays.KEPT_MAIN
    monkeypatch.setattr(kept, "max_tables", 1)
    first, second = ms_copy("dense"), ms_copy("dense", name="second.ms")
    xr.open_datatree(first, engine="xradio_msv2", cache=False)
    assert [os.path.basename(path) for path, _ in kept._entries] == ["dense_shared.ms"]
    tree = xr.open_datatree(second, engine="xradio_msv2", cache=False)
    assert [os.path.basename(path) for path, _ in kept._entries] == ["dense_shared.ms"]
    vis = tree["second_0"].VISIBILITY.values
    assert [os.path.basename(path) for path, _ in kept._entries] == ["second.ms"]
    kept.close_all()
    start = threading.Thread.start

    def no_thread(thread):
        if thread.name == "xradio-kept-main":
            raise RuntimeError("can't start new thread")
        start(thread)

    for target, name, value in (
        (backend_arrays, "_spare_fds", lambda path: False),
        (threading.Thread, "start", no_thread),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(target, name, value)
            tree = xr.open_datatree(second, engine="xradio_msv2", cache=False)
        assert len(kept) == 0, name
        assert_same_values(tree["second_0"].VISIBILITY.values, vis)
        assert len(kept) == 1
        kept.close_all()


def test_reads_without_a_kept_main_read_with_their_own(ms_copy, monkeypatch):
    """With arcae, a read whose kept MAIN cannot be opened (too many open
    files, say) closes the kept MAIN tables that no read uses, and reads
    with a table of its own."""
    if BACKEND != "arcae":
        pytest.skip("MAIN is kept with arcae")
    kept = backend_arrays.KEPT_MAIN
    other, msname = ms_copy("dense"), ms_copy("dense", name="second.ms")
    vis = xr.open_datatree(other, engine="xradio_msv2")["dense_shared_0"].VISIBILITY
    vis = vis.values
    assert len(kept) == 1

    def too_many(path):
        raise OSError(24, "Too many open files")

    with monkeypatch.context() as patch:
        patch.setattr(backend_arrays, "_open_kept_main", too_many)
        tree = xr.open_datatree(msname, engine="xradio_msv2", cache=False)
        assert len(kept) == 1
        assert_same_values(tree["second_0"].VISIBILITY.values, vis)
        assert len(kept) == 0
    assert_same_values(tree["second_0"].VISIBILITY.values, vis)
    assert len(kept) == 1


class _StandInMain:
    """A stand-in for a MAIN table of KEPT_MAIN: counts its closes; its
    warm-up (nrows) waits for ``warm_gate`` if one is set."""

    def __init__(self, path, warm_gate=None, warming=None):
        self.path, self.closes = path, 0
        self.warm_gate, self.warming = warm_gate, warming

    def close(self):
        self.closes += 1

    def nrows(self):
        if self.warm_gate is not None:
            self.warming.set()
            assert self.warm_gate.wait(30), "a warm-up gate was never opened"
        return 0

    def getcoldesc(self, name):
        return {}


class _StandIns:
    """The stand-in tables of a test: ``opens`` those that _open_kept_main
    opened (``calls``: the paths it was called with), ``own`` those that
    reads opened for themselves (open_table_ro). An open of a path in
    ``gates`` sets ``started`` and waits for its Event, then raises OSError
    if the path is in ``failing``; the warm-up of a table of a path in
    ``warm_gates`` sets ``warming`` and waits for its Event."""

    def __init__(self):
        self.opens, self.own, self.calls = [], [], []
        self.gates, self.warm_gates, self.failing = {}, {}, set()
        self.started, self.warming = threading.Event(), threading.Event()

    def open_kept_main(self, path):
        self.calls.append(path)
        self.started.set()
        if path in self.gates:
            assert self.gates[path].wait(30), "an open gate was never opened"
        if path in self.failing:
            raise OSError("simulated open failure")
        self.opens.append(_StandInMain(path, self.warm_gates.get(path), self.warming))
        return self.opens[-1]

    @contextlib.contextmanager
    def open_table_ro(self, path):
        self.own.append(_StandInMain(path))
        yield self.own[-1]


@pytest.fixture
def stand_in_mains(monkeypatch):
    """KEPT_MAIN with stand-in tables (_StandIns), with either backend."""
    stand_ins = _StandIns()
    monkeypatch.setattr(backend_arrays, "BACKEND", "arcae")
    monkeypatch.setattr(backend_arrays, "_open_kept_main", stand_ins.open_kept_main)
    monkeypatch.setattr(backend_arrays, "open_table_ro", stand_ins.open_table_ro)
    monkeypatch.setattr(backend_arrays, "_spare_fds", lambda path: True)
    return stand_ins


def _read_in_thread(path, token, results, hold=None):
    """A started thread that reads with KEPT_MAIN.table(path, token): it
    appends (table, token kept for) to ``results`` and holds the table
    until ``hold`` (an Event) is set, if given."""

    def read():
        with backend_arrays.KEPT_MAIN.table(path, token) as found:
            results.append(found)
            if hold is not None:
                assert hold.wait(30)

    thread = threading.Thread(target=read, daemon=True)
    thread.start()
    return thread


def _ends_soon(target):
    """Whether ``target()``, run in a thread, ends within 5 s."""
    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(5)
    return not thread.is_alive()


def _wait_for(condition, timeout=10.0):
    """Wait until ``condition()`` is true (polled), or fail."""
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.005)


def _users(path, token):
    """The uses of the entry of KEPT_MAIN for (path, token), 0 if none."""
    entry = backend_arrays.KEPT_MAIN._entries.get((path, token))
    return 0 if entry is None else entry.users


def test_first_reads_of_a_tree_open_its_kept_main_once(stand_in_mains):
    """Reads of a tree that come while the read that adds its kept MAIN
    opens it wait for that open: concurrent first reads of a tree open its
    MAIN once and read with the same table."""
    stand_ins, results = stand_in_mains, []
    gate = stand_ins.gates["a.ms"] = threading.Event()
    threads = [_read_in_thread("a.ms", "tree", results) for _ in range(8)]
    try:
        _wait_for(lambda: _users("a.ms", "tree") == 8)
    finally:
        gate.set()
    for thread in threads:
        thread.join(10)
    assert stand_ins.calls == ["a.ms"] and len(stand_ins.opens) == 1
    assert results == [(stand_ins.opens[0], "tree")] * 8
    assert len(backend_arrays.KEPT_MAIN) == 1 and stand_ins.opens[0].closes == 0


def test_a_slow_kept_main_open_holds_no_read_of_another_ms(stand_in_mains):
    """A kept MAIN is opened outside the lock of KEPT_MAIN: while the MAIN of
    an MS is opened (slowly, on a cold disk, say), a read with the kept MAIN
    of another MS goes on."""
    stand_ins, kept = stand_in_mains, backend_arrays.KEPT_MAIN
    with kept.table("b.ms", "tree b") as (table_b, _):
        pass
    stand_ins.started.clear()
    gate = stand_ins.gates["a.ms"] = threading.Event()
    results, other = [], []
    opening = _read_in_thread("a.ms", "tree a", results)
    try:
        assert stand_ins.started.wait(10)
        assert _ends_soon(lambda: _read_in_thread("b.ms", "tree b", other).join())
        assert other == [(table_b, "tree b")] and results == []
    finally:
        gate.set()
    opening.join(10)
    assert results == [(stand_ins.opens[1], "tree a")] and len(kept) == 2


def test_a_failed_kept_main_open_makes_its_waiters_read_with_their_own(
    stand_in_mains,
):
    """An open of a kept MAIN that fails drops its entry, and the reads that
    wait for it, as the read that opened it, close the kept MAIN tables that
    no read uses and read with a table of their own: one open was tried for
    them all."""
    stand_ins, kept = stand_in_mains, backend_arrays.KEPT_MAIN
    with kept.table("b.ms", "tree b"):
        pass
    gate = stand_ins.gates["a.ms"] = threading.Event()
    stand_ins.failing.add("a.ms")
    results = []
    threads = [_read_in_thread("a.ms", "tree a", results) for _ in range(4)]
    try:
        _wait_for(lambda: _users("a.ms", "tree a") == 4)
    finally:
        gate.set()
    for thread in threads:
        thread.join(10)
    assert stand_ins.calls == ["b.ms", "a.ms"] and len(kept) == 0
    assert {id(table) for table, _ in results} == {id(t) for t in stand_ins.own}
    assert len(stand_ins.own) == 4 and {used for _, used in results} == {None}
    assert stand_ins.opens[0].closes == 1


def test_a_kept_main_retired_while_opened_is_closed_once_its_reads_end(
    stand_in_mains, monkeypatch
):
    """A kept MAIN retired while it is opened (here by the bound of
    KEPT_MAIN, by a read of another MS that does not wait for that open)
    serves the reads that wait for it, and is closed once they end."""
    stand_ins, kept = stand_in_mains, backend_arrays.KEPT_MAIN
    monkeypatch.setattr(kept, "max_tables", 1)
    gate = stand_ins.gates["a.ms"] = threading.Event()
    hold = threading.Event()
    results, other = [], []
    reading = _read_in_thread("a.ms", "tree a", results, hold)
    try:
        assert stand_ins.started.wait(10)
        assert _ends_soon(lambda: _read_in_thread("b.ms", "tree b", other).join())
        assert [key for key in kept._entries] == [("b.ms", "tree b")]
    finally:
        gate.set()
    _wait_for(lambda: results)
    ((table, used),) = results
    assert table.path == "a.ms" and used == "tree a" and table.closes == 0
    hold.set()
    reading.join(10)
    assert table.closes == 1 and len(kept) == 1
    assert {t.path: t.closes for t in stand_ins.opens} == {"a.ms": 1, "b.ms": 0}


def test_close_all_while_a_kept_main_is_opened(stand_in_mains):
    """close_all does not wait for the open of a kept MAIN: the table opened
    serves the reads that wait for it and is closed once they end; the next
    read of the tree opens one again."""
    stand_ins, kept = stand_in_mains, backend_arrays.KEPT_MAIN
    gate = stand_ins.gates["a.ms"] = threading.Event()
    hold = threading.Event()
    results = []
    reading = _read_in_thread("a.ms", "tree a", results, hold)
    try:
        assert stand_ins.started.wait(10)
        assert _ends_soon(kept.close_all) and len(kept) == 0
    finally:
        gate.set()
    _wait_for(lambda: results)
    ((table, used),) = results
    assert used == "tree a" and table.closes == 0
    hold.set()
    reading.join(10)
    assert table.closes == 1 and len(kept) == 0
    with kept.table("a.ms", "tree a") as (again, used):
        assert again is not table and used == "tree a"
    assert len(stand_ins.opens) == 2 and len(kept) == 1


def test_the_open_warms_its_kept_main_outside_the_lock(stand_in_mains):
    """The open of an MS warms the kept MAIN it opens (opened_ahead) holding
    a use of it, outside the lock of KEPT_MAIN: a read with the kept MAIN of
    another MS goes on meanwhile, and close_all closes the table once the
    warm-up ended. A read of the tree meanwhile reads with that table."""
    stand_ins, kept = stand_in_mains, backend_arrays.KEPT_MAIN
    with kept.table("b.ms", "tree b") as (table_b, _):
        pass
    warm = stand_ins.warm_gates["a.ms"] = threading.Event()
    results, other = [], []
    with kept.opened_ahead("a.ms", "tree a"):
        try:
            assert stand_ins.warming.wait(10)
            assert _ends_soon(lambda: _read_in_thread("b.ms", "tree b", other).join())
            assert other == [(table_b, "tree b")]
            assert _ends_soon(lambda: _read_in_thread("a.ms", "tree a", results).join())
            (table,) = (t for t in stand_ins.opens if t.path == "a.ms")
            assert results == [(table, "tree a")]
            assert _ends_soon(kept.close_all) and len(kept) == 0
            assert table.closes == 0
        finally:
            warm.set()
    assert table.closes == 1 and table_b.closes == 1


@pytest.mark.parametrize("where", ["_add", "_open"])
def test_an_interrupted_kept_main_open_leaves_no_read_waiting(
    stand_in_mains, monkeypatch, where
):
    """A read interrupted after it added the entry of its tree's kept MAIN
    and before the open ended (here once _add kept the entry, or on entering
    _open, where a pending SIGINT would be raised) drops the entry and wakes
    the read that waits for that open, which reads with a table of its own;
    no entry is left without a table, and the next read of the tree opens
    MAIN again."""
    stand_ins, kept = stand_in_mains, backend_arrays.KEPT_MAIN
    original = getattr(backend_arrays._KeptMainTables, where)
    waiting, results, later = [], [], []

    def interrupted(self, *args, **kwargs):
        if where == "_add":
            original(self, *args, **kwargs)
        else:
            waiting.append(_read_in_thread("a.ms", "tree a", results))
            _wait_for(lambda: _users("a.ms", "tree a") == 2)
        monkeypatch.setattr(backend_arrays._KeptMainTables, where, original)
        raise KeyboardInterrupt

    monkeypatch.setattr(backend_arrays._KeptMainTables, where, interrupted)
    with pytest.raises(KeyboardInterrupt):
        with kept.table("a.ms", "tree a"):
            pass
    for thread in waiting:
        thread.join(10)
        assert not thread.is_alive()
    assert results == [(t, None) for t in stand_ins.own]
    assert len(kept) == 0 and stand_ins.calls == []
    assert _ends_soon(lambda: _read_in_thread("a.ms", "tree a", later).join())
    assert later == [(stand_ins.opens[0], "tree a")]
    assert [e.table for e in kept._entries.values()] == [stand_ins.opens[0]]


def test_a_read_gives_up_waiting_for_a_kept_main_open_that_does_not_end(
    stand_in_mains, monkeypatch
):
    """A read waits for the open of its tree's kept MAIN by another read at
    most KEPT_MAIN_WAIT_S: then it drops the entry and reads with a table of
    its own. The table opened serves the read that opened it and is closed
    when that read ends; the next read of the tree opens MAIN again."""
    stand_ins, kept = stand_in_mains, backend_arrays.KEPT_MAIN
    monkeypatch.setattr(backend_arrays, "KEPT_MAIN_WAIT_S", 0.2)
    gate = stand_ins.gates["a.ms"] = threading.Event()
    hold = threading.Event()
    results, other = [], []
    opening = _read_in_thread("a.ms", "tree a", results, hold)
    try:
        assert stand_ins.started.wait(10)
        assert _ends_soon(lambda: _read_in_thread("a.ms", "tree a", other).join())
        assert other == [(stand_ins.own[0], None)] and len(kept) == 0
    finally:
        gate.set()
    _wait_for(lambda: results)
    ((table, used),) = results
    assert table is stand_ins.opens[0] and used == "tree a" and table.closes == 0
    hold.set()
    opening.join(10)
    assert table.closes == 1 and len(kept) == 0
    with kept.table("a.ms", "tree a") as (again, used):
        assert again is stand_ins.opens[1] and used == "tree a"


def test_a_fork_child_neither_uses_nor_closes_the_parents_kept_mains(stand_in_mains):
    """In a fork child (reset_after_fork, which runs there; here called on a
    _KeptMainTables of the test), the kept MAINs of the parent are neither
    used nor closed: a read of their tree takes a new lock, also when a
    thread of the parent held the old one at the fork, and opens a kept MAIN
    of its own, the only one that close_all closes."""
    stand_ins = stand_in_mains
    kept = backend_arrays._KeptMainTables(backend_arrays.KEPT_MAIN_MAX_TABLES)
    with kept.table("a.ms", "tree a") as (parents, used):
        assert parents is stand_ins.opens[0] and used == "tree a"
    results = []

    def read():
        with kept.table("a.ms", "tree a") as found:
            results.append(found)

    held = kept._lock
    held.acquire()  # (by a thread of the parent at the fork)
    try:
        kept.reset_after_fork()
        assert _ends_soon(read)
        assert stand_ins.calls == ["a.ms", "a.ms"]
        assert results == [(stand_ins.opens[1], "tree a")] and len(kept) == 1
        # (the parent's entries are held, so that their tables are never closed)
        assert [entry.table for entry in kept._inherited] == [parents]
        kept.close_all()
        assert stand_ins.opens[1].closes == 1 and parents.closes == 0
    finally:
        held.release()


def test_spare_fds(backend_ms, monkeypatch):
    """_spare_fds: whether as many file descriptors as MAIN takes for
    KEPT_MAIN (its storage manager files and lock file per instance) would
    stay free once it is open."""
    resource = pytest.importorskip("resource")
    msname = backend_ms("dense")
    monkeypatch.setenv("XRADIO_ARCAE_NINSTANCES", "2")
    takes = 2 * (sum(name.startswith("table.f") for name in os.listdir(msname)) + 1)
    used = len(os.listdir("/dev/fd"))
    for bound, spare in (
        (used + 2 * takes + 5, True),
        (used + 2 * takes - 5, False),
        (resource.RLIM_INFINITY, True),
    ):
        monkeypatch.setattr(resource, "getrlimit", lambda which, b=bound: (b, b))
        assert backend_arrays._spare_fds(msname) is spare, bound


def test_kept_main_options(monkeypatch):
    """A kept MAIN is opened read-only without locks, with
    XRADIO_ARCAE_NINSTANCES instances (default 2) and tile caches of
    XRADIO_ARCAE_CACHE_MIB MiB (default 256)."""
    calls = []
    monkeypatch.setattr(tables, "table", lambda path, **kw: calls.append(kw))
    monkeypatch.delenv("XRADIO_ARCAE_NINSTANCES", raising=False)
    monkeypatch.delenv("XRADIO_ARCAE_CACHE_MIB", raising=False)
    backend_arrays._open_kept_main("a.ms")
    monkeypatch.setenv("XRADIO_ARCAE_NINSTANCES", "3")
    monkeypatch.setenv("XRADIO_ARCAE_CACHE_MIB", "0")
    backend_arrays._open_kept_main("a.ms")
    monkeypatch.setenv("XRADIO_ARCAE_NINSTANCES", "many")
    monkeypatch.setenv("XRADIO_ARCAE_CACHE_MIB", "lots")
    backend_arrays._open_kept_main("a.ms")
    assert [(c.pop("ninstances"), c.pop("cache_size")) for c in calls] == [
        (2, 256),
        (3, 0),
        (2, 256),
    ]
    assert calls == 3 * [
        {"readonly": True, "lockoptions": {"option": "usernoread"}, "ack": False}
    ]


def test_selections_read_only_their_times_and_baselines(backend_ms, monkeypatch):
    """Lists and steps along time and baseline (array_backend "xarray") read
    only the rows of the selected cells: a read holds its result plus one
    time sub-block, never the bounding block."""
    lazy, reference, _ = lazy_and_reference(backend_ms("shuffled"), 0)
    reads = []
    read_grid = backend_arrays.read_grid

    def spy(table, col, plan, shape, *args, **kwargs):
        reads.append((shape[:2], plan.rows.size))
        return read_grid(table, col, plan, shape, *args, **kwargs)

    monkeypatch.setattr(backend_arrays, "read_grid", spy)
    cases = [
        ({"time": [0, -1]}, [((2, 10), 20)]),
        ({"time": slice(None, None, 10)}, [((3, 10), 30)]),
        ({"time": [29, 0, 29], "baseline_id": [7, 2]}, [((2, 2), 4)]),
        ({"time": slice(28, 1, -13), "baseline_id": slice(1, None, 4)}, [((3, 3), 9)]),
        ({"time": 4, "baseline_id": [9]}, [((1, 1), 1)]),
    ]
    for isel, expected in cases:
        reads.clear()
        for name in ("VISIBILITY", "FLAG", "UVW"):
            assert_same_values(
                lazy[name].isel(isel).values,
                reference[name].isel(isel).values,
                f"{name} {isel}",
            )
        assert reads == expected * 3, isel
    # a list of times in several sub-blocks: each sub-block only the selected
    monkeypatch.setattr(backend_arrays, "SUB_BLOCK_BYTES", 1)
    reads.clear()
    isel = {"time": [3, 9, 20, 21]}
    assert_same_values(
        lazy["VISIBILITY"].isel(isel).values, reference["VISIBILITY"].isel(isel).values
    )
    assert reads == [((1, 10), 10)] * 4


# --- channel-sliced reads (columns stored in tiles of fewer channels) ---------


def _cube(cell, tile, bucket=None, with_cell=True):
    """A hypercube description (Fortran order) as getdminfo gives it."""
    cube = {"CubeShape": list(cell) + [100], "TileShape": list(tile)}
    if with_cell:
        cube["CellShape"] = list(cell)
    if bucket is not None:
        cube["BucketSize"] = bucket
    return cube


@pytest.mark.parametrize(
    "storage, cell_shape, dtype, expected",
    [
        # (T, bytes of the tiles of a band of T channels: pol tiles x tile)
        (ColumnStorage(True, "TiledShapeStMan", 0, (_cube([4, 64], [4, 7, 146], 32704),)), (64, 4), np.complex64, (7, 32704)),
        (ColumnStorage(True, "TiledColumnStMan", 0, (_cube([4, 64], [2, 8, 16]),)), (64, 4), np.complex64, (8, 2 * 2 * 8 * 16 * 8)),
        (ColumnStorage(True, "TiledShapeStMan", 0, (_cube([4, 64], [4, 8, 16]),)), (64, 4), np.bool_, (8, 4 * 8 * 16 // 8)),
        (ColumnStorage(True, "TiledDataStMan", 0, (_cube([4, 64], [4, 8, 16], with_cell=False),)), (64, 4), np.float32, (8, 4 * 8 * 16 * 4)),
        # hypercubes of other cell shapes are not looked at
        (ColumnStorage(True, "TiledShapeStMan", 0, (_cube([4, 64], [4, 8, 16], 10), _cube([4, 32], [4, 32, 16], 20))), (64, 4), np.complex64, (8, 10)),
        # several hypercubes of the cell shape: one channel tiling, the largest tiles
        (ColumnStorage(True, "TiledShapeStMan", 0, (_cube([4, 64], [4, 8, 16], 10), _cube([4, 64], [4, 8, 32], 20))), (64, 4), np.complex64, (8, 20)),
        # tiles of all the channels, or of more (T: the cell's channels)
        (ColumnStorage(True, "TiledShapeStMan", 0, (_cube([4, 64], [4, 64, 16]),)), (64, 4), np.complex64, (64, 4 * 64 * 16 * 8)),
        (ColumnStorage(True, "TiledShapeStMan", 0, (_cube([4, 64], [2, 128, 16]),)), (64, 4), np.complex64, (64, 2 * 2 * 128 * 16 * 8)),
        # not one channel tiling: whole cells
        (ColumnStorage(True, "TiledShapeStMan", 0, (_cube([4, 64], [4, 8, 16], 10), _cube([4, 64], [4, 16, 16], 20))), (64, 4), np.complex64, (0, 0)),
        (ColumnStorage(True, "TiledShapeStMan", 0, (_cube([4, 32], [4, 8, 16]),)), (64, 4), np.complex64, (0, 0)),
        (ColumnStorage(True, "TiledShapeStMan", 0, ()), (64, 4), np.complex64, (0, 0)),
        (ColumnStorage(True, "TiledShapeStMan", 0, (_cube([4, 64], [4, 8]),)), (64, 4), np.complex64, (0, 0)),
        # other storage, a reference table, an error, unknown, other cells
        (ColumnStorage(True, "StandardStMan", 0, ()), (64, 4), np.complex64, (0, 0)),
        (ColumnStorage(True, "TiledCellStMan", 0, (_cube([4, 64], [4, 8, 16]),)), (64, 4), np.complex64, (0, 0)),
        (ColumnStorage(False, "TiledShapeStMan", 0, (_cube([4, 64], [4, 8, 16]),)), (64, 4), np.complex64, (0, 0)),
        (ColumnStorage(False, error="RuntimeError: no"), (64, 4), np.complex64, (0, 0)),
        (None, (64, 4), np.complex64, (0, 0)),
        (ColumnStorage(True, "TiledColumnStMan", 0, (_cube([3], [3, 16]),)), (3,), np.float64, (0, 0)),
    ],
)  # fmt: skip
def test_channel_tiling(storage, cell_shape, dtype, expected):
    assert backend_arrays.channel_tiling(storage, cell_shape, dtype) == expected


@pytest.mark.parametrize(
    "cubes, expected",
    [
        ((_cube([4, 64], [4, 8, 16]),), True),
        ((_cube([4, 64], [4, 64, 16], with_cell=False),), True),
        ((_cube([4, 64], [2, 8, 16]),), False),
        # every hypercube of the cell shape, not those of others
        ((_cube([4, 64], [4, 8, 16]), _cube([4, 64], [1, 8, 32])), False),
        ((_cube([4, 64], [4, 8, 16]), _cube([4, 32], [1, 8, 32])), True),
        # no channel tiling
        ((_cube([4, 64], [4, 8, 16]), _cube([4, 64], [4, 16, 16])), False),
        ((), False),
    ],
)
def test_tiles_hold_all_polarizations(cubes, expected):
    storage = ColumnStorage(True, "TiledShapeStMan", 0, cubes)
    assert backend_arrays.tiles_hold_all_polarizations(storage, (64, 4)) == expected
    assert not backend_arrays.tiles_hold_all_polarizations(None, (64, 4))


def test_channel_tiling_of_generated_columns(backend_ms):
    """The channel tiling of the columns of the "narrow_tiles" MS (two
    hypercubes per column, one per cell shape), as the arrays get it when
    the MS is opened, MODEL_DATA in tiles of all the channels of each cell
    shape; the DATA tiles of all channels of the other MSs, and whole cells
    for their FLAG in a standard storage manager."""
    from xradio._utils._casacore.backend import tables
    from xradio.measurement_set._utils._msv2._tables.read_rows import column_storage

    expected = {
        "DATA": (3, 336),  # 2 x 3 x 7 x 8 bytes
        "CORRECTED_DATA": (5, 880),
        "FLAG": (4, 13),  # booleans: 2 x 4 x 13 bits
        "WEIGHT_SPECTRUM": (4, 2 * 112),  # tiles of 1 polarization
        "MODEL_DATA": {16: (16, 1792), 24: (24, 2688)},  # 2 x 16 (24) x 7 x 8
    }
    with tables.table(backend_ms("narrow_tiles"), ack=False) as main_tb:
        for col, tiling in expected.items():
            storage = column_storage(main_tb, col)
            assert len(storage.hypercubes) == 2, col
            assert storage.dm_name == f"TSM_{col}"
            dtype = main_tb.getcell(col, 0).dtype
            for cell_shape in ((16, 2), (24, 2)):
                found = backend_arrays.channel_tiling(storage, cell_shape, dtype)
                if isinstance(tiling, dict):
                    assert found == tiling[cell_shape[0]], (col, cell_shape)
                else:
                    assert found == tiling, (col, cell_shape)
    for variant, col, tiling in (
        ("dense", "DATA", (16, 2 * 16 * 1024 * 16)),  # complex128
        ("rich", "DATA", (16, 2 * 16 * 7 * 8)),
        ("rich", "FLAG", (0, 0)),
    ):
        with tables.table(backend_ms(variant), ack=False) as main_tb:
            storage = column_storage(main_tb, col)
            found = backend_arrays.channel_tiling(storage, (16, 2), np.complex64)
            assert found == tiling, (variant, col)


def test_channel_sliced_columns_are_read_as_written():
    """The converter writes the values of CHANNEL_SLICED_COLUMNS as it reads
    them (postprocess_main_column is the identity for them), or converts them
    value by value (build_partition takes the real part of single-dish
    CORRECTED_DATA and MODEL_DATA through the read transform), the condition
    for reading a range of their channels alone."""
    values = np.zeros((2, 3, 4, 2), dtype=np.complex64)
    for col in backend_arrays.CHANNEL_SLICED_COLUMNS:
        assert conversion.postprocess_main_column(col, values) is values
    for col in ("WEIGHT", "TIME_CENTROID"):
        assert col not in backend_arrays.CHANNEL_SLICED_COLUMNS


@pytest.mark.parametrize(
    "col, cell_shape, shape, tile_channels, expected",
    [
        ("DATA", (16, 2), (2, 3, 16, 2), 3, 3),
        ("FLAG", (16, 2), (2, 3, 16, 2), 15, 15),
        ("DATA", (16, 2), (2, 3, 16, 2), 16, 16),  # tiles of all channels
        ("DATA", (16, 2), (2, 3, 16, 2), 17, 0),  # (channel_tiling: at most 16)
        ("WEIGHT", (2,), (2, 3, 16, 2), 3, 0),  # repeated along frequency
        ("UVW", (3,), (2, 3, 3), 1, 0),
        ("TIME_CENTROID", (), (2, 3), 1, 0),
        ("SIGMA_SPECTRUM", (16, 2), (2, 3, 16, 2), 3, 0),  # not a data variable
    ],
)
def test_channel_sliced_arrays(col, cell_shape, shape, tile_channels, expected):
    """Only arrays of CHANNEL_SLICED_COLUMNS with 2-D cells read slices of
    their cells, also in tiles of all the channels; the tiling and the data
    manager are kept in the pickled state."""
    index = PartitionIndex("/x.ms", [0], [6], 6, shape[:2], "t" * 32)
    array = MSv2MainColumnArray(
        index,
        col,
        col,
        shape,
        np.float32,
        np.float32,
        cell_shape,
        tiling=ColumnTiling(tile_channels, 100, dm_name="TiledData"),
    )
    assert array.tiling.channels == expected
    assert array.tiling.band_bytes == (100 if expected else 0)
    assert array.tiling.dm_name == ("TiledData" if expected else "")
    restored = pickle.loads(pickle.dumps(array))
    assert restored.tiling == array.tiling


def test_reversed_channels_need_a_channel_axis():
    """``reverse_channels`` is kept in the pickled state, and needs a
    channel axis (axis 2)."""
    index = PartitionIndex("/x.ms", [0], [6], 6, (2, 3), "t" * 32)
    array = MSv2MainColumnArray(
        index,
        "DATA",
        "VISIBILITY",
        (2, 3, 4, 2),
        np.complex64,
        np.complex64,
        (4, 2),
        reverse_channels=True,
    )
    assert pickle.loads(pickle.dumps(array)).reverse_channels
    with pytest.raises(ValueError, match="no channel axis"):
        MSv2MainColumnArray(
            index,
            "TIME_CENTROID",
            "TIME_CENTROID",
            (2, 3),
            np.float64,
            np.float64,
            (),
            reverse_channels=True,
        )


def _channel_selections(n_chan):
    """Channel selections that start and end inside tiles, span several
    tiles, hold one channel (the first, a middle one, the last, in the last
    partial tile), lists, steps and reversed steps, and every channel."""
    return [
        {"frequency": slice(0, 1)},
        {"frequency": slice(4, 5)},
        {"frequency": slice(n_chan - 1, n_chan)},
        {"frequency": slice(2, 7)},
        {"frequency": slice(5, n_chan - 1)},
        {"frequency": slice(1, n_chan - 1)},
        {"frequency": slice(3, 13, 4)},
        {"frequency": slice(n_chan - 2, 1, -5)},
        {"frequency": [n_chan - 3, 4, 6, 4]},
        {"frequency": 7, "polarization": 1},
        {"frequency": slice(6, 9), "time": [5, 0, 31], "baseline_id": slice(2, 9, 3)},
        {"frequency": slice(None, None, -1)},
        {},
    ]


# (partitions of "narrow_tiles": 0 and 1 SPW 0, 16 channels; 2 and 3 SPW 1,
# 24 decreasing channels)
@pytest.mark.parametrize("idx", [0, 3])
def test_channel_sliced_reads_equal_the_converter_reads(backend_ms, monkeypatch, idx):
    """
    Sliced reads (tiles of 3, 5 and 4 channels, of one or two polarizations,
    and of all the channels (MODEL_DATA), two hypercubes per column, a
    reversed SPW, padded and duplicated cells) give the values the converter
    reads, bit for bit, for channel ranges that straddle tiles, single
    channels and polarizations, lists and steps, also through dask chunks.
    The read channels and polarizations are the selection's ranges (of
    one polarization, both are read from tiles of both: here by the reads
    that are planned, of rows that are not one run with arcae, see
    test_runs_are_read_with_one_call); a selection of every channel and
    polarization is read in whole cells.
    """
    lazy, reference, _ = lazy_and_reference(backend_ms("narrow_tiles"), idx)
    # (bands of tiles shared between reads: test_shared_band_reads_*)
    monkeypatch.setattr(backend_arrays.SHARED_BANDS, "max_bytes", 0)
    sliced = []
    cell_pols = set()
    read_cells = MSv2MainColumnArray._read_cells
    read_rows_to_grid = backend_arrays.read_rows_to_grid

    def spy_cells(self, table, plan, grid_shape, ranges, *args):
        sliced.append(tuple(slice(*r) for r in ranges))
        return read_cells(self, table, plan, grid_shape, ranges, *args)

    def spy(table, col, plan, grid, *args, **kwargs):
        cell_pols.add(kwargs.get("cell_pols"))
        return read_rows_to_grid(table, col, plan, grid, *args, **kwargs)

    monkeypatch.setattr(MSv2MainColumnArray, "_read_cells", spy_cells)
    monkeypatch.setattr(backend_arrays, "read_rows_to_grid", spy)
    n_chan = lazy["VISIBILITY"].sizes["frequency"]
    tiles = {
        "VISIBILITY": 3,
        "VISIBILITY_CORRECTED": 5,
        "FLAG": 4,
        "WEIGHT_CORRECTED": 4,
        "VISIBILITY_MODEL": n_chan,
    }
    vis = reference["VISIBILITY"].values
    assert np.isnan(vis).any()  # padded cells
    for name, width in tiles.items():
        variable = lazy[name]
        array = variable._data.array
        assert array.tiling.channels == width, name
        # (WEIGHT_SPECTRUM: tiles of 1 polarization)
        assert array.tiling.all_pols == (name != "WEIGHT_CORRECTED"), name
        cell_pols.clear()
        for sel in _channel_selections(n_chan):
            sliced.clear()
            got = variable.isel(sel).values
            assert_same_values(got, reference[name].isel(sel).values, f"{name} {sel}")
            channels = np.unique(
                np.arange(n_chan)[sel.get("frequency", slice(None))]
            ).reshape(-1)
            if idx >= 2:  # (reversed: the MS's channel order)
                channels = np.sort(n_chan - 1 - channels)
            pols = np.arange(2)[sel.get("polarization", slice(None))].reshape(-1)
            chan = slice(int(channels[0]), int(channels[-1]) + 1)
            pol = slice(int(pols.min()), int(pols.max()) + 1)
            if (chan, pol) != (slice(0, n_chan), slice(0, 2)):
                assert sliced and set(sliced) == {(chan, pol)}, (name, sel, sliced)
            else:
                assert not sliced, (name, sel, sliced)
        assert cell_pols == {2 if array.tiling.all_pols else 0}, name
        chunked = variable.isel(frequency=slice(2, 9)).chunk({"time": 7})
        with dask.config.set(scheduler="threads"):
            assert_same_values(
                chunked.values,
                reference[name].isel(frequency=slice(2, 9)).values,
                f"{name} chunked",
            )


@pytest.mark.skipif(BACKEND != "arcae", reason="the arcae shim reads row numbers")
@pytest.mark.parametrize("idx", [0, 3])
def test_runs_are_read_with_one_call(backend_ms, monkeypatch, idx):
    """
    A channel-sliced read of one run of rows (all the times of a partition
    of "narrow_tiles") is one getcolrows call of the rows of its plan, its
    channels (in the order of the MS: partition 3 has decreasing
    frequencies) and both polarizations of tiles of both, not planned by
    read_rows_to_grid: the values the converter reads, bit for bit (padded
    cells too). A read of more than GETCOL_MAX_BYTES, and one of rows that
    are not one run, are planned, with the same values; an error of the
    call is raised as by a planned read.
    """
    lazy, reference, index = lazy_and_reference(backend_ms("narrow_tiles"), idx)
    # (bands of tiles shared between reads: test_shared_band_reads_*)
    monkeypatch.setattr(backend_arrays.SHARED_BANDS, "max_bytes", 0)
    planned, calls = [], []
    read_rows_to_grid = backend_arrays.read_rows_to_grid
    getcolrows = tables.table.getcolrows

    def spy_planned(table, col, *args, **kwargs):
        planned.append(col)
        return read_rows_to_grid(table, col, *args, **kwargs)

    def spy_rows(self, col, rownrs, blc=None, trc=None):
        calls.append((col, np.array(rownrs), blc, trc))
        return getcolrows(self, col, rownrs, blc, trc)

    monkeypatch.setattr(backend_arrays, "read_rows_to_grid", spy_planned)
    monkeypatch.setattr(tables.table, "getcolrows", spy_rows)
    variable = lazy["VISIBILITY"]
    n_times, n_baselines, n_chan, _ = variable.shape
    sel = {"frequency": slice(2, 7), "polarization": 1}
    expected = reference["VISIBILITY"].isel(sel).values
    assert np.isnan(expected).any()  # padded cells
    assert_same_values(variable.isel(sel).values, expected)
    c0, c1 = (2, 7) if idx < 2 else (n_chan - 7, n_chan - 2)
    plan = index.read_plan(np.arange(n_times), np.arange(n_baselines), index.entry())
    [(col, rows, blc, trc)] = calls
    assert not planned and col == "DATA" and (blc, trc) == ([c0, 0], [c1 - 1, 1])
    np.testing.assert_array_equal(rows, plan.grid.rows)
    assert rows[-1] - rows[0] == rows.size - 1
    nbytes = rows.size * (c1 - c0) * 2 * variable._data.array.grid_dtype.itemsize
    for max_bytes, read in ((nbytes, []), (nbytes - 1, ["DATA"])):
        monkeypatch.setattr(backend_arrays, "GETCOL_MAX_BYTES", max_bytes)
        assert_same_values(variable.isel(sel).values, expected)
        assert planned == read
    sel["time"] = [5, 0, 31]
    assert_same_values(
        variable.isel(sel).values, reference["VISIBILITY"].isel(sel).values
    )
    assert planned == ["DATA"] * 2

    def failing(self, *args):
        raise TypeError("simulated arcae failure")

    monkeypatch.setattr(tables.table, "getcolrows", failing)
    monkeypatch.setattr(backend_arrays, "GETCOL_MAX_BYTES", nbytes)
    planned.clear()
    for times in (slice(None), [5, 0, 31]):  # (one run, planned)
        sel["time"] = times
        with pytest.raises(
            MSv2ReadError, match="RuntimeError: Reading column DATA failed: simulated"
        ):
            variable.isel(sel).values  # noqa: B018
    assert planned == ["DATA"]


def test_shared_bands_are_taken_dropped_and_bounded(monkeypatch):
    """SHARED_BANDS: the first read that claims a band reads it, the others
    take their values once it is ready; a band is dropped once every value
    was claimed, and if its read failed. The bands kept and read hold at most
    the bound with their flags of the values left (the bytes of each band's
    values, once read): a band that does not fit is not kept, unless
    dropping bands that no read used for SHARED_BAND_IDLE_S makes room for
    it. Of a band not kept, the values that no read claimed are recorded:
    kept later, it is dropped once they are claimed."""
    store = backend_arrays._SharedBands(2000)
    shape, half, rest0, rest1 = (
        (4, 2),
        (slice(0, 2), slice(0, 2)),
        (slice(2, 4), slice(0, 1)),
        (slice(2, 4), slice(1, 2)),
    )
    band, mine = store.claim(("a",), shape, 320, half)  # (and 8 + 4 flags)
    assert mine and not band.ready.is_set() and store.nbytes == 332
    assert store.claim(("a",), shape, 320, rest0) == (band, False)
    values = np.zeros((10, 4, 2), dtype=np.float32)
    store.publish(("a",), band, values)
    assert band.ready.is_set() and band.values is values and store.nbytes == 332
    assert len(store) == 1
    assert store.claim(("a",), shape, 320, rest1) == (band, False)
    assert len(store) == 0 and store.nbytes == 0
    # a failed read: dropped and ready (the reads waiting read their values),
    # its values that no read claimed recorded
    band, _ = store.claim(("b",), shape, 320, half)
    store.publish(("b",), band, None)
    assert band.ready.is_set() and band.values is None
    assert len(store) == 0 and store.nbytes == 0
    again, mine = store.claim(("b",), shape, 320, rest0)
    assert mine and again is not band and again.left.sum() == 2
    store.publish(("b",), again, None)
    # (the last values of a band not kept: no band)
    assert store.claim(("b",), shape, 320, rest1) == (None, False)
    assert len(store) == 0 and not store._left
    # (values of 640 bytes, claimed with 320 and 640)
    first, _ = store.claim(("d",), shape, 320, half)
    second, _ = store.claim(("e",), shape, 640, half)
    assert store.nbytes == 984
    store.publish(("d",), first, np.zeros((10, 4, 2)))
    store.publish(("e",), second, np.zeros((10, 4, 2)))
    assert store.nbytes == 1304 and len(store) == 2
    # no room: not kept (its values left recorded), but for bands that no
    # read used for a while (theirs recorded)
    assert store.claim(("f",), shape, 1400, half) == (None, False)
    assert len(store) == 2 and store.nbytes == 1304 and list(store._left) == [("f",)]
    monkeypatch.setattr(backend_arrays, "SHARED_BAND_IDLE_S", 0.0)
    third, mine = store.claim(("f",), shape, 1400, rest0)
    assert mine and len(store) == 1 and store.nbytes == 1412
    assert list(store._left) == [("d",), ("e",)]
    store.publish(("f",), third, np.zeros((10, 4, 2)))
    assert store.nbytes == 652
    assert store.claim(("f",), shape, 1400, rest1) == (third, False)
    assert len(store) == 0 and store.nbytes == 0
    # (bands in flight are not dropped)
    in_flight, _ = store.claim(("g",), shape, 1000, half)
    assert store.claim(("h",), shape, 1400, half) == (None, False)
    assert not in_flight.ready.is_set() and len(store) == 1
    # (at most SHARED_BAND_RECORDS records, the oldest dropped first)
    monkeypatch.setattr(backend_arrays, "SHARED_BAND_RECORDS", 2)
    assert store.claim(("i",), shape, 1400, half) == (None, False)
    assert list(store._left) == [("h",), ("i",)]
    store.clear()
    assert len(store) == 0 and store.nbytes == 0 and not store._left
    store.publish(("g",), in_flight, np.zeros((10, 4, 2)))
    assert in_flight.ready.is_set() and len(store) == 0 and store.nbytes == 0


def test_shared_band_ready_once_published(monkeypatch):
    """A band is ready before its publish releases the store's lock: a claim
    that takes its last values once publish has kept it (another thread's,
    which waits for the lock) drops it, and does not leave it kept with no
    value left (which every channel taken since it was kept would not let
    the store drop to make room)."""
    store = backend_arrays._SharedBands(700)
    shape = (4, 2)
    first, last = (slice(0, 2), slice(0, 1)), (slice(2, 4), slice(1, 2))
    claims = []

    class Racing(threading.Event):
        def set(self):
            # (a read in another thread claims the last values: it waits for
            # the lock if publish holds it)
            racer = threading.Thread(
                target=lambda: claims.append(store.claim(("a",), shape, 320, last))
            )
            racer.start()
            racer.join(0.2)
            super().set()
            claims.append(racer)

    class Band(backend_arrays._SharedBand):
        def __init__(self, *args):
            super().__init__(*args)
            self.ready = Racing()

    monkeypatch.setattr(backend_arrays, "_SharedBand", Band)
    band, mine = store.claim(("a",), shape, 320, first)
    assert mine
    for taken in ((slice(0, 2), slice(1, 2)), (slice(2, 4), slice(0, 1))):
        assert store.claim(("a",), shape, 320, taken) == (band, False)
    store.publish(("a",), band, np.zeros(320, dtype=np.uint8))
    claims.pop().join()
    assert claims == [(band, False)] and not band.left.any()
    assert len(store) == 0 and store.nbytes == 0


def test_shared_bands_record_at_most_an_eighth_of_their_bound():
    """The values left that SHARED_BANDS records of bands not kept hold at
    most an eighth of its bound (the oldest dropped first)."""
    store = backend_arrays._SharedBands(800)
    some = (slice(0, 1), slice(0, 1))
    for key in "abcdef":  # (no room: 20 bytes of flags recorded each)
        assert store.claim((key,), (10, 2), 900, some) == (None, False)
    assert list(store._left) == [("b",), ("c",), ("d",), ("e",), ("f",)]
    assert store._left_nbytes == 100
    band, mine = store.claim(("b",), (10, 2), 100, (slice(1, 2), slice(0, 1)))
    assert mine and band.left.sum() == 18 and store._left_nbytes == 80


def test_shared_bands_make_room_of_bands_with_every_channel_needed():
    """To make room, a band of which every channel was needed by a read (it
    waits for reads of other polarizations, if any) is dropped, its values
    left recorded; a band with a channel that no read needed is not."""
    store = backend_arrays._SharedBands(1000)
    pol0 = (slice(0, 4), slice(0, 1))
    values = np.zeros((10, 4, 2), dtype=np.float32)  # (320 bytes)
    every, _ = store.claim(("a",), (4, 2), 320, pol0)
    store.publish(("a",), every, values)
    some, _ = store.claim(("b",), (4, 2), 320, (slice(0, 2), slice(0, 1)))
    store.publish(("b",), some, values.copy())
    third, mine = store.claim(("c",), (4, 2), 400, pol0)
    assert mine and list(store._bands) == [("b",), ("c",)]
    assert list(store._left) == [("a",)]
    assert store._left[("a",)][:, 1].all() and not store._left[("a",)][:, 0].any()
    store.publish(("c",), third, values.copy())
    fourth, mine = store.claim(("d",), (4, 2), 400, pol0)
    assert mine and list(store._bands) == [("b",), ("d",)]
    assert list(store._left) == [("a",), ("c",)]


def test_shared_bands_kept_again_wait_for_the_reads_of_their_channels():
    """A band is dropped to make room once every channel was needed by a read
    since it was kept (or since the reads of a round took every channel): a
    band kept again, of which reads of an earlier round (e.g. the previous
    compute) took some values, or a band still kept for the reads of another
    round, waits for the reads of its channels."""
    store = backend_arrays._SharedBands(1000)
    shape, lo, hi = (4, 2), (slice(0, 2), slice(0, 1)), (slice(2, 4), slice(0, 1))

    def read(key, nbytes):
        band, mine = store.claim(key, shape, nbytes, lo)
        assert mine
        store.publish(key, band, np.zeros(nbytes, dtype=np.uint8))
        assert store.claim(key, shape, nbytes, hi) == (band, False)
        assert band.channels_needed and len(store._bands) == 1
        return band

    # (round 1: polarization 0 of "a", then of "b": "a" dropped to make room,
    # its values of polarization 1 recorded)
    read(("a",), 320)
    read(("b",), 700)
    assert list(store._bands) == [("b",)] and list(store._left) == [("a",)]
    # (round 2: "a" kept again, "b" dropped to make room for it; "a" is not
    # dropped for "c" before the read of its channels 2-3)
    again, mine = store.claim(("a",), shape, 320, lo)
    assert mine and not again.channels_needed and list(store._bands) == [("a",)]
    store.publish(("a",), again, np.zeros(320, dtype=np.uint8))
    assert store.claim(("c",), shape, 700, lo) == (None, False)
    assert store.claim(("a",), shape, 320, hi) == (again, False)
    assert again.channels_needed
    third, mine = store.claim(("c",), shape, 700, lo)
    assert mine and list(store._bands) == [("c",)]
    store.publish(("c",), third, np.zeros(700, dtype=np.uint8))
    # (a band kept through the reads of a round: the next round's reads of
    # some of its channels make it wait for those of the others)
    assert store.claim(("c",), shape, 700, hi) == (third, False)
    assert store.claim(("c",), shape, 700, lo) == (third, False)
    assert not third.channels_needed
    assert store.claim(("d",), shape, 700, lo) == (None, False)
    assert store.claim(("c",), shape, 700, hi) == (third, False)
    assert third.channels_needed


@pytest.mark.skipif(BACKEND != "arcae", reason="bands are shared with arcae")
@pytest.mark.parametrize("call_bytes", [None, 0])
def test_shared_bands_are_kept_as_their_own_arrays(backend_ms, monkeypatch, call_bytes):
    """Each band of tiles that a read is the first to need is read in its own
    call (every polarization) from SHARED_BAND_CALL_BYTES, the smaller ones
    in one call and kept as copies: no band's values are a view of an array
    that holds other values, which the store, counting the bytes of each
    band's values, would hold uncounted. A band dropped once every value was
    needed frees its values."""
    if call_bytes is not None:
        monkeypatch.setattr(backend_arrays, "SHARED_BAND_CALL_BYTES", call_bytes)
    lazy, reference, _ = lazy_and_reference(backend_ms("narrow_tiles"), 0)
    calls = _read_run_cells_calls(monkeypatch)
    store = backend_arrays.SHARED_BANDS
    variable, expected = lazy["VISIBILITY"], reference["VISIBILITY"]
    # (tiles of 3 channels: channels 2-7 are parts of the bands from 0, 3
    # and 6 (of 14,400 bytes), each read whole by the read of polarization 0)
    spans = [(0, 9)] if call_bytes is None else [(0, 3), (3, 6), (6, 9)]
    for pol in (0, 1):
        sel = {"frequency": slice(2, 8), "polarization": slice(pol, pol + 1)}
        assert_same_values(variable.isel(sel).values, expected.isel(sel).values)
        if pol == 0:
            assert sorted((c.start, c.stop) for _, _, c, _, _ in calls) == spans
            assert all(pols == slice(0, 2) for _, _, _, pols, _ in calls), calls
            assert len(store) == 3 and _hold_only_their_values(store)
            band_bytes = store.nbytes // 3
    # (the band from 3 dropped: every value was needed; the others wait for
    # reads of their channels 0-1 and 8)
    assert len(calls) == len(spans) and len(store) == 2
    assert store.nbytes == 2 * band_bytes


@pytest.mark.skipif(BACKEND != "arcae", reason="bands are shared with arcae")
@pytest.mark.parametrize("call_bytes", [None, 0])
def test_shared_band_is_kept_apart_from_own_values(backend_ms, monkeypatch, call_bytes):
    """A band that a read claims is read with the read's own values next to
    it and kept as a copy, or from SHARED_BAND_CALL_BYTES in its own call:
    the store holds the values of the band, not a view of an array that also
    holds the others."""
    if call_bytes is not None:
        monkeypatch.setattr(backend_arrays, "SHARED_BAND_CALL_BYTES", call_bytes)
    lazy, reference, _ = lazy_and_reference(backend_ms("narrow_tiles"), 0)
    calls = _read_run_cells_calls(monkeypatch)
    store = backend_arrays.SHARED_BANDS
    variable, expected = lazy["VISIBILITY"], reference["VISIBILITY"]
    # (tiles of 3 channels: the read claims the band from 0, of which it
    # needs channel 2, and needs every value of the bands from 3 and 6)
    sel = {"frequency": slice(2, 9)}
    assert_same_values(variable.isel(sel).values, expected.isel(sel).values)
    spans = sorted((chan.start, chan.stop, nrow) for _, nrow, chan, _, _ in calls)
    expected_spans = [(0, 9)] if call_bytes is None else [(0, 3), (3, 9)]
    assert [span[:2] for span in spans] == expected_spans, calls
    band_bytes = spans[0][2] * 3 * 2 * variable.dtype.itemsize
    assert len(store) == 1 and _hold_only_their_values(store)
    assert store.nbytes == band_bytes + 6 + 3  # (with its flags)


def test_shared_bands_idle_are_dropped(monkeypatch):
    """A band that no read used for SHARED_BAND_IDLE_S is dropped by a timer
    (its values left recorded), so that the bands of reads whose other
    values are never read do not stay; the timer stops once no band is kept,
    and clear stops it."""
    monkeypatch.setattr(backend_arrays, "SHARED_BAND_IDLE_S", 0.05)
    store = backend_arrays._SharedBands(2000)
    band, _ = store.claim(("a",), (4, 2), 320, (slice(0, 4), slice(0, 1)))
    store.publish(("a",), band, np.zeros((10, 4, 2)))
    assert len(store) == 1 and store._timer is not None
    deadline = time.monotonic() + 10
    while store._timer is not None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert store._timer is None
    assert len(store) == 0 and store.nbytes == 0 and list(store._left) == [("a",)]
    band, _ = store.claim(("b",), (4, 2), 320, (slice(0, 4), slice(0, 1)))
    store.publish(("b",), band, np.zeros((10, 4, 2)))
    timer = store._timer
    store.clear()
    timer.join(10)
    assert not timer.is_alive() and store._timer is None and len(store) == 0


def _read_run_cells_calls(monkeypatch):
    """The calls of read_run_cells by backend_arrays (row0, nrow, channels,
    polarizations, thread), recorded."""
    calls = []
    read_run_cells = backend_arrays.read_run_cells

    def spy(table, col, row0, nrow, chan, pol):
        calls.append((row0, nrow, chan, pol, threading.get_ident()))
        return read_run_cells(table, col, row0, nrow, chan, pol)

    monkeypatch.setattr(backend_arrays, "read_run_cells", spy)
    return calls


def _holds_only_its_values(values: np.ndarray) -> bool:
    """Whether ``values`` holds no bytes but its own: an array of its own or a
    view of all of one (SHARED_BANDS counts the bytes of each band's values)."""
    base = values
    while isinstance(base.base, np.ndarray):
        base = base.base
    return base.nbytes == values.nbytes


def _hold_only_their_values(store) -> bool:
    """Whether the values of every band that ``store`` keeps hold only their
    own bytes (``_holds_only_its_values``)."""
    return all(_holds_only_its_values(band.values) for band in store._bands.values())


# (partitions of "narrow_tiles": 0 and 1 SPW 0, 16 channels; 2 and 3 SPW 1,
# 24 decreasing channels)
@pytest.mark.parametrize("idx", [0, 3])
@pytest.mark.parametrize(
    "chunks",
    [
        {"frequency": 2, "polarization": 1},
        {"frequency": 4, "polarization": 2},
        {"frequency": 5, "polarization": 1, "time": 7},
        {"frequency": 7, "polarization": 2, "time": 11},
    ],
)
@pytest.mark.parametrize("scheduler", ["threads", "synchronous"])
def test_shared_band_reads_equal_the_converter_reads(
    backend_ms, monkeypatch, idx, chunks, scheduler
):
    """
    Dask chunks of channels across tiles (of 3, 5 and 4 channels) and of one
    polarization give the values the converter reads, bit for bit. With
    arcae, the chunks' reads share the bands of tiles of a run of rows
    (SHARED_BANDS): each band is read once (every polarization), with the
    bands of which a read takes every value, and the reads of its other
    values take them from it; none is left once all are taken. Tiles of one
    polarization (WEIGHT_SPECTRUM), tiles of all channels (MODEL_DATA) for
    more than a quarter of the partition's rows, and rows of a chunk that
    are not one run, are read by each chunk.
    """
    lazy, reference, _ = lazy_and_reference(backend_ms("narrow_tiles"), idx)
    calls = _read_run_cells_calls(monkeypatch)
    shared = []
    read_shared = MSv2MainColumnArray._read_shared

    def spy(self, *args):
        shared.append(self.col)
        return read_shared(self, *args)

    monkeypatch.setattr(MSv2MainColumnArray, "_read_shared", spy)
    names = ("VISIBILITY", "VISIBILITY_CORRECTED", "FLAG", "WEIGHT_CORRECTED")
    for name in names + ("VISIBILITY_MODEL",):
        calls.clear()
        shared.clear()
        variable = lazy[name]
        array = variable._data.array
        with dask.config.set(scheduler=scheduler, num_workers=4):
            got = variable.chunk(chunks).values
        assert_same_values(got, reference[name].values, f"{name} {chunks}")
        assert len(backend_arrays.SHARED_BANDS) == 0, name
        assert not backend_arrays.SHARED_BANDS._left, name
        tile_channels, n_chan = array.tiling.channels, array.cell_shape[0]
        if (
            BACKEND != "arcae"
            or not array.tiling.all_pols
            or not 0 < tile_channels < n_chan
        ):
            assert not shared and not calls, name
            continue
        # (tiles of 3 channels: chunks of 2 and 4 channels across them; the
        # time chunks of "narrow_tiles" do not hold runs of rows)
        if "time" not in chunks and (chunks["polarization"] == 1 or tile_channels == 3):
            assert shared, name
        bands = collections.Counter()
        for row0, nrow, chan, pol, _ in calls:
            assert pol == slice(0, 2) and chan.start % tile_channels == 0, (name, chan)
            assert chan.stop % tile_channels == 0 or chan.stop == n_chan, (name, chan)
            bands.update(
                (row0, nrow, lo) for lo in range(chan.start, chan.stop, tile_channels)
            )
        assert set(bands.values()) <= {1}, (name, bands)


# (partitions of "dense": 0 and 2 of 16 channels, 2 of decreasing frequencies)
@pytest.mark.skipif(BACKEND != "arcae", reason="bands are shared with arcae")
@pytest.mark.parametrize("idx", [0, 2])
def test_whole_cell_bands_of_time_chunks_read_once(backend_ms, monkeypatch, idx):
    """Tiles of every channel: the chunks of channels and polarizations of a
    block of times of at most a quarter of the partition's rows share one
    band of its whole cells, read in one call; the last chunk of channels of
    the MSv4 (fewer than an eighth of them) takes its part, so that none is
    left. The chunks of larger blocks read their own values."""
    lazy, reference, _ = lazy_and_reference(backend_ms("dense"), idx)
    calls = _read_run_cells_calls(monkeypatch)
    for name in ("VISIBILITY", "VISIBILITY_CORRECTED"):
        variable, expected = lazy[name], reference[name]
        array = variable._data.array
        n_chan, n_pol = array.cell_shape
        assert array.tiling.all_pols and array.tiling.channels == n_chan, name
        assert array.reverse_channels == (idx == 2), name
        calls.clear()
        # (blocks of 50 of the 300 rows; chunks of 5, 5, 5 and 1 channels)
        with dask.config.set(scheduler="threads", num_workers=4):
            got = variable.chunk({"time": 5, "frequency": 5, "polarization": 1}).values
        assert_same_values(got, expected.values, name)
        assert {(chan, pol) for _, _, chan, pol, _ in calls} == {
            (slice(0, n_chan), slice(0, n_pol))
        }, name
        blocks = collections.Counter((row0, nrow) for row0, nrow, _, _, _ in calls)
        assert len(blocks) == 6 and set(blocks.values()) == {1}, (name, blocks)
        assert len(backend_arrays.SHARED_BANDS) == 0, name
        assert not backend_arrays.SHARED_BANDS._left, name
        calls.clear()
        # (blocks of 100 rows)
        with dask.config.set(scheduler="threads", num_workers=4):
            got = variable.chunk({"time": 10, "frequency": 5, "polarization": 1}).values
        assert_same_values(got, expected.values, name)
        assert not calls, name


@pytest.mark.skipif(BACKEND != "arcae", reason="bands are shared with arcae")
@pytest.mark.parametrize("idx", [0, 2])
def test_few_channels_of_time_chunks_read_alone(backend_ms, monkeypatch, idx):
    """Tiles of every channel: the reads of the time chunks of a selection of
    fewer than an eighth of the channels, not the last ones of the MSv4,
    read their own channels (every polarization) and keep no band of whole
    cells, whose other channels no read would take."""
    lazy, reference, _ = lazy_and_reference(backend_ms("dense"), idx)
    calls = _read_run_cells_calls(monkeypatch)
    runs = []
    read_run = MSv2MainColumnArray._read_run

    def spy(self, table, plan, grid, ranges, *args):
        done = read_run(self, table, plan, grid, ranges, *args)
        runs.append((ranges[0], done))
        return done

    monkeypatch.setattr(MSv2MainColumnArray, "_read_run", spy)
    sel = {"frequency": slice(3, 4)}
    variable = lazy["VISIBILITY"].isel(sel)
    with dask.config.set(scheduler="threads", num_workers=4):
        got = variable.chunk({"time": 5, "polarization": 1}).values
    assert_same_values(got, reference["VISIBILITY"].isel(sel).values)
    # (6 blocks of 50 rows x 2 polarizations; channel 3 of the MSv4 is
    # channel 12 of the MSv2 in partition 2)
    channel = 12 if idx == 2 else 3
    assert runs == [((channel, channel + 1), True)] * 12 and not calls
    assert len(backend_arrays.SHARED_BANDS) == 0


@pytest.mark.skipif(BACKEND != "arcae", reason="bands are shared with arcae")
@pytest.mark.parametrize("idx", [0, 2])
def test_every_channel_of_time_chunks_read_alone(backend_ms, monkeypatch, idx):
    """Tiles of every channel: the reads of the time chunks of every channel
    and fewer polarizations (a selection of one polarization) read their own
    values and keep no band of whole cells, whose other polarizations no
    read would take."""
    lazy, reference, _ = lazy_and_reference(backend_ms("dense"), idx)
    calls = _read_run_cells_calls(monkeypatch)
    runs = []
    read_run = MSv2MainColumnArray._read_run

    def spy(self, table, plan, grid, ranges, *args):
        done = read_run(self, table, plan, grid, ranges, *args)
        runs.append((ranges, done))
        return done

    monkeypatch.setattr(MSv2MainColumnArray, "_read_run", spy)
    sel = {"polarization": slice(0, 1)}
    variable = lazy["VISIBILITY"].isel(sel)
    n_chan = variable._data.array.cell_shape[0]
    with dask.config.set(scheduler="threads", num_workers=4):
        got = variable.chunk({"time": 5}).values
    assert_same_values(got, reference["VISIBILITY"].isel(sel).values)
    # (6 blocks of 50 rows)
    assert runs == [(((0, n_chan), (0, 1)), True)] * 6 and not calls
    assert len(backend_arrays.SHARED_BANDS) == 0


@pytest.mark.skipif(BACKEND != "arcae", reason="bands are shared with arcae")
def test_whole_cell_bands_hold_at_most_getcol_max_bytes(backend_ms, monkeypatch):
    """Tiles of every channel: the chunks of channels and polarizations of a
    block of times share its whole cells only while they hold at most
    GETCOL_MAX_BYTES; beyond, each reads its own values."""
    lazy, reference, _ = lazy_and_reference(backend_ms("dense"), 0)
    calls = _read_run_cells_calls(monkeypatch)
    variable, expected = lazy["VISIBILITY"], reference["VISIBILITY"]
    array = variable._data.array
    n_chan, n_pol = array.cell_shape
    # (the whole cells of a block of 50 rows)
    band = 50 * n_chan * n_pol * array.grid_dtype.itemsize
    for limit, shared in ((band, True), (band - 1, False)):
        monkeypatch.setattr(backend_arrays, "GETCOL_MAX_BYTES", limit)
        calls.clear()
        with dask.config.set(scheduler="threads", num_workers=4):
            got = variable.chunk({"time": 5, "frequency": 5, "polarization": 1}).values
        assert_same_values(got, expected.values, limit)
        assert bool(calls) == shared, limit
        assert len(backend_arrays.SHARED_BANDS) == 0, limit


@pytest.mark.skipif(BACKEND != "arcae", reason="bands are shared with arcae")
@pytest.mark.parametrize("call_bytes", [None, 0])
@pytest.mark.parametrize("outcome", ["waits", "times out", "read fails"])
def test_shared_band_in_flight(backend_ms, monkeypatch, outcome, call_bytes):
    """A read that needs a band of tiles that another read is reading waits
    for it and takes its values; after SHARED_BAND_WAIT_S, or if that read
    fails, it reads its own values (the same)."""
    if call_bytes is not None:
        monkeypatch.setattr(backend_arrays, "SHARED_BAND_CALL_BYTES", call_bytes)
    lazy, reference, _ = lazy_and_reference(backend_ms("narrow_tiles"), 0)
    variable = lazy["VISIBILITY"].isel(frequency=slice(3, 9))
    calls = _read_run_cells_calls(monkeypatch)
    read_run_cells = backend_arrays.read_run_cells
    waiting, first = threading.Event(), threading.Event()
    timeout = 0.05 if outcome == "times out" else 30

    class Recording(threading.Event):
        def wait(self, timeout=None):
            waiting.set()
            return super().wait(timeout)

    class Band(backend_arrays._SharedBand):
        def __init__(self, *args):
            super().__init__(*args)
            self.ready = Recording()

    def blocking(*args):
        if not first.is_set():  # (the first read: until the other waits)
            first.set()
            assert waiting.wait(30)
            if outcome == "times out":
                time.sleep(10 * timeout)
            elif outcome == "read fails":
                raise RuntimeError("simulated read failure")
        return read_run_cells(*args)

    monkeypatch.setattr(backend_arrays, "_SharedBand", Band)
    monkeypatch.setattr(backend_arrays, "SHARED_BAND_WAIT_S", timeout)
    monkeypatch.setattr(backend_arrays, "read_run_cells", blocking)
    results = {}

    def read(pol):
        try:
            results[pol] = variable.isel(polarization=slice(pol, pol + 1)).values
        except MSv2ReadError as exc:
            results[pol] = exc

    threads = [threading.Thread(target=read, args=(0,))]
    threads[0].start()
    assert first.wait(30)
    threads.append(threading.Thread(target=read, args=(1,)))
    threads[1].start()
    for thread in threads:
        thread.join(60)
    expected = reference["VISIBILITY"].isel(frequency=slice(3, 9)).values
    if outcome == "read fails":
        assert isinstance(results[0], MSv2ReadError)
    else:
        assert_same_values(results[0], expected[..., :1])
    assert_same_values(results[1], expected[..., 1:])
    # (tiles of 3 channels: channels 3-8 are the bands from 3 and 6 (of
    # 14,400 bytes), read by the first read in one call, or one call each
    # from SHARED_BAND_CALL_BYTES 0, every polarization; after the timeouts,
    # or the failure of its first call (not recorded), the second reads its
    # values of each band itself)
    starts = sorted(chan.start for _, _, chan, _, _ in calls)
    own = {"waits": [], "times out": [3, 6], "read fails": [3, 6]}[outcome]
    first_read = (
        [] if outcome == "read fails" else [3] if call_bytes is None else [3, 6]
    )
    assert starts == sorted(first_read + own), calls
    assert len(backend_arrays.SHARED_BANDS) == 0


@pytest.mark.skipif(BACKEND != "arcae", reason="bands are shared with arcae")
def test_shared_band_read_fails_after_another_was_published(backend_ms, monkeypatch):
    """A read whose call of a band fails after it published another band
    publishes only the failed one as failed: a read waiting for it reads its
    own values, the published band stays kept for the reads of its other
    values, and the store holds no bytes once they took them."""
    monkeypatch.setattr(backend_arrays, "SHARED_BAND_CALL_BYTES", 0)
    lazy, reference, _ = lazy_and_reference(backend_ms("narrow_tiles"), 0)
    variable = lazy["VISIBILITY"].isel(frequency=slice(3, 9))
    expected = reference["VISIBILITY"].isel(frequency=slice(3, 9)).values
    calls = _read_run_cells_calls(monkeypatch)
    read_run_cells = backend_arrays.read_run_cells
    store = backend_arrays.SHARED_BANDS
    waiting, failed = threading.Event(), threading.Event()

    class Recording(threading.Event):
        def wait(self, timeout=None):
            waiting.set()
            return super().wait(timeout)

    class Band(backend_arrays._SharedBand):
        def __init__(self, *args):
            super().__init__(*args)
            self.ready = Recording()

    def failing(*args):
        # (the first read's call of the band from 6, once the other waits)
        if len(calls) == 1 and not failed.is_set():
            failed.set()
            assert waiting.wait(30)
            raise RuntimeError("simulated read failure")
        return read_run_cells(*args)

    monkeypatch.setattr(backend_arrays, "_SharedBand", Band)
    monkeypatch.setattr(backend_arrays, "read_run_cells", failing)
    results = {}

    def read(name, sel):
        try:
            results[name] = variable.isel(sel).values
        except MSv2ReadError as exc:
            results[name] = exc

    # (tiles of 3 channels: the first read claims the bands from 3 and 6, the
    # second waits for the one from 6)
    first = {"polarization": slice(0, 1)}
    second = {"frequency": slice(3, 6), "polarization": slice(1, 2)}
    threads = [threading.Thread(target=read, args=("first", first))]
    threads[0].start()
    deadline = time.monotonic() + 30
    while not calls and time.monotonic() < deadline:
        time.sleep(0.001)
    threads.append(threading.Thread(target=read, args=("second", second)))
    threads[1].start()
    for thread in threads:
        thread.join(60)
    assert isinstance(results["first"], MSv2ReadError) and failed.is_set()
    assert_same_values(results["second"], expected[:, :, 3:6, 1:2])
    assert sorted(chan.start for _, _, chan, _, _ in calls) == [3, 6], calls
    assert len(store) == 1
    # (the other values of the band from 3, taken from it)
    sel = {"frequency": slice(0, 3), "polarization": slice(1, 2)}
    assert_same_values(variable.isel(sel).values, expected[:, :, 0:3, 1:2])
    assert len(calls) == 2, calls
    assert len(store) == 0 and store.nbytes == 0


@pytest.mark.skipif(BACKEND != "arcae", reason="bands are shared with arcae")
def test_shared_band_reads_without_room(backend_ms, monkeypatch):
    """A read that SHARED_BANDS has no room for the bands of reads its own
    channels (every polarization) in one call, as without the store: the
    values of the converter."""
    lazy, reference, _ = lazy_and_reference(backend_ms("narrow_tiles"), 0)
    calls = _read_run_cells_calls(monkeypatch)
    monkeypatch.setattr(backend_arrays.SHARED_BANDS, "max_bytes", 1)
    with dask.config.set(scheduler="threads", num_workers=4):
        got = lazy["VISIBILITY"].chunk({"frequency": 2, "polarization": 1}).values
    assert_same_values(got, reference["VISIBILITY"].values)
    # (8 chunks of 2 of the 16 channels per polarization, each read in one call)
    assert len(calls) == 16 and len(backend_arrays.SHARED_BANDS) == 0
    assert not backend_arrays.SHARED_BANDS._left
    for _, _, chan, pol, _ in calls:
        assert chan.stop - chan.start == 2 and pol == slice(0, 2), calls


@tile_cache_bounds
def test_channel_sliced_reads_bound_the_tile_cache(backend_ms, monkeypatch):
    """A channel-sliced read bounds the column's tile cache
    (setmaxcachesize, MiB) to twice the tiles of its bands for the rows of a
    tile, at least CHANNEL_SLICE_MIN_CACHE_MIB, and sets the maximum before
    (getdmprop) again when it ends; its time sub-blocks are sized on the
    read channels; without sliced reads (casatools) whole cells are read."""
    lazy, reference, _ = lazy_and_reference(backend_ms("narrow_tiles"), 0)
    open_table_ro = backend_arrays.open_table_ro
    calls = []

    class Recording(GetcolOnlyTable):
        hidden = ()

        def __getattr__(self, name):
            if name in self.hidden:
                raise AttributeError(name)
            if name == "setmaxcachesize":
                return lambda col, size: calls.append((col, size))
            return getattr(self._table, name)

    @contextlib.contextmanager
    def recording(path):
        with open_table_ro(path) as table:
            yield Recording(table)

    monkeypatch.setattr(backend_arrays, "open_table_ro", recording)
    variable, array = lazy["VISIBILITY"], lazy["VISIBILITY"]._data.array
    sel = {"frequency": slice(2, 7)}  # in tiles [0, 3) and [3, 6) and [6, 9)
    assert_same_values(
        variable.isel(sel).values, reference["VISIBILITY"].isel(sel).values
    )
    # (the maximum before: none, 0)
    assert calls == [("DATA", backend_arrays.CHANNEL_SLICE_MIN_CACHE_MIB), ("DATA", 0)]
    array.tiling = dataclasses.replace(array.tiling, band_bytes=7 * 2**20)
    calls.clear()
    variable.isel(sel).values  # noqa: B018
    assert calls == [("DATA", 42), ("DATA", 0)]  # 3 bands: 2 x 3 x 7 MiB
    assert array._channel_cache_mib(0, 3) == 16 and array._channel_cache_mib(0, 9) == 42
    assert array._channel_cache_mib(2, 7) == 42 and array._channel_cache_mib(3, 6) == 16
    assert len(backend_arrays.TILE_CACHE_BOUNDS) == 0
    # sub-blocks of the read channels (5 of 16): 3 times of all baselines each,
    # where whole cells would give 1
    ranges = ((2, 7), (0, 2))
    assert array._cell_bytes(ranges) == 5 * 2 * 8 * 2
    assert array._cell_bytes(((2, 7), (1, 2))) == 5 * 8 * 2
    assert array._cell_bytes() == 16 * 2 * 8 * 2
    n_times, n_baselines = variable.sizes["time"], variable.sizes["baseline_id"]
    monkeypatch.setattr(
        backend_arrays, "SUB_BLOCK_BYTES", 3 * n_baselines * array._cell_bytes(ranges)
    )
    steps = []
    select_outer = backend_arrays.PartitionIndex.select_outer

    def spy_select(self, times, *args, **kwargs):
        steps.append(times.size)
        return select_outer(self, times, *args, **kwargs)

    monkeypatch.setattr(backend_arrays.PartitionIndex, "select_outer", spy_select)
    assert_same_values(
        variable.isel(sel).values, reference["VISIBILITY"].isel(sel).values
    )
    assert steps == [3] * (n_times // 3) + [n_times % 3] * bool(n_times % 3)
    monkeypatch.setattr(backend_arrays.PartitionIndex, "select_outer", select_outer)
    monkeypatch.setattr(backend_arrays, "SUB_BLOCK_BYTES", 128 * 2**20)
    # without in-place reads or the arcae shim's getcolrows (casatools): whole
    # cells
    Recording.hidden = ("getcolnp", "getcolslicenp", "selectrows")
    calls.clear()
    sliced = []
    read_rows_to_grid = backend_arrays.read_rows_to_grid

    def spy(table, col, plan, grid, *args, **kwargs):
        sliced.append(kwargs.get("chan"))
        return read_rows_to_grid(table, col, plan, grid, *args, **kwargs)

    monkeypatch.setattr(backend_arrays, "read_rows_to_grid", spy)
    for name in ("VISIBILITY", "FLAG", "WEIGHT"):
        assert_same_values(
            lazy[name].isel(sel).values, reference[name].isel(sel).values, name
        )
    assert calls == [] and sliced == []


@tile_cache_bounds
def test_channel_sliced_reads_set_the_tile_cache_bound_back(backend_ms, monkeypatch):
    """
    A channel-sliced read bounds the column's tile cache only while it
    reads. python-casacore shares one table object per table in a process:
    a handle of MAIN held open (here with a maximum of its own, 3 MiB) sees
    the bound during the read and its own maximum again after it. Reads of
    a column under way at once (nested here) keep the largest of their
    bounds until the last one ends, which sets the maximum before again.
    """
    from xradio.measurement_set._utils._msv2._tables.table_query import (
        open_table_ro,
    )

    msname = backend_ms("narrow_tiles")
    lazy, reference, _ = lazy_and_reference(msname, 0)
    seen = []
    read_rows_to_grid = backend_arrays.read_rows_to_grid

    def spy(table, col, plan, grid, *args, **kwargs):
        seen.append(table.getdmprop(col)["MaxCacheSize"])
        return read_rows_to_grid(table, col, plan, grid, *args, **kwargs)

    monkeypatch.setattr(backend_arrays, "read_rows_to_grid", spy)
    bounds = backend_arrays.TILE_CACHE_BOUNDS
    sel = {"frequency": slice(2, 7)}
    with open_table_ro(msname) as handle:
        handle.setmaxcachesize("DATA", 3)
        assert_same_values(
            lazy["VISIBILITY"].isel(sel).values,
            reference["VISIBILITY"].isel(sel).values,
        )
        assert seen and set(seen) == {backend_arrays.CHANNEL_SLICE_MIN_CACHE_MIB}
        assert handle.getdmprop("DATA")["MaxCacheSize"] == 3
        assert len(bounds) == 0
        with bounds.bounded(handle, msname, "DATA", 16):
            with bounds.bounded(handle, msname, "DATA", 42):
                assert handle.getdmprop("DATA")["MaxCacheSize"] == 42
            assert handle.getdmprop("DATA")["MaxCacheSize"] == 16
            with pytest.raises(ValueError):
                with bounds.bounded(handle, msname, "DATA", 8):
                    assert handle.getdmprop("DATA")["MaxCacheSize"] == 16
                    raise ValueError("a read that fails")
            assert handle.getdmprop("DATA")["MaxCacheSize"] == 16
        assert handle.getdmprop("DATA")["MaxCacheSize"] == 3
        assert len(bounds) == 0
        handle.setmaxcachesize("DATA", 0)


# The data manager of the columns of shared_dm_narrow_tiles, its columns and
# its tiles (Fortran order: pol, chan, rows)
SHARED_DM = "TiledShared"
SHARED_DM_COLUMNS = ("DATA", "CORRECTED_DATA", "FLAG")
SHARED_DM_TILE_SHAPE = (2, 3, 7)


@pytest.fixture(scope="module")
def shared_dm_narrow_tiles(backend_ms, tmp_path_factory):
    """A deep copy of the "dense" MS whose DATA, CORRECTED_DATA and FLAG are
    in one TiledShapeStMan (SHARED_DM, as DATA and FLAG of some MSs of the
    test corpus), in tiles of 3 of the 16 channels: one tile cache for the
    three columns."""
    tables = pytest.importorskip(
        "casacore.tables", reason="the copy needs python-casacore's copy(dminfo=)"
    )

    base = tmp_path_factory.mktemp("shared_dm")
    msname = str(base / "shared_dm.ms")
    with tables.table(backend_ms("dense"), ack=False) as main_tb:
        dminfo = {}
        for info in main_tb.getdminfo().values():
            columns = [c for c in info["COLUMNS"] if c not in SHARED_DM_COLUMNS]
            if columns:
                dminfo[f"*{len(dminfo) + 1}"] = dict(info, COLUMNS=columns)
        dminfo[f"*{len(dminfo) + 1}"] = {
            "TYPE": "TiledShapeStMan",
            "NAME": SHARED_DM,
            "SPEC": {"DEFAULTTILESHAPE": np.array(SHARED_DM_TILE_SHAPE, np.int32)},
            "COLUMNS": list(SHARED_DM_COLUMNS),
        }
        main_tb.copy(msname, deep=True, valuecopy=True, dminfo=dminfo).close()
    yield msname
    shutil.rmtree(base, ignore_errors=True)


@tile_cache_bounds
def test_channel_sliced_reads_bound_the_tile_cache_of_the_data_manager(
    shared_dm_narrow_tiles, monkeypatch
):
    """
    casacore keeps one tile cache per tiled data manager, which
    setmaxcachesize of any of its columns bounds. Reads of two columns of one
    data manager under way at once (DATA and FLAG, here interleaved: the
    first ends while the second still reads) keep the largest of their
    bounds until the last one ends, whatever its column, which sets the
    maximum before (here 3 MiB, of a handle held open) again: the bound is
    never lifted while one of them reads, and none is left after them. Also
    with dask threads reading VISIBILITY and FLAG one channel at a time.
    """
    from casacore import tables

    from xradio.measurement_set._utils._msv2._tables.table_query import (
        open_table_ro,
    )

    msname = shared_dm_narrow_tiles
    with tables.table(msname, ack=False) as main_tb:
        for col in SHARED_DM_COLUMNS:
            assert main_tb.getdminfo(col)["NAME"] == SHARED_DM
    lazy, reference, _ = lazy_and_reference(msname, 0)
    for name in ("VISIBILITY", "VISIBILITY_CORRECTED", "FLAG"):
        array = lazy[name]._data.array
        assert (array.tiling.channels, array.tiling.dm_name) == (3, SHARED_DM), name
        sel = {"frequency": slice(4, 9)}
        assert_same_values(
            lazy[name].isel(sel).values, reference[name].isel(sel).values, name
        )

    bounds = backend_arrays.TILE_CACHE_BOUNDS
    with open_table_ro(msname) as handle:
        handle.setmaxcachesize("DATA", 3)
        assert handle.getdmprop("FLAG")["MaxCacheSize"] == 3  # (one cache)
        data = bounds.bounded(handle, msname, "DATA", 16, SHARED_DM)
        flag = bounds.bounded(handle, msname, "FLAG", 42, SHARED_DM)
        data.__enter__()
        assert handle.getdmprop("FLAG")["MaxCacheSize"] == 16
        flag.__enter__()
        assert handle.getdmprop("DATA")["MaxCacheSize"] == 42
        data.__exit__(None, None, None)  # (FLAG still reads)
        assert handle.getdmprop("FLAG")["MaxCacheSize"] == 42
        assert len(bounds) == 1
        flag.__exit__(None, None, None)
        assert handle.getdmprop("DATA")["MaxCacheSize"] == 3
        assert len(bounds) == 0

        # dask threads: one-channel reads of both variables at once
        seen = []
        read_rows_to_grid = backend_arrays.read_rows_to_grid

        def spy(table, col, plan, grid, *args, **kwargs):
            seen.append(table.getdmprop(col)["MaxCacheSize"])
            return read_rows_to_grid(table, col, plan, grid, *args, **kwargs)

        monkeypatch.setattr(backend_arrays, "read_rows_to_grid", spy)
        n_chan = lazy["FLAG"].sizes["frequency"]
        names = ("VISIBILITY", "FLAG")
        selections = [
            lazy[name].isel(frequency=slice(k, k + 1)).chunk({"time": 10})
            for k in range(n_chan)
            for name in names
        ]
        values = dask.compute(*selections, scheduler="threads", num_workers=4)
        for k in range(n_chan):
            for j, name in enumerate(names):
                assert_same_values(
                    np.asarray(values[2 * k + j]),
                    reference[name].isel(frequency=slice(k, k + 1)).values,
                    (name, k),
                )
        assert len(seen) >= 2 * n_chan
        assert min(seen) >= backend_arrays.CHANNEL_SLICE_MIN_CACHE_MIB
        assert handle.getdmprop("FLAG")["MaxCacheSize"] == 3
        assert len(bounds) == 0
        handle.setmaxcachesize("DATA", 0)


def _interleaved_order(first: list, second: list) -> np.ndarray:
    """
    An order of two lists of rows (each kept in its order) in which runs of
    8 rows of one are separated by single rows of the other: 8 rows of
    ``first`` and 1 of ``second`` for the first half of ``first`` (the gaps
    of the runs of its first rows are bridgeable), then 8 of ``second`` and
    1 of ``first``, then the rows left.
    """
    first, second = list(first), list(second)
    half = len(first) // 2
    order = []
    while len(order) < half + half // 8 and first:
        order += first[:8] + second[:1]
        del first[:8], second[:1]
    while second and first:
        order += second[:8] + first[:1]
        del second[:8], first[:1]
    return np.array(order + first + second, dtype=np.int64)


@pytest.fixture(scope="module")
def interleaved_narrow_tiles(backend_ms, tmp_path_factory):
    """
    Deep copies of the "narrow_tiles" MS (the tiling of the copies is that
    of the original) with their rows in an _interleaved_order:

    - "two_shapes": the rows of SPW 0 (16 channels) and SPW 1 (24): the
      rows of a partition interleave with rows of another cell shape;
    - "one_shape": the rows of SPW 0 only (DDIs 0 and 1, other partitions
      of cells of one shape), interleaved.
    """
    tables = pytest.importorskip(
        "casacore.tables", reason="the copies need python-casacore's selectrows"
    )

    msname = backend_ms("narrow_tiles")
    base = tmp_path_factory.mktemp("interleaved")
    with (
        tables.table(os.path.join(msname, "DATA_DESCRIPTION"), ack=False) as dd_tb,
        tables.table(msname, ack=False) as main_tb,
    ):
        ddi = main_tb.getcol("DATA_DESC_ID")
        spw = dd_tb.getcol("SPECTRAL_WINDOW_ID")[ddi]
        orders = {
            "two_shapes": _interleaved_order(
                np.flatnonzero(spw == 0), np.flatnonzero(spw == 1)
            ),
            "one_shape": _interleaved_order(
                np.flatnonzero(ddi == 0), np.flatnonzero(ddi == 1)
            ),
        }
        paths = {}
        for kind, order in orders.items():
            paths[kind] = str(base / f"{kind}.ms")
            ordered = main_tb.selectrows(order)
            ordered.copy(paths[kind], deep=True, valuecopy=True).close()
            ordered.close()
    yield paths
    shutil.rmtree(base, ignore_errors=True)


@pytest.mark.parametrize(
    "kind, idx",
    [("two_shapes", 0), ("two_shapes", 1), ("two_shapes", 3), ("one_shape", 0)],
)
def test_channel_sliced_reads_of_interleaved_rows(
    interleaved_narrow_tiles, monkeypatch, kind, idx
):
    """
    Channel-sliced reads of partitions whose rows interleave with rows of
    other partitions, in one time sub-block and in several (SUB_BLOCK_BYTES
    lowered: one time each, and a few), give the values the converter
    reads, bit for bit. In a column of one cell shape, read_rows_to_grid
    bridges the gaps of single rows of other partitions; in a column with
    cells of another shape (where casacore reads a range of channels beyond
    a smaller cell without an error), it reads the partition's rows only
    (runs, or selectrows). arcae (no selectrows: getcolrows) bridges no gap
    in a column without a fixed cell shape.
    """
    msname = interleaved_narrow_tiles[kind]
    lazy, reference, _ = lazy_and_reference(msname, idx)
    stats = {}
    read_rows_to_grid = backend_arrays.read_rows_to_grid

    def spy(table, col, plan, grid, *args, **kwargs):
        return read_rows_to_grid(table, col, plan, grid, *args, stats=stats, **kwargs)

    monkeypatch.setattr(backend_arrays, "read_rows_to_grid", spy)
    steps = []
    select_outer = backend_arrays.PartitionIndex.select_outer

    def spy_select(self, times, *args, **kwargs):
        steps.append(times.size)
        return select_outer(self, times, *args, **kwargs)

    monkeypatch.setattr(backend_arrays.PartitionIndex, "select_outer", spy_select)
    names = ("VISIBILITY", "VISIBILITY_CORRECTED", "FLAG", "WEIGHT_CORRECTED")
    for name in names:
        array = lazy[name]._data.array
        assert array.tiling.channels and array.tiling.bridge == (kind == "one_shape")
    n_times = lazy["VISIBILITY"].sizes["time"]
    for sub_block_bytes in (128 * 2**20, 1, 300):
        monkeypatch.setattr(backend_arrays, "SUB_BLOCK_BYTES", sub_block_bytes)
        steps.clear()
        for name in names:
            variable = lazy[name]
            n_chan = variable.sizes["frequency"]
            for sel in _channel_selections(n_chan):
                assert_same_values(
                    variable.isel(sel).values,
                    reference[name].isel(sel).values,
                    f"{name} {sel} {sub_block_bytes}",
                )
        if sub_block_bytes == 1:
            assert set(steps) == {1}
        elif sub_block_bytes == 300:
            assert 1 < max(steps) < n_times
    in_place = BACKEND != "arcae"
    assert stats["calls"] and bool(stats.get("selectrows_calls")) == in_place
    if kind == "one_shape" and in_place:
        assert stats["gap_rows"]
    else:
        assert not stats.get("gap_rows") and not stats.get("bridge_fallbacks")


@pytest.mark.skipif(
    not os.path.exists("/proc/self/io"), reason="needs /proc/self/io (Linux)"
)
def test_channel_sliced_reads_read_fewer_bytes(backend_ms):
    """
    A one-channel read of a column stored in tiles of 3 channels reads the
    tiles of one band of channels: the bytes the process reads
    (/proc/self/io rchar) are fewer than with whole cells by the tiles of
    the other bands of the partition's rows (SPW 1: 24 channels, 8 bands of
    tiles of 2 x 3 channels x 7 rows, 336 bytes).
    """
    from xradio._utils._casacore.backend import tables

    msname = backend_ms("narrow_tiles")
    lazy, reference, index = lazy_and_reference(msname, 2)
    variable = lazy["VISIBILITY"]
    array = variable._data.array
    whole = copy.copy(array)
    whole.tiling = backend_arrays.WHOLE_CELLS
    whole_variable = lazy_variable(whole, variable.dims)

    def rchar():
        with open("/proc/self/io") as io:
            return next(int(line.split()[1]) for line in io if line.startswith("rchar"))

    def bytes_read(var):
        before = rchar()
        values = var.isel(frequency=slice(10, 11)).values
        return rchar() - before, values

    with tables.table(msname, ack=False) as main_tb:
        ddi = main_tb.getcol("DATA_DESC_ID")
    # the positions of the partition's rows in the 24-channel hypercube (the
    # rows of DDIs 2 and 3, in row order), and the row tiles that hold them
    rows = np.concatenate(
        [np.arange(a, a + n) for a, n in zip(index.starts, index.lengths, strict=True)]
    )
    assert set(ddi[rows]) == {2}
    cube_rows = np.searchsorted(np.flatnonzero(ddi >= 2), rows)
    row_tiles = np.unique(cube_rows // 7).size
    expected_saving = row_tiles * (8 - 1) * 336
    bytes_read(variable)  # (the first read of the process may read more)
    sliced_bytes, values = bytes_read(variable)
    whole_bytes, whole_values = bytes_read(whole_variable)
    assert_same_values(values, whole_values)
    assert_same_values(
        values, reference["VISIBILITY"].isel(frequency=slice(10, 11)).values
    )
    assert whole_bytes - sliced_bytes >= 0.9 * expected_saving, (
        sliced_bytes,
        whole_bytes,
        expected_saving,
    )


def test_open_msv2_arrays_read_channel_slices(backend_ms):
    """The arrays of an MS opened with the engine know the channel tiling
    of their columns (found when it is opened) and give the values of whole
    cells for channel selections."""
    from xradio.measurement_set import open_msv2

    tree = open_msv2(backend_ms("narrow_tiles"), array_backend="xarray")
    seen = set()
    for node in tree.children.values():
        ds = node.to_dataset(inherit=False)
        for name, width in (("VISIBILITY", 3), ("FLAG", 4), ("WEIGHT_CORRECTED", 4)):
            data = ds[name].variable._data
            while not isinstance(data, MSv2BackendArray):
                data = data.array
            assert data.tiling.channels == width, (node.name, name)
            whole = copy.copy(data)
            whole.tiling = backend_arrays.WHOLE_CELLS
            n_chan = ds.sizes["frequency"]
            for sel in ({"frequency": slice(4, 5)}, {"frequency": [n_chan - 1, 2]}):
                key = xr.core.indexing.OuterIndexer(
                    (slice(None), slice(None))
                    + (np.arange(n_chan)[sel["frequency"]],)
                    + (slice(None),)
                )
                assert_same_values(data[key], whole[key], f"{node.name} {name} {sel}")
            seen.add(n_chan)
    assert seen == {16, 24}


def _update_main(msname, column, change):
    from xradio._utils._casacore.backend import tables

    with tables.table(msname, readonly=False, ack=False) as main_tb:
        values = main_tb.getcol(column)
        main_tb.putcol(column, change(values.copy()))
    return values


def _row(index, value):
    def change(values):
        values[index] = value
        return values

    return change


@pytest.mark.parametrize("memo", ["index of the open", "rebuilt"])
@pytest.mark.parametrize(
    "column, change, outcome",
    [
        ("TIME", lambda v: v + 0.5, "times or baselines"),
        ("ANTENNA2", _row(4, 0), r"grid of \(30, 11\)"),  # a new baseline (1, 0)
        ("ANTENNA1", _row(4, 0), None),  # row 4 to baseline (0, 2), still a grid
        ("ANTENNA2", _row(slice(0, 2), np.array([2, 1])), None),  # swapped
        ("DATA", lambda v: v * 2, None),
    ],
)
def test_keys_rewritten_after_the_open(ms_copy, memo, column, change, outcome):
    """TIME, ANTENNA1 or ANTENNA2 rewritten in place after the open (the same
    number of rows): with the index of the open in the memo, the reads never
    look at the MS on disk: the values are placed by the keys of the open.
    With the index rebuilt (as in another process), MSv2ChangedError if the
    partition's (time, baseline) grid changed, else the values placed by the
    current keys (those of an open of the changed MS). DATA rewritten before
    the first read: its values now."""
    msname = ms_copy("dense")
    lazy, opened, _ = lazy_and_reference(msname, 0)
    _update_main(msname, column, change)
    rebuilt = memo == "rebuilt"
    if rebuilt:
        backend_arrays.clear_index_memo()
    rebuilds = INDEX_MEMO.stats["rebuilds"]
    if outcome is not None and rebuilt:
        for name in ("VISIBILITY", "FLAG"):
            with pytest.raises(MSv2ChangedError, match=outcome):
                lazy[name].values  # noqa: B018
        return
    values = {name: lazy[name].values for name in ("VISIBILITY", "FLAG", "UVW")}
    assert INDEX_MEMO.stats["rebuilds"] - rebuilds == rebuilt
    expected = opened
    if rebuilt or column == "DATA":
        _, expected, _ = lazy_and_reference(msname, 0)  # (an open of the changed MS)
    for name, got in values.items():
        assert_same_values(got, expected[name].values, f"{name} {column}")


def test_grid_changed_outside_the_selection(ms_copy):
    """The TIME of one row rewritten to a time its partition did not have
    (its grid has one more time now): with the index rebuilt (as in another
    process), a read of other times, which reads none of its rows, raises
    MSv2ChangedError too (the rebuilt index is checked whole)."""
    msname = ms_copy("dense")
    lazy, _, _ = lazy_and_reference(msname, 0)

    def change(values):
        values[0] += 1000.5
        return values

    _update_main(msname, "TIME", change)
    backend_arrays.clear_index_memo()
    for name in ("VISIBILITY", "UVW"):
        with pytest.raises(MSv2ChangedError, match=r"grid of \(31, 10\)"):
            lazy[name].isel(time=slice(5, 8)).values  # noqa: B018


def test_keys_token_is_memoised_by_the_state_of_the_tables(ms_copy, monkeypatch):
    """keys_token computes the fingerprint once per state of the tables on
    disk (KEYS_TOKEN_MEMO): again after a flushed write of any of them, and
    after a change of a data file that the lock file does not show; the
    memoised token is that of a fingerprint computed anew. A write of a MAIN
    column that is not a key column changes the state, not the token: once
    computed, it is also kept for the state of the files of MAIN's key
    columns, which the next calls take."""
    msname = os.path.abspath(ms_copy("dense"))
    computed = []
    followed_ms_fingerprint = backend_arrays.followed_ms_fingerprint

    def spy(*args, **kwargs):
        computed.append(args[0])
        return followed_ms_fingerprint(*args, **kwargs)

    monkeypatch.setattr(backend_arrays, "followed_ms_fingerprint", spy)
    first = backend_arrays.keys_token(msname)
    assert first is not None
    assert backend_arrays.keys_token(msname) == first and len(computed) == 1
    with tables.table(os.path.join(msname, "FIELD"), readonly=False, ack=False) as t:
        t.putcell("NAME", 0, "renamed")
    changed = backend_arrays.keys_token(msname)
    assert changed != first and len(computed) == 2
    backend_arrays.KEYS_TOKEN_MEMO.clear()
    assert backend_arrays.keys_token(msname) == changed and len(computed) == 3
    data_file = os.path.join(msname, "FIELD", "table.f0")
    stat = os.stat(data_file)
    os.utime(data_file, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    touched = backend_arrays.keys_token(msname)
    assert touched != changed and len(computed) == 4
    with tables.table(msname, readonly=False, ack=False) as t:
        t.putcol("DATA", t.getcol("DATA") * 2)
    assert backend_arrays.keys_token(msname) == touched and len(computed) == 5
    assert backend_arrays.keys_token(msname) == touched and len(computed) == 5


def test_keys_token_of_a_state_the_tables_are_no_longer_in(ms_copy, monkeypatch):
    """keys_token gives and memoises a token only for a state that the tables
    are still in once its fingerprint is taken: with a write of a key column
    between its state and its fingerprint, it gives None and memoises
    nothing, as the fingerprint is that of the MS after the write."""
    msname = os.path.abspath(ms_copy("dense"))
    followed_ms_fingerprint = backend_arrays.followed_ms_fingerprint

    def written_first(*args, **kwargs):
        _update_main(msname, "DATA_DESC_ID", lambda values: values)
        return followed_ms_fingerprint(*args, **kwargs)

    before = backend_arrays.keys_state(msname)
    with monkeypatch.context() as patch:
        patch.setattr(backend_arrays, "followed_ms_fingerprint", written_first)
        assert backend_arrays.keys_token(msname) is None
    assert (msname, before) not in backend_arrays.KEYS_TOKEN_MEMO
    now = backend_arrays.keys_state(msname)
    assert now != before
    token = backend_arrays.keys_token(msname)
    assert token is not None and backend_arrays.KEYS_TOKEN_MEMO[msname, now] == token


def test_keys_token_memo_is_emptied_at_its_bound(monkeypatch):
    """KEYS_TOKEN_MEMO is emptied when one more token would make it hold
    more than KEYS_TOKEN_MEMO_MAX_ENTRIES (here 2, of stand-in states and
    fingerprints of three MSs): that token is then the only one it holds."""
    memo = {}
    monkeypatch.setattr(backend_arrays, "KEYS_TOKEN_MEMO", memo)
    monkeypatch.setattr(backend_arrays, "KEYS_TOKEN_MEMO_MAX_ENTRIES", 2)
    monkeypatch.setattr(backend_arrays, "keys_state", lambda path: ("state of", path))
    # (of an MS without FIELD, STATE and SOURCE; MAIN's lock file was read)
    fingerprint = {
        "main": {"lock_ok": True},
        "FIELD": None,
        "STATE": None,
        "SOURCE": None,
    }
    monkeypatch.setattr(
        backend_arrays, "followed_ms_fingerprint", lambda *args: (fingerprint, None)
    )
    backend_arrays.keys_token("a.ms")
    backend_arrays.keys_token("b.ms")
    assert list(memo) == [
        ("a.ms", ("state of", "a.ms")),
        ("b.ms", ("state of", "b.ms")),
    ]
    token = backend_arrays.keys_token("c.ms")
    assert token is not None and memo == {("c.ms", ("state of", "c.ms")): token}


@pytest.mark.parametrize("memo", ["index of the open", "rebuilt"])
def test_a_read_of_a_removed_ms_raises_the_error_of_opening_it(ms_copy, memo):
    """A read of an MS removed since the open that opens MAIN (every read
    with python-casacore; with arcae, once the MAIN kept open for the tree
    is closed) raises the error of opening its MAIN table, in an
    MSv2ReadError that names the block. Also with the index of the rows
    rebuilt (as in another process), which opens MAIN first."""
    msname = ms_copy("dense")
    lazy, _, _ = lazy_and_reference(msname, 0)
    lazy["VISIBILITY"].isel(time=slice(0, 2)).values  # noqa: B018
    shutil.rmtree(msname)
    backend_arrays.KEPT_MAIN.close_all()
    if memo == "rebuilt":
        backend_arrays.clear_index_memo()
    block = r"for the data variable VISIBILITY of node \(block \[0:2, "
    with pytest.raises(MSv2ReadError, match=block) as raised:
        lazy["VISIBILITY"].isel(time=slice(0, 2)).values  # noqa: B018
    with pytest.raises(Exception) as opening:
        tables.table(msname, readonly=True, ack=False)
    assert type(raised.value.__cause__) is type(opening.value)


# --- reads never look at the MS on disk (as xarray-ms) --------------------------

# The functions of xradio that read lock files or look at the MS on disk for
# changes (states and fingerprints of its tables): the open calls them, the
# reads of the tree it opened none
LOOKS_AT_THE_MS = (
    "read_table_lock",
    "_read_table_lock",
    "parse_sync_data",
    "tables_state",
    "tables_state_within",
    "ms_tables_state",
    "table_nrows",
    "data_manager_files",
    "table_fingerprint",
    "followed_table_fingerprint",
    "ms_fingerprint",
    "followed_ms_fingerprint",
    "history_nrows",
    "write_locked_here",
    "resync_unless_write_locked",
    "keys_state",
    "keys_token",
)


@contextlib.contextmanager
def no_looks_at_the_ms(monkeypatch):
    """Inside: the functions LOOKS_AT_THE_MS, wherever an xradio module has
    them, and Python's opens of a ``table.lock`` file raise, and record their
    calls in the list yielded."""
    calls = []

    def refusing(name, function=None):
        def refuse(*args, **kwargs):
            if function is not None:
                file = args[0] if args else kwargs.get("file", kwargs.get("path"))
                if not (
                    isinstance(file, str | bytes | os.PathLike)
                    and os.path.basename(os.fsdecode(file)) == "table.lock"
                ):
                    return function(*args, **kwargs)
                name_called = f"{name} {os.fsdecode(file)}"
            else:
                name_called = name
            calls.append(name_called)
            raise AssertionError(f"{name_called} during a read")

        return refuse

    with monkeypatch.context() as patch:
        for module_name, module in list(sys.modules.items()):
            namespace = getattr(module, "__dict__", None)
            if not module_name.startswith("xradio") or namespace is None:
                continue
            for name in LOOKS_AT_THE_MS:
                if callable(namespace.get(name)):
                    patch.setattr(module, name, refusing(f"{module_name}.{name}"))
        patch.setattr(builtins, "open", refusing("open", builtins.open))
        patch.setattr(os, "open", refusing("os.open", os.open))
        yield calls


def _lazy_array(var, kinds: tuple):
    """The lazy array of ``kinds`` under the wrappers of a variable, or None."""
    data = getattr(var, "variable", var)._data
    for _ in range(10):
        if isinstance(data, kinds):
            return data
        data = getattr(data, "array", None)
        if data is None:
            break
    return None


def _lazy_arrays(tree: xr.DataTree, kinds: tuple) -> list:
    """The lazy arrays of ``kinds`` under the variables of every node."""
    arrays = (
        _lazy_array(var, kinds)
        for node in tree.subtree
        for var in node.to_dataset(inherit=False).variables.values()
    )
    return [array for array in arrays if array is not None]


@pytest.fixture
def pointing_built_on_read(monkeypatch):
    """No POINTING index is read (read_pointing_index gives None): the
    pointing_xds of the opens are built by the converter's code, at the open
    and on read. The pointing memos are emptied before the test (an index
    that an earlier test memoised would be used) and after it (they keep
    the None that the patch gave)."""
    from xradio.measurement_set._utils._msv2 import backend_pointing

    backend_pointing.clear_pointing_memos()
    monkeypatch.setattr(backend_pointing, "read_pointing_index", lambda *a, **k: None)
    yield
    backend_pointing.clear_pointing_memos()


@pytest.mark.parametrize("memos", ["of the open", "emptied"])
@pytest.mark.parametrize("pointing", ["read lazily", "built on read"])
def test_computes_do_not_look_at_the_ms_on_disk(
    ms_copy, monkeypatch, request, memos, pointing
):
    """A compute of a tree opened with the engine (dask threads) reads no
    lock file and calls none of xradio's functions that look at the MS on
    disk for changes (LOOKS_AT_THE_MS), with either backend, as xarray-ms
    reads: with the indexes of the open in the memos, or with the memos
    emptied (as in another process: the indexes of MAIN and POINTING are
    made again, the POINTING cell shapes taken from the MS by the token of
    the open); with pointing_xds read lazily, or built by the converter's
    code on read. The values are those of another open's compute."""
    from xradio.measurement_set._utils._msv2 import backend_pointing

    msname = ms_copy("rich")
    if pointing == "built on read":
        request.getfixturevalue("pointing_built_on_read")
    tree = xr.open_datatree(
        msname, engine="xradio_msv2", chunks={}, partition_cache="auto"
    )
    assert any("pointing_xds" in node.children for node in tree.children.values())
    if memos == "emptied":
        backend_arrays.clear_index_memo()
        backend_pointing.clear_pointing_memos()
    with no_looks_at_the_ms(monkeypatch) as calls:
        with dask.config.set(scheduler="threads", num_workers=4):
            computed = tree.compute()
    assert calls == []
    expected = xr.open_datatree(msname, engine="xradio_msv2", partition_cache="off")
    for node in computed.subtree:
        xr.testing.assert_equal(
            node.to_dataset(inherit=False),
            expected[node.path].to_dataset(inherit=False),
        )


# A write of the FLAG column of an MS by another process (with the tests' backend)
WRITE_FLAG = """
import sys
from xradio._utils._casacore.backend import tables
with tables.table(sys.argv[1], readonly=False, ack=False) as table:
    table.putcol("FLAG", ~table.getcol("FLAG"))
"""


@pytest.mark.skipif(BACKEND != "arcae", reason="MAIN is kept with arcae")
def test_reads_of_a_tree_share_its_kept_main_until_a_new_open(ms_copy, monkeypatch):
    """With arcae, the computes of a tree reuse the MAIN handle kept for its
    open token (opened once, ahead, by the open); an open that TREE_MEMO
    serves (the MS unchanged) gives a copy with the same token, whose reads
    use the same handle. After a write of FLAG by another process, the next
    open builds a new tree, of another token, whose open opens MAIN again
    (the earlier handle closed) and whose compute returns the written
    values."""
    msname = ms_copy("dense")
    kept = backend_arrays.KEPT_MAIN
    opened = []
    open_kept_main = backend_arrays._open_kept_main

    def spy(path):
        opened.append(open_kept_main(path))
        return opened[-1]

    monkeypatch.setattr(backend_arrays, "_open_kept_main", spy)

    def open_flag():
        tree = xr.open_datatree(
            msname, engine="xradio_msv2", cache=False, partition_cache="read"
        )
        flag = tree["dense_shared_0"].FLAG
        return flag, _lazy_array(flag, (MSv2MainColumnArray,)).index.open_token

    flag, token = open_flag()
    assert token is not None
    values = [flag.values for _ in range(2)]
    assert_same_values(values[1], values[0])
    assert len(opened) == 1 and len(kept) == 1
    memoised, memoised_token = open_flag()
    assert memoised_token == token
    assert_same_values(memoised.values, values[0])
    assert len(opened) == 1 and not opened[0]._closed
    subprocess.run([sys.executable, "-c", WRITE_FLAG, msname], check=True)
    written, written_token = open_flag()
    assert written_token != token
    assert len(opened) == 2 and opened[0]._closed and not opened[1]._closed
    assert_same_values(written.values, ~values[0])
    assert len(opened) == 2 and len(kept) == 1


@pytest.mark.parametrize("pickler", [pickle, cloudpickle])
def test_open_token_survives_pickling(
    backend_ms, monkeypatch, pointing_built_on_read, pickler
):
    """The lazy arrays of a tree carry its open token (one per tree: those of
    MAIN and the pointing_xds built on read) and pickle with it: unpickled
    (as dask does for other processes) they read with the token of the
    tree; with arcae, also in this process, as in a worker: the first read
    of one of them opens MAIN in place of the open's, which the other reads
    of the tree then use."""
    from xradio.measurement_set._utils._msv2 import backend_pointing

    opened = []
    open_kept_main = backend_arrays._open_kept_main

    def spy(path):
        opened.append(open_kept_main(path))
        return opened[-1]

    monkeypatch.setattr(backend_arrays, "_open_kept_main", spy)
    tree = xr.open_datatree(backend_ms("rich"), engine="xradio_msv2", cache=False)
    kinds = (MSv2MainColumnArray, backend_pointing.PointingBuildArray)
    arrays = _lazy_arrays(tree, kinds)
    assert {type(array) for array in arrays} == set(kinds)

    def token_of(array):
        if isinstance(array, MSv2MainColumnArray):
            return array.index.open_token
        return array.open_token

    (token,) = {token_of(array) for array in arrays}
    assert token
    for array in arrays:
        assert token_of(pickle.loads(pickler.dumps(array))) == token
    array = next(a for a in arrays if isinstance(a, MSv2MainColumnArray))
    key = xr.core.indexing.BasicIndexer((slice(None),) * len(array.shape))
    values = array[key]
    before = len(opened)
    for _ in range(2):
        assert_same_values(pickle.loads(pickler.dumps(array))[key], values)
    assert_same_values(array[key], values)
    assert before == (1 if BACKEND == "arcae" else 0)
    assert len(opened) == 2 * before
    assert len(backend_arrays.KEPT_MAIN) == before


def test_seeded_index_is_used_and_rebuilt_equal(backend_ms):
    """The build seeds the memo (no rebuild when reading in the same
    process); with an empty memo the index is rebuilt from the MS with the
    same values, once."""
    backend_arrays.clear_index_memo()
    lazy, reference, index = lazy_and_reference(backend_ms("sparse_dup"), 1)
    seeded = INDEX_MEMO.get(index.memo_key())
    assert_same_values(lazy["VISIBILITY"].values, reference["VISIBILITY"].values)
    assert INDEX_MEMO.stats["rebuilds"] == 0
    backend_arrays.clear_index_memo()
    for name in ("VISIBILITY", "FLAG"):
        assert_same_values(lazy[name].values, reference[name].values, name)
    assert INDEX_MEMO.stats["rebuilds"] == 1
    rebuilt = INDEX_MEMO.get(index.memo_key())
    for field in ("rows", "tidxs", "bidxs", "time_bounds"):
        np.testing.assert_array_equal(getattr(rebuilt, field), getattr(seeded, field))
    # the key has the open token: building the partition again (another
    # open) gives the same grid another key
    _, _, again = lazy_and_reference(backend_ms("sparse_dup"), 1)
    assert again.memo_key() != index.memo_key() and again.token == index.token


def test_index_of_an_earlier_tree_is_not_taken_for_a_later_one(ms_copy):
    """The memoised index of a partition is its tree's (the open token is
    part of its key): after the rows of a partition were reordered in place
    (the same rows, times and baselines: the rest of the key is the same),
    the index that a process (a dask worker, say) made for an earlier tree
    is not taken for the tree of a later open, whose reads place every value
    in its cell."""
    msname = ms_copy("dense")
    _, earlier, index = lazy_and_reference(msname, 0)
    stale = index.entry()
    rows = stale.rows
    assert rows[-1] - rows[0] == rows.size - 1
    with tables.table(msname, readonly=False, ack=False) as table:
        for col in ("TIME", "ANTENNA1", "ANTENNA2", "DATA", "FLAG"):
            values = table.getcol(col, startrow=int(rows[0]), nrow=rows.size)
            table.putcol(col, values[::-1], startrow=int(rows[0]), nrow=rows.size)
    lazy, reference, again = lazy_and_reference(msname, 0)
    assert again.memo_key()[:-1] == index.memo_key()[:-1]
    backend_arrays.clear_index_memo()
    INDEX_MEMO.put(index.memo_key(), stale)  # (as made in the worker)
    for name in ("VISIBILITY", "FLAG"):
        assert_same_values(reference[name].values, earlier[name].values, name)
        assert_same_values(lazy[name].values, reference[name].values, name)


def test_open_drops_the_indexes_of_earlier_trees(backend_ms):
    """The open that seeds the index of a partition drops those kept for its
    earlier trees (the memo keeps one after the MS is opened again and
    again), whose reads rebuild theirs with the same values; an index rebuilt
    for an earlier tree leaves that of the later one, and the next open drops
    it."""
    backend_arrays.clear_index_memo()
    msname = backend_ms("sparse_dup")
    first, reference, index = lazy_and_reference(msname, 1)
    for _ in range(3):
        _, _, later = lazy_and_reference(msname, 1)
    assert len(INDEX_MEMO) == 1 and INDEX_MEMO.stats["superseded"] == 3
    assert later.memo_key() in INDEX_MEMO and index.memo_key() not in INDEX_MEMO
    assert_same_values(first["VISIBILITY"].values, reference["VISIBILITY"].values)
    assert INDEX_MEMO.stats["rebuilds"] == 1 and len(INDEX_MEMO) == 2
    _, _, last = lazy_and_reference(msname, 1)
    assert len(INDEX_MEMO) == 1 and last.memo_key() in INDEX_MEMO
    assert INDEX_MEMO.stats["superseded"] == 5


def test_index_memo_drops_superseded_and_evicted_entries():
    """put(supersede=True) removes the entries of the other trees of the same
    rows and grid (keys that differ in their last item), not those of other
    rows; entries evicted or discarded leave no key behind."""

    def entry():
        return backend_arrays._IndexEntry(
            np.arange(4), np.zeros(4, np.int32), np.arange(4, dtype=np.int32), 1
        )

    memo = backend_arrays._IndexMemo(3 * entry().nbytes)
    for key in (("ms", "rows", "a"), ("ms", "rows", "b"), ("ms", "other", "a")):
        memo.put(key, entry())
    memo.put(("ms", "rows", "c"), entry(), supersede=True)
    assert list(memo._entries) == [("ms", "other", "a"), ("ms", "rows", "c")]
    assert memo.stats["superseded"] == 2 and memo.nbytes == 2 * entry().nbytes
    for token in "def":
        memo.put(("ms", "other", token), entry())
    assert memo.stats["evictions"] == 2 and len(memo) == 3
    memo.discard(("ms", "other", "f"))
    assert memo._by_head == {
        ("ms", "other"): {("ms", "other", "d"), ("ms", "other", "e")}
    }
    assert memo.nbytes == 2 * entry().nbytes


def test_index_is_rebuilt_once_by_concurrent_reads(backend_ms):
    """Threads reading blocks of one partition with an empty memo (as dask
    threads in another process) rebuild its index once."""
    import threading

    lazy, reference, _ = lazy_and_reference(backend_ms("shuffled"), 1)
    backend_arrays.clear_index_memo()
    results, errors = {}, []
    barrier = threading.Barrier(8)

    def read(t):
        try:
            barrier.wait()
            results[t] = lazy["VISIBILITY"].isel(time=t).values
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=read, args=(t,)) for t in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert INDEX_MEMO.stats["rebuilds"] == 1
    for t, values in results.items():
        assert_same_values(values, reference["VISIBILITY"].isel(time=t).values)


@pytest.mark.parametrize("pickler", [pickle, cloudpickle])
def test_arrays_pickle_small_and_read_in_another_process_state(backend_ms, pickler):
    """Pickled arrays carry no per-row array or table: unpickled with an
    empty memo (as in another process) they rebuild the index and read the
    same values."""
    lazy, reference, index = lazy_and_reference(backend_ms("baseline_major"), 0)
    for name in ("VISIBILITY", "WEIGHT", "TIME_CENTROID", "UVW"):
        array = lazy[name]._data.array
        payload = pickler.dumps(array)
        assert len(payload) < 4096, (name, len(payload))
        backend_arrays.clear_index_memo()
        copy = pickle.loads(payload)
        variable = lazy_variable(copy, lazy[name].dims)
        assert_same_values(variable.values, lazy[name].values, name)
    ones = OnesArray((3, 2, 4, 2))
    assert pickle.loads(pickle.dumps(ones)).shape == (3, 2, 4, 2)
    assert pickle.loads(pickle.dumps(index)).memo_key() == index.memo_key()


def test_pickled_size_of_a_large_time_ordered_partition():
    """A time-ordered partition of 10,000 rows (one run) pickles to < 4 kB."""
    index = PartitionIndex("/x.ms", [0], [10000], 20000, (1000, 10), "t" * 32)
    transform = conversion.functools.partial(
        conversion.postprocess_main_column,
        "WEIGHT",
        parallel_mode="none",
        main_sizes={"frequency": 64},
        main_chunksize=None,
    )
    array = MSv2MainColumnArray(
        index,
        "WEIGHT",
        "WEIGHT",
        (1000, 10, 64, 4),
        np.float32,
        np.float32,
        (4,),
        transform,
        True,
        "x_0",
    )
    assert len(pickle.dumps(array)) < 4096
    assert len(cloudpickle.dumps(array)) < 4096


def _copy_ms(backend_ms, variant, tmp_path):
    copy = str(tmp_path / f"{variant}_copy.ms")
    shutil.copytree(backend_ms(variant), copy)
    return copy


def test_rows_added_after_the_open_raise_changed(backend_ms, tmp_path):
    from xradio._utils._casacore.backend import tables

    msname = _copy_ms(backend_ms, "dense", tmp_path)
    lazy, reference, _ = lazy_and_reference(msname, 0)
    with tables.table(msname, readonly=False, ack=False) as main_tb:
        main_tb.addrows(3)
    with pytest.raises(MSv2ChangedError, match="rows"):
        lazy["VISIBILITY"].values  # noqa: B018
    backend_arrays.clear_index_memo()  # rebuild: the same check
    with pytest.raises(MSv2ChangedError, match="rows"):
        lazy["FLAG"].values  # noqa: B018


@pytest.mark.parametrize("pickler", [pickle, cloudpickle])
def test_rows_added_after_the_open_raise_changed_in_restored_copies(ms_copy, pickler):
    """Arrays restored from a pickle in the process that opened the MS (as
    AstroVIPER's tests run pickled tasks) open MAIN at their first read, as
    in a worker: rows added after the open raise MSv2ChangedError."""
    from xradio._utils._casacore.backend import tables

    msname = ms_copy("dense")
    tree = xr.open_datatree(msname, engine="xradio_msv2", cache=False)
    array = _lazy_arrays(tree, (MSv2MainColumnArray,))[0]
    restored = pickle.loads(pickler.dumps(array))
    with tables.table(msname, readonly=False, ack=False) as main_tb:
        main_tb.addrows(1)
    key = xr.core.indexing.BasicIndexer((slice(None),) * len(array.shape))
    with pytest.raises(MSv2ChangedError, match=r"MAIN table has \d+ rows"):
        restored[key]


def test_rebuilt_index_with_other_baselines_raises_changed(backend_ms, tmp_path):
    from xradio._utils._casacore.backend import tables

    msname = _copy_ms(backend_ms, "dense", tmp_path)
    lazy, _, _ = lazy_and_reference(msname, 0)
    with tables.table(msname, readonly=False, ack=False) as main_tb:
        ant2 = main_tb.getcol("ANTENNA2").copy()
        ant2[:300] = 4 - (ant2[:300] % 2)  # other baselines in partition 0
        main_tb.putcol("ANTENNA2", ant2)
    backend_arrays.clear_index_memo()
    with pytest.raises(MSv2ChangedError, match="changed since it was opened"):
        lazy["VISIBILITY"].values  # noqa: B018


def test_rebuilt_index_with_other_times_raises_changed(backend_ms, tmp_path):
    """The same grid shape, other times: the token of the grid tells."""
    from xradio._utils._casacore.backend import tables

    msname = _copy_ms(backend_ms, "dense", tmp_path)
    lazy, _, _ = lazy_and_reference(msname, 0)
    with tables.table(msname, readonly=False, ack=False) as main_tb:
        times = main_tb.getcol("TIME").copy()
        times[:300] += 0.5  # (partition 0: its times shifted)
        main_tb.putcol("TIME", times)
    backend_arrays.clear_index_memo()
    with pytest.raises(MSv2ChangedError, match="times or baselines"):
        lazy["VISIBILITY"].values  # noqa: B018


def test_read_errors_name_the_block_and_the_remedy(backend_ms, monkeypatch):
    lazy, _, _ = lazy_and_reference(backend_ms("dense"), 0)

    def failing(*args, **kwargs):
        raise RuntimeError("simulated casacore failure")

    monkeypatch.setattr(backend_arrays, "read_grid", failing)
    array = lazy["VISIBILITY"]._data.array
    with pytest.raises(MSv2ReadError, match="simulated casacore failure") as raised:
        lazy["VISIBILITY"].isel(time=slice(2, 5)).values  # noqa: B018
    message = str(raised.value)
    assert "column DATA" in message and "VISIBILITY" in message and "node" in message
    assert "2:5" in message and "drop_variables" not in message
    array.verified = False
    with pytest.raises(MSv2ReadError, match=r"drop_variables=\['VISIBILITY'\]"):
        lazy["VISIBILITY"].values  # noqa: B018


class GetcolOnlyTable:
    """A python-casacore table with the read API of the casatools shim (no
    getcolnp, getcolslicenp or selectrows)."""

    def __init__(self, table):
        self._table = table

    def __getattr__(self, name):
        if name in ("getcolnp", "getcolslicenp", "selectrows"):
            raise AttributeError(name)
        return getattr(self._table, name)


def test_index_token():
    utime, ant1, ant2 = np.arange(3.0), np.array([0, 0]), np.array([1, 2])
    token = index_token(utime, ant1, ant2, (3, 2))
    assert token == index_token(utime, ant1.astype(np.int32), ant2, (3, 2))
    assert token != index_token(utime + 1, ant1, ant2, (3, 2))
    assert token != index_token(utime, ant1, ant2[::-1], (3, 2))
    assert len(token) == 32
