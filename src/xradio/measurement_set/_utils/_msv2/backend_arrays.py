"""
Lazily indexable arrays of the MSv2 xarray backend (engine ``xradio_msv2``).

The data variables of the main xds of an MSv4 that come from MAIN columns
(VISIBILITY*, SPECTRUM*, FLAG, WEIGHT, UVW, TIME_CENTROID,
EFFECTIVE_INTEGRATION_TIME) are not read when an MSv2 is opened:
:class:`MSv2MainColumnArray` reads the values of one data variable of one
partition when it is indexed, and :class:`OnesArray` stands for the WEIGHT=1
fallback (nothing to read). Both derive from :class:`MSv2BackendArray`, which
supports outer indexing: every key xarray passes is reduced to the sorted
unique indices to read along every dimension, and the rest of the key
(integers, reversals, unsorted or repeated indices) is applied to what was
read.

Values: only the rows of the selected (time, baseline) cells are read, in
time sub-blocks of whole cells (at most ``SUB_BLOCK_BYTES`` each, at least one
time), with the converter's own read primitive (``read_grid``: cells without
a row padded with ``get_pad_value``, FLAG=False and NaN; for duplicated
(time, baseline) rows the last row wins; bounded calls of ascending rows) and
the converter's transform (TIME_CENTROID epoch, WEIGHT repeated along
frequency, the real part of the CORRECTED_DATA and MODEL_DATA of single-dish
data); the selected cell elements are taken afterwards in numpy. So the
values are those the converter writes, for any key, and a read holds at most
its result plus one sub-block. A weight that the converter repeats along
frequency (from the WEIGHT or SIGMA column) is converted for one channel and
repeated for the selected channels only. Sliced reads: of a column whose
values the converter writes as read, or converts value by value (the real
part; CHANNEL_SLICED_COLUMNS), and whose 2-D (chan, pol) cells are stored in
(pol, chan, row) tiles (``channel_tiling``, found when the MS is opened),
python-casacore and arcae read only the selection's range of channels and
its range of polarizations, with a bounded tile cache; the values are the
same. With arcae, the MAIN table of an MS is kept open between reads while
it shows no change on disk (``KEPT_MAIN``), so that the tiles a read loads
serve the next reads; otherwise every read opens MAIN by name and closes it;
with casatools it holds the process-wide casatools lock
(``casatools_serialized``) over the open, the read, the close and the release
of the table.

Rows: :class:`PartitionIndex` holds the MAIN rows of a partition as runs, the
number of MAIN rows and the (time, baseline) grid shape when the MS was
opened, and a token of the grid (unique times and baselines). The (time,
baseline) index of every row is kept in a bounded per-process memo: seeded
from the build when the MS is opened, rebuilt with the converter's
``calc_indx_for_row_split`` in another process (or after an eviction). A MAIN
table with another number of rows, or a rebuilt index with another token,
raises :class:`MSv2ChangedError`.

Changes after the open: while no write of MAIN's key columns (the data
managers of ROW_KEY_COLUMNS) or of FIELD, STATE and SOURCE was flushed since
the open (``keys_token``, from the lock files) and no handle of the process
has MAIN open for writing, a partition is as when the MS was opened. Else a
read first checks the whole partition against the MS as it is now
(``PartitionIndex.check``, once per state of the MS in a process): its rows
must be exactly the MAIN rows that are in it now (none moved to another
partition, none moved into it: from the grouping keys DATA_DESC_ID,
OBSERVATION_ID, OBS_MODE, EPHEMERIS_ID and those of the partition scheme, as
create_partitions derives them from MAIN, FIELD, SOURCE and STATE) and their
(time, baseline) grid that of the open; MSv2ChangedError if not. The rows the
read reads must then have the TIME, ANTENNA1 and ANTENNA2 of their cells in
the index it reads with; if not, the index is made again from the MS (as in
another process), so that the outcome of a read does not depend on what the
process kept in memory. So a read returns the current values of the rows of
its partition, or raises.

The arrays pickle to their path, runs, grouping keys and column description
(about 1 kB plus 16 bytes per run), never per-row arrays or table handles.
"""

import atexit
import collections
import contextlib
import functools
import hashlib
import json
import math
import os
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from numpy.typing import DTypeLike

from xradio._utils._casacore.backend import BACKEND, tables
from xradio._utils._casacore.tables import casatools_serialized
from xradio._utils.list_and_array import get_pad_value
from xradio._utils.logging import xradio_logger
from xradio._utils.xarray_helpers import replace_empty_slices
from xradio.measurement_set._utils._msv2._tables.read import convert_casacore_time
from xradio.measurement_set._utils._msv2._tables.read_rows import (
    GETCOL_MAX_BYTES,
    ROW_READ_METHOD,
    ColumnNotReadableError,
    ColumnStorage,
    MainTableRows,
    _scan_cell_shapes,
    assign_cells,
    column_dtype,
    has_in_place_reads,
    has_sliced_reads,
    make_row_grid_plan,
    read_column_rows,
    read_grid,
    read_rows_to_grid,
    read_run_cells,
    rows_to_runs,
    runs_to_rows,
)
from xradio.measurement_set._utils._msv2._tables.table_lock_file import (
    LOCK_FILE,
    TableLockInfo,
    followed_ms_fingerprint,
    read_table_lock,
    table_file,
    tables_state,
    tables_state_within,
    uncounted_files,
)
from xradio.measurement_set._utils._msv2._tables.table_query import open_table_ro
from xradio.measurement_set._utils._msv2.backend_errors import (
    MSv2ChangedError,
    MSv2ReadError,
)
from xradio.measurement_set._utils._msv2.conversion import (
    calc_indx_for_row_split,
    postprocess_main_column,
)
from xradio.measurement_set._utils._msv2.msv2_to_msv4_meta import (
    spectrum_fallback_columns,
)
from xradio.measurement_set._utils._msv2.partition_cache import (
    FINGERPRINT_SUBTABLE_COLUMNS,
    FINGERPRINT_SUBTABLES,
)
from xradio.measurement_set._utils._msv2.partition_queries import (
    MANDATORY_PARTITION_KEYS,
    PARTITION_MAIN_KEY_COLUMNS,
    PartitionKeyMaps,
    _add_derived_columns,
    partition_key_maps,
)

# Largest time sub-block (bytes of whole cells, as read and as transformed)
# that one read of a lazy block holds, besides its result: a block of more
# times is read in several sub-blocks (at least one time each).
SUB_BLOCK_BYTES = 128 * 2**20
# The MAIN columns whose values the converter writes as it reads them
# (postprocess_main_column converts only TIME_CENTROID, WEIGHT and SIGMA*), or
# converts value by value (the real part of the CORRECTED_DATA and MODEL_DATA
# of single-dish data, build_partition): of their 2-D (chan, pol) cells, a
# range of channels can be read alone (channel-sliced reads, see
# MSv2MainColumnArray)
CHANNEL_SLICED_COLUMNS = frozenset(
    {"DATA", "CORRECTED_DATA", "MODEL_DATA", "FLOAT_DATA", "FLAG", "WEIGHT_SPECTRUM"}
)
# The tiled storage managers whose hypercubes have (pol, chan, row) tiles
CHANNEL_TILED_DM_TYPES = ("TiledShapeStMan", "TiledColumnStMan", "TiledDataStMan")
# Smallest maximum size (MiB) of the tile cache of the data manager of a
# column that a channel-sliced read sets (casacore's setmaxcachesize)
CHANNEL_SLICE_MIN_CACHE_MIB = 16
# Bound of the per-process memo of partition indices (bytes of index arrays).
# The most recently used index is always kept.
INDEX_MEMO_MAX_BYTES = 256 * 2**20
# Bound of the read plans an index keeps (``PartitionIndex.read_plan``), as a
# multiple of its bytes: those of every time block of the grid, for one
# selection of baselines, take about twice them (32 bytes per row).
READ_PLANS_MAX_FACTOR = 4
# Number of locks that serialize the rebuilds of indices (by key hash), so
# that threads reading one partition rebuild its index once
INDEX_BUILD_LOCKS = 64
# The MAIN columns that place a row in the (time, baseline) grid
GRID_KEY_COLUMNS = ("TIME", "ANTENNA1", "ANTENNA2")
# The MAIN columns that place a row in a partition (with FIELD, SOURCE and
# STATE), but ANTENNA1, which the grid keys check
PARTITION_KEY_COLUMNS = tuple(
    name for name in PARTITION_MAIN_KEY_COLUMNS if name not in GRID_KEY_COLUMNS
)
# The MAIN columns whose writes since the open make reads check their rows
ROW_KEY_COLUMNS = GRID_KEY_COLUMNS + PARTITION_KEY_COLUMNS
# Rows of MAIN whose key columns one window of a partition check reads (about
# 20-28 bytes per row while it lasts)
CHECK_WINDOW_ROWS = 2**20
# Bound of the per-process memo of partition checks (entries)
CHECK_MEMO_MAX_ENTRIES = 4096
# keys_token by MS and the state of the tables it describes (tables_state):
# emptied when it holds KEYS_TOKEN_MEMO_MAX_ENTRIES, and in a fork child
KEYS_TOKEN_MEMO: dict[tuple, str | None] = {}
KEYS_TOKEN_MEMO_MAX_ENTRIES = 1024
# The partitions and columns (INDEX_MEMO key, WEIGHT_SPECTRUM or SIGMA_SPECTRUM)
# whose cells a read of a weight found all readable in this process
# (MSv2MainColumnArray._check_weight_spectrum_cells), and the bound of their
# number
WEIGHT_SPECTRUM_CHECKED: set = set()
WEIGHT_SPECTRUM_CHECKED_MAX_ENTRIES = 4096
# The MAIN key column of every partition key, and the PartitionKeyMaps lookup
# of the keys derived from it (create_partitions' _add_derived_columns)
_KEY_COLUMN = {
    "DATA_DESC_ID": "DATA_DESC_ID",
    "OBSERVATION_ID": "OBSERVATION_ID",
    "FIELD_ID": "FIELD_ID",
    "SCAN_NUMBER": "SCAN_NUMBER",
    "STATE_ID": "STATE_ID",
    "ANTENNA1": "ANTENNA1",
    "SOURCE_ID": "FIELD_ID",
    "EPHEMERIS_ID": "FIELD_ID",
    "OBS_MODE": "STATE_ID",
    "SUB_SCAN_NUMBER": "STATE_ID",
}
_KEY_LOOKUP = {
    "SOURCE_ID": "field_source",
    "EPHEMERIS_ID": "field_ephemeris",
    "OBS_MODE": "state_obs_mode",
    "SUB_SCAN_NUMBER": "state_sub_scan",
}


# Ascending indices, read-only: those of a slice of a key are a view of them
# (normalize_outer_key). numpy's arange releases the GIL for more than two
# values: under threads, a hand-off of the GIL for every slice of every read.
INDICES = np.arange(2**16, dtype=np.int64)
INDICES.flags.writeable = False


# --- the base class ------------------------------------------------------------
# Adapted from the ASDM backend (_asdm/asdm_backend_arrays.py), which supports
# basic indexing only (the bounding block of a selection is read); here outer
# indexing (TODO: unify with _asdm/asdm_backend_arrays.py once both backends
# are merged).


def normalize_outer_key(
    key: tuple, shape: tuple[int, ...]
) -> tuple[tuple[np.ndarray, ...], list, tuple[int, ...]]:
    """
    Split an outer key (one int, slice or 1-D integer array per dimension)
    into the sorted unique indices to read along every dimension and the
    numpy indexing that turns those into the selection.

    Parameters
    ----------
    key : tuple
        Outer indexing key (missing trailing dimensions are selected
        entirely). Negative indices count from the end.
    shape : tuple[int, ...]
        Shape of the indexed array.

    Returns
    -------
    tuple[tuple[np.ndarray, ...], list, tuple[int, ...]]
        - selections: per dimension, the indices to read (int64, ascending,
          unique, in range; of a slice of step 1 or -1, a read-only view of
          INDICES if they lie within it).
        - post: per dimension, what to apply to the read values along it:
          ``0`` (an integer key: the dimension is dropped), ``slice(None)``,
          ``slice(None, None, -1)`` (a negative-step slice) or an int64
          array of positions into ``selections`` (unsorted or repeated array
          keys).
        - result_shape: shape of the selection.

    Raises
    ------
    IndexError
        If there are too many indices or an index is out of bounds.
    TypeError
        If an index is not an int, a slice or a 1-D integer array.
    """
    if not isinstance(key, tuple):
        key = (key,)
    if len(key) > len(shape):
        raise IndexError(
            f"Too many indices ({len(key)}) for an array with {len(shape)} dimensions"
        )
    key = key + (slice(None),) * (len(shape) - len(key))

    selections, post, result_shape = [], [], []
    for dim_key, dim_len in zip(key, shape, strict=True):
        if isinstance(dim_key, int | np.integer) and not isinstance(
            dim_key, bool | np.bool_
        ):
            index = int(dim_key)
            if not -dim_len <= index < dim_len:
                raise IndexError(
                    f"Index {index} is out of bounds for a dimension of size {dim_len}"
                )
            selections.append(np.array([index % dim_len], dtype=np.int64))
            post.append(0)
        elif isinstance(dim_key, slice):
            selected = range(dim_len)[dim_key]
            result_shape.append(len(selected))
            ascending = selected if selected.step > 0 else selected[::-1]
            if ascending.step == 1 and ascending.stop <= INDICES.size:
                selections.append(INDICES[ascending.start : ascending.stop])
            else:
                selections.append(
                    np.arange(ascending.start, ascending.stop, ascending.step)
                )
            post.append(slice(None) if selected.step > 0 else slice(None, None, -1))
        elif isinstance(dim_key, np.ndarray | list | tuple):
            indices = np.asarray(dim_key)
            if indices.ndim != 1 or (indices.size and indices.dtype.kind not in "iu"):
                raise TypeError(
                    f"Unsupported outer index {dim_key!r}: only 1-D integer arrays"
                )
            indices = indices.astype(np.int64)
            if indices.size and (indices.min() < -dim_len or indices.max() >= dim_len):
                raise IndexError(
                    f"Indices {indices} are out of bounds for a dimension of size "
                    f"{dim_len}"
                )
            indices = np.where(indices < 0, indices + dim_len, indices)
            unique, positions = np.unique(indices, return_inverse=True)
            selections.append(unique)
            result_shape.append(indices.size)
            if unique.size == indices.size and np.all(np.diff(indices) > 0):
                post.append(slice(None))
            else:
                post.append(positions.reshape(-1).astype(np.int64))
        else:
            raise TypeError(
                f"Unsupported index {dim_key!r} of type {type(dim_key)}: only "
                "integers, slices and 1-D integer arrays are supported"
            )
    return tuple(selections), post, tuple(result_shape)


def apply_outer_post(values: np.ndarray, post: list) -> np.ndarray:
    """Apply the ``post`` of normalize_outer_key to the values read for its
    ``selections`` (outer semantics: every dimension on its own)."""
    for axis, dim_post in enumerate(post):
        if isinstance(dim_post, np.ndarray):
            values = np.take(values, dim_post, axis=axis)
    basic = tuple(
        slice(None) if isinstance(dim_post, np.ndarray) else dim_post
        for dim_post in post
    )
    if any(dim_post != slice(None) for dim_post in basic):
        values = values[basic]
    return values


def bounding_slices(selections: tuple[np.ndarray, ...]) -> tuple[slice, ...]:
    """One ``slice(first, last + 1, 1)`` per dimension (non-empty sorted
    selections)."""
    return tuple(
        slice(int(selected[0]), int(selected[-1]) + 1, 1) for selected in selections
    )


def is_range(selected: np.ndarray) -> bool:
    """Whether sorted unique indices are consecutive."""
    return (
        selected.size == 0 or int(selected[-1]) - int(selected[0]) + 1 == selected.size
    )


def take_from_block(
    block: np.ndarray, selections: tuple[np.ndarray, ...], offsets
) -> np.ndarray:
    """The ``selections`` (indices relative to ``offsets``) of a block read
    for them, along every dimension (outer); slices where they are
    consecutive (no copy)."""
    basic = []
    for axis, (selected, offset) in enumerate(zip(selections, offsets, strict=True)):
        if is_range(selected):
            basic.append(
                slice(int(selected[0]) - offset, int(selected[-1]) + 1 - offset)
            )
        else:
            block = np.take(block, selected - offset, axis=axis)
            basic.append(slice(None))
    return block[tuple(basic)]


def repeat_channels(one: np.ndarray, n_channels: int) -> np.ndarray:
    """The values of ``one`` (time, baseline, 1, pol) repeated along its
    channel axis to ``n_channels`` channels, as by np.repeat: the
    polarizations of a cell copied as one item to every channel, a copy
    without the GIL (unlike np.repeat)."""
    one = np.ascontiguousarray(one)
    out = np.empty(one.shape[:2] + (n_channels,) + one.shape[3:], dtype=one.dtype)
    nbytes = one.shape[3] * one.itemsize
    item = np.dtype(f"u{nbytes}" if nbytes in (1, 2, 4, 8) else f"V{nbytes}")
    out.view(item)[...] = one.view(item)
    return out


class MSv2BackendArray(xr.backends.BackendArray):
    """
    Base class of the lazily indexable MSv2 backend arrays.

    xarray indexes it with outer keys (``IndexingSupport.OUTER``: per
    dimension an int, a slice or an integer array; vectorized keys are
    decomposed by xarray into an outer key and a numpy key applied to the
    result). :meth:`__getitem__` reduces every outer key to the sorted unique
    indices to read along every dimension (:func:`normalize_outer_key`) and
    calls :meth:`_read_selection` with them; integer keys (squeezed),
    negative steps, unsorted and repeated indices are applied to its result,
    empty selections skip it. The result is cast to the declared dtype and
    its shape checked.

    Subclasses implement :meth:`_raw_indexing_method`, which receives a
    normalised block key: a tuple with one ``slice(start, stop, 1)`` per
    dimension, with Python ints and ``0 <= start < stop <= dim_len``, and
    returns an array with exactly ``stop - start`` elements along every
    dimension. By default :meth:`_read_selection` reads the bounding block of
    the selection with it; subclasses that can read only the selected
    indices (the MAIN and POINTING columns: only the selected times and
    baselines or antennas) override :meth:`_read_selection`.

    Parameters
    ----------
    shape : tuple[int, ...]
        Shape of the array.
    dtype : DTypeLike
        Declared dtype. The arrays returned by indexing always have this dtype.
    """

    def __init__(self, shape: tuple[int, ...], dtype: DTypeLike):
        shape = tuple(int(dim_len) for dim_len in shape)
        if any(dim_len < 0 for dim_len in shape):
            raise ValueError(f"Invalid (negative) array shape: {shape}")
        self._shape = shape
        self._dtype = np.dtype(dtype)

    def __deepcopy__(self, memo: dict) -> "MSv2BackendArray":
        """The array itself: it describes values of the MS (read by path,
        none kept), which copies of a tree share."""
        return self

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    def __getitem__(self, key: xr.core.indexing.ExplicitIndexer) -> np.ndarray:
        """
        Makes the MSv2 backend arrays indexable (subscriptable with []), via the
        LazilyIndexedArray wrapper class.

        'key' is an explicit indexer from xarray. Basic and outer indexers of
        integers and slices of positive step (Dask's chunks) are applied by
        :meth:`_getitem_outer` alone: xarray's decomposition would give it the
        same key. Other indexers are decomposed by xarray into an outer
        indexer (handled by :meth:`_getitem_outer`) and a NumPy indexer
        applied to its result (negative steps as a view, index arrays with
        one copy: one copy fewer than :meth:`_getitem_outer` makes).
        """
        if isinstance(
            key, xr.core.indexing.BasicIndexer | xr.core.indexing.OuterIndexer
        ) and all(
            isinstance(dim_key, int)
            or (
                isinstance(dim_key, slice)
                and (dim_key.step is None or dim_key.step > 0)
            )
            for dim_key in key.tuple
        ):
            return self._getitem_outer(key.tuple)
        return xr.core.indexing.explicit_indexing_adapter(
            replace_empty_slices(key, self.shape),
            self.shape,
            xr.core.indexing.IndexingSupport.OUTER,
            self._getitem_outer,
        )

    def _getitem_outer(self, key: tuple) -> np.ndarray:
        """Index with an outer key, see the class docstring."""
        selections, post, result_shape = normalize_outer_key(key, self.shape)
        if any(selected.size == 0 for selected in selections):
            return np.empty(result_shape, dtype=self.dtype)
        expected = tuple(selected.size for selected in selections)
        try:
            values = np.asarray(self._read_selection(selections))
        except Exception as exc:
            message = str(exc).strip()
            summary = message.splitlines()[0][:300] if message else ""
            what = ", ".join(_describe_selection(selected) for selected in selections)
            xradio_logger().warning(
                f"Exception while loading {type(self).__name__} [{what}] (for "
                f"{key=}): {type(exc).__name__}: {summary}"
            )
            raise
        if values.shape != expected:
            raise RuntimeError(
                f"{type(self).__name__}: the loader returned an array of shape "
                f"{values.shape} for a selection of shape {expected}"
            )
        trivial = all(
            isinstance(dim_post, slice) and dim_post == slice(None) for dim_post in post
        )
        result = values if trivial else apply_outer_post(values, post)
        result = self._cast(result, copy=not trivial)
        if result.shape != result_shape:
            raise RuntimeError(
                f"{type(self).__name__}: indexing with {key=} produced shape "
                f"{result.shape}, expected {result_shape}"
            )
        return result

    def _cast(self, values: np.ndarray, copy: bool) -> np.ndarray:
        """
        Cast to the declared dtype. Returns a writeable array that does not keep
        a larger loaded block alive (copy when values is a view into it).
        """
        if np.iscomplexobj(values) and self.dtype.kind != "c":
            raise TypeError(
                f"{type(self).__name__}: the loader returned complex values "
                f"({values.dtype}) for an array declared as {self.dtype}"
            )
        if copy or values.dtype != self.dtype or not values.flags.writeable:
            return np.array(values, dtype=self.dtype)
        return values

    def _read_selection(self, selections: tuple[np.ndarray, ...]) -> np.ndarray:
        """
        The values at the outer product of ``selections`` (per dimension,
        sorted unique indices, none empty), of shape ``tuple(len(s) for s in
        selections)``. By default the bounding block, read with
        :meth:`_raw_indexing_method`, then selected.
        """
        block_key = bounding_slices(selections)
        block = np.asarray(self._raw_indexing_method(block_key))
        block_shape = tuple(dim_key.stop - dim_key.start for dim_key in block_key)
        if block.shape != block_shape:
            raise RuntimeError(
                f"{type(self).__name__}: the loader returned an array of shape "
                f"{block.shape} for the block {block_key}, expected {block_shape}"
            )
        return take_from_block(
            block, selections, [dim_key.start for dim_key in block_key]
        )

    def _raw_indexing_method(self, key: tuple[slice, ...]) -> np.ndarray:
        """Load the block given by a normalised key (one step-1 slice per dim)."""
        raise NotImplementedError


def _describe_selection(selected: np.ndarray) -> str:
    """A short description of the indices read along a dimension."""
    if is_range(selected):
        return f"{int(selected[0])}:{int(selected[-1]) + 1}"
    return f"{selected.size} of {int(selected[0])}..{int(selected[-1])}"


# --- the (time, baseline) index of the rows of a partition -------------------


def index_token(
    utime: np.ndarray,
    baseline_ant1: np.ndarray,
    baseline_ant2: np.ndarray,
    shape: tuple[int, int],
) -> str:
    """
    Token of the (time, baseline) grid of a partition: blake2b-128 of its
    shape, unique times and baselines (``calc_indx_for_row_split``). An index
    rebuilt from the MS must give the token it had when the MS was opened.
    """
    digest = hashlib.blake2b(digest_size=16)
    digest.update(np.asarray(shape, dtype=np.int64).tobytes())
    for values, dtype in (
        (utime, np.float64),
        (baseline_ant1, np.int64),
        (baseline_ant2, np.int64),
    ):
        values = np.ascontiguousarray(values, dtype=dtype)
        digest.update(np.int64(values.size).tobytes())
        digest.update(values.tobytes())
    return digest.hexdigest()


def _runs_digest(starts: np.ndarray, lengths: np.ndarray) -> str:
    digest = hashlib.blake2b(digest_size=16)
    digest.update(np.ascontiguousarray(starts, dtype=np.int64).tobytes())
    digest.update(np.ascontiguousarray(lengths, dtype=np.int64).tobytes())
    return digest.hexdigest()


def partition_grouping(
    partition_info: dict, partition_scheme: tuple[str, ...] | list[str] = ()
) -> tuple[tuple[str, Any], ...]:
    """
    The grouping keys of a partition and their values, which every row of
    the partition has (ANTENNA1: and its ANTENNA2, autocorrelations only):
    MANDATORY_PARTITION_KEYS and the keys of the scheme that its description
    has with one value (None, a key the MS does not have, is left out).
    """
    grouping = []
    for key in dict.fromkeys((*MANDATORY_PARTITION_KEYS, *partition_scheme)):
        values = partition_info.get(key)
        if values is None or len(values) != 1:
            continue
        value = values[0]
        if value is None:
            continue
        grouping.append((key, value.item() if isinstance(value, np.generic) else value))
    return tuple(grouping)


# MSs of which _keys_tables keeps the paths
KEYS_TABLES_MAX_ENTRIES = 1024


@functools.lru_cache(maxsize=KEYS_TABLES_MAX_ENTRIES)
def _keys_tables(ms_path: str) -> tuple[str, ...]:
    """The paths of the tables that keys_token describes (joined once)."""
    return (ms_path, *(os.path.join(ms_path, name) for name in FINGERPRINT_SUBTABLES))


def keys_state(
    ms_path: str, data_managers_keys: dict[str, tuple | None] | None = None
) -> tuple | None:
    """The state on disk of the tables that keys_token describes
    (``tables_state``, of MAIN's ROW_KEY_COLUMNS, giving ``data_managers_keys``
    the keys of their data managers), by which it is memoised."""
    return tables_state(
        _keys_tables(ms_path), {ms_path: ROW_KEY_COLUMNS}, data_managers_keys
    )


def keys_token(
    ms_path: str, main_table: Any = None, state: tuple | None = None
) -> str | None:
    """
    A token of what the partitions of an MS and their (time, baseline) grids
    are made from (``followed_ms_fingerprint``): the storage of MAIN's
    ROW_KEY_COLUMNS (its rows, columns and data managers, and the change
    counters (lock file) and files of the data managers that hold them) and
    the FIELD, STATE and SOURCE tables (rows, columns, all change counters and
    files). A token equal to an earlier one means that no write of them was
    flushed since. None if that cannot be told: a lock file of these tables
    cannot be read, or their files do not follow their rows (a reference or
    concatenated MAIN, key columns in a data manager without files of its
    own, e.g. forwarded to another MS). ``main_table``: MAIN, already opened
    (its data managers are taken from it, see followed_table_fingerprint).
    Memoised by the state on disk of the tables it describes
    (``keys_state``: ``tables_state``, of tables with readable lock files; of
    MAIN, that of the data managers of its ROW_KEY_COLUMNS once they are
    memoised), taken here unless the caller took it (``state``; also if that
    is None, not known). None too, memoised for no state, if the tables are
    no longer in that state once the fingerprint is taken: it may then be
    that of a write flushed since, and a read with a look from before the
    write must not take it for the token of its look.
    """
    if state is None:
        state = keys_state(ms_path)
    key = None if state is None else (ms_path, state)
    memoised = KEYS_TOKEN_MEMO.get(key, False)
    if memoised is not False:
        return memoised
    fingerprint, unfollowed = followed_ms_fingerprint(
        ms_path,
        ROW_KEY_COLUMNS,
        FINGERPRINT_SUBTABLES,
        FINGERPRINT_SUBTABLE_COLUMNS,
        main_table,
    )
    tables_found = [fingerprint["main"]] + [
        fingerprint[name] for name in FINGERPRINT_SUBTABLES if fingerprint[name]
    ]
    token = None
    if unfollowed is None and all(found["lock_ok"] for found in tables_found):
        text = json.dumps(fingerprint, sort_keys=True, default=str)
        token = hashlib.blake2b(text.encode(), digest_size=16).hexdigest()
    if key is not None:
        # (the tables as in ``state`` where both states have them: a state taken
        # before the fingerprint memoised MAIN's data managers has all MAIN's
        # files, and the token is also that of the state of its key data
        # managers' files that the next calls take, while they are as in it)
        after = keys_state(ms_path)
        within = after is not None and tables_state_within(after, state)
        if after != state and not (
            within or (after is not None and tables_state_within(state, after))
        ):
            return None
        keys = [key]
        if after != state and within:
            keys.append((ms_path, after))
        if len(KEYS_TOKEN_MEMO) + len(keys) > KEYS_TOKEN_MEMO_MAX_ENTRIES:
            KEYS_TOKEN_MEMO.clear()
        for memo_key in keys:
            KEYS_TOKEN_MEMO[memo_key] = token
    return token


def current_keys_token(
    table: Any, ms_path: str, state: tuple | None = None
) -> str | None:
    """
    ``keys_token`` of an MS whose MAIN table is opened as ``table`` (of the
    ``keys_state`` ``state``, if the caller took it); None (unknown) while a
    handle of this process has MAIN open for writing: its writes are seen by
    this process before they are flushed (``iswritable`` of a read-only
    handle tells).
    """
    try:
        if table.iswritable():
            return None
    except Exception:
        return None
    return keys_token(ms_path, table, state)


class _CheckMemo:
    """
    Per-process LRU memo of the outcome of whole-partition checks
    (``PartitionIndex.check``): "" or why the partition changed, keyed by the
    partition (its index key, grouping keys and scheme) and the keys_token of
    the MS when it was checked; at most CHECK_MEMO_MAX_ENTRIES. Striped locks
    let threads reading one partition check it once. Renewed (empty, with new
    locks) in a fork child.
    """

    def __init__(self, max_entries: int):
        self.max_entries = int(max_entries)
        self.reset_after_fork()

    def reset_after_fork(self) -> None:
        self._lock = threading.Lock()
        self._check_locks = [threading.Lock() for _ in range(16)]
        self._entries: collections.OrderedDict[tuple, str] = collections.OrderedDict()
        self.stats: collections.Counter = collections.Counter()

    def check_lock(self, key: tuple) -> threading.Lock:
        return self._check_locks[hash(key) % len(self._check_locks)]

    def get(self, key: tuple) -> str | None:
        with self._lock:
            found = self._entries.get(key)
            if found is not None:
                self._entries.move_to_end(key)
            return found

    def put(self, key: tuple, outcome: str) -> None:
        with self._lock:
            self._entries[key] = outcome
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.stats.clear()

    def __len__(self) -> int:
        return len(self._entries)


CHECK_MEMO = _CheckMemo(CHECK_MEMO_MAX_ENTRIES)


def _max_cache_mib(table: Any, col: str) -> int | None:
    """The maximum tile cache size (MiB, 0: none) of the data manager of a
    column as it is now in the process (its MaxCacheSize property), or None
    if it cannot be told."""
    try:
        return int(table.getdmprop(col)["MaxCacheSize"])
    except Exception:
        return None


class _TileCacheBounds:
    """
    The bounds (MiB) of the tile caches of the data managers of the MAIN
    columns that channel-sliced reads of this process set while they read
    (``MSv2MainColumnArray._read_with``, see ``_channel_cache_mib``).
    casacore keeps one tile cache per tiled data manager, which every column
    it stores shares (e.g. DATA and FLAG in one TiledShapeStMan):
    ``setmaxcachesize`` of a column bounds that of its data manager. And
    python-casacore shares one table object per table in a process, so a
    bound applies to every handle of MAIN open in the process while it is
    set, and stays set as long as one of them is open. So the reads under
    way are kept per data manager (by its name, which is unique in a table;
    per column if it has none): the first of them records the maximum the
    data manager had before (``_max_cache_mib``; no bound is set if it
    cannot be told), the largest bound of the reads under way is set, and
    the last of them to end, whatever its column, sets the maximum before
    again. Renewed (no read under way) in a fork child.
    """

    def __init__(self):
        self.reset_after_fork()

    def reset_after_fork(self) -> None:
        self._lock = threading.Lock()
        # (MAIN path, ("data manager", name) or ("column", column)) ->
        # (bounds of the reads under way, maximum before)
        self._active: dict[tuple[str, tuple[str, str]], tuple[list[int], int]] = {}

    def __len__(self) -> int:
        return len(self._active)

    @contextlib.contextmanager
    def bounded(self, table: Any, ms_path: str, col: str, mib: int, dm_name: str = ""):
        """Bound the tile cache of the data manager of ``col`` (named
        ``dm_name``, "": not known, the column's reads alone are counted) to
        ``mib`` (MiB, or the largest bound of the other reads of its columns
        under way) while the block runs; the table must stay open until it
        ends."""
        owner = ("data manager", str(dm_name)) if dm_name else ("column", str(col))
        key = (os.path.realpath(ms_path), owner)
        mib = int(mib)
        with self._lock:
            entry = self._active.get(key)
            if entry is None:
                before = _max_cache_mib(table, col)
                if before is None:
                    entry = None
                else:
                    entry = ([], before)
            if entry is not None:
                bounds = entry[0] + [mib]
                table.setmaxcachesize(col, max(bounds))
                entry[0].append(mib)
                self._active[key] = entry
        try:
            yield
        finally:
            if entry is not None:
                with self._lock:
                    bounds, before = entry
                    bounds.remove(mib)
                    if not bounds:
                        del self._active[key]
                    try:
                        table.setmaxcachesize(col, max(bounds) if bounds else before)
                    except Exception as exc:  # (the values are read)
                        xradio_logger().debug(
                            f"The tile cache bound of {col} ({owner[0]} "
                            f"{owner[1]}) of {ms_path} was not reset: {exc}"
                        )


TILE_CACHE_BOUNDS = _TileCacheBounds()

# MAIN tables kept open between reads (KEPT_MAIN), at most: the least recently
# used is closed
KEPT_MAIN_MAX_TABLES = 8
# arcae instances of a kept MAIN (reads of an MS in parallel) when
# XRADIO_ARCAE_NINSTANCES is not set. Each instance has its own tile caches,
# and opening each takes about 5 ms in a new process: 2 read about as fast as
# 4 under 4 dask threads, with less memory, and open in half the time.
KEPT_MAIN_NINSTANCES = 2
# The bound (MiB) of the tile cache of every instance and storage manager of
# a kept MAIN when XRADIO_ARCAE_CACHE_MIB is not set (arcae's default, 128,
# holds too few tiles of all the channels of a band of rows to serve the
# next reads of other channels of the same rows)
KEPT_MAIN_CACHE_MIB = 256
# A kept MAIN is not used while one of its files whose writes its lock file
# may not show (``uncounted_files``) changed less than this long ago (ns): a
# write within the resolution of file times (a second on some file systems)
# may leave them as they are. (The times are those of the clock that stamps
# them, the server's on NFS: one behind the reader's by nearly as much would
# let such a write go unseen.)
KEPT_MAIN_RECENT_CHANGE_NS = 2_000_000_000


def _env_int(name: str, default: int | None, minimum: int) -> int | None:
    """An integer environment variable, at least ``minimum``; ``default`` if
    it is not set or not an integer."""
    try:
        return max(minimum, int(os.environ[name]))
    except (KeyError, ValueError):
        return default


def _main_state(
    ms_path: str, lock: TableLockInfo | None = None, key: tuple | None = None
) -> tuple | None:
    """
    The state on disk of the MAIN table of an MS that a kept handle is used
    for (KEPT_MAIN): the device and inode of its lock file (an MS written
    again at the path has another one), its synchronization data
    (``read_table_lock``: rows, columns and change counters, which every
    writer updates when it flushes; ``lock``, if the caller read it, with
    ``key``, MAIN's key in DATA_MANAGERS_MEMO, if it took that too) and its
    files whose writes these may not show (``uncounted_files``). None if the
    lock file or these files cannot be read, or one of these changed less
    than KEPT_MAIN_RECENT_CHANGE_NS ago.
    """
    try:
        stat = os.stat(table_file(ms_path, LOCK_FILE))
    except OSError:
        return None
    if lock is None:
        lock, key = read_table_lock(ms_path), None
    if lock is None or not lock.lock_ok:
        return None
    uncounted = uncounted_files(ms_path, lock, key)
    if uncounted is None:
        return None
    now = time.time_ns()
    if any(now - mtime < KEPT_MAIN_RECENT_CHANGE_NS for *_, mtime in uncounted):
        return None
    return stat.st_dev, stat.st_ino, lock, uncounted


def _open_kept_main(ms_path: str) -> Any:
    """MAIN of an MS opened for KEPT_MAIN: read-only, without locks, with
    XRADIO_ARCAE_NINSTANCES instances (default KEPT_MAIN_NINSTANCES) and tile
    caches of XRADIO_ARCAE_CACHE_MIB MiB per instance and storage manager
    (default KEPT_MAIN_CACHE_MIB; 0: unbounded)."""
    return tables.table(
        ms_path,
        readonly=True,
        lockoptions={"option": "usernoread"},
        ack=False,
        ninstances=_env_int("XRADIO_ARCAE_NINSTANCES", KEPT_MAIN_NINSTANCES, 1),
        cache_size=_env_int("XRADIO_ARCAE_CACHE_MIB", KEPT_MAIN_CACHE_MIB, 0),
    )


def _spare_fds(ms_path: str) -> bool:
    """Whether the process would have as many file descriptors free as the
    MAIN of the MS at ``ms_path`` opened for KEPT_MAIN takes (its storage
    manager files and lock file in every instance, at most) once it has
    opened it; True if its bound is not known."""
    try:
        import resource

        bound = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
        used = len(os.listdir("/dev/fd"))
        files = sum(name.startswith("table.f") for name in os.listdir(ms_path))
    except (ImportError, OSError):
        return True
    takes = _env_int("XRADIO_ARCAE_NINSTANCES", KEPT_MAIN_NINSTANCES, 1) * (files + 1)
    return bound == resource.RLIM_INFINITY or bound - used >= 2 * takes


class _KeptMain:
    """A kept MAIN handle, the state of MAIN it was opened at, and its reads
    under way."""

    __slots__ = ("table", "state", "users", "retired")

    def __init__(self, table: Any, state: tuple):
        self.table, self.state, self.users, self.retired = table, state, 0, False


class _KeptMainTables:
    """
    The MAIN tables of MSs kept open between the reads of this process, with
    arcae: the tiles a read loads serve the next reads of the MS (arcae's
    tile caches, per instance and storage manager), and a read opens no
    table. One handle per path of an MS, used while MAIN's state on disk
    (``_main_state``) is that of its open: closed, once its reads end, when a
    read sees that it changed, when a read with it fails, and when more than
    ``max_tables`` are kept (the least recently used). The open of an MS
    opens its MAIN while it builds the tree (``opened_ahead``), so that the
    first read finds it open. Not with
    python-casacore, which shares one table object per table in a process: a
    kept handle would keep the write lock and the writable state that a
    writer of the process leaves on it when it closes; nor with casatools.
    In a fork child, the parent's handles are neither used nor closed. Closed
    at exit.
    """

    def __init__(self, max_tables: int):
        self.max_tables = int(max_tables)
        self._inherited: list[_KeptMain] = []
        self._lock = threading.Lock()
        self._entries: collections.OrderedDict[str, _KeptMain] = (
            collections.OrderedDict()
        )

    def reset_after_fork(self) -> None:
        self._inherited.extend(self._entries.values())
        self._lock = threading.Lock()
        self._entries = collections.OrderedDict()

    def __len__(self) -> int:
        return len(self._entries)

    @contextlib.contextmanager
    def table(self, ms_path: str, state: tuple | None):
        """MAIN of ``ms_path`` for a read of MAIN in the state ``state`` on
        disk (``_main_state``, taken by the read or by a look it shares,
        DISK_STATES), and that state: the kept handle, or one that the read
        opens and closes (another backend than arcae, ``state`` None,
        ``max_tables`` 0, or the kept handle cannot be opened, say for too
        many open files: then the kept handles that no read uses are closed
        first; state None)."""
        if BACKEND != "arcae" or self.max_tables <= 0:
            state = None
        key, entry = ms_path, None
        if state is not None:
            with self._lock:
                try:
                    entry = self._entry(key, state)
                except Exception as exc:
                    xradio_logger().debug(f"MAIN of {ms_path} was not kept: {exc}")
                    for unused in [k for k, e in self._entries.items() if not e.users]:
                        self._retire(unused)
                else:
                    entry.users += 1
        if entry is None:
            with open_table_ro(ms_path) as table:
                yield table, None
            return
        read = False
        try:
            yield entry.table, state
            read = True
        finally:
            with self._lock:
                entry.users -= 1
                if not read and self._entries.get(key) is entry:
                    self._retire(key)
                else:
                    self._close_unused(entry)

    @contextlib.contextmanager
    def opened_ahead(self, ms_path: str):
        """
        While the open of the MS at ``ms_path`` builds its tree: MAIN opened
        as a read would (``table``), in a thread (arcae opens without the
        GIL), so that the first read finds it open; unless that would close
        the kept MAIN of another MS (``max_tables`` are kept) or leave the
        process fewer file descriptors free than MAIN takes (``_spare_fds``:
        the tree's tables are opened meanwhile), or MAIN's state on disk
        cannot be told (``_main_state`` None). The open waits for it at the
        end; an open that raises while it builds the tree closes it, unless
        it was kept before or a read uses it. If it cannot be opened, the
        reads open it themselves.
        """
        if BACKEND != "arcae" or self.max_tables <= 0:
            yield
            return
        opened: list[_KeptMain] = []
        thread = threading.Thread(
            target=self._open_ahead,
            args=(ms_path, opened),
            name="xradio-kept-main",
            daemon=True,
        )
        try:
            thread.start()
        except RuntimeError as exc:  # (no thread: the reads open MAIN)
            xradio_logger().debug(f"MAIN of {ms_path} was not opened ahead: {exc}")
            thread = None
        built = False
        try:
            yield
            built = True
        finally:
            if thread is not None:
                thread.join()
            if not built:
                with self._lock:
                    for entry in opened:
                        if not entry.users and self._entries.get(ms_path) is entry:
                            self._retire(ms_path)

    def _open_ahead(self, ms_path: str, opened: list[_KeptMain]) -> None:
        """The thread of ``opened_ahead``: ``opened`` gets the handle it
        opened, if any."""
        try:
            state = _main_state(ms_path)
            if state is None or not _spare_fds(ms_path):
                return
            with self._lock:
                kept = self._entries.get(ms_path)
                if kept is None and len(self._entries) >= self.max_tables:
                    return  # (an open closes no other MS's MAIN)
                entry = self._entry(ms_path, state)
                if entry is not kept:
                    opened.append(entry)
                # (what a read asks first, kept by a read-only handle)
                entry.table.nrows()
                entry.table.getcoldesc("TIME")
        except Exception as exc:
            xradio_logger().debug(f"MAIN of {ms_path} was not opened ahead: {exc}")

    def _entry(self, key: str, state: tuple) -> _KeptMain:
        """The kept handle of the MS at ``key`` opened at ``state`` (opened
        now if there is none), made the most recently used (holding the
        lock)."""
        entry = self._entries.get(key)
        if entry is not None and entry.state != state:
            self._retire(key)
            entry = None
        if entry is None:
            entry = _KeptMain(_open_kept_main(key), state)
            self._entries[key] = entry
            while len(self._entries) > self.max_tables:
                self._retire(next(iter(self._entries)))
        self._entries.move_to_end(key)
        return entry

    def close_all(self) -> None:
        """Close every kept handle (those in use once their reads end)."""
        with self._lock:
            for key in list(self._entries):
                self._retire(key)

    def _retire(self, key: str) -> None:
        entry = self._entries.pop(key)
        entry.retired = True
        self._close_unused(entry)

    @staticmethod
    def _close_unused(entry: _KeptMain) -> None:
        if entry.retired and not entry.users:
            try:
                entry.table.close()
            except Exception as exc:  # (the values were read)
                xradio_logger().debug(f"A kept MAIN table was not closed: {exc}")


KEPT_MAIN = _KeptMainTables(KEPT_MAIN_MAX_TABLES)
atexit.register(KEPT_MAIN.close_all)

# Bound of the MSs of which DISK_STATES keeps the latest look
DISK_STATES_MAX_ENTRIES = 1024


class _DiskStates:
    """
    The latest look at the state on disk of every MS that the reads of this
    process check, shared by the reads: the ``keys_state`` of the MS (about
    30 system calls) and the state of MAIN for KEPT_MAIN (``_main_state``,
    with arcae; else None). A read that started at ``started``
    (``time.monotonic_ns``, taken when it starts) takes the latest look if
    that began later, else a new look: it sees every write flushed before it
    started, as with a look of its own. The looks at an MS are taken holding
    a lock of the MS (never while holding KEPT_MAIN's or an index memo's),
    so the reads that started before a look began and wait for it take that
    one: reads under way at once share few looks, and do not wait for looks
    at other MSs. A look that raises is not kept: its error reaches the read
    that took it, and the next read takes a new look, which the reads
    waiting behind it may share. At most DISK_STATES_MAX_ENTRIES MSs.
    Renewed (empty, with new locks) in a fork child.
    """

    def __init__(self):
        self.reset_after_fork()

    def reset_after_fork(self) -> None:
        self._lock = threading.Lock()
        # (by MS path: when the latest look began and the states it found;
        # the lock held while a look is taken)
        self._latest: dict[str, tuple[int, tuple | None, tuple | None]] = {}
        self._look_locks: dict[str, threading.Lock] = {}

    def __len__(self) -> int:
        return len(self._latest)

    def get(self, ms_path: str, started: int) -> tuple[tuple | None, tuple | None]:
        """The state of MAIN for KEPT_MAIN and the ``keys_state`` of
        ``ms_path`` from a look that began after ``started``."""
        look = self._latest.get(ms_path)
        if look is None or look[0] <= started:
            with self._lock:
                look_lock = self._look_locks.get(ms_path)
                if look_lock is None:
                    if len(self._look_locks) >= DISK_STATES_MAX_ENTRIES:
                        self._look_locks.clear()
                        self._latest.clear()
                    look_lock = self._look_locks[ms_path] = threading.Lock()
            with look_lock:
                look = self._latest.get(ms_path)
                if look is None or look[0] <= started:
                    # (before the lock files are read: the reads that take
                    # this look started before it began, and it sees every
                    # write flushed before they started)
                    began = time.monotonic_ns()
                    found = {}
                    keys = keys_state(ms_path, found)
                    main = None
                    if BACKEND == "arcae":
                        # (with MAIN's lock file and its key in
                        # DATA_MANAGERS_MEMO as keys_state took them, if it did)
                        lock = keys[0][0] if keys and keys[0] else None
                        main = _main_state(ms_path, lock, found.get(ms_path))
                    look = (began, main, keys)
                    # (kept if no later look was: with the locks cleared
                    # meanwhile, looks at the MS may overlap)
                    with self._lock:
                        latest = self._latest.get(ms_path)
                        if latest is None or latest[0] < began:
                            self._latest[ms_path] = look
        return look[1], look[2]


DISK_STATES = _DiskStates()

# The bound (MiB) of the bands that reads keep for the reads of their other
# values (SHARED_BANDS: bands of tiles, cells of repeated weights), when
# XRADIO_MSV2_SHARED_BANDS_MIB is not set (0: none is kept)
SHARED_BANDS_MIB = 256
# Longest wait (s) of a read for a band that another read reads; then it
# reads its own values
SHARED_BAND_WAIT_S = 60.0
# A band that no read used for this long (s) is dropped (by the next read
# that needs room, else at most as long again later)
SHARED_BAND_IDLE_S = 10.0
# The most bands not kept of which SHARED_BANDS records the values that no
# read needed yet (the oldest dropped first; also to hold at most an eighth
# of its bound)
SHARED_BAND_RECORDS = 4096


class _SharedBand:
    """A band of SHARED_BANDS: the values of the rows of a read, its channels
    (of a repeated array, one) and every polarization (None until ``ready``
    is set, and if its read failed); which (channel, polarization) values no
    read needed yet, and whether every channel was needed by a read; the
    bytes claimed for it while it is read; when a read last used it."""

    __slots__ = ("values", "left", "channels_needed", "ready", "claimed", "used")

    def __init__(self, left: np.ndarray, nbytes: int):
        self.values: np.ndarray | None = None
        self.left = left
        self.channels_needed = not left.all(axis=1).any()
        self.ready = threading.Event()
        self.claimed = nbytes
        self.used = time.monotonic()


def _base_array(values: np.ndarray) -> np.ndarray:
    """The array that holds the values of ``values`` (of which it is a view)."""
    while isinstance(values.base, np.ndarray):
        values = values.base
    return values


class _SharedBands:
    """
    Bands of tiles read whole by the channel-sliced reads of a process (with
    the arcae shim: ``MSv2MainColumnArray._read_shared``) for the reads of
    their other values; likewise the cells of arrays repeated along frequency
    (``MSv2MainColumnArray._read_repeated``: a band of every channel and
    polarization of ranges of times and baselines).

    casacore reads whole tiles, and keeps few of them for the next read of
    another range of their channels or polarizations: a cache of one tile for
    a range of all the polarizations of whole tiles, each arcae instance its
    own. So the reads of the chunks of a band of tiles (chunks of channels
    across bands, one polarization of two per chunk) each read its tiles. Here
    the first read that needs part of a band reads it whole (``claim``,
    ``publish``); the others take their part, or wait while it is read. A
    band is dropped once every value was needed by a read (``claim``), and if
    its read failed. The bands kept and read, with their flags of the values
    no read needed yet, hold at most ``max_bytes`` (each array that kept
    bands are views of counted once; 0 keeps none): a band that does not fit
    is not kept, and the reads that need it read their own values, as
    without the store. A band is dropped before all its values
    were needed only to make room (the least recently used first), if no
    read used it for SHARED_BAND_IDLE_S or every channel was needed by a read
    (it waits for reads of other polarizations, which a selection of one
    polarization never makes), and by a timer once no read used it for
    SHARED_BAND_IDLE_S. Of a band not kept (no room, dropped, its read
    failed) the values that no read needed yet are recorded (at most
    SHARED_BAND_RECORDS bands, holding at most an eighth of ``max_bytes``):
    kept later, it is dropped once the reads of those values took them.
    Keyed by the read (its MS, the state of MAIN on disk, column, rows) and
    the band (of the cells of a repeated array: ranges of times and
    baselines). In a fork child, the parent's bands are not used.
    """

    def __init__(self, max_bytes: int):
        self.max_bytes = int(max_bytes)
        self.reset_after_fork()

    def reset_after_fork(self) -> None:
        """Empty, with a new lock (registered with os.register_at_fork)."""
        self._lock = threading.Lock()
        self._bands: collections.OrderedDict[tuple, _SharedBand] = (
            collections.OrderedDict()
        )
        # (the bytes and the number of bands of the arrays that the kept bands
        # are views of, by id)
        self._arrays: dict[int, list[int]] = {}
        self._nbytes = 0
        # (the values that no read needed yet of bands not kept, and their bytes)
        self._left: collections.OrderedDict[tuple, np.ndarray] = (
            collections.OrderedDict()
        )
        self._left_nbytes = 0
        # (the timer of the next drop of idle bands, while bands are kept)
        self._timer: threading.Timer | None = None

    def clear(self) -> None:
        """Empty."""
        timer = self._timer
        self.reset_after_fork()
        if timer is not None:
            timer.cancel()

    def __len__(self) -> int:
        return len(self._bands)

    @property
    def nbytes(self) -> int:
        return self._nbytes

    def claim(
        self,
        key: tuple,
        shape: tuple[int, int],
        nbytes: int,
        taken: tuple,
    ) -> tuple[_SharedBand | None, bool]:
        """
        The band of ``key`` (``shape``: its channels and polarizations) for a
        read that needs its values ``taken`` (channels, polarizations of the
        band: slices, or outer indices made by ``np.ix_``), and whether that
        read is the first to need it: then it reads it (``nbytes``) and calls
        ``publish``, also if the read fails; else it takes its values once
        ``ready``. (None, False) if the band is not kept, and no other read
        needs it or there is no room for it: the read reads its own values.
        """
        with self._lock:
            now = time.monotonic()
            band = self._bands.get(key)
            if band is not None:
                band.used = now
                band.left[taken] = False
                band.channels_needed = not band.left.all(axis=1).any()
                if band.ready.is_set() and not band.left.any():
                    self._drop(key, band)
                else:
                    self._bands.move_to_end(key)
                return band, False
            left = self._left.pop(key, None)
            if left is None:
                left = np.ones(shape, dtype=bool)
            else:
                self._left_nbytes -= left.nbytes
            left[taken] = False
            if not left.any():
                return None, False
            need = nbytes + left.nbytes  # (with its flags)
            for old_key, old in list(self._bands.items()):
                if self._nbytes + need <= self.max_bytes:
                    break
                # (idle, or every channel was needed by a read: the band waits
                # for reads of other polarizations, if any)
                if old.ready.is_set() and (
                    now - old.used >= SHARED_BAND_IDLE_S or old.channels_needed
                ):
                    self._drop(old_key, old)
                    self._record(old_key, old.left)
            if self._nbytes + need > self.max_bytes:
                self._record(key, left)
                return None, False
            band = self._bands[key] = _SharedBand(left, nbytes)
            self._nbytes += need
            return band, True

    def publish(self, key: tuple, band: _SharedBand, values: np.ndarray | None) -> None:
        """The values of a claimed band (None: its read failed)."""
        with self._lock:
            band.used = time.monotonic()
            kept = self._bands.get(key) is band  # (not if cleared meanwhile)
            if kept:
                self._nbytes -= band.claimed
            band.claimed = 0
            band.values = values
            if kept and (values is None or not band.left.any()):
                del self._bands[key]
                self._nbytes -= band.left.nbytes
                if values is None:
                    self._record(key, band.left)
            elif kept:
                array = _base_array(values)
                held = self._arrays.get(id(array))
                if held is None:
                    held = self._arrays[id(array)] = [array.nbytes, 0]
                    self._nbytes += array.nbytes
                held[1] += 1
                if self._timer is None:
                    self._start_timer()
        band.ready.set()

    def _start_timer(self) -> None:
        """Drop the idle bands in SHARED_BAND_IDLE_S (with the lock held)."""
        self._timer = threading.Timer(SHARED_BAND_IDLE_S, self._drop_idle)
        self._timer.daemon = True
        self._timer.start()

    def _drop_idle(self) -> None:
        """Drop the bands that no read used for SHARED_BAND_IDLE_S (their
        values left recorded); again later while bands are kept."""
        with self._lock:
            if threading.current_thread() is not self._timer:
                return  # (cleared meanwhile)
            now = time.monotonic()
            for key, band in list(self._bands.items()):
                if band.ready.is_set() and now - band.used >= SHARED_BAND_IDLE_S:
                    self._drop(key, band)
                    self._record(key, band.left)
            if self._bands:
                self._start_timer()
            else:
                self._timer = None

    def _record(self, key: tuple, left: np.ndarray) -> None:
        """Record the values ``left`` that no read needed yet of a band not
        kept."""
        if left.any():
            old = self._left.pop(key, None)
            if old is not None:
                self._left_nbytes -= old.nbytes
            self._left[key] = left
            self._left_nbytes += left.nbytes
            while len(self._left) > SHARED_BAND_RECORDS or (
                self._left_nbytes > self.max_bytes // 8
            ):
                self._left_nbytes -= self._left.popitem(last=False)[1].nbytes

    def _drop(self, key: tuple, band: _SharedBand) -> None:
        """Drop a band (if kept)."""
        if self._bands.get(key) is not band:
            return
        del self._bands[key]
        self._nbytes -= band.left.nbytes
        if band.claimed:
            self._nbytes -= band.claimed
            band.claimed = 0
        elif band.values is not None:
            array_id = id(_base_array(band.values))
            held = self._arrays[array_id]
            held[1] -= 1
            if not held[1]:
                del self._arrays[array_id]
                self._nbytes -= held[0]


SHARED_BANDS = _SharedBands(
    _env_int("XRADIO_MSV2_SHARED_BANDS_MIB", SHARED_BANDS_MIB, 0) * 2**20
)


def _runs_mask(starts: np.ndarray, ends: np.ndarray, r0: int, r1: int) -> np.ndarray:
    """Which rows of [r0, r1) are in the runs [starts, ends) (ascending,
    disjoint)."""
    i0 = int(np.searchsorted(ends, r0, side="right"))
    i1 = int(np.searchsorted(starts, r1, side="left"))
    delta = np.zeros(r1 - r0 + 1, dtype=np.int64)
    np.add.at(delta, np.clip(starts[i0:i1], r0, r1) - r0, 1)
    np.add.at(delta, np.clip(ends[i0:i1], r0, r1) - r0, -1)
    return np.cumsum(delta[:-1]) > 0


def available_partition_keys(maps: PartitionKeyMaps) -> set[str]:
    """The partition keys an MS has (create_partitions groups by those of
    the scheme), with these FIELD / SOURCE / STATE lookups."""
    frame = pd.DataFrame(
        {name: np.zeros(0, dtype=np.int32) for name in PARTITION_MAIN_KEY_COLUMNS}
    )
    _add_derived_columns(frame, maps)
    return set(frame.columns)


def _key_matches(
    column: np.ndarray, key: str, value: Any, maps: PartitionKeyMaps
) -> np.ndarray | str:
    """
    Which rows have the partition key ``key`` equal to ``value``, from the
    values of its MAIN key column (``_KEY_COLUMN``); a derived key is looked
    up in FIELD / SOURCE / STATE as create_partitions looks it up (numpy
    indexing: a negative STATE_ID counts from the last STATE row). Or why
    that cannot be told: a value beyond the rows of the looked up table
    (create_partitions fails on it).
    """
    if key not in _KEY_LOOKUP:
        return column == value
    lookup = np.asarray(getattr(maps, _KEY_LOOKUP[key]))
    n = lookup.shape[0]
    outside = (column < -n) | (column >= n)
    if outside.any():
        return (
            f"cannot be derived: {_KEY_COLUMN[key]} {int(column[np.argmax(outside)])} "
            f"is beyond the {n} rows of its table"
        )
    hits = np.flatnonzero(lookup == value)
    return np.isin(column, np.concatenate([hits, hits - n]))


class _IndexEntry:
    """
    The (time, baseline) index of the rows of a partition, by time: rows
    (int64, ascending), their time and baseline indices (int32), the order of
    the rows by time (int64, None if the rows are time-ordered) and, for every
    time index t, the first position of that order with a time index >= t.
    Also the grid's unique times (Unix seconds) and the antennas of its
    baselines, against which a read checks the rows it reads (None: not
    checked, for indices made without them in tests), and the read plans
    made with it (``PartitionIndex.read_plan``).
    """

    __slots__ = (
        "rows",
        "tidxs",
        "bidxs",
        "order",
        "time_bounds",
        "utime",
        "baseline_ant1",
        "baseline_ant2",
        "nbytes",
        "plans",
        "plans_nbytes",
        "plans_lock",
    )

    def __init__(
        self,
        rows: np.ndarray,
        tidxs: np.ndarray,
        bidxs: np.ndarray,
        n_times: int,
        utime: np.ndarray | None = None,
        baseline_ant1: np.ndarray | None = None,
        baseline_ant2: np.ndarray | None = None,
    ):
        self.rows = np.array(rows, dtype=np.int64)
        self.tidxs = np.array(tidxs, dtype=np.int32)
        self.bidxs = np.array(bidxs, dtype=np.int32)
        if not self.rows.shape == self.tidxs.shape == self.bidxs.shape:
            raise ValueError(
                f"Got {self.tidxs.size} time and {self.bidxs.size} baseline indices "
                f"for {self.rows.size} rows"
            )
        if utime is None:
            self.utime = self.baseline_ant1 = self.baseline_ant2 = None
        else:
            self.utime = np.array(utime, dtype=np.float64)
            self.baseline_ant1 = np.array(baseline_ant1, dtype=np.int32)
            self.baseline_ant2 = np.array(baseline_ant2, dtype=np.int32)
        if self.tidxs.size < 2 or bool(np.all(np.diff(self.tidxs) >= 0)):
            self.order = None
            sorted_tidxs = self.tidxs
        else:
            self.order = np.argsort(self.tidxs, kind="stable").astype(np.int64)
            sorted_tidxs = self.tidxs[self.order]
        self.time_bounds = np.searchsorted(
            sorted_tidxs, np.arange(int(n_times) + 1)
        ).astype(np.int64)
        self.nbytes = sum(
            values.nbytes
            for values in (
                self.rows,
                self.tidxs,
                self.bidxs,
                self.time_bounds,
                self.order,
                self.utime,
                self.baseline_ant1,
                self.baseline_ant2,
            )
            if values is not None
        )
        self.plans: dict[tuple, _ReadPlan] = {}
        self.plans_nbytes = 0
        self.plans_lock = threading.Lock()

    def keep_read_plan(self, key: tuple, plan: "_ReadPlan") -> None:
        """Keep a read plan made with the index: all are dropped when they
        would take more than READ_PLANS_MAX_FACTOR times the index's bytes."""
        limit = READ_PLANS_MAX_FACTOR * self.nbytes
        if plan.nbytes > limit:
            return
        with self.plans_lock:
            if self.plans_nbytes + plan.nbytes > limit:
                self.plans.clear()
                self.plans_nbytes = 0
            old = self.plans.pop(key, None)  # (made by another read meanwhile)
            if old is not None:
                self.plans_nbytes -= old.nbytes
            self.plans[key] = plan
            self.plans_nbytes += plan.nbytes


class _ReadPlan:
    """
    The rows of a (time, baseline) selection of a partition
    (``PartitionIndex.read_plan``): their ``RowGridPlan`` on the grid of the
    selection, their positions in the index, and the (time, baseline) cells
    of that grid without a row (None if every cell has one). Read-only:
    shared by the reads of the selection.
    """

    __slots__ = ("grid", "positions", "cells_without_rows", "nbytes")

    def __init__(self, grid: Any, positions: np.ndarray, n_baselines: int):
        self.grid, self.positions = grid, positions
        self.cells_without_rows = None
        if not grid.grid_is_full:
            without = np.ones(grid.ncells, dtype=bool)
            without[grid.gidx] = False
            self.cells_without_rows = np.divmod(np.flatnonzero(without), n_baselines)
        arrays = [
            grid.rows,
            grid.gidx,
            grid.direct_offsets,
            grid.direct_lengths,
            grid.scatter_idx,
            positions,
            *(self.cells_without_rows or ()),
        ]
        self.nbytes = sum(values.nbytes for values in arrays)
        for values in arrays:
            values.flags.writeable = False


class _IndexMemo:
    """
    Per-process LRU memo of partition indices, bounded by bytes (the most
    recently used entry is always kept), keyed by ``PartitionIndex.memo_key``
    (no per-open part: re-opening an MS gives the same keys), with striped
    locks for the rebuilds (``build_lock``). Renewed (empty, with new locks)
    in a fork child.
    """

    def __init__(self, max_bytes: int):
        self.max_bytes = int(max_bytes)
        self.reset_after_fork()

    def get(self, key: tuple, count: bool = True) -> _IndexEntry | None:
        with self._lock:
            entry = self._entries.get(key)
            if count:
                self.stats["misses" if entry is None else "hits"] += 1
            if entry is not None:
                self._entries.move_to_end(key)
            return entry

    def build_lock(self, key: tuple) -> threading.Lock:
        """The lock held while the index of ``key`` is rebuilt (one of
        INDEX_BUILD_LOCKS, by hash). It is never taken holding the casatools
        lock (the rebuild takes that one)."""
        return self._build_locks[hash(key) % len(self._build_locks)]

    def put(self, key: tuple, entry: _IndexEntry) -> None:
        with self._lock:
            old = self._entries.pop(key, None)
            if old is not None:
                self._nbytes -= old.nbytes
            self._entries[key] = entry
            self._nbytes += entry.nbytes
            while self._nbytes > self.max_bytes and len(self._entries) > 1:
                _, evicted = self._entries.popitem(last=False)
                self._nbytes -= evicted.nbytes
                self.stats["evictions"] += 1

    def discard(self, key: tuple, entry: Any = None) -> None:
        """Remove the entry of ``key`` (only if it is ``entry``, when given:
        another thread may have replaced it meanwhile)."""
        with self._lock:
            found = self._entries.get(key)
            if found is not None and (entry is None or found is entry):
                del self._entries[key]
                self._nbytes -= found.nbytes
                self.stats["discards"] += 1

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._nbytes = 0
            self.stats.clear()

    @property
    def nbytes(self) -> int:
        return self._nbytes

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: tuple) -> bool:
        return key in self._entries

    def reset_after_fork(self) -> None:
        """Empty, with new locks (registered with os.register_at_fork)."""
        self._lock = threading.Lock()
        self._build_locks = [threading.Lock() for _ in range(INDEX_BUILD_LOCKS)]
        self._entries: collections.OrderedDict[tuple, _IndexEntry] = (
            collections.OrderedDict()
        )
        self._nbytes = 0
        self.stats: collections.Counter = collections.Counter()


INDEX_MEMO = _IndexMemo(INDEX_MEMO_MAX_BYTES)

if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=INDEX_MEMO.reset_after_fork)
    os.register_at_fork(after_in_child=CHECK_MEMO.reset_after_fork)
    os.register_at_fork(after_in_child=TILE_CACHE_BOUNDS.reset_after_fork)
    os.register_at_fork(after_in_child=KEPT_MAIN.reset_after_fork)
    os.register_at_fork(after_in_child=DISK_STATES.reset_after_fork)
    os.register_at_fork(after_in_child=SHARED_BANDS.reset_after_fork)
    os.register_at_fork(after_in_child=KEYS_TOKEN_MEMO.clear)


def clear_index_memo() -> None:
    """Empty the per-process memos of partition indices and checks (for
    tests: as in another process)."""
    INDEX_MEMO.clear()
    CHECK_MEMO.clear()
    WEIGHT_SPECTRUM_CHECKED.clear()


class PartitionIndex:
    """
    The MAIN rows of a partition and its (time, baseline) grid, as when the MS
    was opened: the rows as runs, the number of MAIN rows, the grid shape and
    its token (``index_token``), and the keys that select its rows. The (time,
    baseline) index of every row is taken from the per-process memo
    (``INDEX_MEMO``), or rebuilt from the MS (``calc_indx_for_row_split``, the
    converter's own) and checked against the shape and token. Pickles to
    these fields only (not its memo key, made by every process).

    Parameters
    ----------
    ms_path : str
        Absolute path of the MS.
    starts, lengths : np.ndarray
        Runs of the partition's MAIN rows (ascending).
    main_nrows : int
        Rows of the MAIN table when the MS was opened.
    shape : tuple[int, int]
        (n_times, n_baselines) of the partition's grid.
    token : str
        ``index_token`` of the grid.
    keys_token : str | None, optional
        ``keys_token`` of the MS (MAIN's ROW_KEY_COLUMNS: the grid's TIME,
        ANTENNA1, ANTENNA2 and the partition key columns; FIELD, STATE and
        SOURCE) taken before the partitions were computed: while it is
        unchanged, the partition is as when the MS was opened. None: always
        checked (``check``).
    grouping : tuple[tuple[str, Any], ...], optional
        ``partition_grouping`` of the partition: the keys that select its
        rows (``check``: the MAIN rows that have them must be its rows).
    scheme : tuple[str, ...], optional
        The partition scheme (with MANDATORY_PARTITION_KEYS, the keys the MS
        must still have exactly those of ``grouping`` of).
    """

    __slots__ = (
        "ms_path",
        "starts",
        "lengths",
        "main_nrows",
        "shape",
        "token",
        "keys_token",
        "grouping",
        "scheme",
        "_memo_key",
    )

    def __init__(
        self,
        ms_path: str,
        starts: np.ndarray,
        lengths: np.ndarray,
        main_nrows: int,
        shape: tuple[int, int],
        token: str,
        keys_token: str | None = None,
        grouping: tuple[tuple[str, Any], ...] = (),
        scheme: tuple[str, ...] | list[str] = (),
    ):
        self.ms_path = str(ms_path)
        self.starts = np.asarray(starts, dtype=np.int64)
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.main_nrows = int(main_nrows)
        self.shape = tuple(int(n) for n in shape)
        self.token = str(token)
        self.keys_token = None if keys_token is None else str(keys_token)
        self.grouping = tuple((str(key), value) for key, value in grouping)
        self.scheme = tuple(str(key) for key in scheme)
        self._memo_key = None
        if len(self.shape) != 2:
            raise ValueError(f"A (time, baseline) shape is expected, got {shape}")

    @classmethod
    def seed(
        cls,
        ms_path: str,
        built: Any,
        keys_token: str | None = None,
        grouping: tuple[tuple[str, Any], ...] = (),
        scheme: tuple[str, ...] | list[str] = (),
    ) -> "PartitionIndex":
        """
        The index of a partition built by ``conversion.build_partition`` (a
        ``BuiltPartition``, inside its context), with the build's (time,
        baseline) indices put in the memo: in this process the reads use
        exactly the build's index. ``keys_token``: the ``keys_token`` of the
        MS taken before the partitions were computed; ``grouping``: the
        partition's ``partition_grouping``; ``scheme``: the partition scheme.
        """
        rows = built.main_rows.rows
        starts, lengths = rows_to_runs(rows)
        index = cls(
            ms_path,
            starts,
            lengths,
            built.main_rows.table.nrows(),
            built.time_baseline_shape,
            index_token(
                built.utime,
                built.baseline_ant1,
                built.baseline_ant2,
                built.time_baseline_shape,
            ),
            keys_token,
            grouping,
            scheme,
        )
        INDEX_MEMO.put(
            index.memo_key(),
            _IndexEntry(
                rows,
                built.tidxs,
                built.bidxs,
                index.shape[0],
                built.utime,
                built.baseline_ant1,
                built.baseline_ant2,
            ),
        )
        return index

    def __getstate__(self) -> dict:
        return {
            name: getattr(self, name) for name in self.__slots__ if name != "_memo_key"
        }

    def __setstate__(self, state: dict) -> None:
        self._memo_key = None
        for name, value in state.items():
            setattr(self, name, value)

    @property
    def nrows(self) -> int:
        """Number of rows of the partition."""
        return int(self.lengths.sum())

    def memo_key(self) -> tuple:
        """Key of the index in INDEX_MEMO (made once per process: the real
        path of the MS and a digest of the rows, which every read uses)."""
        if self._memo_key is None:
            self._memo_key = (
                os.path.realpath(self.ms_path),
                self.main_nrows,
                _runs_digest(self.starts, self.lengths),
                self.token,
            )
        return self._memo_key

    def entry(self) -> _IndexEntry:
        """The index of the rows (from the memo, or rebuilt from the MS: once,
        when several threads miss it)."""
        key = self.memo_key()
        entry = INDEX_MEMO.get(key)
        if entry is None:
            with INDEX_MEMO.build_lock(key):
                # (another thread may have rebuilt it meanwhile)
                entry = INDEX_MEMO.get(key, count=False)
                if entry is None:
                    entry = self._rebuild()
                    INDEX_MEMO.put(key, entry)
        return entry

    def changed_error(self, what: str) -> MSv2ChangedError:
        """The error raised when the MS no longer matches this index."""
        return MSv2ChangedError(
            f"{self.ms_path} changed since it was opened ({what}); open it again"
        )

    def verify_current(self) -> None:
        """
        Raise MSv2ChangedError if the partition is no longer the one of the
        open: MAIN has another number of rows, or ``check`` finds that its rows
        or grid changed. For the lazy arrays of a partition that read no MAIN
        rows (OnesArray) or other tables (the pointing_xds, whose rows are
        selected by the time range and antennas of the partition's rows).
        """
        started = time.monotonic_ns()
        with casatools_serialized():
            table = None
            try:
                with open_table_ro(self.ms_path) as table:
                    main_nrows = table.nrows()
                    if main_nrows != self.main_nrows:
                        raise self.changed_error(
                            f"the MAIN table has {main_nrows} rows, "
                            f"{self.main_nrows} when it was opened"
                        )
                    self.check(table, DISK_STATES.get(self.ms_path, started)[1])
            finally:
                table = None  # (casatools: released holding the lock)

    def _rebuild(self) -> _IndexEntry:
        """Rebuild the index from the MS with the converter's
        calc_indx_for_row_split, checking the number of MAIN rows, the grid
        shape and its token."""
        with casatools_serialized():
            with open_table_ro(self.ms_path) as main_tb:
                main_nrows = main_tb.nrows()
                if main_nrows != self.main_nrows:
                    raise self.changed_error(
                        f"the MAIN table has {main_nrows} rows, "
                        f"{self.main_nrows} when it was opened"
                    )
                entry = self._index_from(main_tb)
            del main_tb  # (casatools: destroyed holding the lock)
        if isinstance(entry, str):
            raise self.changed_error(entry)
        return entry

    def _index_from(self, main_tb: Any) -> "_IndexEntry | str":
        """The index of the rows made from an opened MAIN table
        (calc_indx_for_row_split), or why its grid is not that of the open
        (its shape or token)."""
        INDEX_MEMO.stats["rebuilds"] += 1
        rows = runs_to_rows(self.starts, self.lengths)
        main_rows = MainTableRows(main_tb, rows)
        try:
            tidxs, bidxs, ant1, ant2, utime = calc_indx_for_row_split(main_rows)
        finally:
            main_rows.close()
        del main_rows
        shape = (len(utime), len(ant1))
        if shape != self.shape:
            return (
                f"the rows of a partition have a (time, baseline) grid of {shape}, "
                f"{self.shape} when it was opened"
            )
        if index_token(utime, ant1, ant2, shape) != self.token:
            return (
                "the times or baselines of the rows of a partition differ from "
                "those when it was opened"
            )
        return _IndexEntry(rows, tidxs, bidxs, self.shape[0], utime, ant1, ant2)

    def rows_moved(
        self, table: Any, rows: np.ndarray, positions: np.ndarray, entry: _IndexEntry
    ) -> str:
        """
        Whether ``rows`` (ascending, at ``positions`` of the index) no longer
        have the TIME, ANTENNA1 and ANTENNA2 of their (time, baseline) cell
        in ``entry``: the description of the first difference, or "". A read
        places the values of a row with the index, so an index whose rows
        moved (keys rewritten in place since it was made) must be made
        again from the MS (see MSv2MainColumnArray._read_selection).
        """
        if entry.utime is None:
            return ""
        for col, expected in (
            ("TIME", entry.utime[entry.tidxs[positions]]),
            ("ANTENNA1", entry.baseline_ant1[entry.bidxs[positions]]),
            ("ANTENNA2", entry.baseline_ant2[entry.bidxs[positions]]),
        ):
            values = read_column_rows(table, col, rows)
            if col == "TIME":
                values = convert_casacore_time(values, False)
            if not np.array_equal(values, expected):
                changed = int(rows[np.flatnonzero(values != expected)[0]])
                return f"the {col} of MAIN row {changed} changed"
        return ""

    def check(self, table: Any, state: tuple | None = None) -> bool:
        """
        Whether the partition is known to be as when the MS was opened, so
        that a read need not check the keys of its rows one by one: no write
        of MAIN's key columns or of FIELD, STATE and SOURCE was flushed since
        (``keys_token`` unchanged) and no handle of this process has MAIN open
        for writing.

        Otherwise the whole partition is checked against the MS as it is now,
        once per state of the MS in a process (memoised by its current
        ``keys_token``; on every read while it cannot be told): its rows must
        be exactly the MAIN rows that are in it now (``membership_change``)
        and their (time, baseline) grid that of the open (its index is made
        again from the MS and put in the memo). MSv2ChangedError if not; then
        False: the read checks the TIME, ANTENNA1 and ANTENNA2 of its rows
        against the index it reads with (``rows_moved``).

        Parameters
        ----------
        table : Any
            The MAIN table, opened by the read (with the number of rows of
            the open).
        state : tuple | None, optional
            The ``keys_state`` of the MS that the read took (DISK_STATES),
            by default taken here.

        Returns
        -------
        bool
            True if the partition is as when the MS was opened.

        Raises
        ------
        MSv2ChangedError
            If the rows or the grid of the partition changed.
        """
        current = current_keys_token(table, self.ms_path, state)
        if current is not None and current == self.keys_token:
            return True
        key = None
        if current is not None:
            key = (self.memo_key(), self.grouping, self.scheme, current)
        if key is None:
            outcome = self._check_now(table)
        else:
            with CHECK_MEMO.check_lock(key):
                outcome = CHECK_MEMO.get(key)
                if outcome is None:
                    outcome = self._check_now(table)
                    CHECK_MEMO.put(key, outcome)
        if outcome:
            raise self.changed_error(outcome)
        return False

    def _check_now(self, table: Any) -> str:
        """The check of ``check``: "" (the index made again is put in the
        memo), or why the partition changed."""
        CHECK_MEMO.stats["checks"] += 1
        changed = self.membership_change(table)
        if changed:
            return changed
        entry = self._index_from(table)
        if isinstance(entry, str):
            return entry
        INDEX_MEMO.put(self.memo_key(), entry)
        return ""

    def membership_change(self, table: Any) -> str:
        """
        Whether the rows of the partition (its runs) are no longer exactly
        the MAIN rows that create_partitions_with_main_rows would put in it
        now: the rows that have its grouping keys (``grouping``, from the MAIN
        key columns and FIELD, SOURCE and STATE as they are now; an ANTENNA1
        partition: autocorrelations of its antenna), in an MS that has the
        same partition keys (MANDATORY_PARTITION_KEYS and the scheme's) as
        when it was opened. The description of the first difference, or "".
        Reads the key columns of every MAIN row (in windows of
        CHECK_WINDOW_ROWS rows) and FIELD, SOURCE and STATE.

        Parameters
        ----------
        table : Any
            The opened MAIN table.
        """
        maps = partition_key_maps(self.ms_path)
        available = available_partition_keys(maps)
        grouping = dict(self.grouping)
        for key in dict.fromkeys((*MANDATORY_PARTITION_KEYS, *self.scheme)):
            if (key in available) != (key in grouping):
                now = "now has" if key in available else "no longer has"
                return (
                    f"the MS {now} the partition key {key}: its partitions are made "
                    "with it"
                )
        columns = sorted({_KEY_COLUMN[key] for key in grouping})
        if "ANTENNA1" in grouping:
            columns.append("ANTENNA2")
        ends = self.starts + self.lengths
        nrows = int(table.nrows())
        for r0 in range(0, nrows, CHECK_WINDOW_ROWS):
            r1 = min(nrows, r0 + CHECK_WINDOW_ROWS)
            window = np.arange(r0, r1, dtype=np.int64)
            values = {col: read_column_rows(table, col, window) for col in columns}
            del window
            matches = {}
            for key, value in grouping.items():
                found = _key_matches(values[_KEY_COLUMN[key]], key, value, maps)
                if isinstance(found, str):
                    return f"the {key} of MAIN rows {r0}..{r1 - 1} {found}"
                matches[key] = found
            if "ANTENNA1" in grouping:
                matches["ANTENNA2"] = values["ANTENNA2"] == grouping["ANTENNA1"]
            member = np.logical_and.reduce(list(matches.values()))
            expected = _runs_mask(self.starts, ends, r0, r1)
            differ = np.flatnonzero(member != expected)
            if differ.size == 0:
                continue
            first = int(differ[0])
            row = r0 + first
            if member[first]:
                keys = ", ".join(f"{key} {value!r}" for key, value in grouping.items())
                return (
                    f"MAIN row {row} has the keys of the partition now ({keys}): it "
                    "was in another partition when the MS was opened"
                )
            key = next(key for key, match in matches.items() if not match[first])
            column = values[_KEY_COLUMN.get(key, key)]
            now = column[first]
            if key in _KEY_LOOKUP:
                now = getattr(maps, _KEY_LOOKUP[key])[now]
            now = now.item() if isinstance(now, np.generic) else now
            value = grouping.get(key, grouping.get("ANTENNA1"))
            return (
                f"MAIN row {row} has the {key} {now!r}, {value!r} when it was "
                "opened: it is in another partition now"
            )
        return ""

    def discard(self, entry: _IndexEntry) -> None:
        """Remove ``entry`` from the memo (rebuilt on the next read)."""
        INDEX_MEMO.discard(self.memo_key(), entry)

    def select(
        self,
        t0: int,
        t1: int,
        b0: int,
        b1: int,
        entry: _IndexEntry | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        The rows of the times [t0, t1) and baselines [b0, b1) of the grid, in
        ascending order, and the flat cell of every row in the (t1 - t0,
        b1 - b0) block grid.

        Parameters
        ----------
        t0, t1, b0, b1 : int
            Time and baseline ranges.
        entry : _IndexEntry | None, optional
            The index (``entry()``), by default looked up.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Rows (int64, ascending) and block cells (int64).
        """
        rows, cells, _ = self.select_outer(
            np.arange(t0, t1, dtype=np.int64),
            np.arange(b0, b1, dtype=np.int64),
            entry,
        )
        return rows, cells

    def select_outer(
        self,
        times: np.ndarray,
        baselines: np.ndarray,
        entry: _IndexEntry | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        The rows of the times ``times`` and baselines ``baselines`` of the
        grid (sorted unique indices), in ascending order, and the flat cell
        of every row in the (len(times), len(baselines)) grid of the
        selection; also the positions of the rows in the index.

        Parameters
        ----------
        times, baselines : np.ndarray
            Time and baseline indices (ascending, unique).
        entry : _IndexEntry | None, optional
            The index (``entry()``), by default looked up.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray]
            Rows (int64, ascending), selection cells (int64) and positions
            of the rows in the index (int64).
        """
        if entry is None:
            entry = self.entry()
        times = np.asarray(times, dtype=np.int64)
        baselines = np.asarray(baselines, dtype=np.int64)
        if times.size == 0 or baselines.size == 0:
            empty = np.empty(0, dtype=np.int64)
            return empty, empty.copy(), empty.copy()
        if is_range(times):
            t0, t1 = int(times[0]), int(times[-1]) + 1
            lo, hi = int(entry.time_bounds[t0]), int(entry.time_bounds[t1])
            pos = np.arange(lo, hi, dtype=np.int64)
            time_position = None
        else:
            lo, hi = entry.time_bounds[times], entry.time_bounds[times + 1]
            counts = hi - lo
            # the positions of the time ranges, concatenated
            pos = np.repeat(lo - (np.cumsum(counts) - counts), counts) + np.arange(
                int(counts.sum()), dtype=np.int64
            )
            time_position = np.full(self.shape[0], -1, dtype=np.int64)
            time_position[times] = np.arange(times.size)
        if entry.order is not None:
            pos = np.sort(entry.order[pos])
        # (else ascending: the times are, and so are their ranges)
        bidxs = entry.bidxs[pos].astype(np.int64)
        if is_range(baselines):
            b0, b1 = int(baselines[0]), int(baselines[-1]) + 1
            if b0 > 0 or b1 < self.shape[1]:
                keep = (bidxs >= b0) & (bidxs < b1)
                pos, bidxs = pos[keep], bidxs[keep]
            baseline_cell = bidxs - b0
        else:
            baseline_position = np.full(self.shape[1], -1, dtype=np.int64)
            baseline_position[baselines] = np.arange(baselines.size)
            baseline_cell = baseline_position[bidxs]
            keep = baseline_cell >= 0
            pos, baseline_cell = pos[keep], baseline_cell[keep]
        tidxs = entry.tidxs[pos].astype(np.int64)
        time_cell = (
            tidxs - int(times[0]) if time_position is None else time_position[tidxs]
        )
        cells = time_cell * baselines.size + baseline_cell
        return entry.rows[pos], cells, pos

    def read_plan(
        self, times: np.ndarray, baselines: np.ndarray, entry: _IndexEntry
    ) -> _ReadPlan:
        """
        The rows of the times ``times`` and baselines ``baselines`` of the grid
        (``select_outer``) planned for a read into the grid of the selection
        (``make_row_grid_plan``). Kept by the index ``entry`` for ranges of
        times and baselines (those of the blocks of the lazy arrays): the
        reads of the channel and polarization blocks of a (time, baseline)
        block, and of every column, share one plan.
        """
        key = None
        if times.size and baselines.size and is_range(times) and is_range(baselines):
            key = (int(times[0]), times.size, int(baselines[0]), baselines.size)
            plan = entry.plans.get(key)
            if plan is not None:
                return plan
        rows, cells, positions = self.select_outer(times, baselines, entry)
        plan = _ReadPlan(
            make_row_grid_plan(rows, cells, times.size * baselines.size),
            positions,
            baselines.size,
        )
        if key is not None:
            entry.keep_read_plan(key, plan)
        return plan


# --- the lazy data variables --------------------------------------------------


def _tile_bytes(cube: dict, tile: list[int], dtype: np.dtype) -> int:
    """Bytes of one tile of a hypercube: its BucketSize, or the tile's
    elements (bits for booleans, which the tiled storage managers store as
    bits)."""
    bucket = int(cube.get("BucketSize", 0) or 0)
    if bucket > 0:
        return bucket
    elements = int(np.prod(tile, dtype=np.int64))
    if dtype.kind == "b":
        return -(-elements // 8)
    return elements * dtype.itemsize


def channel_tiling(
    storage: ColumnStorage | None, cell_shape: tuple[int, ...], dtype: DTypeLike
) -> tuple[int, int]:
    """
    How the channels of the cells of a column are tiled, from the hypercubes
    of its tiled storage manager (``column_storage``): the hypercubes of the
    cells of shape ``cell_shape`` (2-D, numpy order (chan, pol)) all have
    tiles of the same number of channels T (at most the cell's channels:
    tiles of more channels hold all of them).

    Parameters
    ----------
    storage : ColumnStorage | None
        How the column is stored (None: not known).
    cell_shape : tuple[int, ...]
        Cell shape of the partition (numpy order).
    dtype : DTypeLike
        dtype of the column's values (for the tile size if a hypercube does
        not give its BucketSize).

    Returns
    -------
    tuple[int, int]
        (T, band_bytes): the channels of a tile, and the bytes of the tiles
        that hold one band of T channels of all polarizations for the rows of
        one tile (the largest among the hypercubes). (0, 0) if the channels
        are not tiled that way: not a plain table, another storage manager,
        no hypercube of that cell shape, hypercubes of other channel tiles,
        or the storage could not be described.
    """
    if (
        storage is None
        or storage.error
        or not storage.plain
        or storage.dm_type not in CHANNEL_TILED_DM_TYPES
        or len(cell_shape) != 2
    ):
        return 0, 0
    n_chan, n_pol = (int(n) for n in cell_shape)
    dtype = np.dtype(dtype)
    channels, band_bytes = set(), 0
    try:
        for cube in storage.hypercubes:
            cube_shape = [int(n) for n in np.asarray(cube.get("CubeShape", []))]
            cube_cell = cube.get("CellShape")
            cube_cell = cube_shape[:-1] if cube_cell is None else cube_cell
            if [int(n) for n in np.asarray(cube_cell)] != [n_pol, n_chan]:
                continue  # (cells of another shape: Fortran order)
            tile = [int(n) for n in np.asarray(cube.get("TileShape", []))]
            if len(tile) != 3 or min(tile) < 1:
                return 0, 0
            channels.add(tile[1])
            pol_tiles = -(-n_pol // tile[0])
            band_bytes = max(band_bytes, pol_tiles * _tile_bytes(cube, tile, dtype))
    except (TypeError, ValueError):
        return 0, 0
    if len(channels) != 1:
        return 0, 0
    return min(channels.pop(), n_chan), band_bytes


def tiles_hold_all_polarizations(
    storage: ColumnStorage | None, cell_shape: tuple[int, ...]
) -> bool:
    """
    Whether the tiles of a column with a channel tiling (``channel_tiling``)
    hold all the polarizations of its cells of shape ``cell_shape`` (numpy
    order (chan, pol)) in every hypercube of them, as CASA tiles them. A
    sliced read of fewer polarizations then reads them all
    (``read_rows_to_grid(cell_pols=)``): casacore copies the values of a
    range of fewer one by one, several times slower; from tiles of fewer, it
    would read more tiles.
    """
    if not channel_tiling(storage, cell_shape, np.uint8)[0]:
        return False
    n_chan, n_pol = (int(n) for n in cell_shape)
    for cube in storage.hypercubes:
        cube_cell = cube.get("CellShape")
        if cube_cell is None:
            cube_cell = np.asarray(cube.get("CubeShape", []))[:-1]
        if [int(n) for n in np.asarray(cube_cell)] == [n_pol, n_chan]:
            if int(np.asarray(cube["TileShape"])[0]) < n_pol:
                return False
    return True


def one_cell_shape(storage: ColumnStorage | None, cell_shape: tuple[int, ...]) -> bool:
    """
    Whether every cell of a column stored in hypercubes (``column_storage``)
    has the shape ``cell_shape`` (numpy order): every hypercube of its tiled
    storage manager has cells of that shape. False if that cannot be told.
    A channel-sliced read bridges gaps of rows of other partitions only
    then (``read_rows_to_grid(bridge=)``): casacore reads a range of
    channels beyond a smaller cell without an error when the run starts
    with a larger one.
    """
    if storage is None or storage.error or not storage.plain:
        return False
    expected = [int(n) for n in cell_shape][::-1]  # (Fortran order)
    try:
        cubes = list(storage.hypercubes)
        for cube in cubes:
            cube_cell = cube.get("CellShape")
            if cube_cell is None:
                cube_cell = np.asarray(cube.get("CubeShape", []))[:-1]
            if [int(n) for n in np.asarray(cube_cell)] != expected:
                return False
    except (TypeError, ValueError):
        return False
    return bool(cubes)


class MSv2MainColumnArray(MSv2BackendArray):
    """
    One data variable of the main xds of an MSv4, read from a MAIN column of
    its partition, in the channel order of the MSv2 or, with
    ``reverse_channels`` (a decreasing frequency axis, which the MSv4 has
    increasing), in reverse: the channels are read in the order of the MSv2
    and go into the result from its last channel, so that the result is a
    C-contiguous array in the order of the MSv4 (not a reversed view, on
    which numpy reductions are several times slower).

    Sliced reads: the cells of a column of CHANNEL_SLICED_COLUMNS (values as
    read: VISIBILITY*, SPECTRUM*, FLAG, WEIGHT from WEIGHT_SPECTRUM; the real
    part of VISIBILITY_CORRECTED and VISIBILITY_MODEL in single-dish data)
    whose 2-D (chan, pol) cells are stored in tiles of ``tile_channels``
    channels (``channel_tiling``) are read, with python-casacore or arcae,
    for the range of channels and the range of polarizations of a selection
    that does not hold every element of the cells (``_cell_ranges``;
    casacore reads the tiles that hold them and copies the ranges alone);
    with casatools (no sliced reads), and for other columns, whole cells.
    A range of fewer polarizations than the cells' is read with all of them
    if the tiles hold them all (``tile_all_pols``). The selected channels
    and polarizations are taken in numpy afterwards from what was read, so
    the values are the same.

    Repeated arrays (``repeated``): a weight that the converter repeats along
    frequency, from the WEIGHT or SIGMA column (1-D cells of polarizations),
    is converted for one channel (``transform``), then repeated for the
    selected channels. With arcae, the converted cells of a range of times
    and baselines are shared (SHARED_BANDS) by the reads of their channels
    and polarizations (``_read_repeated``).

    Parameters
    ----------
    index : PartitionIndex
        The partition's rows and grid.
    col : str
        MAIN column.
    name : str
        Data variable name (for messages).
    shape : tuple[int, ...]
        Shape of the data variable: (n_times, n_baselines) + the converted
        cell shape.
    dtype : DTypeLike
        dtype of the data variable.
    grid_dtype : DTypeLike
        dtype of the grid the column is read into (``DeferredVariable``).
    cell_shape : tuple[int, ...]
        Cell shape of the column (numpy order).
    transform : Callable | None
        The converter's conversion of the read grid (``DeferredVariable``), a
        picklable function; of a ``repeated`` array, the conversion of one
        channel: (time, baseline, pol) to (time, baseline, 1, pol).
    verified : bool
        Whether the storage manager vouched for every cell of the partition
        when the MS was opened (False: only a read can tell; a read of
        WEIGHT_SPECTRUM or SIGMA_SPECTRUM first checks the shapes of the cells
        of the whole partition, ``_check_weight_spectrum_cells``).
    node : str
        Name of the MSv4 node (for messages).
    tile_channels : int, optional
        Channels of the column's tiles, at most the cell's
        (``channel_tiling``, when the MS was opened), 0 (default) for
        whole-cell reads. Ignored (0) for a column that is not in
        CHANNEL_SLICED_COLUMNS, cells that are not 2-D or a converted cell
        shape that is not the cell shape.
    tile_band_bytes : int, optional
        Bytes of the tiles of one band of ``tile_channels`` channels
        (``channel_tiling``), for the bound of the tile cache of a
        channel-sliced read.
    tile_bridge : bool, optional
        Whether a channel-sliced read may bridge gaps of rows of other
        partitions (``one_cell_shape`` of the column when the MS was
        opened), by default False: the partition's rows only.
    tile_dm : str, optional
        Name of the column's data manager when the MS was opened
        (``ColumnStorage.dm_name``; "": not known), whose tile cache a
        channel-sliced read bounds (TILE_CACHE_BOUNDS).
    tile_all_pols : bool, optional
        Whether the column's tiles hold all the polarizations of the cells
        (``tiles_hold_all_polarizations``), by default False.
    repeated : bool, optional
        Whether the values are those of the cells (1-D, of polarizations)
        converted for one channel and repeated along frequency (shape (time,
        baseline, frequency, pol)), by default False.
    reverse_channels : bool, optional
        Whether axis 2 (the channels of the cells) is in reverse order of the
        MSv2's, by default False.
    """

    def __init__(
        self,
        index: PartitionIndex,
        col: str,
        name: str,
        shape: tuple[int, ...],
        dtype: DTypeLike,
        grid_dtype: DTypeLike,
        cell_shape: tuple[int, ...],
        transform: Callable[[np.ndarray], np.ndarray] | None = None,
        verified: bool = True,
        node: str = "",
        tile_channels: int = 0,
        tile_band_bytes: int = 0,
        tile_bridge: bool = False,
        tile_dm: str = "",
        tile_all_pols: bool = False,
        repeated: bool = False,
        reverse_channels: bool = False,
    ):
        super().__init__(shape, dtype)
        if self.shape[:2] != index.shape:
            raise ValueError(
                f"{name}: shape {self.shape} does not start with the partition's "
                f"(time, baseline) grid {index.shape}"
            )
        if repeated and (len(self.shape) != 4 or self.shape[3:] != tuple(cell_shape)):
            raise ValueError(
                f"{name}: shape {self.shape} is not that of cells of shape "
                f"{tuple(cell_shape)} repeated along frequency"
            )
        if reverse_channels and len(self.shape) < 3:
            raise ValueError(f"{name}: shape {self.shape} has no channel axis")
        self.index = index
        self.col = str(col)
        self.name = str(name)
        self.grid_dtype = np.dtype(grid_dtype)
        self.cell_shape = tuple(int(n) for n in cell_shape)
        self.transform = transform
        self.verified = bool(verified)
        self.node = str(node)
        sliced = (
            self.col in CHANNEL_SLICED_COLUMNS
            and len(self.cell_shape) == 2
            and self.shape[2:] == self.cell_shape
            and 0 < int(tile_channels) <= self.cell_shape[0]
        )
        self.tile_channels = int(tile_channels) if sliced else 0
        self.tile_band_bytes = max(0, int(tile_band_bytes)) if sliced else 0
        self.tile_bridge = bool(tile_bridge) and sliced
        self.tile_dm = str(tile_dm) if sliced else ""
        self.tile_all_pols = bool(tile_all_pols) and sliced
        self.repeated = bool(repeated)
        self.reverse_channels = bool(reverse_channels)

    @classmethod
    def from_spec(
        cls,
        index: PartitionIndex,
        spec: Any,
        shape: tuple[int, ...],
        dtype: DTypeLike,
        node: str = "",
        storage: ColumnStorage | None = None,
        reverse_channels: bool = False,
    ) -> "MSv2MainColumnArray":
        """The array of a ``stream_write.DeferredVariable`` read from a column,
        whose channel tiling (``channel_tiling``) and data manager are found
        from ``storage`` (``column_storage`` of the column when the MS is
        opened; None: whole cells are read), with its channels in reverse
        order if ``reverse_channels``. A variable constant along frequency
        (``frequency_constant``: WEIGHT and SIGMA, which the converter's
        postprocess_main_column repeats along frequency) is ``repeated``:
        converted by postprocess_main_column for one channel."""
        tile_channels, tile_band_bytes, tile_bridge = 0, 0, False
        tile_all_pols = False
        if spec.col in CHANNEL_SLICED_COLUMNS:
            tile_channels, tile_band_bytes = channel_tiling(
                storage, spec.cell_shape, spec.grid_dtype
            )
            tile_bridge = one_cell_shape(storage, spec.cell_shape)
            tile_all_pols = tiles_hold_all_polarizations(storage, spec.cell_shape)
        transform = spec.transform
        if spec.frequency_constant:
            transform = functools.partial(
                postprocess_main_column, spec.col, main_sizes={"frequency": 1}
            )
        return cls(
            index,
            spec.col,
            spec.name,
            shape,
            dtype,
            spec.grid_dtype,
            spec.cell_shape,
            transform,
            spec.verified,
            node,
            tile_channels,
            tile_band_bytes,
            tile_bridge,
            "" if storage is None else storage.dm_name,
            tile_all_pols,
            spec.frequency_constant,
            reverse_channels,
        )

    def _cell_bytes(self, ranges: tuple[tuple[int, int], ...] | None = None) -> int:
        """Bytes of one (time, baseline) cell of a sub-block: the read cell and
        the converted one (of the channel and polarization ``ranges`` of a
        sliced read, None: whole cells; of a ``repeated`` array, one
        channel)."""
        read = math.prod(self.cell_shape) * self.grid_dtype.itemsize
        converted_shape = self.cell_shape if self.repeated else self.shape[2:]
        converted = math.prod(converted_shape) * self.dtype.itemsize
        if ranges is not None:
            elements = math.prod(b - a for a, b in ranges)
            read = elements * self.grid_dtype.itemsize
            converted = elements * self.dtype.itemsize
        return max(1, read + converted)

    def _cell_ranges(
        self, cell_selections: tuple[np.ndarray, ...]
    ) -> tuple[tuple[int, int], tuple[int, int]] | None:
        """
        The channels [c0, c1) and polarizations [p0, p1) that a sliced read
        of the selected channels and polarizations (sorted unique) reads:
        the range of each. None (whole cells) if the column is not read in
        slices (``tile_channels`` 0) or the ranges hold every channel and
        polarization.
        """
        if not self.tile_channels:
            return None
        ranges = tuple(
            (int(sel[0]), int(sel[-1]) + 1) if sel.size else (0, n)
            for sel, n in zip(cell_selections, self.cell_shape, strict=True)
        )
        if ranges == tuple((0, n) for n in self.cell_shape):
            return None
        return ranges

    def _channel_cache_mib(self, c0: int, c1: int) -> int:
        """
        The bound (MiB) of the tile cache of the column's data manager for a
        read of the channels [c0, c1): twice the tiles of the bands of
        channels that hold them for the rows of a tile (a row of tiles, and
        the next one), at least CHANNEL_SLICE_MIN_CACHE_MIB.

        It caps memory, not the bytes read. casacore sizes the cache of every
        access itself (TSMDataColumn::accessSlicedCells): one tile for a range
        of whole tiles, but for a range that ends inside a tile (most ranges
        of a selection: they are not rounded out to whole tiles) every tile
        of the band in the hypercube, up to a quarter of the host's memory
        (not the process's limits), kept until the table is closed (the last
        channel of runs of rows spread over a column of 200,000 rows of 100
        channels, in tiles of 8 channels and 64 rows: the 25 MiB of tiles
        read were kept; nothing with the bound). The bytes read are the same
        without a bound and with bounds of 16 MiB to 1 GiB: the tiles that
        the rows of two runs share are read again either way, as with whole
        cells. The bound is set while the read runs
        (TILE_CACHE_BOUNDS), on the column's data manager (``tile_dm``): for
        the other columns it stores too, and for every handle of MAIN open in
        the process at that time.
        """
        bands = (c1 - 1) // self.tile_channels - c0 // self.tile_channels + 1
        needed = -(-2 * bands * self.tile_band_bytes // 2**20)
        return max(CHANNEL_SLICE_MIN_CACHE_MIB, needed)

    def _read_cells(
        self,
        table: Any,
        plan: _ReadPlan,
        grid_shape: tuple[int, int],
        ranges: tuple[tuple[int, int], tuple[int, int]],
        out: np.ndarray | None = None,
        share_key: tuple | None = None,
    ) -> np.ndarray:
        """The channel and polarization ``ranges`` of the cells of the rows of
        ``plan`` on the (time, baseline) grid of ``grid_shape``, as
        ``read_grid`` (padded with get_pad_value; for duplicated cells the
        last row wins) but for those ranges only (the column is in
        CHANNEL_SLICED_COLUMNS: the transform converts value by value, as for
        whole cells). Gaps of rows of other partitions are bridged only in a
        column of one cell shape (``tile_bridge``). Read into ``out`` (a
        block of the result: of the grid's shape and dtype, and the
        transform's, its channels in reverse order with
        ``reverse_channels``) if given, else in the order of the MSv2. With
        ``share_key`` (the read's MS, state of MAIN and column), the bands of
        tiles that the ranges hold part of are shared with the reads of
        their other values (``_read_shared``); else one run of rows that the
        table reads by their row numbers is read with one call
        (``_read_run``)."""
        (c0, c1), (p0, p1) = ranges
        shape = tuple(grid_shape) + (c1 - c0, p1 - p0)
        grid = np.empty(shape, dtype=self.grid_dtype) if out is None else out
        reverse = out is not None and self.reverse_channels
        if plan.cells_without_rows is not None:
            grid[plan.cells_without_rows] = get_pad_value(self.grid_dtype)
        rows = plan.grid.rows
        if (
            share_key is not None
            and rows.size
            and self._shares_bands(ranges)
            and int(rows[-1]) - int(rows[0]) == rows.size - 1
            and not has_in_place_reads(table)
            and has_sliced_reads(table)
            and table.nrows() > 1
        ):
            self._read_shared(table, plan, grid, ranges, share_key, reverse)
        elif rows.size and not self._read_run(table, plan, grid, ranges, reverse):
            read_rows_to_grid(
                table,
                self.col,
                plan.grid,
                grid,
                chan=slice(c0, c1),
                pol=slice(p0, p1),
                bridge=self.tile_bridge,
                cell_pols=self.cell_shape[1] if self.tile_all_pols else 0,
                reverse_channels=reverse,
            )
        if self.transform is not None:
            converted = self.transform(grid)
            if out is None:
                return converted
            if converted is not out:  # (the transform is the identity for most)
                out[...] = converted
        return grid

    def _read_run(
        self,
        table: Any,
        plan: _ReadPlan,
        grid: np.ndarray,
        ranges: tuple[tuple[int, int], tuple[int, int]],
        reverse: bool = False,
    ) -> bool:
        """
        The read of ``_read_cells`` of one run of rows, of at most
        GETCOL_MAX_BYTES and not the whole column (see
        ``read_rows_to_grid``), by a table without in-place reads that reads
        the cells of row numbers (``ROW_READ_METHOD``, the arcae shim): one
        call, of every polarization with ``tile_all_pols``, whose values go
        straight into their cells, as ``read_rows_to_grid`` reads them,
        without its planning (Python, holding the GIL: a quarter of the time
        of a read of a few hundred rows). False (nothing read) for any other
        read. With ``reverse``, the grid holds the channels in reverse order.
        """
        rows = plan.grid.rows
        first, last = int(rows[0]), int(rows[-1])
        (c0, c1), (p0, p1) = ranges
        q0, q1 = (0, self.cell_shape[1]) if self.tile_all_pols else (p0, p1)
        shape = (rows.size, c1 - c0, q1 - q0)
        if (
            not hasattr(table, ROW_READ_METHOD)
            or has_in_place_reads(table)
            or last - first != rows.size - 1
            or last >= table.nrows()
            or rows.size == table.nrows()
            or math.prod(shape) * column_dtype(table, self.col).itemsize
            > GETCOL_MAX_BYTES
        ):
            return False
        try:
            values = getattr(table, ROW_READ_METHOD)(
                self.col, rows, [c0, q0], [c1 - 1, q1 - 1]
            )
        except (MemoryError, RuntimeError):
            raise
        except Exception as exc:
            raise RuntimeError(f"Reading column {self.col} failed: {exc}") from exc
        if not isinstance(values, np.ndarray) or values.shape != shape:
            got = values.shape if isinstance(values, np.ndarray) else type(values)
            raise RuntimeError(
                f"Column {self.col}: read cells of shape {got}, expected {shape}"
            )
        src = values[:, :, p0 - q0 : p1 - q0]
        assign_cells(
            grid.reshape((plan.grid.ncells,) + grid.shape[2:]),
            plan.grid.gidx,
            src[:, ::-1] if reverse else src,
        )
        return True

    def _shares_bands(self, ranges: tuple[tuple[int, int], tuple[int, int]]) -> bool:
        """Whether a read of the channel and polarization ``ranges`` shares
        bands of tiles (SHARED_BANDS, not 0): the tiles hold every
        polarization and fewer channels than a cell, and the ranges hold part
        of a band (a range of fewer polarizations, or channels from or to
        inside a band)."""
        if SHARED_BANDS.max_bytes <= 0 or not self.tile_all_pols:
            return False
        (c0, c1), (p0, p1) = ranges
        T, (n_chan, n_pol) = self.tile_channels, self.cell_shape
        return T < n_chan and (
            p1 - p0 < n_pol or c0 % T != 0 or (c1 % T != 0 and c1 != n_chan)
        )

    def _read_shared(
        self,
        table: Any,
        plan: _ReadPlan,
        grid: np.ndarray,
        ranges: tuple[tuple[int, int], tuple[int, int]],
        share_key: tuple,
        reverse: bool = False,
    ) -> None:
        """
        The read of ``_read_cells`` of one run of rows by a table with sliced
        reads but without in-place reads (the arcae shim), whose ranges hold
        part of a band of tiles (``_shares_bands``): every band of which the
        ranges hold part is read whole (its channels, every polarization) by
        the first read that needs it, the others take their part of it
        (SHARED_BANDS); a band that the store has no room for is read in part
        by each read that needs it, as without the store. What a read reads
        (the bands it is the first to need, and its values of the other bands
        it takes nothing from) is read in one call per run of consecutive
        channels (the cost of a call grows with its rows more than with its
        channels). A read waits for a band that another reads only once it
        read the rest, at most SHARED_BAND_WAIT_S (then it reads its part).
        With ``reverse``, the grid holds the channels in reverse order.
        """
        (c0, c1), (p0, p1) = ranges
        T, (n_chan, n_pol) = self.tile_channels, self.cell_shape
        rows = plan.grid.rows
        row0, nrow = int(rows[0]), int(rows.size)
        flat = grid.reshape((plan.grid.ncells,) + grid.shape[2:])
        gidx = plan.grid.gidx
        pols, pols_all = slice(p0, p1), slice(0, n_pol)
        channel_bytes = nrow * n_pol * column_dtype(table, self.col).itemsize

        def key(lo: int) -> tuple:
            return share_key + (row0, nrow, lo)

        def read(lo: int, hi: int) -> np.ndarray:
            # (every polarization: casacore copies fewer than a tile holds
            # value by value)
            return read_run_cells(table, self.col, row0, nrow, slice(lo, hi), pols_all)

        def scatter(values: np.ndarray, lo: int, a: int, b: int) -> None:
            # (this read's channels [a, b) of values of the channels from lo;
            # reversed: they go to [c1 - b, c1 - a) of the grid)
            src = values[:, a - lo : b - lo, pols]
            if reverse:
                assign_cells(flat, (gidx, slice(c1 - b, c1 - a)), src[:, ::-1])
            else:
                assign_cells(flat, (gidx, slice(a - c0, b - c0)), src)

        # (channels to read: a claimed band's, else this read's [a, b) of the
        # band; the bands to take this read's [a, b) of)
        to_read: list[tuple[int, int, _SharedBand | None]] = []
        to_take: list[tuple[int, int, int, _SharedBand]] = []
        claimed: list[tuple[int, _SharedBand]] = []
        try:
            for lo in range(c0 - c0 % T, c1, T):
                hi = min(lo + T, n_chan)
                a, b = max(c0, lo), min(c1, hi)
                band, mine = None, False
                if not (a == lo and b == hi and p1 - p0 == n_pol):
                    # (part of the band: shared)
                    band, mine = SHARED_BANDS.claim(
                        key(lo),
                        (hi - lo, n_pol),
                        (hi - lo) * channel_bytes,
                        (slice(a - lo, b - lo), pols),
                    )
                if mine:
                    claimed.append((lo, band))
                    to_read.append((lo, hi, band))
                elif band is None:
                    to_read.append((a, b, None))
                else:
                    to_take.append((lo, a, b, band))
            run = 0
            for i in range(1, len(to_read) + 1):
                if i < len(to_read) and to_read[i][0] == to_read[i - 1][1]:
                    continue
                lo0, hi1 = to_read[run][0], to_read[i - 1][1]
                values = read(lo0, hi1)
                for lo, hi, band in to_read[run:i]:
                    if band is not None:
                        SHARED_BANDS.publish(
                            key(lo), band, values[:, lo - lo0 : hi - lo0]
                        )
                        claimed.remove((lo, band))
                scatter(values, lo0, max(c0, lo0), min(c1, hi1))
                run = i
            # (the ready bands first)
            to_take.sort(key=lambda item: not item[3].ready.is_set())
            for lo, a, b, band in to_take:
                if band.ready.wait(SHARED_BAND_WAIT_S) and band.values is not None:
                    scatter(band.values, lo, a, b)
                else:  # (its read failed, or is not done: this read's values)
                    scatter(read(a, b), a, a, b)
        except BaseException:
            for lo, band in claimed:
                SHARED_BANDS.publish(key(lo), band, None)
            raise

    def _read_repeated(
        self,
        table: Any,
        plan: _ReadPlan,
        times: np.ndarray,
        baselines: np.ndarray,
        cell_selections: tuple[np.ndarray, np.ndarray],
        share_key: tuple | None = None,
    ) -> np.ndarray:
        """
        The cells of the rows of ``plan`` on the grid of ``times`` and
        ``baselines`` of a ``repeated`` array, converted for one channel
        (``read_grid`` with the ``transform``: (time, baseline, 1, pol)).
        With ``share_key`` (the read's MS, state of MAIN and column), the
        cells of ranges of times and baselines of at least as many rows as
        the array has channels (else a band's flags of the values no read
        needed yet, one per channel and polarization, would outweigh its
        values) are shared (SHARED_BANDS, not 0; a band of every channel and
        polarization) with the reads of their other channels and
        polarizations (``cell_selections``: those of this read): the first
        read that needs part of them reads them, the others take them, or
        wait while they are read (at most SHARED_BAND_WAIT_S; then they read
        their own).
        """
        shape = (times.size, baselines.size) + self.cell_shape
        # (some of the channels or polarizations: other reads may need the others)
        partial = any(
            sel.size < n for sel, n in zip(cell_selections, self.shape[2:], strict=True)
        )
        key, band, mine = None, None, False
        if (
            share_key is not None
            and SHARED_BANDS.max_bytes > 0
            and partial
            and times.size * baselines.size >= self.shape[2]
            and is_range(times)
            and is_range(baselines)
        ):
            key = share_key + (int(times[0]), times.size, int(baselines[0]), shape[1])
            band, mine = SHARED_BANDS.claim(
                key,
                self.shape[2:],
                int(np.prod(shape, dtype=np.int64)) * self.dtype.itemsize,
                np.ix_(*cell_selections),
            )
        if band is not None and not mine:
            if band.ready.wait(SHARED_BAND_WAIT_S) and band.values is not None:
                return band.values
        values = None
        try:
            values = read_grid(
                table,
                self.col,
                plan.grid,
                shape,
                self.grid_dtype,
                transform=self.transform,
            )
        finally:
            if mine:  # (None if the read failed)
                SHARED_BANDS.publish(key, band, values)
        return values

    def _message(self, key: tuple[slice, ...], exc: BaseException) -> str:
        block = ", ".join(f"{k.start}:{k.stop}" for k in key)
        message = (
            f"Reading the MSv2 column {self.col} for the data variable {self.name} "
            f"of {self.node or 'an MSv4'} (block [{block}]) from {self.index.ms_path} "
            f"failed: {type(exc).__name__}: {exc}"
        )
        if not self.verified:
            fallback = spectrum_fallback_columns.get(self.col)
            if fallback is not None:
                converter = (
                    f"convert_msv2_to_processing_set reads {self.name} from the "
                    f"{fallback} column when {self.col} cannot be read"
                )
            else:
                converter = (
                    f"convert_msv2_to_processing_set leaves {self.col} out (with the "
                    "data group and field_and_source_xds it makes) when it cannot "
                    "be read"
                )
            message += (
                f". The cells of {self.col} could not be checked when the MS was "
                f"opened (only a read can tell): {converter}. Open the MS with "
                f"skip_columns=[{self.col!r}] for the same processing set, or with "
                f"drop_variables=[{self.name!r}] to leave out only {self.name}"
            )
        return message

    def _check_weight_spectrum_cells(self, table: Any) -> None:
        """
        A weight read from a WEIGHT_SPECTRUM (SIGMA_SPECTRUM) column whose
        cells could not be checked when the MS was opened: raise
        ColumnNotReadableError if a cell of the partition, selected or not,
        has no value or another shape. The converter reads the whole
        partition, and where a cell of the column cannot be read it takes the
        weight from the WEIGHT (SIGMA) column, other values: a selection that
        avoids such cells must not return those of the spectrum column. Only
        the shapes of the cells are read (``_scan_cell_shapes``; of a
        StandardStMan column, that reads its file), once per partition and
        column in a process while they can all be read
        (WEIGHT_SPECTRUM_CHECKED); a partition with a cell that cannot be read
        is checked again on every read, which raises.
        """
        key = (self.index.memo_key(), self.col)
        if key in WEIGHT_SPECTRUM_CHECKED:
            return
        rows = runs_to_rows(self.index.starts, self.index.lengths)
        expected = str(list(self.cell_shape))
        try:
            first = table.getcolshapestring(self.col, int(rows[0]), 1)[0]
        except RuntimeError as exc:
            raise ColumnNotReadableError(
                f"Column {self.col}: the first cell of the partition is undefined"
            ) from exc
        if first != expected:
            raise ColumnNotReadableError(
                f"Column {self.col}: the first cell of the partition has the shape "
                f"{first}, {expected} when the MS was opened"
            )
        _scan_cell_shapes(table, self.col, rows, expected)
        if len(WEIGHT_SPECTRUM_CHECKED) >= WEIGHT_SPECTRUM_CHECKED_MAX_ENTRIES:
            WEIGHT_SPECTRUM_CHECKED.clear()
        WEIGHT_SPECTRUM_CHECKED.add(key)

    def _raw_indexing_method(self, key: tuple[slice, ...]) -> np.ndarray:
        return self._read_selection(
            tuple(np.arange(k.start, k.stop, dtype=np.int64) for k in key)
        )

    def _read_selection(self, selections: tuple[np.ndarray, ...]) -> np.ndarray:
        """
        The values of the selected times, baselines and cell elements: only
        the rows of the selected (time, baseline) cells are read, in time
        sub-blocks of at most SUB_BLOCK_BYTES of whole cells (the transform
        applies to whole cells), or of the cells' channels that a
        channel-sliced read reads (``_read_with``).

        When MAIN's key columns or FIELD, STATE and SOURCE may have been
        written since the open (``PartitionIndex.check``), the whole
        partition is first checked against the MS as it is now (once per
        state of the MS): MSv2ChangedError if its rows are no longer exactly
        those of the open (rows moved to or from another partition) or its
        (time, baseline) grid changed. Every sub-block then checks that its
        rows still have the TIME, ANTENNA1 and ANTENNA2 of their cells in the
        index the read uses; if not (keys rewritten in place after the open,
        within the grid), the index is made again from the MS, as in another
        process (``calc_indx_for_row_split``, checked against the grid of the
        open), and the selection read again with it: the outcome does not
        depend on whether the index was in the memo.
        """
        started = time.monotonic_ns()
        key = bounding_slices(selections)
        for _attempt in (1, 2):
            try:
                entry = self.index.entry()
            except MSv2ChangedError:
                raise
            except Exception as exc:
                raise MSv2ReadError(self._message(key, exc)) from exc
            values, moved = self._read_with(selections, entry, key, started)
            if not moved:
                return values
            del values
            xradio_logger().debug(
                f"{self.index.ms_path}: {moved} since the index of a partition was "
                "made: made again"
            )
            self.index.discard(entry)
        raise self.index.changed_error(f"{moved} while it was read")

    def _read_with(
        self,
        selections: tuple[np.ndarray, ...],
        entry: _IndexEntry,
        key: tuple[slice, ...],
        started: int,
    ) -> tuple[np.ndarray | None, str]:
        """The values of a selection read with the index ``entry``, or
        (None, why) if rows of the selection no longer have its keys, by a
        read that started at ``started`` (``time.monotonic_ns``: it checks
        the MS on disk as it was then, or later, DISK_STATES). Of a column
        whose channels are tiled (``tile_channels``), with python-casacore or
        arcae, only the selection's ranges of channels and polarizations are
        read (``_cell_ranges``); with arcae, the bands of tiles they hold part
        of are shared with the reads of their other values
        (``_read_shared``). Of a ``repeated`` array, the cells converted for
        one channel (``_read_repeated``; with arcae, shared likewise) are
        taken for one channel, repeated for the selected channels when all
        are read. With ``reverse_channels``, the channels are read in the
        order of the MSv2 and go into the result from its last channel (by
        the reads themselves, or by the copy of what they read)."""
        times, baselines, cell_selections = selections[0], selections[1], selections[2:]
        if self.reverse_channels:
            channels = self.shape[2] - 1 - cell_selections[0][::-1]
            cell_selections = (channels,) + cell_selections[1:]
        n_baselines = baselines.size
        shape = [sel.size for sel in selections]
        if self.repeated:
            shape[2] = min(shape[2], 1)
        out = np.empty(shape, dtype=self.dtype)
        cell_ranges = self._cell_ranges(cell_selections)
        check_keys = True
        with casatools_serialized():
            table = share_key = None
            try:
                with contextlib.ExitStack() as stack:
                    if out.size:
                        main_state, keys = DISK_STATES.get(self.index.ms_path, started)
                        # (opened in the thread / process that reads)
                        table, state = stack.enter_context(
                            KEPT_MAIN.table(self.index.ms_path, main_state)
                        )
                        if state is not None:
                            share_key = (self.index.memo_key(), state, self.col)
                        main_nrows = table.nrows()
                        if main_nrows != self.index.main_nrows:
                            raise self.index.changed_error(
                                f"the MAIN table has {main_nrows} rows, "
                                f"{self.index.main_nrows} when it was opened"
                            )
                        # (the partition as when the MS was opened: rows not
                        # checked one by one)
                        check_keys = not self.index.check(table, keys)
                        if self.col in spectrum_fallback_columns and not self.verified:
                            self._check_weight_spectrum_cells(table)
                        if cell_ranges is not None:
                            if has_in_place_reads(table):
                                # (set again when the read ends, before the
                                # table is closed)
                                stack.enter_context(
                                    TILE_CACHE_BOUNDS.bounded(
                                        table,
                                        self.index.ms_path,
                                        self.col,
                                        self._channel_cache_mib(*cell_ranges[0]),
                                        self.tile_dm,
                                    )
                                )
                            # (arcae bounds its tile caches itself, 128 MiB
                            # by default; casatools reads whole cells)
                            elif not has_sliced_reads(table):
                                cell_ranges = None
                    if cell_ranges is None:
                        cell_bytes = self._cell_bytes()
                        offsets = [0] * len(selections)
                    else:
                        cell_bytes = self._cell_bytes(cell_ranges)
                        offsets = [0, 0, cell_ranges[0][0], cell_ranges[1][0]]
                    # (ranges of channels and polarizations, as read: the
                    # sub-blocks are read straight into the result)
                    direct = (
                        cell_ranges is not None
                        and self.grid_dtype == self.dtype
                        and all(is_range(sel) for sel in cell_selections)
                    )
                    # (the elements of the cells to take; of a repeated array,
                    # those of its one channel)
                    taken = tuple(cell_selections)
                    if self.repeated:
                        taken = (np.zeros(1, dtype=np.int64), cell_selections[1])
                    step = max(1, SUB_BLOCK_BYTES // (n_baselines * cell_bytes))
                    for p0 in range(0, times.size, step):
                        sub_times = times[p0 : p0 + step]
                        plan = self.index.read_plan(sub_times, baselines, entry)
                        if plan.grid.rows.size and check_keys:
                            moved = self.index.rows_moved(
                                table, plan.grid.rows, plan.positions, entry
                            )
                            if moved:
                                return None, moved
                        if self.repeated:
                            grid = self._read_repeated(
                                table,
                                plan,
                                sub_times,
                                baselines,
                                cell_selections,
                                share_key,
                            )
                        elif cell_ranges is None:
                            grid = read_grid(
                                table,
                                self.col,
                                plan.grid,
                                (sub_times.size, n_baselines) + self.cell_shape,
                                self.grid_dtype,
                                transform=self.transform,
                            )
                        else:
                            grid = self._read_cells(
                                table,
                                plan,
                                (sub_times.size, n_baselines),
                                cell_ranges,
                                out[p0 : p0 + sub_times.size] if direct else None,
                                share_key,
                            )
                        del plan
                        if not direct:
                            block = take_from_block(
                                grid,
                                (
                                    np.arange(sub_times.size),
                                    np.arange(n_baselines),
                                )
                                + taken,
                                offsets,
                            )
                            assign_cells(
                                out,
                                slice(p0, p0 + sub_times.size),
                                block[:, :, ::-1] if self.reverse_channels else block,
                            )
                        del grid
            except MSv2ChangedError:
                raise
            except Exception as exc:
                raise MSv2ReadError(self._message(key, exc)) from exc
            finally:
                table = None  # (casatools: released holding the lock)
        if self.repeated:
            out = repeat_channels(out, cell_selections[0].size)
        return out, ""


class OnesArray(MSv2BackendArray):
    """
    The WEIGHT=1 fallback of a partition without readable weights: ones of
    the shape of VISIBILITY / SPECTRUM (float64), made per block (no value is
    read, and no variable-sized array is held). With the partition's
    ``index``, a read first checks that the partition is the one of the open
    (``PartitionIndex.verify_current``).
    """

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: DTypeLike = np.float64,
        index: PartitionIndex | None = None,
    ):
        super().__init__(shape, dtype)
        self.index = index

    def _raw_indexing_method(self, key: tuple[slice, ...]) -> np.ndarray:
        if self.index is not None:
            self.index.verify_current()
        return np.ones(tuple(k.stop - k.start for k in key), dtype=self.dtype)

    def _read_selection(self, selections: tuple[np.ndarray, ...]) -> np.ndarray:
        if self.index is not None:
            self.index.verify_current()
        return np.ones(tuple(s.size for s in selections), dtype=self.dtype)
