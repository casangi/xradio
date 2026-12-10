"""
An MSv2 as a lazy processing set DataTree: the driver of the MSv2 xarray
backend (engine ``xradio_msv2``, ``_xradio_xarray_backends.MSv2BackendEntrypoint``).

The processing set is that of ``convert_msv2_to_processing_set`` (the same
partitions, MSv4 names, variables, values, attributes and encodings), with
the main data variables read lazily from the MS (see backend_partition.py and
backend_arrays.py). The partitions are computed on the first open and
stored in the MS (its XRADIO_PARTITIONS sub-table), then read from it or
from a per-process memo while the MS is unchanged (see partition_cache.py).
The trees of opens are memoised too (``TREE_MEMO``): an open of an MS none
of whose tables changed since an open with the same options gets a copy of
its tree. With ``memory_cache``, the values of a lazy variable loaded whole
are kept with the tree (``_keep_loaded_values``).
"""

import collections
import copy
import os
import threading
import time
import traceback
import uuid
import warnings
from collections.abc import Callable, Iterable
from contextlib import ExitStack, nullcontext
from typing import Any

import xarray as xr

from xradio._utils._casacore.tables import casatools_serialized, uses_casatools
from xradio._utils.list_and_array import NonMonotonicAxisError
from xradio._utils.logging import xradio_logger
from xradio._utils.xarray_helpers import datatree_from_datasets
from xradio.measurement_set._utils._msv2._tables.read_rows import (
    activate_shared_columns,
    shared_columns,
)
from xradio.measurement_set._utils._msv2._tables.subtable_cache import (
    SubtableCache,
    subtable_cache_supported,
)
from xradio.measurement_set._utils._msv2._tables.table_lock_file import (
    ms_tables_state,
    read_table_lock,
    resync_unless_write_locked,
)
from xradio.measurement_set._utils._msv2._tables.table_query import open_table_ro
from xradio.measurement_set._utils._msv2.backend_arrays import KEPT_MAIN, keys_token
from xradio.measurement_set._utils._msv2.backend_errors import (
    MainRowsChangedError,
    MSv2ChangedError,
    PartitionCacheWarning,
    StalePartitionsError,
)
from xradio.measurement_set._utils._msv2.backend_partition import (
    RowCheck,
    open_partition,
)
from xradio.measurement_set._utils._msv2.conversion import msv4_name
from xradio.measurement_set._utils._msv2.partition_cache import (
    MAIN_NOT_FLUSHED,
    PARTITIONS_MEMO,
    PartitionsResult,
    changed_since,
    compute_in_memory,
    load_or_create_partitions,
    resolve_partition_cache_mode,
)
from xradio.measurement_set._utils._msv2.partition_queries import (
    partition_key_maps,
    validate_partition_scheme,
)

# The values of on_partition_error
ON_PARTITION_ERROR = ("skip", "raise")
# Opening more partitions than this warns (each costs about 0.05-0.2 s to
# build, plus 3-12 ms and 70-200 kB per node in xarray)
LARGE_TREE_PARTITIONS = 1000
# The partition_cache modes whose opens use and fill TREE_MEMO
TREE_MEMO_MODES = ("auto", "read")
# Bounds of TREE_MEMO: trees, and MSv4 nodes of all its trees
TREE_MEMO_MAX_ENTRIES = 8
TREE_MEMO_MAX_NODES = 1000


class _TreeMemo:
    """
    The trees of opens (open_msv2_tree) by their options and selected
    partitions, each with the state on disk of all the tables of its MS
    (``ms_tables_state``) before and after its open: an open with the same
    options and selection of an MS in that state gets a copy of the tree
    (new nodes, variables, attributes and values, the lazy arrays shared, as
    ``copy.deepcopy`` copies it, but for the attributes of index coordinates,
    which it shares). Kept as deep copies of the datasets of its nodes, from
    which every copy is built (``_node_copies``,
    ``datatree_from_datasets``). Only trees of opens that saw no change of
    the MS, and opened every selected partition. The least recently used are
    dropped beyond ``max_entries`` trees or ``max_nodes`` nodes. Emptied in a
    fork child.
    """

    def __init__(self, max_entries: int, max_nodes: int):
        self.max_entries, self.max_nodes = int(max_entries), int(max_nodes)
        self._lock = threading.Lock()
        self._entries: collections.OrderedDict[tuple, tuple] = collections.OrderedDict()

    def reset_after_fork(self) -> None:
        self._lock = threading.Lock()
        self._entries = collections.OrderedDict()

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def get(self, key: tuple | None, state: tuple | None) -> xr.DataTree | None:
        """A copy of the tree of ``key`` if it was opened in ``state``
        (dropped if not); None if there is none."""
        if key is None or state is None:
            return None
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            if entry[0] != state:
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
        name, datasets = entry[1]
        return datatree_from_datasets(_node_copies(datasets), name)

    def put(self, key: tuple, state: tuple, tree: xr.DataTree) -> None:
        """Keep a copy of ``tree``, opened in ``state``."""
        n_nodes = len(tree.children)
        if n_nodes > self.max_nodes or self.max_entries < 1:
            return
        datasets = {node.path: node.to_dataset(inherit=False) for node in tree.subtree}
        stored = (tree.name, _node_copies(datasets))
        with self._lock:
            self._entries[key] = (state, stored, n_nodes)
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries or (
                sum(entry[2] for entry in self._entries.values()) > self.max_nodes
            ):
                self._entries.popitem(last=False)


def _node_copies(datasets: dict[str, xr.Dataset]) -> dict[str, xr.Dataset]:
    """Deep copies of the datasets of the nodes of a tree (by path), as
    ``copy.deepcopy`` of the tree makes them: values shared by nodes stay
    shared, the lazy arrays are those of the original. But for the attributes
    and encodings of index coordinates: xarray copies them shallowly (their
    values, such as the dict of ``integration_time``, shared with the
    original); deep copies here too."""
    memo: dict[int, Any] = {}
    copies = {}
    for path, ds in datasets.items():
        copies[path] = copied = copy.deepcopy(ds, memo)
        for name in copied.xindexes:
            var = copied.variables[name]
            var.attrs = copy.deepcopy(var.attrs, memo)
            var.encoding = copy.deepcopy(var.encoding, memo)
    return copies


TREE_MEMO = _TreeMemo(TREE_MEMO_MAX_ENTRIES, TREE_MEMO_MAX_NODES)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=TREE_MEMO.reset_after_fork)


def _tree_memo_key(
    path: str,
    scheme: list[str],
    build_options: dict,
    drop_variables: list[str] | None,
    on_partition_error: str,
    selected: list[tuple[str, int]],
) -> tuple | None:
    """The key of an open in TREE_MEMO: its partition scheme, options (but
    the open token, one per tree) and selected partitions (None if an option
    is not hashable)."""
    options = {k: v for k, v in build_options.items() if k != "open_token"}
    key = (
        path,
        tuple(scheme),
        _frozen(options),
        _frozen(drop_variables),
        on_partition_error,
        tuple(selected),
    )
    try:
        hash(key)
    except TypeError:
        return None
    return key


def _frozen(value: Any) -> Any:
    """A hashable form of a value of options (dicts and lists as tuples)."""
    if isinstance(value, dict):
        try:
            items = sorted(value.items())
        except TypeError:
            items = list(value.items())
        return (dict, tuple((k, _frozen(v)) for k, v in items))
    if isinstance(value, (list, tuple)):
        return (type(value), tuple(_frozen(v) for v in value))
    return value


def open_msv2_tree(
    in_file: str | os.PathLike,
    *,
    drop_variables: str | Iterable[str] | None = None,
    partition_scheme: Iterable[str] | None = None,
    partition_filter: Callable[[dict[str, Any]], bool] | None = None,
    main_chunksize: dict | float | None = None,
    with_pointing: bool = True,
    pointing_chunksize: dict | float | None = None,
    pointing_interpolate: bool = False,
    ephemeris_interpolate: bool = False,
    phase_cal_interpolate: bool = False,
    sys_cal_interpolate: bool = False,
    partition_cache: str | None = None,
    on_partition_error: str = "skip",
    skip_columns: str | Iterable[str] | None = None,
    memory_cache: bool = False,
) -> xr.DataTree:
    """
    Open an MSv2 as a processing set DataTree of lazy MSv4s (see
    :func:`xradio.measurement_set.open_msv2` for the parameters).

    Returns
    -------
    xr.DataTree
        The processing set: a root of type "processing_set" with one MSv4
        node per opened partition.
    """
    start = time.perf_counter()
    # absolute: the lazy arrays read the MS by path (also after a chdir)
    path = os.path.abspath(os.path.expanduser(os.fspath(in_file)))
    scheme = validate_partition_scheme(partition_scheme)
    mode = resolve_partition_cache_mode(partition_cache)
    if on_partition_error not in ON_PARTITION_ERROR:
        raise ValueError(
            f"on_partition_error must be one of {list(ON_PARTITION_ERROR)}, got "
            f"{on_partition_error!r}"
        )
    drop_variables = _check_names("drop_variables", drop_variables)
    skip_columns = _check_names("skip_columns", skip_columns)
    if not isinstance(memory_cache, bool):
        raise TypeError(f"memory_cache must be a bool, got {type(memory_cache)}")
    if partition_filter is not None and not callable(partition_filter):
        raise TypeError(
            f"partition_filter must be a callable, got {type(partition_filter)}"
        )
    import xradio.measurement_set  # noqa: F401  (the xr_ps / xr_ms accessors)

    build_options = {
        "main_chunksize": main_chunksize,
        "with_pointing": with_pointing,
        "pointing_chunksize": pointing_chunksize,
        "pointing_interpolate": pointing_interpolate,
        "ephemeris_interpolate": ephemeris_interpolate,
        "phase_cal_interpolate": phase_cal_interpolate,
        "sys_cal_interpolate": sys_cal_interpolate,
        "unreadable_columns": frozenset(skip_columns or ()),
        # (the mode asked for, also when the partitions are computed again)
        "pointing_cache_mode": mode,
    }
    # (all the tables, before anything is read: a tree is kept only if they
    # are the same after its open)
    state = ms_tables_state(path) if mode in TREE_MEMO_MODES else None
    for attempt in (1, 2):
        # (a MAIN table that this process holds open with another number of
        # rows than its files is re-synchronized with them first, unless the
        # process holds its write lock: then its rows are those of the
        # process, and the partitions are computed from them)
        own_rows = _check_main_is_current(path)
        # The state of the MS before the partitions are computed: a write of
        # their inputs from here on makes the open check the partitions
        # against their rows (_may_have_changed)
        with casatools_serialized():
            token = keys_token(path)
        if own_rows:
            result = compute_in_memory(path, scheme, MAIN_NOT_FLUSHED)
        else:
            result = load_or_create_partitions(path, scheme, mode)
        selected = _select(path, result.partitions, partition_filter)
        if attempt == 1:
            _warn_large_tree(path, len(selected))
        built = time.perf_counter()
        # (unique per tree: the reads of the tree share the MAIN handle kept
        # for it, and never look at the MS on disk, see backend_arrays)
        build_options["open_token"] = uuid.uuid4().hex
        memo_key = None
        if state is not None and attempt == 1 and not own_rows and token is not None:
            memo_key = _tree_memo_key(
                path,
                scheme,
                build_options,
                drop_variables,
                on_partition_error,
                selected,
            )
        tree = TREE_MEMO.get(memo_key, state)
        memoised = tree is not None
        if memoised:
            break
        try:
            _check_main_is_current(path, result.main_nrows)
            # Partitions from the cache are checked against their rows, and so
            # are partitions computed while the MS may have changed (since the
            # token: e.g. "memory:changed-during-build"); a change made later
            # (while the tree is built, or after) is not seen by the reads of
            # the tree, which never look at the MS on disk.
            verify = None
            if result.source in ("stored", "memo") or _may_have_changed(path, token):
                # (reads FIELD, SOURCE and STATE: casatools tables are used by
                # one thread at a time, a no-op with python-casacore)
                with casatools_serialized():
                    verify = RowCheck(partition_key_maps(path), scheme)
            # (MAIN opened for the reads while the tree is built)
            ahead = (
                KEPT_MAIN.opened_ahead(path, build_options["open_token"])
                if selected
                else nullcontext()
            )
            with ahead:
                tree, complete = _build_tree(
                    path,
                    result,
                    selected,
                    build_options,
                    drop_variables,
                    on_partition_error,
                    verify,
                )
            if memo_key is not None and complete and ms_tables_state(path) == state:
                TREE_MEMO.put(memo_key, state, tree)
            break
        except StalePartitionsError as exc:
            if attempt == 2:
                raise MSv2ChangedError(
                    f"{path} changed while it was opened ({exc}); open it again"
                ) from exc
            if (
                result.source == "fresh"
                or isinstance(exc, MainRowsChangedError)
                or changed_since(path, result)
            ):
                # (a change made while the MS was opened, e.g. by another
                # process: not a cache defect)
                xradio_logger().info(
                    f"{path} changed while it was opened ({exc}): opening it again"
                )
            else:
                warnings.warn(
                    f"The partition cache of {path} did not describe its rows "
                    f"although its staleness checks passed ({exc}); the partitions "
                    "are computed again. Please report this.",
                    PartitionCacheWarning,
                    stacklevel=4,
                )
            PARTITIONS_MEMO.discard_path(path)
            mode = "rebuild" if mode in ("auto", "rebuild") else "off"
    if memory_cache:
        # (after TREE_MEMO: the values loaded are this open's own)
        _keep_loaded_values(tree)
    end = time.perf_counter()
    xradio_logger().info(
        f"Opened {path} with the xradio_msv2 engine: {len(tree.children)} MSv4s of "
        f"{len(selected)} selected partitions ({len(result.partitions)} in all, "
        f"partition_scheme {scheme}, partitions {result.status}"
        f"{', MSv4s of an earlier open' if memoised else ''}) in "
        f"{end - start:.2f} s (partitions {built - start:.2f} s, MSv4s "
        f"{end - built:.2f} s)"
    )
    return tree


def _keep_loaded_values(tree: xr.DataTree) -> None:
    """
    Keep the values of every lazy variable of ``tree`` (the main data and
    pointing variables) once loaded whole (``memory_cache``): each gets a
    MemoryCachedArray of its own under the wrappers that xarray adds (as an
    engine that opens its datasets with ``xr.open_dataset`` gets). xarray
    gives every copy of a variable a new MemoryCachedArray of its own
    (``Variable._copy``); this one is shared by the copies, so that a
    variable loaded whole (``.load()``, ``.values``: with ``chunks=None``)
    is not read again from the MS by a later computation, nor are its
    selections, and its values are held in memory as long as the tree or a
    copy of the variable. A selection of a variable not loaded whole is read
    as without it, and so is each Dask chunk (neither is kept).
    """
    for node in tree.subtree:
        ds = node.dataset
        for name, var in ds.variables.items():
            if name not in ds.xindexes and isinstance(
                var._data, xr.core.indexing.LazilyIndexedArray
            ):
                var.data = xr.core.indexing.MemoryCachedArray(var._data)


def _check_main_is_current(path: str, expected_nrows: int | None = None) -> bool:
    """
    Check that this process sees the MAIN table as it is on disk (or as the
    process itself changed it), and has as many rows as the partitions were
    computed for.

    casacore shares one table object per table in a process: if this
    process holds MAIN open (e.g. the user's handle), a new open gets that
    object, whose number of rows does not follow rows that other processes
    added. It is re-synchronized when it differs from the lock file, unless
    the process holds MAIN's write lock: a re-synchronization would drop
    the changes of the process that are not flushed yet (e.g. rows that the
    user's writable handle added), so the rows the process sees are used
    then, as the converter would read them.

    Parameters
    ----------
    path : str
        Path of the MS.
    expected_nrows : int | None, optional
        The MAIN rows of the partitions.

    Returns
    -------
    bool
        Whether the rows of MAIN in this process are not those on disk (the
        process holds MAIN's write lock, with another number of rows): the
        partitions must then be computed from them, without the partition
        cache (whose fingerprint is that of the files).

    Raises
    ------
    MSv2ChangedError
        If MAIN cannot be re-synchronized with its files.
    MainRowsChangedError
        If MAIN does not have ``expected_nrows`` rows.
    """
    lock = read_table_lock(path)
    on_disk = lock.nrrow if lock is not None and lock.lock_ok else None
    own_rows = False
    with casatools_serialized(), open_table_ro(path) as main_tb:
        nrows = main_tb.nrows()
        if on_disk is not None and nrows != on_disk:
            try:
                own_rows = not resync_unless_write_locked(main_tb)
            except RuntimeError as exc:
                raise MSv2ChangedError(
                    f"The MAIN table of {path} changed and cannot be re-read: {exc}"
                ) from exc
            nrows = main_tb.nrows()
    if on_disk is not None and nrows != on_disk and not own_rows:
        raise MSv2ChangedError(
            f"The MAIN table of {path} has {nrows} rows in this process and "
            f"{on_disk} on disk"
        )
    if expected_nrows is not None and nrows != expected_nrows:
        raise MainRowsChangedError(
            f"the MAIN table has {nrows} rows, the partitions are of {expected_nrows}"
        )
    return own_rows


def _may_have_changed(path: str, token: str | None) -> bool:
    """Whether the inputs of the partitions of an MS may have been written
    since its ``keys_token`` was ``token`` (unknown: True)."""
    if token is None:
        return True
    with casatools_serialized():
        return keys_token(path) != token


def _check_names(option: str, names) -> list[str] | None:
    """drop_variables / skip_columns as a list of names (a str is one
    name)."""
    if names is None:
        return None
    if isinstance(names, str):
        return [names]
    try:
        listed = list(names)
    except TypeError:
        raise TypeError(
            f"{option} must be a str or an iterable of str, got {names!r}"
        ) from None
    if not all(isinstance(name, str) for name in listed):
        raise TypeError(f"{option} must hold names (str), got {listed!r}")
    return listed


def _select(
    path: str,
    partitions: list[dict],
    partition_filter: Callable[[dict[str, Any]], bool] | None,
) -> list[tuple[str, int]]:
    """
    The partitions to open, as (MSv4 id, partition index): those that
    ``partition_filter`` (called with a copy of every description) selects,
    numbered as the converter numbers them (zero-padded ids of the selected
    partitions). As in the converter, an MS without MAIN rows (no
    partitions) gives none, an empty processing set, and a filter that
    selects none raises.
    """
    indices = list(range(len(partitions)))
    if partition_filter is not None:
        indices = [
            idx for idx in indices if partition_filter(copy.deepcopy(partitions[idx]))
        ]
        if not indices:
            raise RuntimeError("No partitions selected by partition_filter")
    if not indices:
        xradio_logger().info(f"{path} has no MAIN rows: an empty processing set")
        return []
    width = len(str(len(indices) - 1))
    return [(f"{ms_v4_id:0>{width}}", idx) for ms_v4_id, idx in enumerate(indices)]


def _warn_large_tree(path: str, n_selected: int) -> None:
    if n_selected > LARGE_TREE_PARTITIONS:
        warnings.warn(
            f"Opening {n_selected} partitions of {path}: every partition costs "
            "about 0.05-0.2 s to build plus 3-12 ms and 70-200 kB per DataTree node. "
            "partition_scheme=[] or a partition_filter opens fewer.",
            UserWarning,
            stacklevel=4,
        )


def _describe(partition: dict) -> str:
    keys = ("DATA_DESC_ID", "OBSERVATION_ID", "FIELD_ID", "SCAN_NUMBER", "STATE_ID")
    return ", ".join(f"{key} {partition.get(key)}" for key in keys if key in partition)


def _build_tree(
    path: str,
    result: PartitionsResult,
    selected: list[tuple[str, int]],
    build_options: dict,
    drop_variables: list[str] | None,
    on_partition_error: str,
    verify: RowCheck | None = None,
) -> tuple[xr.DataTree, bool]:
    """
    The processing set root and one MSv4 node per selected partition with
    MAIN rows (a partition without rows consumes its id and has no node, as
    in the converter). A partition that fails to open is left out (logged
    with its traceback and warned once) with on_partition_error="skip", and
    raises with "raise"; if no partition could be opened but some failed, a
    RuntimeError is raised. With ``verify``, every partition's description
    is checked against its rows: StalePartitionsError (whatever
    on_partition_error). A window of non-monotonic frequencies raises
    NonMonotonicAxisError (whatever on_partition_error). Returned with
    whether every selected partition opened.
    """
    root = xr.DataTree()
    root.attrs["type"] = "processing_set"
    # Sub-table data read once and shared by the partitions (python-casacore)
    subtable_cache = (
        SubtableCache(n_partitions=len(selected))
        if subtable_cache_supported()
        else None
    )
    failed: list[tuple[str, BaseException]] = []
    # (attached at once: setting a node in a tree copies its subtree)
    nodes: dict[str, xr.DataTree] = {}
    # (MAIN opened once, with the first partition: failing to open it fails
    # that partition, as when each opened it; casatools tables are used
    # under the lock of one read: opened by every partition)
    share_main = not uses_casatools()
    main_table = None
    stack = ExitStack()
    try:
        for ms_v4_id, idx in selected:
            partition = result.partitions[idx]
            name = msv4_name(path, ms_v4_id)
            xradio_logger().debug(
                f"Opening partition {idx} ({_describe(partition)}) as {name}"
            )
            try:
                if share_main and main_table is None:
                    main_table = stack.enter_context(open_table_ro(path))
                    # (the scalar columns that every partition reads, read once)
                    partition_rows = sum(
                        int(result.runs[i].lengths.sum()) for _, i in selected
                    )
                    stack.enter_context(
                        activate_shared_columns(
                            shared_columns(main_table, len(selected), partition_rows)
                        )
                    )
                node = open_partition(
                    path,
                    partition,
                    result.runs[idx],
                    node_name=name,
                    drop_variables=drop_variables,
                    subtable_cache=subtable_cache,
                    verify=verify,
                    main_table=main_table,
                    **build_options,
                )
            except (StalePartitionsError, NonMonotonicAxisError):
                raise
            except Exception as exc:
                what = f"Partition {idx} ({name}) of {path} could not be opened"
                if on_partition_error == "raise":
                    raise RuntimeError(f"{what}: {type(exc).__name__}: {exc}") from exc
                xradio_logger().error(
                    f"{what}, it is left out: {exc!r}\n{traceback.format_exc()}"
                )
                warnings.warn(
                    f"{what} and is left out of the processing set: "
                    f"{type(exc).__name__}: {exc}",
                    RuntimeWarning,
                    stacklevel=4,
                )
                failed.append((name, exc))
                continue
            if node is not None:
                nodes[name] = node
    finally:
        stack.close()
        # also after a failure: a kept traceback must not keep the cache alive
        if subtable_cache is not None:
            subtable_cache.clear()
    if failed and not nodes:
        raise RuntimeError(
            f"None of the {len(selected)} selected partitions of {path} could be "
            f"opened (on_partition_error='skip'); the first error: "
            f"{type(failed[0][1]).__name__}: {failed[0][1]}"
        ) from failed[0][1]
    root.children = nodes
    return root, not failed
