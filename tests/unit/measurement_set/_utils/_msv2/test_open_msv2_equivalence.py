"""
The ``xradio_msv2`` engine against the converter (fast tier): an MSv2 opened
with ``xr.open_datatree(ms, engine=MSv2BackendEntrypoint, ...)`` equals the
processing set ``convert_msv2_to_processing_set`` writes for it, opened with
``open_processing_set`` (the reference), on generated MSs (conftest.py).
Also: open_msv2, the partition memo, partition errors, open-time reads and
file handles.
"""

import collections
import contextlib
import copy
import hashlib
import json
import os
import shutil
import threading
import time
import warnings

import numpy as np
import pytest
import xarray as xr

from _xradio_xarray_backends import MSv2BackendEntrypoint
from xradio._utils._casacore.backend import BACKEND, tables
from xradio._utils.list_and_array import NonMonotonicAxisError
from xradio.measurement_set import (
    convert_msv2_to_processing_set,
    open_msv2,
    open_processing_set,
)
from xradio.measurement_set._utils._msv2 import (
    backend_arrays,
    backend_open,
    conversion,
    partition_cache,
)
from xradio.measurement_set._utils._msv2._tables import read_rows
from xradio.measurement_set._utils._msv2.partition_cache import PARTITIONS_MEMO
from xradio.schema.check import check_datatree
from xradio.testing.measurement_set.equivalence import (
    assert_nodes_identical,
    assert_processing_sets_equivalent,
)

ENGINE = MSv2BackendEntrypoint
# The partition cache is stored with python-casacore only (why_not_writable)
STORES_PARTITIONS = BACKEND != "arcae"


def _ddi(*ddis):
    """partition_filter: the partitions of these DDIs."""
    return lambda partition: partition["DATA_DESC_ID"][0] in ddis


def _target(partition):
    return "OBSERVE_TARGET#ON_SOURCE" in partition["OBS_MODE"][0]


# case: (variant of backend_ms, options of the converter and of the engine)
CASES = {
    "dense": ("dense", {}),
    "dense_time3_no_pointing": (
        "dense",
        {"main_chunksize": {"time": 3}, "with_pointing": False},
    ),
    "sparse_dup_field": ("sparse_dup", {"partition_scheme": ["FIELD_ID"]}),
    "baseline_major_time7": ("baseline_major", {"main_chunksize": {"time": 7}}),
    "time_descending_scan": ("time_descending", {"partition_scheme": ["SCAN_NUMBER"]}),
    "shuffled_phase_cal_interpolate": ("shuffled", {"phase_cal_interpolate": True}),
    "rich_field_scan_filtered": (
        "rich",
        {
            "partition_scheme": ["FIELD_ID", "SCAN_NUMBER"],
            "partition_filter": _ddi(3),
        },
    ),
    "rich_state_time3": (
        "rich",
        {
            "partition_scheme": ["STATE_ID"],
            "main_chunksize": {"time": 3},
            "partition_filter": _ddi(1, 2),
        },
    ),
    "rich_sub_scan_pointing_interpolate": (
        "rich",
        {
            "partition_scheme": ["SUB_SCAN_NUMBER"],
            "pointing_interpolate": True,
            "partition_filter": _ddi(0, 2),
        },
    ),
    "rich_source_ephemeris_interpolate": (
        "rich",
        {
            "partition_scheme": ["SOURCE_ID"],
            "ephemeris_interpolate": True,
            "partition_filter": _ddi(3),
        },
    ),
    "rich_sys_cal_interpolate_pointing_chunks": (
        "rich",
        {
            "sys_cal_interpolate": True,
            "pointing_chunksize": 0.00001,
            "partition_filter": _ddi(0, 3),
        },
    ),
    "rich_intent_filter": ("rich", {"partition_filter": _target}),
    "wsp_partial_field": ("wsp_partial", {"partition_scheme": ["FIELD_ID"]}),
    "no_weight_frequency_chunks": (
        "no_weight",
        {"main_chunksize": {"time": 4, "frequency": 8}},
    ),
    "single_dish_antenna1": (
        "single_dish",
        {"partition_scheme": ["ANTENNA1"], "partition_filter": _ddi(1)},
    ),
    "single_dish": ("single_dish", {}),
    "single_dish_corrected": ("single_dish_corrected", {}),
    "antenna1_without_autocorrelations": ("dense", {"partition_scheme": ["ANTENNA1"]}),
}


@pytest.fixture(scope="module")
def converted(backend_ms, tmp_path_factory):
    """``converted(case)``: the processing set the converter writes for a
    case of CASES (written on first use)."""
    base = tmp_path_factory.mktemp("msv2_engine_reference")
    paths: dict[str, str] = {}

    def get(case: str) -> str:
        if case not in paths:
            variant, options = CASES[case]
            out = str(base / f"{case}.ps.zarr")
            convert_msv2_to_processing_set(backend_ms(variant), out, **options)
            paths[case] = out
        return paths[case]

    yield get
    shutil.rmtree(base, ignore_errors=True)


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.filterwarnings("error::numpy.exceptions.ComplexWarning")
def test_engine_equals_the_converted_processing_set(
    case, backend_ms, converted, ms_copy
):
    """
    The engine's processing set equals the converted one, on a copy of the
    MS: with chunks={} against array_backend="dask" (cold: the partitions
    are computed and stored in the copy), with chunks=None against
    array_backend="xarray" (warm: the partitions read from the copy; with
    arcae computed again), and
    with the partition cache off. Same nodes, identical datasets (dates
    aside), the converter's dask chunks of the main data variables, lazy
    selections and accessors.
    """
    variant, options = CASES[case]
    # (same name as the converted MS: the MSv4 names derive from it)
    msname = ms_copy(variant, name=f"{variant}.ms")
    reference = converted(case)
    partition_cache.clear_partition_memo()

    cold = xr.open_datatree(
        msname, engine=ENGINE, chunks={}, partition_cache="auto", **options
    )
    assert PARTITIONS_MEMO.stats["computed"] == 1
    assert (
        os.path.isdir(os.path.join(msname, partition_cache.SUBTABLE_NAME))
        == STORES_PARTITIONS
    )
    assert_processing_sets_equivalent(
        cold, open_processing_set(reference, array_backend="dask")
    )

    partition_cache.clear_partition_memo()
    warm = xr.open_datatree(
        msname, engine=ENGINE, chunks=None, partition_cache="auto", **options
    )
    assert PARTITIONS_MEMO.stats["stored hits"] == STORES_PARTITIONS
    assert PARTITIONS_MEMO.stats["computed"] == (not STORES_PARTITIONS)
    assert_processing_sets_equivalent(
        warm,
        open_processing_set(reference, array_backend="xarray"),
        chunks=False,
        accessors=False,
    )

    off = xr.open_datatree(msname, engine=ENGINE, chunks={}, **options)
    # (off: not memoised)
    assert PARTITIONS_MEMO.stats["computed"] == (not STORES_PARTITIONS)
    assert_nodes_identical(off, open_processing_set(reference))
    if case == "antenna1_without_autocorrelations":
        assert not cold.children and cold.attrs == {"type": "processing_set"}


def _store_contents(path: str) -> tuple[dict, dict, dict]:
    """The sha256 of every chunk file, every array's zarr.json and every
    group's attributes, without dates."""

    def strip(obj):
        if isinstance(obj, dict):
            return {
                k: strip(v)
                for k, v in obj.items()
                if k not in ("creation_date", "date")
            }
        if isinstance(obj, list):
            return [strip(v) for v in obj]
        return obj

    chunks, arrays, groups = {}, {}, {}
    for dirpath, _, filenames in os.walk(path):
        for filename in filenames:
            file_path = os.path.join(dirpath, filename)
            rel = os.path.relpath(file_path, path)
            with open(file_path, "rb") as f:
                content = f.read()
            if filename != "zarr.json":
                chunks[rel] = hashlib.sha256(content).hexdigest()
                continue
            metadata = strip(json.loads(content))
            if metadata["node_type"] == "array":
                arrays[rel] = metadata
            else:
                groups[rel] = metadata.get("attributes", {})
    return chunks, arrays, groups


@pytest.mark.parametrize(
    "case",
    [
        "dense",
        "rich_sub_scan_pointing_interpolate",
        "single_dish_antenna1",
        "rich_state_time3",
    ],
)
def test_to_zarr_writes_the_converted_processing_set(
    case, backend_ms, converted, tmp_path
):
    """
    The engine's tree (chunks={}) written by to_zarr has the chunk files,
    array metadata and group attributes of the converted processing set, and
    the schema check finds what it finds in the converted one (the generated
    MSs give a few issues in sub-datasets).

    With time chunks (main_chunksize), the coordinates along time
    (scan_name, field_name) are dask arrays in the data's time chunks (so
    that Dataset.chunks is defined), which to_zarr writes in those chunks,
    where the converter writes one chunk: their values are the same.
    """
    variant, options = CASES[case]
    tree = xr.open_datatree(backend_ms(variant), engine=ENGINE, chunks={}, **options)
    reference = open_processing_set(converted(case))
    assert str(check_datatree(tree)) == str(check_datatree(reference))
    out = str(tmp_path / "engine.ps.zarr")
    tree.to_zarr(out, mode="w")
    chunks_e, arrays_e, groups_e = _store_contents(out)
    chunks_r, arrays_r, groups_r = _store_contents(converted(case))
    time_chunked = "main_chunksize" in options
    if time_chunked:
        rechunked = {"scan_name", "field_name"}

        def keep(rel):
            return rel.split(os.sep)[1] not in rechunked

        chunks_e = {k: v for k, v in chunks_e.items() if keep(k)}
        chunks_r = {k: v for k, v in chunks_r.items() if keep(k)}
        for rel in [k for k in arrays_r if not keep(k)]:
            meta_e, meta_r = arrays_e.pop(rel), arrays_r.pop(rel)
            assert meta_e["chunk_grid"] != meta_r["chunk_grid"]
            meta_e.pop("chunk_grid"), meta_r.pop("chunk_grid")
            assert meta_e == meta_r, rel
        written = open_processing_set(out)
        assert_nodes_identical(written, reference)
    assert sorted(chunks_e) == sorted(chunks_r)
    assert [name for name in chunks_r if chunks_e[name] != chunks_r[name]] == []
    assert arrays_e == arrays_r
    assert groups_e == groups_r


def test_open_msv2(backend_ms, converted):
    """open_msv2 equals open_processing_set of the converted processing set,
    for both array backends and with scan_intents."""
    variant, options = CASES["rich_intent_filter"]
    msname, reference = backend_ms(variant), converted("rich_intent_filter")
    for array_backend in ("dask", "xarray"):
        engine = open_msv2(msname, array_backend=array_backend, **options)
        assert_processing_sets_equivalent(
            engine,
            open_processing_set(reference, array_backend=array_backend),
            chunks=array_backend == "dask",
            accessors=False,
        )
    intents = ["OBSERVE_TARGET#ON_SOURCE"]
    engine = open_msv2(msname, scan_intents=intents, **options)
    assert_nodes_identical(engine, open_processing_set(reference, scan_intents=intents))
    with pytest.raises(ValueError, match="array_backend"):
        open_msv2(msname, array_backend="numpy")


def test_error_classes_are_exported():
    """The engine's error and warning classes are attributes of
    xradio.measurement_set (the submodule open_msv2 is shadowed by the
    function of that name), usable as warning filter categories."""
    import xradio.measurement_set as ms_api
    from xradio.measurement_set._utils._msv2 import backend_errors

    for name in ("MSv2ChangedError", "MSv2ReadError", "PartitionCacheWarning"):
        assert getattr(ms_api, name) is getattr(backend_errors, name)
        assert name in ms_api.__all__
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", category=ms_api.PartitionCacheWarning)
        warnings.warn("not stored", backend_errors.PartitionCacheWarning, stacklevel=1)
    assert caught == []


def test_drop_variables_equal_deleted_variables(backend_ms, converted):
    """drop_variables of main data variables equals deleting them from the
    converted processing set (variables and data group roles)."""
    variant, options = CASES["dense"]
    reference = open_processing_set(converted("dense"))
    for node in reference.children.values():
        node.xr_ms.delete_data_variables(["WEIGHT", "FLAG"])
    engine = xr.open_datatree(
        backend_ms(variant),
        engine=ENGINE,
        chunks={},
        drop_variables=["WEIGHT", "FLAG"],
        **options,
    )
    assert_nodes_identical(engine, reference)
    for node in engine.children.values():
        assert "weight" not in node.attrs["data_groups"]["base"]


def _bad_cells(msname: str, column: str, rows) -> None:
    """Give ``rows`` of a MAIN column cells of half the channels (a
    StandardStMan column: only a read finds them)."""
    from xradio._utils._casacore.backend import tables

    with tables.table(msname, readonly=False, ack=False) as main_tb:
        if column not in main_tb.colnames():  # WEIGHT_SPECTRUM, StandardStMan
            desc = tables.makearrcoldesc(column, 0.0, ndim=2, valuetype="float")
            main_tb.addcols(tables.maketabdesc([desc]))
            shape = (main_tb.nrows(),) + main_tb.getcell("DATA", 0).shape
            main_tb.putcol(column, np.ones(shape, dtype=np.float32))
        for row in rows:
            cell = main_tb.getcell(column, row)
            main_tb.putcell(column, row, cell[: cell.shape[0] // 2])


@pytest.mark.parametrize(
    "variant, column, variable, rows",
    [
        # every partition (DDI x OBS_MODE) has a bad MODEL_DATA cell
        ("rich", "MODEL_DATA", "VISIBILITY_MODEL", [7, 207, 307, 507, 607, 807, 907]),
        ("dense", "WEIGHT_SPECTRUM", "WEIGHT_CORRECTED", [7, 307, 607, 907]),
    ],
)
def test_skip_columns_gives_the_converters_tree(
    ms_copy, tmp_path, variant, column, variable, rows
):
    """A MAIN column with cells that only a read finds bad: the converter
    leaves it out (WEIGHT_SPECTRUM: WEIGHT_CORRECTED from the WEIGHT column); the
    engine's read of it raises an MSv2ReadError that names skip_columns, and
    skip_columns=[column] gives the converter's tree."""
    from xradio.measurement_set import MSv2ReadError

    msname = ms_copy(variant)
    _bad_cells(msname, column, rows + [1007] * (variant == "rich"))
    options = {"with_pointing": False}
    out = str(tmp_path / "reference.ps.zarr")
    convert_msv2_to_processing_set(msname, out, **options)
    reference = open_processing_set(out)
    engine = xr.open_datatree(msname, engine=ENGINE, chunks={}, **options)
    assert sorted(engine.children) == sorted(reference.children)
    with pytest.raises(MSv2ReadError) as raised:
        engine[next(iter(engine.children))][variable].values  # noqa: B018
    message = str(raised.value)
    assert f"skip_columns=['{column}']" in message
    assert f"drop_variables=['{variable}']" in message
    if column == "WEIGHT_SPECTRUM":
        assert "WEIGHT column" in message
    skipped = xr.open_datatree(
        msname, engine=ENGINE, chunks={}, skip_columns=column, **options
    )
    assert_processing_sets_equivalent(skipped, reference, chunks=True, accessors=False)
    if column == "MODEL_DATA":
        for node in skipped.children.values():
            assert "model" not in node.attrs["data_groups"]
            assert "field_and_source_model_xds" not in node.children
    with pytest.raises(TypeError, match="skip_columns"):
        xr.open_datatree(msname, engine=ENGINE, skip_columns=[1])


@pytest.mark.parametrize("kind", ["standard_stman", "reference"])
def test_weight_from_unchecked_weight_spectrum(ms_copy, tmp_path, monkeypatch, kind):
    """WEIGHT_CORRECTED from a WEIGHT_SPECTRUM column whose cells only a read
    can check: a selection of it that avoids the cells that cannot be read
    raises MSv2ReadError too (the converter reads it from the WEIGHT
    column for the whole partition), and in a partition whose cells can all
    be read it gives the converter's values; the cells of such a partition
    are checked once in a process.

    - "standard_stman": a StandardStMan WEIGHT_SPECTRUM with a cell of half
      the channels in the first DDI only (time 0);
    - "reference": a reference table of an MS whose TiledShapeStMan
      WEIGHT_SPECTRUM has undefined cells in the middle of every DDI (time
      10).
    """
    from xradio._utils._casacore.backend import tables
    from xradio.measurement_set import MSv2ReadError
    from xradio.measurement_set._utils._msv2 import backend_arrays

    if kind == "standard_stman":
        msname = ms_copy("dense")
        _bad_cells(msname, "WEIGHT_SPECTRUM", [7])
    else:
        msname = str(tmp_path / "reference.ms")
        parent = ms_copy("wsp_partial")
        with tables.table(parent, ack=False) as main_tb:
            main_tb.query("ANTENNA1 >= 0", name=msname).close()
        for name in os.listdir(parent):
            if os.path.isfile(os.path.join(parent, name, "table.dat")):
                shutil.copytree(os.path.join(parent, name), os.path.join(msname, name))
    options = {"with_pointing": False}
    out = str(tmp_path / "reference.ps.zarr")
    convert_msv2_to_processing_set(msname, out, **options)
    reference = open_processing_set(out, array_backend="xarray")
    scans = []
    scan = backend_arrays._scan_cell_shapes

    def spy(table, col, rows, expected):
        scans.append(col)
        return scan(table, col, rows, expected)

    monkeypatch.setattr(backend_arrays, "_scan_cell_shapes", spy)
    engine = xr.open_datatree(msname, engine=ENGINE, **options)
    names = sorted(engine.children)
    assert names == sorted(reference.children)
    bad = names[:1] if kind == "standard_stman" else names
    selection = {"time": slice(12, None)}  # (none of the cells that cannot be read)
    for name in names:
        weight = engine[name]["WEIGHT_CORRECTED"].isel(selection)
        if name in bad:
            for _ in range(2):
                with pytest.raises(
                    MSv2ReadError, match=r"skip_columns=\['WEIGHT_SPECTRUM'\]"
                ):
                    weight.values  # noqa: B018
            continue
        expected = reference[name]["WEIGHT_CORRECTED"].isel(selection).values
        for _ in range(2):
            values = weight.values
            assert values.dtype == expected.dtype
            assert values.tobytes() == expected.tobytes()
    # (once per partition that can be read, on every read of one that cannot)
    assert scans == ["WEIGHT_SPECTRUM"] * (len(names) + len(bad))


@pytest.mark.skipif(
    BACKEND == "arcae",
    reason="needs python-casacore's haslock and resync (the arcae shim has no locks)",
)
@pytest.mark.parametrize("mode", ["off", "auto"])
def test_open_while_main_is_written(ms_copy, monkeypatch, mode):
    """An open that sees MAIN with fewer rows than its lock file tells, also
    after re-reading it (rows another process is adding: writing MAIN while
    the MS is opened is not supported), raises MSv2ChangedError from the
    open, before anything is stored in the MS."""
    import dataclasses

    from xradio.measurement_set import MSv2ChangedError

    msname = ms_copy("dense")
    read_table_lock = backend_open.read_table_lock

    def more_rows(path):
        lock = read_table_lock(path)
        if os.path.realpath(path) != os.path.realpath(msname):
            return lock
        return dataclasses.replace(lock, nrrow=lock.nrrow + 10)

    monkeypatch.setattr(backend_open, "read_table_lock", more_rows)
    with pytest.raises(MSv2ChangedError, match="rows in this process and"):
        open_msv2(msname, partition_cache=mode)
    assert not os.path.exists(os.path.join(msname, "XRADIO_PARTITIONS"))


def test_relative_path_and_chdir(backend_ms, tmp_path, monkeypatch):
    """The lazy arrays read the MS by its absolute path: a relative path
    opened before a chdir still reads."""
    msname = backend_ms("dense")
    monkeypatch.chdir(os.path.dirname(msname))
    tree = xr.open_datatree(os.path.basename(msname), engine=ENGINE, chunks={})
    expected = tree["dense_0"].VISIBILITY.isel(time=slice(0, 3)).values
    monkeypatch.chdir(tmp_path)
    np.testing.assert_array_equal(
        tree["dense_0"].VISIBILITY.isel(time=slice(0, 3)).values, expected
    )


@pytest.fixture
def grid_reads(monkeypatch):
    """The MAIN grid reads: (column, number of rows) of every
    read_rows_to_grid call (of whole cells, or sliced) and every read of one
    run of rows with one call (``_read_run``, with arcae)."""
    reads = []
    read_rows_to_grid = read_rows.read_rows_to_grid
    read_run = backend_arrays.MSv2MainColumnArray._read_run

    def spy(table, col, plan, *args, **kwargs):
        reads.append((col, int(plan.rows.size)))
        return read_rows_to_grid(table, col, plan, *args, **kwargs)

    def spy_run(self, table, plan, *args, **kwargs):
        done = read_run(self, table, plan, *args, **kwargs)
        if done:
            reads.append((self.col, int(plan.grid.rows.size)))
        return done

    monkeypatch.setattr(read_rows, "read_rows_to_grid", spy)
    monkeypatch.setattr(backend_arrays, "read_rows_to_grid", spy)
    monkeypatch.setattr(backend_arrays.MSv2MainColumnArray, "_read_run", spy_run)
    return reads


def test_open_reads_no_main_data_and_a_selection_reads_its_rows(backend_ms, grid_reads):
    """Opening reads no MAIN data column on the grid (only the first cell of
    a partition per column, for its dtype); a selection of 2 times and 1
    channel under chunks={} reads the rows of those 2 times only."""
    tree = xr.open_datatree(
        backend_ms("dense"), engine=ENGINE, chunks={}, main_chunksize={"time": 10}
    )
    assert grid_reads == []
    values = (
        tree["dense_0"].VISIBILITY.isel(time=slice(0, 2), frequency=slice(0, 1)).values
    )
    assert values.shape == (2, 10, 1, 2)
    assert grid_reads == [("DATA", 2 * 10)]


def test_large_tree_warning(backend_ms, monkeypatch):
    monkeypatch.setattr(backend_open, "LARGE_TREE_PARTITIONS", 3)
    with pytest.warns(UserWarning, match="Opening 4 partitions"):
        xr.open_datatree(backend_ms("dense"), engine=ENGINE)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        xr.open_datatree(backend_ms("dense"), engine=ENGINE, partition_filter=_ddi(0))


def _ms_fds(msname: str) -> list[str]:
    root = os.path.realpath(msname)
    found = []
    for fd in os.listdir("/proc/self/fd"):
        with contextlib.suppress(OSError):
            target = os.readlink(f"/proc/self/fd/{fd}")
            if target.startswith(root + os.sep):
                found.append(target)
    return found


@pytest.fixture
def failing_partitions(monkeypatch):
    """Make the partitions of the given DDIs fail to open."""
    open_partition = backend_open.open_partition
    failing: set[int] = set()

    def spy(path, partition_info, *args, **kwargs):
        if partition_info["DATA_DESC_ID"][0] in failing:
            raise ValueError(
                f"simulated failure of DDI {partition_info['DATA_DESC_ID']}"
            )
        return open_partition(path, partition_info, *args, **kwargs)

    monkeypatch.setattr(backend_open, "open_partition", spy)
    return failing


def test_on_partition_error(backend_ms, failing_partitions, monkeypatch):
    """skip (default): a partition that fails is left out with a warning and
    a logged traceback (the others keep their names), RuntimeError only if
    all fail; raise: a RuntimeError naming the node."""

    class Logger:
        errors: list[str] = []

        def error(self, message):
            self.errors.append(message)

        def info(self, message):
            pass

        debug = info

    logger = Logger()
    monkeypatch.setattr(backend_open, "xradio_logger", lambda: logger)
    msname = backend_ms("dense")
    failing_partitions.add(1)
    with pytest.warns(RuntimeWarning, match=r"Partition 1 \(dense_1\)") as record:
        tree = xr.open_datatree(msname, engine=ENGINE)
    assert len([w for w in record if issubclass(w.category, RuntimeWarning)]) == 1
    assert sorted(tree.children) == ["dense_0", "dense_2", "dense_3"]
    assert len(logger.errors) == 1
    assert "simulated failure" in logger.errors[0] and "Traceback" in logger.errors[0]
    with pytest.raises(RuntimeError, match=r"Partition 1 \(dense_1\) of .* could not"):
        xr.open_datatree(msname, engine=ENGINE, on_partition_error="raise")
    failing_partitions.update({0, 2, 3})
    with pytest.raises(RuntimeError, match="None of the 4 selected partitions"):
        with pytest.warns(RuntimeWarning):
            xr.open_datatree(msname, engine=ENGINE)
    with pytest.raises(ValueError, match="on_partition_error"):
        xr.open_datatree(msname, engine=ENGINE, on_partition_error="ignore")


def test_tree_attaches_the_opened_partitions(backend_ms, monkeypatch):
    """The MSv4 nodes of the tree are the nodes open_partition returned, in
    its order, attached as they are (setting a node in a tree would copy its
    subtree); the partitions without MAIN rows have none."""
    open_partition = backend_open.open_partition
    opened = []

    def spy(*args, **kwargs):
        node = open_partition(*args, **kwargs)
        opened.append(node)
        return node

    monkeypatch.setattr(backend_open, "open_partition", spy)
    tree = backend_open.open_msv2_tree(backend_ms("rich"))
    nodes = [node for node in opened if node is not None]
    assert len(nodes) == len(tree.children) > 1
    assert all(
        attached is node
        for attached, node in zip(tree.children.values(), nodes, strict=True)
    )


def test_partitions_read_one_main_table(backend_ms, monkeypatch):
    """The partitions of an open are built from one MAIN table, opened for
    all of them (casatools: one each)."""
    tables_read = []
    open_main = conversion.open_partition_main_table

    def spy(in_file, partition_info, main_row_runs=None, main_table=None):
        tables_read.append(main_table)
        return open_main(in_file, partition_info, main_row_runs, main_table)

    monkeypatch.setattr(conversion, "open_partition_main_table", spy)
    tree = backend_open.open_msv2_tree(backend_ms("rich"))
    assert len(tables_read) >= len(tree.children) > 1
    if BACKEND == "casatools":
        assert tables_read == [None] * len(tables_read)
    else:
        assert tables_read[0] is not None
        assert all(table is tables_read[0] for table in tables_read)


@pytest.mark.skipif(BACKEND == "casatools", reason="every partition opens MAIN")
@pytest.mark.parametrize("variant", ["rich", "shuffled"])
def test_partitions_share_the_scalar_columns_of_main(backend_ms, variant, monkeypatch):
    """The scalar columns of MAIN that the partitions of an open read are read
    once for all of them (read_rows.SharedMainColumns): the tree of an open
    that reads them per partition."""
    msname = backend_ms(variant)
    shared_reads = []
    read_scalar_column = read_rows.read_scalar_column
    read_scalar_columns = read_rows.read_scalar_columns

    def spy(table, col):
        shared_reads.append(col)
        return read_scalar_column(table, col)

    def spy_together(table, cols):
        values = read_scalar_columns(table, cols)
        shared_reads.extend(values)
        return values

    monkeypatch.setattr(read_rows, "read_scalar_column", spy)
    monkeypatch.setattr(read_rows, "read_scalar_columns", spy_together)
    tree = xr.open_datatree(msname, engine=ENGINE)
    assert len(tree.children) > 1
    assert "TIME" in shared_reads and len(set(shared_reads)) == len(shared_reads)
    monkeypatch.setattr(read_rows, "SHARED_COLUMNS_MAX_ROWS", 0)
    shared_reads.clear()
    own_reads = xr.open_datatree(msname, engine=ENGINE)
    assert shared_reads == []
    assert_nodes_identical(tree, own_reads)


@pytest.mark.skipif(BACKEND == "casatools", reason="every partition opens MAIN")
def test_main_table_failure_fails_the_partitions(backend_ms, monkeypatch):
    """A MAIN table that cannot be opened for the partitions of an open
    fails them as on_partition_error says, as when each opened it."""

    def failing_open(path, *args, **kwargs):
        raise OSError("simulated failure to open MAIN")

    monkeypatch.setattr(backend_open, "_check_main_is_current", lambda *args: False)
    monkeypatch.setattr(backend_open, "open_table_ro", failing_open)
    msname = backend_ms("dense")
    with pytest.raises(RuntimeError, match=r"Partition 0 \(dense_0\) of .* could not"):
        xr.open_datatree(msname, engine=ENGINE, on_partition_error="raise")
    with pytest.raises(RuntimeError, match="None of the 4 selected partitions"):
        with pytest.warns(RuntimeWarning, match="simulated failure to open MAIN"):
            xr.open_datatree(msname, engine=ENGINE)


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs /proc")
def test_no_ms_file_left_open(backend_ms, tmp_path, failing_partitions):
    """No file of the MS is open after an open, a read and an open that
    skipped a partition, but with arcae those of MAIN (opened by the open
    for the reads, kept open until closed); none after a failed open."""
    msname = str(tmp_path / "copy.ms")
    shutil.copytree(backend_ms("rich"), msname)
    kept = {os.path.realpath(msname)} if BACKEND == "arcae" else set()

    def open_tables():
        return {os.path.dirname(f) for f in _ms_fds(msname)}

    tree = xr.open_datatree(msname, engine=ENGINE, chunks={})
    assert open_tables() == kept
    tree["copy_1"].VISIBILITY.values  # noqa: B018
    assert open_tables() == kept
    backend_arrays.KEPT_MAIN.close_all()
    assert _ms_fds(msname) == []
    failing_partitions.add(2)
    with pytest.raises(RuntimeError):
        xr.open_datatree(msname, engine=ENGINE, on_partition_error="raise")
    assert _ms_fds(msname) == []
    with pytest.warns(RuntimeWarning):
        xr.open_datatree(msname, engine=ENGINE)
    assert open_tables() == kept
    backend_arrays.KEPT_MAIN.close_all()
    assert _ms_fds(msname) == []


def test_partition_filter(backend_ms):
    """The filter gets copies of the descriptions; the MSv4s of the selected
    partitions are numbered as by the converter; selecting none raises."""
    seen = []

    def mutating_filter(partition):
        seen.append(partition)
        keep = partition["DATA_DESC_ID"][0] in (1, 3)
        partition["DATA_DESC_ID"] = [99]
        return keep

    msname = backend_ms("dense")
    tree = xr.open_datatree(msname, engine=ENGINE, partition_filter=mutating_filter)
    assert len(seen) == 4
    assert sorted(tree.children) == ["dense_0", "dense_1"]
    assert tree["dense_1"].frequency.attrs["spectral_window_name"].endswith("_1")
    with pytest.raises(
        RuntimeError, match="No partitions selected by partition_filter"
    ):
        xr.open_datatree(msname, engine=ENGINE, partition_filter=lambda p: False)


# Channel orders of a decreasing window (SPW 1 of backend_ms) that cannot be
# reversed
IRREVERSIBLE_ORDERS = {
    "first_step_up": [1, 0, *range(2, 16)],
    "last_step_up": [*range(14), 15, 14],
    "blocks": [*range(12, 16), *range(8, 12), *range(4, 8), *range(4)],
    "tied": [0, 0, *range(2, 16)],
    "constant": [0] * 16,
}


def _reorder_channels(msname: str, spw: int, order: list[int]) -> None:
    """Rewrite the CHAN_FREQ of a spectral window as ``CHAN_FREQ[order]``."""
    with tables.table(
        os.path.join(msname, "SPECTRAL_WINDOW"), readonly=False, ack=False
    ) as spw_tb:
        spw_tb.putcell("CHAN_FREQ", spw, spw_tb.getcell("CHAN_FREQ", spw)[order])


@pytest.mark.parametrize("options", [{}, {"on_partition_error": "raise"}])
@pytest.mark.parametrize("order", list(IRREVERSIBLE_ORDERS))
def test_non_monotonic_frequencies_raise(ms_copy, order, options):
    """Frequencies that neither increase nor decrease raise, whatever
    on_partition_error: not wrapped, not skipped with a warning; the error
    names the window, the converter and CASA."""
    msname = ms_copy("dense")
    _reorder_channels(msname, 1, IRREVERSIBLE_ORDERS[order])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(
            NonMonotonicAxisError,
            match="spectral window 1 .*convert_msv2_to_processing_set.*CASA",
        ):
            open_msv2(msname, **options)


def test_partition_filter_leaves_out_a_non_monotonic_window(ms_copy):
    msname = ms_copy("dense")
    _reorder_channels(msname, 1, IRREVERSIBLE_ORDERS["blocks"])
    assert len(open_msv2(msname, partition_filter=_ddi(0, 1)).children) == 2


@pytest.mark.parametrize("n_channels", [1, 2])
def test_few_channels_open_in_both_directions(tmp_path, n_channels):
    """As the converter writes them, SPW 0 given increasing, SPW 1 decreasing."""
    from xradio.testing.measurement_set.msv2_io import default_ms_descr, gen_test_ms

    msname, out = str(tmp_path / "few.ms"), str(tmp_path / "few.ps.zarr")
    gen_test_ms(
        msname,
        descr=dict(default_ms_descr, nchans=n_channels),
        opt_tables=True,
        vlbi_tables=False,
        required_only=True,
        misbehave=False,
    )
    with tables.table(
        os.path.join(msname, "SPECTRAL_WINDOW"), readonly=False, ack=False
    ) as spw_tb:
        for spw, step in enumerate((1.0e6, -1.0e6)):
            spw_tb.putcell("CHAN_FREQ", spw, 1.0e9 + step * np.arange(n_channels))
    convert_msv2_to_processing_set(msname, out)
    tree = open_msv2(msname, on_partition_error="raise")
    assert_processing_sets_equivalent(tree, open_processing_set(out), accessors=False)
    assert len(tree.children) == 4
    for node in tree.children.values():
        assert node.sizes["frequency"] == n_channels
        assert np.all(np.diff(node.frequency.values) > 0)


def test_system_calibration_follows_a_decreasing_window(tmp_path):
    """TCAL_SPECTRUM of channel i has value i: reversed with the main axis."""
    from xradio.testing.measurement_set.msv2_io import default_ms_descr, gen_test_ms

    msname, out = str(tmp_path / "syscal.ms"), str(tmp_path / "syscal.ps.zarr")
    gen_test_ms(
        msname,
        descr=dict(default_ms_descr, nchans=10),  # the channels of its SYSCAL
        opt_tables=True,
        vlbi_tables=False,
        required_only=True,
        misbehave=False,
    )
    with tables.table(
        os.path.join(msname, "SPECTRAL_WINDOW"), readonly=False, ack=False
    ) as spw_tb:
        spw_tb.putcell("CHAN_FREQ", 0, 1.0e9 - 1.0e6 * np.arange(10))
    with tables.table(
        os.path.join(msname, "SYSCAL"), readonly=False, ack=False
    ) as syscal_tb:
        shape = syscal_tb.getcol("TCAL_SPECTRUM").shape
        syscal_tb.putcol(
            "TCAL_SPECTRUM",
            np.broadcast_to(np.arange(10.0)[:, np.newaxis], shape).copy(),
        )
    convert_msv2_to_processing_set(msname, out)
    tree = open_msv2(msname, on_partition_error="raise")
    assert_processing_sets_equivalent(tree, open_processing_set(out), accessors=False)
    nodes = [n for n in tree.children.values() if "system_calibration_xds" in n]
    assert nodes
    for node in nodes:
        sys_cal = node["system_calibration_xds"]
        assert np.array_equal(sys_cal.frequency_system_cal, node.frequency)
        tcal = sys_cal.TCAL.isel(antenna_name=0, time_system_cal=0, receptor_label=0)
        assert np.array_equal(tcal, np.arange(10)[::-1])


def test_empty_main_is_an_empty_processing_set(backend_ms, tmp_path):
    """An MS without MAIN rows opens as the empty processing set that the
    converter writes for it (with any cache mode); a partition_filter
    raises, as in the converter."""
    from xradio._utils._casacore.backend import tables

    msname = str(tmp_path / "empty.ms")
    with tables.table(backend_ms("dense"), ack=False) as main_tb:
        none = main_tb.query("FALSE")
        none.copy(msname, deep=True).close()  # (MAIN without rows, sub-tables)
        none.close()
    out = str(tmp_path / "empty.ps.zarr")
    convert_msv2_to_processing_set(msname, out)
    reference = open_processing_set(out)
    assert reference.attrs["type"] == "processing_set" and not reference.children
    for mode in ("off", "auto", "read"):
        tree = xr.open_datatree(msname, engine=ENGINE, partition_cache=mode)
        assert dict(tree.attrs) == dict(reference.attrs) and not tree.children
    assert not open_msv2(msname).children
    for opener in (convert_msv2_to_processing_set, None):
        with pytest.raises(
            RuntimeError, match="No partitions selected by partition_filter"
        ):
            if opener is None:
                xr.open_datatree(msname, engine=ENGINE, partition_filter=_target)
            else:
                opener(msname, out, partition_filter=_target, persistence_mode="w")


def test_option_errors(backend_ms, monkeypatch):
    msname = backend_ms("dense")
    with pytest.raises(TypeError, match="partition_scheme"):
        xr.open_datatree(msname, engine=ENGINE, partition_scheme="FIELD_ID")
    with pytest.raises(ValueError, match="NOT_A_KEY"):
        xr.open_datatree(msname, engine=ENGINE, partition_scheme=["NOT_A_KEY"])
    with pytest.raises(ValueError, match="partition_cache"):
        xr.open_datatree(msname, engine=ENGINE, partition_cache="sometimes")
    monkeypatch.setenv("XRADIO_MSV2_PARTITION_CACHE", "sometimes")
    with pytest.raises(ValueError, match="XRADIO_MSV2_PARTITION_CACHE"):
        xr.open_datatree(msname, engine=ENGINE)
    with pytest.raises(TypeError, match="drop_variables"):
        xr.open_datatree(msname, engine=ENGINE, drop_variables=3, partition_cache="off")
    with pytest.raises(TypeError, match="partition_filter"):
        xr.open_datatree(
            msname, engine=ENGINE, partition_filter=[0], partition_cache="off"
        )


# --- the partition memo --------------------------------------------------------


def test_memo_modes(ms_copy, monkeypatch):
    msname = ms_copy("dense")
    partition_cache.clear_partition_memo()
    path = os.path.abspath(msname)
    first = partition_cache.load_or_create_partitions(path, [], "read")
    assert (first.source, first.status) == ("fresh", "memory:mode-read")
    first.partitions[0]["DATA_DESC_ID"] = [99]  # copies: the memo is unchanged
    for mode in ("auto", "read"):
        result = partition_cache.load_or_create_partitions(path, [], mode)
        assert (result.source, result.status) == ("memo", "hit-memory")
        assert result.partitions[0]["DATA_DESC_ID"] == [0]
    result = partition_cache.load_or_create_partitions(path, [], "rebuild")
    assert result.source == "fresh" and PARTITIONS_MEMO.stats["computed"] == 2
    result = partition_cache.load_or_create_partitions(path, [], "off")
    assert result.status == "memory:mode-off" and PARTITIONS_MEMO.stats["computed"] == 2
    # by scheme key: another scheme is computed; the same keys in another
    # order, or with mandatory keys, are the same scheme
    other = partition_cache.load_or_create_partitions(
        path, ["FIELD_ID", "SCAN_NUMBER"], "auto"
    )
    assert other.source == "fresh"
    same = partition_cache.load_or_create_partitions(
        path, ["SCAN_NUMBER", "DATA_DESC_ID", "FIELD_ID"], "auto"
    )
    assert same.source == "memo" and same.partitions == other.partitions
    # the environment variable sets the default mode
    monkeypatch.setenv("XRADIO_MSV2_PARTITION_CACHE", "auto")
    assert partition_cache.resolve_partition_cache_mode(None) == "auto"
    assert partition_cache.resolve_partition_cache_mode("off") == "off"


def test_memo_hit_computes_nothing(backend_ms, monkeypatch):
    msname = backend_ms("rich")
    partition_cache.clear_partition_memo()
    cold = xr.open_datatree(msname, engine=ENGINE, partition_cache="read")
    with monkeypatch.context() as m:
        m.setattr(
            partition_cache,
            "create_partitions_with_main_rows",
            lambda *a, **k: pytest.fail("partitions computed"),
        )
        monkeypatch.setenv("XRADIO_MSV2_PARTITION_CACHE", "read")
        warm = xr.open_datatree(msname, engine=ENGINE)
    assert sorted(warm.children) == sorted(cold.children)


def test_memo_follows_changes_of_the_ms(backend_ms, tmp_path):
    """A change of a MAIN key column makes the next open compute the
    partitions again (the tree then equals the converter's of the changed
    MS)."""
    from xradio._utils._casacore.backend import tables

    msname = str(tmp_path / "changed.ms")
    shutil.copytree(backend_ms("dense"), msname)
    partition_cache.clear_partition_memo()
    before = xr.open_datatree(
        msname, engine=ENGINE, partition_cache="auto", partition_scheme=["FIELD_ID"]
    )
    assert len(before.children) == 4
    with tables.table(msname, readonly=False, ack=False) as main_tb:
        field = main_tb.getcol("FIELD_ID").copy()
        field[::2] = 1
        main_tb.putcol("FIELD_ID", field)
    after = xr.open_datatree(
        msname,
        engine=ENGINE,
        chunks={},
        partition_cache="auto",
        partition_scheme=["FIELD_ID"],
    )
    assert PARTITIONS_MEMO.stats["computed"] == 2
    convert_msv2_to_processing_set(
        msname, str(tmp_path / "changed.ps.zarr"), partition_scheme=["FIELD_ID"]
    )
    assert len(after.children) == 8
    assert_nodes_identical(
        after, open_processing_set(str(tmp_path / "changed.ps.zarr"))
    )


def test_memo_computes_once_for_concurrent_opens(backend_ms):
    msname = backend_ms("dense")
    partition_cache.clear_partition_memo()
    path = os.path.abspath(msname)
    results, errors = [], []

    def load():
        try:
            results.append(partition_cache.load_or_create_partitions(path, [], "read"))
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=load) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == [] and len(results) == 4
    assert PARTITIONS_MEMO.stats["computed"] == 1
    assert sorted(r.source for r in results) == ["fresh", "memo", "memo", "memo"]


def test_memo_bounds(backend_ms, monkeypatch):
    monkeypatch.setattr(PARTITIONS_MEMO, "max_entries", 2)
    partition_cache.clear_partition_memo()
    path = os.path.abspath(backend_ms("rich"))
    for scheme in ([], ["FIELD_ID"], ["SCAN_NUMBER"]):
        partition_cache.load_or_create_partitions(path, scheme, "read")
    assert len(PARTITIONS_MEMO) == 2
    assert partition_cache.memo_key(path, []) not in PARTITIONS_MEMO
    monkeypatch.setattr(PARTITIONS_MEMO, "max_bytes", 1)
    partition_cache.load_or_create_partitions(path, ["STATE_ID"], "read")
    assert len(PARTITIONS_MEMO) == 1  # (the most recent entry is kept)


# --- the tree memo -------------------------------------------------------------


@pytest.fixture
def builds(monkeypatch):
    """The MSv4s built by opens (_build_tree calls)."""
    built = []
    build_tree = backend_open._build_tree

    def spy(*args, **kwargs):
        built.append(args[2])
        return build_tree(*args, **kwargs)

    monkeypatch.setattr(backend_open, "_build_tree", spy)
    return built


def test_tree_memo(ms_copy, builds):
    """An open ("auto", "read") of an MS none of whose tables changed since
    an open with the same options and selected partitions that saw no change
    gets a copy of its tree (its creation_date too; the lazy arrays shared,
    the rest copied); a change of any table of the MS, other options or
    selections and the other modes build the MSv4s."""
    msname = ms_copy("rich")

    def open_tree(**options):
        options.setdefault("partition_cache", "auto")
        return xr.open_datatree(msname, engine=ENGINE, **options)

    def field_names(tree):
        return {
            str(name)
            for node in tree.subtree
            if "field_name" in node.dataset.variables
            for name in np.ravel(node.dataset["field_name"].values)
        }

    trees = [open_tree(), open_tree(chunks={})]
    # (python-casacore: the first open stores the partitions in the MS)
    kept = 2 if STORES_PARTITIONS else 1
    first = trees[kept - 1]
    assert len(builds) == kept and len(backend_open.TREE_MEMO) == 1
    again = open_tree(partition_cache="read", cache=False)
    assert len(builds) == kept + 1  # (another mode: another key)
    again = open_tree(cache=False)
    assert len(builds) == kept + 1
    xr.testing.assert_identical(again, first)
    name = sorted(first.children)[0]
    copied, stored = again[name], open_tree(cache=False)[name]
    # (xarray wraps the lazy arrays of every tree: CopyOnWriteArray, LazilyIndexedArray)
    assert copied.VISIBILITY.variable._data.array.array is (
        stored.VISIBILITY.variable._data.array.array
    )
    copied.attrs["changed"] = True
    copied["antenna_xds"].dataset["ANTENNA_POSITION"].values[...] += 1  # (in memory)
    assert not again.identical(first)
    xr.testing.assert_identical(open_tree(), first)
    assert len(builds) == kept + 1
    open_tree(drop_variables=["UVW"])
    open_tree(partition_filter=_ddi(0))
    assert len(builds) == kept + 3
    open_tree(partition_filter=_ddi(0))  # (another callable, the same selection)
    assert len(builds) == kept + 3
    for mode in ("off", "rebuild"):
        open_tree(partition_cache=mode)
    assert len(builds) == kept + 5
    with tables.table(os.path.join(msname, "FIELD"), readonly=False, ack=False) as t:
        t.putcell("NAME", 0, "renamed")
    changed = open_tree()
    assert len(builds) == kept + 6
    assert "renamed_0" in field_names(changed) - field_names(first)  # (name_id)


def test_tree_memo_keeps_only_complete_trees(backend_ms, builds, failing_partitions):
    """Trees with partitions that failed to open are not kept."""
    msname = backend_ms("dense")
    failing_partitions.add(1)
    for _ in range(2):
        with pytest.warns(RuntimeWarning, match=r"Partition 1"):
            xr.open_datatree(msname, engine=ENGINE, partition_cache="read")
    assert len(builds) == 2 and len(backend_open.TREE_MEMO) == 0


def test_tree_memo_bounds(backend_ms, builds, monkeypatch):
    memo = backend_open.TREE_MEMO
    monkeypatch.setattr(memo, "max_entries", 2)
    msname = backend_ms("rich")
    for scheme in ([], ["FIELD_ID"], ["SCAN_NUMBER"]):
        xr.open_datatree(
            msname, engine=ENGINE, partition_cache="read", partition_scheme=scheme
        )
    assert len(memo) == 2
    memo.clear()
    monkeypatch.setattr(memo, "max_nodes", 1)
    tree = xr.open_datatree(msname, engine=ENGINE, partition_cache="read")
    assert len(tree.children) > 1 and len(memo) == 0
    assert copy.deepcopy(tree) is not tree


def test_tree_memo_reset_after_fork(backend_ms):
    """In a fork child, the tree memo is empty and has a lock of its own
    (reset_after_fork, called here in a thread while the test holds the old
    lock, as another thread of the parent may at the fork): neither the
    reset nor a use of the memo after it waits for the old lock."""
    tree = xr.open_datatree(backend_ms("dense"), engine=ENGINE)
    memo = backend_open._TreeMemo(
        backend_open.TREE_MEMO_MAX_ENTRIES, backend_open.TREE_MEMO_MAX_NODES
    )
    key, state = ("dense",), ("state",)
    memo.put(key, state, tree)
    assert len(memo) == 1
    found = []

    def child():
        memo.reset_after_fork()
        found.append(len(memo))
        found.append(memo.get(key, state))
        memo.put(key, state, tree)

    with memo._lock:
        thread = threading.Thread(target=child, daemon=True)
        thread.start()
        thread.join(5)
        assert not thread.is_alive()  # (else it waits for the old lock)
    assert found == [0, None] and len(memo) == 1
    xr.testing.assert_identical(memo.get(key, state), tree)


def test_tree_memo_copies_as_deepcopy(backend_ms, builds):
    """The copy of a kept tree is the one copy.deepcopy makes of the tree:
    the same nodes in the same order, the values that nodes share shared
    (not with the tree), the lazy arrays those of the tree."""
    msname = os.path.abspath(backend_ms("rich"))
    tree = backend_open.open_msv2_tree(msname, partition_cache="read")
    copied = backend_open.open_msv2_tree(msname, partition_cache="read")
    assert len(builds) == 1
    expected = copy.deepcopy(tree)
    assert [node.path for node in copied.subtree] == [
        node.path for node in expected.subtree
    ]
    xr.testing.assert_identical(copied, expected)

    def values(node_tree):
        return [
            var._data
            for node in node_tree.subtree
            for var in node.to_dataset(inherit=False).variables.values()
        ]

    def shared(found):
        return {
            (i, j)
            for i, a in enumerate(found)
            for j, b in enumerate(found)
            if i < j and isinstance(a, np.ndarray) and a is b
        }

    originals, copies = values(tree), values(copied)
    assert shared(copies) == shared(values(expected)) and shared(originals)
    for original, value in zip(originals, copies, strict=True):
        if isinstance(original, np.ndarray):
            assert not np.shares_memory(original, value)
        elif isinstance(original, xr.core.indexing.LazilyIndexedArray):
            assert value.array is original.array


def test_tree_memo_copies_the_attrs_of_indexes(backend_ms, builds):
    """The attributes of the index coordinates of a kept tree and of its
    copies are their own, nested values too (copy.deepcopy shares those):
    changing them in place in one tree changes no other."""
    msname = os.path.abspath(backend_ms("rich"))

    def open_tree():
        return backend_open.open_msv2_tree(msname, partition_cache="read")

    def index_attrs(tree):
        return {
            (node.path, name): node.to_dataset(inherit=False).variables[name].attrs
            for node in tree.subtree
            for name in node.to_dataset(inherit=False).xindexes
        }

    def change(tree):
        for attrs in index_attrs(tree).values():
            for value in attrs.values():
                if isinstance(value, dict):  # (such as integration_time)
                    value["changed"] = True

    first = open_tree()
    expected = copy.deepcopy(index_attrs(first))
    second = open_tree()
    change(first)
    assert index_attrs(first) != expected
    assert index_attrs(second) == expected
    assert index_attrs(open_tree()) == expected
    change(second)
    assert index_attrs(open_tree()) == expected
    assert len(builds) == 1


# --- memory_cache ---------------------------------------------------------------


@pytest.fixture
def loads(monkeypatch):
    """The reads of the lazy MAIN arrays (_read_selection calls), by column."""
    counts = collections.Counter()
    read_selection = backend_arrays.MSv2MainColumnArray._read_selection

    def spy(self, selections):
        counts[self.col] += 1
        return read_selection(self, selections)

    monkeypatch.setattr(backend_arrays.MSv2MainColumnArray, "_read_selection", spy)
    return counts


@pytest.mark.parametrize("memory_cache", [False, True])
def test_memory_cache(backend_ms, loads, memory_cache):
    """With memory_cache=True, a lazy variable loaded whole keeps its values
    for the later computations of the tree (copies of the variable), and
    its selections, as with xarray-ms; by default each loads it from the MS
    again. The values are the same; selections of a variable not loaded
    whole and Dask chunks are read every time."""
    msname = backend_ms("dense")
    main = ["VISIBILITY", "FLAG", "WEIGHT", "UVW"]

    def open_tree(memory_cache=memory_cache, **options):
        return xr.open_datatree(
            msname,
            engine=ENGINE,
            partition_cache="read",
            memory_cache=memory_cache,
            **options,
        )

    reference = open_tree(memory_cache=False)
    name = sorted(reference.children)[0]
    expected = reference[name].to_dataset()[main].compute()
    tree = open_tree()
    loads.clear()
    for computation in range(3):
        loaded = tree[name].to_dataset()[main].compute()  # (copies the variables)
        xr.testing.assert_identical(loaded, expected)
        assert len(loads) == len(main)
        assert set(loads.values()) == {1 if memory_cache else computation + 1}
    selected = expected.VISIBILITY.isel(time=slice(0, 2))
    loads.clear()
    for _ in range(2):
        xr.testing.assert_identical(
            tree[name].to_dataset().VISIBILITY.isel(time=slice(0, 2)).compute(),
            selected,
        )
    assert sum(loads.values()) == (0 if memory_cache else 2)
    # (another open, a copy of the tree in the tree memo: values of its own;
    # selections of a variable not loaded whole are read every time)
    other = open_tree()
    loads.clear()
    for _ in range(2):
        other[name].to_dataset().VISIBILITY.isel(time=slice(0, 2)).compute()
    assert list(loads.values()) == [2]
    loads.clear()
    other[name].to_dataset()[main].compute()
    assert len(loads) == len(main) and set(loads.values()) == {1}
    # (Dask chunks are read by every computation)
    loads.clear()
    chunked = open_tree(chunks={})[name].to_dataset()
    for _ in range(2):
        chunked.VISIBILITY.compute()
    assert list(loads.values()) == [2 * chunked.VISIBILITY.data.npartitions]


def test_memory_cache_must_be_a_bool(backend_ms):
    with pytest.raises(TypeError, match="memory_cache must be a bool"):
        xr.open_datatree(backend_ms("dense"), engine=ENGINE, memory_cache="yes")


def _exit_code(pid):
    """The exit code of a fork child (killed if it runs for 60 s: deadlocked)."""
    deadline = time.monotonic() + 60
    while not (done := os.waitpid(pid, os.WNOHANG))[0]:
        if time.monotonic() > deadline:  # (deadlocked: killed)
            os.kill(pid, 9)
            done = os.waitpid(pid, 0)
            break
        time.sleep(0.05)
    return os.waitstatus_to_exitcode(done[1])


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded")
def test_memo_is_reset_in_a_fork_child(backend_ms):
    partition_cache.clear_partition_memo()
    partition_cache.load_or_create_partitions(
        os.path.abspath(backend_ms("dense")), [], "read"
    )
    assert len(PARTITIONS_MEMO) == 1
    with PARTITIONS_MEMO._lock:
        pid = os.fork()
        if pid == 0:  # child
            ok = len(PARTITIONS_MEMO) == 0 and PARTITIONS_MEMO._lock.acquire(timeout=5)
            os._exit(0 if ok else 1)
    assert _exit_code(pid) == 0
    assert len(PARTITIONS_MEMO) == 1


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded")
def test_tree_memo_is_reset_in_a_fork_child(backend_ms):
    memo = backend_open.TREE_MEMO
    backend_open.open_msv2_tree(
        os.path.abspath(backend_ms("dense")), partition_cache="read"
    )
    assert len(memo) == 1
    with memo._lock:
        pid = os.fork()
        if pid == 0:  # child
            ok = len(memo) == 0 and memo._lock.acquire(timeout=5)
            os._exit(0 if ok else 1)
    assert _exit_code(pid) == 0
    assert len(memo) == 1
