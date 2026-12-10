"""
python-casacore ``tables``-compatible module implemented on top of arcae.

This module emulates the subset of the python-casacore ``casacore.tables``
API that XRADIO uses, backed by `arcae <https://github.com/ska-sa/arcae>`_
(Arrow-based casacore table bindings with self-contained wheels for Linux
and macOS).

arcae exposes a deliberately small surface (indexed ``getcol``/``putcol``,
``tabledesc``/``getcoldesc``/``getdminfo``, ``addrows``/``addcols`` and TaQL
via ``Table.from_taql``).  Everything else python-casacore offers is emulated
here, using two building blocks:

* **Table keywords** are read from ``tabledesc()["_keywords_"]`` (arcae
  serializes the full table descriptor, keywords included, through
  casacore's own ``JsonOut`` at full float precision).
* **TaQL statements** cover what the shim does not do through arcae's API:
  whole-cell writes to tiled columns (``putcol``/``putcell``), copying
  tables (``GIVING ... AS PLAIN``) and dropping columns.  Statements always
  operate on the already-open handle (``$1`` plus arcae's ``tables=[...]``
  argument) so no second lock is taken.  Cell slices, including those of
  ``TiledCellStMan`` columns, are read and written natively through arcae's
  single-row ``getcol``/``putcol`` indexing.
* **Keyword writes** go through casacore's JSON parser: the keyword value is
  attached as a column keyword of a temporary column (``addcols`` accepts
  keywords in the column descriptor), promoted to a table keyword with
  ``ALTER TABLE ... COPY KEYWORD`` and the temporary column dropped.  This
  supports arbitrary field names (e.g. the ``*0`` fields of per-plane beam
  records) which TaQL record literals cannot express.

casacore errors (``pyarrow.ArrowInvalid`` in arcae) of TaQL statements and of
opening or creating tables are raised as ``RuntimeError``, as python-casacore
raises them.
"""

import copy
import os
import re
import sys

import arcae
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from arcae.lib import arrow_tables as _at

# ---------------------------------------------------------------------------
# type maps
# ---------------------------------------------------------------------------

# casacore column valueType -> numpy dtype
_VALUETYPE_TO_DTYPE = {
    "boolean": np.dtype(bool),
    "bool": np.dtype(bool),
    "uchar": np.dtype(np.uint8),
    "short": np.dtype(np.int16),
    "ushort": np.dtype(np.uint16),
    "int": np.dtype(np.int32),
    "integer": np.dtype(np.int32),
    "uint": np.dtype(np.uint32),
    "int64": np.dtype(np.int64),
    "float": np.dtype(np.float32),
    "double": np.dtype(np.float64),
    "complex": np.dtype(np.complex64),
    "dcomplex": np.dtype(np.complex128),
}

# numpy dtype kind/itemsize -> casacore column valueType (for column creation)
_DTYPE_TO_VALUETYPE = {
    np.dtype(bool): "boolean",
    np.dtype(np.uint8): "uchar",
    np.dtype(np.int16): "short",
    np.dtype(np.uint16): "ushort",
    np.dtype(np.int32): "int",
    np.dtype(np.uint32): "uint",
    np.dtype(np.int64): "int64",
    np.dtype(np.float32): "float",
    np.dtype(np.float64): "double",
    np.dtype(np.complex64): "complex",
    np.dtype(np.complex128): "dcomplex",
}


def _default_value_type(value) -> str:
    """casacore valueType of a column's default value (strings: "string")."""
    dtype = np.asarray(value).dtype
    return "string" if dtype.kind in "US" else _DTYPE_TO_VALUETYPE.get(dtype, "double")


def _json_safe(value):
    """Convert a python/numpy value into a JSON-serializable equivalent that
    casacore's JsonParser converts back to a sensible Record field."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _quote_path(path):
    """Quote a filesystem path for use as a TaQL table name."""
    if '"' in path or "\n" in path:
        raise ValueError(f"Unsupported character in table path: {path!r}")
    return f'"{path}"'


def _resolve_subtable_path(tablename):
    """Resolve python-casacore's ``maintable::SUBTABLE`` path syntax."""
    if "::" in tablename:
        main, _, sub = tablename.partition("::")
        return os.path.join(main, sub)
    return tablename


def _normalize_lockoptions(lockoptions):
    if lockoptions in (None, "default"):
        return "auto"
    return lockoptions


def _lock_option(lockoptions):
    """The locking option of ``lockoptions`` (a name, or a dict with "option")."""
    lockoptions = _normalize_lockoptions(lockoptions)
    return lockoptions.get("option") if isinstance(lockoptions, dict) else lockoptions


def _cell_index(blc, trc, inc=None):
    """The arcae index of the slice blc..trc of cells (C-order, inclusive trc,
    steps ``inc``). As in python-casacore, a negative blc is the start of its
    axis, and a negative trc with a blc of 0 or less the whole axis."""
    blc, trc = np.atleast_1d(blc).tolist(), np.atleast_1d(trc).tolist()
    inc = [1] * len(blc) if inc is None or len(inc) == 0 else list(inc)
    index = []
    for b, t, s in zip(blc, trc, inc, strict=True):
        if t >= 0:
            index.append(slice(max(int(b), 0), int(t) + 1, int(s)))
        elif b <= 0 and s == 1:
            index.append(slice(None))
        else:  # (arcae needs the end of the axis)
            raise NotImplementedError("a negative trc needs blc <= 0 and inc 1")
    return tuple(index)


# ---------------------------------------------------------------------------
# the table class
# ---------------------------------------------------------------------------

_KEYWORD_HELPER_COLUMN = "_XRADIO_KEYWORD_HELPER_"

# arcae's error for defined cells whose shape has a zero dimension
_ZERO_SIZE_ERROR = "list_size needs to be a strict positive integer"

# The entries of a table description (tabledesc) that are not columns
_TABLEDESC_ENTRIES = frozenset(
    {"_define_hypercolumn_", "_keywords_", "_private_keywords_"}
)

# The bytes that the first value of every cell of a read into an array
# (_getcol_into) is set to (its first 8 bytes, of a larger value): arcae
# leaves them in the cells it skips (the undefined ones). casacore writes 0
# or 1 for a boolean; the cells of other types that hold them are read again.
_UNREAD = 0xA5

# Ascending indices, read-only: the index arrays of the cell slices of a read
# into an array are views of them (_getcol_into). arcae copies the indices
# of a slice into a vector without the GIL, a hand-off of the GIL under
# threads for every axis of every read; an int64 array it takes as it is.
_INDICES = np.arange(2**16, dtype=np.int64)
_INDICES.flags.writeable = False

# Locking options of a read-only table that never synchronizes with the
# table's writers: user locking without read locks (the shim never locks) and
# no locking. Its number of rows stays that of its open.
_UNSYNCED_LOCK_OPTIONS = ("usernoread", "nolock")


class table:
    """python-casacore-compatible ``table`` on top of an arcae Table.

    Parameters
    ----------
    tablename : str or path-like, optional
        Path to the CASA table.
    tabledesc : dict, optional
        Table descriptor for creating a new table.
    nrow : int, default 0
        Initial number of rows when creating a table.
    readonly : bool, default True
        Whether to open the table in read-only mode.
    lockoptions : str, default "default"
        Locking options ("default", "auto", "user", "userwait", "permanent",
        "permanentwait", "nolock").
    ack : bool, default False
        Whether to acknowledge table opening (compatibility flag).
    dminfo : dict, optional
        Data manager info when creating a table.
    ninstances : int, default 1
        Number of independent C++ table instances in the arcae
        ``IsolatedTableProxy`` pool. Setting ``ninstances > 1`` enables
        concurrent multi-threaded reads (e.g., via ``ThreadPoolExecutor``)
        without lock contention. Only supported when ``readonly=True``.
    cache_size : int, optional
        Bound (MiB) of the tile cache of every instance and storage manager
        (arcae's ``cache_size``; None: arcae's default, 128 MiB; 0: unbounded).
    """

    def __init__(
        self,
        tablename=None,
        tabledesc=None,
        nrow=0,
        readonly=True,
        lockoptions="default",
        ack=False,
        dminfo=None,
        _arcae_table=None,
        _name=None,
        ninstances=1,
        cache_size=None,
    ):
        self._closed = False
        # column descriptions of a read-only table (they cannot change)
        self._coldescs = None
        # whether _coldescs holds every column of the table description
        self._all_coldescs = False
        # number of rows, table description, column names and data manager
        # info of an unsynchronized read-only table (or a read-only selection:
        # its rows are fixed), once read
        self._nrows = None
        self._desc = None
        self._colnames = None
        self._dminfo = None
        self._unsynced = False
        if _arcae_table is not None:
            self._t = _arcae_table
            self._name = _name or ""
            if not self._t.iswritable():  # e.g. a selection of a read-only table
                self._coldescs = {}
                self._unsynced = True
            return
        tablename = _resolve_subtable_path(os.path.expanduser(str(tablename)))
        self._name = tablename
        if tabledesc is not None:
            if ninstances > 1:
                raise ValueError("Table creation requires ninstances=1")
            self._t = _create_table(tablename, tabledesc, nrow, dminfo)
        else:
            try:
                self._t = _at.Table.from_filename(
                    tablename,
                    ninstances=ninstances,
                    readonly=readonly,
                    lockoptions=_normalize_lockoptions(lockoptions),
                    cache_size=cache_size,
                )
            except Exception as exc:
                # python-casacore raises RuntimeError for unopenable tables
                raise RuntimeError(str(exc)) from exc
            if readonly:
                self._coldescs = {}
                self._unsynced = _lock_option(lockoptions) in _UNSYNCED_LOCK_OPTIONS

    # -- lifecycle ----------------------------------------------------------

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):
        if not self._closed:
            self._closed = True
            self._t.close()

    # python-casacore alias
    done = close

    def flush(self, recursive=False):
        pass

    def unlock(self):
        pass

    def lock(self, write=True, nattempts=0):
        pass

    def name(self):
        try:
            return self._t.name()
        except Exception:
            return self._name

    def iswritable(self):
        # (an open read-only table stays read-only: the shim never reopens one)
        if self._coldescs is not None and not self._closed:
            return False
        return bool(self._t.iswritable())

    # -- taql helpers -------------------------------------------------------

    def _taql(self, command):
        """Run a TaQL command with ``$1`` bound to this table."""
        return _from_taql(command, [self._t])

    def taql(self, command, locals=None, globals=None):
        return taql(command, _depth=2)

    # -- structure ----------------------------------------------------------

    def nrows(self):
        # (asked once of an open unsynchronized read-only table: every arcae
        # call waits for a free instance of its pool, behind the reads under way)
        if self._nrows is not None and not self._closed:
            return self._nrows
        nrows = self._t.nrow()
        if self._unsynced:
            self._nrows = nrows
        return nrows

    def ncols(self):
        return self._t.ncolumns()

    def colnames(self):
        if self._unsynced and not self._closed:
            if self._colnames is None:
                self._colnames = self._t.columns()
            return list(self._colnames)
        return self._t.columns()

    def getcoldesc(self, columnname):
        if self._coldescs is None:
            return self._t.getcoldesc(columnname)
        return copy.deepcopy(self._coldesc(columnname))

    def _coldesc(self, columnname):
        """The column description, not to be modified (remembered if read-only)."""
        if self._coldescs is None:
            return self._t.getcoldesc(columnname)
        if columnname not in self._coldescs and not self._all_coldescs:
            # (every column's description with one arcae call)
            self._table_desc()
        if columnname not in self._coldescs:
            self._coldescs[columnname] = self._t.getcoldesc(columnname)
        return self._coldescs[columnname]

    def _table_desc(self):
        """The table description, not to be modified (remembered if the table
        is unsynchronized and read-only). Its column entries are those of
        getcoldesc: they fill the column descriptions of a read-only table."""
        if self._desc is not None and not self._closed:
            return self._desc
        desc = self._t.tabledesc()
        if self._coldescs is not None and not self._all_coldescs:
            for name, coldesc in desc.items():
                if name not in _TABLEDESC_ENTRIES and name not in self._coldescs:
                    self._coldescs[name] = coldesc
            self._all_coldescs = True
        if self._unsynced:
            self._desc = desc
        return desc

    def getdesc(self, actual=True):
        if self._unsynced and not self._closed:
            return copy.deepcopy(self._table_desc())
        return self._t.tabledesc()

    def getdminfo(self, columnname=None):
        if self._unsynced and not self._closed:
            if self._dminfo is None:
                self._dminfo = self._t.getdminfo()
            dminfo = copy.deepcopy(self._dminfo)
        else:
            dminfo = self._t.getdminfo()
        if columnname is None:
            return dminfo
        for group in dminfo.values():
            if columnname in group.get("COLUMNS", []):
                return group
        raise RuntimeError(f"Column {columnname} not found in dminfo")

    def coldatatype(self, columnname):
        return self._coldesc(columnname)["valueType"]

    def _col_dtype(self, columnname):
        return _VALUETYPE_TO_DTYPE.get(self.coldatatype(columnname))

    def isscalarcol(self, columnname):
        desc = self._coldesc(columnname)
        return "ndim" not in desc and "shape" not in desc

    def isvarcol(self, columnname):
        desc = self._coldesc(columnname)
        return "ndim" in desc and "shape" not in desc

    def getcolshapestring(self, columnname, startrow=0, nrow=-1, rowincr=1):
        if self.isscalarcol(columnname):
            raise RuntimeError(
                f"Column {columnname} is a scalar column and has no shape"
            )
        nrows = self.nrows()
        if nrow < 0:
            nrow = nrows - startrow
        try:
            arrow_shapes = self._t.row_shapes(
                columnname, index=(slice(startrow, startrow + nrow),)
            )
        except pa.ArrowInvalid:
            arrow_shapes = None
        if (
            arrow_shapes is not None
            and len(arrow_shapes) > 0
            and arrow_shapes.null_count == 0
            and pa.types.is_fixed_size_list(arrow_shapes.type)
            and arrow_shapes.type.list_size > 0
        ):
            # every cell defined, of one number of dimensions: format the shape
            # of each run of cells of one shape once
            dims = arrow_shapes.flatten().to_numpy()
            dims = dims.reshape(len(arrow_shapes), arrow_shapes.type.list_size)
            starts = (np.flatnonzero((dims[1:] != dims[:-1]).any(axis=1)) + 1).tolist()
            strings = []
            for start, stop in zip([0, *starts], [*starts, len(dims)], strict=True):
                shape = ", ".join(map(str, dims[start].tolist()))
                strings += ["[" + shape + "]"] * (stop - start)
            return strings
        shapes = self._cell_shapes(columnname, startrow, nrow)
        for rownr, shape in enumerate(shapes, start=startrow):
            if shape is None:
                # like python-casacore
                raise RuntimeError(
                    f"Invalid operation: no array in row {rownr} in column "
                    f"{columnname} of table {self.name()}"
                )
        # arcae row_shapes are already C-order, like python-casacore's strings
        return [
            "[" + ", ".join(str(s) for s in shape) + "]" if shape else "[]"
            for shape in shapes
        ]

    def _cell_shapes(self, columnname, startrow, nrow):
        """The cell shapes of ``nrow`` rows from ``startrow`` (None: undefined)."""
        try:
            return self._t.row_shapes(
                columnname, index=(slice(startrow, startrow + nrow),)
            ).to_pylist()
        except pa.ArrowInvalid:
            # arcae cannot tell the number of dimensions of cells of a column
            # without a fixed one when no cell of the rows is defined (or they
            # differ): split the rows down to single, undefined, cells
            if nrow <= 1:
                return [None] * nrow
            half = nrow // 2
            return self._cell_shapes(columnname, startrow, half) + self._cell_shapes(
                columnname, startrow + half, nrow - half
            )

    def iscelldefined(self, columnname, rownr):
        desc = self._coldesc(columnname)
        if "ndim" not in desc and "shape" not in desc:
            return True  # scalar cells are always defined
        return self._cell_shapes(columnname, int(rownr), 1)[0] is not None

    # -- keywords -----------------------------------------------------------

    def _keywords(self):
        if self._unsynced and not self._closed:
            return self._table_desc().get("_keywords_", {})
        return self._t.tabledesc().get("_keywords_", {})

    def getkeywords(self):
        return {k: _from_json_keyword(v) for k, v in self._keywords().items()}

    def keywordnames(self):
        return list(self._keywords().keys())

    fieldnames = keywordnames

    def getkeyword(self, keyword):
        keywords = self._keywords()
        if keyword not in keywords:
            raise RuntimeError(f"Table keyword {keyword} does not exist")
        return _from_json_keyword(keywords[keyword])

    def getcolkeywords(self, columnname):
        keywords = self.getcoldesc(columnname).get("keywords", {})
        return {k: _from_json_keyword(v) for k, v in keywords.items()}

    def putkeyword(self, keyword, value, makesubrecord=False):
        if isinstance(value, str) and value.startswith("Table: "):
            # A genuine table-reference keyword may already have been created
            # (e.g. by arcae's MS factory when the subtable was made). Do not
            # degrade it to a plain string.
            if keyword in self._keywords():
                return
        self._put_keywords({keyword: value})

    def putkeywords(self, keywords):
        self._put_keywords(dict(keywords))

    def putcolkeyword(self, columnname, keyword, value):
        self._put_keywords({keyword: value}, column=columnname)

    def _put_keywords(self, keywords, column=None):
        """Write keywords with ``ALTER TABLE ... SET KEYWORD`` literals.

        TaQL record literals support typed scalars/arrays (including 2-d and
        empty arrays) and arbitrarily nested records, but record field names
        must be valid identifiers. Sub-records with other field names (e.g.
        the ``*0`` fields of per-plane beam records) are written as empty
        placeholders first and then filled in through casacore's JSON parser
        (:meth:`_put_keyword_json`).
        """
        if not keywords:
            return
        target_prefix = f"{column}::" if column else ""
        deferred = []
        assignments = []
        for name, value in keywords.items():
            literal = _taql_keyword_literal(value, deferred, (name,))
            assignments.append(f"{target_prefix}{name} = {literal}")
        self._taql("ALTER TABLE $1 SET KEYWORD " + ", ".join(assignments)).close()
        for path, value in deferred:
            self._put_keyword_json(target_prefix + ".".join(path), value)

    def _put_keyword_json(self, keyword_path, value):
        """Write one keyword through casacore's JSON parser.

        The value is attached as a column keyword of a temporary column
        (arcae ``addcols`` accepts keywords in the column descriptor, parsed
        by casacore's JsonParser, which supports arbitrary record field
        names but neither multi-dimensional nor empty arrays), then promoted
        with ``ALTER TABLE ... COPY KEYWORD`` and the temporary column is
        dropped.
        """
        self._t.addcols(
            {
                _KEYWORD_HELPER_COLUMN: {
                    "valueType": "boolean",
                    "option": 0,
                    "maxlen": 0,
                    "comment": "",
                    "keywords": {"kw": _json_safe(value)},
                }
            },
            None,
        )
        try:
            self._taql(
                f"ALTER TABLE $1 COPY KEYWORD "
                f"{keyword_path} = {_KEYWORD_HELPER_COLUMN}::kw"
            ).close()
        finally:
            self._taql(f"ALTER TABLE $1 DROP COLUMN {_KEYWORD_HELPER_COLUMN}").close()

    def removekeyword(self, keyword):
        self._taql(f"ALTER TABLE $1 DELETE KEYWORD {keyword}").close()

    def removecolkeyword(self, columnname, keyword):
        self._taql(f"ALTER TABLE $1 DELETE KEYWORD {columnname}::{keyword}").close()

    # -- table info ---------------------------------------------------------

    def _info_path(self):
        return os.path.join(self.name(), "table.info")

    def info(self):
        # table.info layout: "Type = X\nSubType = Y\n\n<readme lines>"
        info = {"type": "", "subType": "", "readme": ""}
        try:
            with open(self._info_path()) as f:
                lines = f.read().split("\n")
        except OSError:
            return info
        if lines and lines[0].startswith("Type = "):
            info["type"] = lines[0][len("Type = ") :]
            lines = lines[1:]
        if lines and lines[0].startswith("SubType = "):
            info["subType"] = lines[0][len("SubType = ") :]
            lines = lines[1:]
        if lines and lines[0] == "":
            lines = lines[1:]
        readme = "\n".join(lines).rstrip("\n")
        info["readme"] = readme + "\n" if readme else ""
        return info

    def putinfo(self, info):
        current = self.info()
        current.update(info)
        readme = current.get("readme", "")
        if readme and not readme.endswith("\n"):
            readme += "\n"
        with open(self._info_path(), "w") as f:
            f.write(f"Type = {current.get('type', '')}\n")
            f.write(f"SubType = {current.get('subType', '')}\n")
            f.write("\n")
            f.write(readme)

    # -- reading ------------------------------------------------------------

    def _row_index(self, startrow, nrow):
        if startrow == 0 and (nrow is None or nrow < 0):
            return None
        stop = self.nrows() if (nrow is None or nrow < 0) else startrow + nrow
        return (slice(int(startrow), int(stop)),)

    def _convert_read(self, data, columnname):
        dtype = self._col_dtype(columnname)
        if dtype is not None and data.dtype != dtype:
            if dtype == np.dtype(bool):
                # (arcae's uint8 of C++ bools: 0 or 1, no copy needed)
                data = data.view(bool) if data.dtype == np.uint8 else data.astype(bool)
            elif np.can_cast(data.dtype, dtype, casting="same_kind"):
                data = data.astype(dtype)
        elif data.dtype == object:
            # string columns come back as object arrays of str
            data = data.astype(str)
        return data

    def _tiled_cell_rows(self, columnname, index):
        """The rows ``index`` selects when it selects several rows of a
        TiledCellStMan column, else None. arcae cannot read more than one row
        of such a column in one call (casacore "TiledStMan: calcCacheSize:
        invalid arguments"); each row is a hypercube of its own and reads fine."""
        selection = index[0] if index else slice(None)
        if not isinstance(selection, slice) and np.size(selection) <= 1:
            return None  # one cell (getcell, getcellslice)
        if self._coldesc(columnname).get("dataManagerType") != "TiledCellStMan":
            return None
        if isinstance(selection, slice):
            rows = range(*selection.indices(self.nrows()))
        else:
            rows = [int(r) for r in np.ravel(selection)]
        return rows if len(rows) > 1 else None

    def _getcol(self, columnname, index):
        try:
            rows = self._tiled_cell_rows(columnname, index)
            if rows is not None:
                cells = tuple(index[1:]) if index else ()
                return np.concatenate(
                    [self._t.getcol(columnname, index=([r],) + cells) for r in rows]
                )
            data = self._getcol_into(columnname, index)
            if data is None:
                data = self._t.getcol(columnname, index=index)
            return data
        except pa.ArrowInvalid as exc:
            # python-casacore raises RuntimeError, e.g. for an undefined cell
            raise RuntimeError(str(exc)) from exc

    def _getcol_into(self, columnname, index):
        """
        The cells ``index`` (rows, then a slice of every axis of the cells,
        with its start and stop) read into a new array of the column's dtype,
        as ``_getcol`` reads them: arcae does not convert them from arrow
        then (for which it reads the column description again, waiting for a
        free instance). The slices are read as index arrays (views of
        _INDICES, if they end within it). arcae skips undefined cells there:
        None if a cell still starts with _UNREAD, or arcae raises an
        ArrowException (``_getcol`` then reads the cells again, and raises as
        it would have). None if the cells cannot be read so.
        """
        dtype = self._col_dtype(columnname)
        rows, cells = (index[0], index[1:]) if index else (None, ())
        if (
            dtype is None
            or not cells
            or len(cells) != self._coldesc(columnname).get("ndim")
            or not all(
                isinstance(c, slice)
                and None not in (c.start, c.stop)
                and c.step in (None, 1)
                for c in cells
            )
        ):
            return None
        if isinstance(rows, slice):
            if None in (rows.start, rows.stop) or rows.step not in (None, 1):
                return None
            nrows = rows.stop - rows.start
        elif np.ndim(rows) == 1:
            nrows = len(rows)
        else:
            return None
        shape = [nrows] + [c.stop - c.start for c in cells]
        if min(shape) <= 0:
            return None
        cells = tuple(
            _INDICES[c.start : c.stop] if c.stop <= _INDICES.size else c for c in cells
        )
        data = np.empty(shape, dtype=dtype)
        # (the first value of every cell, or its first 8 bytes, as one unsigned
        # integer: three numpy calls, each releasing the GIL for over 500 cells)
        size = min(dtype.itemsize, 8)
        first = data.reshape(nrows, -1).view(np.uint8)[:, :size].view(f"u{size}")
        unread = int.from_bytes(bytes([_UNREAD]) * size, "little")
        first[...] = unread
        try:
            self._t.getcol(columnname, index=(rows,) + cells, result=data)
        except pa.ArrowException:
            return None
        return None if (first == unread).any() else data

    def _empty_cells(self, columnname, startrow, nrow):
        """The ``nrow`` cells from ``startrow`` if all are defined with one
        shape with a zero dimension (arcae cannot read them), else None."""
        if self.isscalarcol(columnname):
            return None
        shapes = self._cell_shapes(columnname, startrow, nrow)
        shape = shapes[0] if shapes else None
        if shape is None or 0 not in shape or any(s != shape for s in shapes):
            return None
        return np.empty([nrow] + shape, dtype=self._col_dtype(columnname) or str)

    def getcol(self, columnname, startrow=0, nrow=-1, rowincr=1):
        if rowincr != 1:
            raise NotImplementedError("rowincr != 1 is not supported")
        try:
            data = self._getcol(columnname, self._row_index(startrow, nrow))
        except RuntimeError as exc:
            if _ZERO_SIZE_ERROR not in str(exc):
                raise
            if nrow is None or nrow < 0:
                nrow = self.nrows() - startrow
            data = self._empty_cells(columnname, int(startrow), int(nrow))
            if data is None:
                raise
        return self._convert_read(data, columnname)

    def getcolrows(self, columnname, rownrs, blc=None, trc=None):
        """The cells of the ascending rows ``rownrs``, as getcol returns cells
        (or their slices blc..trc, as getcolslice), with one arcae read
        (python-casacore reads them through selectrows)."""
        index = (np.asarray(rownrs, dtype=np.int64),)
        if blc is not None:
            index += _cell_index(blc, trc)
        return self._convert_read(self._getcol(columnname, index), columnname)

    def getscalarcols(self, columnnames):
        """All rows of the scalar columns ``columnnames`` of numeric or bool
        values, with one arcae read: {column: values}, the values of getcol
        (read-only where they are views of arcae's buffers). A column that
        this read does not give so (of other values, with null cells or left
        out by arcae) is not in it: to be read with getcol. (python-casacore
        reads each column with a call of its own.)"""
        columns = [
            col
            for col in columnnames
            if self.isscalarcol(col)
            and (dtype := self._col_dtype(col)) is not None
            and dtype.kind in "biuf"
        ]
        if not columns:
            return {}
        try:
            arrow_table = self._t.to_arrow(columns=columns)
        except pa.ArrowInvalid as exc:
            raise RuntimeError(str(exc)) from exc
        values = {}
        for col in columns:
            if col in arrow_table.column_names:
                arrow = arrow_table.column(col)
                if not arrow.null_count:
                    values[col] = self._convert_read(arrow.to_numpy(), col)
        return values

    def getcolnp(self, columnname, nparray, startrow=0, nrow=-1, rowincr=1):
        data = self.getcol(columnname, startrow, nrow, rowincr)
        nparray[...] = data
        return nparray

    def getcell(self, columnname, rownr):
        if self.coldatatype(columnname) == "record":
            raise RuntimeError(f"Cannot read record-valued column {columnname}")
        try:
            data = self._getcol(columnname, ([int(rownr)],))
        except RuntimeError as exc:
            if _ZERO_SIZE_ERROR not in str(exc):
                raise
            data = self._empty_cells(columnname, int(rownr), 1)
            if data is None:
                raise
        data = self._convert_read(data, columnname)
        cell = data[0]
        if np.ndim(cell) == 0:
            return cell.item() if isinstance(cell, np.generic) else cell
        return cell

    def getcellslice(self, columnname, rownr, blc, trc, inc=[]):  # noqa: B006
        cell_index = _cell_index(blc, trc, inc)
        data = self._getcol(columnname, ([int(rownr)],) + cell_index)
        return self._convert_read(data.squeeze(axis=0), columnname)

    def getcolslice(self, columnname, blc, trc, inc=[], startrow=0, nrow=-1, rowincr=1):  # noqa: B006
        if rowincr != 1:
            raise NotImplementedError("rowincr != 1 is not supported")
        if inc not in ([], None) and any(int(i) != 1 for i in np.atleast_1d(inc)):
            raise NotImplementedError("inc != 1 is not supported")
        # (arcae indexes are C-order too: the cell slices follow the row index)
        dims = _cell_index(blc, trc)
        row_index = self._row_index(startrow, nrow)
        if row_index is None:
            row_index = (slice(0, self.nrows()),)
        data = self._getcol(columnname, row_index + dims)
        return self._convert_read(data, columnname)

    def col(self, columnname):
        return tablecolumn(self, columnname)

    def row(self, columnnames=[], exclude=False):  # noqa: B006
        return tablerow(self, columnnames, exclude)

    def rownumbers(self, table=None):
        result = self._taql("SELECT rowid() AS XRADIO_ROWID FROM $1")
        try:
            return result.getcol("XRADIO_ROWID")
        finally:
            result.close()

    def iter(self, columnnames, order="", sort=True):
        if isinstance(columnnames, list | tuple):
            if len(columnnames) != 1:
                raise NotImplementedError("iter over multiple columns")
            columnname = columnnames[0]
        else:
            columnname = columnnames
        values = self.getcol(columnname)
        if sort:
            base = f"SELECT FROM $1 ORDERBY {columnname}"
            values = np.sort(values, kind="stable")
        else:
            base = "SELECT FROM $1"
        if len(values) == 0:
            return
        boundaries = np.nonzero(values[1:] != values[:-1])[0] + 1
        starts = np.concatenate(([0], boundaries))
        stops = np.concatenate((boundaries, [len(values)]))
        for start, stop in zip(starts, stops, strict=True):
            sub = self._taql(f"{base} LIMIT {start}:{stop}")
            yield table(_arcae_table=sub, _name=self._name)

    def query(
        self, query="", name="", sortlist="", columns="", limit=0, offset=0, style=None
    ):
        command = "SELECT"
        if columns:
            command += f" {columns}"
        command += " FROM $1"
        if query:
            command += f" WHERE {query}"
        if sortlist:
            command += f" ORDERBY {sortlist}"
        if limit > 0:
            command += f" LIMIT {limit}"
        if offset > 0:
            command += f" OFFSET {offset}"
        if name:
            command += f" GIVING {_quote_path(os.path.expanduser(name))}"
        return table(_arcae_table=self._taql(command), _name=name or self._name)

    # -- writing ------------------------------------------------------------

    def addrows(self, nrows=1):
        self._t.addrows(int(nrows))

    def addcols(self, desc, dminfo={}, addtoparent=True):  # noqa: B006
        if "name" in desc and "desc" in desc:  # one column (makecoldesc)
            desc = maketabdesc(desc)
        coldescs, deferred_keywords = _prepare_coldescs_for_json(
            _json_safe(_flatten_coldescs(desc))
        )
        self._t.addcols(coldescs, _prepare_dminfo_for_json(dminfo))
        _write_deferred_empty_keywords(self, deferred_keywords)

    def removerows(self, rownrs):
        rows = ", ".join(str(int(row)) for row in np.atleast_1d(rownrs))
        if rows:  # (TaQL rejects an empty IN list)
            self._taql(f"DELETE FROM $1 WHERE rowid() IN [{rows}]").close()

    def removecols(self, columnnames):
        if isinstance(columnnames, str):
            columnnames = [columnnames]
        cols = ", ".join(columnnames)
        self._taql(f"ALTER TABLE $1 DROP COLUMN {cols}").close()

    def _convert_write(self, columnname, value, expect_cell=False):
        """Coerce a python/numpy value to the column dtype, adding a leading
        row axis when ``expect_cell``."""
        dtype = self._col_dtype(columnname)
        data = np.asarray(value)
        if data.dtype.kind in ("U", "S", "O"):
            data = data.astype(object) if data.dtype.kind != "O" else data
        elif dtype is not None and data.dtype != dtype:
            data = data.astype(dtype)
        if expect_cell:
            data = data[np.newaxis, ...]
        return data

    def _is_tiled(self, columnname):
        return (
            self.getcoldesc(columnname).get("dataManagerType", "").startswith("Tiled")
        )

    def _reshapes(self, columnname, data, startrow):
        """Whether writing ``data`` (rows first) from ``startrow`` changes the
        shape of a defined cell of a variable-shaped column (arcae writes into
        the cell's shape; TaQL, like python-casacore, reshapes it)."""
        if not self.isvarcol(columnname):
            return False
        shapes = self._cell_shapes(columnname, startrow, data.shape[0])
        return any(s is not None and tuple(s) != data.shape[1:] for s in shapes)

    def _check_tiled_cell_shapes(self, columnname, data, startrow):
        """Raise python-casacore's error when writing ``data`` (rows first) from
        ``startrow`` would change the shape of a defined cell of a tiled column.
        casacore cannot reshape those cells (fixed shape, or TiledShapeStMan):
        a TaQL update would fail with a TaQL error and a cell-sliced write
        would fill part of the cell."""
        shapes = self._cell_shapes(columnname, startrow, data.shape[0])
        for offset, shape in enumerate(shapes):
            if shape is not None and tuple(shape) != data.shape[1:]:
                # casacore prints shapes in Fortran order
                raise RuntimeError(
                    f"ArrayColumn::put for row {startrow + offset} in column "
                    f"{columnname}: Table array conformance error "
                    f"(shape={list(data.shape[1:][::-1])}, "
                    f"expected {list(shape)[::-1]})"
                )

    def putcol(self, columnname, value, startrow=0, nrow=-1, rowincr=1):
        if rowincr != 1:
            raise NotImplementedError("rowincr != 1 is not supported")
        data = np.asarray(value)
        desc = self.getcoldesc(columnname)
        cell_ndim = int(desc.get("ndim", 0))
        if data.ndim == cell_ndim:
            # a single cell (or scalar) value: broadcast over the target rows
            nrows = self.nrows() - startrow if nrow < 0 else nrow
            data = np.broadcast_to(data, (nrows,) + data.shape)
        data = self._convert_write(columnname, data)
        if data.shape[0] == 0:
            return  # nothing to write (and arrow cannot type empty arrays)
        tiled = self._is_tiled(columnname)
        if tiled:
            self._check_tiled_cell_shapes(columnname, data, int(startrow))
        if tiled or self._reshapes(columnname, data, startrow):
            # whole-cell writes to tiled columns go through TaQL
            self._put_rows_via_taql(columnname, np.ascontiguousarray(data), startrow)
            return
        index = self._row_index(startrow, nrow)
        self._t.putcol(columnname, data, index=index)

    def putcell(self, columnname, rownr, value):
        data = self._convert_write(columnname, value, expect_cell=True)
        rownr = int(rownr)
        if self._is_tiled(columnname):
            # a cell of the value's shape (or an undefined one): write it in
            # place, without a TaQL helper table
            self._check_tiled_cell_shapes(columnname, data, rownr)
            cell_index = tuple(slice(0, int(s)) for s in data.shape[1:])
            self._t.putcol(columnname, data, index=([rownr],) + cell_index)
            return
        if self._reshapes(columnname, data, rownr):
            self._put_rows_via_taql(columnname, np.ascontiguousarray(data), rownr)
            return
        self._t.putcol(columnname, data, index=([rownr],))

    def putcellslice(self, columnname, rownr, value, blc, trc, inc=[]):  # noqa: B006
        inc_list = list(inc) if inc is not None and len(inc) > 0 else [1] * len(blc)
        cell_index = tuple(
            slice(int(b), int(t) + 1, int(s))
            for b, t, s in zip(blc, trc, inc_list, strict=True)
        )
        val = np.asarray(value)
        dtype = self._col_dtype(columnname)
        if dtype is not None and val.dtype != dtype:
            val = val.astype(dtype)
        self._t.putcol(columnname, val[None, ...], index=([int(rownr)],) + cell_index)

    def _put_rows_via_taql(self, columnname, data, startrow):
        """Write whole cells of ``data`` (rows first) starting at ``startrow``
        with a TaQL update — used for tiled columns."""
        self._update_from_helper(columnname, data, startrow)

    def _update_from_helper(
        self,
        columnname: str,
        data: np.ndarray,
        startrow: int | float,
    ) -> None:
        """UPDATE rows [startrow, startrow+len(data)) of ``columnname`` from a
        temporary helper table holding ``data``."""
        import shutil
        import tempfile

        data = np.asarray(data)
        nrows = data.shape[0]
        valuetype = _DTYPE_TO_VALUETYPE.get(data.dtype, "double")
        if data.dtype.kind in ("U", "S", "O"):
            raise NotImplementedError("TaQL-based writes of string cells")
        cell_shape_f = list(data.shape[1:][::-1])
        helper_dir = tempfile.mkdtemp(prefix="xradio_arcae_put_")
        helper_path = os.path.join(helper_dir, "helper.tbl")
        try:
            desc = {
                "XRADIO_PUT_VALUE": {
                    "valueType": valuetype,
                    "option": 0,
                    "maxlen": 0,
                    "comment": "",
                }
            }
            if data.ndim > 1:
                desc["XRADIO_PUT_VALUE"]["ndim"] = int(data.ndim - 1)
                desc["XRADIO_PUT_VALUE"]["shape"] = cell_shape_f
            helper = _create_table(helper_path, desc, nrow=nrows, dminfo=None)
            helper.putcol("XRADIO_PUT_VALUE", data)
            helper.close()
            startrow = int(startrow)
            # TaQL comma-join requires equal row counts; create a RefTable as a
            # write-through view of target rows to match the helper size.
            ref_path: str = os.path.join(helper_dir, "ref.tbl")
            self._taql(
                f"SELECT FROM $1 "
                f"LIMIT {startrow}:{startrow + nrows} "
                f"GIVING {_quote_path(ref_path)}"
            ).close()
            self._taql(
                f"UPDATE {_quote_path(ref_path)}, "
                f"{_quote_path(helper_path)} t2 "
                f"SET {columnname} = t2.XRADIO_PUT_VALUE"
            ).close()
        finally:
            shutil.rmtree(helper_dir, ignore_errors=True)

    def copy(
        self,
        newtablename,
        deep=False,
        valuecopy=False,
        dminfo={},  # noqa: B006
        endian="aipsrc",
    ):
        newtablename = os.path.expanduser(newtablename)
        self._taql(
            f"SELECT FROM $1 GIVING {_quote_path(newtablename)} AS PLAIN"
        ).close()
        return table(newtablename, readonly=False, ack=False)


class tablecolumn:
    """Minimal python-casacore ``tablecolumn`` emulation."""

    def __init__(self, tab, columnname):
        self._table = tab
        self._column = columnname

    def __getitem__(self, key):
        if isinstance(key, int):
            return self._table.getcell(self._column, key)
        raise NotImplementedError("tablecolumn only supports integer indexing")


class tablerow:
    """Minimal python-casacore ``tablerow`` emulation."""

    def __init__(self, tab, columnnames=[], exclude=False):  # noqa: B006
        self._table = tab
        if isinstance(columnnames, str):
            columnnames = [columnnames]
        allcols = tab.colnames()
        if columnnames:
            if exclude:
                cols = [c for c in allcols if c not in columnnames]
            else:
                cols = [c for c in allcols if c in columnnames]
        else:
            cols = list(allcols)
        # record-valued columns cannot be read
        self._columns = [c for c in cols if tab.coldatatype(c) != "record"]

    def __len__(self):
        return self._table.nrows()

    def _get_rows(self, start, stop):
        nrows = self._table.nrows()
        start, stop, _ = slice(start, stop).indices(nrows)
        rows = [{} for _ in range(max(stop - start, 0))]
        if not rows:
            return rows
        for col in self._columns:
            values = self._read_column(col, start, stop)
            for row, value in zip(rows, values, strict=True):
                row[col] = value
        return rows

    @staticmethod
    def _undefined_cell(dtype, desc=None):
        # python-casacore returns an empty array of the column's ndim for
        # undefined variable-shaped array cells in a table row, and a shaped
        # (zero-filled) array for undefined fixed-shape cells
        shape = (desc or {}).get("shape")
        if shape is not None and len(shape) > 0:
            shape = [int(s) for s in shape]
            if dtype is None:  # string column
                return np.full(shape, "", dtype=object)
            return np.zeros(shape, dtype=dtype)
        ndim = int((desc or {}).get("ndim", -1))
        if dtype is None:
            # python-casacore's empty string arrays: a list when 1-d, else
            # its dict representation
            if ndim == 1:
                return []
            return {"shape": [0] * max(ndim, 0), "array": []}
        return np.empty((0,) * max(ndim, 1), dtype=dtype)

    def _read_column(self, col, start, stop):
        desc = self._table.getcoldesc(col)
        dtype = _VALUETYPE_TO_DTYPE.get(desc.get("valueType"))
        try:
            arrow_table = self._table._t.to_arrow(
                index=(slice(start, stop),), columns=[col]
            )
        except Exception:
            # e.g. "Shape derivation of null is not supported" when only
            # some cells are defined: fall back to per-cell reads
            return self._read_column_per_cell(col, start, stop, dtype, desc)
        if col not in arrow_table.column_names:
            # arcae leaves out a column with an undefined cell in the rows
            return self._read_column_runs(col, start, stop, dtype, desc)
        arrow = arrow_table.column(col)
        if self._has_empty_lists(arrow):
            # arcae gives the cells of a shape with a zero dimension as empty
            # lists, without their shape or type
            return self._read_column_runs(col, start, stop, dtype, desc)
        is_scalar = "ndim" not in desc and "shape" not in desc
        is_complex = dtype is not None and dtype.kind == "c"
        values = []
        for item in arrow.to_pylist():
            if item is None:
                value = self._undefined_cell(dtype, desc)
            elif is_scalar:
                if is_complex:
                    value = complex(item[0], item[1])
                else:
                    value = bool(item) if dtype == np.dtype(bool) else item
            else:
                value = np.asarray(item)
                if is_complex:
                    # arrow encodes complex values as a trailing [real, imag]
                    # dimension
                    value = (value[..., 0] + 1j * value[..., 1]).astype(dtype)
                elif dtype is not None and value.dtype != dtype and value.size:
                    value = value.astype(dtype)
            values.append(value)
        return values

    @staticmethod
    def _has_empty_lists(arrow):
        if not pa.types.is_list(arrow.type):
            return False  # cells of one shape: fixed-size lists, never empty
        while pa.types.is_list(arrow.type) or pa.types.is_fixed_size_list(arrow.type):
            if pc.min(pc.list_value_length(arrow)).as_py() == 0:
                return True
            arrow = pc.list_flatten(arrow)
        return False

    @staticmethod
    def _empty_cell(dtype, shape):
        # python-casacore's defined cell of a shape with a zero dimension
        # (arcae cannot read it)
        if dtype is None:
            return [] if len(shape) == 1 else {"shape": list(shape), "array": []}
        return np.empty(shape, dtype=dtype)

    def _cell_without_values(self, dtype, desc, shape):
        if shape is None:
            return self._undefined_cell(dtype, desc)
        return self._empty_cell(dtype, shape)

    def _read_column_runs(self, col, start, stop, dtype, desc):
        """The runs of cells with values read as a whole, the others apart."""
        shapes = self._table._cell_shapes(col, start, stop - start)
        readable = np.array(
            [shape is not None and 0 not in shape for shape in shapes], dtype=bool
        )
        if readable.all():
            return self._read_column_per_cell(col, start, stop, dtype, desc)
        values = [
            None if ok else self._cell_without_values(dtype, desc, shape)
            for ok, shape in zip(readable, shapes, strict=True)
        ]
        edges = np.flatnonzero(np.diff(np.concatenate(([0], readable, [0]))))
        for run_start, run_stop in zip(edges[::2], edges[1::2], strict=True):
            values[run_start:run_stop] = self._read_column(
                col, start + int(run_start), start + int(run_stop)
            )
        return values

    def _read_column_per_cell(self, col, start, stop, dtype, desc=None):
        if self._table.isscalarcol(col):
            return [self._table.getcell(col, rownr) for rownr in range(start, stop)]
        shapes = self._table._cell_shapes(col, start, stop - start)
        return [
            (
                self._cell_without_values(dtype, desc, shape)
                if shape is None or 0 in shape
                else self._table.getcell(col, rownr)
            )
            for rownr, shape in enumerate(shapes, start=start)
        ]

    def __getitem__(self, key):
        if isinstance(key, int):
            nrows = self._table.nrows()
            if key < 0:
                key += nrows
            return self._get_rows(key, key + 1)[0]
        if isinstance(key, slice):
            return self._get_rows(key.start, key.stop)
        raise TypeError(f"Invalid tablerow index {key!r}")


# ---------------------------------------------------------------------------
# module-level functions
# ---------------------------------------------------------------------------

_DOLLAR_NAME = re.compile(r"\$([A-Za-z_][A-Za-z_0-9]*)")


def _from_taql(command, tables):
    """``Table.from_taql``, raising casacore's errors as ``RuntimeError``."""
    try:
        return _at.Table.from_taql(command, tables=tables)
    except pa.ArrowInvalid as exc:
        raise RuntimeError(str(exc)) from exc


def taql(command, style="Python", tables=[], globals={}, locals={}, _depth=1):  # noqa: B006
    """Execute a TaQL command.

    ``$name`` variables referring to open :class:`table` objects in the
    caller's namespace are substituted (like python-casacore does). arcae
    supports at most one table argument.
    """

    def _lookup(varname):
        if varname in locals:
            return locals[varname]
        if varname in globals:
            return globals[varname]
        # like python-casacore's getvariable(): walk the whole call stack
        frame = sys._getframe(_depth)
        while frame is not None:
            if varname in frame.f_locals:
                return frame.f_locals[varname]
            frame = frame.f_back
        return None

    bound = {}

    def _substitute(match):
        varname = match.group(1)
        value = _lookup(varname)
        if isinstance(value, table):
            if varname not in bound:
                if bound:
                    raise NotImplementedError(
                        "TaQL with more than one table variable is not "
                        "supported by the arcae backend"
                    )
                bound[varname] = value
            return "$1"
        # like python-casacore's substitute(): expand plain python values
        if isinstance(value, str):
            return _taql_string(value)
        if isinstance(value, bool | np.bool_ | int | float | complex | np.generic):
            return _taql_scalar_body(value)
        if isinstance(value, list | tuple | np.ndarray):
            arr = np.asarray(value)
            if arr.dtype != object:
                return _taql_array_body(arr)
        return match.group(0)

    command = _DOLLAR_NAME.sub(_substitute, command)
    arcae_tables = [t._t for t in bound.values()]
    result = _from_taql(command, arcae_tables or None)
    return table(_arcae_table=result)


def tableexists(tablename):
    tablename = _resolve_subtable_path(os.path.expanduser(str(tablename)))
    return os.path.isdir(tablename) and os.path.exists(
        os.path.join(tablename, "table.dat")
    )


def tableiswritable(tablename):
    return tableexists(tablename) and os.access(
        os.path.join(tablename, "table.dat"), os.W_OK
    )


# ---------------------------------------------------------------------------
# keyword serialization (python value -> TaQL literal)
# ---------------------------------------------------------------------------

_VALID_TAQL_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# words the TaQL lexer treats specially even in record-field position
_TAQL_RESERVED = {
    "and",
    "or",
    "xor",
    "not",
    "in",
    "like",
    "between",
    "exists",
    "t",
    "f",
    "all",
    "distinct",
    "select",
    "from",
    "where",
    "orderby",
    "limit",
    "offset",
    "giving",
    "update",
    "set",
    "insert",
    "delete",
    "count",
    "having",
    "groupby",
    "join",
    "on",
    "using",
    "as",
}


def _is_taql_fieldname(name):
    return bool(_VALID_TAQL_NAME.match(name)) and name.lower() not in _TAQL_RESERVED


def _taql_string(value):
    """Quote a string as a TaQL literal (concatenation of quoted segments —
    TaQL has no escape sequences inside strings)."""
    # NUL bytes (casacore fixed-length string padding) would terminate the
    # C string inside the TaQL parser
    value = value.replace("\x00", "")
    if value == "":
        return "''"
    segments = []
    for part in re.split(r"(')", value):
        if part == "'":
            segments.append('"\'"')
        elif part:
            segments.append(f"'{part}'")
    return "".join(segments)


_NDARRAY_TYPE_CODE = {
    "b": "B",
    "i": "I4",
    "u": "I4",
    "f": None,  # doubles are TaQL's native float type
    "c": "C8",
    "U": "S",
    "S": "S",
}


def _taql_array_body(arr):
    if arr.ndim == 0:
        return _taql_scalar_body(arr.item())
    return "[" + ",".join(_taql_array_body(sub) for sub in arr) + "]"


def _taql_scalar_body(value):
    if isinstance(value, bool | np.bool_):
        return "T" if value else "F"
    if isinstance(value, complex | np.complexfloating):
        value = complex(value)
        return f"{value.real!r}{value.imag:+}i"
    if isinstance(value, float | np.floating):
        text = repr(float(value))
        return text
    if isinstance(value, int | np.integer):
        return str(int(value))
    if isinstance(value, str):
        return _taql_string(value)
    raise TypeError(f"Cannot express {type(value)} as a TaQL literal")


def _taql_keyword_literal(value, deferred, path):
    """Serialize a keyword value into a TaQL literal.

    Dict subtrees with field names TaQL cannot express are emitted as an
    empty record placeholder and appended to ``deferred`` as
    ``(path, value)`` for a follow-up JSON-based write.
    """
    if isinstance(value, dict):
        if not value:
            return "[=]"
        if not all(_is_taql_fieldname(str(k)) for k in value):
            deferred.append((path, value))
            return "[=]"
        fields = ", ".join(
            f"{k}={_taql_keyword_literal(v, deferred, path + (str(k),))}"
            for k, v in value.items()
        )
        return f"[{fields}]"
    if isinstance(value, str):
        if "\n" in value or "\r" in value:
            deferred.append((path, value))
            return "''"
        return _taql_string(value)
    if isinstance(value, list | tuple | np.ndarray):
        arr = np.asarray(value)
        if arr.dtype == object or arr.dtype.kind == "V":
            raise TypeError(f"Cannot express keyword value {value!r} in TaQL")
        code = _NDARRAY_TYPE_CODE.get(arr.dtype.kind)
        if arr.dtype == np.dtype(np.float32):
            code = "R4"
        if arr.size == 0:
            return f"[] AS {code or 'R8'}"
        if arr.dtype.kind in ("U", "S") and any(
            "\n" in s or "\r" in s for s in arr.ravel().astype(str)
        ):
            deferred.append((path, value))
            return "[=]"
        body = _taql_array_body(arr)
        return f"{body} AS {code}" if code else body
    if isinstance(value, bool | np.bool_):
        return "T" if value else "F"
    if isinstance(value, int | np.integer):
        return f"{int(value)} AS I4"
    return _taql_scalar_body(value)


# ---------------------------------------------------------------------------
# keyword JSON -> python conversion
# ---------------------------------------------------------------------------


def _from_json_keyword(value):
    """Convert a JSON-decoded keyword value into python-casacore-like types:
    numeric lists become numpy arrays, records stay dicts, strings stay
    strings (including ``Table: ...`` subtable references). NUL padding that
    casacore fixed-length strings can carry is stripped."""
    if isinstance(value, dict):
        return {k: _from_json_keyword(v) for k, v in value.items()}
    if isinstance(value, list):
        arr = np.asarray(value)
        if arr.dtype.kind in ("i", "u", "f", "c", "b") and arr.dtype != object:
            return arr
        return [_from_json_keyword(v) for v in value]
    if isinstance(value, str):
        return value.replace("\x00", "")
    return value


# ---------------------------------------------------------------------------
# table creation
# ---------------------------------------------------------------------------


def _flatten_coldescs(tabledesc):
    """Strip non-column entries from a table descriptor."""
    return {
        name: desc
        for name, desc in tabledesc.items()
        if not name.startswith("_") and isinstance(desc, dict)
    }


def _strip_empty_arrays(value, deferred, path):
    """Remove empty arrays from a JSON-bound structure.

    casacore's JsonParser (used by arcae for table descriptors) cannot parse
    empty JSON arrays. Removed keyword entries are recorded in ``deferred``
    as ``(path, value)`` so they can be written back with TaQL afterwards.
    """
    if isinstance(value, dict):
        out = {}
        for key, sub in value.items():
            if isinstance(sub, list | tuple | np.ndarray) and len(sub) == 0:
                deferred.append((path + (str(key),), sub))
            else:
                out[key] = _strip_empty_arrays(sub, deferred, path + (str(key),))
        return out
    return value


def _prepare_coldescs_for_json(coldescs):
    """Make column descriptors safe for casacore's JSON parser.

    Returns the cleaned descriptors plus a list of ``(column, keyword_path,
    value)`` entries for empty-array column keywords that must be written
    back with TaQL after the columns exist.
    """
    cleaned = {}
    deferred_keywords = []
    for name, desc in coldescs.items():
        desc = dict(desc)
        if (
            isinstance(desc.get("shape"), list | tuple | np.ndarray)
            and len(desc["shape"]) == 0
        ):
            del desc["shape"]
        deferred = []
        desc["keywords"] = _strip_empty_arrays(desc.get("keywords", {}), deferred, ())
        cleaned[name] = desc
        for kw_path, value in deferred:
            deferred_keywords.append((name, ".".join(kw_path), value))
    return cleaned, deferred_keywords


def _prepare_dminfo_for_json(dminfo):
    """Data manager info for casacore's JSON parser, without its empty
    arrays (such as the empty ``DEFAULTTILESHAPE`` of ``getdminfo``)."""
    return _strip_empty_arrays(_json_safe(dminfo), [], ()) if dminfo else None


def _write_deferred_empty_keywords(tab, deferred_keywords):
    """Write empty-array keywords stripped by :func:`_prepare_coldescs_for_json`.

    The element type is not recoverable from an empty JSON array; string is
    the common case for such keywords in MS descriptors (e.g. ``CATEGORY``).
    """
    for column, kw_path, value in deferred_keywords:
        dtype = getattr(value, "dtype", None)
        code = "S"
        if dtype is not None and dtype.kind in ("i", "u"):
            code = "I4"
        elif dtype is not None and dtype.kind == "f":
            code = "R8"
        tab._taql(
            f"ALTER TABLE $1 SET KEYWORD {column}::{kw_path} = [] AS {code}"
        ).close()


def _create_table(tablename, tabledesc, nrow, dminfo):
    """Create a new table from a python-casacore style table descriptor.

    Like python-casacore, columns are bound to the data managers of
    ``dminfo``, or else of their descriptions. Table keywords are written
    afterwards.
    """
    if os.path.exists(tablename):
        raise RuntimeError(f"Table {tablename} already exists")
    coldescs, deferred_keywords = _prepare_coldescs_for_json(
        _json_safe(_flatten_coldescs(tabledesc))
    )
    try:
        created = _at.Table.from_descriptor(
            tablename,
            table_desc=coldescs,
            dminfo=_prepare_dminfo_for_json(dminfo),
            nrow=int(nrow),
        )
    except Exception as exc:
        # python-casacore raises RuntimeError for tables it cannot create
        raise RuntimeError(str(exc)) from exc
    wrapper = table(_arcae_table=created, _name=tablename)
    _write_deferred_empty_keywords(wrapper, deferred_keywords)
    keywords = tabledesc.get("_keywords_")
    if keywords:
        wrapper.putkeywords(keywords)
    return created


# ---------------------------------------------------------------------------
# MS creation utilities (python-casacore msutil/tableutil equivalents)
# ---------------------------------------------------------------------------


def required_ms_desc(tabletype="MAIN"):
    """MS descriptor with required columns (python-casacore compatible)."""
    return _at.ms_descriptor((tabletype or "MAIN").upper(), complete=False)


def complete_ms_desc(tabletype="MAIN"):
    """MS descriptor with the complete set of columns."""
    return _at.ms_descriptor((tabletype or "MAIN").upper(), complete=True)


def makescacoldesc(
    columnname,
    value,
    datamanagertype="",
    datamanagergroup="",
    options=0,
    maxlen=0,
    comment="",
    valuetype="",
    keywords={},  # noqa: B006
):
    """Create a description of a scalar column (python-casacore compatible)."""
    vtype = valuetype or _default_value_type(value)
    desc = {
        "valueType": vtype,
        "dataManagerType": datamanagertype,
        "dataManagerGroup": datamanagergroup,
        "option": options,
        "maxlen": maxlen,
        "comment": comment,
        "keywords": dict(keywords),
    }
    return {"name": columnname, "desc": desc}


def makearrcoldesc(
    columnname,
    value,
    ndim=0,
    shape=[],  # noqa: B006
    datamanagertype="",
    datamanagergroup="",
    options=0,
    maxlen=0,
    comment="",
    valuetype="",
    keywords={},  # noqa: B006
):
    """Create a description of an array column (python-casacore compatible)."""
    vtype = valuetype or _default_value_type(value)
    if shape is not None and len(shape) > 0 and ndim <= 0:
        ndim = len(shape)
    desc = {
        "valueType": vtype,
        "dataManagerType": datamanagertype,
        "dataManagerGroup": datamanagergroup,
        "ndim": int(ndim),
        "shape": [int(s) for s in (shape or [])],
        # like python-casacore: shapes in descriptors are C (numpy) order
        "_c_order": True,
        "option": options,
        "maxlen": maxlen,
        "comment": comment,
        "keywords": dict(keywords),
    }
    return {"name": columnname, "desc": desc}


def maketabdesc(descs=[]):  # noqa: B006
    """Combine column descriptions into a table description."""
    if isinstance(descs, dict):
        descs = [descs]
    return {d["name"]: dict(d["desc"]) for d in descs}


def makedminfo(tabledesc, group_spec=None):
    """Build a data manager info record from a table description.

    Columns sharing a ``dataManagerGroup`` are grouped under one data
    manager. ``group_spec`` optionally maps group names to a SPEC record
    (e.g. ``{"DataGroup": {"DEFAULTTILESHAPE": [4, 2, 16]}}``).
    """
    group_spec = group_spec or {}
    groups = {}
    for name, desc in _flatten_coldescs(tabledesc).items():
        dmtype = desc.get("dataManagerType") or "StandardStMan"
        dmgroup = desc.get("dataManagerGroup") or "StandardStMan"
        group = groups.setdefault(dmgroup, {"type": dmtype, "columns": []})
        if group["type"] != dmtype:
            raise ValueError(
                f"Mismatched dataManagerType '{dmtype}' for "
                f"dataManagerGroup '{dmgroup}' (was '{group['type']}')"
            )
        group["columns"].append(name)
    dminfo = {}
    for i, (dmgroup, group) in enumerate(groups.items()):
        dminfo[f"*{i + 1}"] = {
            "TYPE": group["type"],
            "NAME": dmgroup,
            "SEQNR": i,
            "COLUMNS": group["columns"],
            "SPEC": dict(group_spec.get(dmgroup, {})),
        }
    return dminfo


def _ms_from_descriptor(name, subtable, tabdesc, dminfo, result_name):
    deferred_keywords = []
    json_desc = None
    if tabdesc:
        json_desc, deferred_keywords = _prepare_coldescs_for_json(
            _json_safe(_flatten_coldescs(tabdesc))
        )
    arcae_table = _at.Table.ms_from_descriptor(
        name, subtable, json_desc, _prepare_dminfo_for_json(dminfo)
    )
    wrapper = table(_arcae_table=arcae_table, _name=result_name)
    _write_deferred_empty_keywords(wrapper, deferred_keywords)
    return wrapper


def default_ms(name, tabdesc=None, dminfo=None):
    """Create a default MeasurementSet (python-casacore compatible)."""
    name = os.path.expanduser(name)
    return _ms_from_descriptor(name, "MAIN", tabdesc, dminfo, name)


def default_ms_subtable(subtable, name=None, tabdesc=None, dminfo=None):
    """Create a default MS subtable and link it into its parent MS."""
    subtable = subtable.upper()
    if name:
        name = os.path.expanduser(str(name))
        # python-casacore passes the full subtable path; arcae expects the
        # parent MS path and appends the subtable name itself
        parent, leaf = os.path.split(name.rstrip("/"))
        if leaf.upper() == subtable and parent:
            if not os.path.isfile(os.path.join(parent, "table.dat")):
                # no MS to link it into: a table of its own, as python-casacore's
                desc = dict(required_ms_desc(subtable), **(tabdesc or {}))
                return table(
                    _arcae_table=_create_table(name, desc, 0, dminfo), _name=name
                )
            name = parent
    else:
        name = subtable.lower() + ".ms"
    return _ms_from_descriptor(
        name, subtable, tabdesc, dminfo, os.path.join(name, subtable)
    )


__all__ = [
    "table",
    "tablecolumn",
    "tablerow",
    "taql",
    "tableexists",
    "tableiswritable",
    "required_ms_desc",
    "complete_ms_desc",
    "makescacoldesc",
    "makearrcoldesc",
    "maketabdesc",
    "makedminfo",
    "default_ms",
    "default_ms_subtable",
]

# re-export for introspection convenience
arcae_version = getattr(arcae, "__version__", "unknown")
