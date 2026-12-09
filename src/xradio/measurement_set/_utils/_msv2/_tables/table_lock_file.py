"""
casacore's ``table.lock`` files, and the fingerprint of the tables of an MSv2
that its partitions are computed from (the staleness check of the partition
cache of the MSv2 xarray backend, ``partition_cache.py``).

After the lock request ids (its first 260 bytes), the ``table.lock`` file of a
casacore table holds the synchronization data of the table
(``casa/IO/LockFile.cc``, ``tables/Tables/TableSyncData.cc``): the number of
rows and columns, and a change counter of the table and of every data manager
(in the order of ``getdminfo``). Every process that writes the table updates
it when it flushes or releases a lock, in every lock mode. Reading it here
needs no table open, and gives

- the number of rows of a table on disk, also when this process holds the
  table open with an older number of rows (casacore shares one table object
  per path in a process, and a reader that takes no locks never re-reads
  it);
- the change counters of the data managers.

The stat of ``table.lock`` itself is never used: lock requests rewrite its
first bytes.
"""

import collections
import dataclasses
import functools
import os
import re
import struct
import threading
from collections.abc import Collection, Iterable, Mapping
from contextlib import ExitStack
from typing import Any

import numpy as np

from xradio._utils._casacore.tables import casatools_serialized
from xradio.measurement_set._utils._msv2._tables.table_query import open_table_ro

LOCK_FILE = "table.lock"
# Version of the fingerprint layout (ms_fingerprint)
FINGERPRINT_VERSION = 1
# The lock request ids at the start of table.lock: a count and 32 (pid, host)
# pairs of int32 (LockFile.cc, SIZEREQID)
_REQUEST_ID_BYTES = (1 + 2 * 32) * 4
# AipsIO's magic value, at the start of an outermost object
_AIPSIO_MAGIC = 0xBEBEBEBE
# table.lock files are read up to this size (the sync data of a table with
# 10,000 data managers is about 40 kB)
_MAX_LOCK_FILE_BYTES = 1 << 20
# Entries of DATA_MANAGERS_MEMO (the tables of the MSs read in a process)
DATA_MANAGERS_MEMO_MAX_ENTRIES = 256
# Entries of TABLE_FILES_MEMO and of _SYNC_DATA_MEMO
TABLE_FILES_MEMO_MAX_ENTRIES = 256
SYNC_DATA_MEMO_MAX_ENTRIES = 256
# Paths of table files that table_file keeps
TABLE_FILE_PATHS_MAX_ENTRIES = 4096
# The files of the arrays that the data managers of a table hold indirectly,
# and those that hold the files of all its data managers with casacore's
# MultiFile or MultiHDF5 storage option
_UNCOUNTED_FILE = re.compile(r"table\.(f\d+i|mf|mfh5)")
# The data managers whose flushed writes the lock file of their table counts
# (their flush tells casacore whether they wrote), but for the arrays they
# hold indirectly (_UNCOUNTED_FILE); the flush of any other one with files
# of its own tells nothing (e.g. DyscoStMan, StokesIStMan)
_COUNTED_DATA_MANAGERS = frozenset(
    (
        "IncrementalStMan",
        "StManAipsIO",
        "StandardStMan",
        "TiledCellStMan",
        "TiledColumnStMan",
        "TiledDataStMan",
        "TiledShapeStMan",
    )
)


@dataclasses.dataclass(frozen=True)
class TableLockInfo:
    """
    The synchronization data of a table, from its ``table.lock`` file
    (read_table_lock).

    Attributes
    ----------
    lock_ok : bool
        Whether the file holds complete synchronization data (the other
        attributes are None otherwise).
    version : int | None
        Version of the data (1: 32-bit number of rows, 2: 64-bit).
    nrrow : int | None
        Number of rows of the table.
    nrcolumn : int | None
        Number of columns.
    modify_counter, table_change_counter : int | None
        casacore's modify counter and table change counter.
    dm_change_counters : tuple[int, ...] | None
        The change counter of every data manager, in the order of
        ``getdminfo`` (``*1``, ``*2``, ...).
    error : str | None
        Why the data could not be read (lock_ok False).
    """

    lock_ok: bool
    version: int | None = None
    nrrow: int | None = None
    nrcolumn: int | None = None
    modify_counter: int | None = None
    table_change_counter: int | None = None
    dm_change_counters: tuple[int, ...] | None = None
    error: str | None = None


# The synchronization data of lock file contents (read_table_lock)
_SYNC_DATA_MEMO: dict[bytes, TableLockInfo] = {}


class _BigEndianReader:
    """Reads AipsIO's canonical (big-endian) values from a buffer."""

    def __init__(self, buffer: bytes):
        self.buffer = buffer
        self.pos = 0

    def _unpack(self, fmt: str) -> int:
        (value,) = struct.unpack_from(fmt, self.buffer, self.pos)
        self.pos += struct.calcsize(fmt)
        return value

    def uint32(self) -> int:
        return self._unpack(">I")

    def int32(self) -> int:
        return self._unpack(">i")

    def uint64(self) -> int:
        return self._unpack(">Q")

    def string(self) -> str:
        size = self.uint32()
        if self.pos + size > len(self.buffer):
            raise ValueError("string beyond the end of the data")
        value = self.buffer[self.pos : self.pos + size].decode("ascii")
        self.pos += size
        return value

    def object_start(self, object_type: str, outermost: bool) -> int:
        """Start of an AipsIO object: magic value (outermost object only),
        length, type and version; returns the version."""
        if outermost and self.uint32() != _AIPSIO_MAGIC:
            raise ValueError("no AipsIO magic value")
        self.uint32()  # length of the object
        found = self.string()
        if found != object_type:
            raise ValueError(f"AipsIO object {found!r}, expected {object_type!r}")
        return self.uint32()


def parse_sync_data(content: bytes) -> TableLockInfo:
    """
    The synchronization data in the content of a ``table.lock`` file.

    Parameters
    ----------
    content : bytes
        The file content.

    Returns
    -------
    TableLockInfo
        With lock_ok False (and the reason) if the content is too short,
        holds no synchronization data, or cannot be parsed.
    """
    if len(content) < _REQUEST_ID_BYTES + 4:
        return TableLockInfo(False, error=f"short lock file ({len(content)} bytes)")
    (size,) = struct.unpack_from(">I", content, _REQUEST_ID_BYTES)
    start = _REQUEST_ID_BYTES + 4
    if size == 0:
        return TableLockInfo(False, error="no synchronization data")
    if start + size > len(content):
        return TableLockInfo(False, error="truncated synchronization data")
    reader = _BigEndianReader(content[start : start + size])
    try:
        version = reader.object_start("sync", outermost=True)
        if version not in (1, 2):
            raise ValueError(f"synchronization data version {version}")
        nrrow = reader.uint32() if version == 1 else reader.uint64()
        nrcolumn = reader.int32()
        modify_counter = reader.uint32()
        if nrcolumn < 0:
            # (written for tables filled by an external filler: no counters)
            raise ValueError("no change counters")
        table_change_counter = reader.uint32()
        # Block<uInt> (a nested object: no magic value), count, values
        reader.object_start("Block", outermost=False)
        count = reader.uint32()
        if reader.pos + 4 * count > len(reader.buffer):
            raise ValueError("change counters beyond the end of the data")
        counters = tuple(reader.uint32() for _ in range(count))
    except (ValueError, struct.error, UnicodeDecodeError) as exc:
        return TableLockInfo(False, error=f"{type(exc).__name__}: {exc}")
    return TableLockInfo(
        True,
        version=version,
        nrrow=nrrow,
        nrcolumn=nrcolumn,
        modify_counter=modify_counter,
        table_change_counter=table_change_counter,
        dm_change_counters=counters,
    )


@functools.lru_cache(maxsize=TABLE_FILE_PATHS_MAX_ENTRIES)
def table_file(table_path: str, name: str) -> str:
    """The path of the file ``name`` of a table (joined once)."""
    return os.path.join(table_path, name)


def read_table_lock(table_path: str) -> TableLockInfo | None:
    """
    The synchronization data of a table from its ``table.lock`` file.

    Parameters
    ----------
    table_path : str
        Path of the table (directory).

    Returns
    -------
    TableLockInfo | None
        None if the table has no lock file (or it cannot be read); lock_ok
        False if it holds no readable synchronization data.
    """
    try:
        return _read_table_lock(table_path)
    except OSError:
        return None


def _read_table_lock(table_path: str) -> TableLockInfo:
    """``read_table_lock``, OSError if the lock file cannot be read. With one
    open, read and close (``open`` also makes fstat, ioctl and lseek calls):
    under threads, every system call of a read waits for the GIL again."""
    fd = os.open(table_file(table_path, LOCK_FILE), os.O_RDONLY)
    try:
        content = os.read(fd, _MAX_LOCK_FILE_BYTES)
    finally:
        os.close(fd)
    # (parsed once per content: the parse holds the GIL)
    info = _SYNC_DATA_MEMO.get(content)
    if info is None:
        info = parse_sync_data(content)
        if len(_SYNC_DATA_MEMO) >= SYNC_DATA_MEMO_MAX_ENTRIES:
            _SYNC_DATA_MEMO.clear()
        _SYNC_DATA_MEMO[content] = info
    return info


def tables_state(
    table_paths: Iterable[str],
    key_columns: Mapping[str, Collection[str]] | None = None,
    data_managers_keys: dict[str, tuple | None] | None = None,
) -> tuple | None:
    """
    The state on disk of tables, which a flushed write of any of them
    changes, as any change of their files: per table, the synchronization
    data of its lock file and the name, inode, size and mtime of each of its
    other ``table.*`` files (``table.dat``, ``table.info`` and the files of
    its data managers), or None if it does not exist. None if the lock file
    of a table cannot be read.

    Of a table with ``key_columns`` (by path) whose data managers are in
    DATA_MANAGERS_MEMO for its state (``_data_managers_key``), only
    ``table.dat`` and the files of the data managers of these columns: what
    the fingerprint of the table for these key columns is made of
    (``_make_fingerprint``). Its entries are then some of those of its state
    with all its files (``tables_state_within``).

    The names of the files of a table are listed again only when its
    ``table.dat`` or the change counters of its lock file changed
    (``TABLE_FILES_MEMO``): a data manager that adds a file also changes one
    that is stat'ed, its own (e.g. ``table.f3`` for ``table.f3_TSM1``).

    ``data_managers_keys``, if given, gets the key in DATA_MANAGERS_MEMO
    (``_data_managers_key``) of each table whose lock file was read, by path.
    """
    state = []
    for path in table_paths:
        try:
            lock = _read_table_lock(path)
        except FileNotFoundError:
            if os.path.isdir(path):
                return None
            state.append(None)
            continue
        except OSError:
            return None
        if not lock.lock_ok:
            return None
        key = _data_managers_key(path, lock)
        if data_managers_keys is not None:
            data_managers_keys[path] = key
        names = TABLE_FILES_MEMO.get(key)
        if names is None:
            try:
                names = tuple(
                    sorted(
                        name
                        for name in os.listdir(path)
                        if name.startswith("table.") and name != LOCK_FILE
                    )
                )
            except OSError:
                return None
            if key is not None:
                if len(TABLE_FILES_MEMO) >= TABLE_FILES_MEMO_MAX_ENTRIES:
                    TABLE_FILES_MEMO.clear()
                TABLE_FILES_MEMO[key] = names
        files = [lock]
        columns = (key_columns or {}).get(path)
        if columns is not None:
            names = DATA_MANAGERS_MEMO.column_files(key, tuple(columns), names) or names
        for name in names:
            if name == "table.dat" and key is not None:
                # (stat'ed by _data_managers_key)
                files.append((name, *key[2:5]))
                continue
            try:
                stat = os.stat(table_file(path, name))
            except OSError:
                return None
            files.append((name, stat.st_ino, stat.st_size, stat.st_mtime_ns))
        state.append(tuple(files))
    return tuple(state)


def tables_state_within(part: tuple, whole: tuple) -> bool:
    """Whether every entry of every table of a ``tables_state`` (``part``,
    e.g. of key columns) is one of those of the same table in another
    (``whole``, e.g. with all files): the files that both have were as in
    ``whole`` when ``part`` was taken."""
    return len(part) == len(whole) and all(
        p == w or (p is not None and w is not None and all(e in w for e in p))
        for p, w in zip(part, whole, strict=True)
    )


def ms_tables_state(ms_path: str) -> tuple | None:
    """
    The state on disk of all the tables of an MS (``tables_state``), with
    their paths: MAIN and every directory under it with a ``table.dat`` (its
    sub-tables and theirs, e.g. the ephemeris tables of FIELD; a link to a
    table is listed, not followed). None if a lock file cannot be read.
    """
    paths = []
    for dirpath, dirnames, filenames in os.walk(ms_path):
        dirnames.sort()
        if "table.dat" in filenames:
            paths.append(dirpath)
        for name in dirnames:
            linked = os.path.join(dirpath, name)
            if os.path.islink(linked) and os.path.isfile(
                os.path.join(linked, "table.dat")
            ):
                paths.append(linked)
    state = tables_state(paths)
    return None if state is None else (tuple(paths), state)


def write_locked_here(table) -> bool:
    """
    Whether this process holds the write lock of an opened table: casacore
    shares one table object, with its locks, per table in a process, so any
    handle (a read-only one too) tells. The process may then have changes
    of the table that are not flushed yet (casacore flushes a table before
    it releases its write lock). True if that cannot be told.
    """
    try:
        return bool(table.haslock(True))
    except Exception:
        return True


def resync_unless_write_locked(table) -> bool:
    """
    Re-synchronize an opened table with its files (``resync``: e.g. the rows
    that other processes added), unless this process holds its write lock:
    a re-synchronization drops the changes that the process has not flushed
    yet (e.g. rows that a user's writable handle added), so the process's
    own view is kept then.

    Returns
    -------
    bool
        Whether the table was re-synchronized.
    """
    if write_locked_here(table):
        return False
    table.resync()
    return True


def table_nrows(table_path: str, lock: TableLockInfo | None = None) -> int:
    """
    The number of rows of a table on disk: from its lock file, or else from
    the table, opened without locks and re-synchronized with its files (an
    open in a process that already has the table open shares its table
    object, which may have an older number of rows; not re-synchronized,
    and so the number of rows of this process, if the process holds its
    write lock: see resync_unless_write_locked).

    Parameters
    ----------
    table_path : str
        Path of the table.
    lock : TableLockInfo | None, optional
        read_table_lock of the table, by default read here.

    Returns
    -------
    int
        Number of rows.
    """
    if lock is None:
        lock = read_table_lock(table_path)
    if lock is not None and lock.lock_ok:
        return int(lock.nrrow)
    with casatools_serialized(), open_table_ro(table_path) as table:
        resync_unless_write_locked(table)
        return int(table.nrows())


def data_managers(table) -> list[list]:
    """
    The data managers of an opened table, in their order (the order of the
    change counters of its lock file): ``[TYPE, NAME, SEQNR, sorted column
    names]`` each (SEQNR None if not given).
    """
    dminfo = table.getdminfo()
    found = []
    for key in sorted(dminfo, key=lambda name: int(str(name).lstrip("*"))):
        info = dminfo[key]
        seqnr = info.get("SEQNR")
        columns = np.asarray(info.get("COLUMNS", []), dtype=object).ravel()
        found.append(
            [
                str(info["TYPE"]),
                str(info["NAME"]),
                None if seqnr is None else int(seqnr),
                sorted(str(column) for column in columns),
            ]
        )
    return found


class _DataManagersMemo:
    """
    Per-process LRU memo of the data managers of tables (``data_managers``),
    keyed by the state of a table on disk (``_data_managers_key``), so that
    the fingerprint of tables with readable lock files opens no table while
    they do not change; at most ``max_entries``. Renewed (empty, with a new
    lock) in a fork child.
    """

    def __init__(self, max_entries: int):
        self.max_entries = int(max_entries)
        self.reset_after_fork()

    def reset_after_fork(self) -> None:
        self._lock = threading.Lock()
        self._entries: collections.OrderedDict[tuple, list[list]] = (
            collections.OrderedDict()
        )
        # (column_files, by key and columns)
        self._column_files: dict[tuple, dict[tuple, tuple[str, ...]]] = {}

    def get(self, key: tuple | None) -> list[list] | None:
        """A copy of the data managers of ``key``, None if not memoised."""
        with self._lock:
            found = None if key is None else self._entries.get(key)
            if found is None:
                return None
            self._entries.move_to_end(key)
        return [[*dm[:3], list(dm[3])] for dm in found]

    def column_files(
        self, key: tuple | None, columns: tuple, file_names: Iterable[str]
    ) -> tuple[str, ...] | None:
        """``table.dat`` and the files among ``file_names`` (the table's) of
        the data managers that hold ``columns`` in the table of ``key``,
        None if its data managers are not memoised; kept with them."""
        with self._lock:
            dms = None if key is None else self._entries.get(key)
            if dms is None:
                return None
            self._entries.move_to_end(key)
            by_columns = self._column_files.setdefault(key, {})
            files = by_columns.get(columns)
            if files is None:
                files = by_columns[columns] = ("table.dat",) + tuple(
                    name
                    for _, _, seqnr, dm_columns in dms
                    if set(dm_columns) & set(columns)
                    for name in _data_manager_file_names(file_names, seqnr)
                )
        return files

    def put(self, key: tuple | None, dms: list[list]) -> None:
        if key is None:
            return
        with self._lock:
            self._entries[key] = [[*dm[:3], list(dm[3])] for dm in dms]
            self._entries.move_to_end(key)
            self._column_files.pop(key, None)
            while len(self._entries) > self.max_entries:
                self._column_files.pop(self._entries.popitem(last=False)[0], None)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._column_files.clear()

    def __len__(self) -> int:
        return len(self._entries)


DATA_MANAGERS_MEMO = _DataManagersMemo(DATA_MANAGERS_MEMO_MAX_ENTRIES)
# The names of the table.* files of tables (but table.lock), keyed as
# DATA_MANAGERS_MEMO, for tables_state; at most TABLE_FILES_MEMO_MAX_ENTRIES
TABLE_FILES_MEMO: dict[tuple, tuple[str, ...]] = {}
# The names of the files of uncounted_files (None: a data manager reads
# another table), keyed as DATA_MANAGERS_MEMO; at most
# TABLE_FILES_MEMO_MAX_ENTRIES
UNCOUNTED_FILES_MEMO: dict[tuple, tuple[str, ...] | None] = {}

if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=DATA_MANAGERS_MEMO.reset_after_fork)


def _data_managers_key(table_path: str, lock: TableLockInfo) -> tuple | None:
    """
    The state on disk of a table with a readable lock file, for
    DATA_MANAGERS_MEMO: its path, the stat of its ``table.dat`` (which holds
    the data managers and the column descriptions), and the modify and table
    change counters of its lock file (every flushed write changes the
    former, every new, removed or renamed column the latter). None if
    ``table.dat`` cannot be stat'ed.
    """
    try:
        stat = os.stat(table_file(table_path, "table.dat"))
    except OSError:
        return None
    return (
        table_path,
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        lock.modify_counter,
        lock.table_change_counter,
    )


def _data_manager_file_names(file_names: Iterable[str], seqnr: int | None) -> list[str]:
    """The files of a data manager among ``file_names``, sorted:
    ``table.f<SEQNR>``, ``table.f<SEQNR>i`` and ``table.f<SEQNR>_*`` (e.g.
    ``table.f3_TSM0``); none if ``seqnr`` is None."""
    if seqnr is None:
        return []
    prefix = f"table.f{seqnr}"
    return sorted(
        name
        for name in file_names
        if name in (prefix, prefix + "i") or name.startswith(prefix + "_")
    )


def uncounted_files(
    table_path: str, lock: TableLockInfo, key: tuple | None = None
) -> tuple | None:
    """
    The name, inode, size and modification time of the files of a table
    whose writes its lock file (``lock``) may not show: the files of the
    arrays that its data managers hold indirectly (``table.f<N>i``: casacore
    counts no such array of a StandardStMan rewritten in place with its shape,
    ``SSMIndColumn::putArrayV``), the files of its data managers whose flush
    tells casacore nothing (any but _COUNTED_DATA_MANAGERS with files of its
    own, e.g. DyscoStMan), and those that hold the files of all its data
    managers with casacore's MultiFile storage (``table.mf``,
    ``table.mfh5``). Of the data managers of the table in this state
    (DATA_MANAGERS_MEMO, by its ``key`` there, ``_data_managers_key``, if the
    caller took it; else of the table opened here, memoised) and of the files
    that tables_state listed for it (TABLE_FILES_MEMO), else those on disk.
    Each is opened, not stat'ed: on NFS, an open fetches the attributes that
    a stat may take from the client's cache. None if one cannot be read, or
    if one of the data managers reads another table (a forwarding column
    engine, whose writes no file of this table shows).
    """
    if key is None:
        key = _data_managers_key(table_path, lock)
        if key is None:
            return None
    names = UNCOUNTED_FILES_MEMO.get(key, False)
    if names is False:
        dms = DATA_MANAGERS_MEMO.get(key)
        if dms is None:
            try:
                with casatools_serialized(), open_table_ro(table_path) as table:
                    dms = data_managers(table)
            except Exception:
                return None
            DATA_MANAGERS_MEMO.put(key, dms)
        file_names = TABLE_FILES_MEMO.get(key)
        if file_names is None:
            try:
                file_names = os.listdir(table_path)
            except OSError:
                return None
        names = tuple(
            sorted(
                {
                    *filter(_UNCOUNTED_FILE.fullmatch, file_names),
                    *(
                        name
                        for dm_type, _, seqnr, _ in dms
                        if dm_type not in _COUNTED_DATA_MANAGERS
                        for name in _data_manager_file_names(file_names, seqnr)
                    ),
                }
            )
        )
        if any(dm_type.startswith("ForwardColumn") for dm_type, *_ in dms):
            names = None
        if len(UNCOUNTED_FILES_MEMO) >= TABLE_FILES_MEMO_MAX_ENTRIES:
            UNCOUNTED_FILES_MEMO.clear()
        UNCOUNTED_FILES_MEMO[key] = names
    if names is None:
        return None
    files = []
    for name in names:
        try:
            fd = os.open(table_file(table_path, name), os.O_RDONLY)
            try:
                stat = os.fstat(fd)
            finally:
                os.close(fd)
        except OSError:
            return None
        files.append((name, stat.st_ino, stat.st_size, stat.st_mtime_ns))
    return tuple(files)


def _file_stats(table_path: str, names: list[str]) -> dict[str, list[int]]:
    stats = {}
    for name in names:
        try:
            stat = os.stat(os.path.join(table_path, name))
        except FileNotFoundError:
            continue
        stats[name] = [int(stat.st_size), int(stat.st_mtime_ns)]
    return stats


def data_manager_files(
    table_path: str, seqnr: int | None, file_names: list[str] | None = None
) -> dict[str, list[int]]:
    """
    ``[size, mtime_ns]`` of the files of a data manager: ``table.f<SEQNR>``,
    ``table.f<SEQNR>i`` and ``table.f<SEQNR>_*`` (e.g. ``table.f3_TSM0``).

    Parameters
    ----------
    table_path : str
        Path of the table.
    seqnr : int | None
        SEQNR of the data manager (None: no files).
    file_names : list[str] | None, optional
        The names in the table directory, by default listed here.

    Returns
    -------
    dict[str, list[int]]
        By file name.
    """
    if seqnr is None:
        return {}
    if file_names is None:
        file_names = os.listdir(table_path)
    return _file_stats(table_path, _data_manager_file_names(file_names, seqnr))


# The types of tables whose rows live in other tables (table.dat)
_REFERENCING_TABLE_TYPES = ("RefTable", "ConcatTable")


def table_type(table_path: str) -> str | None:
    """
    casacore's type of a table, from the start of its ``table.dat`` (the
    AipsIO object "Table": version, number of rows, format, then the type):
    "PlainTable", "RefTable" (a reference table: rows of another table) or
    "ConcatTable" (rows of several tables); None if it cannot be read. Needs
    no table open (casatools has no ``partnames``).
    """
    try:
        with open(os.path.join(table_path, "table.dat"), "rb") as dat_file:
            content = dat_file.read(1024)
        reader = _BigEndianReader(content)
        version = reader.object_start("Table", outermost=True)
        if version > 2:
            reader.uint64()  # number of rows
        else:
            reader.uint32()
        reader.uint32()  # format (endianness)
        return reader.string()
    except (OSError, ValueError, struct.error, UnicodeDecodeError):
        return None


def table_fingerprint(
    table_path: str, key_columns: list[str] | tuple[str, ...] | None = None
) -> dict | None:
    """
    The fingerprint of one table (see ms_fingerprint).

    Parameters
    ----------
    table_path : str
        Path of the table.
    key_columns : list[str] | tuple[str, ...] | None, optional
        With key columns: the change counters and files of the data managers
        that hold them ("key_dms"). Without: those of every data manager
        ("counters", and "files": every ``table.f*`` file).

    Returns
    -------
    dict | None
        None if there is no table at ``table_path``.
    """
    return followed_table_fingerprint(table_path, key_columns)[0]


def followed_table_fingerprint(
    table_path: str,
    key_columns: list[str] | tuple[str, ...] | None = None,
    followed_columns: list[str] | tuple[str, ...] | None = None,
    table: Any = None,
) -> tuple[dict | None, str | None]:
    """
    The fingerprint of one table (``table_fingerprint``) and why it cannot
    tell the writes of the table, if it cannot (``unfollowed``): the
    fingerprint describes the table's own lock file and data-manager files
    (only their size and mtime without a readable lock file), which do not
    change when

    - the rows live in other tables: a reference or concatenated table
      (``table_type``; such tables have no lock file and no data-manager
      files of their own);
    - a column is held by a data manager without files of its own (e.g.
      ``ForwardColumnEngine``, whose columns are read from another table, or
      a virtual column engine): only for ``followed_columns`` (default: the
      key columns).

    Parameters
    ----------
    table_path : str
        Path of the table.
    key_columns : list[str] | tuple[str, ...] | None, optional
        As for ``table_fingerprint``.
    followed_columns : list[str] | tuple[str, ...] | None, optional
        The columns whose data managers must have files of their own (default
        ``key_columns``; none if both are None).
    table : Any, optional
        The table, already opened (e.g. by the read that the fingerprint is
        checked for): its data managers are taken from it instead of a new
        open if the lock file is readable (otherwise the table is opened and
        re-synchronized here, as without it). With a readable lock file, the
        data managers of a table whose state on disk is unchanged are taken
        from DATA_MANAGERS_MEMO, without either: those on disk (a table this
        process holds open for writing may have columns that it has not
        flushed yet; its lock file data do not show their writes either).

    Returns
    -------
    tuple[dict | None, str | None]
        (fingerprint, None if it follows the writes of the table, else the
        reason as a predicate of the table: "is a reference or concatenated
        table" or "uses <data manager type>"). (None, None) if there is no
        table.
    """
    if not os.path.isfile(os.path.join(table_path, "table.dat")):
        return None, None
    lock = read_table_lock(table_path)
    lock_ok = lock is not None and lock.lock_ok
    memo_key = _data_managers_key(table_path, lock) if lock_ok else None
    dms = DATA_MANAGERS_MEMO.get(memo_key)
    if dms is None:
        with casatools_serialized(), ExitStack() as stack:
            if table is None or not lock_ok:
                table = stack.enter_context(open_table_ro(table_path))
            if not lock_ok:
                # (the rows of this process if it holds the table's write lock)
                resync_unless_write_locked(table)
            nrows = int(lock.nrrow) if lock_ok else int(table.nrows())
            dms = data_managers(table)
        DATA_MANAGERS_MEMO.put(memo_key, dms)
    else:
        nrows = int(lock.nrrow)
    fingerprint = _make_fingerprint(
        table_path, key_columns, lock if lock_ok else None, nrows, dms
    )
    unfollowed = None
    if table_type(table_path) in _REFERENCING_TABLE_TYPES:
        unfollowed = "is a reference or concatenated table"
    else:
        followed = key_columns if followed_columns is None else followed_columns
        file_names = os.listdir(table_path)
        for dm_type, _, seqnr, columns in dms:
            if set(columns) & set(followed or ()) and not data_manager_files(
                table_path, seqnr, file_names
            ):
                unfollowed = f"uses {dm_type}"
                break
    return fingerprint, unfollowed


def _make_fingerprint(
    table_path: str,
    key_columns: list[str] | tuple[str, ...] | None,
    lock: TableLockInfo | None,
    nrows: int,
    dms: list[list],
) -> dict:
    """The fingerprint of table_fingerprint from the rows and data managers of
    a table, with its lock file data (None: not readable)."""
    lock_ok = lock is not None
    counters = list(lock.dm_change_counters) if lock_ok else None
    fingerprint = {
        "nrows": nrows,
        # (from the lock file: also right when this process holds the table
        # open with an older column set)
        "ncolumns": int(lock.nrcolumn) if lock_ok else None,
        "lock_ok": lock_ok,
        "dms": dms,
    }
    file_names = sorted(os.listdir(table_path))
    if key_columns is None:
        fingerprint["counters"] = counters
        fingerprint["files"] = _file_stats(
            table_path, [name for name in file_names if name.startswith("table.f")]
        )
        return fingerprint
    key_dms = {}
    for index, (_, _, seqnr, columns) in enumerate(dms):
        if not set(columns) & set(key_columns):
            continue
        key_dms[str(seqnr)] = {
            "counter": (
                counters[index]
                if counters is not None and index < len(counters)
                else None
            ),
            "files": data_manager_files(table_path, seqnr, file_names),
        }
    fingerprint["key_dms"] = key_dms
    return fingerprint


def ms_fingerprint(
    ms_path: str,
    main_key_columns: list[str] | tuple[str, ...],
    subtables: tuple[str, ...] = ("FIELD", "STATE", "SOURCE"),
) -> dict:
    """
    A fingerprint of the tables of an MS that its partitions are computed
    from: equal fingerprints mean that the inputs of the partitions did not
    change (no change of these tables was ever missed in 44 measured
    modifications; some changes that keep the partitions also change it,
    e.g. writes into a storage manager shared with a key column).

    - MAIN: the number of rows (lock file) and of columns, every data manager
      (type, name, SEQNR, columns: any change of the list), and the change
      counter (lock file) and files (size, mtime_ns) of every data manager
      that holds one of ``main_key_columns``;
    - every table of ``subtables`` (None if absent): its number of rows and
      columns, data managers, all their change counters and files.

    Not included: the table change counter of MAIN and its ``table.dat`` /
    ``table.info`` (a new MAIN keyword changes them), the stat of
    ``table.lock`` files, the HISTORY table.

    Parameters
    ----------
    ms_path : str
        Path of the MS.
    main_key_columns : list[str] | tuple[str, ...]
        The MAIN columns the partitions are computed from.
    subtables : tuple[str, ...], optional
        The sub-tables the partitions are computed from.

    Returns
    -------
    dict
        JSON-compatible (``json.loads(json.dumps(f)) == f``).

    Raises
    ------
    Exception
        Whatever opening and describing the tables raises (e.g. a MAIN table
        that does not exist).
    """
    return followed_ms_fingerprint(ms_path, main_key_columns, subtables)[0]


def followed_ms_fingerprint(
    ms_path: str,
    main_key_columns: list[str] | tuple[str, ...],
    subtables: tuple[str, ...] = ("FIELD", "STATE", "SOURCE"),
    subtable_columns: Mapping[str, tuple[str, ...]] | None = None,
    main_table: Any = None,
) -> tuple[dict, str | None]:
    """
    ``ms_fingerprint`` and why it cannot tell the writes of the tables it
    describes, if it cannot (``followed_table_fingerprint`` of MAIN, for its
    key columns, and of every sub-table, for its ``subtable_columns``).
    ``main_table``: MAIN, already opened (``table`` of
    ``followed_table_fingerprint``).

    Returns
    -------
    tuple[dict, str | None]
        (fingerprint, None, or the reason, e.g. "MAIN is a reference or
        concatenated table", "MAIN uses ForwardColumnEngine").
    """
    main, unfollowed = followed_table_fingerprint(
        ms_path, list(main_key_columns), table=main_table
    )
    if main is None:
        raise FileNotFoundError(f"No MAIN table in {ms_path}")
    reason = None if unfollowed is None else f"MAIN {unfollowed}"
    fingerprint = {"v": FINGERPRINT_VERSION, "main": main}
    for name in subtables:
        columns = (subtable_columns or {}).get(name, ())
        fingerprint[name], unfollowed = followed_table_fingerprint(
            os.path.join(ms_path, name), None, columns
        )
        if reason is None and unfollowed is not None:
            reason = f"{name} {unfollowed}"
    return fingerprint, reason


def history_nrows(ms_path: str) -> int | None:
    """
    The number of rows of the HISTORY table of an MS (table_nrows), None if
    it has none.
    """
    path = os.path.join(ms_path, "HISTORY")
    if not os.path.isfile(os.path.join(path, "table.dat")):
        return None
    return table_nrows(path)
