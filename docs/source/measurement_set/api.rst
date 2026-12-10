API documentation
=================

.. automodule:: xradio.measurement_set

.. autofunction:: open_processing_set

.. autofunction:: load_processing_set

.. autofunction:: convert_msv2_to_processing_set

.. autofunction:: estimate_conversion_memory_and_cores

MSv2 Xarray engine (``xradio_msv2``)
------------------------------------

Xradio includes an `Xarray backend <https://docs.xarray.dev/en/latest/api/backends.html>`__ that opens a CASA
MeasurementSet v2 directly as a Processing Set, without converting it: the :py:class:`xarray.DataTree` of MSv4s that
:py:func:`convert_msv2_to_processing_set` would write, as :py:func:`open_processing_set` would open it (the same MSv4
names, variables, values and attributes, and with ``chunks={}`` the same Dask chunks of the main data variables). It
reads the MS with arcae (``pip install "xradio[casacore]"``). Non-monotonic frequencies are the exception: the converter
sorts distinct frequencies and the engine raises an error, see :doc:`Conventions </conventions>`.

.. code:: python

   import xarray as xr

   ps_xdt = xr.open_datatree("my.ms", engine="xradio_msv2", chunks={})

   # or, with the conveniences of open_processing_set (array_backend, scan_intents):
   from xradio.measurement_set import open_msv2

   ps_xdt = open_msv2("my.ms", partition_scheme=["FIELD_ID"])

The engine accepts the options of the converter that shape the processing set (``partition_scheme``,
``partition_filter``, ``main_chunksize``, ``with_pointing``, ``pointing_chunksize`` and the ``*_interpolate`` options),
and ``drop_variables``, ``skip_columns``, ``partition_cache``, ``on_partition_error`` and ``memory_cache`` (see
:py:func:`open_msv2`).
A partition that cannot be opened is left out with a ``RuntimeWarning`` (``on_partition_error="skip"``, the default; the
other MSv4s keep their names); ``on_partition_error="raise"`` raises instead. Non-monotonic frequencies raise either way;
``partition_filter`` can leave those partitions out. An MS without MAIN rows opens as an empty
processing set, as the converter writes it. ``xr.open_dataset`` cannot open an MS: use ``xr.open_datatree``.

**What is read when.** Opening reads the metadata of the MS: its partitions (see below), and for every
partition the coordinates and the sub-datasets (antenna, field and source, system calibration, ...) as the converter
builds them. The main data variables (``VISIBILITY`` or ``SPECTRUM`` and those of the other data groups, ``FLAG``,
``WEIGHT``, ``UVW``, ``TIME_CENTROID``, ``EFFECTIVE_INTEGRATION_TIME``) are read from the MAIN table only when they are
indexed or computed: only the rows of the selected times and baselines, at most 128 MiB at a time, in whole cells
(visibilities, flags and spectral weights in tiled storage, read with python-casacore or arcae: only the selected range
of channels and range of polarizations). The channels of a spectral window of decreasing frequency go into increasing
frequency (see :doc:`Conventions </conventions>`) as they are read: the values of a read, and the blocks of Dask chunks,
are C-contiguous arrays, not reversed views (on which NumPy reductions are slower). With arcae, the reads of an opened
processing set share a MAIN table kept open in the process (one per opened processing set, also for the copies of it
that later opens of the MS get from memory; at most 8, the least recently used closed; closed when a later open of the
MS builds a new processing set, or a read of another processing set of the MS opens MAIN for it, while none of its
reads is under way (but not the MAIN of the processing set read most recently before it, however long ago: processing
sets read in turn keep theirs), its next read opening it again: a process, also a Dask or multiprocessing worker, keeps
the MAIN of two processing sets of an MS (of one after an open of the MS), or of each of those read at once; and at
exit), so that the tiles a read loads serve the next reads: ``XRADIO_ARCAE_NINSTANCES`` instances (default 2) read in
parallel, each with a tile cache of ``XRADIO_ARCAE_CACHE_MIB`` MiB per storage manager (default 256, ``0`` for no bound)
and a file descriptor per storage manager file (a read that cannot open it, for too many open files say, closes those
that no read uses and reads with a table of its own). The open of the MS opens it while it builds the tree, so that the
first read finds it open (unless that would close the MAIN of another MS or one that reads use, or leave the process
fewer file descriptors than it takes). Where the tiles hold fewer channels than a cell and every polarization, a read of
part of a band of tiles (chunks of channels across tiles, or of fewer polarizations) reads the band whole and keeps it
until the reads of its other values took them (casacore keeps one tile for such reads, so each would read the band's
tiles again); where they hold every channel and polarization, the reads of the chunks of channels and polarizations of a
chunk of times of at most a quarter of the partition's rows share its whole cells (at most 16 MiB) in the same way, but
for a read of every channel or of fewer than an eighth of the channels other than the last ones (a band of which no read
takes the rest, as of a selection of the last channels, is kept until idle for 10 s); likewise, a read of some channels
or polarizations of a weight that the converter repeats along frequency (from the ``WEIGHT`` or ``SIGMA`` column) reads
the cells of its times and baselines (at least as many rows as channels) for the reads of the other channels and
polarizations. The bands kept hold at most ``XRADIO_MSV2_SHARED_BANDS_MIB`` MiB (default 256, ``0`` keeps none), and the
reads of a band that does not fit read their own values.
Opening reads no value of their MAIN columns: a variable's dtype is that of its column's description, the type of the
cell of the partition's first row that the converter reads (only a column of another value type than boolean, integer,
float or complex has that cell read; the ``CORRECTED_DATA`` and ``MODEL_DATA`` of single-dish data give the type of
their real part, which is what they hold).
When two or more partitions are opened, small sub-tables (such as ANTENNA, FIELD, SOURCE and WEATHER; not POINTING)
are read once per open, as by the converter, and every partition selects its rows from them in memory.
Cells without a MAIN row are NaN, and their ``FLAG`` is False, as in the converted processing set. The
``pointing_xds`` is lazy too, whatever the size of the POINTING table: opening reads its ``TIME`` and ``ANTENNA_ID``
columns, the shapes (not the values) of the cells of its array columns (scanned by the first open in a process, see
below) and one cell of each data column, and a selection reads only the rows of its times and antennas. Only with
``pointing_interpolate=True`` is it read when the MS is opened, as by the converter. The converter reads the POINTING
rows of every partition on their own, and leaves out (1,000 rows or more) or pads (fewer) a column whose cells there
have several shapes or no value: a partition whose POINTING rows have such cells gets the converter's ``pointing_xds``
from the shapes of its cells (no value is read at open), with variables read lazily as above (1,000 rows or more) or
built by the converter's code when they are read (fewer, once for all of them). Every partition of a POINTING table that
cannot be described without reading it (no ``DIRECTION`` column, unusual value types) has its ``pointing_xds`` built by
the converter's code when the MS is opened (the values are not kept) and again when its variables are read.

**Columns only a read can check.** The converter leaves out a MAIN column whose cells cannot be read (for
``WEIGHT_SPECTRUM`` and ``SIGMA_SPECTRUM`` it reads ``WEIGHT`` and ``SIGMA`` instead). For most storage managers the engine finds such cells when the MS is
opened and does the same. Where only a read can tell (cells of several shapes in a ``StandardStMan`` column, files of a
storage manager that cannot be read, reference and concatenated MSs), the variable is opened and a read of cells that
cannot be read raises :py:class:`MSv2ReadError`, which names the remedies: ``skip_columns=["<column>"]`` gives the converter's processing set
(the column treated as unreadable in every partition), ``drop_variables=["<variable>"]`` leaves out only that variable.
Until then the opened processing set differs from the converted one where the converter dropped the column: it has the
variable (for a data column also its data group and ``field_and_source_xds``), and a selection that reads none of the
cells that cannot be read returns the values of the column. A weight from such a ``WEIGHT_SPECTRUM`` (``SIGMA_SPECTRUM``)
column is stricter, because the converter's weight then has other values (from the ``WEIGHT`` (``SIGMA``) column): its
first read in a partition checks the shapes of the cells of the whole partition (once per partition in a
process; for a ``StandardStMan`` column this reads the column's file), and every read raises
:py:class:`MSv2ReadError` if one of them cannot be read, whichever cells it selects. Its attributes are those of
the spectrum column rather than those of the other. (The cells of POINTING columns are checked when the MS is opened,
see above.)

**Chunks.** Open with ``chunks={}``: every variable is a Dask array, and the main data variables have the chunks of the
converter (``main_chunksize``, by default about 128 MiB along time). The other variables (coordinates, and the
variables of the sub-datasets such as ``system_calibration_xds``) are one chunk each, but for the time coordinates of
the main dataset (such as ``scan_name`` and ``field_name``), which have the time chunks of the data so that
``Dataset.chunks`` is defined; the converted processing set has the chunks zarr chose for these variables when it was
written. The values are the same, but ``to_zarr`` of an opened tree may chunk these variables differently from the
converter. ``chunks="auto"`` lets Dask choose other chunks for every variable. Without ``chunks``, the variables are
lazily indexed arrays: a selection reads only its rows, but a variable loaded whole stays in memory as long as the tree;
pass ``cache=False`` to scan through the data. The variables of a ``pointing_xds`` are one chunk each, as in the
converted processing set; for large POINTING tables, give ``pointing_chunksize`` (for example ``{"time": 10000}``).

**Partitions computed on open.** To compute the partitions, the key columns of the whole MAIN table are read, which
takes time for large MSs. The first open of an MS in a process computes them and keeps them in memory, and later opens
in the process use them while the MS is unchanged; they are never stored in the MS (logged once per MS). The shapes of
the cells of the POINTING array columns, which the first open in a process scans (about 0.2 s per column for 550,000
rows), are kept in memory likewise. Partitions stored in the MS (a sub-table ``XRADIO_PARTITIONS``) are used while the
MS is unchanged. ``partition_cache`` sets what is done:

- ``"auto"`` (default): use the partitions kept in memory or stored in the MS, or compute them;
- ``"read"``: as ``"auto"``, without the log;
- ``"rebuild"``: compute the partitions again;
- ``"off"``: compute the partitions, neither use nor keep them.

With ``"auto"`` and ``"read"``, an open of an MS none of whose tables changed since an open in the process with the same
options and selected partitions gets a copy of the tree of that open (its ``creation_date`` too), without building its
MSv4s again: the lazy variables are shared, the others copied. The trees of the 8 most recent such opens, of at most
1,000 MSv4s in all, are kept (only those of opens during which the MS did not change, and that opened every selected
partition).

The default is the value of the environment variable ``XRADIO_MSV2_PARTITION_CACHE`` if it is set, else ``"auto"``.
The partitions of reference and
concatenated MSs (a multi-MS), and of MSs whose MAIN key columns are forwarded to other MSs (as ``msconcat`` makes them),
are computed on every open, neither stored nor kept in memory (logged once): their rows live in other tables, whose
changes their lock files do not show. CASA tasks that copy an MS (``split``, ``mstransform``, ``tb.copy``, ``msconcat``)
also copy the sub-table: the copy's first open finds that it does not apply and computes the partitions again.
:py:func:`remove_msv2_partition_cache` removes the stored partitions (only a sub-table that xradio wrote, and not while
another process holds a lock on it).

**A writable table handle in the same process.** Within one process, closing any handle of a table releases the locks
that the process holds on it, also those of handles opened with another package (casacore's locks are POSIX record
locks). Every open of an MS by xradio (the engine in every ``partition_cache`` mode, as the converter) and every read of
its data opens and closes the tables of the MS (with arcae, opens and reads keep MAIN open, and close it when a later
open of the MS builds a new processing set, a read of another processing set of the MS opens MAIN for it, or 8 other
MAIN tables were used since), so it releases the write lock of a writable MAIN handle that the process holds, also one
opened with ``lockoptions="permanent"``, without flushing the handle's changes: xradio does not see them, and the handle
goes on writing as if it held the lock while another process can take it. So close writable handles of an MS before
xradio opens or reads it; with arcae, one opened after that can lose its lock whenever xradio closes the MAIN it keeps.

**When the MS changes.** The stored partitions are used only while a fingerprint of the tables they are computed from
(the data managers and key columns of MAIN, and the FIELD, STATE and SOURCE tables, read from casacore's lock files) is
unchanged and the ``HISTORY`` table has no rows newer than xradio's own. They are also checked against their MAIN rows
when the MS is opened, and so are partitions computed while the MS may have changed (if they do not describe their rows
because the MS changed meanwhile, the open is done again with the partitions computed). An MS that changes after it was
opened is not followed: as with xarray-ms, the lazy reads never look at the MS on disk for changes (xradio reads no lock
file for them, and checks no row against the partitions of the open). They read the rows of the partitions as the open
found them, and values written since may or may not be read, even within one result (with arcae, the reads keep MAIN
open, and tiles in its caches: after a write, a result can hold values from before it next to values as written, tile by
tile). A read raises :py:class:`MSv2ChangedError` only if MAIN or POINTING has another number of rows than when the MS
was opened, or if what it reads does not fit the opened processing set (the (time, baseline) grid of a partition whose
index is made again in another process; the times, antennas or cells of a ``pointing_xds``); with arcae, only a read
that opens MAIN sees its number of rows: in a process other than the one that opened the MS (a dask or multiprocessing
worker), the first read of the processing set; in any process, the first read after the MAIN kept for it was closed (the
open opens MAIN for the reads of its own process: there, MAIN rows added or removed after the open raise no error until
that MAIN is closed). To read an MS that was written, open it again: the open looks at the MS on disk (and computes the
partitions again if their inputs changed), and the reads of a processing set it builds open MAIN afresh. An open with
``"auto"`` or ``"read"`` that returns a processing set from memory (no table of the MS changed, as far as their lock
files and the sizes and modification times of their files show) gives one whose reads share the MAIN of the earlier
reads; with ``"rebuild"`` or ``"off"``, every open builds a new processing set.

Writing MAIN from another process while the MS is being opened is not supported. As the converter, the engine reads
the MS without casacore's read locks (``lockoptions="usernoread"``: it never waits for a writer, nor makes one wait), so
such an open may raise :py:class:`MSv2ChangedError` (for example when MAIN has another number of rows in the process
than on disk), raise a casacore ``RuntimeError`` (such as ``TiledStMan::headerFileGet: mismatch in #row``), or crash the
process inside casacore (a segmentation fault, or an abort with ``free(): invalid next size``), as a conversion of the
MS at that time may. The partitions stored in the MS are not affected. Open the MS before or after such writes (once
the writer has flushed its changes and released its lock), or open a copy.

**Performance.** Opening costs what the converter spends on metadata: about 0.05 to 0.2 s per partition, plus 4 to
12 ms per node for xarray (about 3 s and 150 MiB for the 20 partitions of a 160 MB VLASS MS). The first open of an MS
in a process also scans the cell shapes of the POINTING array columns (about 1 s per column for 3.6 million rows).
Opening more than 1,000 partitions gives a warning. For large MSs, keep the default ``partition_scheme=[]``, select
partitions with ``partition_filter``, and pass ``with_pointing=False`` when the pointing is not needed.
Converting is still the better choice when the data is read in full several times, or from cloud storage: every read
from the MS reorders its rows into the MSv4 layout, which the converted processing set stores once, chunked and
compressed.

With `xarray-ms <https://github.com/ratt-ru/xarray-ms>`__ also installed, pass ``engine="xradio_msv2"`` (or use
:py:func:`open_msv2`): without it, xarray tries the engines in the order of their names, and xarray-ms's engine claims
every CASA table.

.. autofunction:: open_msv2

.. autofunction:: remove_msv2_partition_cache

.. autoexception:: MSv2ChangedError

.. autoexception:: MSv2ReadError

.. autoexception:: PartitionCacheWarning

ProcessingSetXdt API
--------------------

Custom accessor to Processing Set additional functionality. Given a Processing Set :py:class:`xarray.DataTree`, named `ps_xdt`,
the accessor can be used as `ps_xdt.xr_ps` (`xr` for xradio and `ps` for Processing Set).

   .. autoclass:: ProcessingSetXdt
      :members:


MeasurementSetXdt API
---------------------

Custom accessor to MSv4 additional functionality. Given an MSv4 :py:class:`xarray.DataTree`, named `ms_xdt`,
the accessor can be used as `ms_xdt.xr_ms` (`xr` for xradio and `ms` for Measurement Set).

   .. autoclass:: MeasurementSetXdt
      :members:

ASDM Xarray engine (`xradio_asdm`)
----------------------------------

Xradio includes an `Xarray backend <https://docs.xarray.dev/en/latest/api/backends.html>`__ for opening ASDMs (ALMA Science Data Model) as Processing Sets (:py:class:`xarray.DataTree` s of MSv4s).
When Xradio is installed this backend can be given in the `engine` parameter of `xarray.open_datatree() <https://docs.xarray.dev/en/latest/generated/xarray.open_datatree.html>`__,
as `engine="xradio_asdm"`. The backend is implemented via a custom Xarray `BackendEntrypoint <https://docs.xarray.dev/en/latest/generated/xarray.backends.BackendEntrypoint.html>`__.
The parameters supported are those of the following ``open_asdm()`` function, which is used by the backend to open ASDMs.
See also the :doc:`ALMA Inteferometric ASDM guide <guides/ALMA_ASDM_IF>`.

   .. autofunction:: xradio.measurement_set._utils._asdm.open_asdm.open_asdm
