# AGENT.md — XRADIO

Guide for AI coding agents (and humans) working in this repository. Repo root: `/Users/jsteeb/Dropbox/viper_dev/xradio`.

## What is XRADIO

XRADIO (**X**array **Radio** Astronomy **D**ata **IO**) is a pure-Python library that defines and implements xarray-based data schemas for radio-astronomy data. Its production schema is the **Measurement Set v4 (MS v4)**, surfaced on disk as a single `.ps.zarr` **Processing Set** — a 3-level `xarray.DataTree` (Processing Set → MS v4 nodes → metadata sub-datasets) backed by **Zarr v3**. It provides backends to convert CASA Measurement Set v2 (casacore tables) → MS v4, lazily open / eagerly load Processing Sets, read/write **Image** cubes (CASA / FITS / Zarr), and validate data against typed schemas. An MSv2 is either converted once (`convert_msv2_to_processing_set`) or opened lazily, without converting it, as the same Processing Set with the **`xradio_msv2` xarray engine** (`open_msv2`, see "MSv2 xarray engine" below), which keeps its partitions in memory (never stored in the MS). XRADIO is part of the casangi / VIPER stack (depends on `toolviper` for logging, Dask clients, test-data download, and memory management).

---

## Environment & Setup

> **In THIS workspace** the package is editable-installed into the conda env named **`zinc`** (NOT `xradio`) from `/Users/jsteeb/Dropbox/viper_dev/xradio/src`. Run everything via `conda run -n zinc ...`.

```bash
# Run the full test suite
conda run -n zinc python -m pytest

# Unit tests only / stakeholder (integration) tests only
conda run -n zinc python -m pytest tests/unit
conda run -n zinc python -m pytest tests/stakeholder

# Confirm the active on-disk Zarr format (expect 3)
conda run -n zinc python -c "from xradio._utils.zarr.config import ZARR_FORMAT; print(ZARR_FORMAT)"

# Lint and format with ruff (the version pinned in .pre-commit-config.yaml)
uvx ruff@0.16.10 check --fix <files> && uvx ruff@0.16.10 format <files>
pre-commit run --all-files   # every hook CI runs (ruff, pyupgrade, absolufy-imports, hygiene)
```

Run tests and scripts that write CASA tables from a directory outside Dropbox
(for example `$TMPDIR`), see Gotchas.

### Fresh install (general)

```bash
pip install -e ".[all]"          # editable dev install with every extra
pip install "xradio[zarr]"       # zarr backend only
pip install "xradio[casacore]"   # MSv2->MSv4 conversion + CASA image IO (pulls arcae; Linux+macOS)
```

- **Base `pip install xradio` pulls only `xarray`** → schema-check + JSON export only (no zarr I/O, no conversion).
- Optional extras: `zarr`, `casacore`, `interactive`, `test`, `docs`, `all` (combinable, e.g. `[interactive,casacore,test]`).
- **CASA-table backend: [arcae](https://github.com/ska-sa/arcae)** (Arrow-based casacore table bindings with self-contained wheels for Linux and macOS). Backend selection lives in `src/xradio/_utils/_casacore/backend.py`: arcae (via the `casacore_from_arcae` / `images_from_arcae` shims that emulate the python-casacore `tables`/`images` API — arcae has no image API, so CASA images are read/written through table access + TaQL). `casatools` is no longer supported.
- `requires-python = ">=3.11, <3.15"`; CI tests 3.12 / 3.13 / 3.14 (3.11 is still allowed but untested).
- **Editable installs must be reinstalled** (`pip install -e . --no-deps`) after a change to `pyproject.toml` entry points (for example the xarray backends), because the installed `entry_points.txt` is only written at install time.

---

## Repository Layout

```
xradio/
├── pyproject.toml            # SOLE packaging/config file. NO [build-system] table (legacy setuptools fallback).
│                             #   version = "v1.2.4"; base dep xarray; extras; xarray backend entry points;
│                             #   [tool.pytest]; [tool.ruff]
├── .pre-commit-config.yaml   # hooks CI runs (pre-commit.yml): ruff 0.16.10 check + format, pyupgrade, absolufy-imports, hygiene
├── Makefile                  # python-format (legacy Black target), schema-export
├── MANIFEST.in               # sdist include list
├── .readthedocs.yaml         # RTD build (installs docs/sphinx.txt + .[casacore])
├── schemas/                  # JSON exports of VisibilityXds, SpectrumXds, ImageXds, and of the calibration
│                             #   dataset schemas in schemas/calibration/ (`make schema-export`)
├── src/xradio/
│   ├── __init__.py           # ONLY suppresses Zarr v3 warnings (UnstableSpecificationWarning, consolidated-meta). No __version__.
│   (src/_xradio_xarray_backends.py, a top level module next to xradio/: xarray backend
│    entry points (CASA/FITS images, MSv2), imports only os + xarray.backends, so loading
│    them never imports xradio)
│   ├── measurement_set/      # PRIMARY subsystem: PS / MS v4 IO + MSv2->MSv4 conversion
│   │   ├── __init__.py        #   public API (convert wrapped in try/except for missing casacore)
│   │   ├── convert_msv2_to_processing_set.py
│   │   ├── open_processing_set.py / load_processing_set.py
│   │   ├── processing_set_xdt.py    # .xr_ps accessor (ProcessingSetXdt)
│   │   ├── measurement_set_xdt.py   # .xr_ms accessor (MeasurementSetXdt)
│   │   ├── schema.py                # VisibilityXds, SpectrumXds, sub-dataset & info schemas
│   │   └── _utils/_msv2|_zarr|_utils # internal converters, casacore readers, zarr encoding
│   │                                  #   (_msv2/open_msv2.py: open_msv2, remove_msv2_partition_cache, the xradio_msv2 engine)
│   ├── image/                # Image cube IO (CASA/FITS/Zarr), single Dataset (NOT DataTree)
│   │   ├── __init__.py        #   open_image, load_image, write_image, make_empty_*, check_image, ImageXdsAccessor (accessor; ImageXds is its deprecated alias)
│   │   ├── image.py           #   authoritative docstrings
│   │   ├── image_xds.py       #   .xr_img accessor (ImageXdsAccessor)
│   │   ├── schema.py          #   IMAGE_SCHEMA_VERSION, ImageXds dataset schema, array/dict schemas, DataGroupDict, check_image
│   │   ├── backends.py        #   xarray backends implementation (open_image_dataset, lazy BackendArray)
│   │   └── _util/
│   │       ├── conventions.py #     shared name tables: spectral frames, FITS Stokes codes, image types, time
│   │       ├── _write_plan.py #     write_image output planning, naming (incl. .img.zarr) and staged (atomic) writes
│   │       ├── legacy.py      #     upgrade of image zarr stores written by xradio <= 1.2.3 or of older schema versions
│   │       ├── _blocks.py     #     RegionReader: batched dask computation of the writers' pixel regions
│   │       └── _casacore/, _fits/, _zarr/, casacore.py, fits.py, zarr.py, image_factory.py, common.py
│   ├── calibration_set/      # Calibration dataset schemas (schema.py, under development): one dataset per
│   │                         #   solve, one schema per calibration type (CALIBRATION_DATASET_SCHEMAS), no IO
│   ├── schema/               # Home-grown xarray-dataclasses reimpl (Data/Coord/Attr + decorators + check.py)
│   │   ├── coordinates.py     #   coordinate bases (time, frequency, antenna, baseline, scan, receptor label)
│   │   ├── dimensions.py      #   shared dimension literals (time, frequency, polarization, antenna_name, ...)
│   │   ├── info.py            #   creator, data group, schema version, versioned and flag array bases;
│   │   │                      #   check_data_groups, matching_data_var_names, check_schema_version
│   │   ├── measures.py        #   shared measure schemas (time, spectral, sky, location, ...) and casacore
│   │   │                      #   tables; with the dimensions, re-exported by xradio.measurement_set.schema
│   │   └── polarization.py    #   casacore Stokes types, the canonical polarization order, check_polarization_order
│   ├── _utils/               # zarr config (ZARR_FORMAT), logging, _casacore shim, xarray_helpers, dict_helpers
│   └── testing/              # PUBLIC pytest-free test helpers (assertions, download_*) reused by benchviper
├── tests/
│   ├── unit/                 # mirrors src/ tree; per-area conftest.py
│   └── stakeholder/          # higher-level integration tests
├── docs/source/             # Sphinx docs (RTD); overview.rst, measurement_set/, image_data/, calibration/, notebooks
└── scripts/export_schema.py # CLI: export a dataset schema to JSON (used by `make schema-export`)
```

---

## Core Data Model

### Processing Set (DataTree)

A **Processing Set** is an `xarray.DataTree` whose **root node** carries `attrs["type"] == "processing_set"`. On disk it is a single `*.ps.zarr` Zarr store with consolidated metadata. Its immediate children are the **MS v4 nodes**.

```
ps_xdt  (root, attrs["type"]=="processing_set")          # accessor: .xr_ps
└── <ms_v4_name>  (MS v4 node)                            # accessor: .xr_ms
    ├── .dataset  ==  the MAIN correlated dataset         # VisibilityXds | SpectrumXds
    │                 attrs["type"] in {visibility, radiometer, spectrum}
    └── child DataTree nodes (sub-datasets, optional):
        antenna_xds, field_and_source_<group>_xds, pointing_xds,
        weather_xds, system_calibration_xds, gain_curve_xds,
        phase_calibration_xds, phased_array_xds
```

- **MS v4 node = the main dataset itself** (`ms_xdt.dataset` is the `VisibilityXds`/`SpectrumXds`). Sub-datasets are **child** nodes (accessed e.g. `ms_xdt.antenna_xds.dataset`).
- **`VisibilityXds`** (interferometers): main var `VISIBILITY` (complex64/128), dims `(time, baseline_id, frequency, polarization)`. `type` ∈ `{visibility, radiometer}`.
- **`SpectrumXds`** (single dish): main var `SPECTRUM` (float16/32/64, units Jy), dims `(time, antenna_name, frequency, polarization)`. `type == spectrum`. The converter makes one from an MSv2 with `FLOAT_DATA` (as `SPECTRUM`, no `UVW`); its `CORRECTED_DATA`/`MODEL_DATA`, which CASA writes as complex columns there too, become `VISIBILITY_CORRECTED`/`VISIBILITY_MODEL` holding their real part (float32 for CASA's Complex columns, float64 for DComplex ones; CASA's single-dish tasks use only that), taken in `conversion.py::build_partition` once `add_data_groups` has decided single dish (lazily: a numpy view, dask, or the streamed placeholder with `np.real` as its transform; still read as complex, so their streamed batches take twice the memory).
- Coords are **eager, lowercase snake_case**; data variables are **lazy, UPPER_SNAKE_CASE**.
- `time` and `frequency` always increase (`docs/source/conventions.rst`): the converter sorts frequencies; `open_msv2`, `open_asdm` and the CASA and FITS image readers reverse a decreasing axis on the fly and raise `NonMonotonicAxisError` (`_utils/list_and_array.py::is_decreasing`, a `ValueError`) for any other order, repeats included. Zarr reads do not check.
- `MSV4_SCHEMA_VERSION = "4.0.0"`. Required attrs on main: `observation_info`, `processor_info`, `data_groups`, `schema_version`, `creator`, `creation_date`.

**Data groups** (`attrs["data_groups"]`): a dict mapping a group name (a `base` group is mandatory) → `{correlated_data, flag, weight, uvw(visibility-only), field_and_source, description, date}`. Lets multiple correlated-data versions (e.g. `VISIBILITY` vs `VISIBILITY_CORRECTED`) coexist, each tied to its own flag/weight/uvw and a specific `field_and_source` child. `get_data_group_name(None)` → `"base"` if present else the first key. `check_dataset` (so also `check_datatree` and the schema-class constructors) checks every group of a `VisibilityXds`/`SpectrumXds` with `xradio.schema.info.check_data_groups`, registered in the private `xradio.schema.check._DATASET_CHECKS` by `measurement_set/schema.py`: the required `DataGroupDict` keys, and the variables that `correlated_data`, `flag`, `weight` and `uvw` name must exist and conform to their arrays; other keys (AstroVIPER's `weight_imaging`) are allowed and `field_and_source` is not resolved.

**On-disk node naming (no collisions):**
```
ms_v4_name = pathlib.Path(in_file).name.replace(".ms", "") + "_" + str(ms_v4_id)
```
where `ms_v4_id` is the **zero-padded** partition index (padded in `convert_msv2_to_processing_set`, joined in `conversion.py::_convert_and_write_partition`). Embedding the input-MS basename is what lets you append several distinct MSs into one PS without overwriting. ⚠ `.replace(".ms", "")` strips **every** literal `.ms` substring, not just the suffix.

### Image data model

An image is a **single `xr.Dataset`** (no DataTree), `attrs["type"] == "image_dataset"`. Multiple products live as separate UPPERCASE data vars: `SKY`, `POINT_SPREAD_FUNCTION`, `PRIMARY_BEAM`, `MASK`, `APERTURE`, `VISIBILITY`, ..., with versions named by suffix (`SKY_MODEL`, `SKY_RESIDUAL`, `FLAG_SKY_RESIDUAL`). Sky cubes use dims `(time, frequency, polarization, l, m)`; aperture/uv cubes `(time, frequency, polarization, u, v)`; `lmuv` images carry both. Beams: `BEAM_FIT_PARAMS_<TYPE>` with dim `beam_params_label = [major, minor, pa]`. Flags: boolean `FLAG_<TYPE>`, `True` = invalid pixel (CASA masks, where `True` = good, are inverted on read and write). Organized via `attrs["data_groups"]` (same mechanism as MS): each group maps roles (`sky`, `flag`, `point_spread_function`, `primary_beam`, `mask`, ...) to variable names.

- **Schema version:** `IMAGE_SCHEMA_VERSION` (`image/schema.py`) is the image counterpart of `MSV4_SCHEMA_VERSION`: `ImageXds` requires the `schema_version` attr; the `make_empty_*` factories and the CASA/FITS readers (so also the xarray engines) set the current version, the zarr writer stores whatever the dataset has, and the upgrade on read (`image/_util/legacy.py`) gives zarr stores without a version (or with an empty one) or with an older one the current version, and normalizes the current version written differently (with surrounding spaces); a newer or malformed one is kept, with a warning. `docs/source/conf.py` imports the constant for the `|IMAGE_SCHEMA_VERSION|` substitution (overview table, index), so a version bump changes only the constant.
- **Formal schema:** `xradio.image.schema.ImageXds` (dataset schema; not the `xradio.image.ImageXdsAccessor` accessor class, formerly `xradio.image.ImageXds`) with array and dict schemas, exported to `schemas/ImageXds.json`. `check_image(xds)` = `check_dataset` + data group roles + the `flag`/`beam_fit_params` references of images + beam labels; it does not check that a writer can store the dataset (non-uniform axes, icrs/hcrs/lsr spectral observers, polarization sets FITS cannot hold).
- **Conventions** (one translation table each in `image/_util/conventions.py`, which re-exports the spectral frame, epoch and polarization tables of `xradio.schema.measures` and `xradio.schema.polarization`; used by both readers, both writers and the factories): the frequency coordinate's `frame` holds the casacore name (`LSRK`, `BARY`, `TOPO`, `GEO`, `REST`, `LSRD`, `GALACTO`, `LGROUP`, `CMB`), `reference_frequency.attrs.observer` the schema vocabulary (`lsrk`, `BARY`, `gcrs`, ...), FITS `SPECSYS` its FITS name; polarization labels are kept in **canonical Jones order** (`I, Q, U, V`; `RR, RL, LR, LL`; `XX, XY, YX, YY`) in memory, so correlations map onto 2x2 Jones matrices: the FITS writer reorders the planes into a linear FITS `STOKES` axis, every reader (FITS, CASA, zarr) returns the canonical order (CASA images converted from FITS can store another one), the `make_empty_*` factories raise for another order and `check_image` reports it; `sub_type` uses casacore image types without spaces (`SpectralIndex`), written back in casacore's spelling; times are read through their `units`, `format` and `scale`.
- `l`/`m` are projection plane coordinates (pixel offset x cdelt; direction cosines for SIN), `u`/`v` are in wavelengths (`units: "lambda"`). Frequencies are in Hz; `frequency.attrs.channel_width` (as in MSv4) gives the width of a single-channel axis.
- **Polynomial terms (image schema 0.0.4, #661):** MT-MFS Taylor products put a polynomial dim in frequency's place: `frequency_polynomial` (n terms 0..n-1: SKY versions, their FLAGs, and PRIMARY_BEAM given by its Taylor terms) and `frequency_polynomial_moment` (2n-1 weighted moments: POINT_SPREAD_FUNCTION, VISIBILITY_NORMALIZATION); `time_polynomial` may replace `time` in those same five variables only. Such a variable has the type `<plain type>_polynomial` (`sky_polynomial`, `flag_polynomial`, `primary_beam_polynomial`, `point_spread_function_polynomial`, `visibility_normalization_polynomial`) and its own array schema (`SkyPolynomialArray`, ...), which shares a private base (`_SkyArrayBase`, ...) with the plain one; `ImageXds` declares e.g. `SKY: Dataof[SkyArray | SkyPolynomialArray]`, and the checker picks the schema by `type` (`xradio.schema.check._select_array_schema`; a schema with a free `type`, such as `PrimaryBeamArray`, takes every type the others do not fix). Data group roles take tuples of schemas (`DATA_GROUP_ROLE_SCHEMAS`). Their int coordinates carry `polynomial_type` ("taylor"), `reference_frequency` (or `reference_time`) and optional `channel_width` (or `integration_time`). `time` and `frequency` are therefore optional in `ImageXds`; `check_image` (`schema.py::_check_polynomial_dimensions`) requires one of each kind with its coordinate, terms numbered 0..n-1, 2n-1 moments for n terms, a one-channel `frequency` at the reference frequency, and one channel for `ALPHA`, `ALPHA_ERROR`, `BETA` (dims `(time, frequency, polarization, l, m)`, types `alpha`, `alpha_error`, `beta`, in no data group). MASK, BEAM_FIT_PARAMS and a frequency-resolved PRIMARY_BEAM keep `frequency` (one channel, or all channels). `make_empty_*(..., n_polynomial_terms=, n_time_polynomial_terms=)` add the coordinates and keep `time`/`frequency`. Zarr round-trips them; the CASA/FITS write plan (`_write_plan.py`) raises for an image with a polynomial dim, so `get_fits_header`/`get_wcs` do too; reading CASA `.ttN` sets into one variable is a later IO PR.

---

## Key Public APIs

### `xradio.measurement_set`

```python
convert_msv2_to_processing_set(
    in_file: str, out_file: str,
    partition_scheme: list | None = None,             # None = []; extra keys beyond mandatory DDI/pol/obs-mode split:
                                                      #   FIELD_ID, SCAN_NUMBER, STATE_ID, SOURCE_ID,
                                                      #   SUB_SCAN_NUMBER, ANTENNA1. [] = coarsest (use for OTF mosaics)
    partition_filter: Callable[[dict], bool] | None = None,  # predicate keeping matching partitions; RuntimeError if none
    main_chunksize: dict | float | None = None,       # dim->size dict OR target GiB float OR None: time-only chunks of
                                                      #   ~128 MiB (largest data var, >= 1 time step); {} = one chunk per var
    with_pointing: bool = True,
    pointing_chunksize: dict | float | None = None,
    pointing_interpolate / ephemeris_interpolate / phase_cal_interpolate / sys_cal_interpolate: bool = False,
    use_table_iter: bool = False,                     # DEPRECATED no-op (True emits a DeprecationWarning)
    compressor = zarr.codecs.BloscCodec(cname="lz4", clevel=5, shuffle="noshuffle"),  # Zarr v3 BytesBytesCodec; blosc-lz4 default (reads ~1.6x faster than zstd)
    add_reshaping_indices: bool = False,
    storage_backend: Literal["zarr","netcdf"] = "zarr",   # "netcdf" is NOT implemented
    parallel_mode: Literal["none","partition","time"] = "none",
    persistence_mode: str = "w-",                     # "w" overwrite | "w-" fail-if-exists (default) | "a" append
) -> None                                             # writes to <out_file>.ps.zarr (.ps.zarr appended if missing)
```
- `parallel_mode`: `none` serial; `partition` wraps each partition in `dask.delayed` then `dask.compute`; `time` requires **exactly one** partition (phased arrays) and, only with a `time` key in `main_chunksize`, reads the large MAIN columns lazily (one dask block per time chunk; any row order, missing/duplicated `(time, baseline)` rows give the `none` output). Without a `time` key (also the default `None`) `time` converts as `none` (streamed write) and logs a warning saying to pass `main_chunksize={"time": n}`. `time` still fails at write time on a column with undefined or variable-shape cells, which `none`/`partition` skip. Unrecognized values are coerced to `none` with a warning.
- **`main_chunksize=None`** (`conversion.py::default_main_chunksize`): chunks along time only, ~128 MiB (`DEFAULT_MAIN_CHUNK_BYTES`) of the largest data variable, at least one time step. Only a time step over the Blosc limit (2 GiB) also splits frequency, then baseline, with a WARNING (the streamed write still holds one whole time step per batch). `main_chunksize={}` gives the former default (one chunk per variable, fails over 2 GiB with Blosc).
- **Streamed write** (`_utils/_msv2/stream_write.py`; `none`, `partition`, and `time` without a `time` key): the MAIN data variables are lazy placeholders (`deferred_placeholder`, raise if computed); `DataTree.to_zarr(compute=False, consolidated=False)` writes all metadata and the other variables, then `write_deferred_variables` fills one variable at a time in batches of whole time chunks (`STREAM_BATCH_BYTES` = 128 MiB, at least one time chunk, so one time step when a step is larger; up to 8x for fragmenting row orders), byte-identical to one `to_zarr`. The MSv4's consolidated metadata is written last (`consolidate_msv4`): an interrupted write leaves an MSv4 that opens with a warning (fails with `consolidated=True`) and that a new PS root (mode `w`/`w-`) does not list; in mode `a`, re-converting an existing MSv4 name, the PS root still lists it (as on main). Partitions whose data variables are <= 1/4 batch are read whole and written by one `to_zarr`. A column read failing mid-write (`DeferredReadError`) or zarr metadata the batch writer cannot apply (`DeferredEncodingError`) removes the MSv4 (`discard_msv4`, also URLs via fsspec) and `convert_and_write_partition` converts the partition again (without that column / without streaming; `w-` becomes `w` only when the failed attempt created the MSv4, so a pre-existing MSv4 is never overwritten).

```python
estimate_conversion_memory_and_cores(in_file, partition_scheme=[]) -> (max_GiB, max_cores, suggested_cores)
# max_cores == number of partitions; suggested_cores == ceil(max_cores/4). Under-accounts for sub-xds memory.

open_processing_set(ps_store, scan_intents=None, array_backend="dask") -> xr.DataTree
# LAZY (metadata only; dask-backed). array_backend "dask" (chunks={}) | "xarray" (chunks=None); else ValueError.
# scan_intents filters MS v4s via .xr_ps.query(). Supports s3:// (via s3fs).

open_msv2(ms_path, scan_intents=None, array_backend="dask", **engine_kwargs) -> xr.DataTree
# = xr.open_datatree(ms_path, engine=MSv2BackendEntrypoint, chunks={} | None, **engine_kwargs): the PS that
# convert_msv2_to_processing_set would write, opened as open_processing_set opens it, WITHOUT converting.
# engine_kwargs: partition_scheme, partition_filter, main_chunksize, with_pointing, pointing_chunksize,
# *_interpolate (as the converter), drop_variables, skip_columns (MAIN columns treated as unreadable, as the
# converter treats a failed read), partition_cache ("auto"|"read"|"rebuild"|"off", default
# $XRADIO_MSV2_PARTITION_CACHE or "auto"), on_partition_error ("skip" default | "raise").
# Errors exported by xradio.measurement_set: MSv2ChangedError, MSv2ReadError, PartitionCacheWarning.
remove_msv2_partition_cache(ms_path) -> bool   # removes the MAIN keyword, then the XRADIO_PARTITIONS sub-table (xradio's only)

load_processing_set(ps_store, sel_parms=None, data_group_name=None,
                    include_variables=None, drop_variables=None, load_sub_datasets=True) -> xr.DataTree
# EAGER (.load() into memory). sel_parms maps ms_v4_name -> isel slice dict.
# load_sub_datasets=False deletes child nodes whose name contains "xds".
```

**`ProcessingSetXdt` — root accessor `.xr_ps`** (guards `attrs["type"]=="processing_set"`, else `InvalidAccessorLocation`):
```python
ps_xdt.xr_ps.summary(data_group_name=None, first_columns=None) -> pandas.DataFrame
#   columns: name, scan_intents, shape, polarization, spw_name, field/source/line names,
#            field_coords, frequencies, *_UID, start/end_frequency  (cached on .meta)
ps_xdt.xr_ps.query(string_exact_match=True, query=None, **col_filters) -> xr.DataTree  # filter MS v4s
ps_xdt.xr_ps.get_ms_xdt()            # returns the single child MS v4 (asserts exactly one)
ps_xdt.xr_ps.get_max_dims() / get_freq_axis() / get_combined_antenna_xds()
ps_xdt.xr_ps.get_combined_field_and_source_xds(data_group_name="base")
ps_xdt.xr_ps.plot_phase_centers() / plot_antenna_positions() / plot_antenna_positions_2d()
```
> ⚠ There is **no** `sel` / `get` / `to_store` method on `.xr_ps`. Filter with `query()`; persist with the standard `DataTree.to_zarr`.

**`MeasurementSetXdt` — per-MS v4 accessor `.xr_ms`** (guards `type` ∈ `{visibility, spectrum, radiometer}`):
```python
ms_xdt.xr_ms.sel(indexers=None, ..., data_group_name=..., **kw) -> xr.DataTree   # xarray label sel + group select
ms_xdt.xr_ms.get_field_and_source_xds(data_group_name=None) -> xr.Dataset
ms_xdt.xr_ms.get_partition_info(data_group_name=None) -> dict
ms_xdt.xr_ms.add_data_group(new_data_group_name, new_data_group={}, data_group_dv_shared_with=None) -> xr.DataTree
ms_xdt.xr_ms.delete_data_variables(variables: list[str]) -> xr.DataTree
```

### `xradio.image`

```python
open_image(store, chunks=None, verbose=False, do_sky_coords=True, selection=None, compute_mask=True) -> xr.Dataset
#   LAZY (dask). Reads CASA / FITS / Zarr; store is a path, a dict {image_type: path} or a list of paths
#   (image types detected from the names: the last dot token when it names a role, else the role
#   substrings xradio 1.2.4 used, e.g. target_psf.im; outputs of a multi data group write all end in
#   .sky, so reopen them with a dict). chunks: CASA/FITS only. selection: zarr only (an int keeps
#   the dim). compute_mask: FITS only. FITS and zarr need no casacore. Zarr stores written by
#   xradio <= 1.2.3, or without schema_version or with an older one, are upgraded on read
#   (image/_util/legacy.py). NOTE: open_image, not read_image.
load_image(store, block_des=None, do_sky_coords=True) -> xr.Dataset    # CASA & Zarr only (NOT FITS); CASA pixels read EAGERLY, zarr stays LAZY (dask, like open_image(selection=...)); for CASA images, frequency indices refer to the increasing axis
write_image(xds, imagename, out_format="casa", overwrite=False, chunks=None, shards=None, compressor=<Blosc zstd 5, shuffle>) -> list[str]  # "casa" | "fits" | "zarr"; the paths written
#   zarr only: chunks / shards = {dim: length} for every data variable; -1 = whole axis, None/0 raise. A dim missing from
#   chunks is one chunk, from shards is not sharded (shard = chunk); shards need chunks, multiples of them.
#   compressor = BytesBytesCodec (default Blosc zstd clevel 5 with byte shuffle, None = uncompressed).
#   Dask chunks not on chunk (shard) boundaries are rechunked with an INFO log; the 0.95 GiB guard checks the zarr chunk.
make_empty_sky_image(phase_center, image_size, cell_size, frequency_coords, pol_coords, time_coords, ...) -> xr.Dataset
make_empty_aperture_image(...) -> xr.Dataset
make_empty_lmuv_image(...) -> xr.Dataset      # carries BOTH lm and uv coords
#   make_empty_* datasets have type "image_dataset", schema_version IMAGE_SCHEMA_VERSION and an empty "base" data group.
check_image(xds) -> SchemaIssues               # image schema check (also xradio.image.schema.check_image)
# accessor: img_xds.xr_img.sel(... data_group_name=...) / add_data_group / delete_data_variables /
#           get_lm_cell_size / add_uv_coordinates / get_uv_in_lambda(freq) / get_reference_pixel_indices /
#           get_fits_header(data_group_name=None, role="sky", time=0) / get_wcs(..., celestial=True)
#   get_fits_header = the primary header write_image(xds.isel(time=[time]), out_format="fits") writes (same code,
#   image/_util/fits.py::_planned_fits_header); get_wcs = astropy WCS of it: celestial array_shape (m, l), so
#   transpose (l, m) planes, never flip; celestial=False adds STOKES (file order: RR, LL, RL, LR) and FREQ, no time
#   axis (DATE-OBS/MJD-OBS); I,Q,V and other non-FITS images get only the celestial WCS. Both plan the whole
#   dataset as write_image does, so a dataset write_image cannot plan gets neither; the header and the full WCS
#   also need the header of every image (write_image builds them all first) and log the warnings of each (not
#   those of the plan), the celestial WCS does not. The pixel and STOKES orders are documented in
#   docs/source/conventions.rst ("Sky image pixels and FITS WCS").
xr.open_dataset(path, engine="xradio_casa_image" | "xradio_fits_image", chunks=..., image_type=...,
                image_chunks=..., drop_variables=...)   # engines also inferred from the path
```

- **`write_image` outputs:** zarr writes the whole dataset to one store with the extension `.img.zarr` (as processing sets have `.ps.zarr`): a name ending in `.img.zarr` (any case) is kept, a bare `.zarr` is replaced (`out.zarr` gives `out.img.zarr`), any other name gets `.img.zarr` appended (only the end of the name counts: `out.ps.zarr` gives `out.ps.img.zarr`), and a changed name is logged (info, once the overwrite check passed) plus a warning when a path with the given name exists (it is never replaced, also not with `overwrite=True`, so code that still opens the given name would silently read a leftover old store). `write_image` returns the list of paths it wrote (zarr: the store; CASA/FITS: `imagename` or every output of a multi-image write; `~` expanded), so callers that write into a store after `write_image` (AstroVIPER's feather, image_cube_single_field and moments drivers) must use the returned path or pass `.img.zarr` names. CASA and FITS images hold one image each: every data variable that is an image of some data group is written once; a sky image carries its data group's flags and beam fit parameters, a point spread function its beam fit parameters (`_write_plan.COMPANION_ROLES`), and other variables (for example `FLAG_PRIMARY_BEAM`) are skipped with a warning. One image is written to `imagename`; several to `<imagename>.<g1>...<gn>.<role>`, where `g1..gn` are, in data group order, all data groups whose `<role>` refers to the variable (`out.base.sky`, `out.dirty.residual.primary_beam`); for FITS a `.fits` extension stays last (`img.fits` gives `img.base.sky.fits`). FITS holds only sky plane images, in the fk4, fk5 or icrs (`RA`/`DEC` axes) or galactic (`GLON`/`GLAT`) frame (`xds_to_fits._DIRECTION_AXIS_TYPES`; the FITS reader reads both back); CASA skips the normalization images (no l/m or u/v) with a warning. The CASA and FITS writers raise for non-uniform frequency, l/m or u/v axes. Both compute the pixels region by region (whole dask chunks) through `image/_util/_blocks.py::RegionReader`, which materializes the task graph once and runs batches of regions (up to `BATCH_BYTES`) on the active dask scheduler from culled subgraphs: never call `dask.compute` per region (that culls the whole graph each time, quadratic in the number of chunks). Errors name the dataset variable, not the internal SKY/APERTURE (`_write_plan.naming_the_variable`).
- **Staged writes** (`image/_util/_write_plan.py`): every output path (for zarr, the `.img.zarr` name) is planned first; with `overwrite=False` any existing output raises `FileExistsError` before anything is written. Outputs are written into a hidden sibling `.<name>.<random>.writing` directory and moved into place only after all succeeded (existing outputs replaced only with `overwrite=True`; other files, such as outputs of earlier writes with other names, are left alone). On failure the staging directory is removed and nothing at the target changes, so a lazily opened image can be written back onto its own path. `~` is expanded and missing parent directories are created.
- **xarray backends:** the entry points live in the light top level module `_xradio_xarray_backends` (`src/_xradio_xarray_backends.py`, outside the `xradio` package: it imports only `os` and `xarray.backends`, so engine-less `xr.open_dataset` calls import neither xradio, whose `__init__` imports zarr and sets zarr warning filters, nor xradio.image); the FITS engine claims files whose primary HDU holds an image; the implementation is `xradio.image.backends.open_image_dataset`: lazily indexed `BackendArray`s that read only the needed planes (one-plane read blocks, `encoding["preferred_chunks"]`), plus `image_type`, `image_chunks` and `drop_variables` parameters. Each engine opens only its own format.

### `xradio.schema`
```python
check_dataset(ds, schema, allow_superflous_dims=frozenset()) -> SchemaIssues   # .expect() raises iff issues
check_array(arr, schema) -> SchemaIssues       # dims order-sensitive
check_dict(d, schema) -> SchemaIssues
check_datatree(dt) -> SchemaIssues             # dispatches per-node via attrs["type"] (incl. "image_dataset")
@schema_checked                                # validate annotated params/return
# Define schemas with @xarray_dataarray_schema / @xarray_dataset_schema / @dict_schema + Data/Coord/Attr annotations.
# Shared measure schemas (TimeArray, SpectralCoordArray, SkyCoordArray, ...) live in xradio.schema.measures.
# Shared dimensions and the polarization vocabulary live in xradio.schema.dimensions and xradio.schema.polarization.
# Shared bases (frozen dataclasses, not schemas) live in xradio.schema.coordinates, .info and .measures. A schema
# class derives from one, base fields first; the field docstrings of the bases MSv4 derives from are the MSv4 text
# (they feed the MSv4 JSON); attribute-only array bases start with `_: KW_ONLY` (data stays the first positional
# parameter); dict bases never use KW_ONLY (get_data_group_keys reads get_type_hints). A class stays standalone where
# a base would change it: MSv4 DataGroupDict, VisibilityXds and SpectrumXds do not derive from GenericDataGroupDict /
# SchemaVersionAttrs, whose fields would come first and reorder their constructor parameters, data group keys and
# JSON attributes.
```

---

## Common Workflows

**Convert one MSv2 → Processing Set, then open & summarize:**
```python
import xarray as xr
import xradio  # registers .xr_ps / .xr_ms / .xr_img accessors
from xradio.measurement_set import (
    estimate_conversion_memory_and_cores,
    convert_msv2_to_processing_set,
    open_processing_set,
)
import toolviper

msv2_name = "Antennae_North.cal.lsrk.split.ms"
mem, max_cores, suggested_cores = estimate_conversion_memory_and_cores(msv2_name)
viper_client = toolviper.dask.local_client(
    cores=suggested_cores
)  # size the Dask client

convert_msv2_to_processing_set(
    in_file=msv2_name,
    out_file="Antennae_North.cal.lsrk.split.ps.zarr",
    persistence_mode="w",
    parallel_mode="partition",
)

ps_xdt = open_processing_set("Antennae_North.cal.lsrk.split.ps.zarr")
ps_xdt.xr_ps.summary()  # -> pandas.DataFrame; 'name' column gives MS v4 names
```

**Convert MULTIPLE MSv2 into a single PS (append with `persistence_mode="a"`):**
```python
from xradio.measurement_set import convert_msv2_to_processing_set, open_processing_set

msv2_list = ["small_lofar.ms", "AA2-Mid-sim_00000.ms"]
outfile = "combined_lofar_aa2.ps.zarr"
for msv2 in msv2_list:
    convert_msv2_to_processing_set(
        in_file=msv2,
        out_file=outfile,
        parallel_mode="partition",
        persistence_mode="a",
    )

ps = open_processing_set(outfile)
ps.xr_ps.summary()
```

**Explore / select / compute:**
```python
sub = ps_xdt.xr_ps.query(field_name=[...], scan_name=["17"])  # subset PS
ms_xdt = ps_xdt.xr_ps.query(execution_block_UID="uid://...").xr_ps.get_ms_xdt()
cor_xds = ms_xdt.dataset  # the VisibilityXds / SpectrumXds
antenna_xds = ms_xdt.antenna_xds.dataset  # a sub-dataset
ms_xdt.isel(frequency=slice(1, 4))  # standard xarray still works
ms_xdt.dataset.VISIBILITY.max().compute()
```

---

## Conversion Internals (brief)

- **Partitioning** (`_utils/_msv2/partition_queries.py::create_partitions_with_main_rows`): reads the MAIN key columns + FIELD/SOURCE/STATE subtables once into a pandas DataFrame and groupby-aggregates into a list of partition dicts; it also returns every partition's MAIN rows as row runs (`MainRowRuns`, one vectorized group-by: the rows `create_taql_query_where` would select), passed to each `convert_and_write_partition`. **Mandatory split keys** are always prepended (`_create_partitions`): `[DATA_DESC_ID, OBS_MODE, OBSERVATION_ID, EPHEMERIS_ID]` → data description (= spectral window + polarization setup) and observation mode are always split. User keys appended: `FIELD_ID, SCAN_NUMBER, STATE_ID, SOURCE_ID, SUB_SCAN_NUMBER, ANTENNA1`. Keys absent from the data are dropped before groupby.
- **`parallel_mode` dispatch** (`convert_msv2_to_processing_set.py`): `partition` wraps each `convert_and_write_partition` in `dask.delayed`, then `dask.compute(delayed_list)`. `time` hard-asserts `len(partitions)==1`.
- **Per-partition conversion** (`_utils/_msv2/conversion.py::convert_and_write_partition`, a retrying wrapper with the signature of `_convert_and_write_partition`): **no TaQL per partition on MAIN** (`create_taql_query_where` only builds the `taql_where` string kept in `partition_info`): opens the base MAIN table with the partition's row runs (`open_partition_main_table` → `_tables/read_rows.py::MainTableRows`); reshapes the rows into the dense `(time, baseline_id, frequency, polarization)` grid via `tidxs`/`bidxs` (`calc_indx_for_row_split`); reads every column with `read_rows_to_grid` (ascending rows in one pass, bounded `getcolnp`/`getcolslicenp` calls of <= 2**26 elements and >= a few MiB each, scattered rows through a <= 16 MiB temporary, never the whole column; the arcae shim has no `getcolslicenp`/`selectrows`, so it reads with bounded `getcol` calls, those of one run of rows straight into their cells); assembles the MSv4 tree, the main xds and its sub-xds child nodes made and attached at once (`xarray_helpers.datatree_from_datasets`); applies `default_main_chunksize` (or `main_chunksize`) + `add_encoding`; writes `out_file/<ms_v4_name>` (streamed write, or one `to_zarr`, see above).
- **Sub-table cache** (`_tables/subtable_cache.py`): one `SubtableCache` per conversion, shared by its partitions: POINTING read once and selected per partition in numpy (`_tables/read_pointing.py`), sorted time columns for the time-range projections, memoized `load_generic_table` results of sub-tables loaded with identical arguments (bounded LRU, deep copies; `MEMOIZED_TABLES`, FIELD too, keyed by its selection of fields (`rows`); `get_observation_info` loads OBSERVATION with `create_observation_info`'s arguments), the table attributes of `extract_table_attributes` (MAIN, read from the MAIN table `build_partition` opened, and POINTING), the antenna_xds and weather_xds of the partitions of the same antennas, feeds, spectral window and polarizations (`build_partition`, `_memoized_build`: built once if 2 or more partitions use the cache; each partition takes a `copy.deepcopy` of the pair, so the station positions its weather_xds shares with its antenna_xds stay shared), and small sub-tables read whole once (`read_subtable_rows`: at most `SUBTABLE_SELECT_MAX_ROWS` rows, `_MAX_ROW_CELLS` cells read with `tables.row()` and `_MAX_BYTES`, decided from the column descriptions and cell shapes before any value is read; without TaQL, one `getcol` of every whole column not read with `tables.row()`; not POINTING with rows or MS-like tables; WEATHER with the `ANTENNA_ID` of the TaQL read, importasdm's `NS_WX_STATION_ID`), from which `_load_selected_rows` selects in memory the rows of a `load_generic_table` selection (`rows=` row numbers, `select=` values of integer columns; without a `taql_where`, else ANDed to it in TaQL; `ANTENNA_ID` is the column of `_antenna_id_column` in both). Pickled to dask workers as a token: the copies in one process share one state, kept 30 s after the last task (at most 2). Output identical to the uncached reads; the MS must not change during a conversion.
- **Finalize** (`convert_msv2_to_processing_set.py`): reopens root, sets `attrs["type"]="processing_set"`, calls `zarr.consolidate_metadata(...)`, after the last partition: the PS root of an interrupted conversion lists none of its new MSv4s.
- **casacore read path**: every table-touching module imports `tables` (and `images`/`coordinates` for image IO) from `xradio._utils._casacore.backend` (arcae). The arcae shim (`_utils/_casacore/casacore_from_arcae.py`) emulates the python-casacore `tables` API: keywords come from `tabledesc()["_keywords_"]` (casacore JsonOut, which writes 16 significant digits for doubles and 7 for floats, ska-sa/arcae#252; NUL padding stripped), and TaQL (`Table.from_taql`, always bound to the open handle via `$1`) covers whole-cell tiled writes (helper-table `UPDATE ... SET col = t2.X`), `CREATE TABLE`, keyword writes (`SET KEYWORD` literals with a JSON `COPY KEYWORD` fallback for `*0`-style field names), table copies and column drops. Cell slices (`getcellslice`/`putcellslice`, including `TiledCellStMan` columns and strides) go through arcae's single-row `getcol`/`putcol` indexing (arcae>=0.5.7; ska-sa/arcae#233). Reads of start/stop slices of every cell axis go straight into a numpy array (`table._getcol_into`, arcae `getcol(result=)`; the slices as index arrays, read-only views of `_INDICES`: arcae copies the indices of a slice without the GIL, a hand-off under threads), which skips arcae's arrow conversion and its re-read of the column description; arcae skips undefined cells there, so the first value of every cell (its first 8 bytes, of a larger value) is set to a marker (`_UNREAD`) first, and a cell that still holds it, or an arcae error, sends the read to the plain path (which raises as before, or reads a value that has the marker's bytes). casacore errors of TaQL statements and of opening or creating tables (`pyarrow.ArrowInvalid` since arcae 0.5.8) are raised as `RuntimeError`, as in python-casacore. CASA images (`_utils/_casacore/images_from_arcae.py`) are plain tables: pixels in a single-cell `TiledCellStMan` `map` column, metadata in table keywords; lonpole/latpole are recomputed via astropy/wcslib like casacore's restore does. The arcae shim has no in-place reads (`getcolslicenp`/`selectrows`); it reads cell slices of row ranges (`getcolslice`) and of row arrays (`getcolrows(col, rows, blc, trc)`). Tables open read-only (`lockoptions={"option":"usernoread"}`, `ack=False`). `load_generic_table` always injects a TaQL exclusion of `SOURCE_MODEL` (frequently corrupted). The MS test-data generator (`xradio.testing.measurement_set.msv2_io`) builds MSv2 files via arcae's `ms_from_descriptor`/`ms_descriptor` (exposed as `default_ms`/`required_ms_desc`/… on the backend module).

---

## MSv2 xarray engine (`xradio_msv2`)

`xr.open_datatree(ms, engine="xradio_msv2", chunks={})` (or `open_msv2`) gives the processing set that `convert_msv2_to_processing_set(ms, ...)` would write, opened with `open_processing_set`, without converting: same node names, variables, values, attributes (build dates aside), and under `chunks={}` the converter's dask chunks of the main data variables. Non-monotonic frequencies are the exception: the converter sorts distinct ones (`build_partition(sort_frequency=True)`), the engine raises `NonMonotonicAxisError`, whatever `on_partition_error`. Pass the engine **class** (`_xradio_xarray_backends.MSv2BackendEntrypoint`) where entry points are not installed (editable installs before a reinstall, the zinc env).

- **Files** (`_utils/_msv2/` unless noted):
  - `src/_xradio_xarray_backends.py::MSv2BackendEntrypoint`: the light entry class (stdlib + `xarray.backends`); `_is_measurement_set` guess (`table.info` type, or an empty type with the ANTENNA/DATA_DESCRIPTION/POLARIZATION/SPECTRAL_WINDOW sub-tables); imports the reader only on open.
  - `backend_open.py::open_msv2_tree`: the driver (scheme validation, `keys_token` before the partitions are computed (open-time checks only), an open token per tree (`uuid4`, `PartitionIndex.open_token`: the reads of the tree share the kept MAIN, its row indexes (`INDEX_MEMO`) and its bands; excluded from the `TREE_MEMO` key, so copies keep it), partitions from `partition_cache`, `partition_filter` with the converter's numbering, one node per partition, `on_partition_error`, the >1,000-partition warning, `verify_partition_rows` for partitions from the cache and for partitions computed while the MS may have changed (`keys_token` differs), one retry with recomputed partitions on `StalePartitionsError`; `TREE_MEMO`: with "auto"/"read", a copy (as `copy.deepcopy` makes it: deep copies of the datasets of its nodes kept, with one memo so that values shared by nodes stay shared, the attrs and encodings of index coordinates deep-copied too (xarray copies those shallowly: their nested values would be shared by the tree, the kept copy and every later copy) (`_node_copies`), every copy built root down from new deep copies of them (`xarray_helpers.datatree_from_datasets`, equal to `DataTree.from_dict`: every node copied and aligned once); `MSv2BackendArray.__deepcopy__` returns the array: lazy arrays shared) of the tree of an earlier open with the same options and selected partitions while `table_lock_file.ms_tables_state` (every table under the MS) is that of its open; kept only when the state is the same after the build and every partition opened, at most 8 trees of 1,000 MSv4s in all; cleared after every `_msv2` test by the conftest).
  - `backend_partition.py::open_partition`: `conversion.build_partition(..., defer_main_columns=True, main_table=...)` (MAIN opened once by `_build_tree` for the partitions of an open, not with casatools; which reads no value of the MAIN data columns: a column's dtype comes from its description, `_partition_cell_shape_and_dtype`, shared with the converter; only a column of another value type than boolean, integer, float or complex has the cell of the partition's first row read, which with tiled storage loads its tiles), then the placeholders swapped for lazy arrays (the channels of a decreasing-frequency SPW read into increasing frequency, `reverse_channels`: values and Dask blocks are C-contiguous, not reversed views; not variables constant along frequency), `preferred_chunks` from the converter's encoding, the node made root down from the datasets of the build (`BuiltPartition.datasets`: their tree, `BuiltPartition.ms_xdt`, which the converter writes, is made only when used) (`xarray_helpers.datatree_from_datasets`; `_build_tree` attaches the nodes of all partitions at once: setting the dataset of a node of a tree, or a node in a tree, copies or checks its subtree again), `drop_variables`.
  - `backend_arrays.py`: the lazy arrays of the main data variables, `MSv2MainColumnArray` (OUTER indexing: only the rows of the selected times and baselines are read) and `OnesArray` (WEIGHT=1), and their row index, `PartitionIndex`. The arrays' base class, `MSv2BackendArray`, is adapted from the ASDM backend's (BASIC indexing there; TODO: unify once both are merged).
    - **Whole-cell reads:** with the converter's `read_grid`, in time sub-blocks of <= 128 MiB. A selection of ranges in the stored dtype is read straight into the result, its cells without a row padded; other selections are taken from the sub-block with `take_from_block`. Gaps of other partitions' rows are bridged only in a column of one cell shape (`one_cell_shape`, `tiling.bridge`).
    - **Channel-sliced reads:** on tables with sliced reads (`has_sliced_reads`: python-casacore and the arcae shim, not casatools), only the selection's range of channels and range of polarizations is read (`_cell_ranges`, `read_rows_to_grid(chan=..., pol=...)`). This holds for `CHANNEL_SLICED_COLUMNS` (values as read, or their real part: single-dish `CORRECTED_DATA`/`MODEL_DATA`) whose 2-D cells are in tiles of channels, tiles of all the channels too. The tiling comes from `channel_tiling`, from the hypercubes at open, kept in the array's `ColumnTiling` and pickled with it.
    - **Sliced-read details:** with arcae, one run of rows of at most `GETCOL_MAX_BYTES` is read with one `getcolrows` call, without the planning of `read_rows_to_grid` (`_read_run`). A range of fewer polarizations is read with all of them, and taken in numpy, when the tiles hold them all (`tiles_hold_all_polarizations`, `tiling.all_pols`, `read_rows_to_grid(cell_pols=)`): casacore copies a narrower range value by value, several times slower.
    - **Tile caches:** with python-casacore, a channel-sliced read sets the `setmaxcachesize` bound of the column's data manager, whose one tile cache serves all its columns, while it reads. The last such read of a column of that data manager sets the previous maximum back (`TILE_CACHE_BOUNDS`, keyed by MS and data manager name: `tiling.dm_name`, from `ColumnStorage.dm_name` at open; shared by every MAIN handle of the process). arcae bounds its tile caches itself, 128 MiB by default; a kept MAIN has its own bound (below).
    - **Repeated weights:** a weight that the converter repeats along frequency (`frequency_constant`: from WEIGHT or SIGMA) is a `repeated` array. It is converted for one channel (`postprocess_main_column` with `main_sizes={"frequency": 1}`) and repeated for the selected channels by `repeat_channels`, which copies each cell's polarizations as one item (np.repeat holds the GIL). With a kept MAIN (arcae), the converted cells of a block of times and baselines are shared through `SHARED_BANDS` by the reads of its channel and polarization chunks (`_read_repeated`). Only a block of at least as many (time, baseline) cells as channels is shared: else the flags of its band, which count toward the bound (one per channel and polarization of the values left, and one per channel), could outweigh its values.
    - **Weight checks:** WEIGHT from a WEIGHT_SPECTRUM that only a read can check (`verified` False) first checks the cell shapes of the whole partition, once per tree and column in a process while they are readable (`WEIGHT_SPECTRUM_CHECKED`, by `memo_key`).
    - **Shared bands (arcae):** only where the tiles hold every polarization (`tiling.all_pols`), with a kept MAIN, for one run of consecutive rows, and while the store's bound is not 0 (`_shares_bands`, `_read_cells`). A read of part of a band of tiles (a run of rows, the channels of a tile, every polarization), such as a chunk of channels across tiles or of fewer polarizations, reads the band whole. The reads of its other values take theirs from it (`SHARED_BANDS`, `_read_shared`, `read_run_cells`). A read reads each band that it claims, as the first read that needs it, in a call of its own if the band holds `SHARED_BAND_CALL_BYTES` (1 MiB) or more; it reads the smaller ones with its other channels and keeps them as copies. With tiles of every channel, a band is shared only by a read of a run of at most a quarter of the partition's rows and `GETCOL_MAX_BYTES`, and not by a read of every channel, nor of fewer than an eighth of the channels unless they are the MSv4's last ones (`_shares_bands`).
    - **Shared-band store:** the bands kept and in flight stay within `XRADIO_MSV2_SHARED_BANDS_MIB` (default 256); a band without room is not kept, and its reads read their own values. A band is dropped once every value was needed by a read (`claim`). Before that it is dropped only to make room, when idle for `SHARED_BAND_IDLE_S` or when every channel was needed since it was kept or since the reads of a round took every channel (`fresh`), and by a timer when idle. The values that no read needed yet of bands not kept are recorded, at most 4096 bands and an eighth of the bound. Keyed by partition, open token, column, rows and band.
    - **Kept MAIN (arcae):** reads use MAIN kept open (`KEPT_MAIN`), one handle per tree, keyed by the path of the MS and the open token of the tree whose reads use it; trees of one MS read at once keep their own. A handle is never compared with the MS on disk: its `nrows()` is not synchronized, so it has the rows it had when it was opened, and after a write one result may hold values from before the write, from the tiles in its caches, next to values as written, depending on the chunks and on what the process read before. It has `XRADIO_ARCAE_NINSTANCES` instances, default 2, with `XRADIO_ARCAE_CACHE_MIB` MiB of tile cache per instance and storage manager, default 256: arcae's 128 holds too few tiles of all the channels of a band of rows.
    - **Kept MAIN, other backends:** not with python-casacore, where a handle kept on its one table object per table would keep the write lock and the writable state that a writer of the process leaves on it, nor with casatools: they open and close MAIN per read.
    - **Kept MAIN closing:** the open of the MS closes the handles of the other trees of the MS that no read uses, also when it does not open MAIN ahead (`opened_ahead`, `_retire_other_trees`; their next read opens one again). A read that opens a handle for its tree (`_add`) closes them too, but keeps the most recently used of them (`KEPT_MAIN_OTHER_TREES`, 1), however long ago it was read, so trees read in turn keep their handles. So a process, also a dask or multiprocessing worker that reads trees it did not open, keeps two handles per MS (one after an open of the MS), or one per tree of it read at once. A handle is also closed after a failed read, beyond 8 handles (the least recently used) and at exit. A read that cannot open MAIN closes those that no read uses and reads with a table of its own.
    - **Kept MAIN locking:** handles are opened, warmed and closed outside the store's lock, which guards its entries. The entry of a handle is added without a table. The reads of the tree that come while it is opened wait for its open (`_KeptMain.opening`, a lock, as an interrupt can leave the Condition of an Event locked), and those of other handles go on. They read with tables of their own if the open fails, and the entry is dropped then; also if the read that adds it raises before the open ends (on an interrupt, say), or if a read waits for the open longer than `KEPT_MAIN_WAIT_S` (60 s). A handle retired while reads use it or while it is opened is closed when the last of them ends.
    - **Reads that open MAIN:** such a read checks MAIN's nrows (else `MSv2ChangedError`). With arcae, that is the first read of a tree in a process that did not open the MS (a worker), the first read after its kept handle was closed, and, in place of a kept handle that no such read opened, the first read of arrays restored from a pickle (`PartitionIndex.restored`: a task pickled and run in the process that opened the MS, as AstroVIPER's tests and dask.distributed with threads run them). The open opens one for the reads of its own process (`opened_ahead`).
    - **Changes after the open:** nothing else of the MS on disk is looked at, as with xarray-ms: xradio reads no lock file and checks no row against the index. A write after the open is not seen by the reads of its tree, or only in part. Only a new tree is sure to read the MS as written: a new open builds one with a new token, whose reads open MAIN afresh. But a `TREE_MEMO` copy, with "auto"/"read" while `ms_tables_state` (lock files and file stats) is unchanged, shares the token and the kept MAIN of its tree; "rebuild" and "off" build a new tree every time.
    - **Row index:** `PartitionIndex` holds the row runs, a blake2b token of the time/baseline grid and the open token. The per-row index is in `INDEX_MEMO`, by tree: `memo_key` has the open token, so that the index a process made for an earlier tree is never taken for a later one, whose open may have found the rows in another order (e.g. reordered in place). The key is made once per instance and not pickled. The index is seeded at open, in place of the entries of the partition's earlier trees (`supersede`: their reads rebuild theirs), and rebuilt with `calc_indx_for_row_split` elsewhere, under 64 striped rebuild locks. A process that reads trees it did not open, as a worker, keeps one per tree it reads until evicted.
    - **Read plans:** the rows of a range of times and a range of baselines and their plan (`PartitionIndex.read_plan`: `select_outer`, `make_row_grid_plan`, the cells without a row) are kept, read-only, by the index entry for the reads of the other channel and polarization blocks and columns, at most `READ_PLANS_MAX_FACTOR` times the entry's bytes. The bound of `INDEX_MEMO` counts the index arrays, not their read plans.
    - **Tests:** the conftest of `_msv2` clears `SHARED_BANDS` after every test, and closes the kept MAIN tables.
  - `backend_pointing.py`: the lazy `pointing_xds` (`read_pointing_index`: TIME/ANTENNA_ID of any number of rows, the cell shapes of every array column whose description does not fix them (`_scan_cell_shapes`: `getcolshapestring` in chunks, no values; `ColumnShapes`: the common shape, and the rows of other shapes or without a value with their shapes, `odd_rows`) and one cell per data column read at open; the scan is kept in memory (`POINTING_INDEX_MEMO`), never stored in the MS; a scan stored in the MS (a row of `XRADIO_PARTITIONS` with `SCHEME_KEY` `partition_cache.POINTING_SHAPES_KEY`, the POINTING fingerprint; `open_pointing_index`) is reused by "auto"/"read" while the POINTING fingerprint is unchanged; a table without rows is not read (`NO_ROWS`, from its fingerprint: no pointing_xds, as with the converter); values read per selection with the converter's selection, first-row dedup and `pivot_time_antenna` (rows not checked against the table: xradio reads no lock file on a read; stored cell shapes taken on an index re-read only if the token of their fingerprint is the open's); partitions whose rows include `odd_rows`: `partition_layout` describes the converter's per-partition read from the cell shapes (>= 1,000 rows: varying columns left out, the others `PointingColumnArray` with the partition's cell shape; fewer: padded, `PointingBuildArray`); tables the index cannot describe (and partitions `partition_layout` cannot): `PointingBuildArray`, built by the converter's code at open; `PointingBuildArray` builds on read, one build per partition shared by its variables in `POINTING_BUILD_MEMO` (keyed by the open token of the tree), `MSv2ChangedError` if the build's coordinates (`pointing_coords_token`, of the open's pointing_xds with the coordinates it inherits: `antenna_name` of a single-dish MSv4 lives on the main node) or variable shapes differ from the open's; eager only with `pointing_interpolate=True`).
  - `partition_cache.py`: the `XRADIO_PARTITIONS` sub-table (read and write protocols, staleness rules, `PARTITIONS_MEMO`, the modes); `_tables/table_lock_file.py`: parses casacore's `table.lock` (row counts, data-manager counters) without opening tables, for the fingerprint (the data managers of tables with readable lock files memoised by their state on disk, `DATA_MANAGERS_MEMO`: no table opened while they do not change; `tables_state`: the lock file data and the stat of every other `table.*` file of tables, which every flushed write of them changes (their names listed again only when `table.dat` or the lock file's counters change, `TABLE_FILES_MEMO`; lock files read with one open, read and close, each content parsed once); with key columns of a table whose data managers are memoised, only `table.dat` and those data managers' files, named once per key and columns (`DATA_MANAGERS_MEMO.column_files`; `tables_state_within`: entries of the state with all files); the paths of table files joined once (`table_file`)). The arcae shim answers `nrows()` of a read-only table without read locks (`usernoread`, `nolock`: never synchronized) and `iswritable()` of a read-only table without an arcae call: every call waits for a free instance of the table's pool, behind the reads under way. Such a table, and a read-only selection (its rows are fixed), reads its table description once (`_table_desc`): the descriptions of all its columns, `getdesc` (a copy), the table keywords and `colnames` come from it.
  - `backend_errors.py` (`MSv2ChangedError`, `MSv2ReadError`, `PartitionCacheWarning`, internal `StalePartitionsError` and `MainRowsChangedError`); public API in the private module `_utils/_msv2/open_msv2.py`, exported by `xradio.measurement_set` (as ASDM's `open_asdm`: `xradio.measurement_set.open_msv2` is the function, there is no such submodule); equality helper `xradio/testing/measurement_set/equivalence.py`.
- **Shared build:** the converter's `_convert_and_write_partition` is the `build_partition` context manager (yields a `BuiltPartition`) plus the writer. Any change to the build changes both the converter and the engine: converter output must stay byte-identical (A/B against the previous converter), and the engine equality tests must pass.
- **The converter never reads nor writes the partition cache.**
- **Cache invariants:**
  - One row per (`SCHEME_KEY`, `ALGORITHM_VERSION`), at most 8 of partitions plus the row of the POINTING cell shapes (`POINTING_SHAPES_KEY`, same layout, ignored by partition lookups, never evicted with them); no Int64 anywhere (casatools 6.7 cannot read it: counts and run arrays are Double, read back with an integrality check); a CHECKSUM over normalised values.
  - Stale unless (L1) the fingerprint (MAIN data managers, key-column data-manager counters and files, FIELD/STATE/SOURCE) is unchanged and (L2) HISTORY has no rows newer than xradio's own (by row number). L1 and L2 are checked before the row is parsed. Partitions served from the stored row or the memo are verified against their MAIN rows (`verify_partition_rows`, with the key columns that their build read: OBSERVATION_ID, SCAN_NUMBER and FIELD_ID, `build_partition(main_columns=...)`; it reads the others itself, also the ANTENNA1/ANTENNA2 of ANTENNA1 schemes, which the build read for its baselines; `describe_partition_rows` maps the derived keys from the unique MAIN keys (`sorted_unique`: those of integer keys from a mask of their range, no sort), without a frame of every row); a mismatch drops them and opens once more with recomputed partitions: logged at INFO if the MS changed since they were validated (`changed_since`: fingerprint or HISTORY count), else a "please report" `PartitionCacheWarning`.
  - Write order: sub-table at a temporary name, renamed, then the MAIN keyword (never a keyword without its directory), then the HISTORY row, then the row (CHECKSUM last). Identical recomputed content refreshes the anchor only, without a HISTORY row.
  - Bump `partition_queries.PARTITION_ALGORITHM_VERSION` whenever the output of `create_partitions*` changes (the tripwire test in `test_partition_queries.py` fails otherwise), and `partition_cache.FORMAT_VERSION` for a layout change.
  - Never stored with arcae (the shim has no table locks), nor in read-only MSs, MSs locked by another process, reference/concatenated MAINs (checked before the lock file, which they lack), MAINs write-locked by this process or MAINs with other data managers: computed in memory, with a `PartitionCacheWarning` or an INFO line once per MS and reason.
  - Neither stored nor memoised when the fingerprint cannot follow the inputs of the partitions (`partition_cache.unfollowed_reason`, from `table_lock_file.followed_ms_fingerprint`): reference/concatenated MAINs (`table_lock_file.table_type`, read from `table.dat`: casatools has no `partnames`) and key columns in a data manager without files of its own (msconcat's `ForwardColumnEngine`): `_ms_state` gives no fingerprint, the status is `memory:<reason>`.
  - Never `resync()` a table this process holds the write lock of (`table_lock_file.resync_unless_write_locked`): it drops the process's changes not flushed (e.g. a user's added rows). A MAIN whose rows in the process differ from the lock file while write-locked here gives partitions computed from the process's rows (`compute_in_memory`), without the cache.
  - `remove_msv2_partition_cache` renames the sub-table to a temporary name under the MAIN write lock and deletes it afterwards, so that a concurrent first store cannot link the sub-table being deleted.
- **Lock rules:**
  - casatools: hold `CASATOOLS_LOCK` (`casatools_serialized()`) over open, read, close and release of every table the engine reads lazily, and over each partition build and partition computation.
  - Cache writes: inside the per-MS in-process `write_mutex` (an RLock that also covers the cache's own reads: python-casacore's `close()` unlocks the table object a process shares per table, so a reader in another thread could release a writer's lock); every casacore lock taken with `nattempts=1` and checked with `haslock` (`lock()` fails silently); never wait for a lock (tables are opened `usernoread`; not python-casacore's `tableiswritable`, which opens with default locking and waits while another process holds the write lock: `partition_cache._table_is_writable`). Other MAIN readers of the process (builds, lazy reads) are not in the mutex: MAIN keyword writes go through `partition_cache._write_main_keywords`, which takes the lock again before the change and the flush and retries on "should be locked".
  - Every open opens and closes its own tables: no table of the MS is open after `open_datatree` returns or raises, but with arcae MAIN, which the open opens for the reads in a thread while it builds the tree (`KEPT_MAIN.opened_ahead`: after closing the handles of the earlier trees of the MS that no read uses; not if that would close another MS's kept MAIN or one that reads use, nor without as many file descriptors to spare as it takes (`_spare_fds`); for the open token of the tree; joined before the open returns, closed if the tree build raises). Lazy reads open and close their own tables too, but with arcae MAIN, which stays open between reads (`KEPT_MAIN`; tests close it with `KEPT_MAIN.close_all()`, as the `_msv2` conftest does after every test). Never xarray's `CachingFileManager`.
  - Every module-level memo or lock has an `os.register_at_fork(after_in_child=...)` reset (index, partition, pointing, keys-token, tree and data-manager memos, kept MAIN handles (left alone in the child), write mutexes, the casatools lock, PR 1's sub-table cache state): add one for any new one. dask's default thread pool is not fork-safe: a fork child must use a new pool or another scheduler.
- **Tests:** `tests/unit/measurement_set/_utils/_msv2/`: `test_backend_*`, `test_msv2_backend_entrypoint.py`, `test_open_msv2_equivalence.py` (fast tier against the converter), `test_open_msv2_processes.py` (fork, processes, threads; a pickled `to_dataset(inherit=False)[vars].isel(frequency=..., polarization=[...])` selection computed in a spawned process, no casacore object in the pickle and no MS file open after unpickling: the contract AstroVIPER's skunk-works imaging relies on), `test_partition_cache*.py` (read/write, races and crash points, staleness against the converter as oracle), `test_open_msv2_corpus.py` (slow tier on downloaded MSs, marked `slow`, runs only with `XRADIO_SLOW_TESTS=1`; no downloaded MS has columns in tiles of fewer channels than a cell, so those reads of real MSs are tested on re-tiled deep copies, `NARROW_TILES`: gmrt and 59750_altaz_2settings, whose DATA and FLAG share one data manager; the fast tier has the generated `narrow_tiles` MS); `tests/stakeholder/test_msv2_backend_stakeholder.py` (engine against the stakeholder conversions; the shared MSs only opened with `"off"`). Hygiene: the `_msv2` conftest sets `XRADIO_MSV2_PARTITION_CACHE=off` (autouse, function scope: module-scoped fixtures run before it, so pass `partition_cache="off"` there); the session MSs (`backend_ms`) are read-only (the session fails if a file of them changed): tests that store partitions or modify an MS use `ms_copy`; never open shared or downloaded MSs with `"auto"` (copy them first).

---

## Zarr v3 / Storage

- **`ZARR_FORMAT = 3`** — single source of truth at `src/xradio/_utils/zarr/config.py`. There is **no per-call override and no env var**; it is threaded as `zarr_format=ZARR_FORMAT` into every `to_zarr` / `zarr.open` call. Set it to `2` to revert all writes to Zarr v2 (e.g. for A/B perf comparison).
- **Default compressor / codec:** `zarr.codecs.BloscCodec(cname="lz4", clevel=5, shuffle="noshuffle")` (a v3 `BytesBytesCodec`), the default `compressor` of `convert_msv2_to_processing_set` and `_utils/_msv2/conversion.py::_convert_and_write_partition`. Chosen over the former `ZstdCodec(level=2)` because blosc-lz4 decompresses ~1.6× faster on high-entropy visibility data (faster loads) for a small ratio cost; `shuffle`/higher levels gave no benefit here (see `dev/LOAD_PERF_FINDINGS.md`). Encoding key is the **plural** `"compressors": (compressor,)` (v3), not v2's singular `"compressor"`.
- **Consolidated metadata:** not part of the v3 spec, but XRADIO still writes (`zarr.consolidate_metadata`) and reads it; `src/xradio/__init__.py` silences the resulting `ZarrUserWarning` and `UnstableSpecificationWarning`. The streamed write consolidates an MSv4 only after its last value: an MSv4 without consolidated metadata is incomplete (interrupted conversion), and xarray warns `Failed to open Zarr store with consolidated metadata` when opening it.
- `storage_backend="netcdf"` is **not implemented** (only `zarr` works).

### Performance debugging (this repo recently moved to Zarr v3; read/write got slow)

Most likely culprits, in order:
1. **Chunking** — `add_encoding()` (`_utils/_zarr/encoding.py`) defaults `chunks` to the **full dim sizes (one chunk per array)** when no chunksize is passed → kills parallel/compressed I/O. The converter's `main_chunksize=None` now gives time-only chunks of ~128 MiB (`default_main_chunksize`; `{}` = one chunk per variable), but `pointing_chunksize=None` and the other sub-xds are still one chunk per array. The image writer (`image/_util/_zarr/xds_to_zarr.py`) additionally enforces a 0.95 GiB max-chunk guard that raises `ValueError`.
2. **Consolidated-metadata asymmetry** in `load_processing_set`: `consolidated=False` on the `sel_parms` path (forces many small per-array metadata reads — slow over S3 / many-file stores) but defaults (attempts consolidated) on the full-store path.
3. **Codec** — flip `ZARR_FORMAT` to `2` to compare against the v2 `numcodecs` path.
4. **File count** — Zarr v3 stores each chunk under a per-array `c/` directory, increasing file count vs v2. (`image/_util/_zarr/xds_from_zarr.py` hard-codes `elif d.name != "c"` to skip these dirs when walking sub-datasets — a v3 assumption.)

Quick survey command:
```bash
grep -rn "zarr_format=ZARR_FORMAT\|consolidate_metadata\|consolidated=" src/xradio --include="*.py" | grep -v __pycache__
```

---

## Testing & Schema

```bash
conda run -n zinc python -m pytest                 # full suite (testpaths=[tests], --strict-markers, --import-mode=importlib)
conda run -n zinc python -m pytest tests/unit      # unit only
PATH=<env>/bin:$PATH PYTHONPATH=src make schema-export   # regenerate schemas/{VisibilityXds,SpectrumXds,ImageXds}.json
                                                        # and schemas/calibration/<type>Xds.json
```

- `make schema-export` uses the `python` on `PATH`. Re-run it after any change to a schema class or schema docstring (image, MS, calibration, and `schema/measures.py`, `schema/coordinates.py` and `schema/info.py`, whose base field docstrings feed the MSv4 and calibration JSON): `tests/unit/schema/test_export.py` fails when `schemas/*.json` or `schemas/calibration/*.json` are out of date, or when `schemas/calibration/` holds a file for a type that `CALIBRATION_DATASET_SCHEMAS` lacks. A new calibration type goes into `CALIBRATION_DATASET_SCHEMAS`, `scripts/export_schema.py` and the Makefile's `CALIBRATION_SCHEMAS`.

- **Public testing helpers** live in `xradio.testing` (pytest-free, reused by external projects / benchviper ASV benchmarks):
  - `assert_xarray_datasets_equal(test, true, *, rtol=1e-7, atol=0.0, check_attrs=True, check_encoding=False)`
  - `assert_attrs_dicts_equal(...)`
  - `xradio.testing.measurement_set`: `download_measurement_set(input_ms, directory="/tmp")`, `check_msv4_matches_descr`, `check_processing_set_matches_msv2_descr`
  - `xradio.testing.image`: `download_image`, `download_and_open_image`, `create_empty_test_image`, `assert_image_block_equal`, `remove_path`
- **Test data** downloads via `toolviper.utils.data.download` (default to `/tmp` for MS assets — avoids Dropbox table-locking issues).
- **Schema checking:** validate data with `check_dataset` / `check_array` / `check_dict` / `check_datatree`; call `.expect()` on the returned `SchemaIssues` to raise.
- **CI**: reusable `nrao/gh-actions-templates-public` templates (linux + codecov, macos, integration, basic-schema-install, run-ipynb) plus `pre-commit.yml`, which runs every hook of `.pre-commit-config.yaml` on all files (ruff 0.16.10 check + format, pyupgrade, absolufy-imports, hygiene hooks). `cov_project="xradio"`, test path `tests/`.

---

## Writing xarray Accessors — memory-safety rules (MANDATORY)

Background (2026-08 Frontera diagnosis): xarray's *documented* accessor recipe
(`self._obj = xarray_obj` + xarray caching the instance in `obj._cache[name]`)
creates a **reference cycle** `obj → _cache → accessor → obj`. A cycle is
invisible at laptop scale, but it pins the ENTIRE Dataset/DataTree — every
numpy array in it — until a full garbage-collection pass. In the VIPER imaging
pipeline this pinned 1.5–2.5 GB *per mapping task* (superseded image datasets
died mid-task with their accessor cycles attached), ratcheting worker RSS until
nodes ran out of memory. Reference-counted (cycle-free) death is a hard
requirement for XRADIO objects. XRADIO uses two cycle-free designs:

1. **Non-cached, strong accessors (`xr_img`, `xr_ms`; the default for new
   accessors).** Register the class with
   `xradio._utils.xarray_helpers.register_uncached_accessor(name, xr.Dataset | xr.DataTree)(Cls)`,
   never with `xr.register_dataset_accessor` / `register_datatree_accessor`.
   The descriptor builds a new accessor on every attribute access and never
   stores it on the object, so the accessor holds its object strongly
   (`self._xds` / `self._xdt`) without forming a cycle. Chained calls on
   temporaries (`ds.isel(...).xr_img.get_lm_cell_size()`,
   `open_datatree(...).xr_ms.sel(...)`) are fine. Because every access is a
   new instance, accessors must keep **no state between calls**. References:
   `image_xds.py` (`ImageXdsAccessor`), `measurement_set_xdt.py` (`MeasurementSetXdt`).
2. **Cached, weak accessor (`xr_ps` only, because it caches `summary()`).**
   `processing_set_xdt.py` registers a module-level factory that builds the
   accessor and swaps its back-reference to a `weakref` (`_weaken()`); the
   object is reached only through the `_xdt` property, which raises
   `ReferenceError` once the tree is gone, and rebinding goes through a strong
   local (`xdt = self._xdt.assign(...); self._xdt = xdt; return xdt`). A
   temporary tree has nothing keeping it alive during the call: bind it to a
   local first (`xdt = f(...); xdt.xr_ps.summary()`).
3. **Never store accessor instances** in attributes, containers, or module
   state; use them inline (`ds.xr_x.method()`). A stored non-cached accessor
   keeps its object alive; a stored `xr_ps` raises `ReferenceError` once its
   tree is gone.
4. **Prove cycle-free death in a unit test** for every new accessor
   (`tests/unit/test_accessor_lifecycle.py`):
   ```python
   ds = make_dataset()
   ds.xr_x  # touch the accessor
   wr = weakref.ref(ds)
   del ds
   assert wr() is None  # died by refcount, NO gc.collect() needed
   ```
5. **Never mutate `attrs["data_groups"]` or a group dict in place.** `isel`,
   `sel` and `load` return datasets that share the attrs dict itself;
   `copy(deep=False)`, `compute`, `where`, `chunk` and `drop_vars` share the
   nested group dicts. Build new mappings and assign them with
   `replace_data_groups`, `remove_variables_from_data_groups`,
   `delete_data_variables` or `remove_variable_references` from
   `xradio._utils.xarray_helpers` (the last two also drop the `flag` /
   `beam_fit_params` attributes that name a deleted variable).
6. **DataTree caveat (related, not accessor-specific):** `xarray.DataTree`
   parent↔child links are themselves strong reference cycles — any dropped
   tree is cyclic garbage. Consumers that drop task-owned trees must sever
   them (see `astroviper.utils.data_tree.release_data_tree`); XRADIO code
   should avoid keeping dropped subtrees reachable.

---

## Gotchas

- **Accessors require importing their SUBPACKAGE, not just `xradio`.** Bare `import xradio` registers nothing; `import xradio.measurement_set` registers `.xr_ps`/`.xr_ms` and `import xradio.image` registers `.xr_img` (registration is a side effect of the defining module's import). Without it they raise `AttributeError`. Calling a method on the wrong node type raises `InvalidAccessorLocation` (a `ValueError` subclass). Image zarr stores written by xradio <= 1.2.3 (for example AstroVIPER outputs and test truths) have `attrs["type"]="image"`; `open_image`/`load_image` upgrade them to `"image_dataset"` (and the other schema attributes, including `schema_version`) on read.
- **casacore is optional (but no longer macOS-gated).** `convert_msv2_to_processing_set` / `estimate_conversion_memory_and_cores` are imported inside a `try/except ModuleNotFoundError`: if arcae, or a module it imports (such as pyarrow), is not installed they are silently **absent** from the namespace (no warning); any other `ImportError` of arcae (a broken build, e.g. an undefined symbol) propagates, and `import xradio.measurement_set` fails. `arcae` installs from PyPI on Linux and macOS alike. Image I/O imports the CASA readers and writer only for CASA images: FITS and zarr images open and write without them (keep FITS code astropy-only), and reading or writing a CASA image raises `ModuleNotFoundError` naming the packages.
- **MAIN data variables are placeholders during a streamed conversion.** Between `create_data_variables` and the write, `xds.VISIBILITY` etc. are one-chunk dask arrays that raise if computed: use only their shapes, dtypes and attributes there (`check_deferred_variables` checks every lazy variable has a deferred description). Never read MAIN with TaQL or whole-column `getcol` in the conversion: go through `_tables/read_rows.py` (its module docstring lists the python-casacore traps it avoids).
- **Opening an MSv2 with the `xradio_msv2` engine never writes into it**: the partitions and the POINTING cell shapes are computed by the first open in a process and kept in memory, never stored in the MS; partitions stored in the MS (an `XRADIO_PARTITIONS` sub-table) are used while it is unchanged.
- **Any xradio open of an MS releases a same-process writable handle's lock.** Closing any handle of a table releases the locks the process holds on it (casacore's locks are POSIX record locks), without flushing the other handles; arcae handles share no table object (a second handle does not see the first's unflushed writes). The engine (every `partition_cache` mode, and every lazy read) and the converter open and close MAIN, so a user handle (arcae or python-casacore, `"permanent"` included) loses its write lock to other processes while it goes on writing as if it held it (python-casacore's `haslock` stays True), and xradio does not see its unflushed changes.
- **`use_table_iter` is a deprecated no-op** (`convert_msv2_to_processing_set`, `convert_and_write_partition`): `True` only emits a `DeprecationWarning`.
- **casacore table locking breaks on Dropbox-backed paths.** Run any casacore/CASA table operations (conversion, CASA-image read/write, related tests) in `$TMPDIR`, not in the Dropbox tree.
- **`storage_backend="netcdf"` is documented but NOT implemented.** Only `zarr` works.
- **No `[build-system]` table** in `pyproject.toml` (pip then builds with setuptools' legacy `__legacy__` backend); no `setup.py`/`setup.cfg`. The `[project.entry-points]` (xarray backends) work through that fallback: built wheels contain `entry_points.txt`, and setuptools' automatic src-layout discovery packages `src/xradio` and the top level module `src/_xradio_xarray_backends.py`. Add `[build-system]` before anything the legacy backend cannot express (dynamic version, explicit package discovery).
- **No `xradio.__version__`.** Version is hardcoded `version = "v1.2.4"` in `pyproject.toml` (note leading `v`; pip normalizes to `1.2.4`).
- **`persistence_mode` defaults to `"w-"`** (fail if `.ps.zarr` exists). Use `"a"` to append, `"w"` to overwrite.
- **Lint and format with ruff, through pre-commit** (`[tool.ruff]` in `pyproject.toml`, ruff pinned to 0.16.10 in `.pre-commit-config.yaml`; notebooks are linted too). CI runs every hook on all files. `make python-format` still calls Black and is not what CI checks.
- **`--strict-markers` is on** — `@pytest.mark.<custom>` without registration will error. The only custom marker, `slow`, is registered in `tests/unit/measurement_set/_utils/_msv2/conftest.py` (`pytest_configure`, not `pyproject.toml`).
- **Two divergent docs dep lists**: the pyproject `docs` extra vs `docs/sphinx.txt` (the latter, pinned `Sphinx==7.2.6` etc., is what RTD actually installs — and RTD installs the `casacore` extra, not `docs`).
- **Notebooks under `docs/source/**/guides` and tutorials are executed by `run-ipynb` CI** — breaking the public API can fail notebook CI even when pytest passes.
- **Image datasets have a formal schema** (`xradio.image.schema.ImageXds`, `check_image`), but no I/O path calls the checker: validation is opt-in.
- **FITS:** `open_image` and the `xradio_fits_image` engine read FITS and `write_image(..., out_format="fits")` writes it; `load_image` does not read FITS. Compressed (`CompImageHDU`) or scaled (`BSCALE != 1.0` / `BZERO != 0.0`) FITS are incompatible with memmap and raise `RuntimeError`.
- **`open_processing_set` ≠ `read_image`**; the image reader is `open_image`. No `read_image` exists anywhere.
- **Stray `.DS_Store` files** are committed throughout the tree — ignore them.
- **Two different "schema" things:** the typed dataclass framework in `src/xradio/schema/` vs the unrelated runtime mapper `src/xradio/_utils/schema.py` (`convert_generic_xds_to_xradio_schema`; `generic_xds_to_xradio_variables` gives its converted columns as Variables, for the MSv2 builders that make their dataset in one `xr.Dataset(data_vars, coords, attrs)`). Don't confuse them.
- **Decorated schema classes are not normal objects** — `@xarray_*_schema` overrides `__new__`, so `MySchema(...)` returns a validated `xr.DataArray`/`Dataset`/`dict`; `isinstance(obj, MySchema)` is `False`. Use `check_dataset` / `check_array`.
- **`xradio_logger()` returns a MODULE** (toolviper's logger module, else stdlib `logging`), not a `Logger` instance — call `.debug(...)` / `.info(...)` directly on it.
