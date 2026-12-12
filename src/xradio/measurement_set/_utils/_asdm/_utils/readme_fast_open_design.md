# Fast ASDM open without reading time data from the BDFs

## Goal

`open_asdm()` currently reads the `time` coordinate (and the BDF time ranges
used for lazy indexing) from the BDF subset headers. This experiment adds an
option to reconstruct the nominal time coordinate from the ASDM metadata
tables instead:

```python
xr.open_datatree(path, engine="xradio_asdm", time_source="metadata")
```

`time_source="metadata"` is a **quick-open alternative** that does not require
loading time data through the BDFs. `time_source="bdf"` keeps the existing
behaviour and remains the default.

## API

```python
open_asdm(..., time_source="bdf" | "metadata")
open_partition(..., time_source="bdf" | "metadata")
ASDMBackendEntryPoint.open_datatree(..., time_source="bdf" | "metadata")
```

Invalid values raise `ValueError`.

## How the metadata path works

The new module
`src/xradio/measurement_set/_utils/_asdm/_utils/load_time_metadata.py`
implements:

```python
load_times_from_partition_metadata(asdm, partition_descr)
```

It:

1. reads the `Main` table columns `time`, `interval`, `numIntegration`,
   `scanNumber`, `subscanNumber`, `configDescriptionId`, `fieldId`,
   `execBlockId` and `BDFPath`;
2. keeps the rows that belong to the partition;
3. sorts them by time;
4. for each row, builds a uniform integration grid:

   ```text
   start    = time - interval/2
   delta    = interval/numIntegration
   centers  = start + delta/2 + arange(numIntegration) * delta
   ```

5. converts the centers from MJD seconds to the Unix seconds used by the rest
   of xradio;
6. builds `time_indices_by_bdf` from `numIntegration`, so lazy BDF data
   indexing still works without opening the BDFs.

## Radiometer partitions and WVR

`time_source="metadata"` does **not** apply to radiometer partitions. WVR
`Main` rows do not reliably describe the BDF time count - in the ASDMs checked,
`Main.numIntegration` differed from the BDF `numTime` in most WVR rows (and
matched in others), and the WVR integration cadence can differ from the
correlator cadence. Radiometer partitions therefore keep reading their times
from the BDFs.

If a fully quick open is wanted, exclude the WVR/radiometer partitions with
`include_processor_types=["CORRELATOR", "SPECTROMETER"]` (the default). If
radiometer partitions are included anyway, they simply use the BDF path.

## Non-monotonic metadata

`Main` periods can overlap, which can produce a non-monotonic time axis. When
that happens the partition falls back to the BDF times with a warning. The
metadata path is best-effort; it never silently produces an unordered axis.

## Optional time variables

The metadata path currently fills `EFFECTIVE_INTEGRATION_TIME` and
`TIME_CENTROID` with nominal values (`interval/numIntegration` and the
reconstructed centers). A follow-up can replace them with lazy arrays that read
`actualDurations`/`actualTimes` from the BDFs only when accessed, falling back
to the nominal values when the BDF has no actual times.

## Experiment result

On `uid___A002_X11b94a6_X119b`, comparing the `time` coordinate of all 10
correlator partitions opened with `time_source="bdf"` and
`time_source="metadata"`:

```text
checked 10  maxdiff_s 0.0  shape mismatches []
```

## Known limitations

- Metadata times are nominal; BDF actual times can differ slightly.
- Radiometer/WVR partitions are not supported by the metadata path.
- `Main.numIntegration` is assumed to describe the number of BDF integrations
  for correlator data.
- `EFFECTIVE_INTEGRATION_TIME` and `TIME_CENTROID` are nominal in metadata
  mode for now.

## Suggested commit series

1. **API plumbing** - add `time_source` to the entry point, `open_asdm()` and
   `open_partition()`, validate it, document it, and pass it through.
2. **Metadata time loader** - add `load_time_metadata.py` and its unit tests.
3. **Fallbacks** - radiometer and non-monotonic fallback to the BDF path, plus
   the integration check against a real ASDM.

Each commit is self-contained and keeps `time_source="bdf"` as the default.
