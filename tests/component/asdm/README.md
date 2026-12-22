# ASDM/BDF component tests

`test_bdf_loading_real_io.py` exercises the BDF loaders of the xradio ASDM
backend with real BDF files. It loads times, visibilities/spectrum and flags,
and checks partial, slice and integer selections against full loads where the
arrays are small enough.

The BDFs are external test data. Set their root with:

```bash
export XRADIO_BDF_TEST_DATA=/path/to/test/data   # default: /home/fedemp
pytest tests/component/asdm/test_bdf_loading_real_io.py
```

A case is skipped when its file is not present.

## BDFs used

The correlator/source label comes from the BDF `dataOID/@xlink:title`
(`ALMA ACA Correlator ...`, `ALMA BL Correlator ...`, `ALMA WVR Data`,
`ALMA Total Power Data`). The `correlatorName` in the optional
`CorrelatorMode` ASDM table is not available for every dataset.

| BDF | Parent ASDM | Correlator / source | Size | dim | Processor / mode | Properties | Why it matters |
|---|---|---|---:|---:|---|---|---|
| `X11b94a6_X119c` | `uid___A002_X11b94a6_X119b` | ACA | 92 KB | 1 | CORRELATOR / CROSS_AND_AUTO | 12 ant, 4 BB × 1 SPW, 1 chan, 2+2 pol | Smallest regular cross+auto case |
| `X9bb85e_Xfe` | `uid___A002_X9bb85e_Xcb` | BL (BLC) | 45 KB | 1 | CORRELATOR / CROSS_AND_AUTO | 2 ant, 2 SPW, 128 chan | Multi-channel one-SPW seek path |
| `X11b94a6_X119e` | `uid___A002_X11b94a6_X119b` | WVR | 7.4 KB | 0 | RADIOMETER / AUTO_ONLY | 22 times, 12 ant, 4 chan | Smallest packed multi-time case |
| `Xac5575_X4089` | `uid___A002_Xac5575_X4086` | WVR | 31 KB | 0 | RADIOMETER / AUTO_ONLY | 34 times, 43 ant, 4 chan | Packed time expansion with many antennas |
| `X50e0c2_X2ea` | `AutocorrASDM` | TP (12 m) | 8 KB | 0 | RADIOMETER / AUTO_ONLY | 150 times, 5 ant, `TIM ANT BAB BIN POL`, no flags | Packed autocorrelation, flag-absent fallback |
| `X105b2f1_Xa8` | `uid___A002_X105b2f1_Xa2` | TP (12 m) | 188 KB | 1 | RADIOMETER / AUTO_ONLY | 1 ant, 4 BB, 4 SPW, `BIN` axis | Packed-style BIN layout without the 18 MB size |
| `X11b94a6_X120f` | `uid___A002_X11b94a6_X119b` | ACA | 10.5 KB | 1 | CORRELATOR / AUTO_ONLY | 12 ant, 6 SPW | Auto-only multi-SPW |
| `Xae4720_X5903` | `uid___A002_Xae4720_X57fe` | ACA | 640 KB | 1 | CORRELATOR / AUTO_ONLY | 9 ant, 4 SPW, mixed 128/512 chan | Mixed channel lengths |
| `Xdd9420_X7b0` | `uid___A002_Xdd9420_X617` | BL (BLC) | 12.4 KB | 1 | CORRELATOR / CROSS_AND_AUTO | 2 ant, 2 SPW, cross pol 4, auto pol 3 | Real 3-polarization expansion |
| `Xb08ef9_X64c6` | `asdm_bdfs` (standalone BDF) | ACA | 4.5 MB | 1 | CORRELATOR / CROSS_AND_AUTO | 9 ant, 5 SPW, mixed 128/2048 chan | SPW axis and per-baseband flags (SPW 4) |

The `TP (12 m)` examples use `DA`/`DV`/`PM` antenna names; ACA 7 m antennas use
`CM` names. Total Power is a data type, not an array: it can also come from the
ACA.

## Known coverage gaps

- No `SPECTROMETER`/ACASPEC BDF was available.
- No packed `CORRELATOR`/`SPECTROMETER` total-power BDF was available; packed
  examples are WVR/radiometer and autocorrelation data.
- No ALMA `numBin > 1` example was available; the EVLA `numBin` BDFs carry
  `STO` axes that the ASDM backend does not support.
- Cross-only (`CROSS_ONLY`) data are not supported.

## Expected failures

The test also documents known limitations with `xfail`:

- a legacy BDF whose `byteOrder` string pyasdm cannot parse;
- empty/out-of-range time selections that currently produce a 0-d flag array.
