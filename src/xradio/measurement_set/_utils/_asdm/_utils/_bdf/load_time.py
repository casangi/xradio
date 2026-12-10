import os
import traceback

import numpy as np
import pandas as pd
import pyasdm

from xradio._utils.logging import xradio_logger
from xradio.measurement_set._utils._asdm._utils._bdf import config
from xradio.measurement_set._utils._asdm._utils.time import convert_time_asdm_to_unix


def load_times_from_partition_bdfs(
    bdf_paths: list[str], scans_metadata: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Extract and convert time information from the BDF files and scan metadata of a
    partition/MSv4.

    This function attempts to read timing information from BDF files and falls back to
    scan metadata if BDF reading fails. All times are converted to Unix timestamp format.

    Parameters
    ----------
    bdf_paths : list[str]
        List of paths to BDF (Binary Data Format) files.
    scans_metadata : pd.DataFrame
        DataFrame containing scan metadata, must include 'startTime' and 'endTime' columns
        for fallback mechanism.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        A tuple containing four numpy arrays:
        - time_centers: Array of center times for each scan
        - durations: Array of scan durations
        - actual_times: Array of actual (measured) times
        - actual_durations: Array of actual (measured) durations
        - time_indices_by_bdf: Dictionary with names and start indices of every BDF

    Notes
    -----
    If BDF reading fails, the function falls back to using scan metadata for time_centers
    and returns zero-filled arrays for durations, actual_times, and actual_durations.

    """

    try:
        time_centers, durations, actual_times, actual_durations, time_indices_by_bdf = (
            _load_times_from_bdfs(bdf_paths)
        )
        time_centers = convert_time_asdm_to_unix(time_centers)
        actual_times = convert_time_asdm_to_unix(actual_times)

    except RuntimeError as exc:
        xradio_logger().warning(
            f"Could not read nominal and actual times and durations from BDFs. {exc=}"
        )
        raise exc

    return (
        time_centers,
        durations / 1e9,
        actual_times,
        actual_durations / 1e9,
        time_indices_by_bdf,
    )


def save_all_blob_infos(bdf_paths: list[str], output_path: str = None):
    for bdf_path in bdf_paths:
        bdf_reader = pyasdm.bdf.BDFReader()
        try:
            bdf_reader.open(bdf_path)
            bdf_header = bdf_reader.getHeader()
            # xradio_logger().debug(" * In _load_times_from_bdf, {bdf_path=}, BDF header: ")
            # xradio_logger().debug(bdf_header)
            blob_info = make_blob_info(bdf_header)
            output_path = (
                "xradio_asdm_blob_header_info_etc.csv"
                if not output_path
                else output_path
            )
            save_blob_info(output_path, blob_info)
        finally:
            bdf_reader.close()


def make_blob_info(bdf_header: pyasdm.bdf.BDFHeader) -> dict:
    basebands_info = ""
    for baseband in bdf_header.getBasebandsList():
        basebands_info += f"{baseband['name']} "
        for spw in baseband["spectralWindows"]:
            spw_idx = f"spw_{spw['sw']}"
            spectral_points = spw["numSpectralPoint"]
            num_bin = spw["numBin"]
            cross_pol_products = len(spw["crossPolProducts"])
            sd_pol_products = len(spw["sdPolProducts"])
            basebands_info += f"{spw_idx} {spectral_points} {num_bin} {cross_pol_products} {sd_pol_products}"

    bdf_info = {
        "execblock_uid": bdf_header.getExecBlockUID(),
        "dataOID": bdf_header.getDataOID(),
        "title": bdf_header.getTitle(),
        "correlation_mode": bdf_header.getCorrelationMode(),
        "processor_type": bdf_header.getProcessorType(),
        "spectral_resolution_type": bdf_header.getSpectralResolutionType(),
        "apc_list": " ".join(map(str, bdf_header.getAPClist())),
        "dimensionality": bdf_header.getDimensionality(),
        "num_time": bdf_header.getNumTime(),
        "binary_types": " ".join(map(str, bdf_header.getBinaryTypes())),
        "num_antenna": bdf_header.getNumAntenna(),
        "actual_times_size": bdf_header.getSize("actualTimes"),
        "actual_times_axes": " ".join(map(str, bdf_header.getAxes("actualTimes"))),
        "actual_durations_size": bdf_header.getSize("actualDurations"),
        "actual_durations_axes": " ".join(
            map(str, bdf_header.getAxes("actualDurations"))
        ),
        "flags_size": bdf_header.getSize("flags"),
        "flags_axes": " ".join(map(str, bdf_header.getAxes("flags"))),
        "auto_data_size": bdf_header.getSize("autoData"),
        "auto_data_axes": " ".join(map(str, bdf_header.getAxes("autoData"))),
        "cross_data_size": bdf_header.getSize("crossData"),
        "cross_data_axes": " ".join(map(str, bdf_header.getAxes("crossData"))),
        "zero_lags_size": bdf_header.getSize("zeroLags"),
        "zero_lags_axes": " ".join(map(str, bdf_header.getAxes("zeroLags"))),
        "basebands_spws_points_bins_crossx_sdx": basebands_info,
    }
    blob_info = pd.DataFrame([bdf_info]).set_index(["execblock_uid", "dataOID"])

    return blob_info


def save_blob_info(csv_path: str, blob_info: pd.DataFrame) -> None:
    do_header = (
        False if os.path.isfile(csv_path) and os.path.getsize(csv_path) > 0 else True
    )
    blob_info.to_csv(csv_path, mode="a", header=do_header)


def _load_times_from_bdfs(
    bdf_paths: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Read timing information from Binary Data Format (BDF) files.
    This function processes a list of BDF files to extract timing information for each data subset,
    including center times, durations, and their actual measured values. WVR (Water Vapor Radiometer)
    data is currently not supported and returns zero arrays.

    Parameters
    ----------
    bdf_paths : list[str]
        List of paths to BDF files to be processed.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        Returns a tuple containing four numpy arrays:
        - time_centers : Array of midpoint times for each subset (in seconds)
        - durations : Array of nominal durations for each subset (in seconds)
        - actual_times : Array of actual measured times for each subset (in seconds)
        - actual_durations : Array of actual measured durations for each subset (in seconds)
        - time_indices_by_bdf: Dictionary with names and start indices of every BDF

    Notes
    -----
    For subsets where actual times/durations are not present, the nominal values are used instead.
    WVR data is currently not supported and will return arrays of zeros.
    """

    all_time_centers, all_durations, all_actual_times, all_actual_durations = (
        [],
        [],
        [],
        [],
    )

    time_indices_by_bdf = {
        "bdf_names": bdf_paths,
        "bdf_start": [],
    }
    time_index = 0

    if config.do_save_blob_info:
        save_all_blob_infos()

    for bdf_path in bdf_paths:
        midpoint, interval, actual_times, actual_durations = _load_times_bdf(bdf_path)
        all_time_centers.append(midpoint)
        all_durations.append(interval)
        all_actual_times.append(actual_times)
        all_actual_durations.append(actual_durations)

        len_bdf_times = len(actual_times)
        time_indices_by_bdf["bdf_start"].append(time_index)
        time_index += len_bdf_times

    # The last "start" / first index past the end of the last BDF
    time_indices_by_bdf["bdf_start"].append(time_index)

    return (
        np.concatenate(all_time_centers),
        np.concatenate(all_durations),
        np.concatenate(all_actual_times),
        np.concatenate(all_actual_durations),
        time_indices_by_bdf,
    )


def _load_times_bdf(
    bdf_path: str,
) -> tuple[list, list, list, list]:
    bdf_reader = pyasdm.bdf.BDFReader()
    bdf_reader.open(bdf_path)
    bdf_header = bdf_reader.getHeader()
    """
    Times and durations are returned in the scale of the ASDM (ns).
    """

    # TODO: I'd hope this is not a general problem but for some test datasets WVR SPWs produce
    # failures related to the BDF dims:
    #
    # wvr_title = bdf_header.isWVR()
    # if wvr_title:
    #    return np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1)
    #
    # This anyway seems to happen for other BDFs, so handling it in the except ValueError below...
    all_midpoints, all_actual_times, all_intervals, all_actual_durations = (
        [],
        [],
        [],
        [],
    )
    while bdf_reader.hasSubset():
        try:
            subset = bdf_reader.getSubset(
                loadOnlyComponents={"actualTimes", "actualDurations"}
            )
        except ValueError as exc:
            # TODO: this doesn't seem to happen any longer after pyasdm 0.0.3
            # Remove if not seen.
            # Example: (cycle 3, 2015.1.00665.S/uid___A002_Xae4720_X57fe):
            # File... BDFReader.py", line 805, in _requireSDMDataSubsetMIMEPart
            #    intNum = int(projectPathParts[3])
            # ValueError: invalid literal for int() with base 10: ''
            xradio_logger().warning(f"Error in getSubset for {bdf_path=} {exc=}")
            bdf_reader.close()
            return np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1)
        except pyasdm.exceptions.BDFReaderException as exc:
            trace = traceback.format_exc()
            raise RuntimeError(
                f"BDFReaderException while trying to load actualTimes and "
                f"actualDurations for BDF: {bdf_path=}. Details: {exc}."
                f"{trace=}\n === BDF header:\n" + str(bdf_reader.getHeader())
            ) from exc

        # dims:
        # BAL ANT BAB POL / channel avg data
        # ANT BAB BIN POL / radiometer total power /
        # BAL ANT BAB SPW POL
        # BAL ANT BAB?
        # actual_times_dims = bdf_header.getAxesNames("actualTimes")

        midpoints, actual_times, intervals, actual_durations = (
            _subset_times_and_durations(bdf_header, subset)
        )
        all_midpoints.extend(midpoints)
        all_actual_times.extend(actual_times)
        all_intervals.extend(intervals)
        all_actual_durations.extend(actual_durations)

    bdf_reader.close()

    return all_midpoints, all_intervals, all_actual_times, all_actual_durations


def _subset_times_and_durations(
    bdf_header: pyasdm.bdf.BDFHeader, subset: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-integration times and durations of a subset.

    Packed subsets (``dimensionality == 0``) contain several integrations in
    one subset and have no per-time ``actualTimes`` in the BDFs seen so far.
    Their times are evenly spaced over the subset interval, as done by CASA's
    SDM filler.

    Returns ``(midpoints, actual_times, intervals, actual_durations)``.
    """
    num_time = bdf_header.getNumTime() if bdf_header.getDimensionality() == 0 else 1
    num_time = max(int(num_time), 1)

    midpoint = subset["midpointInNanoSeconds"]
    interval = subset["intervalInNanoSeconds"]
    actual_times = subset["actualTimes"]
    actual_durations = subset["actualDurations"]

    if num_time > 1:
        per_time_interval = interval / num_time
        first_integration_center = midpoint - interval / 2 + per_time_interval / 2
        midpoints = first_integration_center + np.arange(num_time) * per_time_interval
    else:
        midpoints = np.array([midpoint], dtype="float64")

    if actual_times["present"] and np.size(actual_times["arr"]) == len(midpoints):
        actual_times_values = np.asarray(actual_times["arr"], dtype="float64")
    elif actual_times["present"] and len(midpoints) == 1:
        # The array is not per-integration (for example it has baseline or
        # polarization axes). With a single integration the first value is a
        # valid representative; with packed data prefer the midpoint grid.
        actual_times_values = np.array([actual_times["arr"][0]], dtype="float64")
    else:
        actual_times_values = midpoints

    intervals = np.full(len(midpoints), interval / num_time, dtype="float64")

    if actual_durations["present"] and np.size(actual_durations["arr"]) == len(
        midpoints
    ):
        actual_durations_values = np.asarray(actual_durations["arr"], dtype="float64")
    elif actual_durations["present"] and len(midpoints) == 1:
        actual_durations_values = np.array(
            [actual_durations["arr"][0]], dtype="float64"
        )
    else:
        actual_durations_values = intervals

    return midpoints, actual_times_values, intervals, actual_durations_values
