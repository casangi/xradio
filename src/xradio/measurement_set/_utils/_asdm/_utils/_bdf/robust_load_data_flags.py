"""
Module to load data and flags binary components from BDFs.
Robust in the sense that tolerates (common) inconsistencies in the BDF metadata,
including especially incomplete or incorrect axes definitions.

For the data it loads both autoData and crossData binary components for one SPW.

For both data and flags, re-arranges the values for the different times, baselines,
and polarizations in order to produce MSv4-style ndarrays.
"""

import time
import traceback

import numpy as np
import pyasdm

from xradio._utils.logging import xradio_logger
from xradio.measurement_set._utils._asdm._utils._bdf.array_indexing import (
    find_bdfs_and_indices_in_selected_times,
)
from xradio.measurement_set._utils._asdm._utils._bdf.basebands_spws import (
    find_if_different_basebands_pols,
    find_if_different_basebands_spws,
    find_spw_in_basebands_list,
)
from xradio.measurement_set._utils._asdm._utils._bdf.bdf_description_checks import (
    check_apc,
    check_basebands,
    check_correlation_mode,
    check_num_bin,
    ensure_presence_binary_components,
    exclude_unsupported_axis_names,
)
from xradio.measurement_set._utils._asdm._utils._bdf.load_from_pyasdm_arr_trees import (
    load_flags_all_subsets_from_trees,
    load_visibilities_all_subsets_from_trees,
)
from xradio.measurement_set._utils._asdm._utils._bdf.load_from_pyasdm_subset_array import (
    define_flag_shape,
    define_visibility_shape,
    load_flags_all_subsets,
    load_visibilities_all_subsets,
)
from xradio.measurement_set._utils._asdm._utils._bdf.subset_flags import (
    expand_frequency_in_flags_subset,
    make_subset_empty_flags,
)
from xradio.measurement_set._utils._asdm._utils.correlation_mode import (
    auto_data_present,
    cross_data_present,
    effective_correlation_mode,
    validate_correlation_mode,
)


def load_visibilities_from_partition_bdfs(
    bdf_paths: list[str],
    spw_id: int,
    time_indices_by_bdf: dict,
    array_slice: tuple[slice, ...] = (
        slice(None),
        slice(None),
        slice(None),
        slice(None),
    ),
    include_correlation_mode: str = "cross_and_auto",
) -> np.ndarray:
    include_correlation_mode = validate_correlation_mode(include_correlation_mode)
    cumulative_vis = []
    start = time.perf_counter()

    if array_slice:
        bdfs_in_selected_times, bdf_time_slices = (
            find_bdfs_and_indices_in_selected_times(time_indices_by_bdf, array_slice[0])
        )
    else:
        bdfs_in_selected_times, bdf_time_slices = (
            bdf_paths,
            [slice(None, None)] * len(bdf_paths),
        )

    for bdf_path, time_slice in zip(
        bdfs_in_selected_times, bdf_time_slices, strict=True
    ):
        array_slice = (time_slice, *array_slice[1:])
        visibility_blob = load_visibilities_from_bdf(
            bdf_path,
            spw_id,
            array_slice,
            include_correlation_mode,
        )
        cumulative_vis.append(visibility_blob)

    visibility = np.concatenate(cumulative_vis)

    end = time.perf_counter()
    loaded_shape = None if visibility is None else visibility.shape
    xradio_logger().info(
        f"Loaded VISIBILITY array, with {loaded_shape=} from {len(bdf_paths)=} blobs, time: {end - start:.6}"
    )

    return visibility


def make_bdf_description(
    bdf_header: pyasdm.bdf.BDFHeader, include_correlation_mode: str = "cross_and_auto"
) -> dict:
    include_correlation_mode = validate_correlation_mode(include_correlation_mode)
    correlation_mode = bdf_header.getCorrelationMode()
    bdf_descr = {
        # packed/TIM: dimensionality == 0
        "dimensionality": bdf_header.getDimensionality(),
        "num_time": bdf_header.getNumTime(),
        "processor_type": bdf_header.getProcessorType(),
        "binary_types": bdf_header.getBinaryTypes(),
        "correlation_mode": correlation_mode,
        "selected_correlation_mode": effective_correlation_mode(
            correlation_mode, include_correlation_mode
        ),
        "include_correlation_mode": include_correlation_mode,
        "apc": bdf_header.getAPClist(),
        "num_antenna": bdf_header.getNumAntenna(),
        "basebands": bdf_header.getBasebandsList(),
    }

    return bdf_descr


def load_visibilities_from_bdf(
    bdf_path: str,
    spw_id: int,
    array_slice: tuple[slice, ...],
    include_correlation_mode: str = "cross_and_auto",
    never_reshape_from_all_spws: bool = True,
) -> np.ndarray:
    bdf_reader = pyasdm.bdf.BDFReader()
    bdf_reader.open(bdf_path)
    bdf_header = bdf_reader.getHeader()

    bdf_descr = make_bdf_description(bdf_header, include_correlation_mode)

    check_correlation_mode(bdf_descr["correlation_mode"])
    check_basebands(bdf_descr["basebands"])
    required_components = []
    if auto_data_present(bdf_descr["selected_correlation_mode"]):
        required_components.append("autoData")
    if cross_data_present(bdf_descr["selected_correlation_mode"]):
        required_components.append("crossData")
    ensure_presence_binary_components(
        required_components, bdf_descr["binary_types"], bdf_path
    )
    check_apc(bdf_descr, bdf_path)
    check_num_bin(bdf_descr, bdf_path)

    baseband_spw_idxs = find_spw_in_basebands_list(
        spw_id, bdf_descr["basebands"], bdf_path
    )
    different_channels_per_spw = find_if_different_basebands_spws(
        bdf_descr["basebands"]
    )
    guessed_shape = define_visibility_shape(bdf_descr, baseband_spw_idxs)
    try:
        if never_reshape_from_all_spws or different_channels_per_spw:
            # TODO: for "small" numbers of channels, this is assumed to be slower than the simpler version (simply reshape-based)
            # TO: integrate/replace with pyasdm.
            bdf_vis = load_visibilities_all_subsets_from_trees(
                bdf_reader, guessed_shape, baseband_spw_idxs, bdf_descr, array_slice
            )
        else:
            bdf_vis = load_visibilities_all_subsets(
                bdf_reader, guessed_shape, baseband_spw_idxs, bdf_descr, array_slice
            )
    except (RuntimeError, ValueError) as exc:
        trace = traceback.format_exc()
        raise RuntimeError(
            f"Error while loading data/visibilities from a BDF ({bdf_path=}). Details: {exc}."
            + trace
            + "BDF header:\n"
            + str(bdf_header)
        ) from exc

    return bdf_vis


def load_flags_from_partition_bdfs(
    bdf_paths: list[str],
    spw_id: int,
    time_indices_by_bdf: dict,
    array_slice: tuple[slice, ...] = (
        slice(None),
        slice(None),
        slice(None),
        slice(None),
    ),
    include_correlation_mode: str = "cross_and_auto",
) -> np.ndarray:
    include_correlation_mode = validate_correlation_mode(include_correlation_mode)
    cumulative_flag = []
    start = time.perf_counter()

    time_slice = array_slice[0] if array_slice else None
    bdfs_in_selected_times, bdf_time_indices = find_bdfs_and_indices_in_selected_times(
        time_indices_by_bdf, time_slice
    )
    for bdf_path, bdf_time_slice in zip(
        bdfs_in_selected_times, bdf_time_indices, strict=True
    ):
        array_slice = (bdf_time_slice, *array_slice[1:])
        flag_blob = load_flags_from_bdf(
            bdf_path,
            spw_id,
            array_slice,
            include_correlation_mode,
        )
        cumulative_flag.append(flag_blob)

    flag = np.concatenate(cumulative_flag)
    end = time.perf_counter()
    xradio_logger().info(
        f"Loaded FLAG array, with {flag.shape=} from {len(bdf_paths)=} blobs, time: {end - start:.6}"
    )

    return flag


def check_flags_dims(flags_dims: list[str]):
    exclude_unsupported_axis_names(flags_dims, True)


def load_flags_from_bdf(
    bdf_path: list[str],
    spw_id: int,
    array_slice: tuple[slice, ...],
    include_correlation_mode: str = "cross_and_auto",
    never_reshape_from_all_spws: bool = False,
) -> np.ndarray:
    bdf_reader = pyasdm.bdf.BDFReader()
    bdf_reader.open(bdf_path)
    bdf_header = bdf_reader.getHeader()

    check_flags_dims(bdf_header.getAxesNames("flags"))

    bdf_descr = make_bdf_description(bdf_header, include_correlation_mode)

    check_correlation_mode(bdf_descr["correlation_mode"])
    check_basebands(bdf_descr["basebands"])
    ensure_presence_binary_components(["flags"], bdf_descr["binary_types"], bdf_path)

    baseband_spw_idxs = find_spw_in_basebands_list(
        spw_id, bdf_descr["basebands"], bdf_path
    )
    different_pols_per_spw = find_if_different_basebands_pols(bdf_descr["basebands"])
    guessed_shape = define_flag_shape(bdf_descr, baseband_spw_idxs)
    try:
        if never_reshape_from_all_spws or different_pols_per_spw:
            # TODO: this is assumed to be slower than the simpler version (simply reshape-based)
            # TO: integrate/replace with in pyasdm.
            bdf_flag = load_flags_all_subsets_from_trees(
                bdf_reader,
                guessed_shape,
                bdf_descr,
                baseband_spw_idxs,
                array_slice,
            )
        else:
            bdf_flag = load_flags_all_subsets(
                bdf_reader,
                guessed_shape,
                baseband_spw_idxs,
                array_slice,
                bdf_descr["selected_correlation_mode"],
            )

        if bdf_flag is None:
            bdf_flag = make_subset_empty_flags(guessed_shape, array_slice)

    except (RuntimeError, ValueError) as exc:
        trace = traceback.format_exc()
        raise RuntimeError(
            f"Error while loading flags from a BDF ({bdf_path=}). Details: {exc}."
            + trace
            + "BDF header:"
            + str(bdf_header)
        ) from exc

    bdf_flag_expanded = expand_frequency_in_flags_subset(
        bdf_flag, bdf_descr, baseband_spw_idxs[0], baseband_spw_idxs[1], array_slice
    )

    return bdf_flag_expanded
