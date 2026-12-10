"""
Module that could be moved to a BDFReader.getNDArray() method in
pyasdm or could stay here, as a function injected to either
BDFReader.getNDArrays() (the "loadOneSPWFunction").

Defines the function responsible for loading visibilities from the
crossData and autoData binary component arrays, to be used in
BDFReader.getNDArray().
"""

import os
import typing

import numpy as np
import pyasdm

from xradio.measurement_set._utils._asdm._utils._bdf.array_indexing import (
    calc_auto_cross_baseline_slices,
    is_empty_selection,
    min_max_from_dimension_slice,
)
from xradio.measurement_set._utils._asdm._utils._bdf.basebands_spws import (
    find_spw_in_basebands_list,
)


def load_visibilities_one_spw_to_ndarray(
    component_name: str,
    overall_spw_idx: int,
    bdf_file: typing.BinaryIO,
    data_type: np.dtype,  # ???
    elements_count: int,  # ???
    bdf_descr: dict,
    components_to_load: list[str],
    guessed_shape: tuple[int, ...],
    array_slice: tuple[slice, ...],
) -> np.ndarray:
    """
    Function meant to be passed to pyasdm.BDFReader.getNDArrays as
    loader function that does "load data from one SPW only, skipping
    all other SPWs".

    It is expected that pyasdm.BDFReader.getNDArrays will call it for
    the required binary components (crossData and/or autoData) and
    assemble them into an MSv4 style ndarray (with dims time, baseline,
    frequency, polarization).
    """

    spw_chan_lens = [
        bdf_descr["basebands"][bb_idx]["spectralWindows"][spw_idx]["numSpectralPoint"]
        for bb_idx in range(0, len(bdf_descr["basebands"]))
        for spw_idx in range(0, len(bdf_descr["basebands"][bb_idx]["spectralWindows"]))
    ]

    cross_data_present = (
        bdf_descr["correlation_mode"]
        == pyasdm.enumerations.CorrelationMode.CROSS_AND_AUTO
    )
    cross_baseline_len = guessed_shape[1]
    nantennas = guessed_shape[2]
    cross_baseline_slice, auto_baseline_slice = calc_auto_cross_baseline_slices(
        array_slice[1], cross_baseline_len, nantennas, cross_data_present
    )
    if is_empty_selection(cross_baseline_slice, cross_baseline_len):
        cross_baseline_slice = None
    if is_empty_selection(auto_baseline_slice, nantennas):
        auto_baseline_slice = None

    vis_one_spw = None
    if (
        component_name == "autoData"
        and "autoData" in components_to_load
        and auto_baseline_slice is not None
    ):
        auto_array_slice = (array_slice[0], auto_baseline_slice, *array_slice[2:])
        vis_one_spw = _load_vis_one_spw_auto_data_from_tree(
            bdf_file,
            guessed_shape,
            spw_chan_lens,
            overall_spw_idx,
            np.dtype("float32"),
            elements_count,
            auto_array_slice,
        )

        # squeeze baseline_id dim
        if isinstance(auto_baseline_slice, int):
            vis_one_spw = np.squeeze(vis_one_spw, 1)

        if cross_data_present and vis_one_spw is not None:
            vis_one_spw = vis_one_spw.astype("complex64")

    elif (
        component_name == "crossData"
        and "crossData" in components_to_load
        and cross_baseline_slice is not None
    ):
        baseband_spw_idxs = find_spw_in_basebands_list(
            overall_spw_idx, bdf_descr["basebands"], bdf_file.name
        )

        baseband_description = bdf_descr["basebands"][baseband_spw_idxs[0]]
        spw_descr = baseband_description["spectralWindows"][baseband_spw_idxs[1]]
        scale_factor = spw_descr["scaleFactor"] or 1
        processor_type = bdf_descr["processor_type"]
        cross_array_slice = (
            array_slice[0],
            cross_baseline_slice,
            *array_slice[2:4],
        )
        vis_one_spw = _load_vis_one_spw_cross_data_from_tree(
            bdf_file,
            guessed_shape,
            spw_chan_lens,
            overall_spw_idx,
            data_type,
            scale_factor,
            processor_type,
            cross_array_slice,
        )
        # squeeze baseline_id dim
        if isinstance(cross_baseline_slice, int):
            vis_one_spw = np.squeeze(vis_one_spw, 1)

    return vis_one_spw


def _load_vis_one_spw_auto_data_from_tree(
    bdf_file: np.ndarray,
    guessed_shape: tuple[int, ...],
    spw_chan_lens: list[int],
    overall_spw_idx: int,
    data_type: np.dtype,
    elements_count: int,
    array_slice: tuple[int, ...],
) -> np.ndarray:
    polarization_len = guessed_shape[-2]
    if polarization_len == 3:
        sd_polarization_len = 4
    else:
        sd_polarization_len = polarization_len
    auto_offset_addition_before = (
        np.sum(spw_chan_lens[0:overall_spw_idx], dtype=int) * sd_polarization_len
    )
    auto_offset_addition_after = (
        np.sum(spw_chan_lens[overall_spw_idx:], dtype=int) * sd_polarization_len
    )
    auto_offset_addition_both = auto_offset_addition_before + auto_offset_addition_after
    antenna_len = guessed_shape[2]
    spw_channel_len = spw_chan_lens[overall_spw_idx]

    time_len = guessed_shape[0]
    if time_len == 1:
        time_min, time_max = 0, 1
    else:
        time_min, time_max = min_max_from_dimension_slice(array_slice[0], 0, time_len)
    antenna_min, antenna_max = min_max_from_dimension_slice(
        array_slice[1], 0, antenna_len
    )
    frequency_min, frequency_max = min_max_from_dimension_slice(
        array_slice[2], 0, spw_channel_len
    )
    polarization_min, polarization_max = min_max_from_dimension_slice(
        array_slice[3], 0, sd_polarization_len
    )
    component_offset = bdf_file.tell()
    itemsize = np.dtype(data_type).itemsize
    auto_stride_per_time = antenna_len * auto_offset_addition_both
    vis_subset_integrations = []
    for time_idx in np.arange(time_min, time_max):
        vis_auto_strides = []
        for antenna_idx in np.arange(antenna_min, antenna_max):
            offset = (
                time_idx * auto_stride_per_time
                + antenna_idx * auto_offset_addition_both
                + auto_offset_addition_before
                + frequency_min * sd_polarization_len
            )
            one_antenna_count = (frequency_max - frequency_min) * sd_polarization_len
            bdf_file.seek(component_offset + offset * itemsize, os.SEEK_SET)
            spw_floats = np.fromfile(bdf_file, dtype=data_type, count=one_antenna_count)

            if polarization_len != 3:
                spw_values = spw_floats.reshape(
                    (frequency_max - frequency_min, sd_polarization_len)
                )
            else:
                # autoData: "The choice of a real- vs. complex-valued datum is dependent upon the
                # polarization product...parallel-hand polarizations are real-valued, while cross-hand
                # polarizations are complex-valued".
                spw_floats = spw_floats.reshape(
                    (frequency_max - frequency_min, sd_polarization_len)
                )
                spw_values = np.concatenate(
                    [
                        spw_floats[:, [0]],
                        spw_floats[:, [1]] + 1j * spw_floats[:, [2]],
                        spw_floats[:, [3]],
                    ],
                    axis=1,
                )

            if polarization_max - polarization_min != polarization_len:
                spw_values = spw_values[..., polarization_min:polarization_max]

            vis_auto_strides.append(spw_values)

        vis_subset_integrations.append(np.stack(vis_auto_strides))

    vis_subset = np.stack(vis_subset_integrations)
    return vis_subset


def _load_vis_one_spw_cross_data_from_tree(
    bdf_file: np.ndarray,
    guessed_shape: tuple[int, ...],
    spw_chan_lens: list[int],
    overall_spw_idx: int,
    data_type: np.dtype,
    scale_factor: float,
    processor_type: pyasdm.enumerations.ProcessorType,
    array_slice: tuple[slice, ...],
) -> np.ndarray:
    polarization_len = guessed_shape[-2]
    cross_offset_addition_before = (
        np.sum(spw_chan_lens[0:overall_spw_idx], dtype=int) * polarization_len * 2
    )
    cross_offset_addition_after = (
        np.sum(spw_chan_lens[overall_spw_idx:], dtype=int) * polarization_len * 2
    )
    cross_offset_both = cross_offset_addition_before + cross_offset_addition_after
    baseline_len = guessed_shape[1]
    baseline_min, baseline_max = min_max_from_dimension_slice(
        array_slice[1], 0, baseline_len
    )
    spw_channel_len = spw_chan_lens[overall_spw_idx]
    frequency_min, frequency_max = min_max_from_dimension_slice(
        array_slice[2], 0, spw_channel_len
    )
    polarization_min, polarization_max = min_max_from_dimension_slice(
        array_slice[3], 0, polarization_len
    )
    component_offset = bdf_file.tell()
    itemsize = np.dtype(data_type).itemsize
    time_len = guessed_shape[0]
    time_min, time_max = min_max_from_dimension_slice(array_slice[0], 0, time_len)
    cross_stride_per_time = baseline_len * cross_offset_both
    vis_times = []
    for time_idx in np.arange(time_min, time_max):
        vis_cross_strides = []
        for baseline_idx in np.arange(baseline_min, baseline_max):
            offset = (
                time_idx * cross_stride_per_time
                + baseline_idx * cross_offset_both
                + cross_offset_addition_before
            )
            if processor_type == pyasdm.enumerations.ProcessorType.CORRELATOR:
                offset += frequency_min * polarization_len * 2
                one_baseline_count = (
                    (frequency_max - frequency_min) * polarization_len * 2
                )
                bdf_file.seek(component_offset + offset * itemsize, os.SEEK_SET)
                spw_vis = np.fromfile(
                    bdf_file, dtype=data_type, count=one_baseline_count
                )
                spw_vis = spw_vis.reshape((int(spw_vis.size / 2), 2))
                spw_vis = spw_vis[:, 0] + 1j * spw_vis[:, 1]
                spw_vis /= scale_factor
                spw_vis = spw_vis.reshape(
                    (frequency_max - frequency_min, polarization_len)
                )

            else:
                # radiometer / spectrometer, real-valued data
                offset = offset // 2 + frequency_min * polarization_len
                one_baseline_count = (frequency_max - frequency_min) * polarization_len
                bdf_file.seek(component_offset + offset * itemsize, os.SEEK_SET)
                spw_values = np.fromfile(
                    bdf_file, dtype=data_type, count=one_baseline_count
                )
                spw_values = (
                    spw_values.reshape(
                        (frequency_max - frequency_min, polarization_len)
                    )
                    / scale_factor
                )
                spw_vis = spw_values

            if polarization_max - polarization_min != polarization_len:
                spw_vis = spw_vis[..., polarization_min:polarization_max]

            vis_cross_strides.append(spw_vis)

        vis_times.append(np.stack(vis_cross_strides))

    vis_subset = np.stack(vis_times)
    return vis_subset
