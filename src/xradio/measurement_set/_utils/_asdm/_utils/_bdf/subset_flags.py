"""
Flag helpers for one BDF subset.

These functions work on the flag array of a single subset, before and after
the per-SPW flags are expanded to the frequency axis of the data.
"""

import numpy as np

from xradio.measurement_set._utils._asdm._utils._bdf.shapes import (
    add_cross_and_auto_flag_shapes,
    full_shape_to_output_filled_flags_shape,
)
from xradio.measurement_set._utils._asdm._utils.correlation_mode import (
    auto_data_present,
    cross_data_present,
)


def make_subset_empty_flags(
    guessed_shape: dict[str, tuple[int, ...]],
    array_slice: tuple[slice, ...] | None,
    selected_mode=None,
) -> np.ndarray:
    """All-False flags with the shape of the selected flag elements.

    This is the explicit fallback used when a BDF has no readable flags.

    Parameters
    ----------
    guessed_shape : dict[str, tuple[int, ...]]
        Shapes of the cross and auto flag blocks.
    array_slice : tuple[slice, ...] or None
        Selection over ``(time, baseline, frequency, polarization)``. Only the
        time, baseline and polarization entries are applied here: the returned
        array has no frequency axis yet, as the BDF flags are per SPW. The
        selection is implicit in the shape of the result.
    selected_mode : pyasdm.enumerations.CorrelationMode or None
        Correlation products to expose. ``None`` keeps both blocks.

    Returns
    -------
    np.ndarray
        Boolean array of shape ``(time, baseline, polarization)`` after the
        selection.
    """
    if selected_mode is None:
        shape = add_cross_and_auto_flag_shapes(guessed_shape)
    elif cross_data_present(selected_mode) and auto_data_present(selected_mode):
        shape = add_cross_and_auto_flag_shapes(guessed_shape)
    elif cross_data_present(selected_mode):
        shape = guessed_shape["cross"]
    else:
        shape = guessed_shape["auto"]
    shape = full_shape_to_output_filled_flags_shape(shape)
    flags = np.zeros(shape, dtype="bool")
    if array_slice:
        flags = flags[array_slice[0], array_slice[1], array_slice[3]]

    return flags


def expand_frequency_in_flags_subset(
    flag_subset: np.ndarray,
    bdf_descr: dict,
    baseband_idx: int,
    spw_idx: int,
    array_slice: tuple[slice, ...] | None,
) -> np.ndarray:
    """Expand per-SPW flags to the frequency axis of the data.

    The BDF flags binary components do not give flags per channel. This turns
    an ndarray with dimensions ``(time, baseline, polarization)`` into an MSv4
    flag array with dimensions ``(time, baseline, frequency, polarization)``.

    Parameters
    ----------
    flag_subset : np.ndarray
        Flags for one SPW, with shape ``(time, baseline, polarization)`` or
        ``(time, polarization)``.
    bdf_descr : dict
        BDF description, used for the number of spectral points.
    baseband_idx : int
        Baseband index of the selected SPW.
    spw_idx : int
        Spectral-window index within the baseband.
    array_slice : tuple[slice, ...] or None
        Selection over ``(time, baseline, frequency, polarization)``.

    Returns
    -------
    np.ndarray
        Flags expanded along the frequency axis.
    """
    if array_slice and len(array_slice) >= 3 and isinstance(array_slice[2], int):
        return flag_subset

    if (
        not array_slice
        or not array_slice[2]
        or (
            isinstance(array_slice[2], slice)
            and (array_slice[2].start is None or array_slice[2].stop is None)
        )
    ):
        frequency_len = bdf_descr["basebands"][baseband_idx]["spectralWindows"][
            spw_idx
        ]["numSpectralPoint"]
    else:
        if array_slice[2].step:
            frequency_len = len(
                range(array_slice[2].start, array_slice[2].stop, array_slice[2].step)
            )
        else:
            frequency_len = len(range(array_slice[2].start, array_slice[2].stop))

    if len(flag_subset.shape) == 3:
        expanded_shape = (
            flag_subset.shape[0:2] + (frequency_len,) + flag_subset.shape[-1:]
        )
        flag_subset = np.broadcast_to(flag_subset[:, :, np.newaxis, :], expanded_shape)
    else:
        expanded_shape = (
            flag_subset.shape[0:1] + (frequency_len,) + flag_subset.shape[-1:]
        )
        flag_subset = np.broadcast_to(flag_subset[:, np.newaxis, :], expanded_shape)

    return flag_subset
