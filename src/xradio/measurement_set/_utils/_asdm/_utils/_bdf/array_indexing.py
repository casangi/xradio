"""
Functions related to indexing of the dimensions of the VISIBILITY and FLAG arrays.
"""

from xradio.measurement_set._utils._asdm._utils.correlation_mode import (
    auto_data_present,
    cross_data_present,
    selected_correlation_mode,
)


def make_cross_auto_ranges(
    baseline_selection: slice | int | None,
    bdf_descr: dict,
    cross_baseline_len: int,
    antenna_len: int,
) -> tuple[slice | int | None, slice | int | None]:
    """Map a baseline selection onto the cross and auto blocks.

    Returns the selection for each block, or ``None`` when the block is not
    part of the selected correlation products or the selection is empty.
    """
    selected_mode = selected_correlation_mode(bdf_descr)
    include_cross = cross_data_present(selected_mode) and cross_data_present(
        bdf_descr.get("correlation_mode")
    )
    include_auto = auto_data_present(selected_mode)

    cross_selection, auto_selection = calc_auto_cross_baseline_slices(
        baseline_selection, cross_baseline_len, antenna_len, include_cross
    )
    if not include_cross or is_empty_selection(cross_selection, cross_baseline_len):
        cross_selection = None
    if not include_auto or is_empty_selection(auto_selection, antenna_len):
        auto_selection = None
    return cross_selection, auto_selection


def make_time_bounds_from_selection(
    array_slice: tuple[slice, ...] | None,
) -> tuple[int, int | None]:
    """Return the time bounds ``(start, stop)`` of a selection.

    ``stop`` is ``None`` when the selection is open-ended. An integer
    selection is turned into the one-element range ``[index, index + 1)``.
    """
    time_slice = array_slice[0] if array_slice else slice(None)
    if isinstance(time_slice, int):
        return time_slice, time_slice + 1
    return time_slice.start or 0, time_slice.stop


def make_subset_time_slice(
    time_index: int,
    time_len: int,
    time_min: int,
    time_max: int | None,
) -> slice:
    """Portion of one subset that falls inside the requested time range.

    ``time_index`` is the first time of the subset in the overall time axis,
    ``time_len`` the number of times the subset contains, and ``time_min`` /
    ``time_max`` the requested range (``time_max=None`` means open-ended).
    """
    stop = time_len if time_max is None else min(time_max - time_index, time_len)
    return slice(max(time_min - time_index, 0), stop)


def is_empty_selection(selection: slice | int | None, length: int) -> bool:
    """Whether a selection takes no element from an axis of the given length."""
    if isinstance(selection, slice):
        return len(range(*selection.indices(length))) == 0
    return False


def min_max_from_dimension_slice(
    dimension_slice: slice | None, default_min: int, default_max: int
) -> [int, int]:
    if isinstance(dimension_slice, int):
        dimension_idx_min = dimension_slice
        dimension_idx_max = dimension_slice + 1
    elif isinstance(dimension_slice, slice):
        if dimension_slice.start is not None:
            dimension_idx_min = max(dimension_slice.start, default_min)
        else:
            dimension_idx_min = default_min

        if dimension_slice.stop is not None:
            dimension_idx_max = min(dimension_slice.stop, default_max)
        else:
            dimension_idx_max = default_max
    else:
        dimension_idx_min = default_min
        dimension_idx_max = default_max

    return dimension_idx_min, dimension_idx_max


def find_bdfs_and_indices_in_selected_times(
    time_indices_by_bdf: dict, time_slice: slice | int
) -> tuple[list[str], list[slice]]:
    """Produces:
    - 1) the list of BDFs (names) corresponding to a time slice,
    - 2) star/stop indices local to every BDF, as slices
    """
    if (
        time_slice is None
        or isinstance(time_slice, slice)
        and time_slice.start is None
        and time_slice.stop is None
    ):
        return _make_all_bdf_paths_and_slices(time_indices_by_bdf)

    bdf_paths = time_indices_by_bdf["bdf_names"]
    bdf_start_indices = time_indices_by_bdf["bdf_start"]

    (start_first_found, start_last_found), bdf_slice = _find_index_in_bdf_start_indices(
        time_slice, bdf_start_indices
    )
    if isinstance(time_slice, int):
        bdfs_in_selected_times = bdf_paths[bdf_slice]
        index_within_bdf = time_slice - start_first_found
        time_slices_for_bdfs = [slice(index_within_bdf, index_within_bdf + 1)]

    elif isinstance(time_slice, slice):
        bdfs_in_selected_times = bdf_paths[bdf_slice]

        bdf_slice_len = bdf_slice.stop - bdf_slice.start
        if bdf_slice_len == 1:
            slice_start = (
                0 if time_slice.start is None else time_slice.start - start_first_found
            )
            slice_stop = (
                bdf_start_indices[bdf_slice.stop]
                - bdf_start_indices[bdf_slice.stop - 1]
                if time_slice.stop is None
                else time_slice.stop - start_first_found
            )
            time_slices_for_bdfs = [slice(slice_start, slice_stop)]
        elif bdf_slice_len > 1:
            time_slices_for_bdfs = _make_time_slices_for_multiple_bdfs(
                time_slice,
                start_first_found,
                start_last_found,
                bdf_slice,
                bdf_start_indices,
            )

    return bdfs_in_selected_times, time_slices_for_bdfs


def _make_all_bdf_paths_and_slices(
    time_indices_by_bdf,
) -> tuple[list[str], list[slice]]:
    bdf_paths = time_indices_by_bdf["bdf_names"]
    bdf_slices = [
        slice(
            0,
            time_indices_by_bdf["bdf_start"][idx + 1]
            - time_indices_by_bdf["bdf_start"][idx],
        )
        for idx in range(0, len(bdf_paths))
    ]
    return bdf_paths, bdf_slices


def _make_time_slices_for_multiple_bdfs(
    time_slice: slice,
    start_first_found: int,
    start_last_found: int,
    bdf_slice: slice,
    bdf_start_indices: list[int],
) -> list[slice]:
    first_start = (
        0 if time_slice.start is None else time_slice.start - start_first_found
    )
    time_slices_for_bdfs = [
        slice(
            first_start,
            bdf_start_indices[bdf_slice.start + 1] - start_first_found,
        )
    ]

    middle_slices = [
        slice(0, bdf_start_indices[idx + 1] - bdf_start_indices[idx])
        for idx in range(bdf_slice.start + 1, bdf_slice.stop - 1)
    ]
    time_slices_for_bdfs.extend(middle_slices)

    last_stop = (
        bdf_start_indices[bdf_slice.stop] - start_last_found
        if time_slice.stop is None
        else time_slice.stop - start_last_found
    )
    time_slices_for_bdfs.append(slice(0, last_stop))

    return time_slices_for_bdfs


def _find_index_in_bdf_start_indices(
    time_slice: int | slice, bdf_start_indices: list[int]
) -> tuple[tuple[int, int], slice]:
    """Binary search through BDF start (time) indices (used as start/stop boundaries).
    Keeps absolute indices, does not shift to relative indices within BDFs."""

    if isinstance(time_slice, int):
        bdf_index_first = _search_index_in_bdf_time_starts(
            time_slice, bdf_start_indices
        )
        bdf_index_last = bdf_index_first
    elif isinstance(time_slice, slice):
        if time_slice.start is None:
            bdf_index_first = 0
        else:
            bdf_index_first = _search_index_in_bdf_time_starts(
                time_slice.start, bdf_start_indices
            )
        if time_slice.stop is None:
            bdf_index_last = len(bdf_start_indices) - 2
        else:
            bdf_index_last = _search_index_in_bdf_time_starts(
                time_slice.stop - 1, bdf_start_indices
            )

    result = (
        (
            bdf_start_indices[bdf_index_first],
            bdf_start_indices[bdf_index_last],
        ),
        slice(bdf_index_first, bdf_index_last + 1),
    )
    return result


def _search_index_in_bdf_time_starts(index: int, bdf_start: list[int]) -> int:
    len_bdf_start = len(bdf_start)
    if len_bdf_start <= 1:
        return len(bdf_start) - 1

    left_index = 0
    right_index = len(bdf_start) - 1
    while left_index <= right_index:
        middle_index = (left_index + right_index) // 2
        if bdf_start[middle_index] <= index and (
            middle_index + 1 == len_bdf_start or index < bdf_start[middle_index + 1]
        ):
            return middle_index

        if bdf_start[middle_index] > index:
            right_index = middle_index - 1
        else:
            left_index = middle_index + 1

    return middle_index


def calc_auto_cross_baseline_slices(
    array_slice_baseline: slice | int,
    cross_baseline_len: int,
    nantennas: int,
    cross_data_present: bool,
) -> tuple[slice, slice]:
    """
    Indexing/selecting slices for baseline dimension need special treatment because some baselines are
    loaded from the crossData binary component (cross-correlations, loaded as first block) and some
    others are loaded from the autoData binary components (auto-correlations, loaded as a second block).

    This function maps the overall VISIBILITY baseline dimension indices into separate indices for the
    autoData and crossData binary components of the BDFs.

    Turns an overall slice for indexing/selecting baseline id into separate slices for the
    - cross correlations (to be loaded from crossData binary component)
    - the auto correlations (to be loaded form the autoData binary component).
    When either of them is not used (are not within the overall start/stop), their array selection slices
    are set to None (meaning the selection does not take anything from them, as opposed to a
    slice(None, None) which means all is selected).
    """
    auto_baseline_slice = None
    cross_baseline_slice = None
    skip_cross_slice = skip_auto_slice = False

    if not cross_data_present:
        cross_baseline_slice = None
        auto_baseline_slice = array_slice_baseline

    elif isinstance(array_slice_baseline, slice):
        if not array_slice_baseline.start:
            # All global slice => all cross + all auto slices
            cross_start = auto_start = array_slice_baseline.start
        elif array_slice_baseline.start >= cross_baseline_len:
            # All on the auto (second) half
            skip_cross_slice = True
            auto_start = array_slice_baseline.start - cross_baseline_len
        else:
            # Some on the cross (first) half and more on the auto (second) half
            cross_start = array_slice_baseline.start
            auto_start = 0

        if not array_slice_baseline.stop:
            cross_stop = auto_stop = array_slice_baseline.stop
        elif array_slice_baseline.stop >= cross_baseline_len:
            # Part in cross (first) half, and part in auto (second) half
            cross_stop = cross_baseline_len
            auto_stop = array_slice_baseline.stop - cross_baseline_len
        else:
            # All on the cross (first) half
            cross_stop = array_slice_baseline.stop
            skip_auto_slice = True

        if not skip_auto_slice:
            auto_baseline_slice = slice(auto_start, auto_stop)
        if not skip_cross_slice:
            cross_baseline_slice = slice(cross_start, cross_stop)

    elif isinstance(array_slice_baseline, int):
        if array_slice_baseline < cross_baseline_len:
            cross_baseline_slice = array_slice_baseline
        elif array_slice_baseline >= cross_baseline_len and array_slice_baseline < (
            cross_baseline_len + nantennas
        ):
            auto_baseline_slice = array_slice_baseline - cross_baseline_len
        else:
            raise RuntimeError(
                "Unexpected value (too high) of int {array_slice_baseline=}, with {cross_baseline_len=}, {nantennas=}"
            )

    else:
        raise RuntimeError(
            "Unexpected type of {array_slice_baseline=}, {type(array_slice_baseline)=}"
        )

    return cross_baseline_slice, auto_baseline_slice


def find_data_components_needed(
    array_slice: slice | None, bdf_descr: dict
) -> list[str]:
    # For full partition (MSv4) loading we'd load both cross and auto, but depending on indexing/selection we
    # might not need either auto (if indices are lower than the beginning of the auto-correlations) or cross
    # (if indices are higher)
    #
    # Returns a subset of or {"autoData", "crossData"}

    if not array_slice:
        return ["autoData", "crossData"]

    selected_mode = selected_correlation_mode(bdf_descr)
    has_cross = cross_data_present(selected_mode)
    has_auto = auto_data_present(selected_mode)
    antenna_len = bdf_descr["num_antenna"]
    cross_baseline_len = int(antenna_len * (antenna_len - 1) / 2)

    cross_baseline_slice, auto_baseline_slice = calc_auto_cross_baseline_slices(
        array_slice[1], cross_baseline_len, antenna_len, has_cross
    )
    if not has_cross or is_empty_selection(cross_baseline_slice, cross_baseline_len):
        cross_baseline_slice = None
    if not has_auto or is_empty_selection(auto_baseline_slice, antenna_len):
        auto_baseline_slice = None

    components_needed = []
    if auto_baseline_slice is not None:
        components_needed.append("autoData")
    if cross_baseline_slice is not None:
        components_needed.append("crossData")

    return components_needed
