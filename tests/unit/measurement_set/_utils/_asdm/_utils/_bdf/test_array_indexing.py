import pyasdm
import pytest


@pytest.mark.parametrize(
    "input_slice, default_min, default_max, expected_result",
    [
        (slice(None, None), 0, 33, (0, 33)),
        (slice(0, None), 0, 33, (0, 33)),
        (slice(10, None), 0, 133, (10, 133)),
        (slice(None, 20), 0, 233, (0, 20)),
        (slice(None, 34), 0, 333, (0, 34)),
        (slice(30, 40), 0, 40, (30, 40)),
        (0, 0, 33, (0, 1)),
        (3, 0, 4, (3, 4)),
        (4, 3, 1112, (4, 5)),
        (None, 0, 33, (0, 33)),
        (None, 10, 12, (10, 12)),
    ],
)
def test_min_max_from_dimension_slice(
    input_slice, default_min, default_max, expected_result
):
    from xradio.measurement_set._utils._asdm._utils._bdf.array_indexing import (
        min_max_from_dimension_slice,
    )

    result = min_max_from_dimension_slice(input_slice, default_min, default_max)
    assert result == expected_result


time_indices_by_bdf_simple_3 = {
    "bdf_names": ["a", "b", "c"],
    "bdf_start": [0, 10, 15, 25],
}


@pytest.mark.parametrize(
    "input_time_indices_by_bdf, input_time_slice, expected_bdfs, expected_bdf_time_slices",
    [
        (
            time_indices_by_bdf_simple_3,
            None,
            time_indices_by_bdf_simple_3["bdf_names"],
            [slice(0, 10, None), slice(0, 5, None), slice(0, 10, None)],
        ),
        # single BDF
        (time_indices_by_bdf_simple_3, 0, ["a"], [slice(0, 1)]),
        (time_indices_by_bdf_simple_3, slice(0, 1), ["a"], [slice(0, 1)]),
        (time_indices_by_bdf_simple_3, slice(None, 1), ["a"], [slice(0, 1)]),
        (time_indices_by_bdf_simple_3, slice(2, 8), ["a"], [slice(2, 8)]),
        (time_indices_by_bdf_simple_3, slice(0, 7), ["a"], [slice(0, 7)]),
        (time_indices_by_bdf_simple_3, 4, ["a"], [slice(4, 5)]),
        (time_indices_by_bdf_simple_3, 9, ["a"], [slice(9, 10)]),
        (time_indices_by_bdf_simple_3, 10, ["b"], [slice(0, 1)]),
        (time_indices_by_bdf_simple_3, 14, ["b"], [slice(4, 5)]),
        (time_indices_by_bdf_simple_3, slice(10, 11), ["b"], [slice(0, 1)]),
        (time_indices_by_bdf_simple_3, slice(10, 15), ["b"], [slice(0, 5)]),
        (
            time_indices_by_bdf_simple_3,
            slice(15, None),
            ["c"],
            [slice(0, 10)],
        ),
        (time_indices_by_bdf_simple_3, 19, ["c"], [slice(4, 5)]),
        (time_indices_by_bdf_simple_3, 20, ["c"], [slice(5, 6)]),
        (time_indices_by_bdf_simple_3, 21, ["c"], [slice(6, 7)]),
        (time_indices_by_bdf_simple_3, slice(19, None), ["c"], [slice(4, 10)]),
        (time_indices_by_bdf_simple_3, slice(15, 16), ["c"], [slice(0, 1)]),
        (time_indices_by_bdf_simple_3, slice(15, 20), ["c"], [slice(0, 5)]),
        (time_indices_by_bdf_simple_3, slice(15, 25), ["c"], [slice(0, 10)]),
        # Multiple BDFs
        (
            time_indices_by_bdf_simple_3,
            slice(10, None),
            ["b", "c"],
            [slice(0, 5), slice(0, 10)],
        ),
        (
            time_indices_by_bdf_simple_3,
            slice(14, None),
            ["b", "c"],
            [slice(4, 5), slice(0, 10)],
        ),
        (
            time_indices_by_bdf_simple_3,
            slice(0, None),
            ["a", "b", "c"],
            [slice(0, 10), slice(0, 5), slice(0, 10)],
        ),
        (
            time_indices_by_bdf_simple_3,
            slice(None, None),
            ["a", "b", "c"],
            [slice(0, 10), slice(0, 5), slice(0, 10)],
        ),
        (
            time_indices_by_bdf_simple_3,
            slice(0, 25),
            ["a", "b", "c"],
            [slice(0, 10), slice(0, 5), slice(0, 10)],
        ),
        (
            time_indices_by_bdf_simple_3,
            slice(2, 23),
            ["a", "b", "c"],
            [slice(2, 10), slice(0, 5), slice(0, 8)],
        ),
        (
            time_indices_by_bdf_simple_3,
            slice(None, 25),
            ["a", "b", "c"],
            [slice(0, 10), slice(0, 5), slice(0, 10)],
        ),
        (
            time_indices_by_bdf_simple_3,
            slice(0, 15),
            ["a", "b"],
            [slice(0, 10), slice(0, 5)],
        ),
        (
            time_indices_by_bdf_simple_3,
            slice(9, 14),
            ["a", "b"],
            [slice(9, 10), slice(0, 4)],
        ),
        (
            time_indices_by_bdf_simple_3,
            slice(None, 15),
            ["a", "b"],
            [slice(0, 10), slice(0, 5)],
        ),
        # out-of-range:
        (time_indices_by_bdf_simple_3, 28, [], [slice(3, 4)]),
        (time_indices_by_bdf_simple_3, 25, [], [slice(0, 1)]),
    ],
)
def test_find_bdfs_and_indices_in_selected_times(
    input_time_indices_by_bdf, input_time_slice, expected_bdfs, expected_bdf_time_slices
):
    from xradio.measurement_set._utils._asdm._utils._bdf.robust_load_data_flags import (
        find_bdfs_and_indices_in_selected_times,
    )

    bdfs_in_selected_times, bdf_time_slices = find_bdfs_and_indices_in_selected_times(
        input_time_indices_by_bdf, input_time_slice
    )
    assert bdfs_in_selected_times == expected_bdfs
    assert bdf_time_slices == expected_bdf_time_slices


@pytest.mark.parametrize(
    "input_index, input_bdf_start, expected_result",
    [
        (0, [1, 3], 0),  # index requested is lower than the first BDF start
        (3, [1, 3], 1),
        (0, [1], 0),  # one start only
        (1, [0], 0),
    ],
)
def test__search_index_in_bdf_time_starts_corner_cases(
    input_index, input_bdf_start, expected_result
):
    from xradio.measurement_set._utils._asdm._utils._bdf.array_indexing import (
        _search_index_in_bdf_time_starts,
    )

    found_index = _search_index_in_bdf_time_starts(input_index, input_bdf_start)
    assert found_index == expected_result


def test_calc_auto_cross_baseline_slices_wrong_type():
    from xradio.measurement_set._utils._asdm._utils._bdf.array_indexing import (
        calc_auto_cross_baseline_slices,
    )

    with pytest.raises(RuntimeError, match="Unexpected type"):
        _result = calc_auto_cross_baseline_slices(3.4, 10, 5, True)


def test_calc_auto_cross_baseline_slices_wrong_value():
    from xradio.measurement_set._utils._asdm._utils._bdf.array_indexing import (
        calc_auto_cross_baseline_slices,
    )

    with pytest.raises(RuntimeError, match="Unexpected value"):
        _result = calc_auto_cross_baseline_slices(3333, 10, 5, True)


@pytest.mark.parametrize(
    "input_slice, cross_baseline_len, nantennas, cross_data_present, expected_result",
    [
        (slice(None, None), 21, 7, True, (slice(None, None), slice(None, None))),
        (slice(None, None), 21, 7, False, (None, slice(None, None))),
        (slice(0, None), 21, 7, True, (slice(0, None), slice(0, None))),
        (slice(0, None), 21, 7, False, (None, slice(0, None))),
        (slice(10, None), 21, 7, True, (slice(10, None), slice(0, None))),
        (slice(10, None), 21, 7, False, (None, slice(10, None))),
        (slice(None, 20), 21, 7, True, (slice(None, 20), None)),
        (slice(None, 20), 21, 7, False, (None, slice(None, 20))),
        (slice(None, 34), 21, 7, True, (slice(None, 21), slice(None, 13))),
        (slice(None, 34), 21, 7, False, (None, slice(None, 34))),
        (slice(30, 40), 21, 7, True, (None, slice(9, 19))),
        (slice(30, 40), 21, 7, False, (None, slice(30, 40))),
        (0, 21, 7, True, (0, None)),
        (0, 21, 7, False, (None, 0)),
        (3, 21, 7, True, (3, None)),
        (3, 21, 7, False, (None, 3)),
        (24, 21, 7, True, (None, 3)),
        (24, 21, 7, False, (None, 24)),
    ],
)
def test_calc_auto_cross_baseline_slices(
    input_slice, cross_baseline_len, nantennas, cross_data_present, expected_result
):
    from xradio.measurement_set._utils._asdm._utils._bdf.array_indexing import (
        calc_auto_cross_baseline_slices,
    )

    result = calc_auto_cross_baseline_slices(
        input_slice, cross_baseline_len, nantennas, cross_data_present
    )
    assert result == expected_result


dummy_bdf_descr_auto = {
    "correlation_mode": pyasdm.enumerations.CorrelationMode.AUTO_ONLY,
    "num_antenna": 11,
}
dummy_bdf_descr_cross = {
    "correlation_mode": pyasdm.enumerations.CorrelationMode.CROSS_AND_AUTO,
    "num_antenna": 3,
}


@pytest.mark.parametrize(
    "input_slice, input_bdf_descr, expected_result",
    [
        (None, None, ["autoData", "crossData"]),
        ((None, slice(None, None), None, None), dummy_bdf_descr_auto, ["autoData"]),
        ((None, slice(0, 3), None, None), dummy_bdf_descr_auto, ["autoData"]),
        ((None, 2, None, None), dummy_bdf_descr_auto, ["autoData"]),
        ((None, slice(5, 13), None, None), dummy_bdf_descr_auto, ["autoData"]),
        (
            (None, slice(None, None), None, None),
            dummy_bdf_descr_cross,
            ["autoData", "crossData"],
        ),
        (
            (None, slice(0, 2), None, None),
            dummy_bdf_descr_cross,
            ["crossData"],
        ),
        (
            (None, slice(0, 3), None, None),
            dummy_bdf_descr_cross,
            ["crossData"],
        ),
        (
            (None, 1, None, None),
            dummy_bdf_descr_cross,
            ["crossData"],
        ),
        (
            (None, 5, None, None),
            dummy_bdf_descr_cross,
            ["autoData"],
        ),
    ],
)
def test_find_data_components_needed(input_slice, input_bdf_descr, expected_result):
    from xradio.measurement_set._utils._asdm._utils._bdf.array_indexing import (
        find_data_components_needed,
    )

    result = find_data_components_needed(input_slice, input_bdf_descr)
    assert result == expected_result


@pytest.mark.parametrize(
    "array_slice, expected",
    [
        (None, (0, None)),
        ((), (0, None)),
        ((slice(None), slice(None), slice(None), slice(None)), (0, None)),
        ((slice(10, None),), (10, None)),
        ((slice(None, 20),), (0, 20)),
        ((slice(30, 40),), (30, 40)),
        ((slice(0, 0),), (0, 0)),
        ((5,), (5, 6)),
    ],
)
def test_make_time_bounds_from_selection(array_slice, expected):
    from xradio.measurement_set._utils._asdm._utils._bdf.array_indexing import (
        make_time_bounds_from_selection,
    )

    assert make_time_bounds_from_selection(array_slice) == expected


@pytest.mark.parametrize(
    "time_index, time_len, time_min, time_max, expected",
    [
        (0, 1, 0, None, slice(0, 1)),
        (0, 1, 0, 3, slice(0, 1)),
        (1, 1, 0, 3, slice(0, 1)),
        (2, 1, 0, 3, slice(0, 1)),
        (0, 2, 1, 3, slice(1, 2)),
        (2, 2, 1, 5, slice(0, 2)),
        (4, 2, 1, 5, slice(0, 1)),
        (5, 2, 1, 5, slice(0, 0)),
        (3, 2, 1, None, slice(0, 2)),
    ],
)
def test_make_subset_time_slice(time_index, time_len, time_min, time_max, expected):
    from xradio.measurement_set._utils._asdm._utils._bdf.array_indexing import (
        make_subset_time_slice,
    )

    assert make_subset_time_slice(time_index, time_len, time_min, time_max) == expected


@pytest.mark.parametrize(
    "selection, length, expected",
    [
        (slice(0, 0), 10, True),
        (slice(0, 1), 10, False),
        (slice(10, 20), 10, True),
        (slice(None), 0, True),
        (slice(None), 5, False),
        (0, 10, False),
        (None, 10, False),
    ],
)
def test_is_empty_selection(selection, length, expected):
    from xradio.measurement_set._utils._asdm._utils._bdf.array_indexing import (
        is_empty_selection,
    )

    assert is_empty_selection(selection, length) == expected


def test_find_data_components_needed_skips_empty_blocks():
    from xradio.measurement_set._utils._asdm._utils._bdf.array_indexing import (
        find_data_components_needed,
    )

    # With 3 antennas there are 3 cross baselines followed by 3 auto antennas.
    assert find_data_components_needed(
        (None, slice(0, 1), None, None), dummy_bdf_descr_cross
    ) == ["crossData"]
    assert find_data_components_needed(
        (None, slice(3, 4), None, None), dummy_bdf_descr_cross
    ) == ["autoData"]
