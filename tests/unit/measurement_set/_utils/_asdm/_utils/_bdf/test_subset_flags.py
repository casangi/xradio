import numpy as np
import pytest

# Minimal baseband description: only numSpectralPoint is used by the
# frequency expansion.
bdf_descr = {
    "basebands": [
        {"spectralWindows": [{"numSpectralPoint": 1024}, {"numSpectralPoint": 512}]},
        {"spectralWindows": [{"numSpectralPoint": 1024}, {"numSpectralPoint": 1024}]},
        {"spectralWindows": [{"numSpectralPoint": 2048}]},
        {"spectralWindows": [{"numSpectralPoint": 1024}]},
    ]
}


@pytest.mark.parametrize(
    "guessed_shape, array_slice, expected_shape",
    [
        (
            {"cross": (2, 10, 4, 2, 128, 2), "auto": (2, 5, 4, 2, 128, 2)},
            (slice(None), slice(None), slice(None), slice(None)),
            (2, 15, 2),
        ),
        (
            {"cross": (2, 10, 4, 2, 128, 2), "auto": (2, 5, 4, 2, 128, 2)},
            (slice(0, 1), slice(2, 5), slice(None), slice(1, 2)),
            (1, 3, 1),
        ),
        (
            {"cross": (), "auto": (2, 5, 4, 2, 128, 2)},
            (slice(None), slice(None), slice(None), slice(None)),
            (2, 5, 2),
        ),
        (
            {"cross": (2, 10, 4, 2, 128, 2), "auto": (2, 5, 4, 2, 128, 2)},
            None,
            (2, 15, 2),
        ),
    ],
)
def test_make_subset_empty_flags(guessed_shape, array_slice, expected_shape):
    from xradio.measurement_set._utils._asdm._utils._bdf.subset_flags import (
        make_subset_empty_flags,
    )

    flags = make_subset_empty_flags(guessed_shape, array_slice)

    assert isinstance(flags, np.ndarray)
    assert flags.dtype == np.dtype("bool")
    assert flags.shape == expected_shape
    assert not flags.any()


@pytest.mark.parametrize(
    "input_flags_shape, input_baseband_idx, input_spw_idx, input_slice, expected_shape",
    [
        (
            (1, 6, 2),
            0,
            0,
            None,
            (1, 6, 1024, 2),
        ),
        (
            (1, 6, 2),
            0,
            0,
            (slice(None), slice(None), None, 0),
            (1, 6, 1024, 2),
        ),
        (
            (1, 6, 2),
            0,
            0,
            (slice(None), slice(None), slice(None), slice(None)),
            (1, 6, 1024, 2),
        ),
        (
            (1, 6, 2),
            0,
            1,
            (slice(None), slice(None), slice(None), slice(None)),
            (1, 6, 512, 2),
        ),
        (
            (1, 3, 2),
            0,
            1,
            (slice(None), slice(None), slice(None), slice(None)),
            (1, 3, 512, 2),
        ),
        (
            (1, 3, 2),
            1,
            0,
            (slice(None), slice(None), slice(None), slice(None)),
            (1, 3, 1024, 2),
        ),
        (
            (1, 3, 2),
            1,
            1,
            (slice(None), slice(None), slice(None), slice(None)),
            (1, 3, 1024, 2),
        ),
        (
            (3, 2),
            1,
            1,
            (slice(None), slice(None), slice(None), slice(None)),
            (3, 1024, 2),
        ),
        (
            (1, 3, 2),
            1,
            1,
            (slice(None), slice(None), 64, slice(None)),
            (1, 3, 2),
        ),
        (
            (1, 2),
            1,
            1,
            (slice(None), slice(None), 64, slice(None)),
            (1, 2),
        ),
        (
            (1, 3, 2),
            1,
            1,
            (slice(None), slice(None), slice(32, 33), slice(None)),
            (1, 3, 1, 2),
        ),
        (
            (1, 3, 2),
            1,
            1,
            (slice(None), slice(None), slice(32, 33, 1), slice(None)),
            (1, 3, 1, 2),
        ),
        (
            (1, 3, 2),
            1,
            1,
            (slice(None), slice(None), slice(16, 46), slice(None)),
            (1, 3, 30, 2),
        ),
        (
            (1, 3, 2),
            1,
            1,
            (slice(None), slice(None), slice(16, 46, 2), slice(None)),
            (1, 3, 15, 2),
        ),
        (
            (3, 2),
            1,
            1,
            (slice(None), slice(None), slice(16, 46, 2), slice(None)),
            (3, 15, 2),
        ),
    ],
)
def test_expand_frequency_in_flags_subset(
    input_flags_shape, input_baseband_idx, input_spw_idx, input_slice, expected_shape
):
    from xradio.measurement_set._utils._asdm._utils._bdf.robust_load_data_flags import (
        expand_frequency_in_flags_subset,
    )

    flags = np.ones(input_flags_shape, dtype="bool")
    expanded = expand_frequency_in_flags_subset(
        flags,
        bdf_descr,
        input_baseband_idx,
        input_spw_idx,
        input_slice,
    )
    assert isinstance(expanded, np.ndarray)
    assert expanded.dtype == "bool"
    assert expanded.shape == expected_shape
