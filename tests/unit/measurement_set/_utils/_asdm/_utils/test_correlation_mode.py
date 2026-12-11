import pyasdm
import pytest


@pytest.mark.parametrize(
    "include_correlation_mode, expected",
    [
        (None, "cross_and_auto"),
        ("cross_and_auto", "cross_and_auto"),
        ("auto_only", "auto_only"),
    ],
)
def test_validate_correlation_mode(include_correlation_mode, expected):
    from xradio.measurement_set._utils._asdm._utils.correlation_mode import (
        validate_correlation_mode,
    )

    assert validate_correlation_mode(include_correlation_mode) == expected


@pytest.mark.parametrize("include_correlation_mode", ["bogus", "ca", "ao", "co"])
def test_validate_correlation_mode_invalid(include_correlation_mode):
    from xradio.measurement_set._utils._asdm._utils.correlation_mode import (
        validate_correlation_mode,
    )

    with pytest.raises(ValueError, match="Unsupported correlation mode"):
        validate_correlation_mode(include_correlation_mode)


@pytest.mark.parametrize(
    "config_mode, include_correlation_mode, expected",
    [
        (
            pyasdm.enumerations.CorrelationMode.CROSS_AND_AUTO,
            "cross_and_auto",
            pyasdm.enumerations.CorrelationMode.CROSS_AND_AUTO,
        ),
        (
            pyasdm.enumerations.CorrelationMode.CROSS_AND_AUTO,
            "auto_only",
            pyasdm.enumerations.CorrelationMode.AUTO_ONLY,
        ),
        (
            pyasdm.enumerations.CorrelationMode.AUTO_ONLY,
            "cross_and_auto",
            pyasdm.enumerations.CorrelationMode.AUTO_ONLY,
        ),
        (
            pyasdm.enumerations.CorrelationMode.AUTO_ONLY,
            "auto_only",
            pyasdm.enumerations.CorrelationMode.AUTO_ONLY,
        ),
        (
            pyasdm.enumerations.CorrelationMode.CROSS_ONLY,
            "cross_and_auto",
            pyasdm.enumerations.CorrelationMode.CROSS_ONLY,
        ),
        (pyasdm.enumerations.CorrelationMode.CROSS_ONLY, "auto_only", None),
    ],
)
def test_effective_correlation_mode(config_mode, include_correlation_mode, expected):
    from xradio.measurement_set._utils._asdm._utils.correlation_mode import (
        effective_correlation_mode,
    )

    assert effective_correlation_mode(config_mode, include_correlation_mode) == expected


@pytest.mark.parametrize(
    "correlation_mode, expected_cross, expected_auto",
    [
        (pyasdm.enumerations.CorrelationMode.CROSS_AND_AUTO, True, True),
        (pyasdm.enumerations.CorrelationMode.CROSS_ONLY, True, False),
        (pyasdm.enumerations.CorrelationMode.AUTO_ONLY, False, True),
        (None, False, False),
    ],
)
def test_cross_and_auto_data_present(correlation_mode, expected_cross, expected_auto):
    from xradio.measurement_set._utils._asdm._utils.correlation_mode import (
        auto_data_present,
        cross_data_present,
    )

    assert cross_data_present(correlation_mode) == expected_cross
    assert auto_data_present(correlation_mode) == expected_auto


def test_selected_correlation_mode_falls_back_to_raw():
    from xradio.measurement_set._utils._asdm._utils.correlation_mode import (
        selected_correlation_mode,
    )

    raw = {"correlation_mode": pyasdm.enumerations.CorrelationMode.CROSS_AND_AUTO}
    assert (
        selected_correlation_mode(raw)
        == pyasdm.enumerations.CorrelationMode.CROSS_AND_AUTO
    )

    selected = {
        "correlation_mode": pyasdm.enumerations.CorrelationMode.CROSS_AND_AUTO,
        "selected_correlation_mode": pyasdm.enumerations.CorrelationMode.AUTO_ONLY,
    }
    assert (
        selected_correlation_mode(selected)
        == pyasdm.enumerations.CorrelationMode.AUTO_ONLY
    )
