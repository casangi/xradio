"""xradio._utils.env: settings read from environment variables."""

import pytest

from xradio._utils.env import env_int


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, 7),  # not set: the default
        ("3", 3),
        (" 4 ", 4),
        ("0", 1),  # below the minimum: the minimum
        ("-2", 1),
        ("", 7),  # not an integer: the default
        ("many", 7),
        ("2.5", 7),
    ],
)
def test_env_int(monkeypatch, value, expected):
    monkeypatch.delenv("XRADIO_TEST_ENV_INT", raising=False)
    if value is not None:
        monkeypatch.setenv("XRADIO_TEST_ENV_INT", value)
    assert env_int("XRADIO_TEST_ENV_INT", default=7, minimum=1) == expected
