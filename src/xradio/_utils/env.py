"""Settings that xradio reads from environment variables."""

import os


def env_int(name: str, *, default: int, minimum: int) -> int:
    """
    The value of an integer environment variable.

    Parameters
    ----------
    name : str
        Name of the environment variable.
    default : int
        The value if the variable is not set or does not hold an integer.
    minimum : int
        The smallest value: a smaller integer gives ``minimum``.

    Returns
    -------
    int
        The variable's integer, at least ``minimum``; else ``default``.
    """
    try:
        return max(minimum, int(os.environ[name]))
    except (KeyError, ValueError):
        return default
