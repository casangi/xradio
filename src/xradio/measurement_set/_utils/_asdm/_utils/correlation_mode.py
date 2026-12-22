"""Selection of the correlation products to expose from an ASDM.

This is the equivalent of CASA's ``importasdm`` option ``ocorr_mode``, with
explicit names:

- ``"cross_and_auto"``: cross and auto correlations (the default),
- ``"auto_only"``: auto correlations only.

The selection is applied on top of the correlation mode of each
ConfigDescription row. A ``CROSS_AND_AUTO`` row can thus be exposed as
auto-only, which is what the single-dish pipeline does when it imports
ASDMs with ``importasdm/ocorr_mode="ao"``.
"""

import pyasdm

VALID_CORRELATION_MODES = ("cross_and_auto", "auto_only")


def validate_correlation_mode(include_correlation_mode: str | None) -> str:
    """Return the canonical correlation-mode selection.

    Parameters
    ----------
    include_correlation_mode : str or None
        ``"cross_and_auto"`` or ``"auto_only"``. ``None`` means the default,
        ``"cross_and_auto"``.

    Returns
    -------
    str
        ``"cross_and_auto"`` or ``"auto_only"``.
    """
    if include_correlation_mode is None:
        return "cross_and_auto"
    if include_correlation_mode not in VALID_CORRELATION_MODES:
        raise ValueError(
            f"Unsupported correlation mode selection "
            f"{include_correlation_mode=}. Use one of "
            f"{VALID_CORRELATION_MODES}."
        )
    return include_correlation_mode


def effective_correlation_mode(
    config_correlation_mode: pyasdm.enumerations.CorrelationMode,
    include_correlation_mode: str | None = "cross_and_auto",
) -> pyasdm.enumerations.CorrelationMode | None:
    """Correlation mode to expose for one ConfigDescription row.

    Parameters
    ----------
    config_correlation_mode : pyasdm.enumerations.CorrelationMode
        Correlation mode stored in the ASDM ConfigDescription table.
    include_correlation_mode : str or None
        Correlation-mode selection, see :func:`validate_correlation_mode`.

    Returns
    -------
    pyasdm.enumerations.CorrelationMode or None
        The effective mode, or ``None`` if the selection excludes all the
        products of this configuration.
    """
    include_correlation_mode = validate_correlation_mode(include_correlation_mode)

    if include_correlation_mode == "cross_and_auto":
        return config_correlation_mode

    if config_correlation_mode in (
        pyasdm.enumerations.CorrelationMode.AUTO_ONLY,
        pyasdm.enumerations.CorrelationMode.CROSS_AND_AUTO,
    ):
        return pyasdm.enumerations.CorrelationMode.AUTO_ONLY
    return None


def selected_correlation_mode(
    bdf_descr: dict,
) -> pyasdm.enumerations.CorrelationMode | None:
    """Correlation mode selected for a BDF description.

    Falls back to the raw ``correlation_mode`` for descriptions that were not
    built by
    :func:`xradio.measurement_set._utils._asdm._utils._bdf.robust_load_data_flags.make_bdf_description`.
    """
    if "selected_correlation_mode" in bdf_descr:
        return bdf_descr["selected_correlation_mode"]
    return bdf_descr.get("correlation_mode")


def cross_data_present(
    correlation_mode: pyasdm.enumerations.CorrelationMode | None,
) -> bool:
    """Whether cross-correlation data are part of a correlation mode."""
    return correlation_mode in (
        pyasdm.enumerations.CorrelationMode.CROSS_ONLY,
        pyasdm.enumerations.CorrelationMode.CROSS_AND_AUTO,
    )


def auto_data_present(
    correlation_mode: pyasdm.enumerations.CorrelationMode | None,
) -> bool:
    """Whether auto-correlation data are part of a correlation mode."""
    return correlation_mode in (
        pyasdm.enumerations.CorrelationMode.AUTO_ONLY,
        pyasdm.enumerations.CorrelationMode.CROSS_AND_AUTO,
    )
