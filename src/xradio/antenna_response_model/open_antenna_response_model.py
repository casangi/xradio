import xarray as xr


def open_antenna_response_model(store: str) -> xr.DataTree:
    """Open an antenna response model store lazily (only the metadata is loaded into memory).

    Parameters
    ----------
    store : str
        Path of the ``.arm.zarr`` store.

    Returns
    -------
    xarray.DataTree
        Lazy representation of the store. Each child node is one model dataset.
        The attribute ``default_node`` names the node to use when no other is
        chosen. Use :py:func:`~xradio.antenna_response_model.schema.check_arm`
        to check a store.
    """

    return xr.open_datatree(store, engine="zarr")
