import functools
from typing import Union

import numpy as np
import xarray as xr

from xradio._utils.dict_helpers import ensure_units_are_consistent
from xradio._utils.logging import xradio_logger
from xradio.schema.measures import CASACORE_DIRECTION_TO_FRAME, CASACORE_TO_OBSERVER


def convert_generic_xds_to_xradio_schema(
    generic_xds: xr.Dataset,
    msv4_xds: xr.Dataset,
    to_new_data_variables: dict[str, list],
    to_new_coords: dict[str, list],
    ref_code: int | None = None,
) -> xr.Dataset:
    """Converts a generic xarray Dataset to the xradio schema.

    This function takes a generic xarray Dataset and converts it to an xradio schema
    represented by the msv4_xds Dataset. It performs the conversion based on the provided
    mappings in the to_new_data_variables and to_new_coords dictionaries.

    Parameters
    ----------
    generic_xds : xr.Dataset
        The generic xarray Dataset to be converted.
    msv4_xds : xr.Dataset
        The xradio schema represented by the msv4_xds Dataset.
    to_new_data_variables : dict
        A dictionary mapping the data variables/coordinates in the generic_xds Dataset to the new data variables
        in the msv4_xds Dataset. The keys are the old data variables/coordinates and the values are a list of the new name and a list of the new dimension names.
    to_new_coords : dict
        A dictionary mapping  data variables/coordinates in the generic_xds Dataset to the new coordinates
        in the msv4_xds Dataset. The keys are the old data variables/coordinates and the values are a list of the new name and a list of the new dimension names.

    Returns
    -------
    xr.Dataset
        The converted xradio schema represented by the msv4_xds Dataset.

    Notes
    -----
    Example to_new_data_variables:
    to_new_data_variables = {
        "POSITION": ["ANTENNA_POSITION",["name", "cartesian_pos_label"]],
        "OFFSET": ["ANTENNA_FEED_OFFSET",["name", "cartesian_pos_label"]],
        "DISH_DIAMETER": ["ANTENNA_DISH_DIAMETER",["name"]],
    }

    Example to_new_coords:
    to_new_coords = {
        "NAME": ["name",["name"]],
        "STATION": ["station",["name"]],
        "MOUNT": ["mount",["name"]],
        "PHASED_ARRAY_ID": ["phased_array_id",["name"]],
        "antenna_id": ["antenna_id",["name"]],
    }
    """

    data_vars, coords = generic_xds_to_xradio_variables(
        generic_xds, to_new_data_variables, to_new_coords, ref_code
    )
    if data_vars:  # in place, as one assignment each, in one merge
        msv4_xds.update(data_vars)  # (of Variables: nothing to align)
    return msv4_xds.assign_coords(coords)


def generic_xds_to_xradio_variables(
    generic_xds: xr.Dataset,
    to_new_data_variables: dict[str, list],
    to_new_coords: dict[str, list],
    ref_code: int | None = None,
    isel: dict[str, int | np.ndarray] | None = None,
) -> tuple[dict[str, xr.Variable], dict[str, xr.Variable]]:
    """The data variables and coordinates of convert_generic_xds_to_xradio_schema(),
    as Variables with the measure attrs of their columns, in the order of the
    generic variables: to make a dataset of them in one construction.

    Parameters
    ----------
    generic_xds, to_new_data_variables, to_new_coords, ref_code
        As for convert_generic_xds_to_xradio_schema().
    isel : dict, optional
        Positions along generic dimensions to take from the converted columns
        (as generic_xds.isel(isel) would).

    Returns
    -------
    tuple[dict[str, xr.Variable], dict[str, xr.Variable]]
        The new data variables and the new coordinates, by name.
    """
    column_description = generic_xds.attrs["other"]["msv2"]["ctds_attrs"][
        "column_descriptions"
    ]
    variables = generic_xds.variables
    data_vars = {}
    coords = {}
    for key in list(generic_xds.data_vars) + list(generic_xds.coords):
        if key in column_description:
            msv4_measure = column_description_casacore_to_msv4_measure(
                column_description[key], ref_code
            )
        else:
            msv4_measure = None

        var = variables[key]
        if isel and (key in to_new_data_variables or key in to_new_coords):
            var = var.isel(isel, missing_dims="ignore")

        if key in to_new_data_variables:
            name, dims = to_new_data_variables[key]
            data_vars[name] = xr.Variable(dims, var.data, attrs=msv4_measure or None)

        if key in to_new_coords:
            name, dims = to_new_coords[key]
            coords[name] = xr.Variable(dims, var.data, attrs=msv4_measure or None)

    return data_vars, coords


def column_description_casacore_to_msv4_measure(
    casacore_column_description, ref_code=None, time_format="unix"
):
    import numpy as np

    msv4_measure = {}
    if "MEASINFO" in casacore_column_description["keywords"]:
        measinfo = casacore_column_description["keywords"]["MEASINFO"]

        # Get conversion information
        msv4_measure_conversion = casacore_to_msv4_measure_type[measinfo["type"]]

        # Convert type, copy unit
        msv4_measure["type"] = msv4_measure_conversion["type"]
        msv4_measure["units"] = ensure_units_are_consistent(
            casacore_column_description["keywords"]["QuantumUnits"]
        )

        # Beware: casa_ref won't be found in cases such as the custom
        # 'NRAO_GBT_USER/NRAO_GBT_USER_DIR_REF' in POINTING
        casa_ref = None
        # Reference frame to convert?
        if "Ref" in msv4_measure_conversion:
            # Find reference frame
            if "TabRefCodes" in measinfo:
                ref_index = np.where(measinfo["TabRefCodes"] == ref_code)[0][0]
                casa_ref = measinfo["TabRefTypes"][ref_index]
            elif "Ref" in measinfo:
                casa_ref = measinfo["Ref"]
            elif measinfo["type"] == "frequency":
                # Some MSv2 don't have the "TabRefCodes".
                ref_index = np.where(casa_frequency_frames_codes == ref_code)[0][0]
                casa_ref = casa_frequency_frames[ref_index]
            else:
                xradio_logger().debug(
                    f"Could not determine {measinfo['type']} measure reference frame!"
                )

            # Convert into MSv4 representation of reference frame, warn if unknown
            if casa_ref in msv4_measure_conversion.get("Ref_map", {}):
                casa_ref = msv4_measure_conversion["Ref_map"][casa_ref]
            else:
                xradio_logger().debug(
                    f"No translation defined for casacore reference frame ({measinfo['type']} "
                    f"measure), using verbatim: {casa_ref}"
                )
                if measinfo["type"] == "direction" and casa_ref == "B1950_VLA":
                    raise RuntimeError(
                        f"The direction reference frame {casa_ref} is not supported. "
                        "Please use CASA to convert the frame to supported frames like J2000 or ICRS."
                    )

            msv4_measure[msv4_measure_conversion["Ref"]] = casa_ref

        if msv4_measure["type"] == "time":
            msv4_measure["format"] = time_format
    elif "QuantumUnits" in casacore_column_description["keywords"]:
        msv4_measure = {
            "type": "quantity",
            "units": ensure_units_are_consistent(
                casacore_column_description["keywords"]["QuantumUnits"]
            ),
        }

    return msv4_measure


# Map casacore measures to astropy
casacore_to_msv4_measure_type = {
    "quanta": {
        "type": "quantity",
    },
    "direction": {
        "type": "sky_coord",
        "Ref": "frame",
        "Ref_map": dict(CASACORE_DIRECTION_TO_FRAME),
    },
    "epoch": {
        "type": "time",
        "Ref": "scale",
        "Ref_map": {
            "UTC": "utc",
            "TAI": "tai",
        },
    },
    "frequency": {
        "type": "spectral_coord",
        "Ref": "observer",
        # The frames/observer we are not sure if/how to translate to astropy
        # are uppercase
        "Ref_map": dict(CASACORE_TO_OBSERVER),
    },
    "position": {
        "type": "location",
        "Ref": "frame",
        "Ref_map": {"ITRF": "ITRS"},
    },
    "uvw": {
        "type": "uvw",
        "Ref": "frame",
        "Ref_map": {"J2000": "fk5", "APP": "APP"},
    },
    "radialvelocity": {"type": "quantity"},
}

casa_frequency_frames = [
    "REST",
    "LSRK",
    "LSRD",
    "BARY",
    "GEO",
    "TOPO",
    "GALACTO",
    "LGROUP",
    "CMB",
    "Undefined",
]

casa_frequency_frames_codes = [0, 1, 2, 3, 4, 5, 6, 7, 8, 64]


@functools.cache
def _type_hints(cls: type) -> dict:
    """Return ``typing.get_type_hints(cls)``, evaluated once per class.

    The ``DataGroupDict`` classes annotate their fields with strings, so every
    evaluation compiles one new code object per annotation. The classes do not
    change at run time, so the result is cached.

    Parameters
    ----------
    cls : type
        The class whose type hints are returned.

    Returns
    -------
    dict
        The type hints of ``cls``, by field name. Shared between calls; do not
        modify it.
    """
    from typing import get_type_hints

    return get_type_hints(cls)


def get_data_group_keys(schema_name: str) -> list[tuple[str, bool]]:
    """Return (name, is_optional) pairs for data group keys for the given schema.

    Parameters
    ----------
    schema_name : str
        The name of the schema to retrieve data group keys for. Supported values are "msv4" and "image".

    Returns
    -------
    list[tuple[str, bool]]
        A list of tuples (key_name, is_optional) for the specified schema.

    Raises
    ------
    ValueError
        If the schema name is unknown.
    """
    from types import UnionType
    from typing import get_args, get_origin

    if schema_name == "msv4":
        from xradio.measurement_set.schema import DataGroupDict

        cls = DataGroupDict
    elif schema_name == "image":
        from xradio.image.schema import DataGroupDict

        cls = DataGroupDict
    else:
        raise ValueError(f"Unknown schema name: {schema_name}")

    annotations = _type_hints(cls)
    keys_with_optional = {}
    for name, anno in annotations.items():
        origin = get_origin(anno)
        is_optional = False
        # Optionality can be spelled Union[X, None]/Optional[X] (typing.Union)
        # or "X | None" (types.UnionType)
        if origin is Union or origin is UnionType:
            args = get_args(anno)
            is_optional = type(None) in args
        keys_with_optional[name] = is_optional

    return keys_with_optional
