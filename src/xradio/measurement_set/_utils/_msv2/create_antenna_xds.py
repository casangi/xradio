import os

import numpy as np
import xarray as xr

from xradio._utils.dict_helpers import make_quantity_attrs
from xradio._utils.list_and_array import (
    unique_1d,
)
from xradio._utils.schema import (
    convert_generic_xds_to_xradio_schema,
    generic_xds_to_xradio_variables,
)
from xradio.measurement_set._utils._msv2._tables.read import (
    convert_casacore_time,
    load_generic_table,
    make_taql_where_between_min_max,
    table_exists,
)
from xradio.measurement_set._utils._msv2.subtables import subt_rename_ids
from xradio.measurement_set._utils._utils.interpolate import (
    rename_and_interpolate_to_time,
)


def create_antenna_xds(
    in_file: str,
    spectral_window_id: int,
    antenna_id: np.ndarray,
    feed_id: list,
    telescope_name: str,
    partition_polarization: xr.DataArray,
) -> xr.Dataset:
    """
    Create an Xarray Dataset containing antenna information.

    Parameters
    ----------
    in_file : str
        Path to the input MSv2.
    spectral_window_id : int
        Spectral window ID.
    antenna_id : np.ndarray
        Antenna IDs.
    feed_id : list
        List of feed IDs.
    telescope_name : str
        Name of the telescope.
    partition_polarization: xr.DataArray
        Polarization labels of this partition, needed if that info is not present in FEED

    Returns
    ----------
        xr.Dataset: Xarray Dataset containing the antenna information.
    """
    data_vars, coords, attrs = extract_antenna_info(in_file, antenna_id, telescope_name)

    feed_data_vars, feed_coords = extract_feed_info(
        in_file, antenna_id, feed_id, spectral_window_id
    )
    data_vars.update(feed_data_vars)
    coords.update(feed_coords)
    # Needed for special SPWs such as ALMA WVR or CHANNEL_AVERAGE data (have no feed info)
    if "polarization_type" not in coords:
        pols_chars = list(partition_polarization.values[0])
        pols_labels = [f"pol_{idx}" for idx in np.arange(0, len(pols_chars))]
        coords["receptor_label"] = pols_labels
        pol_type_values = [pols_chars] * len(coords["antenna_name"])
        coords["polarization_type"] = (
            ["antenna_name", "receptor_label"],
            pol_type_values,
        )

    # (made at once; cartesian_pos_label, a coordinate as it is named as its
    # dimension, first for the order of the dimensions: cartesian_pos_label,
    # antenna_name, receptor_label)
    ant_xds = xr.Dataset(
        {"cartesian_pos_label": ["x", "y", "z"]} | data_vars, coords, attrs
    )
    ant_xds.attrs["overall_telescope_name"] = telescope_name
    return ant_xds


def extract_antenna_info(
    in_file: str, antenna_id: np.ndarray, telescope_name: str
) -> tuple[dict, dict, dict]:
    """Reformats MSv2 Antenna table content to MSv4 schema.

    Parameters
    ----------
    in_file : str
        Path to the input MSv2.
    antenna_id : np.array
        Antenna IDs to extract information for.
    telescope_name : str
        The name of the telescope.

    Returns
    -------
    tuple[dict, dict, dict]
        The data variables, coordinates and attrs of the antenna information.
    """
    to_new_data_variables = {
        "POSITION": ["ANTENNA_POSITION", ["antenna_name", "cartesian_pos_label"]],
        "DISH_DIAMETER": ["ANTENNA_DISH_DIAMETER", ["antenna_name"]],
    }

    to_new_coords = {
        "NAME": ["antenna_name", ["antenna_name"]],
        "STATION": ["station_name", ["antenna_name"]],
        "MOUNT": ["mount", ["antenna_name"]],
        # "PHASED_ARRAY_ID": ["phased_array_id", ["antenna_name"]],
        "antenna_id": ["antenna_id", ["antenna_name"]],
    }

    # Read ANTENNA table into a Xarray Dataset.
    unique_antenna_id = unique_1d(
        antenna_id
    )  # Also ensures that it is sorted otherwise TaQL will give wrong results.

    generic_ant_xds = load_generic_table(
        in_file,
        "ANTENNA",
        rename_ids=subt_rename_ids["ANTENNA"],
        taql_where=f" where (ROWID() IN [{','.join(map(str, unique_antenna_id))}])",  # order is not guaranteed
    )
    generic_ant_xds = generic_ant_xds.assign_coords({"antenna_id": unique_antenna_id})

    # ['OFFSET', 'POSITION', 'DISH_DIAMETER', 'FLAG_ROW', 'MOUNT', 'NAME', 'STATION']
    data_vars, coords = generic_xds_to_xradio_variables(
        generic_ant_xds,
        to_new_data_variables,
        to_new_coords,
        # Make sure the antenna_id order is correct.
        isel={"antenna_id": np.searchsorted(unique_antenna_id, antenna_id)},
    )
    if "ANTENNA_DISH_DIAMETER" not in data_vars:
        # (no rows for antenna_id: the KeyError of the dataset of the antenna
        # information, as before)
        xr.Dataset({"cartesian_pos_label": ["x", "y", "z"]} | data_vars, coords)[
            "ANTENNA_DISH_DIAMETER"
        ]

    data_vars["ANTENNA_DISH_DIAMETER"].attrs.update(make_quantity_attrs(["m"]))

    data_vars["ANTENNA_POSITION"].attrs["coordinate_system"] = "geocentric"
    data_vars["ANTENNA_POSITION"].attrs["origin_object_name"] = "earth"

    if telescope_name in ["ALMA", "VLA", "NOEMA", "EVLA"]:
        # antenna_name = ant_xds["antenna_name"].values + "_" + ant_xds["station"].values
        # works on laptop but fails in github test runner with error:
        # numpy.core._exceptions._UFuncNoLoopError: ufunc 'add' did not contain a loop with signature matching types (dtype('<U4'), dtype('<U4')) -> None

        # Also doesn't work on github test runner:
        # antenna_name = ant_xds["antenna_name"].values
        # antenna_name = np._core.defchararray.add(antenna_name, "_")
        # antenna_name = np._core.defchararray.add(
        #     antenna_name,
        #     ant_xds["station"].values,
        # )

        # None of the native numpy functions work on the github test runner.
        antenna_name = coords["antenna_name"].values
        station_name = coords["station_name"].values
        antenna_name = np.array(
            list(map(lambda x, y: x + "_" + y, antenna_name, station_name))
        )

        coords["antenna_name"] = xr.Variable(["antenna_name"], antenna_name)
        relocatable_antennas = True
    else:
        relocatable_antennas = False

    coords["telescope_name"] = (
        "antenna_name",
        np.array([telescope_name] * len(coords["antenna_name"])),
    )

    attrs = {"type": "antenna", "relocatable_antennas": relocatable_antennas}
    return data_vars, coords, attrs


def extract_feed_info(
    in_file: str,
    antenna_id: list,
    feed_id: int,
    spectral_window_id: int,
) -> tuple[dict, dict]:
    """
    Reformats MSv2 Feed table content to MSv4 schema.

    Parameters
    ----------
    in_file : str
        Path to the input MSv2.
    antenna_id : list
        List of antenna IDs.
    feed_id : int
        Feed ID.
    spectral_window_id : int
        Spectral window ID.

    Returns
    -------
    tuple[dict, dict]
        The data variables and coordinates of the feed information (none if
        the FEED table has no rows for the antenna and feed ids, or none for
        the spectral window).
    """

    # Extract feed information
    generic_feed_xds = load_generic_table(
        in_file,
        "FEED",
        rename_ids=subt_rename_ids["FEED"],
        taql_where=f" where (ANTENNA_ID IN [{','.join(map(str, antenna_id))}]) AND (FEED_ID IN [{','.join(map(str, feed_id))}])",
    )  # Some Lofar and MeerKAT data have the spw column set to -1 so we can't use '(SPECTRAL_WINDOW_ID = {spectral_window_id})'

    if not generic_feed_xds:
        # Some MSv2 have a FEED table that does not cover all antenna_id (and feed_id)
        return {}, {}

    feed_spw = np.unique(generic_feed_xds.SPECTRAL_WINDOW_ID)
    if len(feed_spw) == 1 and feed_spw[0] == -1:
        isel = {"SPECTRAL_WINDOW_ID": 0}
    else:
        if spectral_window_id not in feed_spw:
            # For some spw the feed table is empty (this is the case with ALMA spw WVR#NOMINAL).
            return {}, {}
        else:
            isel = {
                "SPECTRAL_WINDOW_ID": generic_feed_xds.indexes[
                    "SPECTRAL_WINDOW_ID"
                ].get_loc(spectral_window_id)
            }

    assert len(generic_feed_xds.TIME.variable.isel(isel)) == len(antenna_id), (
        "Can only process feed table with a single time entry for an feed, antenna and spectral_window_id."
    )
    # Make sure the antenna_id is in the same order as the xds (one row per
    # antenna_id, as checked; a missing one raises as the sel of the antenna ids
    # did, also with assertions off).
    antenna_positions = generic_feed_xds.indexes["ANTENNA_ID"].get_indexer(antenna_id)
    if (antenna_positions < 0).any():
        raise KeyError("not all values found in index 'ANTENNA_ID'")
    isel["ANTENNA_ID"] = antenna_positions

    num_receptors = np.ravel(generic_feed_xds.NUM_RECEPTORS.variable.isel(isel))
    num_receptors = unique_1d(num_receptors[~np.isnan(num_receptors)])

    assert len(num_receptors) == 1, (
        "The number of receptors must be constant in feed table."
    )

    to_new_data_variables = {
        "RECEPTOR_ANGLE": [
            "ANTENNA_RECEPTOR_ANGLE",
            ["antenna_name", "receptor_label"],
        ],
        "FOCUS_LENGTH": [
            "ANTENNA_FOCUS_LENGTH",
            ["antenna_name"],
        ],  # optional
    }

    to_new_coords = {
        "POLARIZATION_TYPE": ["polarization_type", ["antenna_name", "receptor_label"]]
    }

    data_vars, coords = generic_xds_to_xradio_variables(
        generic_feed_xds,
        to_new_data_variables,
        to_new_coords=to_new_coords,
        isel=isel,
    )

    # Correct to expected types. Some ALMA-SD (at least) leave receptor_label, polarization_type columns
    # in the MS empty, causing a type mismatch (strings, "<U1" != str, are kept)
    if "polarization_type" in coords and coords["polarization_type"].dtype.kind != "U":
        coords["polarization_type"] = coords["polarization_type"].astype(str)

    sizes = {}
    for var in [*data_vars.values(), *coords.values()]:
        sizes.update(var.sizes)
    # coords["receptor_label"] = "pol_" + np.arange(sizes["receptor_label"]).astype(str) #Works on laptop but fails in github test runner.
    coords["receptor_label"] = np.array(
        list(
            map(
                lambda x, y: x + "_" + y,
                ["pol"] * sizes["receptor_label"],
                np.arange(sizes["receptor_label"]).astype(str),
            )
        ),
        dtype=str,
    )

    return data_vars, coords


def create_gain_curve_xds(
    in_file: str, spectral_window_id: int, ant_xds: xr.Dataset
) -> xr.Dataset:
    """
    Produces a gain_curve_xds, reformats MSv2 GAIN CURVE table content to MSv4 schema.

    Parameters
    ----------
    in_file : str
        Path to the input MSv2.
    spectral_window_id : int
        The ID of the spectral window.
    ant_xds : xr.Dataset
        The antenna_xds that has information such as names, stations, etc., for coordinates

    Returns
    -------
    xr.Dataset
        The updated antenna dataset with gain curve information.
    """

    gain_curve_xds = None
    if not table_exists(os.path.join(in_file, "GAIN_CURVE")):
        return gain_curve_xds

    generic_gain_curve_xds = load_generic_table(
        in_file,
        "GAIN_CURVE",
        taql_where=f" where (ANTENNA_ID IN [{','.join(map(str, ant_xds.antenna_id.values))}]) AND (SPECTRAL_WINDOW_ID = {spectral_window_id})",
    )

    if not generic_gain_curve_xds.data_vars:
        # Some times the gain_curve table is empty (this is the case with ngEHT simulation data we have).
        return gain_curve_xds

    assert len(generic_gain_curve_xds.SPECTRAL_WINDOW_ID) == 1, (
        "Only one spectral window is supported."
    )
    generic_gain_curve_xds = generic_gain_curve_xds.isel(
        SPECTRAL_WINDOW_ID=0, drop=True
    )  # Drop the spectral window dimension as it is singleton.

    assert len(generic_gain_curve_xds.TIME) == 1, (
        "Only one gain curve measurement per antenna is supported."
    )
    measured_time = generic_gain_curve_xds.coords["TIME"].values[0]
    generic_gain_curve_xds = generic_gain_curve_xds.isel(TIME=0, drop=True)

    generic_gain_curve_xds = generic_gain_curve_xds.sel(
        ANTENNA_ID=ant_xds.antenna_id, drop=False
    )  # Make sure the antenna_id is in the same order as the xds .

    gain_curve_xds = xr.Dataset(attrs={"type": "gain_curve"})

    to_new_data_variables = {
        "INTERVAL": ["GAIN_CURVE_INTERVAL", ["antenna_name"]],
        "GAIN": [
            "GAIN_CURVE",
            ["antenna_name", "poly_term", "receptor_label"],
        ],
        "SENSITIVITY": [
            "GAIN_CURVE_SENSITIVITY",
            ["antenna_name", "receptor_label"],
        ],
    }

    to_new_coords = {
        "TYPE": ["gain_curve_type", ["antenna_name"]],
    }

    gain_curve_xds = convert_generic_xds_to_xradio_schema(
        generic_gain_curve_xds,
        gain_curve_xds,
        to_new_data_variables,
        to_new_coords,
    )

    ant_borrowed_coords = {
        "antenna_name": ant_xds.coords["antenna_name"],
        "station_name": ant_xds.coords["station_name"],
        "mount": ant_xds.coords["mount"],
        "telescope_name": ant_xds.coords["telescope_name"],
        "receptor_label": ant_xds.coords["receptor_label"],
        "polarization_type": ant_xds.coords["polarization_type"],
    }
    gain_curve_xds = gain_curve_xds.assign_coords(ant_borrowed_coords)

    gain_curve_xds.attrs.update(
        {
            "measured_date": np.datetime_as_string(
                convert_casacore_time([measured_time])[0]
            )
        }
    )

    # correct expected types (for example "GAIN_CURVE" can be float32)
    for data_var in gain_curve_xds:
        if gain_curve_xds.data_vars[data_var].dtype != np.float64:
            gain_curve_xds[data_var] = gain_curve_xds[data_var].astype(np.float64)

    return gain_curve_xds


def create_phase_calibration_xds(
    in_file: str,
    spectral_window_id: int,
    ant_xds: xr.Dataset,
    time_min_max: tuple[np.float64, np.float64],
    phase_cal_interp_time: xr.DataArray | None = None,
) -> xr.Dataset:
    """
    Produces a phase_calibration_xds, reformats MSv2 Phase Cal table content to MSv4 schema.

    Parameters
    ----------
    in_file : str
        Path to the input MSv2.
    spectral_window_id : int
        The ID of the spectral window.
    ant_xds : xr.Dataset
        The antenna_xds that has information such as names, stations, etc., for coordinates
    time_min_max : Tuple[np.float46, np.float64]
        Min / max times to constrain loading (usually to the time range relevant to an MSv4)
    interp_time : Union[xr.DataArray, None]
        Time axis to interpolate the data vars to (usually main MSv4 time)

    Returns
    -------
    xr.Dataset
        The updated antenna dataset with phase cal information.
    """

    phase_cal_xds = None
    if not table_exists(os.path.join(in_file, "PHASE_CAL")):
        return phase_cal_xds

    # Only read data between the min and max times of the visibility data in the MSv4.
    taql_time_range = make_taql_where_between_min_max(
        time_min_max, in_file, "PHASE_CAL", "TIME"
    )
    generic_phase_cal_xds = load_generic_table(
        in_file,
        "PHASE_CAL",
        timecols=["TIME"],
        taql_where=f" {taql_time_range} AND (ANTENNA_ID IN [{','.join(map(str, ant_xds.antenna_id.values))}]) AND (SPECTRAL_WINDOW_ID = {spectral_window_id})",
    )

    assert len(generic_phase_cal_xds.SPECTRAL_WINDOW_ID) == 1, (
        "Only one spectral window is supported."
    )
    generic_phase_cal_xds = generic_phase_cal_xds.isel(
        SPECTRAL_WINDOW_ID=0, drop=True
    )  # Drop the spectral window dimension as it is singleton.

    generic_phase_cal_xds = generic_phase_cal_xds.sel(
        ANTENNA_ID=ant_xds.antenna_id, drop=False
    )  # Make sure the antenna_id is in the same order as the xds.

    to_new_data_variables = {
        "INTERVAL": ["PHASE_CAL_INTERVAL", ["antenna_name", "time_phase_cal"]],
        "TONE_FREQUENCY": [
            "PHASE_CAL_TONE_FREQUENCY",
            ["antenna_name", "time_phase_cal", "tone_label", "receptor_label"],
        ],
        "PHASE_CAL": [
            "PHASE_CAL",
            ["antenna_name", "time_phase_cal", "tone_label", "receptor_label"],
        ],
        "CABLE_CAL": ["PHASE_CAL_CABLE_CAL", ["antenna_name", "time_phase_cal"]],
    }

    to_new_coords = {
        "TIME": ["time_phase_cal", ["time_phase_cal"]],
    }

    phase_cal_xds = xr.Dataset(attrs={"type": "phase_calibration"})
    phase_cal_xds = convert_generic_xds_to_xradio_schema(
        generic_phase_cal_xds, phase_cal_xds, to_new_data_variables, to_new_coords
    )

    phase_cal_xds["PHASE_CAL"] = phase_cal_xds["PHASE_CAL"].transpose(
        "antenna_name", "time_phase_cal", "receptor_label", "tone_label"
    )
    phase_cal_xds["PHASE_CAL_TONE_FREQUENCY"] = phase_cal_xds[
        "PHASE_CAL_TONE_FREQUENCY"
    ].transpose("antenna_name", "time_phase_cal", "receptor_label", "tone_label")

    ant_borrowed_coords = {
        "antenna_name": ant_xds.coords["antenna_name"],
        "station_name": ant_xds.coords["station_name"],
        "mount": ant_xds.coords["mount"],
        "telescope_name": ant_xds.coords["telescope_name"],
        "receptor_label": ant_xds.coords["receptor_label"],
        "polarization_type": ant_xds.coords["polarization_type"],
    }
    # phase_cal_xds = phase_cal_xds.assign_coords({"tone_label" : "freq_" + np.arange(phase_cal_xds.sizes["tone_label"]).astype(str)}) #Works on laptop but fails in github test runner.
    tone_label_coord = {
        "tone_label": np.array(
            list(
                map(
                    lambda x, y: x + "_" + y,
                    ["freq"] * phase_cal_xds.sizes["tone_label"],
                    np.arange(phase_cal_xds.sizes["tone_label"]).astype(str),
                )
            )
        )
    }
    phase_cal_xds = phase_cal_xds.assign_coords(ant_borrowed_coords | tone_label_coord)

    # Adjust expected types
    phase_cal_xds["time_phase_cal"] = phase_cal_xds.time_phase_cal

    phase_cal_xds = rename_and_interpolate_to_time(
        phase_cal_xds, "time_phase_cal", phase_cal_interp_time, "phase_cal_xds"
    )

    return phase_cal_xds
