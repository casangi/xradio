"""Create field and source xarray datasets from ASDM metadata tables."""

import time
from typing import Any

import numpy as np
import pandas as pd
import pyasdm
import xarray as xr
from astropy import units as u
from astropy.coordinates import EarthLocation

from xradio._utils.coord_math import wrap_to_pi
from xradio._utils.dict_helpers import (
    make_quantity_attrs,
    make_sky_coord_measure_attrs,
    make_spectral_coord_measure_attrs,
    make_time_measure_attrs,
)
from xradio._utils.list_and_array import check_if_consistent, to_np_array
from xradio._utils.logging import xradio_logger
from xradio.measurement_set._utils._asdm._utils.field_source import (
    get_source_direction_code,
    retrieve_field_direction_frame,
    retrieve_source_frequency_frame,
)
from xradio.measurement_set._utils._asdm._utils.metadata_tables import (
    exp_asdm_table_to_df,
)
from xradio.measurement_set._utils._asdm._utils.time import convert_time_asdm_to_unix
from xradio.measurement_set._utils._utils.interpolate import (
    interpolate_to_time,
    rename_and_interpolate_to_time,
)


def create_field_and_source_xds(
    asdm: pyasdm.ASDM,
    partition_descr: dict[str, Any],
    spectral_window_id: int,
    is_single_dish: bool,
    time_to_interpolate: xr.DataArray,  # Needed for ephemeris/time coord
    ephemeris_interpolate: bool = True,
) -> xr.Dataset:
    """
    Build a field_and_source_xds dataset with field and source metadata from an ASDM.

    Extracts field and source information from the ASDM tables and creates an xarray
    dataset with coordinates and variables describing the field center, and source
    direction and spectral line information if available.
    Field rows are restricted to the IDs in ``partition_descr``. The dataset
    includes the phase center for interferometric observations or the reference
    center for single-dish observations.

    Parameters
    ----------
    asdm : pyasdm.ASDM
        The ASDM object to extract data from
    partition_descr : dict
        Partition description containing at least the ``fieldId`` values to include.
    spectral_window_id : int
        Spectral-window ID used to select source and spectral-line metadata.
    is_single_dish : bool
        If true, use the field reference direction; otherwise, use the phase
        direction.
    time_to_interpolate : xr.DataArray
        time array from the correlated_xds, to use when ephemeris_interpolate is
        enabled.
    ephemeris_interpolate: bool, optional
        Whether to interpolate ephemeris data to the correlated_xds time
        coordinate. True by default.

    Returns
    -------
    xr.Dataset
        Dataset with ``field_name`` and ``sky_dir_label`` coordinates and a
        field center direction variable. Source coordinates and variables are
        included when source metadata is available; spectral-line coordinates
        and variables are included when line information is available. The
        dataset has ``type`` and ``is_ephemeris`` attributes.
    """

    start_time = time.time()

    xds, field_df = extract_field_info_xds_and_df(
        asdm, partition_descr, spectral_window_id, is_single_dish
    )

    xds = _extract_source_info(xds, asdm, field_df, spectral_window_id)

    xds = _extract_ephemeris_info(
        xds, asdm, field_df, time_to_interpolate, ephemeris_interpolate
    )

    xradio_logger().debug(
        f"create_field_and_source_xds(): execution time {time.time() - start_time:0.2f} s"
    )

    return xds


def extract_field_info_xds_and_df(
    asdm: pyasdm.ASDM,
    partition_descr: dict[str, Any],
    spectral_window_id: int,
    is_single_dish: bool,
) -> tuple[xr.Dataset, pd.DataFrame]:
    """Extract field metadata for the selected partition fields.

    Parameters
    ----------
    asdm : pyasdm.ASDM
        ASDM object containing the Field table.
    partition_descr : dict
        Partition description containing the field IDs to include.
    spectral_window_id : int
        Spectral-window ID associated with the partition.
    is_single_dish : bool
        Whether to use reference directions for single-dish data.

    Returns
    -------
    tuple of xr.Dataset and pd.DataFrame
        Dataset containing field coordinates and center directions, plus the
        selected Field-table rows.
    """
    xds = xr.Dataset(attrs={"type": "field_and_source"})

    field_df = _read_field_table(asdm)

    field_id = partition_descr["fieldId"]
    field_df = field_df.loc[field_df["fieldId"].isin(field_id)]

    if (field_df["numPoly"] > 1).any():
        xradio_logger().warning(
            "Field directions as polynomials with more than one "
            "coefficient (numPoly > 1) are not supported. "
            "Keeping only the first coefficient. If this is a "
            "legitimate ASDM.Please report this as a bug/missing feature "
        )
        # keep only the first coefficient of the polynomial so that
        # we can generate something in field_and_source_xds. Ordinary
        # directions are already [ra, dec] and must be left unchanged.
        for direction_var in ["phaseDir", "referenceDir"]:
            field_df[direction_var] = field_df[direction_var].apply(
                lambda x: x[0] if np.ndim(x) > 1 else x
            )

    field_name = (
        field_df["fieldName"].astype("str").str.strip()
        + "_"
        + field_df["fieldId"].astype("str")
    ).to_numpy(dtype="str")
    field_coords = {
        "sky_dir_label": ["ra", "dec"],
        "field_name": ("field_name", field_name),
    }
    xds = xds.assign_coords(field_coords)

    phase_or_reference = "REFERENCE" if is_single_dish else "PHASE"
    center_direction_dv = f"FIELD_{phase_or_reference}_CENTER_DIRECTION"

    center_direction = _make_field_center_direction(xds, field_df, is_single_dish)
    xds[center_direction_dv] = (
        ["field_name", "sky_dir_label"],
        center_direction,
    )
    direction_frame = [
        retrieve_field_direction_frame(field_df, single_id) for single_id in field_id
    ]
    direction_frame = check_if_consistent(
        np.array(direction_frame), "field direction code (frame)"
    )
    xds.data_vars[center_direction_dv].attrs.update(
        make_sky_coord_measure_attrs("rad", direction_frame)
    )

    return xds, field_df


def _make_field_center_direction(
    xds: xr.Dataset, field_df: pd.DataFrame, is_single_dish: bool
) -> np.ndarray:
    """Return field center directions as an RA/Dec array.

    Parameters
    ----------
    xds : xr.Dataset
        Field dataset providing the expected empty-array shape.
    field_df : pd.DataFrame
        Selected Field-table rows.
    is_single_dish : bool
        Whether to use reference rather than phase directions.

    Returns
    -------
    np.ndarray
        Field center directions with shape ``(field, sky direction)``.
    """
    direction_attribute = "referenceDir" if is_single_dish else "phaseDir"
    center_direction = field_df[direction_attribute].to_numpy()
    if center_direction.size > 0:
        center_direction = np.vstack(center_direction)
    else:
        center_direction = np.empty(
            xds.coords["field_name"].shape + (2,), dtype="float64"
        )
    return center_direction


def _read_field_table(asdm: pyasdm.ASDM) -> pd.DataFrame:
    """Read required and optional attributes from the ASDM Field table.

    Parameters
    ----------
    asdm : pyasdm.ASDM
        ASDM object containing the Field table.

    Returns
    -------
    pd.DataFrame
        Field-table rows with the required attributes and any available
        optional attributes.
    """

    sdm_field_required_attrs = [
        "fieldId",
        "numPoly",
        "fieldName",
        "phaseDir",
        "referenceDir",
    ]
    sdm_field_optional_attrs = ["ephemerisId", "sourceId", "directionCode"]
    # sourceId is an opt attr, but so far always present in ALMA ASDMs. directionCode also seems to
    # always be present. ephemerisId is NOT always present.
    field_df = exp_asdm_table_to_df(
        asdm,
        "Field",
        sdm_field_required_attrs + sdm_field_optional_attrs,
        optional_per_row=True,
    )

    return field_df


def _extract_source_info(
    xds: xr.Dataset, asdm: pyasdm.ASDM, field_df: pd.DataFrame, spectral_window_id: int
) -> xr.Dataset:
    """Add source and optional spectral-line metadata to a field dataset.

    Select Source-table rows matching the field rows and spectral-window ID,
    then add source names and direction to ``xds``. When line information is
    available, add line names, rest frequencies, and systemic velocities. If
    the field rows have no source IDs, assign ``"Unknown"`` source names and
    return without reading the Source table.

    Parameters
    ----------
    xds : xr.Dataset
        Dataset to augment, with a ``field_name`` dimension and a
        ``sky_dir_label`` coordinate.
    asdm : pyasdm.ASDM
        ASDM object from which to read Source-table metadata.
    field_df : pd.DataFrame
        Selected Field-table rows, including ``sourceId`` when available.
    spectral_window_id : int
        Spectral-window ID used to filter Source-table rows.

    Returns
    -------
    xr.Dataset
        The dataset augmented with source metadata when available.
    """

    if field_df.empty or field_df["sourceId"].isnull().all():
        xradio_logger().warning(
            "No sourceId found in the Field table. No source information will be included in field_and_source_xds."
        )
        unknown = to_np_array(["Unknown"] * field_df.shape[0]).astype("str")
        xds = xds.assign_coords({"source_name": ("field_name", unknown)})
        return xds

    source_df = _read_source_table(asdm)

    source_id = field_df["sourceId"].unique()
    # Intentionally take only first (and only) "timeInterval"
    # - never seen more than one interval in the ASDM/Source table
    # - multiple source intervals not considered in MSv4.
    source_df = source_df.loc[
        (source_df["spectralWindowId"] == spectral_window_id)
        & (source_df["sourceId"].isin(np.array(source_id)))
    ].drop_duplicates(subset=["sourceId", "spectralWindowId"], keep="first")
    # align by sourceId in the field_df order, for next steps
    source_df = pd.merge(field_df["sourceId"], source_df, on="sourceId")

    if field_df["sourceId"].isnull().any():
        raise RuntimeError(
            "Unexpected inconsistency. sourceId is missing for some "
            f"rows of the Field table. {spectral_window_id=}, "
            f"{source_id=}.\n{field_df=}\n{source_df=}"
        )

    if len(source_df) != len(field_df):
        raise RuntimeError(
            "Unexpected inconsistency. Not all fields "
            "have a corresponding row in the Source table. "
            f"{spectral_window_id=}, {source_id=}.\n{field_df=}\n{source_df=}"
        )

    source_name = source_df["sourceName"].to_numpy(dtype="str")
    source_coords = {"source_name": ("field_name", source_name)}
    xds = xds.assign_coords(source_coords)

    source_direction = np.vstack(source_df["direction"].to_numpy())

    # Do we need all, other than to check uniqueness?
    direction_code = []
    for source_idx in range(len(source_direction)):
        source_idx_index = source_df.index[source_idx]
        source_key = (
            source_df.at[source_idx_index, "sourceId"],
            source_df.at[source_idx_index, "timeInterval"],
            source_df.at[source_idx_index, "spectralWindowId"],
        )
        direction_code.append(get_source_direction_code(asdm, source_key))

    direction_code = check_if_consistent(
        np.array(direction_code), "source direction code (frame)"
    )
    xds["SOURCE_DIRECTION"] = (
        ["field_name", "sky_dir_label"],
        source_direction,
        make_sky_coord_measure_attrs("rad", direction_code),
    )

    xds = _add_line_info(xds, source_df)

    return xds


def _read_source_table(asdm: pyasdm.ASDM) -> pd.DataFrame:
    """Read required and optional source metadata from the ASDM Source table.

    Parameters
    ----------
    asdm : pyasdm.ASDM
        ASDM object containing the Source table.

    Returns
    -------
    pd.DataFrame
        Source-table rows and the requested metadata columns.
    """

    sdm_source_required_attrs = [
        "sourceId",
        "timeInterval",
        "spectralWindowId",
        "direction",
        "sourceName",
    ]
    sdm_source_optional_attrs = [
        "directionCode",
        "numLines",
        "transition",
        "restFrequency",
        "sysVel",
        "frequencyRefCode",
    ]
    source_df = exp_asdm_table_to_df(
        asdm,
        "Source",
        sdm_source_required_attrs + sdm_source_optional_attrs,
        optional_per_row=True,
    )

    return source_df


def _add_line_info(xds: xr.Dataset, source_df: pd.DataFrame) -> xr.Dataset:
    """Add spectral-line metadata from source rows to a dataset.

    If any source row has line information, add line labels and names,
    rest frequencies, and systemic velocities as coordinates or variables.


    Parameters
    ----------
    xds : xr.Dataset
        Dataset to which the line metadata is added.
    source_df : pd.DataFrame
        Source-table rows, including line metadata columns.

    Returns
    -------
    xr.Dataset
        Dataset with line metadata when it is available; otherwise unchanged.
    """

    max_line_info_len = int(pd.to_numeric(source_df["numLines"].fillna(0)).max())
    line_info_available = max_line_info_len > 0
    if line_info_available:
        line_label = [f"{idx}" for idx in range(max_line_info_len)]

        line_name = _strip_and_pad_line_values(
            source_df["transition"], max_line_info_len
        )
        line_coords = {
            "line_label": line_label,
            "line_name": (["field_name", "line_label"], line_name),
        }
        xds = xds.assign_coords(line_coords)

        rest_freq = _pad_line_values(source_df["restFrequency"], max_line_info_len)
        frequency_frame = retrieve_source_frequency_frame(source_df)
        xds["LINE_REST_FREQUENCY"] = (
            ["field_name", "line_label"],
            rest_freq,
            make_spectral_coord_measure_attrs("Hz", observer=frequency_frame),
        )

        sys_vel = _pad_line_values(source_df["sysVel"], max_line_info_len)
        xds["LINE_SYSTEMIC_VELOCITY"] = (
            ["field_name", "line_label"],
            sys_vel,
            make_quantity_attrs("m/s"),
        )

    return xds


def _strip_and_pad_line_values(
    values: pd.Series, max_line_info_len: int
) -> np.ndarray[str]:
    """Strip surrounding double quotes from line names and pad them by row.

    The list-valued entries in ``values`` are expanded into a two-dimensional
    array; missing entries and shorter rows are padded with empty strings.

    Parameters
    ----------
    values : pd.Series
        Per-source lists of line-name strings, or missing values.
    max_line_info_len : int
        Number of line columns in the output array. Rows are padded or
        truncated to this width.

    Returns
    -------
    np.ndarray
        Two-dimensional array of stripped line names.
    """
    # use .apply(pd.Series) to expand into separate columns the elements of the line values (list)
    # fill values are ""
    padded_ndarray = (
        values.apply(
            lambda lst: (
                [s.strip('"') for s in lst]
                if isinstance(lst, (list, tuple, np.ndarray))
                else []
            )
        )
        .apply(pd.Series)
        .reindex(columns=range(max_line_info_len))
        .fillna("")
        .to_numpy()
    )
    return padded_ndarray


def _pad_line_values(
    values: pd.Series, max_line_info_len: int
) -> np.ndarray[np.float64]:
    """Expand per-source numeric line values into a padded two-dimensional array.

    Parameters
    ----------
    values : pd.Series
        Per-source lists of numeric line values, or missing values.
    max_line_info_len : int
        Number of line columns in the output array. Rows are padded with
        ``NaN`` or truncated to this width.

    Returns
    -------
    np.ndarray
        Two-dimensional array with missing entries padded by ``NaN``.
    """
    # use .apply(pd.Series) to expand into separate columns the elements of the line values (list)
    # fill values are np.nan
    padded_ndarray = (
        values.apply(pd.Series).reindex(columns=range(max_line_info_len)).to_numpy()
    )
    return padded_ndarray


def _extract_ephemeris_info(
    xds: xr.Dataset,
    asdm: pyasdm.ASDM,
    field_df: pd.DataFrame,
    time_to_interpolate: xr.DataArray,
    ephemeris_interpolate: bool = True,
) -> xr.Dataset:
    """Add ephemeris-based source coordinates and interpolate them if requested.

    If the selected fields do not reference an ephemeris, the dataset is
    returned unchanged. Otherwise, ephemeris time, observer position, source
    direction, distance, and radial velocity metadata are added. Source
    direction and distance are then either interpolated into the requested
    time coordinate or retained on the ephemeris time grid before being
    combined with the field center direction.

    From casadocs (https://casadocs.readthedocs.io/en/stable/notebooks/ephemeris_data.html):
    The ephemerides used by ALMA are originally for the observer location of ALMA (topocentric).
    They use the ICRS coordinate reference frame and typically have a time spacing of ten or
    twenty minutes.
    Note: in the importasdm task, the parameter convert_ephem2geo is True by default. It is
    passed to the sdm tool but never used there. The conversion takes place in the task, using
    casatassks/convertephem.py


    Parameters
    ----------
    xds : xr.Dataset
        Field and source dataset to augment.
    asdm : pyasdm.ASDM
        ASDM object containing the Ephemeris table.
    field_df : pd.DataFrame
        Selected Field-table rows, including ``ephemerisId``.
    time_to_interpolate : xr.DataArray
        Target time coordinate for ephemeris interpolation.
    ephemeris_interpolate : bool, default True
        Whether to interpolate the complete dataset to the target times.

    Returns
    -------
    xr.Dataset
        Dataset augmented with ephemeris-derived coordinates and variables.
    """

    ephemeris_id = field_df["ephemerisId"]
    if pd.isna(ephemeris_id).all():
        return xds

    ephemeris_id = check_if_consistent(
        ephemeris_id.to_numpy(),
        "field ephemerisId",
        "Multiple or mixed ephemerides per partition are not supported",
    )
    ephemeris_df = _read_ephemeris_table(asdm, ephemeris_id)
    if ephemeris_df.empty:
        xradio_logger().warning(
            f"No ephemeris info for the ephemeris id: {ephemeris_id}. "
        )
        return xds

    xds.attrs["type"] = "field_and_source_ephemeris"

    xds = _add_coord_ephemeris_time(xds, ephemeris_df)

    xds = _add_observer_position(xds, ephemeris_df)

    xds = _add_source_direction_and_distance(xds, ephemeris_df)

    xds = _add_source_radvel(xds, ephemeris_df)

    xds = _interpolate_and_sum_source_and_field_direction(
        xds, time_to_interpolate, ephemeris_interpolate
    )

    return xds


def _read_ephemeris_table(asdm: pyasdm.ASDM, ephemeris_id: int) -> pd.DataFrame:
    """Read required and optional metadata from the ASDM Ephemeris table.

    Parameters
    ----------
    asdm : pyasdm.ASDM
        ASDM object containing the Ephemeris table.
    ephemeris_id: int
        Relevant ID for this partition. From the ASDM ephemerisId

    Returns
    -------
    pd.DataFrame
        Ephemeris-table rows and the requested metadata columns.
    """

    # CASA's importasdm/sdm tool fills:
    # - MJD, (RA, DEC, Rho) (from "dir"),
    # - RadVel (if present, it is an optional parameter)
    # it also creates the columns diskLong and diskLast, leaving them unset/0
    sdm_ephemeris_required_attrs = [
        "timeInterval",
        "ephemerisId",
        "observerLocation",
        "equinoxEquator",
        "dir",
        "distance",
        # "timeOrigin",  # timeOrigin only needed to evaluate polynomials
        "numPolyDir",
    ]
    sdm_ephemeris_optional_attrs = [
        "radVel",
        "numPolyRadVel",
    ]

    ephemeris_df = exp_asdm_table_to_df(
        asdm,
        "Ephemeris",
        sdm_ephemeris_required_attrs + sdm_ephemeris_optional_attrs,
        optional_per_row=True,
    )

    ephemeris_df = ephemeris_df.loc[ephemeris_df["ephemerisId"].isin([ephemeris_id])]

    return ephemeris_df


def _add_coord_ephemeris_time(
    xds: xr.Dataset, ephemeris_df: pd.DataFrame
) -> xr.Dataset:
    """Add ephemeris midpoint times as a coordinate to a dataset.

    Parameters
    ----------
    xds : xr.Dataset
        Dataset to augment.
    ephemeris_df : pd.DataFrame
        Ephemeris rows containing ASDM time intervals.

    Returns
    -------
    xr.Dataset
        Dataset with the ``time_ephemeris`` coordinate and its time metadata.
    """

    # pyasdm/TimeInterval has t_start, width (=> t_start+width=t_end)
    middle_points = (
        ephemeris_df["timeInterval"].apply(lambda x: x.getMidPoint().get()).to_numpy()
    )
    time_middle_point = convert_time_asdm_to_unix(middle_points)
    time_coord = {"time_ephemeris": time_middle_point}
    xds = xds.assign_coords(time_coord)

    # TODO: revise/settle the tai <=> utc/unix discrepancies together with other datasets (xradio/689)
    time_ephemeris_attrs = make_time_measure_attrs("s", "tai", time_format="unix")
    time_ephemeris_attrs["type"] = "time_ephemeris"
    xds["time_ephemeris"].attrs = time_ephemeris_attrs

    return xds


def _add_observer_position(xds: xr.Dataset, ephemeris_df: pd.DataFrame) -> xr.Dataset:
    """Add the ephemeris observer position as an Earth-centered Cartesian variable.

    Parameters
    ----------
    xds : xr.Dataset
        Dataset to augment.
    ephemeris_df : pd.DataFrame
        Ephemeris rows containing the observer location.

    Returns
    -------
    xr.Dataset
        Dataset with ``OBSERVER_POSITION`` and its location metadata.
    """

    observer_location = ephemeris_df["observerLocation"]
    if not observer_location.apply(
        lambda location: np.array_equal(location, observer_location.iloc[0])
    ).all():
        xradio_logger().warning(
            "Observer location varies throughout the ephemeris table. This is not expected nor supported. "
            "taking the fist location anyway."
        )
    observer_location = observer_location.iloc[0]
    # ASDM docs for observerLocation: A triple with all its elements equal to 0.0 will mean that a geocentric
    # coordinate system is in use instead of a topocentric one.
    # (But importasdm compares only the third element (distance) against 0.0)
    #
    # usual/probably-always?: topocentric
    is_geocentric = (
        observer_location[0] == observer_location[1] == observer_location[2] == 0.0
    )

    if is_geocentric:
        observer_position = [0.0, 0.0, 0.0]
    else:
        location = EarthLocation.from_geodetic(
            lon=observer_location[0] * u.rad,
            lat=observer_location[1] * u.rad,
            height=observer_location[2] * u.m,
            ellipsoid="WGS84",
        )
        observer_position = location.itrs.cartesian.xyz.to_value(u.m)

    xds = xds.assign_coords(
        {"sky_dis_label": ["dist"], "cartesian_pos_label": ["x", "y", "z"]}
    )

    xds["OBSERVER_POSITION"] = (["cartesian_pos_label"], observer_position)
    coordinate_system = "topocentric" if not is_geocentric else "geocentric"
    observer_position_attrs = {
        "type": "location",
        "units": "m",
        "frame": "ITRS",
        "origin_object_name": "Earth",
        "coordinate_system": coordinate_system,
    }
    xds.data_vars["OBSERVER_POSITION"].attrs = observer_position_attrs

    return xds


def _add_source_direction_and_distance(
    xds: xr.Dataset, ephemeris_df: pd.DataFrame
) -> xr.Dataset:
    """Add ephemeris source direction and distance variables to a dataset.

    Direction and distance polynomial coefficients are reduced to their first
    coefficient, as higher-order polynomials are not supported.

    Note: importasdm takes equator 2000.0 as "ICRF/ICRS" => "icrs" for the source
    direction/distance frame

    Parameters
    ----------
    xds : xr.Dataset
        Dataset to augment.
    ephemeris_df : pd.DataFrame
        Ephemeris rows containing direction, distance, and equinox metadata.

    Returns
    -------
    xr.Dataset
        Dataset with ``SOURCE_DIRECTION`` and ``SOURCE_DISTANCE`` variables.

    """

    polynomial_direction = (
        pd.to_numeric(ephemeris_df["numPolyDir"], errors="coerce") > 1
    ).any()
    if polynomial_direction:
        xradio_logger().warning(
            "Directions given as polynomials of order > 1 (NumPolyDir). "
            "This is not supported. Ignoring coefficients other than 0"
        )
    direction = np.array([[x[0][0], x[0][1]] for x in ephemeris_df["dir"]])
    distance = ephemeris_df["distance"].str[0].to_numpy()

    sky_coord_units = "rad"  # Fixed in ASDM table
    expected_equator = 2000.0
    if not (ephemeris_df["equinoxEquator"] == expected_equator).all():
        xradio_logger().warning(
            f"EquinoxEquator is not as expected: {expected_equator}. This is not expected nor supported. "
            "assuming ICRS frame with J2000.0 epoch."
        )
    sky_coord_frame = "icrs"

    direction_attrs = {
        "type": "sky_coord",
        "frame": sky_coord_frame,
        "units": sky_coord_units,
    }
    xds["SOURCE_DIRECTION"] = (
        ["time_ephemeris", "sky_dir_label"],
        direction,
        direction_attrs,
    )

    distance_attrs = {
        "type": "sky_coord",
        "frame": sky_coord_frame,
        "units": "m",
    }
    xds["SOURCE_DISTANCE"] = (
        ["time_ephemeris", "sky_dis_label"],
        np.column_stack((distance,)),
        distance_attrs,
    )

    return xds


def _add_source_radvel(xds: xr.Dataset, ephemeris_df: pd.DataFrame) -> xr.Dataset:
    """Add ephemeris source radial velocity when it is available.

    Parameters
    ----------
    xds : xr.Dataset
        Dataset to augment.
    ephemeris_df : pd.DataFrame
        Ephemeris rows containing optional radial-velocity coefficients.

    Returns
    -------
    xr.Dataset
        Dataset with ``SOURCE_RADIAL_VELOCITY`` when radial velocity data
        exists; otherwise, the input dataset unchanged.
    """

    polynomial_radvel = (
        pd.to_numeric(ephemeris_df["numPolyRadVel"], errors="coerce") > 1
    ).any()
    if polynomial_radvel:
        xradio_logger().warning(
            "Radial velocities given as polynomials of order > 1 (NumPolyRadVel). "
            "This is not supported. Ignoring coefficients other than 0"
        )

    if not pd.isna(ephemeris_df["radVel"]).all():
        radvel = ephemeris_df["radVel"].str[0].to_numpy()
        xds["SOURCE_RADIAL_VELOCITY"] = (["time_ephemeris"], radvel)
        xds["SOURCE_RADIAL_VELOCITY"].attrs = {"type": "quantity", "units": "m/s"}

    return xds


def _interpolate_and_sum_source_and_field_direction(
    xds: xr.Dataset,
    time_to_interpolate: xr.DataArray,
    ephemeris_interpolate: bool = True,
) -> xr.Dataset:

    if ephemeris_interpolate:
        xds = rename_and_interpolate_to_time(
            xds, "time_ephemeris", time_to_interpolate, "field_and_source_xds"
        )
        source_direction_interpolated = xds["SOURCE_DIRECTION"]
        source_distance_interpolated = xds["SOURCE_DISTANCE"]

    else:
        source_direction_interpolated = interpolate_to_time(
            xds["SOURCE_DIRECTION"],
            time_to_interpolate,
            "field_and_source_xds",
            "time_ephemeris",
        )
        source_distance_interpolated = interpolate_to_time(
            xds["SOURCE_DISTANCE"],
            time_to_interpolate,
            "field_and_source_xds",
            "time_ephemeris",
        )

    # Expand from n fields to n times (of interpolated source data)
    xds = xds.isel(field_name=np.zeros(time_to_interpolate.size, dtype=int))

    xds = xds.assign_coords({"time": ("field_name", time_to_interpolate.data)})
    # TODO: revise/settle the tai <=> utc/unix discrepancies together with other datasets
    # (xradio/689) - also check against "standard_time_coord_attrs"
    time_attrs = make_time_measure_attrs("s", "tai", time_format="unix")
    xds["time"].attrs = time_attrs
    xds = xds.swap_dims({"field_name": "time"})

    phase_or_reference = (
        "PHASE" if "FIELD_PHASE_CENTER_DIRECTION" in xds.data_vars else "REFERENCE"
    )
    center_direction_name = f"FIELD_{phase_or_reference}_CENTER_DIRECTION"
    center_distance_name = f"FIELD_{phase_or_reference}_CENTER_DISTANCE"

    overall_field_center_direction = wrap_to_pi(
        xds[center_direction_name].data + source_direction_interpolated
    )

    xds[center_direction_name] = (
        ["time", "sky_dir_label"],
        overall_field_center_direction.data,
    )
    xds.data_vars[center_direction_name].attrs.update(xds["SOURCE_DIRECTION"].attrs)

    xds[center_distance_name] = (
        ["time", "sky_dis_label"],
        source_distance_interpolated.data,
    )
    xds.data_vars[center_distance_name].attrs.update(xds["SOURCE_DISTANCE"].attrs)

    return xds
