import datetime
import importlib
import itertools

import numpy as np
import pandas as pd
import pyasdm
import xarray as xr

from xradio._utils.dict_helpers import (
    make_quantity,
    make_quantity_attrs,
    make_spectral_coord_measure_attrs,
    make_spectral_coord_reference_dict,
    make_time_measure_attrs,
)
from xradio._utils.list_and_array import check_if_consistent, is_decreasing
from xradio._utils.logging import xradio_logger
from xradio.measurement_set._utils._asdm import asdm_backend_arrays
from xradio.measurement_set._utils._asdm._utils._bdf.load_time import (
    load_times_from_partition_bdfs,
)
from xradio.measurement_set._utils._asdm._utils.load_time_metadata import (
    load_times_from_partition_metadata,
)
from xradio.measurement_set._utils._asdm._utils.metadata_tables import (
    exp_asdm_table_to_df,
)
from xradio.measurement_set._utils._asdm._utils.spectral_window import (
    ensure_spw_name_conforms,
    get_chan_width,
    get_reference_frame,
    get_spw_frequency_centers,
    get_spw_name,
)
from xradio.measurement_set._utils._asdm._utils.time import convert_time_asdm_to_unix
from xradio.measurement_set._utils._asdm.create_antenna_xds import create_antenna_xds
from xradio.measurement_set._utils._asdm.create_field_and_source_xds import (
    create_field_and_source_xds,
)
from xradio.measurement_set._utils._asdm.create_info_dicts import create_info_dicts
from xradio.measurement_set._utils._asdm.create_pointing_xds import create_pointing_xds
from xradio.measurement_set._utils._asdm.create_weather_xds import create_weather_xds
from xradio.measurement_set.schema import MSV4_SCHEMA_VERSION


def open_partition(
    asdm: pyasdm.ASDM,
    partition_descr: dict[str, np.ndarray],
    with_pointing: bool = False,
    pointing_for_only_spectral_resolution_types: list[str] = None,
    ephemeris_interpolate: bool = True,
    time_source: str = "bdf",
) -> xr.DataTree:
    """Open an ASDM partition and assemble its MSv4 DataTree.

    The tree contains the correlated data, antenna metadata, and field/source
    metadata. It also includes pointing data when requested and permitted by
    the spectral-type filter.

    Parameters
    ----------
    asdm : pyasdm.ASDM
        ASDM object containing the partition's metadata and data.
    partition_descr : dict[str, np.ndarray]
        Partition description mapping ASDM keys or attributes to their IDs.
    with_pointing : bool, default False
        Whether to include a pointing dataset in the tree. Under development and
        unstable.
    pointing_for_only_spectral_resolution_types : list[str] or None, default None
        Optional allowlist of partition ``spectralType`` values for which
        pointing data should be included. The filter applies only when
        ``with_pointing`` is true. If this is ``None`` or empty, pointing data
        is included for every partition when requested.
    ephemeris_interpolate: bool, optional
        Whether to interpolate ephemeris data to the correlated_xds time
        coordinate. True by default.

    Returns
    -------
    xr.DataTree
        DataTree containing the partition's correlated data and metadata.
    """

    # correlated_xds with already populated coordinates, data variables and info_dicts
    correlated_xds, num_antenna, spw_id, is_single_dish = create_correlated_xds(
        asdm, partition_descr, time_source
    )

    # antenna_xds
    antenna_xds = create_antenna_xds(
        asdm, num_antenna, spw_id, correlated_xds.polarization
    )

    # TODO?:

    # gain_curve_xds

    # phase_calibration_xds

    # system_calibration_xds

    # weather_xds. TODO: create only once in caller/open_asdm
    try:
        weather_xds = create_weather_xds(asdm)
    except (AttributeError, RuntimeError) as exc:
        xradio_logger().warning(
            f"Failed to create the weather_xds sub-dataset. Exception details: {exc}"
        )
        weather_xds = None

    # pointing_xds
    read_pointing = with_pointing and (
        not pointing_for_only_spectral_resolution_types
        or partition_descr["spectralType"]
        in pointing_for_only_spectral_resolution_types
    )
    if read_pointing:
        try:
            pointing_xds = create_pointing_xds(asdm)
        except (AttributeError, RuntimeError) as exc:
            xradio_logger().warning(
                f"Failed to create the pointing_xds sub-dataset. Exception details: {exc}"
            )
            pointing_xds = None

    # phased_array_xds

    is_spectrum_xds = correlated_xds.attrs["type"] == "spectrum"

    # field_and_source_xds
    field_and_source_xds = create_field_and_source_xds(
        asdm,
        partition_descr,
        spw_id,
        is_spectrum_xds,
        correlated_xds.coords["time"],
        ephemeris_interpolate,
    )

    if not is_spectrum_xds:
        uvw_data_var = _create_uvw_data_var(
            correlated_xds.sizes,
            correlated_xds.coords["time"],
            correlated_xds.coords["baseline_antenna1_name"],
            correlated_xds.coords["baseline_antenna2_name"],
            antenna_xds.data_vars["ANTENNA_POSITION"],
            field_and_source_xds.FIELD_PHASE_CENTER_DIRECTION,
        )
        correlated_xds.attrs["data_groups"]["base"]["uvw"] = next(iter(uvw_data_var))
        correlated_xds = correlated_xds.assign(uvw_data_var)

    msv4_xdt = xr.DataTree()
    msv4_xdt.dataset = correlated_xds
    msv4_xdt["/antenna_xds"] = antenna_xds
    msv4_xdt["/field_and_source_base_xds"] = field_and_source_xds
    if weather_xds is not None:
        msv4_xdt["/weather_xds"] = weather_xds
    if read_pointing and pointing_xds:
        msv4_xdt["/pointing_xds"] = pointing_xds

    xradio_logger().debug(
        f"Openend partition, {is_spectrum_xds=} {is_single_dish=}, {spw_id=}, {num_antenna=}"
    )

    return msv4_xdt


def create_correlated_xds(
    asdm: pyasdm.ASDM,
    partition_descr: dict[str, np.ndarray],
    time_source: str = "bdf",
) -> tuple[xr.DataTree, int, int, bool]:
    """
    Create an MSv4 dataset for a partition of correlated ASDM data.

    The dataset includes coordinates, time variables, visibility-related data
    variables, and metadata derived from the ASDM and its BDFs. Its ``type``
    attribute is set to ``"visibility"``, ``"spectrum"``, or ``"radiometer"``
    according to the observation metadata.

    Parameters
    ----------
    asdm : pyasdm.ASDM
        The ASDM object containing the raw data.
    partition_descr : dict[str, np.ndarray]
        Partition description containing the ASDM metadata and BDF paths.

    Returns
    -------
    tuple[xr.DataTree, int, int, bool]
        A tuple containing the dataset, antenna count, spectral window ID, and
        whether the ASDM contains single-dish data, respectively.

        - xds : xr.Dataset
            Dataset with coordinates, data variables, and MSv4 metadata.
        - num_antenna : int
            Number of antennas in the partition.
        - spw_id : int
            Spectral window ID for the partition.
        - is_single_dish : bool
            ``True`` if the referenced configurations are single-dish;
            otherwise ``False``.
    Notes
    -----
    The dataset follows the MSv4 schema and contains schema and creator
    metadata, coordinates, time variables, data variables, and a base data
    group definition.
    """

    datetime_now = datetime.datetime.now(datetime.UTC).isoformat()
    xds = xr.Dataset(
        attrs={
            "schema_version": MSV4_SCHEMA_VERSION,
            "creator": {
                "software_name": "xradio",
                "version": importlib.metadata.version("xradio"),
            },
            "creation_date": datetime_now,
            "type": "",
        }
    )

    info_dicts = create_info_dicts(asdm, xds, partition_descr)
    xds.attrs.update(info_dicts)

    is_single_dish = find_if_single_dish(asdm)
    if xds.attrs["processor_info"]["type"] == "RADIOMETER":
        xds.attrs["type"] = "radiometer"
    else:
        xds.attrs["type"] = "spectrum" if is_single_dish else "visibility"
    is_spectrum_xds = xds.attrs["type"] == "spectrum"
    (
        coords,
        coord_attrs,
        num_antenna,
        spw_id,
        bdf_spw_id,
        time_vars,
        time_indices_by_bdf,
    ) = create_coordinates(
        asdm,
        partition_descr,
        is_spectrum_xds,
        time_source,
        is_radiometer=xds.attrs["processor_info"]["type"] == "RADIOMETER",
    )
    xds = _assign_coords_and_attributes(xds, coords, coord_attrs)

    xds = xds.assign(time_vars)
    xds = xds.assign(
        create_data_vars(
            xds,
            is_spectrum_xds,
            partition_descr["BDFPath"],
            bdf_spw_id,
            time_indices_by_bdf,
        )
    )
    for axis in ("time", "frequency"):
        if is_decreasing(
            xds[axis].values,
            f"The {axis} axis of spectral window {spw_id} is not monotonic: import "
            "the ASDM with CASA (importasdm) and convert the MS with "
            "convert_msv2_to_processing_set, which sorts distinct values, or fix "
            "the order with CASA.",
        ):
            xds = xds.isel({axis: slice(None, None, -1)})

    is_spectrum_xds = xds.attrs["type"] == "spectrum"
    correlated_data_name = "SPECTRUM" if is_spectrum_xds else "VISIBILITY"
    data_group_base = {
        "correlated_data": correlated_data_name,
        "flag": "FLAG",
        "weight": "WEIGHT",
        "field_and_source": "field_and_source_base_xds",
        "description": "Base data group derived from data in ASDM BDFs",
        "date": datetime_now,
    }
    xds.attrs.update({"data_groups": {"base": data_group_base}})

    return xds, num_antenna, spw_id, is_single_dish


def find_if_single_dish(asdm: pyasdm.ASDM) -> bool:
    """Determine whether the ASDM is single-dish.

    The ASDM is considered single-dish when every referenced configuration has
    a correlation mode ``AUTO_ONLY``. Configuration descriptions not referenced
    by the ``Main`` table are ignored.

    Parameters
    ----------
    asdm : pyasdm.ASDM
        ASDM object

    Returns
    -------
    bool
        ``True`` when all configurations used by the dataset are auto-only;
        otherwise ``False``.
    """
    asdm_main_attrs = [
        "configDescriptionId",
    ]
    main_df = exp_asdm_table_to_df(asdm, "Main", asdm_main_attrs)

    asdm_config_description_attrs = [
        "configDescriptionId",
        "correlationMode",
    ]
    config_description_df = exp_asdm_table_to_df(
        asdm, "ConfigDescription", asdm_config_description_attrs
    )

    unique_used_configs_df = config_description_df[
        config_description_df["configDescriptionId"].isin(
            main_df["configDescriptionId"]
        )
    ]

    is_single_dish = (
        not unique_used_configs_df.empty
        and (
            unique_used_configs_df["correlationMode"]
            == pyasdm.enumerations.CorrelationMode.AUTO_ONLY
        ).all()
    )
    return is_single_dish


def create_data_vars(
    xds: xr.Dataset,
    is_spectrum_xds: bool,
    bdf_paths: list[str],
    bdf_spw_id: int,
    time_indices_by_bdf: dict,
) -> dict[str, tuple]:
    """
    Create lazy-backed data-variable definitions for a partition.

    Visibility or spectrum values and flags are read from the partition's BDFs
    when accessed. The WEIGHT variable is a placeholder of ones because ASDM
    does not provide weights.

    Parameters
    ----------
    xds : xr.Dataset
        Dataset whose sizes define the data-variable shapes. It must include
        ``time``, ``frequency``, and ``polarization``, plus ``antenna_name``
        for spectrum data or ``baseline_id`` otherwise.
    is_spectrum_xds : bool
        Whether to create a ``SPECTRUM`` variable over ``antenna_name``.
        Otherwise, create a ``VISIBILITY`` variable over ``baseline_id``.
    bdf_paths : list[str]
        Paths to the partition's BDFs, used to load visibility/spectrum values
        and flags.
    bdf_spw_id : int
        Spectral-window index within the BDFs.
    time_indices_by_bdf : dict
        Mapping of BDFs to their corresponding time-index ranges.

    Returns
    -------
    dict[str, tuple]
        Mapping of variable names to xarray variable definitions, represented
        as ``(dims, data[, attrs])`` tuples. It contains ``SPECTRUM`` or
        ``VISIBILITY``, ``WEIGHT``, and ``FLAG``. Their dimensions are
        ``(time, antenna_name, frequency, polarization)`` for spectrum data
        and ``(time, baseline_id, frequency, polarization)`` otherwise.

    Notes
    -----
    The data variables use lazy indexing, so BDF data is loaded on access.
    UVW is not created by this function.
    """

    data_vars = {}

    if is_spectrum_xds:
        baseline_or_antenna_dim = "antenna_name"
        data_var_name = "SPECTRUM"
    else:
        baseline_or_antenna_dim = "baseline_id"
        data_var_name = "VISIBILITY"

    dims_data_weight_flag = [
        "time",
        baseline_or_antenna_dim,
        "frequency",
        "polarization",
    ]
    shape_vis_weight_flag = (
        xds.sizes["time"],
        xds.sizes[baseline_or_antenna_dim],
        xds.sizes["frequency"],
        xds.sizes["polarization"],
    )

    data_attrs = {
        "type": "quantity",
        "units": "",  # Do the ASDM/BDFs give anything?
        "field_and_source_xds": None,
        "encoding": {
            "preferred_chunks": {
                "time": 1,
                "polarization": shape_vis_weight_flag[-1],
            }
        },
    }
    data_vars[data_var_name] = (
        dims_data_weight_flag,
        xr.core.indexing.LazilyIndexedArray(
            asdm_backend_arrays.VisibilitySpectrumArray(
                data_var_name,
                shape_vis_weight_flag,
                bdf_paths,
                bdf_spw_id,
                time_indices_by_bdf,
            )
        ),
        data_attrs,
    )

    data_vars["WEIGHT"] = (
        dims_data_weight_flag,
        xr.core.indexing.LazilyIndexedArray(
            asdm_backend_arrays.WeightArray(shape_vis_weight_flag)
        ),
    )

    data_vars["FLAG"] = (
        dims_data_weight_flag,
        xr.core.indexing.LazilyIndexedArray(
            asdm_backend_arrays.FlagArray(
                shape_vis_weight_flag, bdf_paths, bdf_spw_id, time_indices_by_bdf
            )
        ),
        {
            "encoding": {
                "preferred_chunks": {
                    "time": 1,
                    "polarization": shape_vis_weight_flag[-1],
                },
            }
        },
    )

    return data_vars


def _times_within_scan_range(
    time_centers: np.ndarray,
    durations: np.ndarray,
    scans_metadata_df: pd.DataFrame,
) -> bool:
    """Whether metadata times fall inside the Scan table time range.

    Some ASDMs have Main rows with zero or placeholder times (for example
    ``uid___A002_Xbb0685_X4e96``, MOUS ``2016.1.00912.S``), which produce
    times near the MJD epoch.
    Comparing against the Scan start/end catches those without reading BDFs.

    Parameters
    ----------
    time_centers : np.ndarray
        Integration center times, in Unix seconds.
    durations : np.ndarray
        Integration durations, in seconds. The largest duration is used as
        the tolerance around the Scan range.
    scans_metadata_df : pandas.DataFrame
        Rows of the Scan table for the partition, with ``startTime`` and
        ``endTime`` columns in ASDM time units.

    Returns
    -------
    bool
        True when there are no Scan bounds or when every center lies within
        the Scan range plus the tolerance, False otherwise.
    """
    if scans_metadata_df.empty or time_centers.size == 0:
        return True
    scan_starts = convert_time_asdm_to_unix(scans_metadata_df["startTime"].to_numpy())
    scan_ends = convert_time_asdm_to_unix(scans_metadata_df["endTime"].to_numpy())
    margin = max(1.0, float(np.max(durations)) if durations.size else 1.0)
    return bool(
        np.all(time_centers >= scan_starts.min() - margin)
        and np.all(time_centers <= scan_ends.max() + margin)
    )


def _load_valid_metadata_times(
    asdm: pyasdm.ASDM,
    partition_descr: dict[str, np.ndarray],
    scans_metadata_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict] | None:
    """Load metadata times, or None if they are not usable.

    Times are rejected when they are not monotonic or when they fall outside
    the Scan start/end range, which catches zero/placeholder Main times.

    Parameters
    ----------
    asdm : pyasdm.ASDM
        ASDM object containing the Main table.
    partition_descr : dict[str, np.ndarray]
        Partition metadata used to select Main rows.
    scans_metadata_df : pandas.DataFrame
        Rows of the Scan table for the partition.

    Returns
    -------
    tuple or None
        The five time values returned by the metadata loader, or None when
        the metadata times are not usable.
    """
    metadata_times = load_times_from_partition_metadata(asdm, partition_descr)
    time_diffs = np.diff(metadata_times[0])
    is_ordered = np.all(time_diffs > 0) or np.all(time_diffs < 0)
    in_scan_range = _times_within_scan_range(
        metadata_times[0], metadata_times[1], scans_metadata_df
    )

    if is_ordered and in_scan_range:
        return metadata_times
    if not is_ordered:
        # The Main table can have overlapping periods.
        xradio_logger().warning(
            "Metadata times are not monotonic; reading times from the BDFs"
        )
    elif not in_scan_range:
        xradio_logger().warning(
            "Metadata times fall outside the Scan time range; "
            "reading times from the BDFs"
        )
    return None


def _load_partition_times(
    asdm: pyasdm.ASDM,
    partition_descr: dict[str, np.ndarray],
    scans_metadata_df: pd.DataFrame,
    time_source: str,
    is_radiometer: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Load partition times from metadata, falling back to the BDFs when needed.

    With ``time_source="metadata"`` this loads the times from the ASDM metadata
    whenever possible, which avoids opening the BDFs for a quick open. WVR /
    radiometer partitions are the exception: their Main metadata does not
    reliably match the BDF time count, so they always use the BDF path.
    Non-monotonic metadata times, and times outside the Scan start/end range
    (some ASDMs have zero/placeholder Main times), also fall back to the BDF
    path.

    Parameters
    ----------
    asdm : pyasdm.ASDM
        ASDM object containing the Main table.
    partition_descr : dict[str, np.ndarray]
        Partition metadata used to select Main rows and BDFs.
    scans_metadata_df : pandas.DataFrame
        Rows of the Scan table for the partition's scans, used by the BDF
        fallback.
    time_source : str
        ``"bdf"`` to read the BDF subset headers, or ``"metadata"`` to
        reconstruct nominal times from the Main table when possible.
    is_radiometer : bool
        Whether the partition comes from a radiometer/WVR processor. Such
        partitions always use the BDF path.

    Returns
    -------
    tuple
        Five values, in order:

        - ``time_centers``: integration midpoints, in Unix seconds.
        - ``durations``: integration durations, in seconds.
        - ``actual_times``: actual time centroids, in Unix seconds.
        - ``actual_durations``: actual durations, in seconds.
        - ``time_indices_by_bdf``: mapping with ``bdf_names`` and the
          corresponding ``bdf_start`` time offsets.
    """
    times = None
    if time_source == "metadata":
        if not is_radiometer:
            times = _load_valid_metadata_times(asdm, partition_descr, scans_metadata_df)
        else:
            xradio_logger().info(
                "time_source='metadata' does not apply to radiometer partitions; "
                "reading times from the BDFs"
            )

    if times is None:
        times = load_times_from_partition_bdfs(
            partition_descr["BDFPath"], scans_metadata_df
        )
    return times


def create_coordinates(
    asdm: pyasdm.ASDM,
    partition_descr: dict[str, np.ndarray],
    is_spectrum_xds: bool = False,
    time_source: str = "bdf",
    is_radiometer: bool = False,
) -> tuple[dict, dict, int, int, int, dict, dict]:
    """
    Create partition coordinates, coordinate attributes, and time variables.

    Coordinate values are derived from the ASDM metadata and BDF time data.
    Spectrum data uses antenna coordinates; other data uses baseline
    coordinates and also includes a UVW-label coordinate.

    Parameters
    ----------
    asdm : pyasdm.ASDM
        ASDM object containing the observation metadata.
    partition_descr : dict[str, np.ndarray]
        Partition metadata used to select ASDM rows and BDFs. Includes keys
        such as ``scanNumber``, ``BDFPath``, ``configDescriptionId``,
        ``fieldId``, and ``dataDescriptionId``.
    is_spectrum_xds : bool, default False
        If true, create antenna coordinates for spectrum data. Otherwise,
        create baseline and UVW-label coordinates.
    time_source : str, default "bdf"
        Where the time coordinate comes from. ``"bdf"`` reads the BDF subset
        headers. ``"metadata"`` reconstructs nominal times from the ASDM
        metadata whenever possible, as a quick-open alternative that does not
        read time data through the BDFs; WVR/radiometer partitions and
        non-monotonic metadata fall back to the BDFs.
    is_radiometer : bool, default False
        Whether the partition comes from a radiometer/WVR processor. Such
        partitions always read their times from the BDFs.

    Returns
    -------
    tuple
        Seven values, in order:

        - ``coords``: coordinate definitions for time, scan name,
          antenna or baseline, polarization, frequency, field name, and
          (for non-spectrum data) UVW labels.
        - ``attrs``: coordinate attributes, including units and reference
          frames where applicable.
        - ``num_antenna``: antenna count for the partition.
        - ``spw_id``: ASDM spectral-window ID.
        - ``bdf_spw_id``: corresponding spectral-window index within the BDFs.
        - ``time_vars``: definitions for ``EFFECTIVE_INTEGRATION_TIME`` and
          ``TIME_CENTROID``.
        - ``time_indices_by_bdf``: mapping of BDFs to their time-index ranges.

    Notes
    -----
    With ``time_source="metadata"`` the time coordinate is reconstructed from
    the ASDM metadata whenever possible, as a quick-open alternative that does
    not read time data through the BDFs. WVR/radiometer partitions and
    non-monotonic metadata times fall back to the BDFs. The default
    ``time_source="bdf"`` reads the BDF subset headers. ASDM metadata tables
    also provide scan, antenna/baseline, polarization, frequency, and field
    information.
    """

    # Closest to time is the Scan/startTime,endTime,etc. but time values will probably will be
    # read from the subscans BDFs?
    # This is for now very incomplete. Subscan/startTime,numIntegrations,etc.
    sdm_scan_attrs = ["execBlockId", "scanNumber", "startTime", "endTime", "numSubscan"]
    scan_df = exp_asdm_table_to_df(asdm, "Scan", sdm_scan_attrs)
    scans_metadata_df = scan_df.loc[
        scan_df["scanNumber"].isin(partition_descr["scanNumber"])
    ]

    time_centers, durations, actual_times, actual_durations, time_indices_by_bdf = (
        _load_partition_times(
            asdm,
            partition_descr,
            scans_metadata_df,
            time_source,
            is_radiometer,
        )
    )

    coords = {}
    attrs = {}

    coords["time"] = (["time"], time_centers)
    attrs["time"] = make_time_measure_attrs("s", "tai", time_format="unix")

    # durations is not always unique in ASDM partitions / check_if_consistent would fail
    integration_time = durations[0]
    attrs["time"].update({"integration_time": make_quantity(integration_time, "s")})

    coords["scan_name"], attrs["scan_name"] = _create_scan_name_coord_attrs(
        time_centers, scans_metadata_df, partition_descr
    )

    antenna_or_baseline_coords, num_antenna, len_antenna_or_baseline_coords = (
        _create_antenna_or_baseline_coords(asdm, partition_descr, is_spectrum_xds)
    )
    coords.update(antenna_or_baseline_coords)

    coords["polarization"], spw_id, data_description_df = _create_polarizations_coord(
        asdm, partition_descr
    )

    coords["frequency"], attrs["frequency"], spw_df = _create_frequency_coord_attrs(
        asdm, spw_id
    )

    coords["field_name"] = _create_field_name_coord(asdm, time_centers, partition_descr)

    is_baseline_coord = "baseline_id" in coords
    time_vars = _create_time_vars(
        actual_durations,
        actual_times,
        is_baseline_coord,
        len_antenna_or_baseline_coords,
    )

    if not is_spectrum_xds:
        coords["uvw_label"] = np.array(["u", "v", "w"])

    bdf_spw_id = _find_bdf_spw_id(
        asdm, spw_id, data_description_df, spw_df, partition_descr
    )

    # TODO: this needs clean-up!
    return (
        coords,
        attrs,
        num_antenna,
        spw_id,
        bdf_spw_id,
        time_vars,
        time_indices_by_bdf,
    )


def _assign_coords_and_attributes(
    xds: xr.Dataset, coords: dict, coord_attrs: dict
) -> xr.Dataset:
    """helper to assign coords and also set the attributes of those coords"""
    xds = xds.assign_coords(coords)
    for coord_name in coords:
        if coord_name in coord_attrs:
            xds.coords[coord_name].attrs = coord_attrs[coord_name]

    return xds


def _create_scan_name_coord_attrs(
    time_centers: np.ndarray, scans_metadata_df: pd.DataFrame, partition_descr: dict
) -> tuple[tuple, dict]:
    scan_numbers = scans_metadata_df["scanNumber"].to_numpy(dtype="str")
    # TODO: proper mapping begin/end scans, subscans -> BDFs
    if len(scan_numbers) != len(time_centers):
        scan_numbers = np.resize(scan_numbers, len(time_centers))
    coord_scan_name = (["time"], scan_numbers)
    attrs_scan_name = {"scan_intents": [str(partition_descr["scanIntent"])]}

    return coord_scan_name, attrs_scan_name


def _create_antenna_or_baseline_coords(
    asdm: pyasdm.ASDM,
    partition_descr: dict[str, np.ndarray],
    is_spectrum_xds: bool,
) -> tuple[dict, int, int]:
    if is_spectrum_xds:
        return _create_antenna_coords(asdm, partition_descr)
    else:
        return _create_baseline_coords(asdm, partition_descr)


def _create_antenna_coords(
    asdm: pyasdm.ASDM,
    partition_descr: dict[str, np.ndarray],
) -> tuple[dict, int, int]:
    sdm_main_attrs = ["time", "configDescriptionId", "fieldId", "numAntenna"]
    main_df = exp_asdm_table_to_df(asdm, "Main", sdm_main_attrs)
    configurations_in_main = main_df.loc[
        main_df["configDescriptionId"].isin(partition_descr["configDescriptionId"])
        & main_df["fieldId"].isin(partition_descr["fieldId"])
    ]
    config_description_id = check_if_consistent(
        configurations_in_main["configDescriptionId"], "Main/configDescriptionId"
    )

    sdm_config_description_attrs = [
        "configDescriptionId",
        "numAntenna",
        "correlationMode",
    ]
    config_description_df = exp_asdm_table_to_df(
        asdm, "ConfigDescription", sdm_config_description_attrs
    )
    config = config_description_df.loc[
        config_description_df["configDescriptionId"] == config_description_id
    ]
    num_antenna = config["numAntenna"].item()
    # TODO: use/constrain by num_antenna

    sdm_antenna_attrs = [
        "name",
    ]
    antenna_df = exp_asdm_table_to_df(asdm, "Antenna", sdm_antenna_attrs)
    antenna_name = antenna_df["name"].to_numpy(dtype="str")
    coords_antennas = {}
    coords_antennas["antenna_name"] = antenna_name
    len_antenna_coords = len(antenna_name)

    return coords_antennas, num_antenna, len_antenna_coords


def _create_baseline_coords(
    asdm: pyasdm.ASDM,
    partition_descr: dict[str, np.ndarray],
) -> tuple[dict, int, int]:
    coords_baselines = {}
    sdm_main_attrs = ["time", "configDescriptionId", "fieldId", "numAntenna"]
    main_df = exp_asdm_table_to_df(asdm, "Main", sdm_main_attrs)
    configurations_in_main = main_df.loc[
        main_df["configDescriptionId"].isin(partition_descr["configDescriptionId"])
        & main_df["fieldId"].isin(partition_descr["fieldId"])
    ]
    config_description_id = check_if_consistent(
        configurations_in_main["configDescriptionId"], "Main/configDescriptionId"
    )

    # Distinguish AUTO_ONLY vs. CROSS_AND_AUTO
    sdm_config_description_attrs = [
        "configDescriptionId",
        "numAntenna",
        "correlationMode",
    ]
    config_description_df = exp_asdm_table_to_df(
        asdm, "ConfigDescription", sdm_config_description_attrs
    )
    config = config_description_df.loc[
        config_description_df["configDescriptionId"] == config_description_id
    ]
    num_antenna = config["numAntenna"].item()
    correlation_mode = config["correlationMode"].item()
    if correlation_mode == pyasdm.enumerations.CorrelationMode.AUTO_ONLY:
        auto_corr_indices = np.arange(num_antenna)
        baseline_antenna1_id = baseline_antenna2_id = auto_corr_indices
    elif correlation_mode == pyasdm.enumerations.CorrelationMode.CROSS_AND_AUTO:
        baseline_antenna1_id, baseline_antenna2_id = (
            _generate_baseline_antennax_id_as_in_bdf(num_antenna)
        )
    else:
        raise RuntimeError(
            "Only AUTO_ONLY and CROSS_AND_AUTO correlation modes supported in ALMA. Found {correlation_mode=}"
        )

    sdm_antenna_attrs = [
        "name",
    ]
    antenna_df = exp_asdm_table_to_df(asdm, "Antenna", sdm_antenna_attrs)
    antenna_name = antenna_df["name"].to_numpy(dtype="str")
    coords_baselines["baseline_antenna1_name"] = (
        ["baseline_id"],
        list([antenna_name[idx] for idx in baseline_antenna1_id]),
    )
    coords_baselines["baseline_antenna2_name"] = (
        ["baseline_id"],
        list([antenna_name[idx] for idx in baseline_antenna2_id]),
    )
    coords_baselines["baseline_id"] = np.arange(len(baseline_antenna1_id))
    len_baseline_coords = len(baseline_antenna1_id)

    return coords_baselines, num_antenna, len_baseline_coords


def _create_polarizations_coord(
    asdm: pyasdm.ASDM, partition_descr: dict[str, np.ndarray]
) -> tuple[dict, int, pd.DataFrame]:
    # From dataDescriptionId get SPW and polarization IDs
    dd_id = partition_descr["dataDescriptionId"][0]
    sdm_dd_attrs = ["dataDescriptionId", "spectralWindowId", "polOrHoloId"]
    data_description_df = exp_asdm_table_to_df(asdm, "DataDescription", sdm_dd_attrs)
    data_description = data_description_df.loc[
        data_description_df["dataDescriptionId"] == dd_id
    ]
    spw_id = data_description["spectralWindowId"].item()
    pol_setup_id = data_description["polOrHoloId"].item()

    # polarization coord
    sdm_polarization_attrs = ["polarizationId", "numCorr", "corrType"]
    polarization_df = exp_asdm_table_to_df(asdm, "Polarization", sdm_polarization_attrs)
    polarization_metadata = polarization_df.loc[
        polarization_df["polarizationId"] == pol_setup_id
    ]
    num_corr = polarization_metadata["numCorr"].item()
    polarization_setup = polarization_metadata["corrType"].item()[:num_corr]

    return polarization_setup, spw_id, data_description_df


def _create_time_vars(
    actual_durations: np.ndarray,
    actual_times: np.ndarray,
    is_baseline_coord: bool,
    len_baseline_or_antenna: int,
) -> dict:
    # TODO This redim should be done inside ._bdf/load_time
    # We need (time, baseline_id) dims but times and durations form ASDM/BDFs are independent of baseline
    redim_actual_durations = np.broadcast_to(
        actual_durations[:, np.newaxis],
        (len(actual_durations), len_baseline_or_antenna),
    )
    redim_actual_times = np.broadcast_to(
        actual_times[:, np.newaxis], (len(actual_times), len_baseline_or_antenna)
    )
    antenna_name_or_baseline_id = "baseline_id" if is_baseline_coord else "antenna_name"
    time_vars = {
        "EFFECTIVE_INTEGRATION_TIME": (
            ["time", antenna_name_or_baseline_id],
            redim_actual_durations,
            make_quantity_attrs("s"),
        ),
        "TIME_CENTROID": (
            ["time", antenna_name_or_baseline_id],
            redim_actual_times,
            make_time_measure_attrs("s", "tai", time_format="unix"),
        ),
    }

    return time_vars


def _create_frequency_coord_attrs(
    asdm: pyasdm.ASDM, spw_id: int
) -> tuple[tuple, dict, pd.DataFrame]:
    # frequency coord
    sdm_spw_attrs = [
        "spectralWindowId",
        "numChan",
        "refFreq",
    ]
    # These are optional attrs of the ASDM table, better dealt with via util functions that
    # check for their presence and alternatives: "chanFreqStart", "chanFreqStep", "chanFreqArray",
    # "chanWidthArray", "effectiveBwArray", "measFreqRef".
    spw_df = exp_asdm_table_to_df(asdm, "SpectralWindow", sdm_spw_attrs)
    spectral_window = spw_df.loc[spw_df["spectralWindowId"] == spw_id]
    spw_name = get_spw_name(asdm, spw_id)
    num_chan = spectral_window["numChan"].item()
    frequency_centers = get_spw_frequency_centers(asdm, spw_id, num_chan)

    frequency_coord = (["frequency"], [freq for freq in frequency_centers])
    frequency_attrs = make_spectral_coord_measure_attrs("Hz", observer="TOPO")
    # Other keys of the frequency coord
    frequency_additional_attrs = {
        "frame": get_reference_frame(asdm, spw_id),
        "spectral_window_name": ensure_spw_name_conforms(spw_name, spw_id),
        "spectral_window_intents": ["UNSPECIFIED"],
        "reference_frequency": make_spectral_coord_reference_dict(
            spectral_window["refFreq"].item(), "Hz", "TOPO"
        ),
        "channel_width": make_quantity(get_chan_width(asdm, spw_id), "Hz"),
    }
    frequency_attrs.update(frequency_additional_attrs)

    return frequency_coord, frequency_attrs, spw_df


def _create_field_name_coord(
    asdm: pyasdm.ASDM, time_centers: np.ndarray, partition_descr: dict
) -> tuple:
    # TODO: this should be shared/taken from create_field_and_source
    # That will be done in follow-up tickets together with multi-field support.
    sdm_field_attrs = ["fieldId", "fieldName"]
    field_df = exp_asdm_table_to_df(asdm, "Field", sdm_field_attrs)

    selected_fields = field_df.loc[field_df["fieldId"].isin(partition_descr["fieldId"])]
    fields = (
        selected_fields["fieldName"].astype("str").str.strip()
        + "_"
        + selected_fields["fieldId"].astype("str")
    ).to_numpy(dtype="str")

    field_name_coord = (["time"], np.resize(fields, len(time_centers)))
    return field_name_coord


def _find_bdf_spw_id(
    asdm: pyasdm.ASDM,
    spw_id: int,
    data_description_df: pd.DataFrame,
    spw_df: pd.DataFrame,
    partition_descr: dict[str, np.ndarray],
) -> int:
    sdm_config_description_attrs = [
        "configDescriptionId",
        "dataDescriptionId",
    ]
    config_description_df = exp_asdm_table_to_df(
        asdm, "ConfigDescription", sdm_config_description_attrs
    )
    bdf_spw_id = _translate_asdm_tables_spw_id_to_bdf_spw_id(
        spw_id,
        data_description_df,
        spw_df,
        partition_descr["configDescriptionId"],
        config_description_df,
    )
    return bdf_spw_id


def _create_uvw_data_var(
    correlated_xds_sizes: dict,
    time: xr.DataArray,
    baseline_antenna1_name: xr.DataArray,
    baseline_antenna2_name: xr.DataArray,
    antenna_position: xr.DataArray,
    field_phase_center_direction: xr.DataArray,
) -> dict:
    dims_uvw = ["time", "baseline_id", "uvw_label"]
    shape_uvw = (
        correlated_xds_sizes["time"],
        correlated_xds_sizes["baseline_id"],
        correlated_xds_sizes["uvw_label"],
    )
    uvw = (
        dims_uvw,
        xr.core.indexing.LazilyIndexedArray(
            asdm_backend_arrays.UVWArray(
                shape_uvw,
                time,
                baseline_antenna1_name,
                baseline_antenna2_name,
                antenna_position,
                field_phase_center_direction,
            )
        ),
        {"type": "uvw", "frame": "icrs", "units": "m"},
    )

    return {"UVW": uvw}


def _translate_asdm_tables_spw_id_to_bdf_spw_id(
    spw_id: int,
    data_description_df: pd.DataFrame,
    spw_df: pd.DataFrame,
    # asdm: pyasdm.ASDM,
    config_description_id: int,
    config_description_df: pd.DataFrame,
) -> int:
    """Translate an ASDM spectral-window ID to the matching BDF spectral-window ID.

    Parameters
    ----------
    spw_id : int
        Spectral-window ID in the ASDM table space.
    data_description_df : pandas.DataFrame
        Data-description table for the ASDM partition.
    spw_df : pandas.DataFrame
        Spectral-window table for the ASDM partition.
    config_description_id : int
        Configuration-description ID associated with the current partition.
    config_description_df : pandas.DataFrame
        Configuration-description table for the ASDM partition.

    Returns
    -------
    int
        The spectral-window ID used in the BDF representation for the given ASDM
        spectral window.
    """
    this_config_df = config_description_df.loc[
        config_description_df["configDescriptionId"].isin(config_description_id)
    ]
    data_description_ids = this_config_df["dataDescriptionId"].item()

    this_data_description_df = data_description_df.loc[
        data_description_df["dataDescriptionId"].isin(data_description_ids)
    ]
    spw_ids_in_data_descriptions = this_data_description_df[
        "spectralWindowId"
    ].to_numpy()

    bdf_spw_id = int(np.argmax(spw_ids_in_data_descriptions == spw_id))
    return bdf_spw_id


def _generate_baseline_antennax_id_as_in_bdf(
    num_antenna,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate antenna IDs for baselines following ASDM BDF ordering.

    This function generates pairs of antenna IDs that match the baseline ordering used in
    ALMA Science Data Model (ASDM) Binary Data Format (BDF) files. It creates pairs for all
    possible baseline combinations, including autocorrelations.

    The baseline ordering follows a lower triangular matrix pattern in row-major order,
    which effectively emulates the upper triangular matrix in column-major order used in BDFs.
    Autocorrelation pairs (antenna paired with itself) are appended at the end.

    Parameters
    ----------
    num_antenna : int
        Number of antennas in the array

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Two 1D arrays containing the antenna IDs for each baseline:
        - First array contains the first antenna IDs of each baseline
        - Second array contains the second antenna IDs of each baseline
        The length of each array is num_baselines = (num_antenna * (num_antenna - 1))/2 + num_antenna,
        where the last term accounts for autocorrelations

    Notes
    -----
    The baseline pairs are ordered as follows:
    1. Cross-correlations in lower triangular order: (1,0), (2,0), (2,1), (3,0), ...
    2. Autocorrelations: (0,0), (1,1), (2,2), ...
    """

    antenna_ids = np.arange(num_antenna)

    antenna1_id_in_baselines, antenna2_id_in_baselines = np.meshgrid(
        antenna_ids, antenna_ids
    )

    # Trying lower matrix + row-major indexing to emulate the BDF upper matrix + column-major
    upper_matrix_indices = np.tril_indices(num_antenna, k=-1)
    antenna2_id_in_baselines = antenna2_id_in_baselines[upper_matrix_indices]
    antenna1_id_in_baselines = antenna1_id_in_baselines[upper_matrix_indices]

    auto_corr_indices = np.arange(num_antenna)
    baseline_antenna1_id = np.append(antenna1_id_in_baselines, auto_corr_indices)
    baseline_antenna2_id = np.append(antenna2_id_in_baselines, auto_corr_indices)

    return baseline_antenna1_id, baseline_antenna2_id


def _generate_baseline_antennax_id_as_in_msv2(
    num_antenna,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate antenna ID pairs for all baselines in a measurement set.

    This function creates pairs of antenna IDs that form baselines in a radio
    interferometer array, including both auto-correlations and cross-correlations,
    following the MS v2 convention.

    Parameters
    ----------
    num_antenna : int
        Total number of antennas in the array.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        A tuple containing two arrays:
        - baseline_antenna1_id: Array of first antenna IDs for each baseline
        - baseline_antenna2_id: Array of second antenna IDs for each baseline
        Both arrays have the same length and correspond to baseline pairs.

    Notes
    -----
    The function uses combinations_with_replacement to generate all possible antenna
    pairs, including auto-correlations (when both antennas are the same).
    The order follows the MS v2 convention for baseline organization.

    Examples
    --------
    >>> _generate_baseline_antennax_id_as_in_msv2(3)
    (array([0, 0, 0, 1, 1, 2]), array([0, 1, 2, 1, 2, 2]))
    """

    # num_baselines = num_antenna * (num_antenna - 1) / 2
    # This might turn out too simplistic. We'll have to check how the baselines (auto-corrs and
    # cross-corrs) are read from the BDFs, and other factors.
    baseline_antenna1_id, baseline_antenna2_id = zip(
        *itertools.combinations_with_replacement(np.arange(num_antenna), 2),
        strict=False,
    )

    return baseline_antenna1_id, baseline_antenna2_id
