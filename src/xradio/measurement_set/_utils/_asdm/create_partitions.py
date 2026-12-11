import itertools
import time

import numpy as np
import pandas as pd
import pyasdm

from xradio._utils.logging import xradio_logger
from xradio.measurement_set._utils._asdm._utils.correlation_mode import (
    effective_correlation_mode,
    validate_correlation_mode,
)
from xradio.measurement_set._utils._asdm._utils.metadata_tables import (
    exp_asdm_table_to_df,
)
from xradio.measurement_set._utils._asdm._utils.time import convert_time_asdm_to_unix


def create_partitions(
    sdm: pyasdm.ASDM,
    partition_scheme: list[str],
    include_processor_types: list[str] = None,
    include_spectral_resolution_types: list[str] = None,
    include_correlation_mode: str = "cross_and_auto",
) -> list[dict]:
    """
    TODO

    Parameters
    ----------
    sdm:
        Input ASDM object
    partition_scheme:
        List of axes to partition the data on. Default is ["fieldId"].
        The following partition axes are always used, in addition to the ones
        given: ["execBlockId", "dataDescriptionId", "scanIntent"]
        The optional axes are: ["fieldId", "scanNumber", "subscanNumber", "antennaId"]
    include_processor_types:
        when opening the ASDM, produce MSv4s only for partitions with these processor types.
        Possible values are "CORRELATOR", "SPECTROMETER", "RADIOMETER".
        Default is None, which is interpreted as include all possible types.
    include_correlation_mode:
        Correlation products to expose: "cross_and_auto" (default) or
        "auto_only". This is the equivalent of importasdm's ``ocorr_mode``.
        Configurations that contain no data for the selection are dropped.

    """

    def time_asdm_to_pd(times):
        # Beware: ArrayTime uses TAI, not UTC scale -> look for UTCTime class
        # This should be fine, as the first leap second was in 1972.30.06?
        #
        # Note that also these functions produce tai-referenced values:
        # time_values = [((asdm_interval.toFITS()) for asdm_interval in main_df["time"].values]

        time_unix = convert_time_asdm_to_unix(times)
        return pd.to_datetime(time_unix, unit="s")

    start = time.perf_counter()
    include_correlation_mode = validate_correlation_mode(include_correlation_mode)

    sdm_main_attrs = [
        "time",  # here for now to keep an eye on it
        "fieldId",
        "configDescriptionId",
        "scanNumber",
        "subscanNumber",
        "stateId",
        "dataUID",  # Here to see it, not partition idx
        # BDFPath will trigger a call to MainRow.getBDFPath, which uses getContainer().getDirectory()
        "BDFPath",  # Here to see it (and for time/data loading later), not partition idx
        "execBlockId",  # Here to see it, not partition idx
    ]
    main_df = exp_asdm_table_to_df(sdm, "Main", sdm_main_attrs)
    # It is a key, but in principle not a partition axis. Adding time for convenience.
    main_df["time"] = time_asdm_to_pd(main_df["time"].values)

    # assume one stateId / regardless of antenna
    do_single_state_id = True
    if do_single_state_id:
        main_df["stateId"] = main_df["stateId"].apply(lambda val: val[0])

    do_prints = True
    if do_prints:
        with pd.option_context("display.max_rows", 400):
            xradio_logger().debug(f"* {main_df=}")

    sdm_config_description_attrs = [
        "configDescriptionId",
        "dataDescriptionId",
        "correlationMode",
    ]  # , "processorId"]
    if include_processor_types:
        sdm_config_description_attrs.append("processorType")
    # include this always in the resulting partition (for pointing for example)
    sdm_config_description_attrs.append("spectralType")

    config_description_df = exp_asdm_table_to_df(
        sdm, "ConfigDescription", sdm_config_description_attrs
    )

    if include_processor_types:
        config_description_before_df = config_description_df
        config_description_df = config_description_df.loc[
            config_description_df["processorType"].isin(include_processor_types)
        ]
        xradio_logger().info(
            f"Keeping only partitions for requested processor types. From the ConfigDescription "
            f"table, with {config_description_before_df.shape[0]} rows, "
            f"{config_description_df.shape[0]} rows are kept for processor types "
            f"{include_processor_types}"
        )
        if config_description_df.empty:
            raise RuntimeError("No partitions left after filtering processor types")

    if include_spectral_resolution_types:
        config_description_before_df = config_description_df
        config_description_df = config_description_df.loc[
            config_description_df["spectralType"].isin(
                include_spectral_resolution_types
            )
        ]
        xradio_logger().info(
            f"Keeping only partitions for requested spectral resolution types. From the "
            f"ConfigDescription table, with {config_description_before_df.shape[0]} rows, "
            f"{config_description_df.shape[0]} rows are kept for spectral resolution types "
            f"{include_spectral_resolution_types}"
        )
        if config_description_df.empty:
            raise RuntimeError(
                "No partitions left after filtering spectral resolution types"
            )

    if include_correlation_mode != "cross_and_auto":
        config_description_before_df = config_description_df
        keep = config_description_df["correlationMode"].apply(
            lambda mode: (
                effective_correlation_mode(mode, include_correlation_mode) is not None
            )
        )
        config_description_df = config_description_df.loc[keep]
        xradio_logger().info(
            f"Keeping only partitions with data for correlation mode selection "
            f"{include_correlation_mode!r}. From the ConfigDescription table, with "
            f"{config_description_before_df.shape[0]} rows, "
            f"{config_description_df.shape[0]} rows are kept"
        )
        if config_description_df.empty:
            raise RuntimeError(
                f"No partitions left after filtering correlation mode {include_correlation_mode!r}"
            )

    # Not part of the partition description: open_partition reads it from the
    # ConfigDescription table when it needs it.
    config_description_df = config_description_df.drop(columns=["correlationMode"])

    # Explode the list in ConfigDescription/dataDescriptionId
    config_description_df = config_description_df.explode(
        "dataDescriptionId", ignore_index=True
    )
    # the explode changes the type of dataDescriptionId to object (of np.int64 items...)
    config_description_df["dataDescriptionId"] = config_description_df[
        "dataDescriptionId"
    ].astype(int)
    if do_prints:
        xradio_logger().debug(f"* {config_description_df=}")

    sdm_dd_attrs = ["dataDescriptionId", "spectralWindowId", "polOrHoloId"]
    data_description_df = exp_asdm_table_to_df(sdm, "DataDescription", sdm_dd_attrs)
    if do_prints:
        xradio_logger().debug(f"* {data_description_df=}")

    sdm_field_attrs = ["fieldId"]
    field_df = exp_asdm_table_to_df(sdm, "Field", sdm_field_attrs)
    if do_prints:
        xradio_logger().debug(f"* {field_df=}")

    sdm_scan_attrs = ["execBlockId", "scanNumber", "scanIntent"]
    scan_df = exp_asdm_table_to_df(sdm, "Scan", sdm_scan_attrs)
    if do_prints:
        xradio_logger().debug(f"* {scan_df=}")

    # replace scan_intents (list of str) by an id
    unique_scan_intents, unique_intents_inverse = np.unique(
        scan_df["scanIntent"], return_inverse=True
    )
    scan_df["scanIntent"] = unique_intents_inverse

    # Starting with Main+ConfigDescription will usually prune possibilities
    # down to the rows actually in Main (for example there are few rows/scans
    # left in main but the DataDescription and ConfigDescription still have
    # lots of SPWs/Pol-Setups.
    partitioning_df = pd.merge(main_df, config_description_df, on="configDescriptionId")
    if do_prints:
        xradio_logger().debug(
            f" * Initial merge, Main+ConfigurationDescription: {partitioning_df=}"
        )
    partitioning_df = pd.merge(
        partitioning_df, data_description_df, on="dataDescriptionId"
    )
    if do_prints:
        xradio_logger().debug(f" * After DataDescription merge: {partitioning_df=}")

    # Starting from DataDescription+ConfigDescription, then main
    # partitioning_df = pd.merge(
    #     config_description_df, data_description_df, on="dataDescriptionId"
    # )
    # partitioning_df = pd.merge(main_df, partitioning_df, on="configDescriptionId")

    partitioning_df = pd.merge(partitioning_df, field_df, on="fieldId")
    if do_prints:
        xradio_logger().debug(f" * AFTER Field merge: {partitioning_df=}")
    partitioning_df = pd.merge(
        partitioning_df, scan_df, on=["scanNumber", "execBlockId"], suffixes=("", "_y")
    )
    if do_prints:
        with pd.option_context("display.max_rows", 400):
            xradio_logger().debug(f" * AFter Scan (all) merges: {partitioning_df=}")

    potential_partitions = len(partitioning_df)
    xradio_logger().debug(f" * {partitioning_df.columns=}")
    scheme_cols = ["execBlockId", "dataDescriptionId", "scanIntent"] + partition_scheme

    # possible check: would a full drop_duplicates() drop anything? It shouldn't
    # partition_df = partitioning_df.drop_duplicates()
    # print(f" *** {len(partition_df)=} after full drop duplicates!!! / of {potential_partitions}")

    partition_df = partitioning_df.drop_duplicates(subset=scheme_cols).reset_index(
        drop=True
    )
    xradio_logger().debug(f" * After drop_duplicates with subset: {partition_df=}")
    partition_df = partition_df.drop(
        columns=set(partition_df.columns.to_list()) - set(scheme_cols)
    )

    with pd.option_context("display.max_rows", 150):  # , 'display.max_columns', None):
        xradio_logger().debug(f" * FINAL: {partition_df=}")
    xradio_logger().debug(
        f" => {len(partition_df)} out of {potential_partitions} potential partitions are found in dataset"
    )

    show_example_partition(partition_df, partitioning_df, scheme_cols)

    partitions = finalize_partitions_groupby(
        partitioning_df, partition_df.columns.to_list(), unique_scan_intents
    )
    end = time.perf_counter()
    elapsed = end - start
    xradio_logger().info(f" Time taken in create_partitions(): {elapsed:.6f} seconds")

    return partitions


def show_example_partition(
    partition_df: pd.DataFrame, partitioning_df: pd.DataFrame, scheme_cols: list[str]
) -> None:
    if partitioning_df.empty:
        return

    example_idx = min(90, partition_df.shape[0] - min(2, partition_df.shape[0]))
    selector_part = partition_df.iloc[example_idx]
    query = ""
    for col in scheme_cols:
        col_value = selector_part[col]
        preffix_addition = " & " if query else ""
        query += preffix_addition + f"{col} == {col_value}"

    all_cols_example_idx = partitioning_df.query(query)
    xradio_logger().debug(
        f" Example {example_idx}-th partition (only explicit cols): {partition_df.iloc[example_idx]=},\n"
        f" All cols from partitioning_df: {all_cols_example_idx=}"
    )


def finalize_partitions_groupby(
    partitioning_df: pd.DataFrame,
    # partition_df: pd.DataFrame,
    partition_columns: list[str],
    unique_scan_intents: np.ndarray,
) -> list[dict]:
    """
    Produces a list of partitions, with every partition defined as a dict.
    One entry for every potentially partitioning ID/number/etc. column, with
    values set to an array including all the IDs/numbers/etc. of that column
    in the partition.

    partitioning_df: frame with all partitioning columns
    partition_df: frame with only the 'partition_scheme' columns left, where
       every row defines one partition base on those columns.
    """

    def replace_back_intent_strings(
        partitions_list: list, unique_scan_intents: np.ndarray
    ) -> list:
        """
        Replace back indices of scan intent strings with their original list of intent strings

        Indices in the unique_scan_intents array of intent strings are sed before this point for the
        sake of unique, sorting, etc. functions which do not accept lists of strings.
        """
        for part in partitions_list:
            intent_strings = unique_scan_intents[part["scanIntent"]]
            if isinstance(intent_strings, list) and isinstance(intent_strings[0], str):
                part["scanIntent"] = intent_strings
            else:
                part["scanIntent"] = list(itertools.chain.from_iterable(intent_strings))

        return partitions_list

    def fix_types_for_anomalous_partitions(partitions_list: list) -> list:
        """
        Still trying to clarify these cases and how to best handle them.
        See for example 2015.1.00665.S/uid___A002_Xae4720_X57fe.
        """
        for idx, part in enumerate(partitions_list):
            if isinstance(part["scanIntent"], np.ndarray):
                pass
            elif isinstance(part["scanIntent"], dict):
                # Single df row group, from for example subscans/BDFs with no or 1 time
                partitions_list[idx] = {
                    key: np.array([next(iter(val.values()))])
                    for key, val in part.items()
                }
            else:
                raise RuntimeError("Unexpected. Partition produced: {part=}")

        return partitions_list

    def retype_lists_etc_to_ndarray(partitions_list: list[dict]) -> list[dict]:
        """
        Added for uid___A002_X997a62_X8c-short and the like
        This should go away.
        """
        xradio_logger().info(
            f"Note: tricky/possibly manipulated ASDM => applying lists->ndarray fix, {partitions_list=}"
        )

        new_list = []
        for partition_descr in partitions_list:
            new_dict = {}
            for key, val in partition_descr.items():
                if isinstance(val, list):
                    new_dict[key] = np.array(val)
                elif isinstance(val, np.ndarray):
                    new_dict[key] = val
                else:
                    new_dict[key] = np.array([val])

            new_list.append(new_dict)
        partitions_list = new_list

        # for val, key in partition_descr.items():
        #     if not isinstance(val, list):
        #         partition_descr[key] = val
        # partitions_list = partitions_list_d2
        # partitions_list_d2 = []
        # for partition_descr in partitions_list:
        #     if not isinstance(partition_descr["fieldId"], list):
        #         partition_d2 = {}
        #         for key, val in partition_descr.items():
        #             if isinstance(val, list):
        #                 partition_d2[key] = val
        #             else:
        #                 partition_d2[key] = [val]
        #         print(f" ===> {partition_d2=}")
        #         partition_descr = partition_d2
        #     partitions_list_d2.append(partition_descr)
        # partitions_list = partitions_list_d2

        xradio_logger().info(f" ===> After lists->ndarray fix, {partitions_list=}")
        return partitions_list

    partition_groups = partitioning_df.groupby(partition_columns)

    # if these two lens match, the partitions are a 1-row df => series
    print(f"{len(partition_groups)=}, while {partitioning_df.shape[0]=}")
    if len(partition_groups) == partitioning_df.shape[0]:
        # Special case when partitioning all rows (scanNumber and subscanNumber
        # included).
        # Would need to pass something like orient="records" to to_dict()
        # but the API is not the same between pd.DataFrame and pd.Series
        # So when we are left with a 1-row frame (which will be seen by
        # apply as a Series, use this DataFrame global to_dict:
        partitions_list = partitioning_df.to_dict(orient="records")

        partitions_list = retype_lists_etc_to_ndarray(partitions_list)

    else:
        # In time order: the time axis follows the order of the BDFs, and
        # pd.merge does not always keep the row order of Main
        partitions_list = [
            group.sort_values("time", kind="stable")
            .apply(lambda col: col.unique(), axis=0)
            .to_dict()
            for _name, group in partition_groups
        ]
        partitions_list = fix_types_for_anomalous_partitions(partitions_list)

    partitions_list = replace_back_intent_strings(partitions_list, unique_scan_intents)

    return partitions_list
