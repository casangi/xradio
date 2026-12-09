import shutil

import numpy as np
import pytest
import xarray as xr

from xradio.measurement_set.schema import PointingXds, SystemCalibrationXds, WeatherXds
from xradio.schema.check import check_dataset


@pytest.fixture(scope="session")
def ant_xds_station_name_ids():
    """Makes a ant_xds_station_name_ids as the one used in conversion (it still has antenna_id coord)"""
    attrs = {
        "type": "location",
        "units": ["m", "m", "m"],
        "frame": "ITRS",
        "coordinate_system": "geocentric",
        "origin_object_name": "earth",
    }
    nants = 5
    ant_ids_xds = xr.DataArray(
        np.broadcast_to([0.0, 0.0, 0.0], (nants, 3)),
        dims=["antenna_name", "cartesian_pos_label"],
        coords={
            "antenna_id": ("antenna_name", np.arange(0, nants)),
            "antenna_name": (
                "antenna_name",
                [f"test_ant{idx}" for idx in np.arange(0, nants)],
            ),
            "cartesian_pos_label": (
                "cartesian_pos_label",
                ["x", "y", "z"],
            ),
            "station_name": (
                "antenna_name",
                [f"test_station{idx}" for idx in np.arange(0, nants)],
            ),
        },
        attrs=attrs,
        name="ANTENNA_POSITION",
    )
    ant_ids_xds = ant_ids_xds.set_xindex("antenna_id")

    yield ant_ids_xds


def test_create_weather_xds_empty_ant_ids(ms_empty_required):
    from xradio.measurement_set._utils._msv2.msv4_sub_xdss import create_weather_xds

    with pytest.raises(AttributeError, match="has no attribute"):
        weather_xds = create_weather_xds(ms_empty_required.fname, xr.DataSet())
        assert weather_xds


def test_create_weather_xds_empty(ms_empty_complete, ant_xds_station_name_ids):
    from xradio.measurement_set._utils._msv2.msv4_sub_xdss import create_weather_xds

    weather_xds = create_weather_xds(ms_empty_complete.fname, ant_xds_station_name_ids)
    assert not weather_xds


def test_create_weather_xds_min(ms_minimal_required, ant_xds_station_name_ids):
    from xradio.measurement_set._utils._msv2.msv4_sub_xdss import create_weather_xds

    weather_xds = create_weather_xds(
        ms_minimal_required.fname, ant_xds_station_name_ids
    )
    check_dataset(weather_xds, WeatherXds)


def test_create_weather_xds_misbehaved(ms_minimal_misbehaved, ant_xds_station_name_ids):
    from xradio.measurement_set._utils._msv2.msv4_sub_xdss import create_weather_xds

    weather_xds = create_weather_xds(
        ms_minimal_misbehaved.fname, ant_xds_station_name_ids
    )
    check_dataset(weather_xds, WeatherXds)


def test_create_weather_xds_ms_without_opt_subtables(
    ms_minimal_without_opt, ant_xds_station_name_ids
):
    from xradio.measurement_set._utils._msv2.msv4_sub_xdss import create_weather_xds

    weather_xds = create_weather_xds(
        ms_minimal_without_opt.fname, ant_xds_station_name_ids
    )
    assert weather_xds is None


def test_finalize_station_position_asdm(ant_xds_station_name_ids):
    """With NS_WX_STATION_POSITION: at the time nearest 0 (not the first), with the
    antenna position attrs"""
    from xradio.measurement_set._utils._msv2.msv4_sub_xdss import (
        finalize_station_position,
    )

    position = np.arange(2 * 3 * 3, dtype=float).reshape(2, 3, 3)
    data_vars = {
        "STATION_POSITION": xr.Variable(
            ["station_name", "time_weather", "cartesian_pos_label"], position
        )
    }
    coords = {"time_weather": xr.Variable(["time_weather"], [-4.0, -1.0, 7.0])}
    station_position = finalize_station_position(
        data_vars, coords, ant_xds_station_name_ids, True
    )

    assert station_position.dims == ("station_name", "cartesian_pos_label")
    np.testing.assert_array_equal(station_position.values, position[:, 1])
    assert station_position.attrs == ant_xds_station_name_ids.attrs
    assert station_position.attrs is not ant_xds_station_name_ids.attrs


def test_finalize_station_position_from_antennas(ant_xds_station_name_ids):
    """Without NS_WX_STATION_POSITION: the antenna positions, without their coordinates"""
    from xradio.measurement_set._utils._msv2.msv4_sub_xdss import (
        finalize_station_position,
    )

    coords = {"time_weather": xr.Variable(["time_weather"], [4.0, 5.0, 7.0])}
    station_position = finalize_station_position(
        {}, coords, ant_xds_station_name_ids, False
    )

    assert type(station_position) is xr.Variable
    assert station_position.dims == ("station_name", "cartesian_pos_label")
    np.testing.assert_array_equal(
        station_position.values, ant_xds_station_name_ids.values
    )
    assert station_position.attrs == ant_xds_station_name_ids.attrs
    assert station_position.attrs is not ant_xds_station_name_ids.attrs


def test_create_pointing_xds_empty_ant_ids(ms_empty_required):
    from xradio.measurement_set._utils._msv2.msv4_sub_xdss import create_pointing_xds

    with pytest.raises(AttributeError, match="has no attribute"):
        pointing_xds = create_pointing_xds(ms_empty_required.fname, xr.DataSet())
        assert pointing_xds


def test_create_pointing_xds_empty(ms_empty_required):
    from xradio.measurement_set._utils._msv2.msv4_sub_xdss import create_pointing_xds

    ant_ids_da = xr.DataArray(
        [f"test_ant{idx}" for idx in np.arange(0, 5)],
        name="antenna_name",
        coords={"antenna_id": np.arange(0, 5)},
    )
    pointing_xds = create_pointing_xds(
        ms_empty_required.fname, ant_ids_da, (0, 2e10), None
    )
    check_dataset(pointing_xds, PointingXds)


def test_create_pointing_xds_empty_time_interp(ms_empty_required):
    from xradio.measurement_set._utils._msv2.msv4_sub_xdss import create_pointing_xds

    ant_ids_da = xr.DataArray(
        [f"test_ant{idx}" for idx in np.arange(0, 5)],
        name="antenna_name",
        coords={"antenna_id": np.arange(0, 5)},
    )
    time_interp = np.arange(0, 100)
    pointing_xds = create_pointing_xds(
        ms_empty_required.fname, ant_ids_da, (0, 2e10), time_interp
    )
    check_dataset(pointing_xds, PointingXds)


def test_create_pointing_xds_min_time_interp(ms_minimal_required):
    from xradio.measurement_set._utils._msv2.msv4_sub_xdss import create_pointing_xds

    ant_ids_da = xr.DataArray(
        [f"test_ant{idx}" for idx in np.arange(0, 5)],
        name="antenna_name",
        coords={"antenna_id": np.arange(0, 5)},
    )
    time_interp = np.arange(0, 100)
    pointing_xds = create_pointing_xds(
        ms_minimal_required.fname, ant_ids_da, (0, 2e10), time_interp
    )
    check_dataset(pointing_xds, PointingXds)


def test_create_pointing_xds_without_opt(ms_minimal_without_opt):
    from xradio.measurement_set._utils._msv2.msv4_sub_xdss import create_pointing_xds

    ant_ids_da = xr.DataArray(
        [f"test_ant{idx}" for idx in np.arange(0, 5)],
        name="antenna_name",
        coords={"antenna_id": np.arange(0, 5)},
    )
    time_interp = np.arange(0, 100)
    pointing_xds = create_pointing_xds(
        ms_minimal_without_opt.fname, ant_ids_da, (0, 2e10), time_interp
    )
    check_dataset(pointing_xds, PointingXds)


def test_create_system_calibration_xds_empty(ms_empty_required, msv4_xdt_min):
    from xradio.measurement_set._utils._msv2.msv4_sub_xdss import (
        create_system_calibration_xds,
    )

    # Need to make the antenna_id coord as in the middle of conversion, before it is removed
    ant_xds = msv4_xdt_min["antenna_xds"].dataset.copy()
    nants = len(ant_xds.antenna_name)
    ant_xds_with_ids = ant_xds.assign_coords(
        {"antenna_id": ("antenna_name", np.arange(0, nants))}
    )

    sys_cal_xds = create_system_calibration_xds(
        ms_empty_required.fname, 0, msv4_xdt_min.frequency, ant_xds_with_ids, None
    )
    assert sys_cal_xds is None


def test_create_system_calibration_xds_min(ms_minimal_required, msv4_xdt_min):
    from xradio.measurement_set._utils._msv2.msv4_sub_xdss import (
        create_system_calibration_xds,
    )

    # Need to make the antenna_id coord as in the middle of conversion, before it is removed
    ant_xds = msv4_xdt_min["antenna_xds"].dataset.copy()
    nants = len(ant_xds.antenna_name)
    ant_xds_with_ids = ant_xds.assign_coords(
        {"antenna_id": ("antenna_name", np.arange(0, nants))}
    )

    sys_cal_xds = create_system_calibration_xds(
        ms_minimal_required.fname, 0, msv4_xdt_min.frequency, ant_xds_with_ids, None
    )
    check_dataset(sys_cal_xds, SystemCalibrationXds)


# SYSCAL of ms_minimal_required has 10 channels
SYSCAL_CHANNELS = {
    "in_order": 1.0e9 + np.arange(10),
    "reversed": 1.0e9 - np.arange(10),
    "reordered_by_casa": 1.0e9 + np.array([5, 6, 7, 8, 9, 0, 1, 2, 3, 4]),
    "selected_or_averaged_by_casa": 1.0e9 + np.arange(16),
}


@pytest.mark.parametrize("window", list(SYSCAL_CHANNELS))
def test_create_system_calibration_xds_channel_order(
    ms_minimal_required, msv4_xdt_min, tmp_path, window
):
    from xradio._utils._casacore.backend import tables
    from xradio.measurement_set._utils._msv2.msv4_sub_xdss import (
        create_system_calibration_xds,
    )

    msname = str(tmp_path / "syscal.ms")
    shutil.copytree(ms_minimal_required.fname, msname)
    with tables.table(f"{msname}/SYSCAL", readonly=False, ack=False) as syscal:
        shape = syscal.getcol("TCAL_SPECTRUM").shape
        syscal.putcol(
            "TCAL_SPECTRUM",
            np.broadcast_to(np.arange(10.0)[:, np.newaxis], shape).copy(),
        )

    ant_xds = msv4_xdt_min["antenna_xds"].dataset.copy()
    nants = len(ant_xds.antenna_name)
    ant_xds_with_ids = ant_xds.assign_coords(
        {"antenna_id": ("antenna_name", np.arange(0, nants))}
    )
    frequencies = SYSCAL_CHANNELS[window]
    frequency = xr.DataArray(
        frequencies, dims="frequency", attrs=msv4_xdt_min.frequency.attrs
    )

    sys_cal_xds = create_system_calibration_xds(
        msname, 0, frequency, ant_xds_with_ids, None
    )

    assert not check_dataset(sys_cal_xds, SystemCalibrationXds).issues
    channels = sys_cal_xds.TCAL.isel(
        antenna_name=0, time_system_cal=0, receptor_label=0
    ).values
    if window in ("in_order", "reversed"):
        coord = sys_cal_xds.frequency_system_cal
        np.testing.assert_array_equal(coord.values, np.sort(frequencies))
        assert coord.attrs["units"] == "Hz"
        np.testing.assert_array_equal(channels, np.argsort(frequencies))
    else:
        assert "frequency_system_cal" not in sys_cal_xds.coords
        np.testing.assert_array_equal(channels, np.arange(10))


def test_create_system_calibration_xds_some_antennas(
    ms_minimal_required, msv4_xdt_min, tmp_path
):
    """SYSCAL with rows for only some of the antennas of the partition (#701)"""
    from xradio._utils._casacore.backend import tables
    from xradio.measurement_set._utils._msv2.msv4_sub_xdss import (
        create_system_calibration_xds,
    )

    msname = str(tmp_path / "syscal.ms")
    shutil.copytree(ms_minimal_required.fname, msname)
    kept_ids = [1, 3]
    with tables.table(f"{msname}/SYSCAL", readonly=False, ack=False) as syscal:
        ant_ids = syscal.getcol("ANTENNA_ID")
        shape = syscal.getcol("TCAL_SPECTRUM").shape
        # each row tagged with its antenna, to see which antenna it is labelled with
        syscal.putcol(
            "TCAL_SPECTRUM",
            np.broadcast_to(ant_ids[:, np.newaxis, np.newaxis], shape).astype(float),
        )
        syscal.removerows(np.flatnonzero(~np.isin(ant_ids, kept_ids)).tolist())

    ant_xds = msv4_xdt_min["antenna_xds"].dataset.copy()
    nants = len(ant_xds.antenna_name)
    ant_xds_with_ids = ant_xds.assign_coords(
        {"antenna_id": ("antenna_name", np.arange(0, nants))}
    )

    sys_cal_xds = create_system_calibration_xds(
        msname, 0, msv4_xdt_min.frequency, ant_xds_with_ids, None
    )

    assert not check_dataset(sys_cal_xds, SystemCalibrationXds).issues
    np.testing.assert_array_equal(
        sys_cal_xds.antenna_name.values, ant_xds.antenna_name.values[kept_ids]
    )
    np.testing.assert_array_equal(
        sys_cal_xds.polarization_type.values,
        ant_xds.polarization_type.values[kept_ids],
    )
    np.testing.assert_array_equal(
        sys_cal_xds.TCAL.isel(
            time_system_cal=0, receptor_label=0, frequency_system_cal=0
        ).values,
        kept_ids,
    )


def test_create_system_calibration_xds_without_opt(
    ms_minimal_without_opt, msv4_xdt_min
):
    from xradio.measurement_set._utils._msv2.msv4_sub_xdss import (
        create_system_calibration_xds,
    )

    # Need to make the antenna_id coord as in the middle of conversion, before it is removed
    ant_xds = msv4_xdt_min["antenna_xds"].dataset.copy()
    nants = len(ant_xds.antenna_name)
    ant_xds_with_ids = ant_xds.assign_coords(
        {"antenna_id": ("antenna_name", np.arange(0, nants))}
    )

    sys_cal_xds = create_system_calibration_xds(
        ms_minimal_without_opt.fname, 0, msv4_xdt_min.frequency, ant_xds_with_ids, None
    )
    assert sys_cal_xds is None
