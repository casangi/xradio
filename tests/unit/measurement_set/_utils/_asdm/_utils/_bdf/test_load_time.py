from unittest import mock

import numpy as np
import pandas as pd
import pyasdm
import pytest


def test_get_times_from_bdfs_empty():
    from xradio.measurement_set._utils._asdm._utils._bdf.load_time import (
        load_times_from_partition_bdfs,
    )

    with pytest.raises(ValueError, match="at least one"):
        load_times_from_partition_bdfs([], pd.DataFrame())


def test_load_times_from_partition_bdfs_non_existent():
    from xradio.measurement_set._utils._asdm._utils._bdf.load_time import (
        load_times_from_partition_bdfs,
    )

    with pytest.raises(
        pyasdm.exceptions.BDFReaderException, match="No such file or directory"
    ):
        load_times_from_partition_bdfs(["empty-non-existent"], pd.DataFrame())


def test_load_times_from_partition_bdfs():
    from xradio.measurement_set._utils._asdm._utils._bdf.load_time import (
        load_times_from_partition_bdfs,
    )

    with mock.patch("pyasdm.bdf.BDFReader") as mock_bdf_reader:
        mock_bdf_reader.return_value.hasSubset.side_effect = [True, False, True, False]
        subset_times = {
            "midpointInNanoSeconds": 5e18,
            "intervalInNanoSeconds": 1.1e9,
            "actualTimes": {"present": True, "arr": 10.1e18 * np.ones(100)},
            "actualDurations": {"present": True, "arr": 1.05e9 * np.ones(100)},
        }
        mock_bdf_reader.return_value.getSubset.side_effect = [subset_times] * 2

        bdf_paths = ["/no_path/nonexistant/foo", "/no_path/nonexistant/bar"]
        centers, durations, actual_times, actual_durations, time_indices_by_bdf = (
            load_times_from_partition_bdfs(bdf_paths, pd.DataFrame())
        )
        MJD_TO_UNIX_TIME_DELTA = 3_506_716_800
        assert (centers == [5e9 - MJD_TO_UNIX_TIME_DELTA] * 2).all()
        assert (durations == [1.1] * 2).all()
        assert (actual_times == [10.1e9 - MJD_TO_UNIX_TIME_DELTA] * 2).all()
        assert (actual_durations == [1.05] * 2).all()
        assert time_indices_by_bdf == {
            "bdf_names": ["/no_path/nonexistant/foo", "/no_path/nonexistant/bar"],
            "bdf_start": [0, 1, 2],
        }
        assert mock_bdf_reader.return_value.hasSubset.call_count == 4
        assert mock_bdf_reader.return_value.getSubset.call_count == 2


def test_load_times_from_partition_bdfs_error():
    from xradio.measurement_set._utils._asdm._utils._bdf.load_time import (
        load_times_from_partition_bdfs,
    )

    with mock.patch("pyasdm.bdf.BDFReader") as mock_bdf_reader:
        bdf_reader_exception_msg = "message from BDFReaderException"
        mock_bdf_reader.return_value.hasSubset.side_effect = [
            True,
            False,
            pyasdm.exceptions.BDFReaderException(bdf_reader_exception_msg),
            False,
        ]
        subset_times = {
            "midpointInNanoSeconds": 1e10,
            "intervalInNanoSeconds": 1e9,
            "actualTimes": {"present": True, "arr": 10.1e9 * np.ones(100)},
            "actualDurations": {"present": True, "arr": 1.01e9 * np.ones(100)},
        }
        mock_bdf_reader.return_value.getSubset.side_effect = [subset_times] * 2

        bdf_paths = ["/no_path/nonexistant/foo", "/no_path/nonexistant/bar"]
        with pytest.raises(
            pyasdm.exceptions.BDFReaderException,
            match="message from BDFReaderException",
        ):
            (
                _centers,
                _durations,
                _actual_times,
                _actual_durations,
                _time_indices_by_bdf,
            ) = load_times_from_partition_bdfs(bdf_paths, pd.DataFrame())


def test_load_times_from_partition_bdfs_error_runtime():
    from xradio.measurement_set._utils._asdm._utils._bdf.load_time import (
        load_times_from_partition_bdfs,
    )

    with mock.patch("pyasdm.bdf.BDFReader") as mock_bdf_reader:
        mock_bdf_reader.return_value.hasSubset.side_effect = [
            True,
            False,
        ]
        bdf_reader_exception_msg = "message from BDFReader/RuntimeError"
        mock_bdf_reader.return_value.getSubset.side_effect = [
            RuntimeError(bdf_reader_exception_msg),
            None,
        ]

        bdf_paths = ["/no_path/nonexistant/foo", "/no_path/nonexistant/bar"]
        with pytest.raises(RuntimeError, match=bdf_reader_exception_msg):
            _centers, _durations, _actual_times, _actual_durations = (
                load_times_from_partition_bdfs(bdf_paths, pd.DataFrame())
            )


basebands_one_only = [
    {
        "name": "BB_1",
        "spectralWindows": [
            {
                "crossPolProducts": [],
                "sdPolProducts": [],
                "scaleFactor": 103107.95,
                "numSpectralPoint": 960,
                "numBin": 1,
                "sideband": None,
                "sw": "1",
            }
        ],
    },
]


def make_sufficient_bdf_header_mock(mock_bdf_header):
    mock_bdf_header.getDimensionality.return_value = 1
    mock_bdf_header.getNumTime.return_value = 1
    mock_bdf_header.getProcessorType.return_value = (
        pyasdm.enumerations.ProcessorType.CORRELATOR
    )
    mock_bdf_header.getBinaryTypes.return_value = [
        "flags",
        "actualTimes",
        "actualDurations",
        "zeroLags",
        "crossData",
        "autoData",
    ] * 2
    mock_bdf_header.getCorrelationMode.return_value = (
        pyasdm.enumerations.CorrelationMode.CROSS_AND_AUTO
    )
    mock_bdf_header.getAPClist.return_value = []
    mock_bdf_header.getNumAntenna.return_value = 9
    mock_bdf_header.getBasebandsList.return_value = basebands_one_only


def test_make_blob_info_empty():
    from xradio.measurement_set._utils._asdm._utils._bdf.load_time import make_blob_info

    info = make_blob_info(pyasdm.bdf.BDFHeader())
    assert isinstance(info, pd.DataFrame)
    assert info.shape == (1, 22)


def test_make_blob_info():
    from xradio.measurement_set._utils._asdm._utils._bdf.load_time import make_blob_info

    with mock.patch("pyasdm.bdf.BDFHeader") as mock_bdf_header:
        make_sufficient_bdf_header_mock(mock_bdf_header)

        info = make_blob_info(mock_bdf_header)

        assert isinstance(info, pd.DataFrame)
        assert info.shape == (1, 22)


def test_save_all_blob_infos(tmp_path_factory):
    from xradio.measurement_set._utils._asdm._utils._bdf.load_time import (
        save_all_blob_infos,
    )

    output_path = (
        tmp_path_factory.getbasetemp()
        / "foo_dummy_test_xradio_asdm_blob_header_info_etc.csv"
    )
    with mock.patch("pyasdm.bdf.BDFReader") as mock_bdf_reader:
        save_all_blob_infos(
            ["/inexistent/path/foo", "/inexistent/path/noop"], output_path
        )
        assert mock_bdf_reader.return_value.open.call_count == 2
        assert mock_bdf_reader.return_value.getHeader.call_count == 2
        assert mock_bdf_reader.return_value.getSubset.call_count == 0


def test_save_blob_info(tmp_path_factory):
    from xradio.measurement_set._utils._asdm._utils._bdf.load_time import (
        save_blob_info,
    )

    dummy_name = (
        tmp_path_factory.getbasetemp()
        / "foo_dummy_test_output_file_for_save_blob_info.csv"
    )
    save_blob_info(dummy_name, pd.DataFrame(columns=["foo"]))


def test__load_times_from_bdfs_empty():
    from xradio.measurement_set._utils._asdm._utils._bdf.load_time import (
        _load_times_from_bdfs,
    )

    with pytest.raises(
        pyasdm.exceptions.BDFReaderException, match="No such file or directory"
    ):
        _load_times_from_bdfs(["/path/nonexistant/foo", "/path/nonexistant/bar"])


def test__load_times_from_bdfs():
    from xradio.measurement_set._utils._asdm._utils._bdf.load_time import (
        _load_times_from_bdfs,
    )

    with mock.patch("pyasdm.bdf.BDFReader") as mock_bdf_reader:
        mock_bdf_reader.return_value.hasSubset.side_effect = [True, False, True, False]
        midpoint = 10e18
        interval = 1e9
        subset_times = {
            "midpointInNanoSeconds": midpoint,
            "intervalInNanoSeconds": 1e9,
            "actualTimes": {"present": True, "arr": 10.1e18 * np.ones(100)},
            "actualDurations": {"present": True, "arr": 1.01e9 * np.ones(100)},
        }
        mock_bdf_reader.return_value.getSubset.side_effect = [subset_times] * 2

        bdf_paths = ["/no_path/nonexistant/foo", "/no_path/nonexistant/bar"]
        centers, durations, actual_times, actual_durations, time_indices_by_bdf = (
            _load_times_from_bdfs(bdf_paths)
        )
        assert (centers == [midpoint] * 2).all()
        assert (durations == [interval] * 2).all()
        assert (actual_times == [10.1e18] * 2).all()
        assert (actual_durations == [1.01e9] * 2).all()
        assert time_indices_by_bdf == {
            "bdf_names": ["/no_path/nonexistant/foo", "/no_path/nonexistant/bar"],
            "bdf_start": [0, 1, 2],
        }
        assert mock_bdf_reader.return_value.hasSubset.call_count == 4
        assert mock_bdf_reader.return_value.getSubset.call_count == 2


def test__load_times_bdf_empty():
    from xradio.measurement_set._utils._asdm._utils._bdf.load_time import (
        _load_times_bdf,
    )

    with pytest.raises(
        pyasdm.exceptions.BDFReaderException, match="No such file or directory"
    ):
        _load_times_bdf("/path/nonexistant/foo")


def test__load_times_bdf_without_actual_times():
    from xradio.measurement_set._utils._asdm._utils._bdf.load_time import (
        _load_times_bdf,
    )

    with mock.patch("pyasdm.bdf.BDFReader") as mock_bdf_reader:
        midpoint = 1e10
        interval = 1e9
        mock_bdf_reader.return_value.hasSubset.side_effect = [True, False]
        mock_bdf_reader.return_value.getSubset.side_effect = [
            {
                "midpointInNanoSeconds": midpoint,
                "intervalInNanoSeconds": interval,
                "actualTimes": {"present": False, "arr": None},
                "actualDurations": {"present": False, "arr": None},
            },
            None,
        ]

        bdf_path = "/path/nonexistant/foo"
        centers, durations, actual_times, actual_durations = _load_times_bdf(bdf_path)
        assert centers == [midpoint]
        assert durations == [interval]
        assert actual_times == [midpoint]
        assert actual_durations == [interval]
        assert mock_bdf_reader.return_value.hasSubset.call_count == 2
        assert mock_bdf_reader.return_value.getSubset.call_count == 1


def test__load_times_bdf():
    from xradio.measurement_set._utils._asdm._utils._bdf.load_time import (
        _load_times_bdf,
    )

    with mock.patch("pyasdm.bdf.BDFReader") as mock_bdf_reader:
        midpoint = 1e10
        interval = 1e9
        mock_bdf_reader.return_value.hasSubset.side_effect = [True, False]
        mock_bdf_reader.return_value.getSubset.side_effect = [
            {
                "midpointInNanoSeconds": midpoint,
                "intervalInNanoSeconds": interval,
                "actualTimes": {"present": True, "arr": 10.1e9 * np.ones(100)},
                "actualDurations": {"present": True, "arr": 1.01e9 * np.ones(100)},
            },
            None,
        ]

        bdf_path = "/path/nonexistant/foo"
        centers, durations, actual_times, actual_durations = _load_times_bdf(bdf_path)
        assert centers == [midpoint]
        assert durations == [interval]
        assert actual_times == [10.1e9]
        assert actual_durations == [1.01e9]
        assert mock_bdf_reader.return_value.hasSubset.call_count == 2
        assert mock_bdf_reader.return_value.getSubset.call_count == 1


def test__load_times_bdf_packed_actual_times_not_per_time():
    from xradio.measurement_set._utils._asdm._utils._bdf.load_time import (
        _load_times_bdf,
    )

    class PackedHeader:
        def getDimensionality(self):
            return 0

        def getNumTime(self):
            return 2

    with mock.patch("pyasdm.bdf.BDFReader") as mock_bdf_reader:
        midpoint = 1e10
        interval = 1e9
        mock_bdf_reader.return_value.getHeader.return_value = PackedHeader()
        mock_bdf_reader.return_value.hasSubset.side_effect = [True, False]
        mock_bdf_reader.return_value.getSubset.side_effect = [
            {
                "midpointInNanoSeconds": midpoint,
                "intervalInNanoSeconds": interval,
                # Not one value per integration: per baseline/antenna/pol.
                "actualTimes": {"present": True, "arr": 10.1e9 * np.ones(100)},
                "actualDurations": {"present": True, "arr": 1.01e9 * np.ones(100)},
            },
            None,
        ]

        centers, durations, actual_times, actual_durations = _load_times_bdf(
            "/path/nonexistant/foo"
        )

    per_time_interval = interval / 2
    first_integration_center = midpoint - interval / 2 + per_time_interval / 2
    expected_centers = first_integration_center + np.arange(2) * per_time_interval
    np.testing.assert_allclose(centers, expected_centers)
    np.testing.assert_allclose(actual_times, expected_centers)
    np.testing.assert_allclose(durations, [per_time_interval, per_time_interval])
    np.testing.assert_allclose(actual_durations, durations)


def test__load_times_bdf_error_old_to_be_removed():
    from xradio.measurement_set._utils._asdm._utils._bdf.load_time import (
        _load_times_bdf,
    )

    with mock.patch("pyasdm.bdf.BDFReader") as mock_bdf_reader:
        mock_bdf_reader.return_value.hasSubset.side_effect = [True, False]
        mock_bdf_reader.return_value.getSubset.side_effect = [ValueError]

        bdf_path = "/path/nonexistant/foo"
        centers, durations, actual_times, actual_durations = _load_times_bdf(bdf_path)
        for time_array in [centers, durations, actual_times, actual_durations]:
            assert time_array == [0]


def test__load_times_bdf_pybdfreader_exception():
    from xradio.measurement_set._utils._asdm._utils._bdf.load_time import (
        _load_times_bdf,
    )

    with mock.patch("pyasdm.bdf.BDFReader") as mock_bdf_reader:
        mock_bdf_reader.return_value.hasSubset.side_effect = [True, False]
        bdf_reader_exception_msg = "msg from BDFReader"
        mock_bdf_reader.return_value.getSubset.side_effect = [
            pyasdm.exceptions.BDFReaderException(bdf_reader_exception_msg)
        ]

        bdf_path = "/path/nonexistant/foo"
        with pytest.raises(RuntimeError, match=bdf_reader_exception_msg):
            _centers, _durations, _actual_times, _actual_durations = _load_times_bdf(
                bdf_path
            )
