import traceback

import numpy as np
import xarray as xr

from xradio._utils.logging import xradio_logger
from xradio._utils.xarray_helpers import replace_empty_slices
from xradio.measurement_set._utils._asdm._utils._bdf.robust_load_data_flags import (
    load_flags_from_partition_bdfs,
    load_visibilities_from_partition_bdfs,
)
from xradio.measurement_set._utils._asdm._utils.calculate_uvw import calculate_uvw


class ASDMBackendArray(xr.backends.BackendArray):
    """To support lazy loading and indexing in the Xarray Backend for
    ASDM data."""

    def __init__(self, shape: tuple[int, ...], dtype):
        self._shape = shape
        self._dtype = dtype

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    def __getitem__(self, key: xr.core.indexing.ExplicitIndexer) -> np.typing.ArrayLike:
        """
        Makes the ASDM backend arrays indexable (subscriptable with []), via the
        LazilyIndexedArray wrapper class.

        'key' is a tuple of slices/integers provided by Xarray's indexer.
        """
        return xr.core.indexing.explicit_indexing_adapter(
            replace_empty_slices(key, self.shape),
            self.shape,
            xr.core.indexing.IndexingSupport.BASIC,
            self._basic_indexing_method,
        )

    def _basic_indexing_method(self, key: tuple) -> np.ndarray:
        """
        Loads with step-1 slices, then applies the steps and integer indices.
        Empty selections, all ``slice(0, 0)`` by now, load nothing.
        """
        if slice(0, 0) in key:
            selected_shape = [
                len(range(dim_len)[dim_key])
                for dim_key, dim_len in zip(key, self.shape, strict=True)
                if isinstance(dim_key, slice)
            ]
            return np.empty(selected_shape, self.dtype)

        slice_key = []
        residual_key = []
        for dim_key in key:
            if isinstance(dim_key, int | np.integer):
                slice_key.append(slice(dim_key, dim_key + 1))
                residual_key.append(0)
            else:
                slice_key.append(slice(dim_key.start, dim_key.stop))
                residual_key.append(slice(None, None, dim_key.step))
        residual_key = tuple(residual_key)

        return self._raw_indexing_method(tuple(slice_key))[residual_key]

    def _raw_indexing_method(self, key: tuple):
        raise NotImplementedError


class VisibilitySpectrumArray(ASDMBackendArray):
    """For the MSv4 VISIBILITY/SPECTRUM data var"""

    def __init__(
        self,
        data_var_name: str,
        shape: tuple[int, ...],
        bdf_paths: list[str],
        bdf_spw_id: int,
        time_indices_by_bdf: dict,
        include_correlation_mode: str = "cross_and_auto",
    ):
        # Different sizes accepted in the schema could be
        # supported if ever needed via dtype parameter(s).
        # Hard coding default complex64/float32
        if data_var_name == "VISIBILITY":
            dtype = "complex64"
        elif data_var_name == "SPECTRUM":
            dtype = "float32"
        super().__init__(shape, np.dtype(dtype))
        self._data_var_name = data_var_name
        self._bdf_paths = bdf_paths
        self._bdf_spw_id = bdf_spw_id
        self._time_indices_by_bdf = time_indices_by_bdf
        self._include_correlation_mode = include_correlation_mode

    def _raw_indexing_method(self, key: tuple) -> np.ndarray:
        xradio_logger().debug(f" VisibilitySpectrumArray._raw_indexing_method, {key=}")
        try:
            selected_data = load_visibilities_from_partition_bdfs(
                self._bdf_paths,
                self._bdf_spw_id,
                self._time_indices_by_bdf,
                key,
                self._include_correlation_mode,
            )
        except Exception as exc:
            trace = traceback.format_exc()
            xradio_logger().warning(
                f"Exception while indexing the {self._data_var_name} array with "
                f"{key=}: {exc}\nTraceback: {trace}"
            )
            raise exc
        return selected_data


class WeightArray(ASDMBackendArray):
    """For the MSv4 WEIGHT data var. There are no weights in the ASDM.
    Client code should rather ignore the WEIGHT data var if loading data from an
    ASDM."""

    def __init__(self, shape: tuple[int, ...]):
        super().__init__(shape, np.dtype("float32"))

    def _raw_indexing_method(self, key: tuple) -> np.ndarray:
        xradio_logger().debug(f" WeightArray._raw_indexing_method, {key=}")
        selected_shape = np.broadcast_to(
            np.empty((), dtype=self.dtype), shape=self.shape
        )[key].shape
        selected_weight = np.broadcast_to(
            np.ones((), dtype=self.dtype), shape=selected_shape
        )

        return selected_weight


class FlagArray(ASDMBackendArray):
    """For the MSv4 FLAG data var"""

    def __init__(
        self,
        shape: tuple[int, ...],
        bdf_paths: list[str],
        bdf_spw_id: int,
        time_indices_by_bdf: dict,
        include_correlation_mode: str = "cross_and_auto",
    ):
        super().__init__(shape, np.dtype("bool"))
        self._bdf_paths = bdf_paths
        self._bdf_spw_id = bdf_spw_id
        self._time_indices_by_bdf = time_indices_by_bdf
        self._include_correlation_mode = include_correlation_mode

    def _raw_indexing_method(self, key: tuple) -> np.ndarray:
        xradio_logger().debug(f" FlagArray._raw_indexing_method, {key=}")
        try:
            selected_flags = load_flags_from_partition_bdfs(
                self._bdf_paths,
                self._bdf_spw_id,
                self._time_indices_by_bdf,
                key,
                self._include_correlation_mode,
            )
        except Exception as exc:
            trace = traceback.format_exc()
            xradio_logger().warning(
                f"Exception while indexing the FLAG array with {key=}: {exc}\n"
                f"Traceback: {trace}"
            )
            raise exc
        return selected_flags


class UVWArray(ASDMBackendArray):
    """For the MSv4 UVW data var"""

    def __init__(
        self,
        shape: tuple[int, ...],
        time: xr.DataArray,
        baseline_antenna1_name: xr.DataArray,
        baseline_antenna2_name: xr.DataArray,
        antenna_position: xr.DataArray,
        field_phase_center_direction: xr.DataArray,
    ):
        super().__init__(shape, np.dtype("float64"))
        self.time = time
        self.baseline_antenna1_name = baseline_antenna1_name
        self.baseline_antenna2_name = baseline_antenna2_name
        self.antenna_position = antenna_position
        self.field_phase_center_direction = field_phase_center_direction

    def _raw_indexing_method(self, key: tuple) -> np.ndarray:
        xradio_logger().debug(f" UVWArray._raw_indexing_method, {key=}")
        return calculate_uvw(
            key,
            self.time,
            self.baseline_antenna1_name,
            self.baseline_antenna2_name,
            self.antenna_position,
            self.field_phase_center_direction,
        )
