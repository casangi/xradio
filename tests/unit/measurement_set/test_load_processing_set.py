import gc

import numpy as np
import pytest
import xarray as xr

from xradio.measurement_set import load_processing_set
from xradio.measurement_set.load_processing_set import ProcessingSetIterator
from xradio.schema.check import check_datatree


@pytest.mark.parametrize(
    "convert_measurement_set_to_processing_set",
    ["Antennae_North.cal.lsrk.split.ms"],
    indirect=True,
)
class TestLoadProcessingSet:
    """Tests for load_processing_set using real data"""

    # @pytest.mark.parametrize("convert_measurement_set_to_processing_set", ["Antennae_North.cal.lsrk.split.ms"], indirect=True)
    def test_check_datatree(self, convert_measurement_set_to_processing_set):
        """Test that the converted MS to PS complies with the datatree schema checker"""
        ps_xdt = load_processing_set(str(convert_measurement_set_to_processing_set))
        issues = check_datatree(ps_xdt)
        # The check_datatree function returns a SchemaIssues object, not a string
        assert str(issues) == "No schema issues found", (
            f"Schema validation failed: {issues}"
        )

    def test_basic_load(self, convert_measurement_set_to_processing_set):
        """Test basic loading of processing set without parameters"""
        ps_xdt = load_processing_set(str(convert_measurement_set_to_processing_set))

        # Verify basic structure
        assert isinstance(ps_xdt, xr.DataTree)
        assert ps_xdt.attrs.get("type") == "processing_set"
        # Should have at least one measurement set. Partitioning gives the number of children
        assert len(ps_xdt.children) > 0

    def test_selective_loading(self, convert_measurement_set_to_processing_set):
        """Test loading with selection parameters"""
        # First load normally to get MS names
        full_ps = load_processing_set(str(convert_measurement_set_to_processing_set))

        # Check MS names are the expected ones
        ms_basename = "Antennae_North.cal.lsrk.split"
        expected_names = [f"{ms_basename}_{i}" for i in range(4)]  # 0 to 3
        ms_names = list(full_ps.children.keys())
        assert len(ms_names) == len(expected_names), (
            "Number of measurement sets doesn't match"
        )
        for ms_name, expected_name in zip(
            sorted(ms_names), sorted(expected_names), strict=False
        ):
            assert ms_name == expected_name, (
                f"Expected {expected_name} but got {ms_name}"
            )

        # Test loading with selection parameters
        sel_parms = {ms_name: {"time": slice(0, 10)}}
        ps_xdt = load_processing_set(
            str(convert_measurement_set_to_processing_set), sel_parms=sel_parms
        )

        assert isinstance(ps_xdt, xr.DataTree)
        assert ms_name in ps_xdt.children
        assert ps_xdt[ms_name].dims["time"] <= 10

    def test_data_group_selection(self, convert_measurement_set_to_processing_set):
        """Test loading with specific data group"""
        ps_xdt = load_processing_set(
            str(convert_measurement_set_to_processing_set), data_group_name="base"
        )

        assert isinstance(ps_xdt, xr.DataTree)
        for ms_xdt in ps_xdt.children.values():
            assert "base" in ms_xdt.attrs.get("data_groups", {})

    def test_variable_selection(self, convert_measurement_set_to_processing_set):
        """Test loading with specific variables included/excluded"""
        # Test including specific variables
        include_vars = ["VISIBILITY"]
        ps_xdt = load_processing_set(
            str(convert_measurement_set_to_processing_set),
            include_variables=include_vars,
        )

        for ms_xdt in ps_xdt.children.values():
            assert "VISIBILITY" in ms_xdt.data_vars
            assert len(ms_xdt.data_vars) == 1

        # Test dropping specific variables
        drop_vars = ["WEIGHT"]
        ps_xdt = load_processing_set(
            str(convert_measurement_set_to_processing_set), drop_variables=drop_vars
        )

        for ms_xdt in ps_xdt.children.values():
            assert "WEIGHT" not in ms_xdt.data_vars

    def test_sub_datasets(self, convert_measurement_set_to_processing_set):
        """Test loading with and without sub-datasets"""
        # Test with sub-datasets
        _ps_with_subs = load_processing_set(
            str(convert_measurement_set_to_processing_set), load_sub_datasets=True
        )

        # Test without sub-datasets
        ps_without_subs = load_processing_set(
            str(convert_measurement_set_to_processing_set), load_sub_datasets=False
        )

        for ms_xdt in ps_without_subs.children.values():
            assert not any("xds" in name for name in ms_xdt.keys())


@pytest.mark.parametrize(
    "convert_measurement_set_to_processing_set",
    ["Antennae_North.cal.lsrk.split.ms"],
    indirect=True,
)
class TestProcessingSetIterator:
    """Integration tests for ProcessingSetIterator using real data"""

    def test_iterator_with_store(self, convert_measurement_set_to_processing_set):
        """Test iterator loading from store"""
        # First load normally to get MS names
        full_ps = load_processing_set(str(convert_measurement_set_to_processing_set))
        ms_name = list(full_ps.children.keys())[0]

        sel_parms = {ms_name: {"time": slice(0, 10)}}

        iterator = ProcessingSetIterator(
            sel_parms=sel_parms,
            input_data_store=str(convert_measurement_set_to_processing_set),
        )

        # Test iteration
        item = next(iterator)
        # The item should be the first measurement set from the processing set
        assert isinstance(item, xr.DataTree)
        assert "time" in item.dims
        assert item.dims["time"] <= 10

        # Test StopIteration
        with pytest.raises(StopIteration):
            next(iterator)

    def test_iterator_with_memory(self, convert_measurement_set_to_processing_set):
        """Test iterator with in-memory data"""
        # Load data into memory
        full_ps = load_processing_set(str(convert_measurement_set_to_processing_set))
        ms_name = list(full_ps.children.keys())[0]

        sel_parms = {ms_name: {"time": slice(0, 10)}}

        iterator = ProcessingSetIterator(
            sel_parms=sel_parms,
            input_data_store=str(convert_measurement_set_to_processing_set),
            input_data=full_ps,
        )

        # Test iteration
        item = next(iterator)
        assert isinstance(item, xr.DataTree)

        # Test StopIteration
        with pytest.raises(StopIteration):
            next(iterator)

    def test_iterator_with_data_groups(self, convert_measurement_set_to_processing_set):
        """Test iterator with data group selection"""
        # First load normally to get MS names
        full_ps = load_processing_set(str(convert_measurement_set_to_processing_set))
        ms_name = list(full_ps.children.keys())[0]

        sel_parms = {ms_name: {"time": slice(0, 10)}}

        iterator = ProcessingSetIterator(
            sel_parms=sel_parms,
            input_data_store=str(convert_measurement_set_to_processing_set),
            data_group_name="base",
        )

        item = next(iterator)
        assert isinstance(item, xr.DataTree)
        assert "base" in item.attrs.get("data_groups", {})

    def test_in_memory_false_does_not_cache(
        self, convert_measurement_set_to_processing_set
    ):
        """Test that in_memory=False (default) does not populate the cache"""
        full_ps = load_processing_set(str(convert_measurement_set_to_processing_set))
        ms_names = list(full_ps.children.keys())
        sel_parms = {name: {"time": slice(0, 5)} for name in ms_names}

        iterator = ProcessingSetIterator(
            sel_parms=sel_parms,
            input_data_store=str(convert_measurement_set_to_processing_set),
            in_memory=False,
        )

        for ms_xdt in iterator:
            assert isinstance(ms_xdt, xr.DataTree)

        assert len(iterator._cache) == 0

    def test_in_memory_true_populates_cache(
        self, convert_measurement_set_to_processing_set
    ):
        """Test that in_memory=True caches each ms_xdt as it is loaded"""
        full_ps = load_processing_set(str(convert_measurement_set_to_processing_set))
        ms_names = list(full_ps.children.keys())
        sel_parms = {name: {"time": slice(0, 5)} for name in ms_names}

        iterator = ProcessingSetIterator(
            sel_parms=sel_parms,
            input_data_store=str(convert_measurement_set_to_processing_set),
            in_memory=True,
        )

        for ms_xdt in iterator:
            assert isinstance(ms_xdt, xr.DataTree)

        assert set(iterator._cache.keys()) == set(ms_names)
        for cached_xdt in iterator._cache.values():
            assert isinstance(cached_xdt, xr.DataTree)

    def test_reset_restarts_iteration(self, convert_measurement_set_to_processing_set):
        """Test that reset() restarts iteration from the beginning"""
        full_ps = load_processing_set(str(convert_measurement_set_to_processing_set))
        ms_name = list(full_ps.children.keys())[0]
        sel_parms = {ms_name: {"time": slice(0, 5)}}

        iterator = ProcessingSetIterator(
            sel_parms=sel_parms,
            input_data_store=str(convert_measurement_set_to_processing_set),
        )

        first_item = next(iterator)
        assert isinstance(first_item, xr.DataTree)

        with pytest.raises(StopIteration):
            next(iterator)

        iterator.reset()

        second_item = next(iterator)
        assert isinstance(second_item, xr.DataTree)
        assert set(first_item.dataset.data_vars) == set(second_item.dataset.data_vars)
        assert first_item.dims == second_item.dims

    def test_in_memory_true_reset_serves_from_cache(
        self, convert_measurement_set_to_processing_set
    ):
        """Test that after reset(), in_memory=True returns cached objects without reloading"""
        full_ps = load_processing_set(str(convert_measurement_set_to_processing_set))
        ms_names = list(full_ps.children.keys())
        sel_parms = {name: {"time": slice(0, 5)} for name in ms_names}

        iterator = ProcessingSetIterator(
            sel_parms=sel_parms,
            input_data_store=str(convert_measurement_set_to_processing_set),
            in_memory=True,
        )

        # First pass: populate the cache
        list(iterator)
        cached_ids = {name: id(xdt) for name, xdt in iterator._cache.items()}

        iterator.reset()

        # Second pass: objects should be the exact same instances from the cache
        for ms_name, ms_xdt in zip(ms_names, iterator, strict=False):
            assert id(ms_xdt) == cached_ids[ms_name]

    def test_in_memory_false_reset_reloads_from_disk(
        self, convert_measurement_set_to_processing_set
    ):
        """Test that after reset(), in_memory=False reloads each ms_xdt from disk"""
        full_ps = load_processing_set(str(convert_measurement_set_to_processing_set))
        ms_name = list(full_ps.children.keys())[0]
        sel_parms = {ms_name: {"time": slice(0, 5)}}

        iterator = ProcessingSetIterator(
            sel_parms=sel_parms,
            input_data_store=str(convert_measurement_set_to_processing_set),
            in_memory=False,
        )

        first_item = next(iterator)
        iterator.reset()
        second_item = next(iterator)

        # Different object instances since each call loads fresh from disk
        assert id(first_item) != id(second_item)
        # But the data should be equivalent
        assert first_item.dims == second_item.dims
        assert set(first_item.dataset.data_vars) == set(second_item.dataset.data_vars)


def _write_small_processing_set(ps_store):
    """Write a processing set of one MSv4 to ``ps_store``.

    The MSv4 node has two sub-dataset children, like a converted MS, so a
    temporary copy of it is kept alive only by its parent<->child cycle.
    """
    shape = (2, 3, 4, 2)  # time, baseline_id, frequency, polarization
    dims = ("time", "baseline_id", "frequency", "polarization")
    ms_xds = xr.Dataset(
        {
            "VISIBILITY": (dims, np.ones(shape, dtype=np.complex128)),
            "WEIGHT": (dims, np.ones(shape)),
            "FLAG": (dims, np.zeros(shape, dtype=bool)),
        },
        coords={
            "time": [0.0, 1.0],
            "baseline_id": [0, 1, 2],
            "frequency": [1.0e9, 1.1e9, 1.2e9, 1.3e9],
            "polarization": ["XX", "YY"],
        },
        attrs={
            "type": "visibility",
            "data_groups": {
                "base": {
                    "correlated_data": "VISIBILITY",
                    "weight": "WEIGHT",
                    "flag": "FLAG",
                    "field_and_source": "field_and_source_base_xds",
                    "description": "",
                    "date": "",
                }
            },
        },
    )
    ms_xdt = xr.DataTree(
        dataset=ms_xds,
        children={
            "antenna_xds": xr.DataTree(
                xr.Dataset({"ANTENNA_POSITION": ("antenna_name", [0.0, 1.0, 2.0])})
            ),
            "field_and_source_base_xds": xr.DataTree(
                xr.Dataset({"FIELD_PHASE_CENTER": ("sky_dir_label", [0.0, 1.0])})
            ),
        },
    )
    ms_xdt.to_zarr(f"{ps_store}/ms_0", consolidated=False)


@pytest.mark.parametrize(
    ("ms_isel", "n_frequency"), [({"frequency": slice(1, 3)}, 2), ({}, 4)]
)
def test_load_processing_set_survives_gc_inside_accessor_call(
    tmp_path, monkeypatch, ms_isel, n_frequency
):
    """load_processing_set must hold every tree it calls ``.xr_ms.sel`` on.

    The ``xr_ms`` accessor keeps only a weak reference to its tree (AGENT.md,
    accessor rule 2), so the tree must be bound to a name for the duration of
    the call. A garbage collection can start inside the call at any time
    (another thread's allocations suffice); running one at the entry of
    ``sel`` makes that race deterministic. Covers both selection branches:
    with an ``isel`` dict and with an empty one.
    """
    from xradio.measurement_set.measurement_set_xdt import MeasurementSetXdt

    ps_store = str(tmp_path / "small.ps.zarr")
    _write_small_processing_set(ps_store)

    original_sel = MeasurementSetXdt.sel
    calls = []

    def sel_after_gc(self, *args, **kwargs):
        calls.append(gc.collect())
        return original_sel(self, *args, **kwargs)

    monkeypatch.setattr(MeasurementSetXdt, "sel", sel_after_gc)
    ps_xdt = load_processing_set(
        ps_store,
        sel_parms={"ms_0": ms_isel},
        data_group_name="base",
        load_sub_datasets=False,
    )

    assert len(calls) == 1
    assert ps_xdt.attrs["type"] == "processing_set"
    assert ps_xdt["ms_0"].sizes["frequency"] == n_frequency
    assert set(ps_xdt["ms_0"].data_vars) == {"VISIBILITY", "WEIGHT", "FLAG"}


if __name__ == "__main__":
    pytest.main(["-v", "-s", __file__])
