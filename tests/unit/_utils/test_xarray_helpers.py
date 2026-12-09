import numpy as np
import xarray as xr

from xradio._utils.xarray_helpers import datatree_from_datasets


def test_datatree_from_datasets():
    """The tree of the datasets of its nodes equals DataTree.from_dict of
    them (nodes, order, inherited coordinates left out of the children),
    with new nodes and variables: the datasets are left as they are."""
    root = xr.Dataset(attrs={"type": "processing_set"})
    ms = xr.Dataset(
        {"VISIBILITY": (("time", "frequency"), np.ones((2, 3)))},
        coords={"time": [0.0, 1.0], "frequency": [1.0, 2.0, 3.0]},
        attrs={"type": "visibility"},
    )
    pointing = xr.Dataset(
        {"POINTING_BEAM": ("time", [5.0, 6.0])},
        coords={"time": [0.0, 1.0]},
        attrs={"type": "pointing"},
    )
    antenna = xr.Dataset({"ANTENNA_POSITION": ("antenna_name", [1.0])})
    datasets = {
        "/": root,
        "/ms_1": ms,
        "/ms_1/pointing_xds": pointing,
        "/ms_1/antenna_xds": antenna,
        "/ms_0": ms,
    }
    tree = datatree_from_datasets(datasets, name="ps")
    expected = xr.DataTree.from_dict(datasets, name="ps")
    xr.testing.assert_identical(tree, expected)
    assert [node.path for node in tree.subtree] == [
        node.path for node in expected.subtree
    ]
    for node, expected_node in zip(tree.subtree, expected.subtree, strict=True):
        xr.testing.assert_identical(
            node.to_dataset(inherit=False), expected_node.to_dataset(inherit=False)
        )
    assert "time" not in tree["ms_1/pointing_xds"].to_dataset(inherit=False).coords
    assert "time" in pointing.coords and "time" in pointing.indexes
    tree["ms_1"].attrs["type"] = "changed"
    tree["ms_0/VISIBILITY"].attrs["units"] = "Jy"
    assert ms.attrs["type"] == "visibility" and ms["VISIBILITY"].attrs == {}
    assert tree["ms_0"].attrs["type"] == "visibility"
