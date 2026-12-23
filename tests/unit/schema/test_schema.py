import dataclasses
import inspect
import itertools
import json
import re
import warnings
from typing import Literal

import dask.array
import numpy
import pytest
import xarray

from xradio.schema.bases import (
    dict_schema,
    xarray_dataarray_schema,
    xarray_dataset_schema,
)
from xradio.schema.check import (
    ExtensionTypeWarning,
    SchemaIssue,
    SchemaIssues,
    _check_value,
    check_array,
    check_dataset,
    check_datatree,
    check_dict,
    check_dimensions,
    is_extension_type,
    register_dataset_type,
    schema_checked,
)
from xradio.schema.dataclass import (
    extract_field_docstrings,
    xarray_dataclass_to_array_schema,
    xarray_dataclass_to_dataset_schema,
    xarray_dataclass_to_dict_schema,
)
from xradio.schema.export import export_schema_json_file, import_schema_json_file
from xradio.schema.metamodel import (
    ArraySchema,
    ArraySchemaRef,
    AttrSchemaRef,
    DatasetSchema,
    DictSchema,
)
from xradio.schema.typing import Attr, Coord, Coordof, Data, Dataof

Dim1 = Literal["coord"]
Dim2 = Literal["coord2"]
Dim3 = Literal["coord3"]


@xarray_dataarray_schema
class _TestArraySchema:
    """
    Docstring of array schema

    Multiple lines!
    """

    data: Data[Dim1, complex]
    """Docstring of data"""
    coord: Coord[Dim1, float]
    """Docstring of coordinate"""
    attr1: Attr[str]
    """Required attribute"""
    attr2: Attr[int] = 123
    """Required attribute with default"""
    attr3: Attr[int] | None = None
    """Optional attribute with default"""


# The equivalent of the above in the meta-model
TEST_ARRAY_SCHEMA = ArraySchema(
    schema_name=__name__ + "._TestArraySchema",
    dimensions=[["coord"]],
    coordinates=[
        ArraySchemaRef(
            schema_name=None,
            name="coord",
            dtypes=[numpy.dtype(float).str],
            dimensions=[["coord"]],
            coordinates=[],
            attributes=[],
            class_docstring=None,
            data_docstring=None,
            optional=False,
            default=None,
            docstring="Docstring of coordinate",
        ),
    ],
    dtypes=[numpy.dtype(complex).str],
    class_docstring="Docstring of array schema\n\nMultiple lines!",
    data_docstring="Docstring of data",
    attributes=[
        AttrSchemaRef(
            name="attr1",
            type="str",
            optional=False,
            default=None,
            docstring="Required attribute",
        ),
        AttrSchemaRef(
            name="attr2",
            type="int",
            optional=False,
            default=123,
            docstring="Required attribute with default",
        ),
        AttrSchemaRef(
            name="attr3",
            type="int",
            optional=True,
            default=None,
            docstring="Optional attribute with default",
        ),
    ],
)


def test_xarray_dataclass_to_array_schema():
    """Ensure that extracting the model from the dataclass is consistent"""

    assert xarray_dataclass_to_array_schema(_TestArraySchema) == TEST_ARRAY_SCHEMA


def test_check_array():
    # Should succeed
    data = numpy.zeros(10, dtype=complex)
    coords = [("coord", numpy.arange(10, dtype=float))]
    attrs = {"attr1": "str", "attr2": 123, "attr3": 345}
    array = xarray.DataArray(data, coords, attrs=attrs)

    # No issues
    issues = check_array(array, TEST_ARRAY_SCHEMA)
    assert not issues
    issues.expect()

    # Check contents
    assert numpy.allclose(array.coord, numpy.arange(10, dtype=float))
    assert numpy.allclose(array.data, numpy.zeros(10, dtype=complex))
    assert set(array.attrs.keys()) == {"attr1", "attr2", "attr3"}
    assert array.attr1 == "str"
    assert array.attr2 == 123
    assert array.attr3 == 345


def test_check_array_dask():
    data = dask.array.zeros(10, dtype=complex)
    coords = [("coord", numpy.arange(10, dtype=float))]
    attrs = {"attr1": "str", "attr2": 123, "attr3": 345}
    array = xarray.DataArray(data, coords, attrs=attrs)
    assert not check_array(array, TEST_ARRAY_SCHEMA)
    assert isinstance(array.data, dask.array.Array)
    numpy.testing.assert_equal(array.compute(), numpy.zeros(10, dtype=complex))


def test_check_array_constructor_array_style():
    # Try by using constructor xarray.DataArray-style
    data = numpy.zeros(10, dtype=complex)
    coords = [("coord", numpy.arange(10, dtype=float))]
    attrs = {"attr1": "str", "attr2": 1234, "attr3": 345}
    array = _TestArraySchema(data=data, coords=coords, attrs=attrs)
    assert isinstance(array, xarray.DataArray)
    check_array(array, TEST_ARRAY_SCHEMA).expect()

    # Check contents
    assert numpy.allclose(array.coord, numpy.arange(10, dtype=float))
    assert numpy.allclose(array.data, numpy.zeros(10, dtype=complex))
    assert set(array.attrs.keys()) == {"attr1", "attr2", "attr3"}
    assert array.attr1 == "str"
    assert array.attr2 == 1234
    assert array.attr3 == 345


def test_check_array_constructor_dataclass_style():
    # Check when passing parameter (dataclass-style)
    array = _TestArraySchema(
        data=numpy.zeros(10, dtype=complex),
        coord=numpy.arange(10, dtype=float),
        attr1="str",
        attr2=1234,
        attr3=345,
    )
    assert isinstance(array, xarray.DataArray)
    check_array(array, TEST_ARRAY_SCHEMA).expect()

    # Check contents
    assert numpy.allclose(array.coord, numpy.arange(10, dtype=float))
    assert numpy.allclose(array.data, numpy.zeros(10, dtype=complex))
    assert set(array.attrs.keys()) == {"attr1", "attr2", "attr3"}
    assert array.attr1 == "str"
    assert array.attr2 == 1234
    assert array.attr3 == 345


def test_check_array_constructor_from_dataarray():
    # Create schema-conformant DataArray
    data = numpy.zeros(10, dtype=complex)
    coords = [("coord", 3 + numpy.arange(10, dtype=float))]
    attrs = {"attr1": "str", "attr2": 1234, "attr3": 345}
    array = xarray.DataArray(data, coords, attrs=attrs)

    # Check that we can create a copy from it using the constructor
    array = _TestArraySchema(array)
    assert isinstance(array, xarray.DataArray)
    check_array(array, TEST_ARRAY_SCHEMA).expect()

    # Check contents
    assert numpy.allclose(array.coord, 3 + numpy.arange(10, dtype=float))
    assert numpy.allclose(array.data, numpy.zeros(10, dtype=complex))
    assert set(array.attrs.keys()) == {"attr1", "attr2", "attr3"}
    assert array.attr1 == "str"
    assert array.attr2 == 1234
    assert array.attr3 == 345


def test_check_array_constructor_from_dataarray_override():
    # Create schema-conformant DataArray
    data = numpy.zeros(10, dtype=complex)
    coords = [("coord", numpy.arange(10, dtype=float))]
    attrs = {"attr1": "str", "attr2": 1234, "attr3": 345}
    array = xarray.DataArray(data, coords, attrs=attrs)

    # Check that we can create a copy form it using constructor,
    # but override attributes and coordinates
    array = _TestArraySchema(
        data=array,
        coords=[("coord", 1 + numpy.arange(10, dtype=float))],
        attrs={"attr1": "strstr", "attr2": 12345},
    )
    assert isinstance(array, xarray.DataArray)
    check_array(array, TEST_ARRAY_SCHEMA).expect()

    # Check contents
    assert numpy.allclose(array.coord, 1 + numpy.arange(10, dtype=float))
    assert numpy.allclose(array.data, numpy.zeros(10, dtype=complex))
    assert set(array.attrs.keys()) == {"attr1", "attr2", "attr3"}
    assert array.attr1 == "strstr"
    assert array.attr2 == 12345
    assert array.attr3 == 345


def test_check_array_constructor_does_not_fill_coords():
    """Test that the constructor does not invent a coordinate that is not given"""
    with pytest.raises(SchemaIssues, match="Required coordinate 'coord' is missing!"):
        _TestArraySchema(data=numpy.zeros(10, dtype=complex), attr1="str", attr2=1234)


def test_check_array_constructor_keeps_dims_of_dataarray():
    """Test that a transposed array is not taken for one in the schema's order"""

    @xarray_dataarray_schema
    class _Plane:
        data: Data[tuple[Literal["x"], Literal["y"]], float]

    plane = xarray.DataArray(numpy.arange(4.0).reshape(2, 2), dims=("x", "y"))
    xarray.testing.assert_identical(_Plane(plane), plane)
    with pytest.raises(SchemaIssues):
        _Plane(plane.transpose())


def test_check_array_constructor_list():
    # Check that we can use lists instead of numpy arrays, and they get
    # converted into numpy arrays of the schema type
    array = _TestArraySchema(
        data=[0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        coord=("coord", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], {"asd": "foo"}),
        attr1="str",
        attr2=1234,
        attr3=345,
    )
    assert isinstance(array, xarray.DataArray)
    check_array(array, TEST_ARRAY_SCHEMA).expect()

    # Check contents
    assert numpy.allclose(array.coord, numpy.arange(10, dtype=float))
    assert numpy.allclose(array.data, numpy.zeros(10, dtype=complex))
    assert set(array.coords.keys()) == {"coord"}
    assert array.coord.attrs.keys() == {"asd"}
    assert array.coord.attrs["asd"] == "foo"
    assert set(array.attrs.keys()) == {"attr1", "attr2", "attr3"}
    assert array.attr1 == "str"
    assert array.attr2 == 1234
    assert array.attr3 == 345


def test_check_array_constructor_defaults():
    # Check when passing parameter (dataclass-style, using positional
    # parameters and defaults)
    array = _TestArraySchema(
        numpy.zeros(10, dtype=complex),
        numpy.arange(10, dtype=float),
        "str",
    )
    assert isinstance(array, xarray.DataArray)
    check_array(array, TEST_ARRAY_SCHEMA).expect()

    # Check contents
    assert numpy.allclose(array.coord, numpy.arange(10, dtype=float))
    assert numpy.allclose(array.data, numpy.zeros(10, dtype=complex))
    assert set(array.attrs.keys()) == {"attr1", "attr2"}
    assert array.attr1 == "str"
    assert array.attr2 == 123


def test_check_array_constructor_mixed():
    # Check when passing parameter (everything)
    array = _TestArraySchema(
        numpy.zeros(10, dtype=complex),
        attr1="str",
        coords={
            "coord": numpy.arange(10, dtype=float),
        },
        attrs={
            "attr2": 123,
        },
    )
    assert isinstance(array, xarray.DataArray)
    check_array(array, TEST_ARRAY_SCHEMA).expect()

    # Check contents
    assert numpy.allclose(array.coord, numpy.arange(10, dtype=float))
    assert numpy.allclose(array.data, numpy.zeros(10, dtype=complex))
    assert set(array.attrs.keys()) == {"attr1", "attr2"}
    assert array.attr1 == "str"
    assert array.attr2 == 123


def test_check_array_dtype_mismatch():
    data_f = numpy.zeros(10, dtype=float)
    coords = [("coord", numpy.arange(10, dtype=float))]
    attrs = {"attr1": "str", "attr2": 123, "attr3": 345}
    results = check_array(
        xarray.DataArray(data_f, coords, attrs=attrs), TEST_ARRAY_SCHEMA
    )
    assert len(results) == 1
    assert results[0].path == [("dtype", None)]
    assert results[0].found == numpy.dtype(float)
    assert results[0].expected == [numpy.dtype(complex)]

    with pytest.raises(SchemaIssues):
        results.expect()


def test_check_array_dtype_mismatch_constructor():
    with pytest.raises(SchemaIssues):
        _TestArraySchema(
            numpy.zeros(10, dtype=float), numpy.arange(10, dtype=float), attr1="str"
        )


def test_check_array_dtype_mismatch_expect():
    data_f = numpy.zeros(10, dtype=float)
    coords = [("coord", numpy.arange(10, dtype=float))]
    attrs = {"attr1": "str", "attr2": 123, "attr3": 345}
    results = check_array(
        xarray.DataArray(data_f, coords, attrs=attrs), TEST_ARRAY_SCHEMA
    )
    assert len(results) == 1
    assert results[0].path == [("dtype", None)]
    assert results[0].found == numpy.dtype(float)
    assert results[0].expected == [numpy.dtype(complex)]


def test_check_array_extra_coord():
    coords2 = [
        ("coord", numpy.arange(10, dtype=float)),
        ("coord2", numpy.arange(1, dtype=float)),
    ]
    data2 = numpy.zeros(10, dtype=complex)[:, numpy.newaxis]
    attrs = {"attr1": "str", "attr2": 123, "attr3": 345}
    results = check_array(
        xarray.DataArray(data2, coords2, attrs=attrs), TEST_ARRAY_SCHEMA
    )
    assert len(results) == 1
    assert results[0].path == [("dims", None)]
    assert results[0].found == ["coord", "coord2"]
    assert results[0].expected == [["coord"]]


def test_check_array_missing_coord():
    data0 = numpy.array(None, dtype=complex)
    attrs = {"attr1": "str", "attr2": 123, "attr3": 345}
    results = check_array(xarray.DataArray(data0, {}, attrs=attrs), TEST_ARRAY_SCHEMA)
    assert len(results) == 2
    assert results[0].path == [("dims", None)]
    assert results[0].found == []
    assert results[0].expected == [["coord"]]
    assert results[1].path == [("coords", "coord")]


def test_check_array_wrong_coord():
    data = numpy.zeros(10, dtype=complex)
    coords3 = [("coord2", numpy.arange(10, dtype=int))]
    attrs = {"attr1": "str", "attr2": 123, "attr3": 345}
    results = check_array(
        xarray.DataArray(data, coords3, attrs=attrs), TEST_ARRAY_SCHEMA
    )
    assert len(results) == 2
    assert results[0].path == [("dims", None)]
    assert results[0].found == [
        "coord2",
    ]
    assert results[0].expected == [["coord"]]
    assert results[1].path == [("coords", "coord")]


def test_check_array_missing_attr():
    data = numpy.zeros(10, dtype=complex)
    coords = [("coord", numpy.arange(10, dtype=float))]
    results = check_array(xarray.DataArray(data, coords), TEST_ARRAY_SCHEMA)
    assert len(results) == 2
    assert results[0].path == [("attrs", "attr1")]
    assert results[1].path == [("attrs", "attr2")]


def test_check_array_extra_attr():
    data = numpy.zeros(10, dtype=complex)
    coords = [("coord", numpy.arange(10, dtype=float))]
    attrs = {"attr1": "str", "attr2": 123, "attr3": 345, "attr4": "asd"}
    array = xarray.DataArray(data, coords, attrs=attrs)
    assert not check_array(array, TEST_ARRAY_SCHEMA)


def test_check_array_optional_attr():
    data = numpy.zeros(10, dtype=complex)
    coords = [("coord", numpy.arange(10, dtype=float))]
    attrs = {"attr1": "str", "attr2": 123}
    array = xarray.DataArray(data, coords, attrs=attrs)
    assert not check_array(array, TEST_ARRAY_SCHEMA)


def test_check_array_wrong_type():
    data = numpy.zeros(10, dtype=complex)
    coords = [("coord", numpy.arange(10, dtype=float))]
    wrong_attrs = {"attr1": 123, "attr2": str, "attr3": 345.0}
    results = check_array(
        xarray.DataArray(data, coords, attrs=wrong_attrs), TEST_ARRAY_SCHEMA
    )
    assert len(results) == 3
    assert results[0].path == [("attrs", "attr1")]
    assert results[0].found is int
    assert results[0].expected == [str]
    assert results[1].path == [("attrs", "attr2")]
    assert results[1].found is type
    assert results[1].expected == [int]
    assert results[2].path == [("attrs", "attr3")]
    assert results[2].found is float
    assert results[2].expected == [int, type(None)]


def test_schema_checked_wrap():
    @schema_checked
    def fn(a: int, b: _TestArraySchema) -> str:
        """Docstring"""

    # Make sure docstring and signature survives (mostly for Sphinx'
    # benefit...)
    assert fn.__doc__ == "Docstring"
    sig = inspect.signature(fn)
    assert sig.parameters["a"].annotation is int
    assert sig.parameters["b"].annotation == _TestArraySchema
    assert sig.return_annotation is str


def test_schema_checked_no_annotation():
    @schema_checked
    def fn(array):
        pass

    # Should be able to pass any parameters
    fn(0)
    fn(None)
    fn(xarray.DataArray(numpy.zeros(10)))


def test_schema_checked_annotation():
    @schema_checked
    def fn(array: _TestArraySchema):
        pass

    data = numpy.zeros(10, dtype=complex)
    coords = [("coord", numpy.arange(10, dtype=float))]
    attrs = {"attr1": "str", "attr2": 123, "attr3": 345}
    array = xarray.DataArray(data, coords, attrs=attrs)
    fn(array)

    data = numpy.zeros(10, dtype=float)
    array = xarray.DataArray(data, coords, attrs=attrs)
    with pytest.raises(SchemaIssues) as exc_info:
        fn(array)
    assert exc_info.value.issues[0].path == [("array", None), ("dtype", None)]

    with pytest.raises(SchemaIssues) as exc_info:
        fn(None)
    assert exc_info.value.issues[0].path == [("array", None)]


def test_schema_checked_annotation_optional():
    @schema_checked
    def fn(array: _TestArraySchema | None):
        pass

    data = numpy.zeros(10, dtype=complex)
    coords = [("coord", numpy.arange(10, dtype=float))]
    attrs = {"attr1": "str", "attr2": 123, "attr3": 345}
    array = xarray.DataArray(data, coords, attrs=attrs)
    fn(array)

    data = numpy.zeros(10, dtype=float)
    array = xarray.DataArray(data, coords, attrs=attrs)
    with pytest.raises(SchemaIssues) as exc_info:
        fn(array)
    assert exc_info.value.issues[0].path == [("array", None), ("dtype", None)]

    # Should succeed
    fn(None)

    # Should fail
    with pytest.raises(SchemaIssues) as exc_info:
        fn(1)
    assert exc_info.value.issues[0].path == [("array", None)]
    assert exc_info.value.issues[0].expected == [xarray.DataArray, type(None)]
    assert exc_info.value.issues[0].found is int


@dict_schema
class _TestDictSchema:
    """
    Docstring of dict schema

    Multiple lines!
    """

    attr1: str
    """Required attribute"""
    attr2: int = 123
    """Required attribute with default"""
    attr3: int | None = None
    """Optional attribute with default"""


# The equivalent of the above in the meta-model
TEST_DICT_SCHEMA = DictSchema(
    schema_name=__name__ + "._TestDictSchema",
    class_docstring="Docstring of dict schema\n\nMultiple lines!",
    attributes=[
        AttrSchemaRef(
            name="attr1",
            type="str",
            optional=False,
            default=None,
            docstring="Required attribute",
        ),
        AttrSchemaRef(
            name="attr2",
            type="int",
            optional=False,
            default=123,
            docstring="Required attribute with default",
        ),
        AttrSchemaRef(
            name="attr3",
            type="int",
            optional=True,
            default=None,
            docstring="Optional attribute with default",
        ),
    ],
)


def test_xarray_dataclass_to_dict_schema():
    """Ensure that extracting the model from the dataclass is consistent"""

    assert xarray_dataclass_to_dict_schema(_TestDictSchema) == TEST_DICT_SCHEMA


def test_check_dict():
    # Should succeed
    data = {"attr1": "asd", "attr2": 234, "attr3": 345}
    issues = check_dict(data, TEST_DICT_SCHEMA)
    assert not issues
    issues.expect()


def test_check_dict_optional():
    # Should succeed
    data = {"attr1": "asd", "attr2": 234}
    issues = check_dict(data, TEST_DICT_SCHEMA)
    assert not issues
    issues.expect()


def test_check_dict_constructor():
    # Should succeed
    data = _TestDictSchema(attr1="asd", attr2=234, attr3=345)
    assert isinstance(data, dict)
    issues = check_dict(data, TEST_DICT_SCHEMA)
    issues.expect()

    # Check that data is correct
    assert data == {"attr1": "asd", "attr2": 234, "attr3": 345}


def test_check_dict_constructor_defaults():
    # Should succeed
    data = _TestDictSchema(attr1="asd")
    assert isinstance(data, dict)
    issues = check_dict(data, TEST_DICT_SCHEMA)
    issues.expect()

    # Check that data is correct
    assert data == {"attr1": "asd", "attr2": 123, "attr3": None}


def test_check_dict_typ():
    # Should succeed
    data = {"attr1": "asd", "attr2": "foo"}
    results = check_dict(data, TEST_DICT_SCHEMA)
    assert len(results) == 1
    assert results[0].path == [("", "attr2")]
    assert results[0].found is str
    assert results[0].expected == [int]

    with pytest.raises(SchemaIssues):
        results.expect()


def test_check_dict_missing():
    # Should succeed
    data = {"attr1": "asd"}
    results = check_dict(data, TEST_DICT_SCHEMA)
    assert len(results) == 1
    assert results[0].path == [("", "attr2")]
    assert results[0].found is None
    assert results[0].expected == ["int"]

    with pytest.raises(SchemaIssues):
        results.expect()


@xarray_dataarray_schema
class _TestDatasetSchemaCoord:
    """
    Docstring of array schema for coordinate
    """

    data: Data[Dim1, float]
    """Docstring of coordinate data"""
    attr1: Attr[str]
    """Required attribute"""
    attr2: Attr[int] = 123
    """Required attribute with default"""
    attr3: Attr[int] | None = None
    """Optional attribute with default"""


@xarray_dataset_schema
class _TestDatasetSchema:
    """
    Docstring of dataset schema

    Again multiple lines!
    """

    coord: Coordof[_TestDatasetSchemaCoord]
    """Docstring of coordinate"""
    coord2: Coord[Dim2, int] | None
    """Docstring of second coordinate"""
    data_var: Dataof[_TestArraySchema]
    """Docstring of external data variable"""
    data_var_simple: Data[Dim2, numpy.float32] | None
    """Docstring of simple optional data variable"""
    attr1: Attr[str]
    """Required attribute"""
    attr2: Attr[int] = 123
    """Required attribute with default"""
    attr3: Attr[int] | None = None
    """Optional attribute with default"""


def _dataclass_to_dict(obj, ignore=()):
    return {
        f.name: getattr(obj, f.name)
        for f in dataclasses.fields(type(obj))
        if f.name not in ignore
    }


# The equivalent of the above in the meta-model
TEST_DATASET_SCHEMA = DatasetSchema(
    schema_name=__name__ + "._TestDatasetSchema",
    dimensions=[["coord"]],
    optional_dimensions=["coord2"],
    coordinates=[
        ArraySchemaRef(
            schema_name=__name__ + "._TestDatasetSchemaCoord",
            name="coord",
            dtypes=[numpy.dtype(float).str],
            dimensions=[["coord"]],
            optional=False,
            default=None,
            docstring="Docstring of coordinate",
            coordinates=[],
            attributes=_dataclass_to_dict(TEST_ARRAY_SCHEMA)["attributes"],
            class_docstring="Docstring of array schema for coordinate",
            data_docstring="Docstring of coordinate data",
        ),
        ArraySchemaRef(
            schema_name=None,
            name="coord2",
            dtypes=[numpy.dtype(int).str],
            dimensions=[["coord2"]],
            coordinates=[],
            attributes=[],
            class_docstring=None,
            data_docstring=None,
            optional=True,
            default=None,
            docstring="Docstring of second coordinate",
        ),
    ],
    data_vars=[
        ArraySchemaRef(
            name="data_var",
            optional=False,
            default=None,
            docstring="Docstring of external data variable",
            **_dataclass_to_dict(TEST_ARRAY_SCHEMA),
        ),
        ArraySchemaRef(
            schema_name=None,
            name="data_var_simple",
            dtypes=[numpy.dtype(numpy.float32).str],
            dimensions=[["coord2"]],
            coordinates=[],
            attributes=[],
            class_docstring=None,
            data_docstring=None,
            optional=True,
            default=None,
            docstring="Docstring of simple optional data variable",
        ),
    ],
    attributes=[
        AttrSchemaRef(
            name="attr1",
            type="str",
            optional=False,
            default=None,
            docstring="Required attribute",
        ),
        AttrSchemaRef(
            name="attr2",
            type="int",
            optional=False,
            default=123,
            docstring="Required attribute with default",
        ),
        AttrSchemaRef(
            name="attr3",
            type="int",
            optional=True,
            default=None,
            docstring="Optional attribute with default",
        ),
    ],
    class_docstring="Docstring of dataset schema\n\nAgain multiple lines!",
)


def test_xarray_dataclass_to_dataset_schema():
    assert xarray_dataclass_to_dataset_schema(_TestDatasetSchema) == TEST_DATASET_SCHEMA


@xarray_dataarray_schema
class _TestArraySubSchema(_TestArraySchema):
    """Docstring of array subschema"""

    attr3: Attr[int]
    """Optional attribute redeclared as required"""
    attr4: Attr[str] | None = None
    """New optional attribute"""


@xarray_dataset_schema
class _TestDatasetSubSchema(_TestDatasetSchema):
    """Docstring of dataset subschema"""

    attr4: Attr[str] | None = None
    """New optional attribute"""


@dict_schema
class _TestDictSubSchema(_TestDictSchema):
    """Docstring of dict subschema"""

    attr4: str | None = None
    """New optional attribute"""


def test_array_schema_of_subclass():
    """A schema subclass gets its own schema, the base keeps its schema"""

    schema = xarray_dataclass_to_array_schema(_TestArraySubSchema)
    assert schema is not xarray_dataclass_to_array_schema(_TestArraySchema)
    assert schema.schema_name == __name__ + "._TestArraySubSchema"
    assert schema.class_docstring == "Docstring of array subschema"
    assert [attr.name for attr in schema.attributes] == [
        "attr1",
        "attr2",
        "attr3",
        "attr4",
    ]
    assert xarray_dataclass_to_array_schema(_TestArraySchema) == TEST_ARRAY_SCHEMA


def test_array_schema_of_subclass_docstrings():
    """Field docstrings are read through the base classes"""

    schema = xarray_dataclass_to_array_schema(_TestArraySubSchema)
    assert schema.data_docstring == "Docstring of data"
    assert [coord.docstring for coord in schema.coordinates] == [
        "Docstring of coordinate"
    ]
    assert {attr.name: attr.docstring for attr in schema.attributes} == {
        "attr1": "Required attribute",
        "attr2": "Required attribute with default",
        "attr3": "Optional attribute redeclared as required",
        "attr4": "New optional attribute",
    }


def test_array_schema_of_subclass_redeclared_required():
    """An optional base field redeclared without a default is required"""

    sub = xarray_dataclass_to_array_schema(_TestArraySubSchema)
    assert {a.name: a.optional for a in sub.attributes}["attr3"] is False
    assert {a.name: a.optional for a in TEST_ARRAY_SCHEMA.attributes}["attr3"] is True

    array = _TestArraySchema(data=[1j], coord=[0.5], attr1="a")
    assert not check_array(array, _TestArraySchema)
    issues = check_array(array, _TestArraySubSchema)
    assert [issue.path for issue in issues] == [[("attrs", "attr3")]]


def test_array_constructor_of_subclass():
    """The constructor of a subclass applies the subclass schema"""

    array = _TestArraySubSchema(data=[1j], coord=[0.5], attr1="a", attr3=1, attr4="new")
    assert array.attrs == {"attr1": "a", "attr2": 123, "attr3": 1, "attr4": "new"}
    with pytest.raises(SchemaIssues):
        _TestArraySubSchema(data=[1j], coord=[0.5], attr1="a")


def test_dataset_schema_of_subclass():
    """Same for dataset schemas: own schema, inherited docstrings"""

    schema = xarray_dataclass_to_dataset_schema(_TestDatasetSubSchema)
    assert schema is not xarray_dataclass_to_dataset_schema(_TestDatasetSchema)
    assert schema.schema_name == __name__ + "._TestDatasetSubSchema"
    assert schema.class_docstring == "Docstring of dataset subschema"
    assert schema.dimensions == TEST_DATASET_SCHEMA.dimensions
    assert schema.optional_dimensions == TEST_DATASET_SCHEMA.optional_dimensions
    assert schema.coordinates == TEST_DATASET_SCHEMA.coordinates
    assert schema.data_vars == TEST_DATASET_SCHEMA.data_vars
    assert schema.attributes[:-1] == TEST_DATASET_SCHEMA.attributes
    assert schema.attributes[-1].name == "attr4"
    assert schema.attributes[-1].docstring == "New optional attribute"
    assert xarray_dataclass_to_dataset_schema(_TestDatasetSchema) == TEST_DATASET_SCHEMA


def test_dict_schema_of_subclass():
    """Same for dict schemas: own schema, inherited docstrings"""

    schema = xarray_dataclass_to_dict_schema(_TestDictSubSchema)
    assert schema is not xarray_dataclass_to_dict_schema(_TestDictSchema)
    assert schema.schema_name == __name__ + "._TestDictSubSchema"
    assert schema.class_docstring == "Docstring of dict subschema"
    assert schema.attributes[:-1] == TEST_DICT_SCHEMA.attributes
    assert schema.attributes[-1].name == "attr4"
    assert schema.attributes[-1].docstring == "New optional attribute"
    assert not check_dict({"attr1": "a", "attr2": 1, "attr4": "x"}, _TestDictSubSchema)
    assert check_dict({"attr1": "a", "attr2": 1, "attr4": 1}, _TestDictSubSchema)
    assert xarray_dataclass_to_dict_schema(_TestDictSchema) == TEST_DICT_SCHEMA


class _PlainMixin:
    """Not a dataclass: contributes no fields, so no docstrings"""

    plain: str = "x"
    """Docstring of a non-field"""


@dict_schema
class _TestDictSubSchemaRedeclared(_PlainMixin, _TestDictSchema):
    """Redeclares fields with and without docstrings"""

    attr1: str
    """New docstring of attr1"""
    attr2: int = 456


def test_extract_field_docstrings_through_bases():
    """A derived docstring wins, a redeclaration without docstring keeps the
    base docstring, and classes that are not dataclasses are skipped"""

    assert extract_field_docstrings(_TestDictSubSchemaRedeclared) == {
        "attr1": "New docstring of attr1",
        "attr2": "Required attribute with default",
        "attr3": "Optional attribute with default",
    }
    schema = xarray_dataclass_to_dict_schema(_TestDictSubSchemaRedeclared)
    assert [(a.name, a.default) for a in schema.attributes] == [
        ("attr1", None),
        ("attr2", 456),
        ("attr3", None),
    ]


@xarray_dataarray_schema
class _TestKwOnlyBase:
    """Base whose attributes are keyword-only"""

    data: Data[Dim1, float]
    """Docstring of base data"""
    _: dataclasses.KW_ONLY
    attr1: Attr[str] = "a"
    """Defaulted base attribute"""


@xarray_dataarray_schema
class _TestKwOnlySub(_TestKwOnlyBase):
    """Subclass adding a required attribute after defaulted base attributes"""

    attr2: Attr[str]
    """Required subclass attribute"""


def test_keyword_only_base_attributes():
    """data stays positional, defaulted base attributes are keyword-only"""

    params = inspect.signature(_TestKwOnlySub.__init__).parameters
    assert params["data"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert params["attr2"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert params["attr1"].kind is inspect.Parameter.KEYWORD_ONLY
    schema = xarray_dataclass_to_array_schema(_TestKwOnlySub)
    assert [a.name for a in schema.attributes] == ["attr1", "attr2"]
    array = _TestKwOnlySub([1.0], attr2="b")
    assert array.attrs == {"attr1": "a", "attr2": "b"}
    assert not check_array(array, _TestKwOnlySub)


@dataclasses.dataclass(init=True, repr=False, eq=False, frozen=True)
class _TestUndecoratedBase:
    """Undecorated frozen dataclass base, like the shared bases of xradio.schema"""

    data: Data[Dim1, float]
    """Docstring of base data"""
    _: dataclasses.KW_ONLY
    attr1: Attr[str] | None = None
    """Docstring of base attribute"""


@xarray_dataarray_schema
class _TestUndecoratedBaseSub(_TestUndecoratedBase):
    """Subclass of an undecorated base"""

    attr2: Attr[str]
    """Required subclass attribute"""
    _: dataclasses.KW_ONLY
    attr1: Attr[str] = "a"


def test_schema_of_undecorated_base_subclass():
    """A schema subclass of an undecorated frozen dataclass takes over its
    fields and docstrings, base fields first; a redeclaration keeps the
    position and docstring of the base field"""

    schema = xarray_dataclass_to_array_schema(_TestUndecoratedBaseSub)
    assert schema.schema_name == __name__ + "._TestUndecoratedBaseSub"
    assert schema.data_docstring == "Docstring of base data"
    assert [
        (a.name, a.optional, a.default, a.docstring) for a in schema.attributes
    ] == [
        ("attr1", False, "a", "Docstring of base attribute"),
        ("attr2", False, None, "Required subclass attribute"),
    ]
    params = inspect.signature(_TestUndecoratedBaseSub.__init__).parameters
    assert [(name, p.kind.name) for name, p in params.items() if name != "self"] == [
        ("data", "POSITIONAL_OR_KEYWORD"),
        ("attr2", "POSITIONAL_OR_KEYWORD"),
        ("attr1", "KEYWORD_ONLY"),
    ]
    array = _TestUndecoratedBaseSub([1.0], attr2="b")
    assert array.attrs == {"attr1": "a", "attr2": "b"}


class _TestArraySubSchemaNotDecorated(_TestArraySchema):
    """Array subschema that is not decorated"""

    attr1: Attr[Literal["sub"]]


class _TestDictSubSchemaNotDecorated(_TestDictSchema):
    pass


@dict_schema
class _TestDictWithNotDecoratedFields:
    """Fields annotated with schema subclasses that are not decorated"""

    da: _TestArraySubSchemaNotDecorated
    dct: _TestDictSubSchemaNotDecorated


def test_schema_of_not_decorated_subclass():
    """A schema subclass without a decorator of its own gets its own schema,
    the same through a field annotation (looked up first, when the dict
    schema above was decorated) as through check_array or its constructor.
    Without a docstring of its own, it inherits the class docstring"""

    fields = {
        attr.name: attr
        for attr in xarray_dataclass_to_dict_schema(
            _TestDictWithNotDecoratedFields
        ).attributes
    }
    array_schema = xarray_dataclass_to_array_schema(_TestArraySubSchemaNotDecorated)
    assert fields["da"].array_schema is array_schema
    assert array_schema.schema_name == __name__ + "._TestArraySubSchemaNotDecorated"
    assert array_schema.class_docstring == "Array subschema that is not decorated"
    dct_schema = xarray_dataclass_to_dict_schema(_TestDictSubSchemaNotDecorated)
    assert fields["dct"].dict_schema is dct_schema
    assert dct_schema.class_docstring == TEST_DICT_SCHEMA.class_docstring

    array = _TestArraySchema(data=[1j], coord=[0.5], attr1="a")
    issues = check_array(array, _TestArraySubSchemaNotDecorated)
    assert [issue.path for issue in issues] == [[("attrs", "attr1")]]
    issues = check_dict(
        {"da": array, "dct": {"attr1": "a", "attr2": 1}},
        _TestDictWithNotDecoratedFields,
    )
    assert [issue.path[-1] for issue in issues] == [("attrs", "attr1")]
    array = _TestArraySubSchemaNotDecorated(data=[1j], coord=[0.5], attr1="sub")
    assert not check_array(array, _TestArraySubSchemaNotDecorated)


def test_check_dataset_constructor_dataset_style():
    """Test typical way to construct xarray.Dataset - using tuples"""

    attrs = {"attr1": "str", "attr2": 12345, "attr3": 345}
    coords = {
        "coord": xarray.DataArray(
            numpy.arange(10, dtype=float), dims=("coord",), attrs=attrs
        ),
        "coord2": numpy.arange(5, dtype=int),
    }
    data_vars = {
        "data_var": ("coord", dask.array.zeros(10, dtype=complex), attrs),
        "data_var_simple": ("coord2", dask.array.zeros(5, dtype=numpy.float32)),
    }

    # Use constructor
    dataset = _TestDatasetSchema(data_vars=data_vars, coords=coords, attrs=attrs)
    issues = check_dataset(dataset, TEST_DATASET_SCHEMA)
    assert not issues
    assert isinstance(dataset["data_var"].data, dask.array.Array)
    assert isinstance(dataset["data_var_simple"].data, dask.array.Array)
    numpy.testing.assert_equal(
        dataset["data_var"].compute(), numpy.zeros(10, dtype=complex)
    )
    numpy.testing.assert_equal(
        dataset["data_var_simple"].compute(), numpy.zeros(5, dtype=numpy.float32)
    )
    assert dataset.attrs == attrs


def test_check_dataset_constructor_dataset_style_variable():
    """Same as above, but passing xarray.Variable instead of tuples"""

    attrs = {"attr1": "str", "attr2": 12345, "attr3": 345}
    coords = {
        "coord": xarray.Variable(
            ("coord",), numpy.arange(10, dtype=float), attrs=attrs
        ),
        "coord2": xarray.Variable(("coord2",), numpy.arange(5, dtype=int), attrs=attrs),
    }
    data_vars = {
        "data_var": xarray.Variable(
            "coord", dask.array.zeros(10, dtype=complex), attrs
        ),
        "data_var_simple": xarray.Variable(
            "coord2", dask.array.zeros(5, dtype=numpy.float32)
        ),
    }

    # Use constructor
    dataset = _TestDatasetSchema(data_vars=data_vars, coords=coords, attrs=attrs)
    issues = check_dataset(dataset, TEST_DATASET_SCHEMA)
    assert not issues
    assert isinstance(dataset["data_var"].data, dask.array.Array)
    assert isinstance(dataset["data_var_simple"].data, dask.array.Array)
    numpy.testing.assert_equal(
        dataset["data_var"].compute(), numpy.zeros(10, dtype=complex)
    )
    numpy.testing.assert_equal(
        dataset["data_var_simple"].compute(), numpy.zeros(5, dtype=numpy.float32)
    )
    assert dataset.attrs == attrs


def test_check_dataset_constructor_dataclass_style():
    """Test that we can pass named parameters to the constructor"""

    # Use constructor
    attrs = {"attr1": "str", "attr2": 123, "attr3": 345}
    dataset = _TestDatasetSchema(
        data_var=_TestArraySchema(
            dask.array.zeros(10, dtype=complex),
            dims=("coord",),
            coord=xarray.DataArray(
                numpy.arange(10, dtype=float), dims=("coord",), attrs=attrs
            ),
            attrs=attrs,
        ),
        data_var_simple=("coord2", dask.array.zeros(5, dtype=numpy.float32)),
        coord=xarray.DataArray(
            numpy.arange(10, dtype=float), dims=("coord",), attrs=attrs
        ),
        coord2=numpy.arange(5, dtype=int),
        attr1="str",
        attr2=123,
        attr3=345,
    )
    issues = check_dataset(dataset, TEST_DATASET_SCHEMA)
    assert not issues
    assert isinstance(dataset["data_var"].data, dask.array.Array)
    assert isinstance(dataset["data_var_simple"].data, dask.array.Array)
    numpy.testing.assert_equal(
        dataset["data_var"].compute(), numpy.zeros(10, dtype=complex)
    )
    numpy.testing.assert_equal(
        dataset["data_var_simple"].compute(), numpy.zeros(5, dtype=numpy.float32)
    )


def test_constructors_do_not_change_the_dictionaries_of_the_caller():
    """Test that one dictionary can be used for several arrays and datasets"""

    @xarray_dataarray_schema
    class _Line:
        data: Data[Literal["x"], float]
        x: Coord[Literal["x"], float]

    @xarray_dataset_schema
    class _Lines:
        LINE: Dataof[_Line]
        x: Coord[Literal["x"], float]
        name: Attr[str]

    coords, data_vars, attrs = {}, {}, {"note": "common"}
    for x in ([1.0, 2.0], [3.0, 4.0]):
        line = xarray.DataArray([0.0, 0.0], {"x": x}, ("x",))
        line = _Line(line, coords=coords, attrs=attrs)
        numpy.testing.assert_array_equal(line.x, x)
        parameters = {"coords": coords, "data_vars": data_vars, "attrs": attrs}
        lines = _Lines(LINE=line, x=x, name="a", **parameters)
        numpy.testing.assert_array_equal(lines.x, x)
    assert (coords, data_vars, attrs) == ({}, {}, {"note": "common"})


def test_check_dataset_constructor_compares_the_coordinates_of_a_dataarray():
    """Test that a data array in another order is not taken for one in order"""

    @xarray_dataset_schema
    class _Lines:
        LINE: Data[Literal["x"], float]
        x: Coord[Literal["x"], float]

    line = xarray.DataArray([1.0, 2.0], {"x": [3.0, 4.0]}, ("x",))
    numpy.testing.assert_array_equal(_Lines(LINE=line, x=[3.0, 4.0]).LINE, line)
    with pytest.raises(ValueError, match="LINE and the dataset have different coord"):
        _Lines(LINE=line[::-1], x=[3.0, 4.0])


def test_check_dataset_constructor_does_not_fill_coords():
    """Test that the constructor leaves a coordinate that is not given out"""

    attrs = {"attr1": "str", "attr2": 123, "attr3": 345}
    dataset = _TestDatasetSchema(
        data_var=_TestArraySchema(
            dask.array.zeros(10, dtype=complex),
            dims=("coord",),
            coord=xarray.DataArray(
                numpy.arange(10, dtype=float), dims=("coord",), attrs=attrs
            ),
            attrs=attrs,
        ),
        coord=xarray.DataArray(
            numpy.arange(10, dtype=float), dims=("coord",), attrs=attrs
        ),
        data_var_simple=("coord2", dask.array.zeros(25, dtype=numpy.float32)),
        attr1="str",
        attr2=123,
        attr3=345,
    )
    issues = check_dataset(dataset, TEST_DATASET_SCHEMA)
    assert not issues
    assert isinstance(dataset["data_var"].data, dask.array.Array)
    assert isinstance(dataset["data_var_simple"].data, dask.array.Array)
    assert dataset.sizes["coord2"] == 25
    assert "coord2" not in dataset.coords


@pytest.mark.parametrize("values", [1.0, numpy.zeros((2, 3))])
def test_check_dataset_constructor_wrong_number_of_dimensions(values):
    """The message gives the number of dimensions and those of the schema"""
    message = rf"shape has {numpy.ndim(values)} dimensions, expected \[coord2\]!"
    with pytest.raises(ValueError, match=message):
        _TestDatasetSchema(data_var_simple=values)


def test_check_dataset_required_coord_without_values():
    """A dimension without coordinate, which xarray presents as an integer
    range, is not a required coordinate"""

    @xarray_dataset_schema
    class _IntCoordDataset:
        index: Coord[Literal["index"], int]
        values: Data[Literal["index"], float]

    dataset = xarray.Dataset({"values": ("index", numpy.zeros(3))})
    (issue,) = check_dataset(dataset, _IntCoordDataset)
    assert issue.path == [("coords", "index")]
    assert issue.message == "Required coordinate 'index' is missing!"
    with pytest.raises(SchemaIssues, match="Required coordinate 'index'"):
        _IntCoordDataset(values=numpy.zeros(3))
    assert not check_dataset(
        dataset.assign_coords(index=numpy.arange(3)), _IntCoordDataset
    )


def test_check_dataset():
    attrs = {"attr1": "str", "attr2": 123, "attr3": 345}
    coords = {
        "coord": xarray.DataArray(
            numpy.arange(10, dtype=float), dims=("coord",), attrs=attrs
        ),
        "coord2": numpy.arange(5, dtype=int),
    }
    data_vars = {
        "data_var": ("coord", numpy.zeros(10, dtype=complex), attrs),
        "data_var_simple": ("coord2", numpy.zeros(5, dtype=numpy.float32)),
    }
    dataset = xarray.Dataset(data_vars, coords, attrs)
    issues = check_dataset(dataset, TEST_DATASET_SCHEMA)
    assert not issues
    numpy.testing.assert_equal(dataset["data_var"], numpy.zeros(10, dtype=complex))
    numpy.testing.assert_equal(
        dataset["data_var_simple"], numpy.zeros(5, dtype=numpy.float32)
    )


def test_check_dataset_wrong_dim_order():
    attrs = {"attr1": "str", "attr2": 123, "attr3": 345}
    coords = {
        "coord2": numpy.arange(5, dtype=int),
        "coord": xarray.DataArray(
            numpy.arange(10, dtype=float), dims=("coord",), attrs=attrs
        ),
    }
    data_vars = {
        "data_var_simple": (("coord2",), numpy.ones(5, dtype=numpy.float32)),
        "data_var": (("coord",), numpy.zeros(10, dtype=complex), attrs),
    }
    dataset = xarray.Dataset(data_vars, coords, attrs)
    issues = check_dataset(dataset, TEST_DATASET_SCHEMA)
    assert not issues


def test_check_dataset_dtype_mismatch():
    attrs = {"attr1": "str", "attr2": 123, "attr3": 345}
    coords = {
        "coord": xarray.DataArray(
            numpy.arange(10, dtype=float), dims=("coord",), attrs=attrs
        ),
        "coord2": numpy.arange(5, dtype=float),
    }
    data_vars = {
        "data_var_simple": (("coord2",), numpy.ones(5, dtype=float)),
        "data_var": (("coord",), numpy.zeros(10, dtype=complex), attrs),
    }
    dataset = xarray.Dataset(data_vars, coords, attrs)
    issues = check_dataset(dataset, TEST_DATASET_SCHEMA)
    assert len(issues) == 2
    assert issues[0].path == [("coords", "coord2"), ("dtype", None)]
    assert issues[0].expected == [numpy.dtype(int)]
    assert issues[0].found == numpy.dtype(float)
    assert issues[1].path == [("data_vars", "data_var_simple"), ("dtype", None)]
    assert issues[1].expected == [numpy.dtype(numpy.float32).str]
    assert issues[1].found == numpy.dtype(float)


def test_check_dataset_wrong_dim():
    attrs = {"attr1": "str", "attr2": 123, "attr3": 345}
    coords = {
        "coord2": numpy.arange(5, dtype=int),
        "coord": xarray.DataArray(
            numpy.arange(10, dtype=float), dims=("coord",), attrs=attrs
        ),
    }
    data_vars = {
        "data_var_simple": (("coord",), numpy.ones(10, dtype=numpy.float32)),
        "data_var": (("coord",), numpy.zeros(10, dtype=complex), attrs),
    }
    dataset = xarray.Dataset(data_vars, coords, attrs)
    issues = check_dataset(dataset, TEST_DATASET_SCHEMA)
    assert len(issues) == 1
    assert issues[0].path == [("data_vars", "data_var_simple"), ("dims", None)]
    assert issues[0].expected == [
        [
            "coord2",
        ]
    ]
    assert issues[0].found == ["coord"]


def test_check_dataset_extra_datavar():
    attrs = {"attr1": "str", "attr2": 123, "attr3": 345}
    coords = {
        "coord2": numpy.arange(5, dtype=int),
        "coord": xarray.DataArray(
            numpy.arange(10, dtype=float), dims=("coord",), attrs=attrs
        ),
    }
    data_vars = {
        "data_var_simple": (("coord2",), numpy.zeros(5, dtype=numpy.float32)),
        "data_var": (("coord",), numpy.zeros(10, dtype=complex), attrs),
        "extra_data_var": (("coord",), numpy.ones(10, dtype=int), attrs),
    }
    dataset = xarray.Dataset(data_vars, coords, attrs)
    issues = check_dataset(dataset, TEST_DATASET_SCHEMA)
    assert not issues


def test_check_dataset_optional_datavar():
    attrs = {"attr1": "str", "attr2": 123, "attr3": 345}
    coords = {
        "coord": xarray.DataArray(
            numpy.arange(10, dtype=float), dims=("coord",), attrs=attrs
        ),
        "coord2": numpy.arange(5, dtype=int),
    }
    data_vars = {
        "data_var": (("coord",), numpy.zeros(10, dtype=complex), attrs),
    }
    dataset = xarray.Dataset(data_vars, coords, attrs)
    issues = check_dataset(dataset, TEST_DATASET_SCHEMA)
    assert not issues


def test_check_dataset_optional_coordinate():
    attrs = {"attr1": "str", "attr2": 123, "attr3": 345}
    coords = {
        "coord": xarray.DataArray(
            numpy.arange(10, dtype=float), dims=("coord",), attrs=attrs
        ),
    }
    data_vars = {
        "data_var": (("coord",), numpy.zeros(10, dtype=complex), attrs),
    }
    dataset = xarray.Dataset(data_vars, coords, attrs)
    issues = check_dataset(dataset, TEST_DATASET_SCHEMA)
    assert not issues


def test_check_dict_array_attribute():
    # Make array
    data = numpy.zeros(10, dtype=complex)
    coords = [("coord", numpy.arange(10, dtype=float))]
    attrs = {"attr1": "str", "attr2": 123, "attr3": 345}
    array = xarray.DataArray(data, coords, attrs=attrs)

    # Check inside dictionary
    @dict_schema
    class _DictSchema:
        da: _TestArraySchema

    assert not check_dict({"da": array}, _DictSchema)

    array = xarray.DataArray(data, coords)
    assert check_dict({"da": array}, _DictSchema)


def test_check_dict_dict_attribute():
    # Check inside dictionary
    @dict_schema
    class _DictSchema:
        da: _TestDictSchema

    assert not check_dict(
        {"da": {"attr1": "asd", "attr2": 234, "attr3": 345}}, _DictSchema
    )
    assert check_dict({"da": {"attr2": 234, "attr3": 345}}, _DictSchema)


TEST_DATASET_SCHEMA_JSON = {
    "$class": "DatasetSchema",
    "schema_name": "tests.unit.schema.test_schema._TestDatasetSchema",
    "dimensions": [["coord"]],
    "optional_dimensions": ["coord2"],
    "coordinates": [
        {
            "$class": "ArraySchemaRef",
            "schema_name": "tests.unit.schema.test_schema._TestDatasetSchemaCoord",
            "dimensions": [["coord"]],
            "dtypes": ["<f8"],
            "coordinates": [],
            "attributes": [
                {
                    "$class": "AttrSchemaRef",
                    "type": "str",
                    "name": "attr1",
                    "docstring": "Required attribute",
                },
                {
                    "$class": "AttrSchemaRef",
                    "type": "int",
                    "name": "attr2",
                    "default": 123,
                    "docstring": "Required attribute with default",
                },
                {
                    "$class": "AttrSchemaRef",
                    "type": "int",
                    "optional": True,
                    "name": "attr3",
                    "docstring": "Optional attribute with default",
                },
            ],
            "class_docstring": "Docstring of array schema for coordinate",
            "data_docstring": "Docstring of coordinate data",
            "name": "coord",
            "optional": False,
            "docstring": "Docstring of coordinate",
        },
        {
            "$class": "ArraySchemaRef",
            "schema_name": None,
            "dimensions": [["coord2"]],
            "dtypes": ["<i8"],
            "coordinates": [],
            "attributes": [],
            "class_docstring": None,
            "data_docstring": None,
            "name": "coord2",
            "optional": True,
            "docstring": "Docstring of second coordinate",
        },
    ],
    "data_vars": [
        {
            "$class": "ArraySchemaRef",
            "schema_name": "tests.unit.schema.test_schema._TestArraySchema",
            "dimensions": [["coord"]],
            "dtypes": ["<c16"],
            "coordinates": [
                {
                    "$class": "ArraySchemaRef",
                    "schema_name": None,
                    "dimensions": [["coord"]],
                    "dtypes": ["<f8"],
                    "coordinates": [],
                    "attributes": [],
                    "class_docstring": None,
                    "data_docstring": None,
                    "name": "coord",
                    "optional": False,
                    "docstring": "Docstring of coordinate",
                }
            ],
            "attributes": [
                {
                    "$class": "AttrSchemaRef",
                    "type": "str",
                    "name": "attr1",
                    "docstring": "Required attribute",
                },
                {
                    "$class": "AttrSchemaRef",
                    "type": "int",
                    "name": "attr2",
                    "default": 123,
                    "docstring": "Required attribute with default",
                },
                {
                    "$class": "AttrSchemaRef",
                    "type": "int",
                    "optional": True,
                    "name": "attr3",
                    "docstring": "Optional attribute with default",
                },
            ],
            "class_docstring": "Docstring of array schema\n\nMultiple lines!",
            "data_docstring": "Docstring of data",
            "name": "data_var",
            "optional": False,
            "docstring": "Docstring of external data variable",
        },
        {
            "$class": "ArraySchemaRef",
            "schema_name": None,
            "dimensions": [["coord2"]],
            "dtypes": ["<f4"],
            "coordinates": [],
            "attributes": [],
            "class_docstring": None,
            "data_docstring": None,
            "name": "data_var_simple",
            "optional": True,
            "docstring": "Docstring of simple optional data variable",
        },
    ],
    "attributes": [
        {
            "$class": "AttrSchemaRef",
            "type": "str",
            "name": "attr1",
            "docstring": "Required attribute",
        },
        {
            "$class": "AttrSchemaRef",
            "type": "int",
            "name": "attr2",
            "default": 123,
            "docstring": "Required attribute with default",
        },
        {
            "$class": "AttrSchemaRef",
            "type": "int",
            "optional": True,
            "name": "attr3",
            "docstring": "Optional attribute with default",
        },
    ],
    "class_docstring": "Docstring of dataset schema\n\nAgain multiple lines!",
}


def test_schema_export(tmp_path):
    # Export schema
    tmp_fname = tmp_path / "test_dataset_schema.json"
    export_schema_json_file(_TestDatasetSchema, tmp_fname)

    # Check against reference
    with open(tmp_fname, encoding="utf8") as f:
        assert json.load(f) == TEST_DATASET_SCHEMA_JSON

    # Check import round-trip
    schema = import_schema_json_file(tmp_fname)
    assert schema == TEST_DATASET_SCHEMA


# ---------------------------------------------------------------------------
# Module-level fixtures for check.py tests
# ---------------------------------------------------------------------------


@xarray_dataarray_schema
class _TestArray2DSchema:
    """2D test array schema for dimension order testing"""

    data: Data[tuple[Dim1, Dim2], float]
    """2D data"""


@xarray_dataarray_schema
class _TestMultiVersionArray:
    """Array schema for allow_multiple_versions testing"""

    data: Data[Dim1, float]
    """Data"""
    allow_multiple_versions: Attr[bool] | None = True


@xarray_dataset_schema
class _TestDatasetSchemaMultiVersion:
    """Dataset schema with allow_multiple_versions data variable"""

    coord: Coord[Dim1, float]
    """Coordinate"""
    data_var: Dataof[_TestMultiVersionArray]
    """Multi-version data variable"""
    attr1: Attr[str]
    """Required attribute"""


@xarray_dataset_schema
class _TestRegisteredDatasetSchema:
    """Schema for datatree registration testing"""

    coord: Coord[Dim1, float]
    """Coordinate"""
    type: Attr[Literal["test_registered_type"]]
    """Type identifier"""


@dict_schema
class _DictWithDataArrayAttr:
    da: _TestArraySchema


@dict_schema
class _DictWithOptionalDataArrayAttr:
    da: _TestArraySchema | None


@dict_schema
class _DictWithNestedDictAttr:
    nested: _TestDictSchema


@dict_schema
class _DictWithOptionalNestedDictAttr:
    nested: _TestDictSchema | None


@dict_schema
class _DictWithListStrAttr:
    tags: list[str]


@dict_schema
class _DictWithOptionalListStrAttr:
    tags: list[str] | None


@dict_schema
class _DictWithLiteralAttr:
    mode: Literal["fast", "slow"]


# ---------------------------------------------------------------------------
# SchemaIssue.path_str()
# ---------------------------------------------------------------------------


def test_path_str_with_names():
    issue = SchemaIssue(
        path=[("data_vars", "foo"), ("coords", "bar"), ("attrs", "asd")],
        message="test",
    )
    assert issue.path_str() == "data_vars['foo'].coords['bar'].attrs['asd']"


def test_path_str_with_none_ix():
    issue = SchemaIssue(
        path=[("dims", None), ("dtype", None)],
        message="test",
    )
    assert issue.path_str() == "dims.dtype"


def test_path_str_with_empty_string_ix():
    issue = SchemaIssue(
        path=[("", "some_node"), ("attrs", "type")],
        message="test",
    )
    assert issue.path_str() == "['some_node'].attrs['type']"


def test_path_str_mixed():
    issue = SchemaIssue(
        path=[("data_vars", "VISIBILITY"), ("dims", None)],
        message="test",
    )
    assert issue.path_str() == "data_vars['VISIBILITY'].dims"


# ---------------------------------------------------------------------------
# SchemaIssue.__repr__()
# ---------------------------------------------------------------------------


def test_schema_issue_repr_no_expected():
    issue = SchemaIssue(
        path=[("attrs", "attr1")],
        message="Non-optional attribute is missing!",
    )
    result = repr(issue)
    assert "Schema issue with" in result
    assert "Non-optional attribute is missing!" in result
    assert "expected" not in result


def test_schema_issue_repr_with_expected():
    issue = SchemaIssue(
        path=[("dtype", None)],
        message="Wrong numpy dtype",
        found=numpy.dtype(float),
        expected=[numpy.dtype(complex)],
    )
    result = repr(issue)
    assert "expected:" in result
    assert "found:" in result


def test_schema_issue_repr_no_found():
    issue = SchemaIssue(
        path=[("attrs", "attr1")],
        message="Non-optional attribute is missing!",
        expected=["str"],
    )
    result = repr(issue)
    assert "expected:" in result
    assert "found:" not in result


def test_schema_issue_repr_no_expected_but_found():
    issue = SchemaIssue(
        path=[("attrs", "attr1")], message="Value must be positive!", found=-1.0
    )
    assert repr(issue).endswith("Value must be positive! (found: -1.0)")


def test_schema_issue_repr_multiple_expected():
    issue = SchemaIssue(
        path=[("attrs", "attr1")],
        message="Wrong type",
        found=int,
        expected=[str, type(None)],
    )
    result = repr(issue)
    assert " or " in result


# ---------------------------------------------------------------------------
# SchemaIssues.__init__ / __add__ / __str__ / __repr__
# ---------------------------------------------------------------------------


def test_schema_issues_init_copy():
    issue = SchemaIssue(path=[("attrs", "x")], message="missing")
    original = SchemaIssues([issue])
    copy = SchemaIssues(original)
    assert len(copy) == 1
    assert copy.issues == original.issues


def test_schema_issues_add_operator():
    issue1 = SchemaIssue(path=[("attrs", "a")], message="first")
    issue2 = SchemaIssue(path=[("attrs", "b")], message="second")
    combined = SchemaIssues([issue1]) + SchemaIssues([issue2])
    assert len(combined) == 2
    assert combined[0].message == "first"
    assert combined[1].message == "second"


def test_schema_issues_add_no_mutation():
    # __add__ must not mutate either operand
    issue1 = SchemaIssue(path=[("attrs", "a")], message="first")
    issue2 = SchemaIssue(path=[("attrs", "b")], message="second")
    issues_b = SchemaIssues([issue2])
    combined = SchemaIssues([issue1]) + issues_b
    assert len(combined) == 2
    assert len(issues_b) == 1  # right operand unaffected


def test_schema_issues_str_no_issues():
    assert str(SchemaIssues()) == "No schema issues found"


def test_schema_issues_str_with_issues():
    issues = SchemaIssues(
        [SchemaIssue(path=[("attrs", "attr1")], message="missing attribute")]
    )
    result = str(issues)
    assert "missing attribute" in result
    assert result.startswith("\n * ")


def test_schema_issues_repr_empty():
    assert repr(SchemaIssues()).startswith("SchemaIssues(")


def test_schema_issues_repr_with_issues():
    issues = SchemaIssues([SchemaIssue(path=[("attrs", "attr1")], message="missing")])
    result = repr(issues)
    assert result.startswith("SchemaIssues(")
    assert "missing" in result


# ---------------------------------------------------------------------------
# SchemaIssues.expect() with path argument
# ---------------------------------------------------------------------------


def test_schema_issues_expect_prepends_path():
    issue = SchemaIssue(path=[("dtype", None)], message="wrong type")
    issues = SchemaIssues([issue])
    with pytest.raises(SchemaIssues) as exc_info:
        issues.expect(elem="data_vars", ix="VISIBILITY")
    raised = exc_info.value
    assert raised.issues[0].path[0] == ("data_vars", "VISIBILITY")
    assert raised.issues[0].path[1] == ("dtype", None)


def test_schema_issues_expect_empty_no_raise():
    SchemaIssues().expect(elem="data_vars", ix="foo")


# ---------------------------------------------------------------------------
# check_array() type guards
# ---------------------------------------------------------------------------


def test_check_array_non_dataarray():
    with pytest.raises(TypeError, match="check_array: Expected xarray.DataArray"):
        check_array({"not": "a dataarray"}, TEST_ARRAY_SCHEMA)


def test_check_array_dataclass_schema():
    data = numpy.zeros(10, dtype=complex)
    coords = [("coord", numpy.arange(10, dtype=float))]
    attrs = {"attr1": "str", "attr2": 123}
    array = xarray.DataArray(data, coords, attrs=attrs)
    assert not check_array(array, _TestArraySchema)


def test_check_array_invalid_schema():
    array = xarray.DataArray(
        numpy.zeros(10, dtype=complex), [("coord", numpy.arange(10, dtype=float))]
    )
    with pytest.raises(TypeError, match="check_array: Expected ArraySchema"):
        check_array(array, "not_a_schema")


def test_check_array_wrong_dim_order():
    data = numpy.zeros((10, 5), dtype=float)
    coords = [
        ("coord2", numpy.arange(5, dtype=float)),
        ("coord", numpy.arange(10, dtype=float)),
    ]
    array = xarray.DataArray(data.T, dims=("coord2", "coord"), coords=dict(coords))
    issues = check_array(array, _TestArray2DSchema)
    assert len(issues) == 1
    assert issues[0].path == [("dims", None)]
    assert "wrong order" in issues[0].message


# ---------------------------------------------------------------------------
# check_dataset() type guards
# ---------------------------------------------------------------------------


def _make_valid_dataset():
    attrs = {"attr1": "str", "attr2": 123}
    coords = {
        "coord": xarray.DataArray(
            numpy.arange(10, dtype=float), dims=("coord",), attrs=attrs
        ),
    }
    data_vars = {
        "data_var": ("coord", numpy.zeros(10, dtype=complex), attrs),
    }
    return xarray.Dataset(data_vars, coords, attrs)


def test_check_dataset_non_dataset():
    with pytest.raises(TypeError, match="check_dataset: Expected xarray.Dataset"):
        check_dataset({"not": "a dataset"}, TEST_DATASET_SCHEMA)


def test_check_dataset_dataclass_schema():
    assert not check_dataset(_make_valid_dataset(), _TestDatasetSchema)


def test_check_dataset_invalid_schema():
    with pytest.raises(TypeError, match="check_dataset: Expected DatasetSchema"):
        check_dataset(_make_valid_dataset(), "not_a_schema")


# ---------------------------------------------------------------------------
# check_dataset() missing data_var message
# ---------------------------------------------------------------------------


def test_check_dataset_missing_datavar_msg():
    attrs = {"attr1": "str", "attr2": 123}
    coords = {
        "coord": xarray.DataArray(
            numpy.arange(10, dtype=float), dims=("coord",), attrs=attrs
        ),
    }
    issues = check_dataset(xarray.Dataset({}, coords, attrs), TEST_DATASET_SCHEMA)
    assert any(
        "data_var" in issue.message and "have" in issue.message
        for issue in issues.issues
    )


# ---------------------------------------------------------------------------
# check_data_vars() allow_multiple_versions
# ---------------------------------------------------------------------------


def test_check_dataset_multi_version_match():
    attrs = {"attr1": "str"}
    coords = {"coord": numpy.arange(10, dtype=float)}
    data_vars = {
        "data_var_v1": ("coord", numpy.zeros(10, dtype=float)),
        "data_var_v2": ("coord", numpy.ones(10, dtype=float)),
    }
    assert not check_dataset(
        xarray.Dataset(data_vars, coords, attrs), _TestDatasetSchemaMultiVersion
    )


def test_check_dataset_multi_version_no_match():
    attrs = {"attr1": "str"}
    coords = {"coord": numpy.arange(10, dtype=float)}
    data_vars = {"other_var": ("coord", numpy.zeros(10, dtype=float))}
    assert check_dataset(
        xarray.Dataset(data_vars, coords, attrs), _TestDatasetSchemaMultiVersion
    )


# ---------------------------------------------------------------------------
# check_dict() type guards
# ---------------------------------------------------------------------------


def test_check_dict_non_dict():
    with pytest.raises(TypeError, match="check_dict: Expected dictionary"):
        check_dict(["not", "a", "dict"], TEST_DICT_SCHEMA)


def test_check_dict_invalid_schema():
    with pytest.raises(TypeError, match="check_dict: Expected DictSchema"):
        check_dict({"attr1": "val"}, "not_a_schema")


# ---------------------------------------------------------------------------
# check_dimensions() edge cases
# ---------------------------------------------------------------------------


def test_check_dimensions_wrong_order():
    issues = check_dimensions(
        dims=("coord2", "coord"),
        expected=[["coord", "coord2"]],
        check_order=True,
    )
    assert len(issues) == 1
    assert issues[0].path == [("dims", None)]
    assert "wrong order" in issues[0].message
    assert issues[0].found == ["coord2", "coord"]
    assert issues[0].expected == [["coord", "coord2"]]


def test_check_dimensions_correct_order():
    assert not check_dimensions(
        dims=("coord", "coord2"),
        expected=[["coord", "coord2"]],
        check_order=True,
    )


def test_check_dimensions_missing_hint():
    issues = check_dimensions(dims=("coord",), expected=[["coord", "coord2"]])
    assert len(issues) == 1
    assert "Missing dimension" in issues[0].message


def test_check_dimensions_superfluous_hint():
    issues = check_dimensions(
        dims=("coord", "coord2", "extra"), expected=[["coord", "coord2"]]
    )
    assert len(issues) == 1
    assert "Superfluous" in issues[0].message


def test_check_dimensions_replace_hint():
    issues = check_dimensions(
        dims=("coord", "wrong_dim"), expected=[["coord", "coord2"]]
    )
    assert len(issues) == 1
    assert "replace" in issues[0].message


def test_check_dimensions_optional():
    """Optional dimensions may be present in any combination."""
    for dims in [("coord",), ("coord", "opt1"), ("opt2", "coord", "opt1")]:
        assert not check_dimensions(
            dims,
            [["coord"]],
            check_order=False,
            optional_dimensions={"opt1", "opt2"},
        )


def test_check_dimensions_optional_hints():
    """The hints name neither optional nor allowed superfluous dimensions."""
    optional = {"opt1", "opt2"}

    issues = check_dimensions(
        ("opt1",), [["coord"]], check_order=False, optional_dimensions=optional
    )
    assert len(issues) == 1
    assert issues[0].message == "Missing dimension 'coord'!"
    assert issues[0].expected == [["coord"]]
    assert issues[0].found == ["opt1"]

    issues = check_dimensions(
        ("coord", "opt1", "extra"),
        [["coord"]],
        check_order=False,
        optional_dimensions=optional,
    )
    assert issues[0].message == "Superfluous coordinate 'extra'?"

    issues = check_dimensions(
        ("opt2", "extra"), [["coord"]], check_order=False, optional_dimensions=optional
    )
    assert issues[0].message == "Unexpected coordinates, replace 'extra' by 'coord'?"

    assert not check_dimensions(
        ("coord", "opt1", "extra"),
        [["coord"]],
        check_order=False,
        allow_superflous={"extra"},
        optional_dimensions=optional,
    )


def _dataset_schema_classes():
    """The dataset schema classes of the measurement set and image schemas"""
    import xradio.image.schema
    import xradio.measurement_set.schema
    from xradio.schema.bases import is_dataset_schema

    return [
        obj
        for module in (xradio.measurement_set.schema, xradio.image.schema)
        for obj in vars(module).values()
        if is_dataset_schema(obj) and obj.__module__ == module.__name__
    ]


def _sorted_hints(message: str) -> str:
    """A check_dimensions message with the names in each hint sorted (they
    come from sets, so their order is arbitrary)"""
    return re.sub(
        r"'[^']*'(?:,'[^']*')*",
        lambda match: ",".join(sorted(match.group(0).split(","))),
        message,
    )


@pytest.mark.parametrize(
    "schema_class", _dataset_schema_classes(), ids=lambda klass: klass.__name__
)
def test_optional_dimensions_check_like_the_powerset(schema_class):
    """Required plus optional dimensions accept exactly the datasets that the
    powerset of the optional dimensions accepted (DatasetSchema.dimensions
    listed every combination before optional_dimensions), with the same
    issue: every combination of the schema's dimensions and two foreign ones,
    with and without allowed superfluous dimensions."""
    schema = xarray_dataclass_to_dataset_schema(schema_class)
    (required,) = schema.dimensions
    optional = schema.optional_dimensions or []
    assert not set(required) & set(optional)
    assert set(required) | set(optional) == {
        dim
        for array in schema.coordinates + schema.data_vars
        for dims in array.dimensions
        for dim in dims
    }
    powerset = [
        required + list(subset)
        for count in range(len(optional) + 1)
        for subset in itertools.combinations(optional, count)
    ]
    candidates = required + optional + ["foreign1", "foreign2"]
    allow_options = [frozenset(), frozenset({"foreign1"})]
    allow_options += [frozenset(dims[:1]) for dims in (required, optional) if dims]
    for count in range(len(candidates) + 1):
        for dims in itertools.combinations(candidates, count):
            for allow in allow_options:
                old = check_dimensions(
                    dims, powerset, check_order=False, allow_superflous=allow
                )
                new = check_dimensions(
                    dims,
                    schema.dimensions,
                    check_order=False,
                    allow_superflous=allow,
                    optional_dimensions=set(optional),
                )
                assert bool(new) == bool(old), (dims, allow)
                if old:
                    assert len(new) == len(old) == 1
                    assert _sorted_hints(new[0].message) == _sorted_hints(
                        old[0].message
                    )
                    assert (new[0].path, new[0].found) == (old[0].path, old[0].found)


def test_dataset_schema_required_and_optional_dimensions():
    from xradio.image.schema import ImageXds
    from xradio.measurement_set.schema import SpectrumXds, VisibilityXds

    schema = xarray_dataclass_to_dataset_schema(ImageXds)
    # time and frequency are optional, as polynomial dims can take their place
    assert schema.dimensions == [["polarization"]]
    assert schema.optional_dimensions == [
        "time",
        "frequency",
        "time_polynomial",
        "frequency_polynomial",
        "frequency_polynomial_moment",
        "l",
        "m",
        "u",
        "v",
        "beam_params_label",
    ]
    # No optional dimensions: None, which the JSON export omits
    for schema_class in (VisibilityXds, SpectrumXds):
        schema = xarray_dataclass_to_dataset_schema(schema_class)
        assert len(schema.dimensions) == 1
        assert schema.optional_dimensions is None


def test_schema_export_without_optional_dimensions(tmp_path):
    from xradio.measurement_set.schema import VisibilityXds

    export_schema_json_file(VisibilityXds, tmp_path / "schema.json")
    with open(tmp_path / "schema.json", encoding="utf8") as f:
        exported = json.load(f)
    assert "optional_dimensions" not in exported
    assert import_schema_json_file(tmp_path / "schema.json").optional_dimensions is None


def test_powerset_schema_json_still_checks(tmp_path):
    """A schema exported before optional_dimensions, which lists every
    combination of dimensions, still imports and checks datasets as before."""
    schema = xarray_dataclass_to_dataset_schema(_TestDatasetSchema)
    with open(tmp_path / "schema.json", "w", encoding="utf8") as f:
        json.dump(
            {
                **TEST_DATASET_SCHEMA_JSON,
                "dimensions": [["coord"], ["coord", "coord2"]],
                "optional_dimensions": None,
            },
            f,
        )
    old_schema = import_schema_json_file(tmp_path / "schema.json")
    assert old_schema.optional_dimensions is None
    assert old_schema.dimensions == [["coord"], ["coord", "coord2"]]

    attrs = {"attr1": "str", "attr2": 123, "attr3": 345}
    coord = xarray.DataArray(numpy.arange(10.0), dims=("coord",), attrs=attrs)
    dataset = xarray.Dataset(
        {"data_var": (("coord",), numpy.zeros(10, dtype=complex), attrs)},
        {"coord": coord},
        attrs,
    )
    with_coord2 = dataset.assign(
        data_var_simple=(("coord2",), numpy.zeros(5, dtype=numpy.float32))
    ).assign_coords(coord2=numpy.arange(5))
    with_extra = dataset.assign(extra_var=(("extra",), numpy.zeros(2)))
    for xds in (dataset, with_coord2, with_extra):
        old = check_dataset(xds, old_schema)
        new = check_dataset(xds, schema)
        # The same issues, except that a dimension issue expects the
        # required dimensions only, instead of every combination
        assert [(i.path, i.message, i.found) for i in old] == [
            (i.path, i.message, i.found) for i in new
        ]
    assert not check_dataset(with_coord2, old_schema)
    (issue,) = check_dataset(with_extra, old_schema)
    assert issue.expected == [["coord"], ["coord", "coord2"]]
    (issue,) = check_dataset(with_extra, schema)
    assert issue.expected == [["coord"]]


# ---------------------------------------------------------------------------
# _check_value() — dict → DataArray conversion
# ---------------------------------------------------------------------------


def test_check_value_da_from_dict_valid():
    valid_da_dict = {
        "dims": ["coord"],
        "data": list(numpy.zeros(10, dtype=complex)),
        "coords": {"coord": {"dims": ["coord"], "data": list(numpy.arange(10.0))}},
        "attrs": {"attr1": "str", "attr2": 123},
    }
    assert not check_dict({"da": valid_da_dict}, _DictWithDataArrayAttr)


def test_check_value_da_from_dict_value_error():
    assert check_dict({"da": {"dims": ["x"], "data": None}}, _DictWithDataArrayAttr)


def test_check_value_da_from_dict_type_error():
    # Non-string coordinate key triggers TypeError in DataArray.from_dict
    assert check_dict(
        {"da": {"dims": ["x"], "data": [1, 2, 3], "coords": {42: [1, 2, 3]}}},
        _DictWithDataArrayAttr,
    )


def test_check_value_da_non_dataarray():
    issues = check_dict({"da": 42}, _DictWithDataArrayAttr)
    assert issues
    assert any("not an xarray.DataArray" in repr(i) for i in issues.issues)


def test_check_value_optional_da_value_error():
    assert check_dict({"da": {"not_dims": [1, 2, 3]}}, _DictWithOptionalDataArrayAttr)


def test_check_value_optional_da_type_error():
    assert check_dict(
        {"da": {"dims": ["x"], "data": [1, 2, 3], "coords": {42: [1, 2, 3]}}},
        _DictWithOptionalDataArrayAttr,
    )


# ---------------------------------------------------------------------------
# _check_value() — wrong type for dict attribute
# ---------------------------------------------------------------------------


def test_check_value_wrong_type_for_dict():
    issues = check_dict({"nested": "not_a_dict"}, _DictWithNestedDictAttr)
    assert issues
    assert any("not a dictionary" in repr(i) for i in issues.issues)


def test_check_value_optional_wrong_type_dict():
    assert check_dict({"nested": 42}, _DictWithOptionalNestedDictAttr)


# ---------------------------------------------------------------------------
# _check_value() — list[str] type
# ---------------------------------------------------------------------------


def test_check_value_list_str_valid():
    assert not check_dict({"tags": ["alpha", "beta"]}, _DictWithListStrAttr)


def test_check_value_list_str_not_list():
    issues = check_dict({"tags": "not_a_list"}, _DictWithListStrAttr)
    assert issues
    assert any("not a list" in repr(i) for i in issues.issues)


def test_check_value_list_str_not_all_strings():
    issues = check_dict({"tags": ["alpha", 42, "gamma"]}, _DictWithListStrAttr)
    assert issues
    assert any("not a list of strings" in repr(i) for i in issues.issues)


def test_check_value_optional_list_not_list():
    assert check_dict({"tags": 999}, _DictWithOptionalListStrAttr)


def test_check_value_optional_list_not_strings():
    assert check_dict({"tags": ["ok", 123]}, _DictWithOptionalListStrAttr)


# ---------------------------------------------------------------------------
# _check_value() — invalid type name / literal values
# ---------------------------------------------------------------------------


def test_check_value_invalid_type():
    bad_schema = AttrSchemaRef(
        name="x", type="unsupported_type", optional=False, default=None, docstring=None
    )
    with pytest.raises(ValueError, match="Invalid typ_name in schema"):
        _check_value("some_value", bad_schema)


def test_check_value_literal_valid():
    assert not check_dict({"mode": "fast"}, _DictWithLiteralAttr)


def test_check_value_literal_valid_second():
    assert not check_dict({"mode": "slow"}, _DictWithLiteralAttr)


def test_check_value_literal_invalid():
    issues = check_dict({"mode": "medium"}, _DictWithLiteralAttr)
    assert issues
    assert any("Disallowed literal value" in repr(i) for i in issues.issues)
    assert any(
        i.found == "medium" for i in issues.issues if hasattr(i, "found") and i.found
    )


# ---------------------------------------------------------------------------
# register_dataset_type()
# ---------------------------------------------------------------------------


@pytest.fixture()
def isolated_dataset_types(monkeypatch):
    """Replace _DATASET_TYPES with a shallow copy for the duration of the test.

    monkeypatch automatically restores the original dict after each test,
    preventing leakage of test-only registrations into later tests.
    """
    from xradio.schema import check as check_module

    monkeypatch.setattr(
        check_module, "_DATASET_TYPES", dict(check_module._DATASET_TYPES)
    )


def test_register_dataset_type(isolated_dataset_types):
    from xradio.schema import xarray_dataclass_to_dataset_schema
    from xradio.schema.check import _DATASET_TYPES

    schema = xarray_dataclass_to_dataset_schema(_TestRegisteredDatasetSchema)
    register_dataset_type(schema)
    assert "test_registered_type" in _DATASET_TYPES
    assert _DATASET_TYPES["test_registered_type"] is schema


def test_register_dataset_type_no_literal():
    from xradio.schema.metamodel import AttrSchemaRef, DatasetSchema

    schema_no_literal = DatasetSchema(
        schema_name="test_no_literal",
        dimensions=[[]],
        coordinates=[],
        data_vars=[],
        attributes=[
            AttrSchemaRef(
                name="type",
                type="str",
                optional=False,
                default=None,
                docstring=None,
                literal=None,
            )
        ],
        class_docstring=None,
    )
    with pytest.warns(UserWarning, match='Attribute "type" should be a literal'):
        register_dataset_type(schema_no_literal)


def test_dataset_subschema_keeps_registration(isolated_dataset_types):
    from xradio.schema.check import _DATASET_TYPES

    schema = xarray_dataclass_to_dataset_schema(_TestRegisteredDatasetSchema)
    assert _DATASET_TYPES["test_registered_type"] is schema

    # A subclass inheriting "type" does not take over the registration
    @xarray_dataset_schema
    class _Sub(_TestRegisteredDatasetSchema):
        extra: Attr[str]

    assert _DATASET_TYPES["test_registered_type"] is schema
    dataset = xarray.Dataset(
        coords={"coord": numpy.arange(5, dtype=float)},
        attrs={"type": "test_registered_type"},
    )
    assert not check_datatree(xarray.DataTree(dataset=dataset))

    # A subclass declaring its own "type" is registered under it
    @xarray_dataset_schema
    class _SubWithType(_TestRegisteredDatasetSchema):
        type: Attr[Literal["test_registered_subtype"]]

    sub_schema = xarray_dataclass_to_dataset_schema(_SubWithType)
    assert _DATASET_TYPES["test_registered_subtype"] is sub_schema
    assert _DATASET_TYPES["test_registered_type"] is schema


# ---------------------------------------------------------------------------
# check_datatree()
# ---------------------------------------------------------------------------


def test_check_datatree_no_data_nodes():
    assert not check_datatree(xarray.DataTree())


@pytest.mark.parametrize("dataset_type", ["nonexistent_schema_type_xyz", ["antenna"]])
def test_check_datatree_unknown_type(dataset_type):
    dataset = xarray.Dataset(
        {"x": ("coord", numpy.arange(5))}, attrs={"type": dataset_type}
    )
    issues = check_datatree(xarray.DataTree(dataset=dataset))
    assert issues
    assert any("Unknown dataset type" in repr(i) for i in issues.issues)


def test_check_datatree_valid_schema():
    from xradio.schema import xarray_dataclass_to_dataset_schema

    schema = xarray_dataclass_to_dataset_schema(_TestRegisteredDatasetSchema)
    register_dataset_type(schema)
    dataset = xarray.Dataset(
        attrs={"type": "test_registered_type"},
        coords={"coord": numpy.arange(5, dtype=float)},
    )
    assert not check_datatree(xarray.DataTree(dataset=dataset))


def test_check_datatree_missing_type_attr():
    dataset = xarray.Dataset({"x": ("coord", numpy.arange(5))})
    issues = check_datatree(xarray.DataTree(dataset=dataset))
    assert issues
    assert any("Unknown dataset type" in repr(i) for i in issues.issues)


def test_check_datatree_with_parent_dims():
    # Child node has has_data=True, parent is root with coords only.
    # The child's parent reference triggers line 685: parent_dims = set(node.parent.dims).
    # Root node has no 'type' attr → 1 unknown-type issue; child passes schema check.
    from xradio.schema import xarray_dataclass_to_dataset_schema

    schema = xarray_dataclass_to_dataset_schema(_TestRegisteredDatasetSchema)
    register_dataset_type(schema)

    parent_ds = xarray.Dataset(coords={"coord": numpy.arange(5, dtype=float)})
    child_ds = xarray.Dataset(
        data_vars={"values": ("coord", numpy.arange(5, dtype=float))},
        attrs={"type": "test_registered_type"},
        coords={"coord": numpy.arange(5, dtype=float)},
    )
    dt = xarray.DataTree.from_dict({"/": parent_ds, "/child": child_ds})
    issues = check_datatree(dt)
    root_issues = [i for i in issues.issues if i.path == [("", "/")]]
    child_issues = [i for i in issues.issues if i.path != [("", "/")]]
    assert len(root_issues) == 1
    assert "Unknown dataset type" in root_issues[0].message
    assert not child_issues


@pytest.mark.parametrize(
    "typ",
    [
        "extension:gains.quartical",
        "extension:delay.gains.quartical",
        "extension:gains.quartical.sarao.ac.za",
        "extension:gains_v2.quartical2",
    ],
)
def test_is_extension_type_valid(typ):
    assert is_extension_type(typ)


@pytest.mark.parametrize(
    "typ",
    [
        None,
        42,
        "visibility",
        "gains.quartical",
        "extension:",
        "extension:gains",
        "extension:Gains.quartical",
        "extension:gains-v2.quartical",
        "extension:gains..quartical",
        "extension:gains.quartical.",
        "extension:.gains.quartical",
        "extension:2gains.quartical",
        "extension:gains/quartical",
        "extension: gains.quartical",
    ],
)
def test_is_extension_type_invalid(typ):
    assert not is_extension_type(typ)


def test_check_datatree_unregistered_extension_skipped():
    dataset = xarray.Dataset(
        {"x": ("coord", numpy.arange(5))},
        attrs={"type": "extension:gains.quartical"},
    )
    with pytest.warns(ExtensionTypeWarning, match="extension:gains.quartical"):
        assert not check_datatree(xarray.DataTree(dataset=dataset))


def test_check_datatree_registered_extension_no_warning():
    dataset = xarray.Dataset(
        attrs={"type": "extension:registered.xradio_tests"},
        coords={"coord": numpy.arange(5, dtype=float)},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ExtensionTypeWarning)
        assert not check_datatree(xarray.DataTree(dataset=dataset))


def test_check_datatree_malformed_extension():
    dataset = xarray.Dataset(
        {"x": ("coord", numpy.arange(5))},
        attrs={"type": "extension:Gains"},
    )
    issues = check_datatree(xarray.DataTree(dataset=dataset))
    assert len(issues) == 1
    assert "Malformed extension dataset type" in issues[0].message
    assert issues[0].found == "extension:Gains"


@xarray_dataset_schema
class _TestExtensionDatasetSchema:
    """Schema of a registered extension dataset type"""

    coord: Coord[Dim1, float]
    """Coordinate"""
    type: Attr[Literal["extension:registered.xradio_tests"]]
    """Type identifier"""


def test_check_datatree_registered_extension_checked():
    # Conforming
    dataset = xarray.Dataset(
        attrs={"type": "extension:registered.xradio_tests"},
        coords={"coord": numpy.arange(5, dtype=float)},
    )
    assert not check_datatree(xarray.DataTree(dataset=dataset))

    # Wrong coordinate dtype must be reported, not skipped
    dataset = xarray.Dataset(
        attrs={"type": "extension:registered.xradio_tests"},
        coords={"coord": numpy.arange(5, dtype=complex)},
    )
    issues = check_datatree(xarray.DataTree(dataset=dataset))
    assert issues
    assert all(i.path[0] == ("", "/") for i in issues.issues)


def test_check_datatree_extension_children_checked():
    # Children of an unregistered extension node are checked against
    # their own types
    schema = xarray_dataclass_to_dataset_schema(_TestRegisteredDatasetSchema)
    register_dataset_type(schema)

    ext_ds = xarray.Dataset(
        {"x": ("coord", numpy.arange(5))},
        attrs={"type": "extension:gains.quartical"},
    )
    good_ds = xarray.Dataset(
        attrs={"type": "test_registered_type"},
        coords={"coord": numpy.arange(5, dtype=float)},
    )
    unknown_ds = xarray.Dataset(
        {"x": ("coord", numpy.arange(5))},
        attrs={"type": "nonexistent_schema_type_xyz"},
    )
    dt = xarray.DataTree.from_dict(
        {"/ext": ext_ds, "/ext/good": good_ds, "/ext/unknown": unknown_ds}
    )
    with pytest.warns(ExtensionTypeWarning):
        issues = check_datatree(dt)
    assert len(issues) == 1
    assert issues[0].path == [("", "/ext/unknown")]
    assert "Unknown dataset type" in issues[0].message


# ---------------------------------------------------------------------------
# schema_checked() — check_parameters forms
# ---------------------------------------------------------------------------


def test_schema_checked_params_false():
    def fn(array: _TestArraySchema) -> None:
        pass

    fn_checked = schema_checked(fn, check_parameters=False)
    fn_checked("not_a_dataarray")
    fn_checked(None)
    fn_checked(42)


def test_schema_checked_params_iterable():
    def fn(a: int, b: _TestArraySchema) -> None:
        pass

    fn_checked = schema_checked(fn, check_parameters=["b"])

    data = numpy.zeros(10, dtype=complex)
    coords = [("coord", numpy.arange(10, dtype=float))]
    attrs = {"attr1": "str", "attr2": 123}
    array = xarray.DataArray(data, coords, attrs=attrs)

    fn_checked(a="not_int", b=array)  # a unchecked, b valid → passes

    with pytest.raises(SchemaIssues):
        fn_checked(a=1, b="not_an_array")  # b invalid → raises


def test_schema_checked_params_skips_unchecked():
    # When check_parameters=['b'], 'a' is not checked — covers the
    # 'arg not in parameters_to_check → continue' branch (line 726)
    def fn(a: int, b: str) -> None:
        pass

    fn_checked = schema_checked(fn, check_parameters=["b"])
    fn_checked(a="wrong_type_but_not_checked", b="correct_str")


# ---------------------------------------------------------------------------
# check_data_vars() multiple version name matching
# ---------------------------------------------------------------------------


def test_check_dataset_multi_version_boundary_prefix():
    # A version of a data variable is the canonical name itself or the
    # canonical name followed by an underscore separated suffix. Names that
    # merely contain the canonical name (e.g. "prefix_data_var") or continue
    # it without a separator (e.g. "data_varx") must NOT be matched, and so
    # their (wrong) dtype must not be flagged.
    attrs = {"attr1": "str"}
    coords = {"coord": numpy.arange(10, dtype=float)}
    data_vars = {
        "data_var": ("coord", numpy.zeros(10, dtype=float)),
        "prefix_data_var": ("coord", numpy.zeros(10, dtype=int)),
        "data_varx": ("coord", numpy.zeros(10, dtype=int)),
    }
    assert not check_dataset(
        xarray.Dataset(data_vars, coords, attrs), _TestDatasetSchemaMultiVersion
    )


def test_check_dataset_multi_version_suffix_checked():
    # A "_" separated suffix version with the wrong dtype must be flagged
    attrs = {"attr1": "str"}
    coords = {"coord": numpy.arange(10, dtype=float)}
    data_vars = {
        "data_var": ("coord", numpy.zeros(10, dtype=float)),
        "data_var_v2": ("coord", numpy.zeros(10, dtype=int)),
    }
    issues = check_dataset(
        xarray.Dataset(data_vars, coords, attrs), _TestDatasetSchemaMultiVersion
    )
    assert len(issues) == 1
    # The issue is reported under the name of the version that has it, not
    # under the canonical schema name ("data_var")
    assert issues[0].path == [("data_vars", "data_var_v2"), ("dtype", None)]
    assert "data_vars['data_var_v2'].dtype" in str(issues)


def test_check_dataset_multi_version_missing_required():
    # A required multi-version variable without any version present is
    # reported under its canonical name
    attrs = {"attr1": "str"}
    coords = {"coord": numpy.arange(10, dtype=float)}
    data_vars = {"other_var": ("coord", numpy.zeros(10, dtype=float))}
    issues = check_dataset(
        xarray.Dataset(data_vars, coords, attrs), _TestDatasetSchemaMultiVersion
    )
    assert [issue.path for issue in issues] == [[("data_vars", "data_var")]]


# ---------------------------------------------------------------------------
# Array constructors with string dimension coordinates
# ---------------------------------------------------------------------------

DimLabel = Literal["label"]


@xarray_dataarray_schema
class _TestStringCoordArraySchema:
    """Array schema with a string dimension coordinate"""

    data: Data[DimLabel, float]
    label: Coord[DimLabel, str]


def test_check_array_constructor_string_coord():
    array = _TestStringCoordArraySchema(numpy.zeros(3), label=["a", "b", "c"])
    assert list(array.label.values) == ["a", "b", "c"]


def test_check_array_constructor_string_coord_omitted():
    # A string coordinate cannot be filled in with a numeric range, so
    # omitting it must give schema issues rather than a numpy TypeError
    with pytest.raises(SchemaIssues) as excinfo:
        _TestStringCoordArraySchema(numpy.zeros(3))
    assert [issue.path[0] for issue in excinfo.value.issues] == [("coords", "label")]


# ---------------------------------------------------------------------------
# check_dataset() with classes that are not dataset schemas
# ---------------------------------------------------------------------------


def test_check_dataset_plain_class():
    class NotASchema:
        pass

    with pytest.raises(TypeError) as excinfo:
        check_dataset(_make_valid_dataset(), NotASchema)
    message = str(excinfo.value)
    assert message.startswith("check_dataset: Expected DatasetSchema")
    assert "NotASchema" in message and "not a dataset schema" in message
    assert "Did you mean" not in message


def test_check_dataset_array_schema_class():
    with pytest.raises(TypeError, match="use check_array"):
        check_dataset(_make_valid_dataset(), _TestArraySchema)


def test_check_dataset_dict_schema_class():
    with pytest.raises(TypeError, match="use check_dict"):
        check_dataset(_make_valid_dataset(), _TestDictSchema)


@pytest.mark.parametrize("suffix", ["", "Accessor"])
def test_check_dataset_class_named_like_schema(isolated_dataset_types, suffix):
    # A class with the name of a registered dataset schema, or that name
    # followed by "Accessor" (an accessor class next to its schema), is not
    # mistaken for it, and the schema is suggested
    from xradio.schema import xarray_dataclass_to_dataset_schema

    schema = xarray_dataclass_to_dataset_schema(_TestRegisteredDatasetSchema)
    register_dataset_type(schema)
    look_alike = type(
        f"_TestRegisteredDatasetSchema{suffix}", (), {"__module__": "elsewhere"}
    )
    with pytest.raises(TypeError) as excinfo:
        check_dataset(_make_valid_dataset(), look_alike)
    message = str(excinfo.value)
    assert f"elsewhere._TestRegisteredDatasetSchema{suffix}" in message
    assert f"Did you mean the dataset schema {schema.schema_name}?" in message


# ---------------------------------------------------------------------------
# check_dict() list[float] and list[list[float]] attributes
# ---------------------------------------------------------------------------


@dict_schema
class _DictWithListFloatAttr:
    params: list[float]
    matrix: list[list[float]] | None


def test_dict_schema_list_float_value_schema():
    schema = xarray_dataclass_to_dict_schema(_DictWithListFloatAttr)
    types = {attr.name: (attr.type, attr.optional) for attr in schema.attributes}
    assert types["params"] == ("list[float]", False)
    assert types["matrix"] == ("list[list[float]]", True)


def test_check_dict_list_float_valid():
    assert not check_dict({"params": [0.0, 1.5]}, _DictWithListFloatAttr)
    assert not check_dict(
        {"params": [0.0], "matrix": [[1.0, 0.0], [0.0, 1.0]]}, _DictWithListFloatAttr
    )


def test_check_dict_list_float_invalid():
    issues = check_dict({"params": "not_a_list"}, _DictWithListFloatAttr)
    assert len(issues) == 1
    assert "list of floats" in issues[0].message

    issues = check_dict({"params": [1.0, "two"]}, _DictWithListFloatAttr)
    assert len(issues) == 1


def test_check_dict_list_list_float_invalid():
    issues = check_dict({"params": [0.0], "matrix": [1.0, 0.0]}, _DictWithListFloatAttr)
    assert len(issues) == 1
    assert "list of lists of floats" in issues[0].message

    issues = check_dict(
        {"params": [0.0], "matrix": [[1.0, "zero"]]}, _DictWithListFloatAttr
    )
    assert len(issues) == 1


# ---------------------------------------------------------------------------
# float values accept Python ints (not bools), as list[float] does
# ---------------------------------------------------------------------------


@dict_schema
class _DictWithFloatAttr:
    value: float
    optional_value: float | None = None


@pytest.mark.parametrize("value", [1.5, 2, 0, -3, numpy.float64(1.5)])
def test_check_dict_float_accepts_int(value):
    assert not check_dict({"value": value}, _DictWithFloatAttr)
    assert not check_dict({"value": 1.0, "optional_value": value}, _DictWithFloatAttr)


@pytest.mark.parametrize(
    "value", [True, False, "1.5", [1.5], numpy.float32(1.5), numpy.int64(2)]
)
def test_check_dict_float_rejects_other_types(value):
    (issue,) = check_dict({"value": value}, _DictWithFloatAttr)
    assert issue.path == [("", "value")]
    assert issue.message == f"{type(value).__name__} is not a float!"
    assert issue.expected == [float]
    assert issue.found is type(value)

    (issue,) = check_dict({"value": 1.0, "optional_value": value}, _DictWithFloatAttr)
    assert issue.expected == [float, type(None)]


def test_check_array_float_attribute_accepts_int():
    @xarray_dataarray_schema
    class _ArrayWithFloatAttr:
        data: Data[Dim1, float]
        scale: Attr[float]

    array = xarray.DataArray(numpy.zeros(3), dims=("coord",), attrs={"scale": 2})
    assert not check_array(array, _ArrayWithFloatAttr)
    array.attrs["scale"] = True
    (issue,) = check_array(array, _ArrayWithFloatAttr)
    assert issue.path == [("attrs", "scale")]


def test_check_value_int_and_bool_unchanged():
    """int values still reject floats, and accept bools as before"""
    int_schema = AttrSchemaRef(name="value", type="int")
    assert _check_value(1.0, int_schema)
    assert not _check_value(True, int_schema)
    assert _check_value(1, AttrSchemaRef(name="value", type="bool"))


def test_schema_checked_float_parameter_accepts_int():
    @schema_checked
    def fn(value: float) -> float:
        return value

    assert fn(2) == 2
    with pytest.raises(SchemaIssues) as exc_info:
        fn(True)
    assert exc_info.value.issues[0].path == [("value", None)]


# ---------------------------------------------------------------------------
# list[dict] values: lists of dictionaries, each checked against a dict schema
# ---------------------------------------------------------------------------


@dict_schema
class _StepDict:
    type: Literal["mean", "maximum"]
    axis: list[str]
    note: str | None = None


@dict_schema
class _DictWithListDictAttr:
    steps: list[_StepDict]
    optional_steps: list[_StepDict] | None = None


@xarray_dataset_schema
class _DatasetWithListDictAttr:
    coord: Coord[Dim1, float]
    steps: Attr[list[_StepDict]] | None = None


def test_list_dict_value_schema():
    schema = xarray_dataclass_to_dict_schema(_DictWithListDictAttr)
    steps, optional_steps = schema.attributes
    assert (steps.type, steps.optional) == ("list[dict]", False)
    assert (optional_steps.type, optional_steps.optional) == ("list[dict]", True)
    assert steps.dict_schema == xarray_dataclass_to_dict_schema(_StepDict)
    assert optional_steps.dict_schema == steps.dict_schema

    # The element schema is looked up per class, as for a dict field: a
    # subclass that is not decorated itself gets its own schema
    from xradio.schema.dataclass import value_schema

    element_schema = value_schema(
        list[_TestDictSubSchemaNotDecorated], "_Klass", "steps"
    )
    assert element_schema.dict_schema == (
        value_schema(_TestDictSubSchemaNotDecorated, "_Klass", "step").dict_schema
    )
    assert element_schema.dict_schema.schema_name.endswith(
        "._TestDictSubSchemaNotDecorated"
    )


@pytest.mark.parametrize(
    "steps",
    [
        [],
        [{"type": "mean", "axis": ["time"]}],
        [
            {"type": "mean", "axis": ["time", "frequency"]},
            {"type": "maximum", "axis": [], "note": "peak"},
        ],
    ],
)
def test_check_dict_list_dict_valid(steps):
    assert not check_dict({"steps": steps}, _DictWithListDictAttr)
    assert not check_dict({"steps": [], "optional_steps": steps}, _DictWithListDictAttr)


def test_check_dict_list_dict_not_a_list():
    for value, optional in [({"type": "mean", "axis": []}, False), ("mean", True)]:
        key = "optional_steps" if optional else "steps"
        (issue,) = check_dict({"steps": [], key: value}, _DictWithListDictAttr)
        assert issue.path == [("", key)]
        assert issue.message == f"{type(value).__name__} is not a list!"
        assert issue.expected == [list[dict]] + ([type(None)] if optional else [])
        assert issue.found is type(value)


def test_check_dict_list_dict_elements():
    """Every element is checked, and issues name the element by its index"""
    steps = [
        {"type": "mean", "axis": ["time"]},
        "mean",
        {"type": "meen", "axis": ["time"]},
        {"type": "maximum"},
        {"type": "maximum", "axis": "time"},
    ]
    issues = check_dict({"steps": steps}, _DictWithListDictAttr)
    assert [(issue.path, issue.message) for issue in issues] == [
        ([("", "steps"), ("", "1")], "str is not a dictionary!"),
        ([("", "steps"), ("", "2"), ("", "type")], "Disallowed literal value!"),
        (
            [("", "steps"), ("", "3"), ("", "axis")],
            "Non-optional attribute is missing!",
        ),
        ([("", "steps"), ("", "4"), ("", "axis")], "str is not a list!"),
    ]
    assert issues[0].expected == [dict]
    assert issues[1].expected == ["mean", "maximum"]
    assert issues[1].found == "meen"


def test_check_dataset_list_dict_attribute():
    dataset = xarray.Dataset(coords={"coord": numpy.arange(3.0)})
    assert not check_dataset(dataset, _DatasetWithListDictAttr)
    dataset.attrs["steps"] = [{"type": "mean", "axis": ["coord"]}]
    assert not check_dataset(dataset, _DatasetWithListDictAttr)
    dataset.attrs["steps"] = [{"type": "median", "axis": ["coord"]}]
    (issue,) = check_dataset(dataset, _DatasetWithListDictAttr)
    assert issue.path_str() == "attrs['steps'].['0'].['type']"


def test_schema_export_list_dict_attribute(tmp_path):
    export_schema_json_file(_DatasetWithListDictAttr, tmp_path / "schema.json")
    with open(tmp_path / "schema.json", encoding="utf8") as f:
        (attr,) = json.load(f)["attributes"]
    assert attr["type"] == "list[dict]"
    assert attr["dict_schema"]["schema_name"].endswith("._StepDict")
    assert import_schema_json_file(
        tmp_path / "schema.json"
    ) == xarray_dataclass_to_dataset_schema(_DatasetWithListDictAttr)


@pytest.mark.parametrize(
    "annotation", [list[dict], list[int], list[_TestArraySchema], list[_StepDict, int]]
)
def test_list_annotation_must_be_of_a_dict_schema(annotation):
    from xradio.schema.dataclass import value_schema

    with pytest.raises(ValueError, match="a list of a dictionary schema"):
        value_schema(annotation, "_Klass", "field")


def test_schema_checked_list_dict_parameter():
    @schema_checked
    def fn(steps: list[_StepDict]) -> int:
        return len(steps)

    assert fn([{"type": "mean", "axis": ["time"]}]) == 1
    with pytest.raises(SchemaIssues) as exc_info:
        fn([{"type": "mean"}])
    assert exc_info.value.issues[0].path == [
        ("steps", None),
        ("", "0"),
        ("", "axis"),
    ]
