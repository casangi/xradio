"""Data variables with alternative array schemas, selected by their type."""

from typing import Literal

import numpy
import pytest
import xarray

from xradio.schema.bases import (
    dict_schema,
    xarray_dataarray_schema,
    xarray_dataset_schema,
)
from xradio.schema.check import check_dataset
from xradio.schema.dataclass import (
    xarray_dataclass_to_array_schema,
    xarray_dataclass_to_dataset_schema,
)
from xradio.schema.export import export_schema_json_file, import_schema_json_file
from xradio.schema.info import check_data_groups
from xradio.schema.typing import Attr, Coord, Data, Dataof

Dim = Literal["dim"]
Term = Literal["term"]


@xarray_dataarray_schema
class _PlainArray:
    data: Data[Dim, float]
    type: Attr[Literal["plain"]] = "plain"
    allow_multiple_versions: Attr[bool] | None = True


@xarray_dataarray_schema
class _TermArray:
    data: Data[Term, float]
    type: Attr[Literal["plain_term"]] = "plain_term"
    allow_multiple_versions: Attr[bool] | None = True


@dict_schema
class _GroupDict:
    values: str | None
    description: str | None


@dict_schema
class _GroupsDict:
    base: _GroupDict


@xarray_dataset_schema
class _AlternativesXds:
    dim: Coord[Dim, float] | None = None
    term: Coord[Term, numpy.int64] | None = None
    VALUES: Dataof[_PlainArray | _TermArray] | None = None
    data_groups: Attr[_GroupsDict] | None = None


ROLE_SCHEMAS = {"values": (_PlainArray, _TermArray)}


def _plain(name="VALUES", type_="plain"):
    attrs = {} if type_ is None else {"type": type_}
    return xarray.Dataset(
        {name: (("dim",), numpy.zeros(3), attrs)},
        coords={"dim": numpy.arange(3.0)},
        attrs={"data_groups": {"base": {"values": name}}},
    )


def _term(name="VALUES", type_="plain_term"):
    attrs = {} if type_ is None else {"type": type_}
    return xarray.Dataset(
        {name: (("term",), numpy.zeros(2), attrs)},
        coords={"term": numpy.arange(2)},
        attrs={"data_groups": {"base": {"values": name}}},
    )


def test_schema_lists_the_alternatives():
    schema = xarray_dataclass_to_dataset_schema(_AlternativesXds)
    (values,) = schema.data_vars
    assert values.schema_name.endswith("_PlainArray")
    assert [s.schema_name.rsplit(".", 1)[1] for s in values.all_schemas()] == [
        "_PlainArray",
        "_TermArray",
    ]
    assert values.all_dimensions() == [["dim"], ["term"]]
    assert values.required_dimensions() == set()
    assert schema.optional_dimensions == ["dim", "term"]


@pytest.mark.parametrize("make", [_plain, _term])
def test_type_selects_the_schema(make):
    assert not check_dataset(make(), _AlternativesXds)
    assert not check_dataset(make("VALUES_MODEL"), _AlternativesXds)


def test_type_of_the_other_schema_is_checked_against_it():
    issues = check_dataset(_plain(type_="plain_term"), _AlternativesXds)
    assert len(issues) == 1
    assert issues[0].path == [("data_vars", "VALUES"), ("dims", None)]


def test_type_that_selects_no_schema():
    issues = check_dataset(_plain(type_="other"), _AlternativesXds)
    assert len(issues) == 1
    assert issues[0].path == [("data_vars", "VALUES"), ("attrs", "type")]
    assert issues[0].expected == ["plain", "plain_term"]


@pytest.mark.parametrize("make", [_plain, _term])
def test_without_type_the_dimensions_select_the_schema(make):
    issues = check_dataset(make(type_=None), _AlternativesXds)
    # The type attribute has a default, so only its absence is reported
    assert [issue.path for issue in issues] == [
        [("data_vars", "VALUES"), ("attrs", "type")]
    ]


@pytest.mark.parametrize("make", [_plain, _term])
def test_data_group_roles_with_alternatives(make):
    # A variable that check_dataset checked is not checked again
    assert not check_data_groups(make(), _AlternativesXds, ROLE_SCHEMAS)
    bad = make(type_="other")
    assert len(check_dataset(bad, _AlternativesXds)) == 1
    assert not check_data_groups(bad, _AlternativesXds, ROLE_SCHEMAS)
    # A variable that only a role names is checked against the selected schema
    other = make("OTHER")
    assert not check_data_groups(other, _AlternativesXds, ROLE_SCHEMAS)
    other["OTHER"].attrs["type"] = "other"
    issues = check_data_groups(other, _AlternativesXds, ROLE_SCHEMAS)
    assert [issue.path for issue in issues] == [
        [("data_vars", "OTHER"), ("attrs", "type")]
    ]


def test_data_group_role_with_wrong_alternative():
    ds = _plain("OTHER", type_="plain_term")
    issues = check_data_groups(ds, _AlternativesXds, ROLE_SCHEMAS)
    assert [issue.path for issue in issues] == [
        [("data_vars", "OTHER"), ("dims", None)]
    ]


def test_json_export_round_trip(tmp_path):
    path = tmp_path / "schema.json"
    export_schema_json_file(_AlternativesXds, str(path))
    imported = import_schema_json_file(str(path))
    assert imported == xarray_dataclass_to_dataset_schema(_AlternativesXds)
    assert not check_dataset(_term(), imported)
    assert check_dataset(_plain(type_="other"), imported)


def test_alternatives_need_distinct_type_literals():
    @xarray_dataarray_schema
    class _Untyped:
        data: Data[Term, float]

    @xarray_dataarray_schema
    class _SameType:
        data: Data[Term, float]
        type: Attr[Literal["plain"]] = "plain"

    for alternative in (_Untyped, _SameType):
        with pytest.raises(ValueError, match="type"):

            @xarray_dataset_schema
            class _Xds:
                dim: Coord[Dim, float] | None = None
                term: Coord[Term, numpy.int64] | None = None
                VALUES: Dataof[_PlainArray | alternative] | None = None

            xarray_dataclass_to_dataset_schema(_Xds)


@xarray_dataarray_schema
class _FreeArray:
    data: Data[Dim, float]
    type: Attr[str] = "free"


@xarray_dataset_schema
class _FreeXds:
    dim: Coord[Dim, float] | None = None
    term: Coord[Term, numpy.int64] | None = None
    VALUES: Dataof[_FreeArray | _TermArray] | None = None


@pytest.mark.parametrize("type_", ["free", "free_model", "plain"])
def test_free_type_takes_the_other_values(type_):
    assert not check_dataset(_plain(type_=type_), _FreeXds)
    assert not check_dataset(_term(), _FreeXds)
    # The fixed type is the term schema's, whatever the dimensions
    issues = check_dataset(_plain(type_="plain_term"), _FreeXds)
    assert [issue.path for issue in issues] == [
        [("data_vars", "VALUES"), ("dims", None)]
    ]


def test_only_one_alternative_may_leave_type_free():
    @xarray_dataarray_schema
    class _OtherFree:
        data: Data[Term, float]
        type: Attr[str] = "other"

    with pytest.raises(ValueError, match="free"):

        @xarray_dataset_schema
        class _Xds:
            dim: Coord[Dim, float] | None = None
            term: Coord[Term, numpy.int64] | None = None
            VALUES: Dataof[_FreeArray | _OtherFree] | None = None


def test_array_schemas_unchanged():
    # A single array schema still makes a reference without alternatives
    schema = xarray_dataclass_to_array_schema(_PlainArray)
    assert schema.schema_name.endswith("_PlainArray")
    assert (
        xarray_dataclass_to_dataset_schema(_AlternativesXds).coordinates[0].alternatives
        is None
    )
