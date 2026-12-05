"""
Data classes used by Xradio routines to represent dataset schemas.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass, field

__all__ = [
    "ValueSchema",
    "AttrSchemaRef",
    "ArraySchema",
    "ArraySchemaRef",
    "DatasetSchema",
    "DictSchema",
]


@dataclass
class ValueSchema:
    """
    Schema information about a value in an attribute or dictionary.
    """

    type: typing.Literal[
        "bool",
        "str",
        "int",
        "float",
        "list[str]",
        "list[float]",
        "list[list[float]]",
        "list[dict]",
        "dict",
        "dataarray",
    ]
    """
    Type of value

    * ``bool``: A boolean
    * ``str``: A UTF-8 string
    * ``int``: A 64-bit signed integer
    * ``float``: A double-precision floating point number (a Python ``int``
      is accepted too, but not a ``bool``)
    * ``list[str]``: A list of strings
    * ``list[float]``: A list of floating point numbers (or ints)
    * ``list[list[float]]``: A list of lists of floating point numbers (matrix)
    * ``list[dict]``: A list of dictionaries, each conforming to
      ``dict_schema``
    * ``dict``: Dictionary
    * ``dataarray``: An xarray dataarray (encoded using ``to_dict``)
    """
    dict_schema: DictSchema | None = None
    """
    Dictionary schema, if it is a dict (or of every element, if it is a
    list[dict])
    """
    array_schema: ArraySchema | None = None
    """
    Array schema, if it is an xarray DataArray
    """
    literal: list[typing.Any] | None = None
    """
    Allowed literal values, if specified.
    """
    optional: bool = False
    """Is the value optional?"""


@dataclass
class AttrSchemaRef(ValueSchema):
    """
    Schema information about an attribute as referenced from an array or
    dataset schema.

    This includes the name and docstring associated with the attribute
    in the array or dataset schema definition.
    """

    name: str = ""
    """Name of attribute as given in data array / dataset."""
    default: typing.Any | None = None
    """If optional: what is the default value?"""
    docstring: str = ""
    """Documentation string of attribute reference"""


@dataclass(frozen=True)
class ArraySchema:
    """
    Schema for xarray data array

    A data array maps a tuple of dimensions to (numpy) values. The schema
    allows for multiple options both on dimensions as well as types to be
    used.
    """

    schema_name: str
    """(Class) name of the schema"""
    dimensions: list[list[str]]
    """List of possible dimensions"""
    dtypes: list[list[str]]
    """List of possible dtype options, where each inner list contains
    (numpy) types as array interface protocol descriptors (e.g. `">f4"`).
    Each inner list corresponds to a possible configuration of dtypes
    for the data array."""

    coordinates: list[ArraySchemaRef]
    """Coordinates data arrays giving values to dimensions"""
    attributes: list[AttrSchemaRef]
    """Attributes associated with data array"""

    class_docstring: str | None
    """Documentation string of class"""
    data_docstring: str | None
    """Documentation string of data in class"""

    def is_coord(self) -> bool:
        """
        Checks with this is a valid coordinate data array

        Such data arrays must not have coordinate references of their own,
        i.e. be defined in terms of (integer) dimensions only. This is of
        course because their very purpose is to map these integer dimensions
        to semantically meaningful values, such as frequencies.
        """
        return not self.coordinates

    def required_dimensions(self) -> list[str]:
        """
        Returns set of dimensions that is always required
        """

        req_dims = set(self.dimensions[0])
        for dims in self.dimensions[1:]:
            req_dims &= set(dims)
        return req_dims


@dataclass(frozen=True)
class ArraySchemaRef(ArraySchema):
    """
    Schema for xarray data array as referenced from a dataset schema

    Includes information about name and docstring associated with
    array schema where referenced
    """

    name: str
    """Name of array schema as given in dataset."""
    optional: bool
    """Is the data array optional?"""
    default: typing.Any | None = None
    """If optional: what is the default value?"""
    docstring: str | None = None
    """Documentation string of array reference"""
    alternatives: list[ArraySchema] | None = None
    """Other array schemas that the data array may conform to instead of the
    one this reference describes, or ``None``. These schemas fix the ``type``
    attribute to values of their own (at most one may leave it free, and then
    takes every other value), and the value of a data array's ``type``
    attribute selects the schema it is checked against."""

    def all_schemas(self) -> list[ArraySchema]:
        """
        The array schemas a data array may conform to: this one, then its
        alternatives
        """
        return [self, *(self.alternatives or [])]

    def all_dimensions(self) -> list[list[str]]:
        """
        Possible dimensions of the data array, under any of its schemas
        """
        dimensions = []
        for schema in self.all_schemas():
            for dims in schema.dimensions:
                if dims not in dimensions:
                    dimensions.append(dims)
        return dimensions

    def required_dimensions(self) -> list[str]:
        """
        Returns set of dimensions that is always required, under any of its
        schemas
        """

        req_dims = set(ArraySchema.required_dimensions(self))
        for schema in self.alternatives or []:
            req_dims &= set(schema.required_dimensions())
        return req_dims


@dataclass(frozen=True)
class DatasetSchema:
    """
    Schema for an xarray dataset
    """

    schema_name: str
    """(Class) name of the schema"""

    dimensions: list[list[str]]
    """Dimensions that every dataset has (derived from data arrays), as a list
    holding one list: the dimensions that every possible dimensionality of
    each required coordinate and data variable has. Schemas exported to JSON
    before ``optional_dimensions`` existed list every possible combination of
    dimensions here instead, and are still understood by
    :py:func:`~xradio.schema.check.check_dataset`."""
    optional_dimensions: list[str] | None = field(default=None, kw_only=True)
    """Dimensions that a dataset may have in addition to ``dimensions``, in
    any combination (derived from data arrays: the other dimensions of its
    coordinates and data variables, those of optional ones and those that
    only some dimensionalities of a required one have). ``None`` if there
    are none."""
    coordinates: list[ArraySchemaRef]
    """List of coordinate data arrays"""
    data_vars: list[ArraySchemaRef]
    """List of data arrays"""
    attributes: list[AttrSchemaRef]
    """List of attributes"""

    class_docstring: str | None
    """Documentation string of class"""


@dataclass(frozen=True)
class DictSchema:
    """
    Schema for a simple dictionary
    """

    schema_name: str
    """(Class) name of the schema"""

    attributes: list[AttrSchemaRef]
    """List of attributes"""

    class_docstring: str | None
    """Documentation string of class"""
