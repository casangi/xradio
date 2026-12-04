import ast
import dataclasses
import inspect
import itertools
import textwrap
import typing
import warnings
from typing import get_args, get_type_hints

import numpy

from xradio.schema.metamodel import (
    ArraySchema,
    ArraySchemaRef,
    AttrSchemaRef,
    DatasetSchema,
    DictSchema,
    ValueSchema,
)
from xradio.schema.typing import (
    Role,
    get_annotated,
    get_dims,
    get_role,
    get_types,
    is_optional,
)


def extract_field_docstrings(klass):
    """
    Extracts docstrings of all fields from a class, including the fields it
    inherits from schema base classes

    The class and its dataclass bases are visited in reverse method
    resolution order, so a docstring in a derived class takes precedence. A
    field that a class redeclares without a docstring keeps the docstring of
    its base class.

    :param klass: Class to extract docstrings from
    :returns: Dictionary of attributes to clean docstrings
    """

    docstrings = {}
    for cls in reversed(klass.__mro__):
        # Only classes processed by dataclasses contribute fields (the same
        # rule that dataclasses.fields() follows)
        if cls is not klass and "__dataclass_fields__" not in vars(cls):
            continue
        for name, docstring in _extract_own_field_docstrings(cls).items():
            if docstring is not None or name not in docstrings:
                docstrings[name] = docstring
    return docstrings


def _extract_own_field_docstrings(klass):
    """
    Extracts docstrings of the fields declared in the body of a class

    :param klass: Class to extract docstrings from
    :returns: Dictionary of attributes to clean docstrings
    """

    # Parse class body
    try:
        src = inspect.getsource(klass)
    except OSError:
        return {}
    module = ast.parse(textwrap.dedent(src))

    # Expect module containing a class definition
    if not isinstance(module, ast.Module) or len(module.body) != 1:
        raise ValueError(f"Expected parser to generate ast.Module, got {module}!")
    cls = module.body[0]
    if not isinstance(cls, ast.ClassDef):
        raise ValueError(f"Expected a class definition, got {ast.dump(cls)}!")

    # Go through body, collect dostrings
    docstrings = {}
    for i, assign in enumerate(cls.body):
        # Handle both annotated and unannotated case
        if isinstance(assign, ast.AnnAssign):
            if not isinstance(assign.target, ast.Name):
                warnings.warn(
                    f"Expected name in assignment {ast.dump(assign)}!", stacklevel=2
                )
                continue
            names = [assign.target.id]
        elif isinstance(assign, ast.Assign):
            if not all(isinstance(name, ast.Name) for name in assign.targets):
                warnings.warn(
                    f"Expected names in assignment {ast.dump(assign)}!", stacklevel=2
                )
                continue
            names = [name.id for name in assign.targets]
        else:
            continue

        # Get docstring from next statement
        if (
            i + 1 < len(cls.body)
            and isinstance(cls.body[i + 1], ast.Expr)
            and isinstance(cls.body[i + 1].value, ast.Constant)
            and isinstance(cls.body[i + 1].value.value, str)
        ):
            for name in names:
                docstrings[name] = inspect.cleandoc(cls.body[i + 1].value.value)
        else:
            for name in names:
                docstrings[name] = None

    return docstrings


def _check_invalid_dims(
    dims: list[list[str]], all_coord_names: list[str], klass_name: str, field_name: str
):
    """
    Check dimension possibilities for undefined coordinates
    """

    # Filter out dimension possibilities with undefined coordinates
    valid_dims = [ds for ds in dims if set(ds).issubset(all_coord_names)]

    # Raise an exception if this makes the dimension set impossible
    if dims and not valid_dims:
        required_dims = sorted(map(lambda ds: set(ds) - all_coord_names, dims), key=len)
        raise ValueError(
            f"In '{klass_name}', field '{field_name}' has"
            f" undefined coordinates, consider defining {required_dims}!"
        )
    return valid_dims


def _check_alternatives(
    schemas: list[ArraySchema], klass_name: str, field_name: str
) -> None:
    """
    Check that the type attribute can select one of alternative array schemas

    Each schema must have a ``type`` attribute. Each fixes it to literal
    values, which no other schema allows, except at most one, which may
    leave it free (a plain string) and so takes every other value.

    :param schemas: Alternative array schemas of a field
    :param klass_name: Name of the class with the field
    :param field_name: Name of the field
    :raises ValueError: If the type attribute cannot tell the schemas apart
    """

    seen = {}
    free = None
    for schema in schemas:
        type_attrs = [attr for attr in schema.attributes if attr.name == "type"]
        if not type_attrs:
            raise ValueError(
                f"In '{klass_name}', field '{field_name}': alternative array "
                f"schema {schema.schema_name} has no 'type' attribute!"
            )
        literals = type_attrs[0].literal
        if not literals:
            if free is not None:
                raise ValueError(
                    f"In '{klass_name}', field '{field_name}': alternative array "
                    f"schemas {free} and {schema.schema_name} both leave the "
                    "'type' attribute free!"
                )
            free = schema.schema_name
            continue
        for literal in literals:
            if literal in seen:
                raise ValueError(
                    f"In '{klass_name}', field '{field_name}': alternative array "
                    f"schemas {seen[literal]} and {schema.schema_name} both "
                    f"allow type '{literal}'!"
                )
            seen[literal] = schema.schema_name


def value_schema(ann: typing.Any, klass_name: str, field_name: str) -> "ValueSchema":
    """
    Take attribute type annotation and convert into type name and
    - optionally - a list of literal allowed values

    :param ann: Annotation
    :param klass_name: Name of class where annotation origins from
    :param field_name: Name of field where annotation origins from
    :returns: ValueSchema
    """

    # No annotation?
    if ann is None:
        return ValueSchema(None)

    # Optional?
    if is_optional(ann):
        # Optional is actually represented as a union... Construct
        # same union type without the "None" type.
        typs = [typ for typ in get_args(ann) if typ is not None.__class__]
        if len(typs) == 1:
            typ = typs[0]
        else:
            raise ValueError(
                f"In '{klass_name}', field '{field_name}' has"
                f" a union type, which is not allowed!"
            )

        # Convert to schema recursively
        vschema = value_schema(typ, klass_name, field_name)
        vschema.optional = True
        return vschema

    # Is a type?
    if isinstance(ann, type):
        # Array type? Look the schema up per class, as check_array does: a
        # subclass that is not decorated itself inherits its base's attribute
        if hasattr(ann, "__xradio_array_schema"):
            return ValueSchema(
                "dataarray", array_schema=xarray_dataclass_to_array_schema(ann)
            )

        # Dictionary type?
        if hasattr(ann, "__xradio_dict_schema"):
            return ValueSchema("dict", dict_schema=xarray_dataclass_to_dict_schema(ann))

        # Check that it is an allowable type
        if ann not in [bool, str, int, float, bool]:
            raise ValueError(
                f"In '{klass_name}', field '{field_name}' has"
                f" type {ann} - but only str, int, float or list are allowed!"
            )
        return ValueSchema(ann.__name__)

    # Is a list
    if typing.get_origin(ann) in [list, list]:
        args = typing.get_args(ann)

        # Must be a list of strings, a list of floats, a list of lists of
        # floats (e.g. a transformation matrix) or a list of dictionaries
        # (each conforming to a dictionary schema, looked up per class as for
        # a dictionary type)
        if args == (str,):
            return ValueSchema("list[str]")
        if args == (float,):
            return ValueSchema("list[float]")
        if (
            len(args) == 1
            and typing.get_origin(args[0]) is list
            and typing.get_args(args[0]) == (float,)
        ):
            return ValueSchema("list[list[float]]")
        if (
            len(args) == 1
            and isinstance(args[0], type)
            and hasattr(args[0], "__xradio_dict_schema")
        ):
            return ValueSchema(
                "list[dict]", dict_schema=xarray_dataclass_to_dict_schema(args[0])
            )

        raise ValueError(
            f"In '{klass_name}', field '{field_name}' has"
            f" annotation {ann}, but only str, int, float, list[str], list[float],"
            f" list[list[float]], a list of a dictionary schema or Literal allowed!"
        )

    # Is a literal?
    if typing.get_origin(ann) is typing.Literal:
        args = typing.get_args(ann)

        # Check that it is an allowable type
        if len(args) == 0:
            raise ValueError(
                f"In '{klass_name}', field '{field_name}' has"
                f" literal annotation, but allows no values!"
            )

        # String list?
        typ = type(args[0])
        if typ is list:
            elem_type = type(args[0][0])
            if elem_type is not str:
                raise ValueError(
                    f"In '{klass_name}', field '{field_name}' has"
                    f" literal type list[{elem_type}] - but only list[str] is allowed!"
                )
            for lit in args:
                if not isinstance(lit, typ):
                    raise ValueError(
                        f"In '{klass_name}', field '{field_name}' literal"
                        f" {lit} has inconsistent type ({typ(lit)}) vs ({typ})!"
                    )
                for elem in lit:
                    if not isinstance(elem, elem_type):
                        raise ValueError(
                            f"In '{klass_name}', field '{field_name}' literal"
                            f" {lit} has inconsistent element type "
                            f"({typ(elem)}) vs ({elem_type})!"
                        )
            return ValueSchema(
                "list[str]",
                literal=[[str(elem) for elem in arg] for arg in args],
            )

        # Check that it is an allowable type
        if typ not in [bool, str, int, float]:
            raise ValueError(
                f"In '{klass_name}', field '{field_name}' has"
                f" literal type {typ} - but only str, int, float or list[str] are allowed!"
            )

        # Check that all literals have the same type
        for lit in args:
            if not isinstance(lit, typ):
                raise ValueError(
                    f"In '{klass_name}', field '{field_name}' literal"
                    f" {lit} has inconsistent type ({typ(lit)}) vs ({typ})!"
                )

        return ValueSchema(typ.__name__, literal=[typ(arg) for arg in args])

    raise ValueError(
        f"In '{klass_name}', field '{field_name}' has"
        f" annotation {ann}, but only type or Literal allowed!"
    )


def extract_xarray_dataclass(klass, allow_undefined_coords: bool = False):
    """
    Go through dataclass fields and interpret them according to xarray-dataclass

    Returns a tuple of coordinates, data variables and attributes

    :param allow_undefined_coords: Allow data variables with dimensions
      that do not have associated coordinates (e.g. for data arrays).
    """

    field_docstrings = extract_field_docstrings(klass)

    # Collect type hints, identify coordinates
    type_hints = get_type_hints(klass, include_extras=True)
    if allow_undefined_coords:

        def check_invalid_dims(dims, field_name):
            return dims

    else:
        all_coord_names = {
            field.name
            for field in dataclasses.fields(klass)
            if get_role(type_hints[field.name]) == Role.COORD
        }

        def check_invalid_dims(dims, field_name):
            return _check_invalid_dims(
                dims, all_coord_names, klass.__name__, field_name
            )

    # Go through attributes, collecting coordinates, data variables and
    # attributes
    coordinates = []
    data_vars = []
    attributes = []
    for field in dataclasses.fields(klass):
        # Get field "role" (coordinate / data variable / attribute) from its
        # type hint
        typ = type_hints[field.name]
        role = get_role(typ)

        # Is it an attribute?
        if role == Role.ATTR:
            try:
                ann = get_annotated(typ)
            except TypeError as e:
                raise ValueError(
                    f"Could not get annotation in '{klass.__name__}' field '{field.name}': {e}"
                ) from e
            vschema = value_schema(ann, klass.__name__, field.name)
            if is_optional(typ):
                vschema.optional = True

            attributes.append(
                AttrSchemaRef(
                    name=field.name,
                    default=(
                        None if field.default is dataclasses.MISSING else field.default
                    ),
                    docstring=field_docstrings.get(field.name),
                    **{
                        fld.name: getattr(vschema, fld.name)
                        for fld in dataclasses.fields(ValueSchema)
                    },
                )
            )
            continue

        # Only other allowed option is some kind of data array
        if role == Role.COORD:
            is_coord = True
        elif role == Role.DATA:
            is_coord = False
        else:
            raise ValueError(
                f"Expected field '{field.name}' in '{klass.__name__}' "
                f"to be annotated with either Coord, Data or Attr!"
            )

        # Defined using a dataclass, i.e. Coordof/Dataof? Dataof[A | B] gives
        # alternative array schemas, which the type attribute selects
        dataclass = typing.get_args(get_annotated(typ))[0]
        if dataclasses.is_dataclass(dataclass):
            # Recursively get array schema for data class
            arr_schema = xarray_dataclass_to_array_schema(dataclass)
            arr_schema_fields = {
                f.name: getattr(arr_schema, f.name)
                for f in dataclasses.fields(ArraySchema)
            }

            # Check for undefined coordinates
            arr_schema_fields["dimensions"] = check_invalid_dims(
                arr_schema_fields["dimensions"], field.name
            )

            alternatives = [
                dataclasses.replace(
                    xarray_dataclass_to_array_schema(alternative),
                    dimensions=check_invalid_dims(
                        xarray_dataclass_to_array_schema(alternative).dimensions,
                        field.name,
                    ),
                )
                for alternative in typing.get_args(get_annotated(typ))[1:]
                if dataclasses.is_dataclass(alternative)
            ]
            if alternatives:
                _check_alternatives(
                    [arr_schema, *alternatives], klass.__name__, field.name
                )

            # Repackage as reference
            schema_ref = ArraySchemaRef(
                name=field.name,
                optional=is_optional(typ),
                default=None if field.default is dataclasses.MISSING else field.default,
                docstring=field_docstrings.get(field.name),
                alternatives=alternatives or None,
                **arr_schema_fields,
            )

        else:
            # Get dimensions and dtypes
            dims = get_dims(typ)
            types = get_types(typ)

            # Is types a (single) dataclass?
            if len(types) == 1 and dataclasses.is_dataclass(types[0]):
                # Recursively get array schema for data class
                arr_schema = xarray_dataclass_to_array_schema(types[0])

                # Prepend dimensions to array schema
                combined_dimensions = [
                    dims1 + dims2
                    for dims1, dims2 in itertools.product(dims, arr_schema.dimensions)
                ]

                # Repackage as reference
                arr_schema_fields = {
                    f.name: getattr(arr_schema, f.name)
                    for f in dataclasses.fields(ArraySchema)
                }

                arr_schema_fields["dimensions"] = check_invalid_dims(
                    combined_dimensions, field.name
                )
                schema_ref = ArraySchemaRef(
                    name=field.name,
                    optional=is_optional(typ),
                    default=(
                        None if field.default is dataclasses.MISSING else field.default
                    ),
                    docstring=field_docstrings.get(field.name),
                    **arr_schema_fields,
                )
            else:
                # Assume that it's an "inline" declaration using "Coord"/"Data"
                schema_ref = ArraySchemaRef(
                    name=field.name,
                    optional=is_optional(typ),
                    default=(
                        None if field.default is dataclasses.MISSING else field.default
                    ),
                    docstring=field_docstrings.get(field.name),
                    schema_name=None,
                    dimensions=check_invalid_dims(dims, field.name),
                    dtypes=[numpy.dtype(typ).str for typ in types],
                    coordinates=[],
                    attributes=[],
                    class_docstring=None,
                    data_docstring=None,
                )

        if is_coord:
            # Make sure that it is valid to use as a coordinate - i.e. we don't
            # have "recursive" (?!) coordinate definitions
            if not schema_ref.is_coord():
                raise ValueError(
                    f"In '{klass.__name__}', field '{field.name}':"
                    f" {schema_ref.schema_name} has coordinates, and"
                    " therefore can't be used as coordinate array itself!"
                )

            coordinates.append(schema_ref)
        else:
            data_vars.append(schema_ref)

    return coordinates, data_vars, attributes


def xarray_dataclass_to_array_schema(klass):
    """
    Convert an xarray-dataclass schema dataclass to an ArraySchema

    This should work on any class that we would derive from AsDataArray, or
    refer to using CoordOf or DataOf
    """

    # Cached? Only a schema made for this very class counts: one inherited
    # from a schema base class describes the base
    if "__xradio_array_schema" in vars(klass):
        return klass.__xradio_array_schema

    # Extract from data class
    coordinates, data_vars, attributes = extract_xarray_dataclass(klass, True)

    # For a dataclass there must be exactly one data variable
    if not data_vars:
        raise ValueError(
            f"Found no data declaration in (supposed) data array class {klass.__name__}!"
        )
    if len(data_vars) > 1:
        raise ValueError(
            f"Found multiple data variables ({', '.join(v.name for v in data_vars)})"
            f" in supposed data array class {klass.__name__}!"
        )

    # Check that data variable is named "data". This is important for this to
    # match up with parameters to xarray.DataArray() later (see bases.AsArray)
    if data_vars[0].name != "data":
        raise ValueError(
            f"Data variable in data array class {klass.__name__} "
            f'must be called "data", not {data_vars[0].name}!'
        )

    # Make class
    schema = ArraySchema(
        schema_name=f"{klass.__module__}.{klass.__qualname__}",
        dimensions=data_vars[0].dimensions,
        dtypes=[numpy.dtype(dt).str for dt in data_vars[0].dtypes],
        coordinates=coordinates,
        attributes=attributes,
        class_docstring=inspect.getdoc(klass),
        data_docstring=data_vars[0].docstring,
    )
    klass.__xradio_array_schema = schema
    return schema


def xarray_dataclass_to_dataset_schema(klass):
    """
    Convert an xarray-dataclass schema dataclass to an ArraySchema

    This should work on any class that we would derive from AsDataArray, or
    refer to using CoordOf or DataOf
    """

    # Cached? Only a schema made for this very class counts: one inherited
    # from a schema base class describes the base
    if "__xradio_dataset_schema" in vars(klass):
        return klass.__xradio_dataset_schema

    # Extract from data class
    coordinates, data_vars, attributes = extract_xarray_dataclass(klass)

    # Collect all possible dimensions (use dict instead of set so we retain
    # ordering)
    all_dvars = coordinates + data_vars
    all_dimensions = dict()
    for dvar in all_dvars:
        for dims in dvar.all_dimensions():
            all_dimensions.update(dict.fromkeys(dims))

    # Identify dimensions that are always required, because it is mentioned in
    # all possible dimensionalities on a non-optional data variable
    req_dimensions = set()
    for dvar in all_dvars:
        if not dvar.optional:
            req_dimensions |= dvar.required_dimensions()

    # A dataset has the required dimensions, and may have any combination of
    # the others (instead of listing every combination, which grows as 2^n).
    # Both follow declaration order, so that the JSON export is deterministic
    # (a set here would make it depend on per-process string hashing)
    dimensions = [[dim for dim in all_dimensions if dim in req_dimensions]]
    optional_dimensions = [dim for dim in all_dimensions if dim not in req_dimensions]

    # Make class
    schema = DatasetSchema(
        schema_name=f"{klass.__module__}.{klass.__qualname__}",
        dimensions=dimensions,
        # None rather than an empty list when there are none, so that the
        # JSON export omits the field (it omits values that are the default)
        optional_dimensions=optional_dimensions or None,
        coordinates=coordinates,
        data_vars=data_vars,
        attributes=attributes,
        class_docstring=inspect.getdoc(klass),
    )
    klass.__xradio_dataset_schema = schema
    return schema


def xarray_dataclass_to_dict_schema(klass):
    """
    Convert an xarray-dataclass style schema dataclass to an DictSchema

    This should work on any class annotated with :py:func:`~xradio.schema.bases.dict_schema`
    """

    # Cached? Only a schema made for this very class counts: one inherited
    # from a schema base class describes the base
    if "__xradio_dict_schema" in vars(klass):
        return klass.__xradio_dict_schema

    # Get docstrings and type hints
    field_docstrings = extract_field_docstrings(klass)
    type_hints = get_type_hints(klass, include_extras=True)
    attributes = []
    for field in dataclasses.fields(klass):
        typ = type_hints[field.name]

        vschema = value_schema(typ, klass.__name__, field.name)
        attributes.append(
            AttrSchemaRef(
                name=field.name,
                default=None if field.default is dataclasses.MISSING else field.default,
                docstring=field_docstrings.get(field.name),
                **{
                    fld.name: getattr(vschema, fld.name)
                    for fld in dataclasses.fields(ValueSchema)
                },
            )
        )

    # Return
    schema = DictSchema(
        schema_name=f"{klass.__module__}.{klass.__qualname__}",
        attributes=attributes,
        class_docstring=inspect.getdoc(klass),
    )
    klass.__xradio_dict_schema = schema
    return schema
