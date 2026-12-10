import json
import pathlib

import pytest

from xradio.calibration_set.schema import CALIBRATION_DATASET_SCHEMAS
from xradio.image.schema import ImageXds
from xradio.measurement_set.schema import SpectrumXds, VisibilityXds
from xradio.schema.export import export_schema_json_file

SCHEMA_DIR = pathlib.Path(__file__).parent.parent.parent.parent / "schemas"

# Exported schemas and their paths in the schema directory
SCHEMA_FILES = {
    VisibilityXds: "VisibilityXds.json",
    SpectrumXds: "SpectrumXds.json",
    ImageXds: "ImageXds.json",
    **{
        schema: f"calibration/{schema.__name__}.json"
        for schema in CALIBRATION_DATASET_SCHEMAS
    },
}


@pytest.mark.parametrize(
    "schema", SCHEMA_FILES, ids=[schema.__name__ for schema in SCHEMA_FILES]
)
def test_schema_export_in_synch(tmp_path, schema):
    """
    Checks whether JSON schemas in the repository tree match
    the Python definitions.
    """

    # Export schema
    schema_fname = f"{schema.__name__}.json"
    export_schema_json_file(schema, tmp_path / schema_fname)
    with open(tmp_path / schema_fname, encoding="utf8") as f:
        python_schema_json = json.load(f)

    # Load existing schema
    assert SCHEMA_DIR.is_dir(), "Schema directory doesn't exist in expected location"
    with open(SCHEMA_DIR / SCHEMA_FILES[schema], encoding="utf8") as f:
        repo_schema_json = json.load(f)

    # Check that schemas are synchronised
    assert python_schema_json == repo_schema_json, (
        "Exported schemas not consistent with Python definitions! "
        "Run 'make schema-export' from repository root!"
    )


def test_no_stale_calibration_schema_exports():
    """Every exported calibration schema is one of the calibration types."""
    exported = {path.name for path in (SCHEMA_DIR / "calibration").glob("*.json")}
    expected = {f"{schema.__name__}.json" for schema in CALIBRATION_DATASET_SCHEMAS}
    assert exported == expected
