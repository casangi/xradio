"""
Antenna response model API: the schema of the models, their checks and the
function that opens a store.
"""

from xradio.antenna_response_model.open_antenna_response_model import (
    open_antenna_response_model,
)

# Importing the schema module registers the dataset type and its check with
# the schema checker (xradio.schema.check.check_datatree).
from xradio.antenna_response_model.schema import (
    AntennaResponseModelXdsBase,
    ZernikePolynomialCoefficientsXds,
    check_arm,
    check_zpc,
)

__all__ = [
    "AntennaResponseModelXdsBase",
    "ZernikePolynomialCoefficientsXds",
    "check_arm",
    "check_zpc",
    "open_antenna_response_model",
]
