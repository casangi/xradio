"""A read-only array of ascending indices, shared by the table readers."""

import numpy as np

# Ascending indices 0 to 2**16 - 1, read-only. The indices of an ascending
# range within them are taken as a view of them, not made as a new array,
# which under threads would cost a hand-off of the GIL for every slice of
# every read:
# - the indices of the slices of a key (backend_arrays.normalize_outer_key):
#   numpy's arange releases the GIL for more than two values;
# - the cell slices of a read into an array, given to arcae as index arrays
#   (casacore_from_arcae, table._getcol_into): arcae copies the indices of a
#   slice into a vector without the GIL, and takes an int64 array as it is.
INDICES = np.arange(2**16, dtype=np.int64)
INDICES.flags.writeable = False
