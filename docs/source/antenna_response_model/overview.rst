Overview
========

An antenna response model (short name ``arm``) describes the complex voltage response of one type of antenna, or of
single antennas, for simulation and imaging. The first type of model holds the illumination of the aperture as
coefficients of Zernike polynomials, for each frequency and each element of the Jones matrix (``zpc_xds``, see
:py:class:`~xradio.antenna_response_model.schema.ZernikePolynomialCoefficientsXds`). The Fourier transform of the
illumination is the voltage pattern of the antenna. Other types can follow. They share the fields of
:py:class:`~xradio.antenna_response_model.schema.AntennaResponseModelXdsBase`.

The current version of the Zernike polynomial coefficients schema is |ZPC_SCHEMA_VERSION|. Each dataset records the
version it conforms to in its ``schema_version`` attribute. The schema is under development; its versions follow the
rules of the `schema versioning <../overview.rst#Schema-Versioning>`__ section.

The frame, the basis, the sign of the transform, the Jones matrices and the normalization are defined on the
:ref:`Conventions page <antenna response model conventions>`.

Schema Layout
-------------

.. code-block:: text

   Dimensions:   ([elevation,] frequency, polarization, coefficient)
   Coordinates:
       frequency     (frequency)     float64      Hz, observer TOPO
       polarization  (polarization)  str          RR, RL, LR, LL or XX, XY, YX, YY, or one or both
                                                  parallel hands: elements of the Jones matrix
       coefficient   (coefficient)   int64        OSA/ANSI index of each term, any increasing set that includes 0
       elevation     (elevation)     float64      rad, optional
   Data variables:
       ZERNIKE_POLYNOMIAL_COEFFICIENTS  ([elevation,] frequency, polarization, coefficient)  complex128
       ZERNIKE_RADIUS                   ([elevation,] frequency)                             float64, m
       ZERNIKE_AXIS_RATIO               ([elevation,] frequency)                             float64, optional

The :doc:`Schema <schema>` page gives all fields and attributes.

Stores
------

A store ends in ``.arm.zarr``. It is an ``xarray.DataTree`` with one model dataset in each node, for example the models
of one band of a telescope. The root attribute ``default_node`` names the node to use when no other is chosen:

.. code-block:: python

   from xradio.antenna_response_model import check_arm, open_antenna_response_model

   arm_xdt = open_antenna_response_model("evla_L.arm.zarr")
   zpc_xds = arm_xdt[arm_xdt.attrs["default_node"]].to_dataset()

A data group of the dataset names the variables that belong together:

.. code-block:: python

   group = zpc_xds.attrs["data_groups"]["base"]
   coefficients = zpc_xds[group["coefficients"]]
   radius = zpc_xds[group["zernike_radius"]]
   axis_ratio = zpc_xds[group["zernike_axis_ratio"]] if group.get("zernike_axis_ratio") else 1.0

To make a dataset, call its class. The class sets the attributes that have only one value, and raises an error when the
dataset breaks a rule of the schema:

.. code-block:: python

   from xradio.antenna_response_model import ZernikePolynomialCoefficientsXds
   from xradio.antenna_response_model.schema import ZPC_SCHEMA_VERSION

   zpc_xds = ZernikePolynomialCoefficientsXds(
       frequency=[1.0e9, 1.1e9],
       polarization=["RR", "RL", "LR", "LL"],
       coefficient=[0, 3, 4, 5],
       ZERNIKE_POLYNOMIAL_COEFFICIENTS=coefficients,  # complex, shape (2, 4, 4)
       ZERNIKE_RADIUS=[12.5, 12.5],
       data_groups={
           "base": {
               "coefficients": "ZERNIKE_POLYNOMIAL_COEFFICIENTS",
               "zernike_radius": "ZERNIKE_RADIUS",
           }
       },
       normalization="jones_beam_center",
       telescope_name="EVLA",
       dish_diameter={"data": 25.0, "dims": [], "attrs": {"units": "m", "type": "quantity"}},
       max_radius_1ghz={"data": 0.033, "dims": [], "attrs": {"units": "rad", "type": "quantity"}},
       schema_version=ZPC_SCHEMA_VERSION,
       creator={"software_name": "my_fit.py", "version": "1.0"},
       provenance={"method": "fit to holography", "max_radius_1ghz": "largest radius of the raster"},
   )

To write a store:

.. code-block:: python

   import xarray as xr

   arm_xdt = xr.DataTree.from_dict(
       {"/evla_l_ray_traced_66term": full_xds, "/evla_l_ray_traced_sparse": sparse_xds}
   )
   arm_xdt.attrs["default_node"] = "evla_l_ray_traced_66term"
   check_arm(arm_xdt).expect()
   arm_xdt.to_zarr("evla_L.arm.zarr", zarr_format=3)

The names of the nodes are labels. The usual form is telescope, antenna type (for a telescope with several types), band,
method and variant. To find the model of an antenna, use the attributes of the datasets:

- Keep the nodes with the ``telescope_name`` of the antenna and with its type in ``antenna_type``. A node without
  ``antenna_type`` holds for all antennas of its telescope, and a node with ``antenna_names`` for these antennas only. A
  Measurement Set does not store the type. For ALMA it is the first two letters of ``antenna_name``, for example ``DV``.
- Choose the ``band`` and the ``model_method``. Nodes that still agree are variants of one model, for example with all
  terms and with few. Choose by the number of terms and by ``max_radius_1ghz``.
- An antenna without such a node has no model in the store. ``default_node`` holds only for the antennas that its node
  describes.
