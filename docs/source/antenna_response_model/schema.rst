Antenna Response Model Schema
=============================

.. automodule:: xradio.antenna_response_model.schema

.. autofunction:: xradio.antenna_response_model.schema.check_zpc

.. autofunction:: xradio.antenna_response_model.schema.check_arm

.. _antenna response model datasets:

Datasets
--------

.. autoclass:: xradio.antenna_response_model.schema.AntennaResponseModelXdsBase()

.. autoclass:: xradio.antenna_response_model.schema.ZernikePolynomialCoefficientsXds()

   .. xradio_dataset_schema_table:: xradio.antenna_response_model.schema.ZernikePolynomialCoefficientsXds

.. _antenna response model data groups dictionary:

Data groups
-----------

.. autoclass:: xradio.antenna_response_model.schema.DataGroupsDict()

   .. xradio_dict_schema_table:: xradio.antenna_response_model.schema.DataGroupsDict

.. autoclass:: xradio.antenna_response_model.schema.DataGroupDict()

   .. xradio_dict_schema_table:: xradio.antenna_response_model.schema.DataGroupDict

.. autoclass:: xradio.antenna_response_model.schema.ZernikeDataGroupsDict()

   .. xradio_dict_schema_table:: xradio.antenna_response_model.schema.ZernikeDataGroupsDict

.. autoclass:: xradio.antenna_response_model.schema.ZernikeDataGroupDict()

   .. xradio_dict_schema_table:: xradio.antenna_response_model.schema.ZernikeDataGroupDict

.. _antenna response model data arrays:

Data Arrays
-----------

.. autoclass:: xradio.antenna_response_model.schema.ZernikePolynomialCoefficientsArray()

   .. xradio_array_schema_table:: xradio.antenna_response_model.schema.ZernikePolynomialCoefficientsArray

.. autoclass:: xradio.antenna_response_model.schema.ZernikeRadiusArray()

   .. xradio_array_schema_table:: xradio.antenna_response_model.schema.ZernikeRadiusArray

.. autoclass:: xradio.antenna_response_model.schema.ZernikeAxisRatioArray()

   .. xradio_array_schema_table:: xradio.antenna_response_model.schema.ZernikeAxisRatioArray

.. _antenna response model coordinates:

Coordinates
-----------

.. autoclass:: xradio.antenna_response_model.schema.FrequencyCoordArray()

   .. xradio_array_schema_table:: xradio.antenna_response_model.schema.FrequencyCoordArray

.. autoclass:: xradio.antenna_response_model.schema.CoefficientCoordArray()

   .. xradio_array_schema_table:: xradio.antenna_response_model.schema.CoefficientCoordArray

.. autoclass:: xradio.antenna_response_model.schema.ElevationCoordArray()

   .. xradio_array_schema_table:: xradio.antenna_response_model.schema.ElevationCoordArray

.. _antenna response model vocabularies:

Vocabularies
------------

.. autodata:: xradio.antenna_response_model.schema.AllowedNormalizations

.. autodata:: xradio.antenna_response_model.schema.AllowedModelMethods

.. _antenna response model info dictionaries:

Info dictionaries
-----------------

.. autoclass:: xradio.antenna_response_model.schema.CreatorDict()

   .. xradio_dict_schema_table:: xradio.antenna_response_model.schema.CreatorDict

.. autoclass:: xradio.antenna_response_model.schema.OriginDict()

   .. xradio_dict_schema_table:: xradio.antenna_response_model.schema.OriginDict
