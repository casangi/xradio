Calibration Schema
==================

.. automodule:: xradio.calibration_set.schema

.. autodata:: xradio.calibration_set.schema.CALIBRATION_SCHEMA_VERSION

.. autodata:: xradio.calibration_set.schema.CALIBRATION_DATASET_SCHEMAS
   :no-value:

.. _calibration datasets:

Calibration Datasets
--------------------

Phenomenological gain
~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: xradio.calibration_set.schema.PhenomenologicalGainXds()

   .. xradio_dataset_schema_table:: xradio.calibration_set.schema.PhenomenologicalGainXds

Antenna gain
~~~~~~~~~~~~

.. autoclass:: xradio.calibration_set.schema.AntennaGainXds()

   .. xradio_dataset_schema_table:: xradio.calibration_set.schema.AntennaGainXds

Tropospheric gain
~~~~~~~~~~~~~~~~~

.. autoclass:: xradio.calibration_set.schema.TroposphericGainXds()

   .. xradio_dataset_schema_table:: xradio.calibration_set.schema.TroposphericGainXds

Opacity
~~~~~~~

.. autoclass:: xradio.calibration_set.schema.OpacityXds()

   .. xradio_dataset_schema_table:: xradio.calibration_set.schema.OpacityXds

Bandpass
~~~~~~~~

.. autoclass:: xradio.calibration_set.schema.BandpassXds()

   .. xradio_dataset_schema_table:: xradio.calibration_set.schema.BandpassXds

Leakage
~~~~~~~

.. autoclass:: xradio.calibration_set.schema.LeakageXds()

   .. xradio_dataset_schema_table:: xradio.calibration_set.schema.LeakageXds

Delay
~~~~~

.. autoclass:: xradio.calibration_set.schema.DelayXds()

   .. xradio_dataset_schema_table:: xradio.calibration_set.schema.DelayXds

Antenna positions
~~~~~~~~~~~~~~~~~

.. autoclass:: xradio.calibration_set.schema.AntennaPositionsXds()

   .. xradio_dataset_schema_table:: xradio.calibration_set.schema.AntennaPositionsXds

Fringe fit
~~~~~~~~~~

.. autoclass:: xradio.calibration_set.schema.FringeFitXds()

   .. xradio_dataset_schema_table:: xradio.calibration_set.schema.FringeFitXds

Ionosphere
~~~~~~~~~~

.. autoclass:: xradio.calibration_set.schema.IonosphereXds()

   .. xradio_dataset_schema_table:: xradio.calibration_set.schema.IonosphereXds

.. _calibration dataset bases:

Dataset Bases
-------------

The calibration dataset schemas derive from these bases, as can the schema
of an extension calibration type (see :ref:`extension datasets`).

.. autoclass:: xradio.calibration_set.schema.CalibrationXdsBase()

.. autoclass:: xradio.calibration_set.schema.DirectionalCalibrationXdsBase()

.. autoclass:: xradio.calibration_set.schema.SpectralCalibrationXdsBase()

.. _calibration data arrays:

Data Arrays
-----------

The quantities in units that the xradio schemas share (radians, seconds,
meters and electrons per square meter) are the quantity arrays of the
:ref:`measures`.

.. autoclass:: xradio.calibration_set.schema.GainArray()

   .. xradio_array_schema_table:: xradio.calibration_set.schema.GainArray

.. autoclass:: xradio.calibration_set.schema.QuantityDimensionlessArray()

   .. xradio_array_schema_table:: xradio.calibration_set.schema.QuantityDimensionlessArray

.. autoclass:: xradio.calibration_set.schema.SolutionFlagArray()

   .. xradio_array_schema_table:: xradio.calibration_set.schema.SolutionFlagArray

.. autoclass:: xradio.calibration_set.schema.TimeSamplingArray()

   .. xradio_array_schema_table:: xradio.calibration_set.schema.TimeSamplingArray

.. autoclass:: xradio.calibration_set.schema.FrequencyCentroidArray()

   .. xradio_array_schema_table:: xradio.calibration_set.schema.FrequencyCentroidArray

.. autoclass:: xradio.calibration_set.schema.EffectiveChannelWidthArray()

   .. xradio_array_schema_table:: xradio.calibration_set.schema.EffectiveChannelWidthArray

.. _calibration coordinates:

Coordinates
-----------

.. autoclass:: xradio.calibration_set.schema.TimeCoordArray()

   .. xradio_array_schema_table:: xradio.calibration_set.schema.TimeCoordArray

.. autoclass:: xradio.calibration_set.schema.FrequencyCoordArray()

   .. xradio_array_schema_table:: xradio.calibration_set.schema.FrequencyCoordArray

.. autoclass:: xradio.calibration_set.schema.AntennaNameArray()

   .. xradio_array_schema_table:: xradio.calibration_set.schema.AntennaNameArray

.. autoclass:: xradio.calibration_set.schema.ReceptorLabelArray()

   .. xradio_array_schema_table:: xradio.calibration_set.schema.ReceptorLabelArray

.. autoclass:: xradio.calibration_set.schema.ParameterLabelArray()

   .. xradio_array_schema_table:: xradio.calibration_set.schema.ParameterLabelArray

.. autoclass:: xradio.calibration_set.schema.DirectionCoordArray()

   .. xradio_array_schema_table:: xradio.calibration_set.schema.DirectionCoordArray

.. autoclass:: xradio.calibration_set.schema.ScanArray()

   .. xradio_array_schema_table:: xradio.calibration_set.schema.ScanArray

.. _calibration info dictionaries:

Info Dictionaries
-----------------

.. autoclass:: xradio.calibration_set.schema.CreatorDict()

   .. xradio_dict_schema_table:: xradio.calibration_set.schema.CreatorDict
