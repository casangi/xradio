Overview
========

The calibration schema defines how the solutions of calibration solves are
represented in memory, as datasets of n-dimensional arrays labeled with
coordinates (see :doc:`Introduction <../overview>`). Each solve gives one
dataset, of one calibration type: for example the bandpass of each antenna,
or the phases, delays and rates of a fringe fit. Each calibration type has a
dataset schema of its own, which fixes the ``type`` attribute of its datasets
(the name of the type followed by ``_calibration``, for example
``bandpass_calibration``), so that
:py:func:`~xradio.schema.check.check_datatree` checks every calibration
dataset of a data tree against the schema of its type. The calibration
datasets are held in a data tree of their own.

The calibration schema follows the conventions of the :doc:`Measurement Set
v4 <../measurement_set/overview>` schema and shares its coordinates and
measures (see :ref:`measures`): calibration datasets use the antenna names,
receptor labels and spectral window names of the measurement sets they
calibrate.

The current version of the calibration schema is
|CALIBRATION_SCHEMA_VERSION|, and every calibration dataset records the
version it conforms to in its ``schema_version`` attribute. The schema is
under development; its versions follow the rules of the `schema versioning
<../overview.rst#Schema-Versioning>`__ section. Its calibration types and
conventions are translated from the `gain-skeletons
<https://github.com/JSKenyon/gain-skeletons>`__ demonstrator, following the
correspondence of `VIPER-CalSchemaSynthesis
<https://github.com/dessmalljive/VIPER-CalSchemaSynthesis>`__.

Calibration Types
-----------------

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Calibration
     - Dataset schema
     - Quantities
   * - General Jones matrix (``J``)
     - :py:class:`~xradio.calibration_set.schema.PhenomenologicalGainXds`
     - ``GAIN``: every element of the Jones matrix
   * - Electronic gain (``G``)
     - :py:class:`~xradio.calibration_set.schema.AntennaGainXds`
     - ``GAIN``: the diagonal of the Jones matrix
   * - Tropospheric gain (``T``)
     - :py:class:`~xradio.calibration_set.schema.TroposphericGainXds`
     - ``GAIN``: one complex gain per antenna
   * - Atmospheric opacity
     - :py:class:`~xradio.calibration_set.schema.OpacityXds`
     - ``OPACITY``
   * - Bandpass (``B``)
     - :py:class:`~xradio.calibration_set.schema.BandpassXds`
     - ``GAIN``: the diagonal of the Jones matrix, per channel
   * - Polarization leakage (``D``)
     - :py:class:`~xradio.calibration_set.schema.LeakageXds`
     - ``GAIN``: the off-diagonal elements of the Jones matrix
   * - Delay (``K``)
     - :py:class:`~xradio.calibration_set.schema.DelayXds`
     - ``PHASE``, ``DELAY``
   * - Antenna positions
     - :py:class:`~xradio.calibration_set.schema.AntennaPositionsXds`
     - ``ANTENNA_POSITION_OFFSET``
   * - Fringe fit
     - :py:class:`~xradio.calibration_set.schema.FringeFitXds`
     - ``PHASE``, ``DELAY``, ``RATE``, ``DISPERSIVE_DELAY``
   * - Ionosphere
     - :py:class:`~xradio.calibration_set.schema.IonosphereXds`
     - ``TOTAL_ELECTRON_CONTENT``

The catalogue covers the range of shapes that calibration data takes, without
being exhaustive: an application can declare a calibration type that it lacks
as an extension dataset (see :ref:`extension datasets`).

Schema Layout
-------------

Each calibrated quantity is a data variable of its own, with one ``units``
attribute and exactly the dimensions on which it depends, ordered
``direction``, ``time``, ``antenna_name``, ``frequency``, ``receptor_label``,
then the components of the quantity. Every type but the antenna positions may
have the ``direction`` dimension, for direction-dependent solutions. A Jones
matrix has its rows on ``receptor_label`` and its columns on
``parameter_label``. Each dataset has one boolean ``FLAG``, with a value for
each receptor; each quantity may have its standard error, and each solution
its signal-to-noise ratio. The :doc:`Calibration Schema <schema>` gives the
conventions in full.
