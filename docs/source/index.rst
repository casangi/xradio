XRADIO - Xarray Radio Astronomy Data I/O
========================================

XRADIO (Xarray Radio Astronomy Data I/O) makes working with radio astronomy data in Python simple, efficient, and fun!

XRADIO implements the **Measurement Set** |MSV4_SCHEMA_VERSION| schema, designed for storing radio interferometer and single-dish telescope data for offline processing. Other schemas are being developed, among them the **Image** |IMAGE_SCHEMA_VERSION| schema for sky and aperture images, described in the section :doc:`Image <image_data/overview>`, and the **Calibration** |CALIBRATION_SCHEMA_VERSION| schema for calibration solutions, described in the section :doc:`Calibration <calibration/overview>`.

For a general overview of XRADIO and the schemas included in it, see the section :doc:`Overview <overview>` (it is recommended to pay special attention to the Foundational Reading subsection).
More information on XRADIO development can be found in the section :doc:`Development <development>`.
The rules shared by all schemas are in the section :doc:`Conventions <conventions>`.
The Measurement Set |MSV4_SCHEMA_VERSION| is described in the section :doc:`Measurement Set v4 <measurement_set/overview>`.


.. toctree::
   :hidden:
   :maxdepth: 2

   overview
   development
   conventions

.. toctree::
   :hidden:
   :maxdepth: 5
   :caption: Measurement Set v4

   measurement_set/overview
   measurement_set/tutorials_guides
   measurement_set/schema
   measurement_set/api

.. toctree::
   :hidden:
   :maxdepth: 5
   :caption: Image (under development)

   image_data/overview
   image_data/tutorials/index
   image_data/schema
   image_data/api

.. toctree::
   :hidden:
   :maxdepth: 5
   :caption: Calibration (under development)

   calibration/overview
   calibration/schema

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: Common

   measures
   schema

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
