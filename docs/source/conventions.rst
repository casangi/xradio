Conventions
===========

These conventions apply to all XRADIO schemas.

Time and frequency order
------------------------

The ``time`` and ``frequency`` coordinates must always increase. Their step does not have to be constant, but a value
cannot repeat.

XRADIO handles data stored in another order as follows:

- :py:func:`~xradio.measurement_set.convert_msv2_to_processing_set` always gives increasing times, and sorts the
  frequencies of a spectral window. A repeated frequency is an error.
- The lazy readers reverse a decreasing axis on the fly: :py:func:`~xradio.measurement_set.open_msv2`, ``open_asdm``,
  :py:func:`~xradio.image.open_image` for CASA and FITS images, and :py:func:`~xradio.image.load_image` for CASA images.
- These readers raise an error for an axis that neither increases nor decreases. Convert the data, or fix the order with
  CASA: for a Measurement Set, ``split`` or ``mstransform`` with the channel ranges in frequency order. Images cannot be
  converted: fix their spectral axis, for example with CASA.
- ``frequency_system_cal`` of ``system_calibration_xds`` holds the frequencies of the spectral window, increasing, with
  the spectra reversed for a decreasing window. CASA selects, averages or reorders the channels of a spectral window
  without changing SYSCAL. For such a window, the spectra keep their order and have no ``frequency_system_cal``
  coordinate, as the Measurement Set does not give their frequencies.

Datasets created in other ways, and Processing Sets and zarr images already stored, are not checked. The schema check of
the antenna response models tests the order of their frequencies.

Names
-----

Names are descriptive. Data variables are ``UPPER_SNAKE`` case, for example ``VISIBILITY`` and ``SKY``; coordinates
and attributes are ``lower_snake`` case, for example ``baseline_id`` and ``schema_version``. Values taken from external
standards keep their spelling: casacore frame names such as ``TOPO``, Stokes labels such as ``RR``, and astropy frame
names such as ``fk5``. The UID attributes of the observation information (``project_UID``, ...) keep the ASDM
spelling, and the image ``sub_type`` values are casacore's image types without spaces (``ColumnDensity``).

Coordinates and frames
----------------------

Coordinates follow one rule, the WCS longitude rule, in every frame. Every pair of direction coordinates is
(longitude-like, latitude-like), and each coordinate increases with its angle. A sign is never flipped inside a frame.

.. list-table::
   :header-rows: 1

   * - Frame
     - Longitude
     - Latitude
     - Pairs
   * - equatorial: sky images, Measurement Set v4
     - right ascension
     - declination
     - image (``l``, ``m``); the (``u``, ``v``) of UVW, with ``w`` towards the source
   * - alt-az: antennas, voltage patterns
     - azimuth
     - elevation
     - voltage pattern (``l``, ``m``); aperture (``x``, ``y``) of the `Antenna response models`_

- In a sky image, ``l`` increases towards the east and ``m`` towards the north, measured from the reference direction
  (see :py:class:`~xradio.image.schema.LCoordArray` and :py:class:`~xradio.image.schema.MCoordArray`); for the SIN
  projection they are the direction cosines of AIPS Memo 27. Images in the galactic frame follow the same rule with
  galactic longitude and latitude.
- In a voltage pattern in the alt-az frame, ``l`` increases towards increasing azimuth and ``m`` towards increasing
  elevation (see :py:class:`~xradio.image.schema.VoltagePatternArray`).
- Direction labels list the longitude first: ``ra, dec`` (``sky_dir_label``), ``lon, lat`` (``ellipsoid_dir_label``)
  and ``az, alt`` (``local_sky_dir_label``).

UVW
---

As in :py:class:`~xradio.measurement_set.schema.UvwArray`: ``u`` points towards increasing longitude, ``v`` lies in the
plane through the source and the pole, and ``w`` points towards the source. The baseline is antenna 1 minus antenna 2
(the "first-plus" convention of DiFX). UVW are in meters, in the frame given by their ``frame`` attribute. This
definition also determines the sign of the phase of ``VISIBILITY``.

Fourier transforms
------------------

The aperture plane coordinates ``u`` and ``v`` of images are the Fourier conjugates of ``l`` and ``m``, in wavelengths
(``units`` ``"lambda"``, see :py:class:`~xradio.image.schema.UCoordArray`). The gridded visibilities (``VISIBILITY``)
and weights (``UV_SAMPLING``) of an image dataset give the images through a Fourier transform, and the aperture
(``APERTURE``) is the Fourier transform of the primary beam (see :py:class:`~xradio.image.schema.ApertureArray`). The
image schemas do not fix the sign or the normalization of these transforms. The transform of the
`Antenna response models`_ is fixed. It gives the voltage pattern of an illumination. ``APERTURE`` belongs to the power
pattern, so it is the correlation of two illuminations.

Pixel indexing
--------------

- Image data variables have the dimensions ``(time, frequency, polarization, l, m)`` on the sky plane and
  ``(time, frequency, polarization, u, v)`` on the aperture plane, so their arrays are indexed ``[..., l, m]``. FITS
  files store the transpose, ``(m, l)`` in numpy order; the FITS reader and writer convert. Images of polynomial terms
  have ``frequency_polynomial`` or ``frequency_polynomial_moment`` in the place of ``frequency``, and
  ``time_polynomial`` in the place of ``time`` (see :py:class:`~xradio.image.schema.FrequencyPolynomialCoordArray`),
  and a type ending in ``_polynomial`` (for example ``sky_polynomial``).
- Pixel indices keep their FITS meaning: the readers keep the sign of ``CDELT``, so in the usual orientation ``l``
  decreases with the pixel index, as right ascension does, and the ``make_empty_*`` factories make sky images that
  way. Going between ``(l, m)`` and ``(m, l)`` arrays is a transpose, never a flip.
- Coordinate values belong to the pixel centres: along a linear axis, the value at index ``i`` is
  ``crval + (i - crpix) * cdelt``, where ``crpix`` is the reference pixel (``l`` and ``m`` are 0 there).
- Reference pixels are counted from 0. FITS ``CRPIX`` counts from 1, so the FITS reader subtracts 1 and the writer adds
  1.
- The reference pixel is where ``l = m = 0`` (``u = v = 0``). It may lie outside the image and need not be an integer.
  The ``make_empty_*`` factories put it at index ``n // 2`` of an axis with ``n`` pixels.

Sky image pixels and FITS WCS
-----------------------------

:py:meth:`~xradio.image.image_xds.ImageXdsAccessor.get_fits_header` gives the FITS header that
:py:func:`~xradio.image.write_image` writes for a sky image, and
:py:meth:`~xradio.image.image_xds.ImageXdsAccessor.get_wcs` its astropy WCS. Both describe the pixels as the FITS file
stores them, the transpose of the dataset's (see `Pixel indexing`_):

- The celestial WCS has pixel axis 0 along ``l`` and pixel axis 1 along ``m``: ``pixel_to_world(i_l, i_m)`` takes the
  dataset's ``l`` and ``m`` indices and gives positions in the image's frame (``RA``/``DEC`` axes for ``fk4``,
  ``fk5`` and ``icrs``, ``GLON``/``GLAT`` for ``galactic``). Its ``array_shape`` is ``(m, l)``, the order of FITS
  data in numpy, so transpose a sky plane to use it with the WCS.
- The WCS of all the axes of the file (``get_wcs(celestial=False)``) has the axes ``l``, ``m``, ``STOKES`` and
  ``FREQ``, and no time axis: a FITS file holds one time plane, whose time is in ``DATE-OBS`` and ``MJD-OBS``.
- A FITS ``STOKES`` axis must be linear in the FITS polarization codes, so FITS files store four correlations in
  canonical order (see `Polarization`_), RR, RL, LR, LL (XX, XY, YX, YY), as RR, LL, RL, LR (XX, YY, XY, YX). The
  readers restore the canonical order; the header and the full WCS follow the order of the file.

Units and time
--------------

- Quantities and measures give their units in a ``units`` attribute. The image ``l`` and ``m`` coordinates have no
  ``units``: they are in radians (dimensionless direction cosines for the SIN projection). The unit values the schemas
  fix are ``s``, ``Hz``, ``m``, ``rad``, ``m/s`` and, for Doppler shifts, ``ratio``, plus ``K``, ``K/Jy``, ``Pa``,
  ``/m^2`` and ``dimensionless`` in the Measurement Set. Image ``u`` and ``v`` are in wavelengths (``lambda``) and
  image times in days (``d``) or seconds. Data values carry their own units, for example ``Jy`` for ``VISIBILITY``.
- A quantity that is an attribute is a dictionary, for example
  ``{"data": 25.0, "dims": [], "attrs": {"units": "m", "type": "quantity"}}``.
- Times are floating point numbers since an epoch, interpreted as :py:class:`astropy.time.Time` with the ``units``,
  ``format`` and ``scale`` attributes: first as a quantity in ``units``, then in ``format``
  (see :py:class:`~xradio.schema.measures.TimeArray`). Measurement Set v4 times are in seconds, by default in format
  ``unix`` and scale ``utc``; image times are by default in days, format ``mjd`` and scale ``utc``.
- Time scales are astropy's: ``tai``, ``tcb``, ``tcg``, ``tdb``, ``tt``, ``ut1`` and ``utc``. Formats are ``unix``,
  ``mjd``, ``cxcsec`` and ``gps``. The image readers translate casacore epoch references (and FITS ``TIMESYS``) with
  :py:data:`~xradio.schema.measures.CASACORE_EPOCH_REF_TO_SCALE`; converting or opening a Measurement Set v2
  translates only ``UTC`` and ``TAI`` and keeps other references as they are.

Measures and frames
-------------------

Measures follow astropy's conventions (see :ref:`measures`). Frame values are astropy's names, except where xradio
does not translate a casacore frame: those keep their casacore names (``TOPO``, ``BARY``, ...). The ``observer`` of a
spectral coordinate stores only the name of the frame the observer is stationary relative to, where astropy's
``observer`` is a full coordinate. The table lists the values and where each comes from; the frame of an image's
spectral axis and of its telescope position use casacore names.

.. list-table::
   :header-rows: 1

   * - Measure
     - Values
     - From
   * - sky coordinates (``frame``)
     - ``icrs``, ``fk5``, ``fk4``, ``galactic``, ``altaz``, ... (astropy frame names, except ``fk4noterms``, which
       astropy spells ``fk4noeterms``)
     - astropy
   * - UVW (``frame``)
     - ``fk5``, ``icrs``; ``APP`` (apparent geocentric, WSRT)
     - astropy; casacore
   * - spectral coordinates (``observer``)
     - ``gcrs``, ``icrs``, ``hcrs``, ``lsrk``, ``lsrd``, ``lsr``; ``REST``, ``BARY``, ``TOPO``, ``GALACTO``, ``LGROUP``,
       ``CMB``
     - astropy; casacore
   * - image spectral axis (``frame``)
     - ``REST``, ``LSRK``, ``LSRD``, ``BARY``, ``GEO``, ``TOPO``, ``GALACTO``, ``LGROUP``, ``CMB``; the
       ``make_empty_*`` factories can also give ``icrs``, ``hcrs`` or ``lsr``
     - casacore; astropy
   * - Earth locations (``frame``)
     - ``ITRS`` (translated from casacore's ``ITRF``)
     - astropy
   * - image telescope position (``frame``)
     - ``ITRF``
     - casacore
   * - native pole of an image projection (``frame``)
     - ``NATIVE_PROJECTION``
     - xradio
   * - Doppler (``doppler_type``)
     - ``radio``, ``optical``, ``z``, ``ratio``, ``true``, ``relativistic``, ``beta``, ``gamma``
     - casacore (astropy's ``SpectralCoord`` has ``radio``, ``optical`` and ``relativistic``)

The Measurement Set converters translate casacore direction references with
:py:data:`~xradio.schema.measures.CASACORE_DIRECTION_TO_FRAME` (``AZELGEO`` to ``altaz``, ``J2000`` to ``fk5``,
``ICRS`` to ``icrs``); the CASA image reader translates ``J2000`` to ``fk5`` (equinox ``j2000.0``), ``B1950`` to
``fk4`` (``b1950.0``), and ``GALACTIC`` and ``ICRS`` to ``galactic`` and ``icrs``. Spectral frames translate with
:py:data:`~xradio.schema.measures.CASACORE_TO_OBSERVER`: ``LSRK`` to ``lsrk``, ``LSRD`` to ``lsrd`` and ``GEO`` to
``gcrs``; the other frames keep their casacore names (see
:py:data:`~xradio.schema.measures.AllowedSpectralCoordFrames`).

Polarization
------------

Polarization labels are the casacore ``Stokes`` names (:py:data:`~xradio.schema.polarization.CASACORE_STOKES_TYPES`).
The canonical order is I, Q, U, V; RR, RL, LR, LL; XX, XY, YX, YY
(:py:data:`~xradio.schema.polarization.CANONICAL_POLARIZATION_ORDER`), so that the correlations of a pair of feeds
are in 2x2 Jones matrix order. Images keep this order: the readers return it, the ``make_empty_*`` factories require
it and :py:func:`~xradio.image.schema.check_image` reports any other (with
:py:func:`~xradio.schema.polarization.check_polarization_order`). The MSv2 converter keeps the correlation order of
the MSv2 (its ``CORR_TYPE``), and nothing checks the order of Measurement Set v4 correlations. The labels of voltage
patterns and of antenna response models name the elements of a Jones matrix (see `Jones matrices`_).

Flags
-----

A flag that is ``True`` means that the data are invalid. Image flags
(:py:class:`~xradio.image.schema.FlagArray`) are boolean. Measurement Set v4 flags
(:py:class:`~xradio.measurement_set.schema.FlagArray`) are boolean or unsigned integers: nonzero means invalid, and the
bits follow the ``flag_bits`` attribute (see :ref:`flag bits`). The deconvolution mask of an image
(:py:class:`~xradio.image.schema.MaskArray`) is the opposite: nonzero or ``True`` means selected. casacore image masks
are ``True`` for valid pixels, so the CASA image reader and writer invert them; the FITS reader flags ``NaN`` pixels
(unless it is called with ``compute_mask=False``).

Beam parameters
---------------

Gaussian beam fit parameters (:py:class:`~xradio.image.schema.BeamFitParamsArray`) are labelled ``major``, ``minor``
and ``pa``, in this order, and are in radians. As in FITS and casacore, ``major`` and ``minor`` are the full widths at
half maximum (FWHM) of the major and minor axes, and ``pa`` is the position angle of the major axis, measured from
north through east. casacore's ``positionangle`` is ``pa``; the FITS header cards ``BMAJ``, ``BMIN`` and ``BPA`` are
in degrees.

.. _antenna response model conventions:

Antenna response models
-----------------------

These rules apply to the datasets of :py:mod:`xradio.antenna_response_model.schema`. A model describes one type of
antenna, or single antennas, in axes that are fixed to the antenna.

Zernike basis
~~~~~~~~~~~~~

The illumination of the aperture is ``A(x, y) = sum over j of c_j Z_j(x, y)`` for ``x^2 + y^2 <= 1``, and 0 outside. The
shadows of the central blockage and of the support legs are part of ``A``, so a fit to the illumination covers the whole
disc. ``x`` and ``y`` are positions on the aperture, measured from the centre of the disc and divided by its radii
``a_x`` and ``a_y`` (see `Beam of the aperture`_), so they have no unit. With ``x = rho cos(theta)`` and
``y = rho sin(theta)``, ``theta`` starts at ``+x`` and increases towards ``+y``. The functions of the basis
``zernike_osa`` are::

    Z_j = N R(rho) cos(m theta)      for m >= 0
    Z_j = N R(rho) sin(|m| theta)    for m < 0

    j = (n (n + 2) + m) / 2          with n = 0, 1, 2, ... and m = -n, -n + 2, ..., n
    N = sqrt(n + 1)                  for m = 0
    N = sqrt(2 (n + 1))              for all other m
    R(rho) = sum over s = 0, ..., (n - |m|) / 2 of
             (-1)^s (n - s)! / (s! ((n + |m|) / 2 - s)! ((n - |m|) / 2 - s)!) rho^(n - 2 s)

- ``n`` is the radial order, ``m`` the azimuthal frequency and ``R(1) = 1``. From the index follow
  ``n = floor((sqrt(8 j + 1) - 1) / 2)`` and ``m = 2 j - n (n + 2)``.
- The functions are orthonormal in the mean over the disc: ``(1 / pi)`` times the integral of ``Z_j Z_k`` is 1 for
  ``j = k`` and 0 for all other pairs. The first ones are ``Z_0 = 1``, ``Z_1 = 2 y``, ``Z_2 = 2 x``,
  ``Z_3 = 2 sqrt(6) x y``, ``Z_4 = sqrt(3) (2 rho^2 - 1)`` and ``Z_5 = sqrt(6) (x^2 - y^2)``.
- These formulas are the definition. They follow the functions, the normalization and the single index of the OSA/ANSI
  standard.
- The basis has no largest index. A dataset holds index 0 and the other indices of the fit, in increasing order. An
  index that is absent has the coefficient 0.

Antenna frame
~~~~~~~~~~~~~

``altaz`` is the frame of an altitude azimuth antenna. ``x`` and ``l`` increase towards increasing azimuth, ``y`` and
``m`` towards increasing elevation, as directions on the sky at the pointing centre. ``l`` and ``m`` are direction
cosines, those of a :py:class:`~xradio.image.schema.VoltagePatternArray` in the alt-az frame with the SIN projection.
``x`` and ``y`` are parallel to them, with no change of sign.

``l = m = 0`` is the beam centre, also called the beam axis: the direction in which the antenna points after its
pointing model was applied. Where this direction is not known, for example in a simulation, it is the mean of the
centres of the two parallel hands over the frequencies, at each elevation. It is one direction for all frequencies and
for all planes of the Jones matrix, so a motion of the beam with the frequency and a squint between the two receptors
stay in the model. A producer that fits a pattern with another zero point moves it to the beam centre and records the
offset in the attribute ``origin``, the provenance of the model. The coefficients no longer contain this offset.

The frame is defined for altitude azimuth mounts with an elevation of up to 90 degrees. Models for other mounts need
another value of ``aperture_frame``.

Beam of the aperture
~~~~~~~~~~~~~~~~~~~~

The voltage pattern is the Fourier transform of the illumination over the unit disc::

    V(l, m) = integral over x^2 + y^2 <= 1 of A(x, y) exp(+2 pi i (a_x x l + a_y y m) / lambda) dx dy

with ``a_x`` the ``zernike_radius`` of the data group in meters, ``a_y`` this radius times the ``zernike_axis_ratio`` of
the data group (1 when absent), and ``lambda`` the wavelength at the frequency at which the model is evaluated. The disc
is a circle or an ellipse with its axes along ``x`` and ``y`` on the aperture. For a ratio below 1 the beam is wider in
elevation. An ellipse with turned axes needs a circle that covers it, with ``A = 0`` between the two.

The transform holds for an aperture that is perpendicular to the pointing direction. For a station on the ground, with
the sine of the elevation as axis ratio, it leaves out a phase that grows with the square of the distance from the beam
centre. For a station with a diameter of 31 m, at 150 MHz and 30 degrees elevation, the error of ``V`` inside half power
is up to 0.03 of the peak.

The phase of ``V`` belongs to the centre of the disc. If this centre lies ``(d_x, d_y)`` meters from the line through
the antenna position (``ANTENNA_POSITION`` in a Measurement Set v4) in the pointing direction, as in an offset dish, the
antenna measures ``V exp(+2 pi i (d_x l + d_y m) / lambda)``. The factor cancels between equal antennas with the same
pointing and the same parallactic angle. A producer removes it from a measured beam and records ``(d_x, d_y)`` in
``origin``.

- On the axis ``V(0, 0) = pi c_0``, for each radius and each ratio. All other terms are 0 there.
- The transform of the function with the orders ``n`` and ``m`` is ``2 pi i^n N J_{n+1}(k) / k`` times ``cos(m phi)``
  for ``m >= 0`` or ``sin(|m| phi)`` for ``m < 0``. ``J_{n+1}`` is the Bessel function. ``k`` and ``phi`` are the length
  and the angle of the vector ``(2 pi / lambda) (a_x l, a_y m')``, with ``m'`` the direction coordinate ``m``.
- An aperture phase that increases towards ``+x`` moves the beam towards ``-l``: ``A exp(+i alpha x)`` has its peak at
  ``l = -alpha lambda / (2 pi a_x)``. The same holds for ``y`` and ``m``.
- The sign of the exponent belongs to signals with the time dependence ``exp(+i omega t)`` and to visibilities in which
  antenna 2 is conjugated. ``A(x, y)`` is then the illumination at the point ``(x, y)`` and not at the opposite one.
  Software with ``exp(-i omega t)`` gives the conjugate illumination and the conjugate beam: a producer conjugates them
  before the fit. Coefficients that give the conjugate beam with the transform above are corrected with
  ``c_j := (-1)^n conj(c_j)``.
- The model describes the beam for ``sqrt(l^2 + m^2)`` up to ``max_radius_1ghz`` times 1 GHz over the frequency. It says
  nothing about larger radii.

From the antenna to the sky
~~~~~~~~~~~~~~~~~~~~~~~~~~~

``q`` is the parallactic angle of this antenna: the position angle, from north through east, of the direction to its
zenith at the pointing centre ``(alpha_p, delta_p)``. The zenith is the upper end of its azimuth axis. North is the
direction to the pole of the frame of the image and of UVW, not to the pole of date. In the components (east, north) the
axes of the antenna are

- ``+x`` and ``+l``: ``(-cos q, sin q)``, position angle ``q - 90`` degrees;
- ``+y`` and ``+m``: ``(sin q, cos q)``, position angle ``q``.

With the matrix ``M(q) = [[-cos q, sin q], [sin q, cos q]]`` a direction has the components
``(l_east, m_north) = M(q) (l, m)``, measured from the pointing centre. ``M(q)`` is its own inverse. It is a reflection
and not a rotation, because azimuth increases to the west and right ascension to the east for a source with ``q = 0``.

For ``q = 0`` the axes ``+x`` and ``+y`` point west and north, for ``q = 90`` degrees north and east. For ``q = 53``
degrees they are ``(-0.602, 0.799)`` and ``(0.799, 0.602)`` in (east, north).

North turns over the field. Carry the axes of the antenna along the great circle from the pointing centre to
``(alpha, delta)``, at a constant angle to the circle. Their position angles there are the ones above with
``q_s = q + (alpha - alpha_p) sin(delta)`` in the place of ``q``, to first order in the distance. Use ``q_s`` for the
polarization of a source (see `Jones matrices`_) and ``q`` for its ``(l, m)``. With ``q_0``, the value of ``q_s`` at the
phase centre, a point ``r`` of the aperture has the components ``M(q_0) r`` along ``u`` and ``v`` of UVW.

Jones matrices
~~~~~~~~~~~~~~

A model holds the Jones matrix of one antenna, not correlations. The plane ``pq`` holds the illumination whose transform
is ``J_pq(l, m)``, the complex voltage of receptor ``p`` for an incident field with the polarization of receptor ``q``.
Away from the beam axis this is the polarization on the axis, carried along the great circle as above (Ludwig's third
definition). The planes are the elements of ``J = [[J_pp, J_pq], [J_qp, J_qq]]`` in row order. A model with the two
parallel hands holds the diagonal and says nothing about the cross hands. A model with one parallel hand, for example
from a receiver with one receptor, says nothing about the other receptor either. The labels ``X``, ``Y``, ``R`` and
``L`` are the names that the measurement sets of the telescope give to the receptors. They are not the axes ``x`` and
``y`` of the aperture.

``J`` is given in the basis of the receptors, which is fixed to the antenna. For a source in one direction, and without
the phase of the baseline, antennas 1 and 2 measure::

    V_12 = J_1 F_1 B F_2^H J_2^H
    B    = [[I + Q, U + i V], [U - i V, I - Q]]

``B`` is the brightness matrix in the basis (north, east) at the source, ``F = F(psi)`` takes the field from this basis
to the receptors, and ``^H`` is the conjugate transpose. Linear receptors have ``X`` at the position angle ``psi`` and
``Y`` always at ``psi + 90`` degrees, so ``F = [[cos psi, sin psi], [-sin psi, cos psi]]``. With the opposite sense of
``Y`` both cross hands change sign. For circular receptors multiply this matrix from the left with
``[[1, i], [1, -i]] / sqrt(2)``. For ``psi = 0`` this gives ``RR = I + V``, ``RL = Q + i U``, ``LR = Q - i U`` and
``LL = I - V``.

``psi`` is not part of a model. For an altitude azimuth antenna with the receiver on the dish it is ``q_s`` of the
source plus the receptor angle, ``ANTENNA_RECEPTOR_ANGLE`` in a Measurement Set v4. The receptor angle is the direction
of receptor ``X`` on the antenna: 0 along ``+y`` and positive towards ``-x``, so -90 degrees along ``+x``. For circular
receptors it is the direction of the linear polarization whose ``R`` and ``L`` components are equal. The planes of a
model belong to one receptor angle, which the producer records in ``origin``.

Data that were corrected for ``psi`` keep the labels of the receptors. The correction uses one angle ``psi_c`` for each
antenna and time, the same for all sources, for example that of the phase centre. The data then contain ``P^-1 J F`` in
the place of ``J F``, with ``P = F(psi_c) F(0)^-1``: ``F(psi_c)`` for linear receptors and
``diag(exp(-i psi_c), exp(+i psi_c))`` for circular ones.

A producer that fits visibilities uses the same equation. The modelled antenna is antenna 1 and points at directions
around a source. Antenna 2 points at the source. The data are ``V_12(l, m) = J_1(l, m) S`` with
``S = F_1 B F_2^H J_2(0)^H``. ``(l, m)`` is the direction of the source in the frame of antenna 1, so its sign is
opposite to that of the offset of the antenna from the source. The producer

- transposes and conjugates the products in which the modelled antenna is antenna 2;
- takes back a correction for ``psi``, with the angles ``psi_c`` of this correction: ``P_1 V_12 P_2^H``;
- multiplies from the right with ``S^-1``, which gives ``J_1(l, m)``. ``S`` is not constant: ``psi_1`` and ``psi_2``
  change with the time, and ``psi_1`` also with the direction, by about ``-l tan(elevation)``;
- records in ``origin`` what it did and what was not known.

``S`` follows from ``B`` and ``J_2(0)``. Without ``B`` it follows from ``J_1(0)`` and the value ``V_12(0)`` measured at
the same time: ``S(l, m) = F_1(l, m) F_1(0)^-1 J_1(0)^-1 V_12(0)``. ``J_1(0)`` and ``J_2(0)`` are the identity after a
calibration that includes the gains, the leakage and the phase between the receptors. A producer that knows neither of
them stores only the two parallel hands, from ``V_12(l, m) V_12(0)^-1``. They are correct to first order in the leakage
if ``S`` is constant over the map.

For many feeds ``J_XY`` and ``J_YX`` have opposite signs in a model with the normalization ``jones_beam_center``. This
is not a rule: the relation depends on the optics and on the phase between the receptors, and it can change with the
frequency and the direction. In the physical optics models of ALMA the signs are opposite in Bands 4, 6, 7 and 9, and
there is no fixed relation in Band 3. A model with ideal geometry can have cross hands of zero. The schema does not
check the relation, and a consumer must not correct a model with it. The sign conventions of a correlator belong to its
visibility data and never to a model.

Normalization of the coefficients
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The attribute ``normalization`` states the scale of the coefficients at each frequency and elevation. The coefficients
of an index ``j`` at one frequency and elevation are a matrix ``C_j = [[c_pp, c_pq], [c_qp, c_qq]]``, and the value of
the model on the beam axis is ``pi C_0``. The check tests this value with a tolerance of 1e-9. For ``none`` it tests
only that no parallel hand is 0. It cannot find a multiplication from the wrong side, or a factor that ``none`` does
not allow.

- ``jones_beam_center``: the model is ``J(0)^-1 J(l, m)``, multiplied **from the left**, so ``pi C_0`` is the identity.
  After a fit to ``J(l, m)``, and not to ``V_12``, a producer gets it exactly with ``C_j := (pi C_0)^-1 C_j`` for each
  ``j``. For a model without cross hands this divides each hand by its own value on the axis.
- ``first_parallel_hand``: ``pi c_0 = 1`` for the first plane (``RR`` or ``XX``, or the only plane). One complex factor
  scales all planes. The ratio of the hands and the leakage on the axis stay in the model.
- ``none``: the model is ``G J(l, m)`` with one unknown matrix ``G`` at each frequency and elevation, for example the
  gains of the receptors. ``origin`` gives the details. ``C_j := (pi C_0)^-1 C_j`` removes ``G`` and gives
  ``jones_beam_center``. Do this before you interpolate such a model, because ``G`` can jump. This step does not remove
  other unknown factors, for example one on the right or one for each of four planes, so these are not allowed.

The left is the side of the receptors. Calibrated visibilities contain this form: a calibration that includes ``J(0)``
removes ``J(0)`` from the left for each antenna, whatever the gains are. The product ``J(l, m) J(0)^-1`` is another
matrix. For receptors with a phase difference of 180 degrees on the axis the two differ in the sign of both cross hands.

Elevation and frequency of a model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A model that changes with the elevation has the leading dimension ``elevation``, the pointing elevation of each fit in
radians. The radius and the axis ratio can have it too, but not without the coefficients. A consumer selects or
interpolates with the elevation of the antenna at the time of the data. A model without this dimension, also one from
data at a single elevation, is used at all elevations. The producer then records the elevation of its data in
``origin``, if it is known.

The frequency of a model is the frequency in the rest frame of the antenna, ``observer`` ``TOPO``. No other frame is
allowed, because the factor to another frame depends on time, place and direction, and a model has none of them. A
consumer that has a frequency in another frame converts it first: with ``D = f_LSRK / f_TOPO`` for the time, the
observatory and the direction of the data, it evaluates the model at ``f_TOPO = f_LSRK / D``: the coefficients, the
radius, the axis ratio, ``lambda`` and the largest radius of the beam. If it uses the LSRK frequency directly, the scale
of the beam is wrong by up to 1.5e-4.

The coefficients are valid at the frequencies of the coordinate. Between them the consumer chooses the method. When it
interpolates the coefficients, it uses the same weights for the radius and the axis ratio. The step must resolve the
changes of the beam. A standing wave needs a step of about 1/8 of its period in frequency. The error of a linear
interpolation is then at most 8 percent of its amplitude.

The model says nothing outside the range of its frequencies and elevations. A consumer that needs a beam there, for
example at the edge of a band, takes the coefficients, the radius and the axis ratio at the end of the range with the
``lambda`` of the data, and reports this. It does not extrapolate the coefficients.

Stores
------

Zarr stores of processing sets end in ``.ps.zarr``, those of images in ``.img.zarr`` and those of antenna response
models in ``.arm.zarr``. An ``.arm.zarr`` store is an ``xarray.DataTree`` with one model dataset in each node. The root
attribute ``default_node`` names the node to use when no other is chosen. It holds only for the antennas that this node
describes.
