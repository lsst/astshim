.. _astshim-Frame_Attributes:

################
Frame attributes
################

.. _astshim-Frame_ActiveUnit:

ActiveUnit
----------

Pay attention to units when one :cpp:any:`~ast::Frame` is used to match another
(by :cpp:any:`Frame::findFrame <ast::Frame::findFrame>` or :cpp:any:`Frame::convert <ast::Frame::convert>`)? (bool)

If the ``ActiveUnit`` flag is set in both
template and target :cpp:any:`Frames <ast::Frame>` then the returned :cpp:any:`~ast::Mapping` takes into account
any differences in axis units. The default value for simple :cpp:any:`Frames <ast::Frame>` is
zero, which preserves the behaviour of versions of AST prior to version 2.0.

If the ``ActiveUnit`` flag of either :cpp:any:`~ast::Frame` is ``false``
then the :cpp:any:`~ast::Mapping` will ignore any difference in the :ref:`Unit <astshim-Frame_Unit>` attributes of
corresponding template and target axes. In this mode, the :ref:`Unit <astshim-Frame_Unit>`
attributes are purely descriptive commentary for the benefit of
human readers and do not influence the :cpp:any:`Mappings <ast::Mapping>` between :cpp:any:`Frames <ast::Frame>`.
This is the behaviour which all :cpp:any:`Frames <ast::Frame>` had in older version of AST,
prior to the introduction of this attribute.

If the ``ActiveUnit`` flag of both :cpp:any:`Frames <ast::Frame>` is ``true``
then the :cpp:any:`~ast::Mapping` from template to target will take account of any
difference in the axis :ref:`Unit <astshim-Frame_Unit>` attributes, where-ever possible. For
instance, if corresponding target and template axes have :ref:`Unit <astshim-Frame_Unit>` strings of
"km" and "m", then the :cpp:any:`~ast::FrameSet` class will use a :cpp:any:`~ast::ZoomMap` to connect
them which introduces a scaling of 1000. If no :cpp:any:`~ast::Mapping` can be found
between the corresponding units string, then an error is reported.
In this mode, it is assumed that values of the :ref:`Unit <astshim-Frame_Unit>` attribute conform
to the syntax for units strings described in the FITS WCS Paper I
"Representations of world coordinates in FITS" (Greisen & Calabretta).
Particularly, any of the named unit symbols, functions, operators or
standard multiplier prefixes listed within that paper can be used within
a units string. A units string may contain symbols for unit which are
not listed in the FITS paper, but transformation to any other units
will then not be possible (except to units which depend only on the
same unknown units - thus "flops" can be transformed to "Mflops"
even though "flops" is not a standard FITS unit symbol).

A range of common non-standard variations of unit names and multiplier
prefixes are also allowed, such as adding an "s" to the end of Angstrom,
using a lower case "a" at the start of "angstrom", "micron" instead of
"um", "sec" instead of "s", etc.

If the ``ActiveUnit`` flag is ``true``, setting a new :ref:`Unit <astshim-Frame_Unit>` value for an
axis may also change its :ref:`Label <astshim-Frame_Label>` and :ref:`Symbol <astshim-Frame_Symbol>` attributes.For instance, if
an axis has :ref:`Unit <astshim-Frame_Unit>` "Hz" and :ref:`Label <astshim-Frame_Label>` "frequency", then changing its :ref:`Unit <astshim-Frame_Unit>` to
"log(Hz)" will change its :ref:`Label <astshim-Frame_Label>` to "log( frequency )". In addition,
the Axis Format attribute will be cleared when-ever a new value
is assigned to the :ref:`Unit <astshim-Frame_Unit>` attribute.

Note, if a ``true`` value is set for the ``ActiveUnit`` flag, then changing a
:ref:`Unit <astshim-Frame_Unit>` value for the current :cpp:any:`~ast::Frame` within a :cpp:any:`~ast::FrameSet` will result in the
:cpp:any:`~ast::Frame` being re-mapped (that is, the :cpp:any:`Mappings <ast::Mapping>` which define the
relationships between :cpp:any:`Frames <ast::Frame>` within the :cpp:any:`~ast::FrameSet` will be modified to
take into account the change in Units).

.. rubric:: Applicability

- :cpp:any:`~ast::SkyFrame`

  The ``ActiveUnit`` flag for a :cpp:any:`~ast::SkyFrame` is always ``false`` (any value
  supplied using this routine is ignored).

- :cpp:any:`~ast::SpecFrame`

  The ``ActiveUnit`` flag for a :cpp:any:`~ast::SpecFrame` is always ``true`` (any value
  supplied using this routine is ignored).

- :ref:`FluxFrame <astshim-FluxFrame>`

  The ``ActiveUnit`` flag for a :ref:`FluxFrame <astshim-FluxFrame>` is always ``true`` (any value
  supplied using this routine is ignored).

- :cpp:any:`~ast::CmpFrame`

  The default ``ActiveUnit`` flag for a :cpp:any:`~ast::CmpFrame` is ``true`` if both of the
  component :cpp:any:`Frames <ast::Frame>` are using active units, and ``false`` otherwise. When
  a new value is set for the ``ActiveUnit`` flag, the flag value
  is propagated to the component :cpp:any:`Frames <ast::Frame>`. This change will be
  reflected through all references to the component :cpp:any:`Frames <ast::Frame>`, not
  just those encapsulated within the :cpp:any:`~ast::CmpFrame`.

- :ref:`Region <astshim-Region>`

  :ref:`Regions <astshim-Region>` always use active units if possible.

.. rubric:: Notes

- The ``ActiveUnit`` flag is not truly a :cpp:any:`~ast::Frame` attribute because it can only be accessed
  using :cpp:any:`Frame::getActiveUnit <ast::Frame::getActiveUnit>` :cpp:any:`Frame::setActiveUnit <ast::Frame::setActiveUnit>`. It cannot be :cpp:any:`tested <ast::Object::test>`
  or :cpp:any:`cleared <ast::Object::clear>` (nor read or set using the protected :cpp:any:`~ast::Object` attribute accessors).

.. _astshim-Frame_AlignSystem:

AlignSystem
-----------

Coordinate system in which to align the Frame. (string)

This attribute controls how a :cpp:any:`~ast::Frame` behaves when it is used (by
:cpp:any:`Frame::findFrame <ast::Frame::findFrame>` or :cpp:any:`Frame::convert <ast::Frame::convert>`) as a template to match another (target)
:cpp:any:`~ast::Frame`. It identifies the coordinate system in which the two Frames
will be aligned by the match.

The values which may be assigned to this attribute, and its default
value, depend on the class of :cpp:any:`~ast::Frame` and are described in the
``Applicability`` section below. In general, the :ref:`AlignSystem <astshim-Frame_AlignSystem>` attribute
will accept any of the values which may be assigned to the :ref:`System <astshim-Frame_System>` attribute.

The :cpp:any:`~ast::Mapping` returned by :cpp:any:`Frame::findFrame <ast::Frame::findFrame>` or :cpp:any:`Frame::convert <ast::Frame::convert>` will use the
coordinate system specified by the :ref:`AlignSystem <astshim-Frame_AlignSystem>` attribute as an
intermediate coordinate system. The total returned :cpp:any:`~ast::Mapping` will first
map positions from the first :cpp:any:`~ast::Frame` into this intermediate coordinate
system, using the attributes of the first :cpp:any:`~ast::Frame`. It will then map
these positions from the intermediate coordinate system into the
second :cpp:any:`~ast::Frame`, using the attributes of the second :cpp:any:`~ast::Frame`.

.. rubric:: Applicability

- :cpp:any:`~ast::Frame`

  The :ref:`AlignSystem <astshim-Frame_AlignSystem>` attribute for a basic :cpp:any:`~ast::Frame` always equals "Cartesian",
  and may not be altered.

- :cpp:any:`~ast::CmpFrame`

  The :ref:`AlignSystem <astshim-Frame_AlignSystem>` attribute for a :cpp:any:`~ast::CmpFrame` always equals "Compound",
  and may not be altered.

- :cpp:any:`~ast::FrameSet`

  The :ref:`AlignSystem <astshim-Frame_AlignSystem>` attribute of a :cpp:any:`~ast::FrameSet` is the same as that of its
  :cpp:any:`current frame <ast::FrameSet::getCurrent>`.

- :cpp:any:`~ast::SkyFrame`

  The default :ref:`AlignSystem <astshim-Frame_AlignSystem>` attribute for a :cpp:any:`~ast::SkyFrame` is "ICRS".

- :cpp:any:`~ast::SpecFrame`

  The default :ref:`AlignSystem <astshim-Frame_AlignSystem>` attribute for a :cpp:any:`~ast::SpecFrame` is "Wave"
  (wavelength).

- :cpp:any:`~ast::TimeFrame`

  The default :ref:`AlignSystem <astshim-Frame_AlignSystem>` attribute for a :cpp:any:`~ast::TimeFrame` is "MJD".

.. _astshim-Frame_Bottom:

Bottom(axis)
------------

The lowest axis value to be displayed (for instance, by the astGrid method). (double)

.. rubric:: Applicability

- Frame

  The default supplied by the Frame class is to display all axis
  values, without any limit.

- SkyFrame

  The SkyFrame class re-defines the default Bottom value to -90 degrees
  for latitude axes, and 0 degrees for co-latitude axes. The
  default for longitude axes is to display all axis values.

.. _astshim-Frame_Digits:

Digits or Digits(axis)
----------------------

Number of digits of precision. (int)

This attribute specifies how many digits of precision are
required by default when a coordinate value is formatted for a
:cpp:any:`~ast::Frame` axis (e.g. using :cpp:any:`Frame::format <ast::Frame::format>`). Its value may be set either
for a :cpp:any:`~ast::Frame` as a whole, or (by subscripting the attribute name
with the number of an axis) for each axis individually. Any
value set for an individual axis will over-ride the value for
the :cpp:any:`~ast::Frame` as a whole.

Note that the :ref:`Digits <astshim-Frame_Digits>` value acts only as a means of determining a
default :ref:`Format <astshim-Frame_Format>` string. Its effects are over-ridden if a :ref:`Format <astshim-Frame_Format>`
string is set explicitly for an axis. However, if the :ref:`Format <astshim-Frame_Format>`
attribute specifies the precision using the string ".\*", then
the :ref:`Digits <astshim-Frame_Digits>` attribute is used to determine the number of decimal
places to produce.

.. rubric:: Applicability

- :cpp:any:`~ast::Frame`

  The default :ref:`Digits <astshim-Frame_Digits>` value supplied by the :cpp:any:`~ast::Frame` class is 7. If
  a value less than 1 is supplied, then 1 is used instead.

- :cpp:any:`~ast::FrameSet`

  The :ref:`Digits <astshim-Frame_Digits>` attribute of a :cpp:any:`~ast::FrameSet` (or one of its axes) is
  the same as that of its current :cpp:any:`~ast::Frame` (as specified by the
  Current attribute).

- :ref:`Plot <astshim-Plot>`

  The default :ref:`Digits <astshim-Frame_Digits>` value used by the :ref:`Plot <astshim-Plot>` class when drawing
  annotated axis labels is the smallest value which results in all
  adjacent labels being distinct.

- :cpp:any:`~ast::TimeFrame`

  The :ref:`Digits <astshim-Frame_Digits>` attribute is ignored when a :cpp:any:`~ast::TimeFrame` formats a value
  as a date and time string (see the :ref:`Format <astshim-Frame_Format>` attribute).

.. _astshim-Frame_Direction:

Direction(axis)
---------------

Display axis in conventional direction? (bool)

This attribute is a boolean value which suggests how the axes of
a :cpp:any:`~ast::Frame` should be displayed (e.g.) in graphical output. By
default, it has the value one, indicating that they should be
shown in the conventional sense (increasing left to right for an
abscissa, and bottom to top for an ordinate). If ``false``,
this attribute indicates that the direction should be reversed,
as would often be done for an astronomical magnitude or a right
ascension axis.

.. rubric:: Applicability

- :cpp:any:`~ast::Frame`

  The default :ref:`Direction <astshim-Frame_Direction>` value supplied by the :cpp:any:`~ast::Frame` class is 1,
  indicating that all axes should be displayed in the
  conventional direction.

- :cpp:any:`~ast::SkyFrame`

  The :cpp:any:`~ast::SkyFrame` class re-defines the default :ref:`Direction <astshim-Frame_Direction>` value to
  suggest that certain axes (e.g. right ascension) should be
  plotted in reverse when appropriate.

- :cpp:any:`~ast::FrameSet`

  The :ref:`Direction <astshim-Frame_Direction>` attribute of a :cpp:any:`~ast::FrameSet` axis is the same as
  that of its current :cpp:any:`~ast::Frame` (as specified by the Current
  attribute).

- :ref:`Plot <astshim-Plot>`

  The :ref:`Direction <astshim-Frame_Direction>` attribute of the base :cpp:any:`~ast::Frame` in a :ref:`Plot <astshim-Plot>` is set to
  indicate the sense of the two graphics axes, as implied by the
  graphics bounding box supplied when the :ref:`Plot <astshim-Plot>` was created.

.. rubric:: Notes

- The :ref:`Direction <astshim-Frame_Direction>` attribute does not directly affect the behaviour
  of the AST library. Instead, it serves as a hint to applications
  programs about the orientation in which they may wish to display
  any data associated with the :cpp:any:`~ast::Frame`. Applications are free to
  ignore this hint if they wish.

.. _astshim-Frame_Domain:

Domain
------

Coordinate system domain. (string)

This attribute contains a string which identifies the physical
domain of the coordinate system that a :cpp:any:`~ast::Frame` describes.

The :ref:`Domain <astshim-Frame_Domain>` attribute also controls how a :cpp:any:`~ast::Frame` behaves when it is
used (by :cpp:any:`Frame::findFrame <ast::Frame::findFrame>`) as a template to match another (target)
:cpp:any:`~ast::Frame`. It does this by specifying the :ref:`Domain <astshim-Frame_Domain>` that the target
:cpp:any:`~ast::Frame` should have in order to match the template. If the :ref:`Domain <astshim-Frame_Domain>`
value in the template :cpp:any:`~ast::Frame` is set, then only targets with the
same :ref:`Domain <astshim-Frame_Domain>` value will be matched. If the template's :ref:`Domain <astshim-Frame_Domain>`
value is not set, however, then the target's :ref:`Domain <astshim-Frame_Domain>` will be
ignored.

.. rubric:: Applicability

- :cpp:any:`~ast::Frame`

  The default :ref:`Domain <astshim-Frame_Domain>` value supplied by the :cpp:any:`~ast::Frame` class is an
  empty string.

- :cpp:any:`~ast::SkyFrame`

  The :cpp:any:`~ast::SkyFrame` class re-defines the default :ref:`Domain <astshim-Frame_Domain>` value to be
  "SKY".

- :cpp:any:`~ast::CmpFrame`

  The :cpp:any:`~ast::CmpFrame` class re-defines the default :ref:`Domain <astshim-Frame_Domain>` value to be
  of the form "-", where ``<dom1>`` and ``<dom2>`` are the
  Domains of the two component :cpp:any:`Frames <ast::Frame>`. If both these Domains are
  blank, then the string "CMP" is used as the default :ref:`Domain <astshim-Frame_Domain>` name.

- :cpp:any:`~ast::FrameSet`

  The :ref:`Domain <astshim-Frame_Domain>` attribute of a :cpp:any:`~ast::FrameSet` is the same as that of its
  current :cpp:any:`~ast::Frame` (as specified by the Current attribute).

- :cpp:any:`~ast::SpecFrame`

  The :cpp:any:`~ast::SpecFrame` class re-defines the default :ref:`Domain <astshim-Frame_Domain>` value to be
  "SPECTRUM".

- :ref:`DSBSpecFrame <astshim-DSBSpecFrame>`

  The :ref:`DSBSpecFrame <astshim-DSBSpecFrame>` class re-defines the default :ref:`Domain <astshim-Frame_Domain>` value to be
  "DSBSPECTRUM".

- :ref:`FluxFrame <astshim-FluxFrame>`

  The :ref:`FluxFrame <astshim-FluxFrame>` class re-defines the default :ref:`Domain <astshim-Frame_Domain>` value to be
  "FLUX".

- :ref:`SpecFluxFrame <astshim-SpecFluxFrame>`

  The :ref:`FluxFrame <astshim-FluxFrame>` class re-defines the default :ref:`Domain <astshim-Frame_Domain>` value to be
  "SPECTRUM-FLUX".

- :cpp:any:`~ast::TimeFrame`

  The :cpp:any:`~ast::TimeFrame` class re-defines the default :ref:`Domain <astshim-Frame_Domain>` value to be
  "TIME".

.. rubric:: Notes

- All :ref:`Domain <astshim-Frame_Domain>` values are converted to upper case and white space
  is removed before use.

.. _astshim-Frame_Dut1:

Dut1
----

The UT1-UTC correction (sec). (double)

This attribute is used when calculating the Local Apparent Sidereal
Time corresponding to :cpp:any:`~ast::SkyFrame`'s :ref:`Epoch <astshim-Frame_Epoch>` value (used when converting
positions to or from the "AzEl" system). It should be set to the
difference, in seconds, between the UT1 and UTC timescales at the
moment in time represented by the :cpp:any:`~ast::SkyFrame`'s :ref:`Epoch <astshim-Frame_Epoch>` attribute. The
value to use is unpredictable and depends on changes in the earth's
rotation speed. Values for UT1-UTC can be obtained from the
International Earth Rotation and Reference Systems Service
(IERS) at http://www.iers.org/.

Currently, the correction is always less than 1 second. This is
ensured by the occasional introduction of leap seconds into the UTC
timescale. Therefore no great error will usually result if no value
is assigned to this attribute (in which case a default value of
zero is used). However, it is possible that a decision may be taken
at some time in the future to abandon the introduction of leap
seconds, in which case the DUT correction could grow to significant
sizes.

.. _astshim-Frame_Epoch:

Epoch
-----

Epoch of observation. (string or double in, double out)

This attribute is used to qualify the coordinate systems described by
a :cpp:any:`~ast::Frame`, by giving the moment in time when the coordinates are known
to be correct. Often, this will be the date of observation, and is
important in cases where coordinates systems move with respect to each
other over the course of time.

The :ref:`Epoch <astshim-Frame_Epoch>` attribute is stored as a Modified Julian Date, but
when setting its value it may be given in a variety of
formats. See the "Input Formats" section (below) for details.
Strictly, the :ref:`Epoch <astshim-Frame_Epoch>` value should be supplied in the TDB timescale,
but for some purposes (for instance, for converting sky positions
between different types of equatorial system) the timescale is not
significant, and UTC may be used.

.. rubric:: Input Formats

The formats accepted when setting an :ref:`Epoch <astshim-Frame_Epoch>` value are listed
below. They are all case-insensitive and are generally tolerant
of extra white space and alternative field delimiters:

- Besselian :ref:`Epoch <astshim-Frame_Epoch>`: Expressed in decimal years, with or without
  decimal places ("B1950" or "B1976.13" for example).

- Julian :ref:`Epoch <astshim-Frame_Epoch>`: Expressed in decimal years, with or without
  decimal places ("J2000" or "J2100.9" for example).

- Year: Decimal years, with or without decimal places ("1996.8"
  for example). Such values are interpreted as a Besselian epoch
  (see above) if less than 1984.0 and as a Julian epoch otherwise.

- Julian Date: With or without decimal places ("JD 2454321.9" for
  example).

- Modified Julian Date: With or without decimal places
  ("MJD 54321.4" for example).

- Gregorian Calendar Date: With the month expressed either as an
  integer or a 3-character abbreviation, and with optional decimal
  places to represent a fraction of a day ("1996-10-2" or
  "1996-Oct-2.6" for example). If no fractional part of a day is
  given, the time refers to the start of the day (zero hours).

- Gregorian Date and Time: Any calendar date (as above) but with
  a fraction of a day expressed as hours, minutes and seconds
  ("1996-Oct-2 12:13:56.985" for example). The date and time can be
  separated by a space or by a "T" (as used by ISO8601 format).

.. rubric:: Output Format

When enquiring :ref:`Epoch <astshim-Frame_Epoch>` values, the format used is the "Year"
format described under "Input Formats". This is a value in
decimal years which will be a Besselian epoch if less than
1984.0 and a Julian epoch otherwise. By omitting any character
prefix, this format allows the :ref:`Epoch <astshim-Frame_Epoch>` value to be obtained as
either a character string or a floating point value.

.. rubric:: Applicability

- :cpp:any:`~ast::Frame`

  All :cpp:any:`Frames <ast::Frame>` have this attribute. The basic :cpp:any:`~ast::Frame` class provides
  a default of J2000.0 (Julian) but makes no use of the :ref:`Epoch <astshim-Frame_Epoch>` value.
  This is because the :cpp:any:`~ast::Frame` class does not distinguish between
  different Cartesian coordinate systems (see the :ref:`System <astshim-Frame_System>` attribute).

- :cpp:any:`~ast::CmpFrame`

  The default :ref:`Epoch <astshim-Frame_Epoch>` value for a :cpp:any:`~ast::CmpFrame` is selected as follows;
  if the :ref:`Epoch <astshim-Frame_Epoch>` attribute has been set in the first component :cpp:any:`~ast::Frame`
  then the :ref:`Epoch <astshim-Frame_Epoch>` value from the first component :cpp:any:`~ast::Frame` is used as
  the default for the :cpp:any:`~ast::CmpFrame`. Otherwise, if the :ref:`Epoch <astshim-Frame_Epoch>` attribute has
  been set in the second component :cpp:any:`~ast::Frame` then the :ref:`Epoch <astshim-Frame_Epoch>` value from the
  second component :cpp:any:`~ast::Frame` is used as the default for the :cpp:any:`~ast::CmpFrame`.
  Otherwise, the default :ref:`Epoch <astshim-Frame_Epoch>` value from the first component
  :cpp:any:`~ast::Frame` is used as the default for the :cpp:any:`~ast::CmpFrame`. When the :ref:`Epoch <astshim-Frame_Epoch>`
  attribute of a :cpp:any:`~ast::CmpFrame` is set or cleared, it is also set or
  cleared in the two component :cpp:any:`Frames <ast::Frame>`.

- :cpp:any:`~ast::FrameSet`

  The :ref:`Epoch <astshim-Frame_Epoch>` attribute of a :cpp:any:`~ast::FrameSet` is the same as that of its current
  :cpp:any:`~ast::Frame` (as specified by the Current attribute).

- :cpp:any:`~ast::SkyFrame`

  The coordinates of sources within a :cpp:any:`~ast::SkyFrame` can changed with time
  for various reasons, including: (i) changing aberration of light
  caused by the observer's velocity (e.g. due to the Earth's motion
  around the Sun), (ii) changing gravitational deflection by the Sun
  due to changes in the observer's position with time, (iii) fictitious
  motion due to rotation of non-inertial coordinate systems (e.g. the
  old FK4 system), and (iv) proper motion of the source itself (although
  this last effect is not handled by the :cpp:any:`~ast::SkyFrame` class because it
  affects individual sources rather than the coordinate system as
  a whole).

  The default :ref:`Epoch <astshim-Frame_Epoch>` value in a :cpp:any:`~ast::SkyFrame` is B1950.0 (Besselian) for the
  old FK4-based coordinate systems (see the :ref:`System <astshim-Frame_System>` attribute) and
  J2000.0 (Julian) for all others.

  Care must be taken to distinguish the :ref:`Epoch <astshim-Frame_Epoch>` value, which relates to
  motion (or apparent motion) of the source, from the superficially
  similar Equinox value. The latter is used to qualify a coordinate
  system which is itself in motion in a (notionally) predictable way
  as a result of being referred to a slowly moving reference plane
  (e.g. the equator).

  See the description of the :ref:`System <astshim-Frame_System>` attribute for details of which
  qualifying attributes apply to each celestial coordinate system.

- :cpp:any:`~ast::TimeFrame`

  A :cpp:any:`~ast::TimeFrame` describes a general time axis and so cannot be completely
  characterised by a single :ref:`Epoch <astshim-Frame_Epoch>` value. For this reason the :cpp:any:`~ast::TimeFrame`
  class makes no use of the :ref:`Epoch <astshim-Frame_Epoch>` attribute. However, user code can
  still make use of the attribute if necessary to represent a "typical"
  time spanned by the :cpp:any:`~ast::TimeFrame`. The default :ref:`Epoch <astshim-Frame_Epoch>` value for a :cpp:any:`~ast::TimeFrame`
  will be the TDB equivalent of the current value of the :cpp:any:`~ast::TimeFrame`'s
  TimeOrigin attribute. If no value has been set for TimeOrigin,
  then the default :ref:`Epoch <astshim-Frame_Epoch>` value is J2000.0.

.. _astshim-Frame_Format:

Format(axis)
------------

Format specification for axis values. (string)

This attribute specifies the format to be used when displaying
coordinate values associated with a particular :cpp:any:`~ast::Frame` axis
(i.e. to convert values from binary to character form). It is
interpreted by :cpp:any:`Frame::format <ast::Frame::format>` and determines the
formatting which it applies.

If no :ref:`Format <astshim-Frame_Format>` value is set for a :cpp:any:`~ast::Frame` axis, a default value is
supplied instead. This is based on the value of the :ref:`Digits <astshim-Frame_Digits>`, or
:ref:`Digits <astshim-Frame_Digits>`(axis), attribute and is chosen so that it displays the
requested number of digits of precision.

.. rubric:: Applicability

- :cpp:any:`~ast::Frame`

  The :cpp:any:`~ast::Frame` class interprets this attribute as a format
  specification string to be passed to the C "printf" function
  (e.g. "%1.7G") in order to format a single coordinate value
  (supplied as a double precision number).

  When supplying a value for this attribute, beware that the
  "%" character may be interpreted directly as a format
  specification by some printf-like functions (option strings
  in constructors and :cpp:any:`Object::set <ast::Object::set>` but not :cpp:any:`Frame::setFormat <ast::Frame::setFormat>`).
  You may need to double it (i.e. use "%%") to avoid this.

- :cpp:any:`~ast::SkyFrame`

  The :cpp:any:`~ast::SkyFrame` class re-defines the syntax and default value of
  the :ref:`Format <astshim-Frame_Format>` string to allow the formatting of sexagesimal
  values as appropriate for the particular celestial coordinate
  system being represented. The syntax of :cpp:any:`~ast::SkyFrame` :ref:`Format <astshim-Frame_Format>`
  strings is described (below) in the ":cpp:any:`~ast::SkyFrame` Formats"
  section.

- :cpp:any:`~ast::FrameSet`

  The :ref:`Format <astshim-Frame_Format>` attribute of a :cpp:any:`~ast::FrameSet` axis is the same as that
  of its current :cpp:any:`~ast::Frame` (as specified by the Current
  attribute). Note that the syntax of the :ref:`Format <astshim-Frame_Format>` string is also
  determined by the current :cpp:any:`~ast::Frame`.

- :cpp:any:`~ast::TimeFrame`

  The :cpp:any:`~ast::TimeFrame` class extends the syntax of the :ref:`Format <astshim-Frame_Format>` string to
  allow the formatting of :cpp:any:`~ast::TimeFrame` axis values as Gregorian calendar
  dates and times. The syntax of :cpp:any:`~ast::TimeFrame` :ref:`Format <astshim-Frame_Format>` strings is described
  (below) in the ":cpp:any:`~ast::TimeFrame` Formats" section.

.. rubric:: SkyFrame Formats

The :ref:`Format <astshim-Frame_Format>` string supplied for a :cpp:any:`~ast::SkyFrame` should contain zero or
more of the following characters. These may occur in any order,
but the following is recommended for clarity:

- "+": Indicates that a plus sign should be prefixed to positive
  values. By default, no plus sign is used.

- "z": Indicates that leading zeros should be prefixed to the
  value so that the first field is of constant width, as would be
  required in a fixed-width table (leading zeros are always
  prefixed to any fields that follow). By default, no leading
  zeros are added.

- "i": Use the standard ISO field separator (a colon) between
  fields. This is the default behaviour.

- "b": Use a blank to separate fields.

- "l": Use a letter ("h"/"d", "m" or "s" as appropriate) to
  separate fields.

- "g": Use a letter and symbols to separate fields ("h"/"d", "m" or "s",
  etc, as appropriate), but include escape sequences in the formatted
  value so that the :ref:`Plot <astshim-Plot>` class will draw the separators as small
  super-scripts.
  The default escape sequences are optimised for the pgplot graphics
  package, but new escape sequences may be specified using function
  astSetSkyDelim.

- "d": Include a degrees field. Expressing the angle purely in
  degrees is also the default if none of "h", "m", "s" or "t" are
  given.

- "h": Express the angle as a time and include an hours field
  (where 24 hours correspond to 360 degrees). Expressing the angle
  purely in hours is also the default if "t" is given without
  either "m" or "s".

- "m": Include a minutes field. By default this is not included.

- "s": Include a seconds field. By default this is not included.
  This request is ignored if "d" or "h" is given, unless a minutes
  field is also included.

- "t": Express the angle as a time (where 24 hours correspond to
  360 degrees). This option is ignored if either "d" or "h" is
  given and is intended for use where the value is to be expressed
  purely in minutes and/or seconds of time (with no hours
  field). If "t" is given without "d", "h", "m" or "s" being
  present, then it is equivalent to "h".

- ".": Indicates that decimal places are to be given for the
  final field in the formatted string (whichever field this
  is). The "." should be followed immediately by an unsigned
  integer which gives the number of decimal places required, or by an
  asterisk. If an asterisk is supplied, a default number of decimal
  places is used which is based on the value of the :ref:`Digits <astshim-Frame_Digits>`
  attribute.

All of the above format specifiers are case-insensitive. If
several characters make conflicting requests (e.g. if both "i"
and "b" appear), then the character occurring last takes
precedence, except that "d" and "h" always override "t".

If the format string starts with a percentage sign (%), then the
whole format string is assumed to conform to the syntax defined by
the :cpp:any:`~ast::Frame` class, and the axis values is formated as a decimal
radians value.

.. rubric:: Formats

The :ref:`Format <astshim-Frame_Format>` string supplied for a :cpp:any:`~ast::TimeFrame` should either use the
syntax defined by the base :cpp:any:`~ast::Frame` class (i.e. a C "printf" format
string), or the extended "iso" syntax described below (the default
value is inherited from the :cpp:any:`~ast::Frame` class):

- C "printf" syntax: If the :ref:`Format <astshim-Frame_Format>` string is a C "printf" format
  description such as "%1.7G", the :cpp:any:`~ast::TimeFrame` axis value will be
  formatted without change as a floating point value using this format.
  The formatted string will thus represent an offset from the zero point
  specified by the :cpp:any:`~ast::TimeFrame`'s TimeOrigin attribute, measured in
  units given by the :cpp:any:`~ast::TimeFrame`'s :ref:`Unit <astshim-Frame_Unit>` attribute.

- "iso" syntax: This is used to format a :cpp:any:`~ast::TimeFrame` axis value as a
  Gregorian date followed by an optional time of day. If the :ref:`Format <astshim-Frame_Format>`
  value commences with the string "iso" then the :cpp:any:`~ast::TimeFrame` axis value
  will be converted to an absolute MJD, including the addition of the
  current TimeOrigin value, and then formatted as a Gregorian date
  using the format "yyyy-mm-dd". Optionally, the :ref:`Format <astshim-Frame_Format>` value may
  include an integer precision following the "iso" specification (e.g.
  "iso.2"), in which case the time of day will be appended to the
  formatted date (if no time of day is included, the date field is
  rounded to the nearest day). The integer value in the :ref:`Format <astshim-Frame_Format>` string
  indicates the number of decimal places to use in the seconds field. For
  instance, a :ref:`Format <astshim-Frame_Format>` value of "iso.0" produces a time of day of the form
  "hh:mm:ss", and a :ref:`Format <astshim-Frame_Format>` value of "iso.2" produces a time of day of the
  form "hh:mm:ss.ss". The date and time fields will be separated by a
  space unless 'T' is appended to the end of string, in which case
  the letter T (upper case) will be used as the separator. The value of
  the :ref:`Digits <astshim-Frame_Digits>` attribute is ignored when using this "iso" format.

.. _astshim-Frame_InternalUnit:

InternalUnit(axis)
------------------

Physical units for unformated axis values. (string, read only)

This read-only attribute contains a textual representation of the
physical units used to represent unformatted (i.e. floating point)
values on a particular axis of a :cpp:any:`~ast::Frame`, typically handled internally
within application code. In most cases, the value of the :ref:`InternalUnit <astshim-Frame_InternalUnit>`
attribute will be the same as :ref:`Unit <astshim-Frame_Unit>` attribute (i.e. formatted and
unformatted axis values will normally use the same system of units).
The main exception to this is the :cpp:any:`~ast::SkyFrame` class, which represents
unformatted axis values in radians, regardless of the current
setting of the :ref:`Unit <astshim-Frame_Unit>` attribute.

.. _astshim-Frame_Label:

Label(axis) (string)
--------------------

Axis label. (string)

This attribute specifies a label to be attached to each axis of
a :cpp:any:`~ast::Frame` when it is represented (e.g.) in graphical output.

If a :ref:`Label <astshim-Frame_Label>` value has not been set for a :cpp:any:`~ast::Frame` axis, then a
suitable default is supplied.

.. rubric:: Applicability

- :cpp:any:`~ast::Frame`

  The default supplied by the :cpp:any:`~ast::Frame` class is the string "Axis",
  where ``<n>`` is 1, 2, etc. for each successive axis.

- :cpp:any:`~ast::SkyFrame`

  The :cpp:any:`~ast::SkyFrame` class re-defines the default :ref:`Label <astshim-Frame_Label>` value
  (e.g. to "Right ascension" or "Galactic latitude") as
  appropriate for the particular celestial coordinate system
  being represented.

- :cpp:any:`~ast::TimeFrame`

  The :cpp:any:`~ast::TimeFrame` class re-defines the default :ref:`Label <astshim-Frame_Label>` value as
  appropriate for the particular time system being represented.

- :cpp:any:`~ast::FrameSet`

  The :ref:`Label <astshim-Frame_Label>` attribute of a :cpp:any:`~ast::FrameSet` axis is the same as that of
  its current :cpp:any:`~ast::Frame` (as specified by the Current attribute).

.. rubric:: Notes

- Axis labels are intended purely for interpretation by human readers and not by software.

.. _astshim-Frame_MatchEnd:

MatchEnd
--------

Match trailing axes? (bool)

This attribute is a boolean value which controls how a :cpp:any:`~ast::Frame`
behaves when it is used (by :cpp:any:`Frame::findFrame <ast::Frame::findFrame>`) as a template to match
another (target) :cpp:any:`~ast::Frame`. It applies only in the case where a
match occurs between template and target :cpp:any:`Frames <ast::Frame>` with different
numbers of axes.

If the :ref:`MatchEnd <astshim-Frame_MatchEnd>` :ref:`MatchEnd <astshim-Frame_MatchEnd>` value of the template :cpp:any:`~ast::Frame` is zero, then the
axes which occur first in the target :cpp:any:`~ast::Frame` will be matched and
any trailing axes (in either the target or template) will be
disregarded. If it is ``true``, the final axes in each :cpp:any:`~ast::Frame`
will be matched and any un-matched leading axes will be
disregarded instead.

.. rubric:: Applicability

- :cpp:any:`~ast::Frame`

  The default :ref:`MatchEnd <astshim-Frame_MatchEnd>` :ref:`MatchEnd <astshim-Frame_MatchEnd>` value for a :cpp:any:`~ast::Frame` is zero, so that
  trailing axes are disregarded.

- :cpp:any:`~ast::FrameSet`

  The :ref:`MatchEnd <astshim-Frame_MatchEnd>` :ref:`MatchEnd <astshim-Frame_MatchEnd>` attribute of a :cpp:any:`~ast::FrameSet`
  is the same as that of its current :cpp:any:`~ast::Frame` (as specified by the Current attribute).

.. _astshim-Frame_MaxAxes:

MaxAxes
-------

:ref:`MaxAxes <astshim-Frame_MaxAxes>` specifies the maximum number of axes that the target :cpp:any:`~ast::Frame` may
have when calling :cpp:any:`Frame::findFrame <ast::Frame::findFrame>`.

Normally, this value will equal the number of :cpp:any:`~ast::Frame` axes, so
that a template :cpp:any:`~ast::Frame` will only match another :cpp:any:`~ast::Frame` with the
same number of axes as itself. By setting a different value,
however, the matching process may be used to identify :cpp:any:`Frames <ast::Frame>`
with specified numbers of axes.

.. rubric:: Applicability to Subclasses

- :cpp:any:`~ast::CmpFrame`

  The :ref:`MaxAxes <astshim-Frame_MaxAxes>` attribute of a :cpp:any:`~ast::CmpFrame` defaults to a large number

  (1000000) which is much larger than any likely number of axes in
            a :cpp:any:`~ast::Frame`. Combined with the :ref:`MinAxes <astshim-Frame_MinAxes>` default of zero (for a
            :cpp:any:`~ast::CmpFrame`), this means that the default behaviour for a :cpp:any:`~ast::CmpFrame`
            is to match any target :cpp:any:`~ast::Frame` that consists of a subset of the
            axes in the template :cpp:any:`~ast::CmpFrame`. To change this so that a :cpp:any:`~ast::CmpFrame`
            will only match :cpp:any:`Frames <ast::Frame>` that have the same number of axes, you
            should set the :cpp:any:`~ast::CmpFrame` :ref:`MaxAxes <astshim-Frame_MaxAxes>`
            and :ref:`MinAxes <astshim-Frame_MinAxes>` attributes to the
            number of axes in the :cpp:any:`~ast::CmpFrame`.

- :cpp:any:`~ast::FrameSet`

  The :ref:`MaxAxes <astshim-Frame_MaxAxes>` attribute of a :cpp:any:`~ast::FrameSet` is the same as that of
  its current :cpp:any:`~ast::Frame` (as specified by the Current attribute).

.. _astshim-Frame_MinAxes:

MinAxes
-------

:ref:`MinAxes <astshim-Frame_MinAxes>` specifies the minimum number of axes that the target :cpp:any:`~ast::Frame` may
have in order to match the template.

Normally, this value will equal the number of :cpp:any:`~ast::Frame` axes, so
that a template :cpp:any:`~ast::Frame` will only match another :cpp:any:`~ast::Frame` with the
same number of axes as itself. By setting a different value,
however, the matching process may be used to identify :cpp:any:`Frames <ast::Frame>`
with specified numbers of axes.

.. rubric:: Applicability to subclasses

- :cpp:any:`~ast::CmpFrame`

  The :ref:`MinAxes <astshim-Frame_MinAxes>` attribute of a :cpp:any:`~ast::CmpFrame` defaults to zero.
  Combined with the MaxAxes default of 1000000 (for a CmpFrame),
  this means that the default behaviour for a :cpp:any:`~ast::CmpFrame`
  is to match any target :cpp:any:`~ast::Frame` that consists of a subset of the
  axes in the template :cpp:any:`~ast::CmpFrame`. To change this so that a :cpp:any:`~ast::CmpFrame`
  will only match :cpp:any:`Frames <ast::Frame>` that have the same number of axes, you
  should set the :cpp:any:`~ast::CmpFrame` :ref:`MinAxes <astshim-Frame_MinAxes>` and :ref:`MaxAxes <astshim-Frame_MaxAxes>`
  attributes to the number of axes in the :cpp:any:`~ast::CmpFrame`.

- :cpp:any:`~ast::FrameSet`

  The :ref:`MinAxes <astshim-Frame_MinAxes>` attribute of a :cpp:any:`~ast::FrameSet` is the same as that of
  its current :cpp:any:`~ast::Frame` (as specified by the Current attribute).

.. _astshim-Frame_NAxes:

NAxes
-----

:ref:`NAxes <astshim-Frame_NAxes>` is the number of axes in the frame
(i.e. the number of dimensions of the coordinate space which the Frame describes).

This value is determined when the Frame is created.

.. rubric:: Applicability for subclasses

- :cpp:any:`~ast::FrameSet`

  The :ref:`NAxes <astshim-Frame_NAxes>` attribute of a :cpp:any:`~ast::FrameSet` is the same as that of its
  :cpp:any:`current frame <ast::FrameSet::getCurrent>`.

- :cpp:any:`~ast::CmpFrame`

  The :ref:`NAxes <astshim-Frame_NAxes>` attribute of a :cpp:any:`~ast::CmpFrame` is equal to the sum of the
  :ref:`NAxes <astshim-Frame_NAxes>` values of its two component :cpp:any:`Frames <ast::Frame>`.

.. _astshim-Frame_NormUnit:

NormUnit(axis)
--------------

Normalised physical units for formatted axis values. (string, read only)

The value of this read-only attribute is derived from the current
value of the :ref:`Unit <astshim-Frame_Unit>` attribute. It will represent an equivalent system
of units to the :ref:`Unit <astshim-Frame_Unit>` attribute, but will potentially be simplified.
For instance, if :ref:`Unit <astshim-Frame_Unit>` is set to "s*(m/s)",
the :ref:`NormUnit <astshim-Frame_NormUnit>` value will be "m".
If no simplification can be performed, the value of the
:ref:`NormUnit <astshim-Frame_NormUnit>` attribute will equal that of the
:ref:`Unit <astshim-Frame_Unit>` attribute.

.. _astshim-Frame_ObsAlt:

ObsAlt
------

The geodetic altitude of the observer (m). (double)

This attribute specifies the geodetic altitude of the observer, in
metres, relative to the IAU 1976 reference ellipsoid. The basic :cpp:any:`~ast::Frame`
class makes no use of this attribute, but specialised subclasses of
:cpp:any:`~ast::Frame` may use it. For instance, the :cpp:any:`~ast::SpecFrame`, :cpp:any:`~ast::SkyFrame` and :cpp:any:`~ast::TimeFrame`
classes use it. The default value is zero.

.. rubric:: Applicability

- :cpp:any:`~ast::Frame`

  All :cpp:any:`Frames <ast::Frame>` have this attribute.

- :cpp:any:`~ast::SpecFrame`

  Together with the :ref:`ObsLon <astshim-Frame_ObsLon>`, :ref:`Epoch <astshim-Frame_Epoch>`, RefRA and RefDec attributes,
  it defines the Doppler shift introduced by the observers diurnal
  motion around the earths axis, which is needed when converting to
  or from the topocentric standard of rest. The maximum velocity
  error which can be caused by an incorrect value is 0.5 km/s. The
  default value for the attribute is zero.

- :cpp:any:`~ast::TimeFrame`

  Together with the :ref:`ObsLon <astshim-Frame_ObsLon>` attribute, it is used when converting
  between certain time scales (TDB, TCB, LMST, LAST)

.. _astshim-Frame_ObsLat:

ObsLat
------

The geodetic latitude of the observer. (string)

This attribute specifies the geodetic latitude of the observer, in
degrees, relative to the IAU 1976 reference ellipsoid. The basic :cpp:any:`~ast::Frame`
class makes no use of this attribute, but specialised subclasses of
:cpp:any:`~ast::Frame` may use it. For instance, the :cpp:any:`~ast::SpecFrame`, :cpp:any:`~ast::SkyFrame` and :cpp:any:`~ast::TimeFrame`
classes use it. The default value is zero.

The value is stored internally in radians, but is converted to and
from a degrees string for access. Some example input formats are:
"22:19:23.2", "22 19 23.2", "22:19.387", "22.32311", "N22.32311",
"-45.6", "S45.6". As indicated, the sign of the latitude can
optionally be indicated using characters "N" and "S" in place of the
usual "+" and "-". When converting the stored value to a string, the
format "[s]dd:mm:ss.ss" is used, when "[s]" is "N" or "S".

.. rubric:: Applicability

- :cpp:any:`~ast::Frame`

  All :cpp:any:`Frames <ast::Frame>` have this attribute.

- :cpp:any:`~ast::SpecFrame`

  Together with the :ref:`ObsLon <astshim-Frame_ObsLon>`, :ref:`Epoch <astshim-Frame_Epoch>`, RefRA and RefDec attributes,
  it defines the Doppler shift introduced by the observers diurnal
  motion around the earths axis, which is needed when converting to
  or from the topocentric standard of rest. The maximum velocity
  error which can be caused by an incorrect value is 0.5 km/s. The
  default value for the attribute is zero.

- :cpp:any:`~ast::TimeFrame`

  Together with the :ref:`ObsLon <astshim-Frame_ObsLon>` attribute, it is used when converting
  between certain time scales (TDB, TCB, LMST, LAST)

.. _astshim-Frame_ObsLon:

ObsLon
------

The geodetic longitude of the observer. (string)

This attribute specifies the geodetic (or equivalently, geocentric)
longitude of the observer, in degrees, measured positive eastwards.
See also attribute :ref:`ObsLat <astshim-Frame_ObsLat>`. The basic :cpp:any:`~ast::Frame` class makes no use of this
attribute, but specialised subclasses of :cpp:any:`~ast::Frame` may use it. For instance,
the :cpp:any:`~ast::SpecFrame`, :cpp:any:`~ast::SkyFrame` and :cpp:any:`~ast::TimeFrame` classes use it. The default value
is zero.

The value is stored internally in radians, but is converted to and
from a degrees string for access. Some example input formats are:
"155:19:23.2", "155 19 23.2", "155:19.387", "155.32311", "E155.32311",
"-204.67689", "W204.67689". As indicated, the sign of the longitude can
optionally be indicated using characters "E" and "W" in place of the
usual "+" and "-". When converting the stored value to a string, the
format "[s]ddd:mm:ss.ss" is used, when "[s]" is "E" or "W" and the
numerical value is chosen to be less than 180 degrees.

.. rubric:: Applicability

- :cpp:any:`~ast::Frame`

  All :cpp:any:`Frames <ast::Frame>` have this attribute.

- :cpp:any:`~ast::SpecFrame`

  Together with the :ref:`ObsLon <astshim-Frame_ObsLon>`, :ref:`Epoch <astshim-Frame_Epoch>`, RefRA and RefDec attributes,
  it defines the Doppler shift introduced by the observers diurnal
  motion around the earths axis, which is needed when converting to
  or from the topocentric standard of rest. The maximum velocity
  error which can be caused by an incorrect value is 0.5 km/s. The
  default value for the attribute is zero.

- :cpp:any:`~ast::TimeFrame`

  Together with the :ref:`ObsLon <astshim-Frame_ObsLon>` attribute, it is used when converting
  between certain time scales (TDB, TCB, LMST, LAST)

.. _astshim-Frame_Permute:

Permute
-------

Allow axis permutation when used as a template? (bool)

This attribute is a boolean value which controls how a :cpp:any:`~ast::Frame`
behaves when it is used (by :cpp:any:`Frame::findFrame <ast::Frame::findFrame>`) as a template to match
another (target) :cpp:any:`~ast::Frame`. It specifies whether the axis order of
the target :cpp:any:`~ast::Frame` may be permuted in order to obtain a match.

If the template's :ref:`Permute <astshim-Frame_Permute>` value is zero, it will match a target
only if it can do so without changing the order of its
axes. Otherwise, it will attempt to permute the target's axes as
necessary.

The default value is 1, so that axis permutation will be attempted.

.. rubric:: Applicability

- :cpp:any:`~ast::Frame`

  All :cpp:any:`Frames <ast::Frame>` have this attribute. However, the :cpp:any:`~ast::Frame` class
  effectively ignores this attribute and behaves as if it has
  the value 1. This is because the axes of a basic :cpp:any:`~ast::Frame` are
  not distinguishable and will always match any other :cpp:any:`~ast::Frame`
  whatever their order.

- :cpp:any:`~ast::SkyFrame`

  Unlike a basic :cpp:any:`~ast::Frame`, the :cpp:any:`~ast::SkyFrame` class makes use of this
  attribute.

- :cpp:any:`~ast::FrameSet`

  The :ref:`Permute <astshim-Frame_Permute>` attribute of a :cpp:any:`~ast::FrameSet` is the same as that of
  its current :cpp:any:`~ast::Frame` (as specified by the Current attribute).

.. _astshim-Frame_PreserveAxes:

PreserveAxes
------------

Preserve found axes in result? (bool)

This attribute controls how a :cpp:any:`~ast::Frame` behaves when it is used (by
:cpp:any:`Frame::findFrame <ast::Frame::findFrame>`) as a template to match another (target) :cpp:any:`~ast::Frame`. It
determines which axes appear (and in what order) in the "result"
:cpp:any:`~ast::Frame` produced.

If PreserveAxes is zero in the template :cpp:any:`~ast::Frame`, then the result
:cpp:any:`~ast::Frame` will have the same number (and order) of axes as the
template. If it is ``true``, however, the axes of the target
:cpp:any:`~ast::Frame` will be preserved, so that the result :cpp:any:`~ast::Frame` will have the
same number (and order) of axes as the target.

The default value is zero, so that target axes are not preserved
and the result :cpp:any:`~ast::Frame` resembles the template.

.. rubric:: Applicability

- :cpp:any:`~ast::Frame`

  All :cpp:any:`Frames <ast::Frame>` have this attribute.

- :cpp:any:`~ast::FrameSet`

  The PreserveAxes attribute of a :cpp:any:`~ast::FrameSet` is the same as that
  of its current :cpp:any:`~ast::Frame` (as specified by the Current attribute).

.. _astshim-Frame_Symbol:

Symbol
------

Axis symbol. (string)

This attribute specifies a short-form symbol to be used to
represent coordinate values for a particular axis of a
:cpp:any:`~ast::Frame`. This might be used (e.g.) in algebraic expressions where
a full description of the axis would be inappropriate. Examples
include "RA" and "Dec" (for Right Ascension and Declination).

If a Symbol value has not been set for a :cpp:any:`~ast::Frame` axis, then a
suitable default is supplied.

.. rubric:: Applicability

- :cpp:any:`~ast::Frame`

  The default Symbol value supplied by the :cpp:any:`~ast::Frame` class is the
  string "", where ``<n>`` is 1, 2, etc. for successive
  axes, and ``<Domain>`` is the value of the :cpp:any:`~ast::Frame`'s :ref:`Domain <astshim-Frame_Domain>`
  attribute (truncated if necessary so that the final string
  does not exceed 15 characters). If no :ref:`Domain <astshim-Frame_Domain>` value has been
  set, "x" is used as the ``<Domain>`` value in constructing this
  default string.

- :cpp:any:`~ast::SkyFrame`

  The :cpp:any:`~ast::SkyFrame` class re-defines the default Symbol value
  (e.g. to "RA" or "Dec") as appropriate for the particular
  celestial coordinate system being represented.

- :cpp:any:`~ast::TimeFrame`

  The :cpp:any:`~ast::TimeFrame` class re-defines the default Symbol value as
  appropriate for the particular time system being represented.

- :cpp:any:`~ast::FrameSet`

  The Symbol attribute of a :cpp:any:`~ast::FrameSet` axis is the same as that
  of its current :cpp:any:`~ast::Frame` (as specified by the Current attribute).

.. _astshim-Frame_System:

System
------

Coordinate system used to describe positions within the domain. (string)

In general it is possible for positions within a given physical
domain to be described using one of several different coordinate
systems. For instance, the :cpp:any:`~ast::SkyFrame` class can use galactic
coordinates, equatorial coordinates, etc, to describe positions on
the sky. As another example, the :cpp:any:`~ast::SpecFrame` class can use frequency,
wavelength, velocity, etc, to describe a position within an
electromagnetic spectrum. The :ref:`System <astshim-Frame_System>` attribute identifies the particular
coordinate system represented by a :cpp:any:`~ast::Frame`. Each class of :cpp:any:`~ast::Frame`
defines a set of acceptable values for this attribute, as listed
below (all are case insensitive). Where more than one alternative
:ref:`System <astshim-Frame_System>` value is shown, the first of will be returned when an
enquiry is made.

.. rubric:: Applicability

- :cpp:any:`~ast::Frame`

  The :ref:`System <astshim-Frame_System>` attribute for a basic :cpp:any:`~ast::Frame` always equals "Cartesian",
  and may not be altered.

- :cpp:any:`~ast::CmpFrame`

  The :ref:`System <astshim-Frame_System>` attribute for a :cpp:any:`~ast::CmpFrame` always equals "Compound",
  and may not be altered. In addition, the :cpp:any:`~ast::CmpFrame` class allows
  the :ref:`System <astshim-Frame_System>` attribute to be referenced for a component :cpp:any:`~ast::Frame` by
  including the index of an axis within the required component
  :cpp:any:`~ast::Frame`. For instance, "System(3)" refers to the :ref:`System <astshim-Frame_System>` attribute
  of the component :cpp:any:`~ast::Frame` which includes axis 3 of the :cpp:any:`~ast::CmpFrame`.

- :cpp:any:`~ast::FrameSet`

  The :ref:`System <astshim-Frame_System>` attribute of a :cpp:any:`~ast::FrameSet` is the same as that of its
  current :cpp:any:`~ast::Frame` (as specified by the Current attribute).

- :cpp:any:`~ast::SkyFrame`

  The :cpp:any:`~ast::SkyFrame` class supports the following :ref:`System <astshim-Frame_System>` values and
  associated celestial coordinate systems:

  - "AZEL": Horizon coordinates. The longitude axis is azimuth
    such that geographic north has an azimuth of zero and geographic
    east has an azimuth of +PI/2 radians. The zenith has elevation
    +PI/2. When converting to and from other celestial coordinate
    systems, no corrections are applied for atmospheric refraction
    or polar motion (however, a correction for diurnal aberattion is
    applied). Note, unlike most other
    celestial coordinate systems, this system is right handed. Also,
    unlike other :cpp:any:`~ast::SkyFrame` systems, the AzEl system is sensitive to
    the timescale in which the :ref:`Epoch <astshim-Frame_Epoch>` value is supplied. This is
    because of the gross diurnal rotation which this system undergoes,
    causing a small change in time to translate to a large rotation.
    When converting to or from an AzEl system, the :ref:`Epoch <astshim-Frame_Epoch>` value for
    both source and destination Sky:cpp:any:`Frames <ast::Frame>` should be supplied in the
    TDB timescale. The difference between TDB and TT is between 1
    and 2 milliseconds, and so a TT value can usually be supplied in
    place of a TDB value. The TT timescale is related to TAI via
    TT = TAI + 32.184 seconds.

  - "ECLIPTIC": Ecliptic coordinates (IAU 1980), referred to the
    ecliptic and mean equinox specified by the qualifying Equinox
    value.

  - "FK4": The old FK4 (barycentric) equatorial coordinate system,
    which should be qualified by an Equinox value. The underlying
    model on which this is based is non-inertial and rotates slowly
    with time, so for accurate work FK4 coordinate systems should
    also be qualified by an :ref:`Epoch <astshim-Frame_Epoch>` value.

  - "FK4-NO-E" or "FK4_NO_E": The old FK4 (barycentric) equatorial
    system but without the "E-terms of aberration" (e.g. some radio
    catalogues). This coordinate system should also be qualified by
    both an Equinox and an :ref:`Epoch <astshim-Frame_Epoch>` value.

  - "FK5" or "EQUATORIAL": The modern FK5 (barycentric) equatorial
    coordinate system. This should be qualified by an Equinox value.

  - "GALACTIC": Galactic coordinates (IAU 1958).

  - "GAPPT", "GEOCENTRIC" or "APPARENT": The geocentric apparent
    equatorial coordinate system, which gives the apparent positions
    of sources relative to the true plane of the Earth's equator and
    the equinox (the coordinate origin) at a time specified by the
    qualifying :ref:`Epoch <astshim-Frame_Epoch>` value. (Note that no Equinox is needed to
    qualify this coordinate system because no model "mean equinox"
    is involved.) These coordinates give the apparent right
    ascension and declination of a source for a specified date of
    observation, and therefore form an approximate basis for
    pointing a telescope. Note, however, that they are applicable to
    a fictitious observer at the Earth's centre, and therefore
    ignore such effects as atmospheric refraction and the (normally
    much smaller) aberration of light due to the rotational velocity
    of the Earth's surface. Geocentric apparent coordinates are
    derived from the standard FK5 (J2000.0) barycentric coordinates
    by taking account of the gravitational deflection of light by
    the Sun (usually small), the aberration of light caused by the
    motion of the Earth's centre with respect to the barycentre
    (larger), and the precession and nutation of the Earth's spin
    axis (normally larger still).

  - "HELIOECLIPTIC": Ecliptic coordinates (IAU 1980), referred to the
    ecliptic and mean equinox of J2000.0, in which an offset is added to
    the longitude value which results in the centre of the sun being at
    zero longitude at the date given by the :ref:`Epoch <astshim-Frame_Epoch>` attribute. Attempts to
    set a value for the Equinox attribute will be ignored, since this
    system is always referred to J2000.0.

  - "ICRS": The Internation Celestial Reference System, realised
    through the Hipparcos catalogue. Whilst not an equatorial system
    by definition, the ICRS is very close to the FK5 (J2000) system
    and is usually treated as an equatorial system. The distinction
    between ICRS and FK5 (J2000) only becomes important when accuracies
    of 50 milli-arcseconds or better are required. ICRS need not be
    qualified by an Equinox value.

  - "J2000": An equatorial coordinate system based on the mean
    dynamical equator and equinox of the J2000 epoch. The dynamical
    equator and equinox differ slightly from those used by the FK5
    model, and so a "J2000" :cpp:any:`~ast::SkyFrame` will differ slightly from an
    "FK5(Equinox=J2000)" :cpp:any:`~ast::SkyFrame`. The J2000 System need not be
    qualified by an Equinox value

  - "SUPERGALACTIC": De Vaucouleurs Supergalactic coordinates.

  - "UNKNOWN": Any other general spherical coordinate system. No
    :cpp:any:`~ast::Mapping` can be created between a pair of Sky:cpp:any:`Frames <ast::Frame>` if either of the
    Sky:cpp:any:`Frames <ast::Frame>` has :ref:`System <astshim-Frame_System>` set to "Unknown".

  Currently, the default :ref:`System <astshim-Frame_System>` value is "ICRS". However, this
  default may change in future as new astrometric standards
  evolve. The intention is to track the most modern appropriate
  standard. For this reason, you should use the default only if
  this is what you intend (and can tolerate any associated slight
  change in future). If you intend to use the ICRS system
  indefinitely, then you should specify it explicitly.

- :cpp:any:`~ast::SpecFrame`

  The :cpp:any:`~ast::SpecFrame` class supports the following :ref:`System <astshim-Frame_System>` values and
  associated spectral coordinate systems (the default is "WAVE" -
  wavelength). They are all defined in FITS-WCS paper III:

  - "FREQ": Frequency (GHz)
  - "ENER" or "ENERGY": Energy (J)
  - "WAVN" or "WAVENUM": Wave-number (1/m)
  - "WAVE" or "WAVELEN": Vacuum wave-length (Angstrom)
  - "AWAV" or "AIRWAVE": Wave-length in air (Angstrom)
  - "VRAD" or "VRADIO": Radio velocity (km/s)
  - "VOPT" or "VOPTICAL": Optical velocity (km/s)
  - "ZOPT" or "REDSHIFT": Redshift (dimensionless)
  - "BETA": Beta factor (dimensionless)
  - "VELO" or "VREL": Apparent radial ("relativistic") velocity (km/s)

  The default value for the :ref:`Unit <astshim-Frame_Unit>` attribute for each system is shown
  in parentheses. Note that the default value for the ActiveUnit flag
  is ``true``
  for a :cpp:any:`~ast::SpecFrame`, meaning that changes to the :ref:`Unit <astshim-Frame_Unit>` attribute for
  a :cpp:any:`~ast::SpecFrame` will result in the :cpp:any:`~ast::SpecFrame` being re-mapped within
  its enclosing :cpp:any:`~ast::FrameSet` in order to reflect the change in units
  (see astSetActiveUnit function for further information).

- :cpp:any:`~ast::TimeFrame`

  The :cpp:any:`~ast::TimeFrame` class supports the following :ref:`System <astshim-Frame_System>` values and
  associated coordinate systems (the default is "MJD"):

  - "MJD": Modified Julian Date (d)
  - "JD": Julian Date (d)
  - "JEPOCH": Julian epoch (yr)
  - "BEPOCH": Besselian (yr)

  The default value for the :ref:`Unit <astshim-Frame_Unit>` attribute for each system is shown
  in parentheses. Strictly, these systems should not allow changes
  to be made to the units. For instance, the usual definition of
  "MJD" and "JD" include the statement that the values will be in
  units of days. However, AST does allow the use of other units
  with all the above supported systems (except BEPOCH), on the
  understanding that conversion to the "correct" units involves
  nothing more than a simple scaling (1 yr = 365.25 d, 1 d = 24 h,
  1 h = 60 min, 1 min = 60 s). Besselian epoch values are defined
  in terms of tropical years of 365.2422 days, rather than the
  usual Julian year of 365.25 days. Therefore, to avoid any
  confusion, the :ref:`Unit <astshim-Frame_Unit>` attribute is automatically cleared to "yr" when
  a :ref:`System <astshim-Frame_System>` value of BEPOCH System is selected, and an error is
  reported if any attempt is subsequently made to change the :ref:`Unit <astshim-Frame_Unit>`
  attribute.

  Note that the default value for the ActiveUnit flag
  is ``true``
  for a :cpp:any:`~ast::TimeFrame`, meaning that changes to the :ref:`Unit <astshim-Frame_Unit>` attribute for
  a :cpp:any:`~ast::TimeFrame` will result in the :cpp:any:`~ast::TimeFrame` being re-mapped within
  its enclosing :cpp:any:`~ast::FrameSet` in order to reflect the change in units
  (see astSetActiveUnit function for further information).

  The :ref:`FluxFrame <astshim-FluxFrame>` class supports the following :ref:`System <astshim-Frame_System>` values and
  associated systems for measuring observed value:

  - "FLXDN": Flux per unit frequency (W/m^2/Hz)
  - "FLXDNW": Flux per unit wavelength (W/m^2/Angstrom)
  - "SFCBR": Surface brightness in frequency units (W/m^2/Hz/arcmin**2)
  - "SFCBRW": Surface brightness in wavelength units (W/m^2/Angstrom/arcmin**2)

  The above lists specified the default units for each :ref:`System <astshim-Frame_System>`. If an
  explicit value is set for the :ref:`Unit <astshim-Frame_Unit>` attribute but no value is set
  for :ref:`System <astshim-Frame_System>`, then the default :ref:`System <astshim-Frame_System>` value
  is determined by the :ref:`Unit <astshim-Frame_Unit>`
  string (if the units are not appropriate for describing any of the
  supported :ref:`System <astshim-Frame_System>`\ s then an error will be reported when an attempt is
  made to access the :ref:`System <astshim-Frame_System>` value). If no value has been specified for
  either :ref:`Unit <astshim-Frame_Unit>` or :ref:`System <astshim-Frame_System>`, then System=FLXDN and Unit=W/m^2/Hz are
  used.

.. _astshim-Frame_Title:

Title
-----

Frame title. (string)

This attribute holds a string which is used as a title in (e.g.)
graphical output to describe the coordinate system which a :cpp:any:`~ast::Frame`
represents. Examples might be "Detector Coordinates" or
"Galactic Coordinates".

If a :ref:`Title <astshim-Frame_Title>` value has not been set for a :cpp:any:`~ast::Frame`, then a suitable
default is supplied, depending on the class of the :cpp:any:`~ast::Frame`.

:ref:`Title <astshim-Frame_Title>` is intended purely for interpretation by human
readers and not by software.

.. rubric:: Applicability

- :cpp:any:`~ast::Frame`

  The default supplied by the :cpp:any:`~ast::Frame` class is "-d coordinate
  system", where ``<n>`` is the number of :cpp:any:`~ast::Frame` axes (NAxes
  attribute).

- :cpp:any:`~ast::CmpFrame`

  The :cpp:any:`~ast::CmpFrame` class re-defines the default :ref:`Title <astshim-Frame_Title>` value to be
  "-d compound coordinate system", where ``<n>`` is the number
  of :cpp:any:`~ast::CmpFrame` axes (``NAxes`` attribute).

- :cpp:any:`~ast::FrameSet`

  The :ref:`Title <astshim-Frame_Title>` attribute of a :cpp:any:`~ast::FrameSet` is the same as that of its
  current :cpp:any:`~ast::Frame` (as specified by the Current attribute).

.. _astshim-Frame_Top:

Top(axis)
---------

The highest axis value to be displayed (for instance, by the astGrid method). (double)

.. rubric:: Applicability

- :cpp:any:`~ast::Frame`

  The default supplied by the :cpp:any:`~ast::Frame` class is to display all axis
  values, without any limit.

- :cpp:any:`~ast::SkyFrame`

  The :cpp:any:`~ast::SkyFrame` class re-defines the default :ref:`Top <astshim-Frame_Top>` value to
  +90 degrees for latitude axes, and 180 degrees for co-latitude axes. The
  default for longitude axes is to display all axis values.

.. _astshim-Frame_Unit:

Unit(axis)
----------

Physical units for formatted axis values. (string)

This attribute contains a textual representation of the physical
units used to represent formatted coordinate values on a particular
axis of a :cpp:any:`~ast::Frame`.

The astSetActiveUnit function controls how the :ref:`Unit <astshim-Frame_Unit>` values
are used.

.. rubric:: Applicability

- :cpp:any:`~ast::Frame`

  The default supplied by the :cpp:any:`~ast::Frame` class is an empty string.

- :cpp:any:`~ast::SkyFrame`

  The :cpp:any:`~ast::SkyFrame` class re-defines the default :ref:`Unit <astshim-Frame_Unit>` value (e.g. to
  "hh:mm:ss.sss") to describe the character string returned by
  the astFormat function when formatting coordinate values.
  the AST_FORMAT function when formatting coordinate values.

- :cpp:any:`~ast::SpecFrame`

  The :cpp:any:`~ast::SpecFrame` class re-defines the default :ref:`Unit <astshim-Frame_Unit>` value so that it
  is appropriate for the current :ref:`System <astshim-Frame_System>` value.
  See the :ref:`System <astshim-Frame_System>`
  attribute for details. An error will be reported if an attempt
  is made to use an inappropriate :ref:`Unit <astshim-Frame_Unit>`.

- :cpp:any:`~ast::TimeFrame`

  The :cpp:any:`~ast::TimeFrame` class re-defines the default :ref:`Unit <astshim-Frame_Unit>` value so that it
  is appropriate for the current :ref:`System <astshim-Frame_System>` value.
  See the :ref:`System <astshim-Frame_System>`
  attribute for details. An error will be reported if an attempt
  is made to use an inappropriate :ref:`Unit <astshim-Frame_Unit>` (e.g. "km").

- :cpp:any:`~ast::FrameSet`

  The :ref:`Unit <astshim-Frame_Unit>` attribute of a :cpp:any:`~ast::FrameSet` axis is the same as that of
  its current :cpp:any:`~ast::Frame` (as specified by the Current attribute).

.. rubric:: Notes

- This attribute described the units used when an axis value is
  formatted into a string using :cpp:any:`Frame::format <ast::Frame::format>`.
  In some cases these units may be different to those used to represent
  floating point axis values within application code (for instance a
  :cpp:any:`~ast::SkyFrame` always uses radians to represent floating point axis values).
  The InternalUnit attribute described the units used for floating
  point values.
