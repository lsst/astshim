.. _astshim-Mapping_Attributes:

##################
Mapping attributes
##################

.. _astshim-Mapping_Invert:

Invert
------

Has this mapping been inverted?

If the attribute value is ``false`` (the default), the :cpp:any:`~ast::Mapping`'s behaviour
is in the usual direction. However, if it is ``true`` then, its two transformations
have been inter-changed, so that the :cpp:any:`~ast::Mapping` displays the inverse of its native behaviour.

:cpp:any:`Mapping::inverted <ast::Mapping::inverted>` returns the inverse of the mapping (e.g. a copy of the mapping
with its :ref:`Invert <astshim-Mapping_Invert>` property set)

.. rubric:: Applicability

- :cpp:any:`~ast::Mapping`

  All Mappings have this attribute.

- :cpp:any:`~ast::UnitMap`

  The value of the Invert attribute has no effect on the behaviour of a UnitMap.

- :cpp:any:`~ast::FrameSet`

  Inverting a :cpp:any:`~ast::FrameSet` will cause its base and current Frames (and its
  :ref:`Base <astshim-FrameSet_Base>` and :ref:`Current <astshim-FrameSet_Current>` attributes) to be interchanged.
  This, in turn, may affect other properties and attributes of the :cpp:any:`~ast::FrameSet`
  (such as :ref:`NIn <astshim-Mapping_NIn>`, :ref:`NOut <astshim-Mapping_NOut>`, :ref:`NAxes <astshim-Frame_NAxes>`,
  :ref:`TranForward <astshim-Mapping_TranForward>`, :ref:`TranInverse <astshim-Mapping_TranInverse>`, etc.).
  The Invert attribute of a :cpp:any:`~ast::FrameSet` is not itself affected by selecting a new
  base or current Frame.

.. _astshim-Mapping_IsLinear:

IsLinear
--------

Is the is an instance of a class that always represents a linear transformation?

Note, some :cpp:any:`~ast::Mapping` classes can represent linear or non-linear transformations
(the :cpp:any:`~ast::MathMap` class for instance). Such classes have a ``false`` value for
the :ref:`IsLinear <astshim-Mapping_IsLinear>` attribute. Specific instances of such classes
can be tested for linearity using the astLinearApprox function.

.. rubric:: Applicability

- :cpp:any:`~ast::Mapping`

  All Mappings have this attribute.

- :cpp:any:`~ast::CmpMap`

  The :ref:`IsLinear <astshim-Mapping_IsLinear>` value for a :cpp:any:`~ast::CmpMap` is determined by
  the classes of the encapsulated Mappings. For instance, a :cpp:any:`~ast::CmpMap`
  that combines a :cpp:any:`~ast::ZoomMap` and a :cpp:any:`~ast::ShiftMap` will have a ``true`` value for
  its :ref:`IsLinear <astshim-Mapping_IsLinear>` attribute, but a :cpp:any:`~ast::CmpMap` that contains
  a :cpp:any:`~ast::MathMap` will have a value of ``false`` for its :ref:`IsLinear <astshim-Mapping_IsLinear>` attribute.

- :cpp:any:`~ast::Frame`

  The :ref:`IsLinear <astshim-Mapping_IsLinear>` value for a :cpp:any:`~ast::Frame` is ``true``
  (since a :cpp:any:`~ast::Frame` is equivalent to a UnitMap).

- :cpp:any:`~ast::FrameSet`

  The :ref:`IsLinear <astshim-Mapping_IsLinear>` value for a :cpp:any:`~ast::FrameSet` is obtained from
  the :cpp:any:`~ast::Mapping` from the base :cpp:any:`~ast::Frame` to the current :cpp:any:`~ast::Frame`.

.. _astshim-Mapping_IsSimple:

IsSimple
--------

Has the mapping been simplified by the :cpp:any:`Mapping::simplified <ast::Mapping::simplified>` method?

If the :ref:`IsSimple <astshim-Mapping_IsSimple>` value is ``true``, then the Mapping has been simplified
and so there is nothing to be gained by simplifying it again. Indeed, :cpp:any:`Mapping::simplified <ast::Mapping::simplified>`
will immediately return the Mapping unchanged if :ref:`IsSimple <astshim-Mapping_IsSimple>` is ``true``.

.. rubric:: Applicability

- :cpp:any:`~ast::Mapping`

  All Mappings have this attribute.

- :cpp:any:`~ast::Frame`

  All classes of Frame return ``false`` for the :ref:`IsSimple <astshim-Mapping_IsSimple>` attribute.
  This is because changes can be made to a Frame which affect the :cpp:any:`~ast::Mapping`
  represented by the Frame, and so there can be no guarantee that the :cpp:any:`~ast::Mapping`
  may not need re-simplifying. Most non-Frame Mappings, on the other hand,
  are immutable and so when they are simplified it is certain that they will remain in a simple state.

.. _astshim-Mapping_NIn:

NIn
---

The number of coordinate values for an input point for a :cpp:any:`~ast::Mapping`
(i.e. the number of dimensions of the space in which the :cpp:any:`~ast::Mapping`'s input points reside).

.. rubric:: Applicability

- :cpp:any:`~ast::Mapping`

  All Mappings have this attribute.

- :cpp:any:`~ast::CmpMap`

  If a :cpp:any:`~ast::CmpMap`'s component Mappings are joined in series
  then its :ref:`NIn <astshim-Mapping_NIn>` attribute is equal to
  the :ref:`NIn <astshim-Mapping_NIn>` attribute of the first component
  (or to the :ref:`NOut <astshim-Mapping_NOut>` attribute of the second component
  if the the :cpp:any:`~ast::CmpMap` is inverted).

  If a :cpp:any:`~ast::CmpMap`'s component :cpp:any:`Mappings <ast::Mapping>` are joined in parallel,
  then its :ref:`NIn <astshim-Mapping_NIn>` attribute is given by the sum of
  the :ref:`NIn <astshim-Mapping_NIn>` attributes of each component
  (or the sum of their :ref:`NOut <astshim-Mapping_NOut>` attributes if the
  :cpp:any:`~ast::CmpMap` is inverted).

- :cpp:any:`~ast::Frame`

  The :ref:`NIn <astshim-Mapping_NIn>` attribute for a Frame is always equal to
  the number of :cpp:any:`~ast::Frame` axes (:ref:`NAxes <astshim-Frame_NAxes>` attribute).

- :cpp:any:`~ast::FrameSet`

  The :ref:`NIn <astshim-Mapping_NIn>` attribute of a :cpp:any:`~ast::FrameSet` is equal to the number of axes
  (:ref:`NAxes <astshim-Frame_NAxes>` attribute) of its base Frame
  (or the current frame if the :cpp:any:`~ast::FrameSet` is inverted).
  The :ref:`NIn <astshim-Mapping_NIn>` attribute value may therefore change
  if a new base Frame or current frame is selected.

.. _astshim-Mapping_NOut:

NOut
----

The number of coordinate values for an output point for a :cpp:any:`~ast::Mapping`
(i.e. the number of dimensions of the space in which the :cpp:any:`~ast::Mapping`'s output points reside).

.. rubric:: Applicability

- :cpp:any:`~ast::Mapping`

  All Mappings have this attribute.

- :cpp:any:`~ast::CmpMap`

  If a :cpp:any:`~ast::CmpMap`'s component Mappings are joined in series
  then its :ref:`NOut <astshim-Mapping_NOut>` attribute is equal to
  the :ref:`NOut <astshim-Mapping_NOut>` attribute of the last component
  (or to the :ref:`NIn <astshim-Mapping_NIn>` attribute of the first component
  if the the :cpp:any:`~ast::CmpMap` is inverted).

  If a :cpp:any:`~ast::CmpMap`'s component :cpp:any:`Mappings <ast::Mapping>` are joined in parallel,
  then its :ref:`NOut <astshim-Mapping_NOut>` attribute is given by the sum of
  the :ref:`NOut <astshim-Mapping_NOut>` attributes of each component
  (or the sum of their :ref:`NIn <astshim-Mapping_NIn>` attributes if the
  :cpp:any:`~ast::CmpMap` is inverted).

- :cpp:any:`~ast::Frame`

  The :ref:`NOut <astshim-Mapping_NOut>` attribute for a Frame is always equal to
  the number of :cpp:any:`~ast::Frame` axes (:ref:`NAxes <astshim-Frame_NAxes>` attribute).

- :cpp:any:`~ast::FrameSet`

  The :ref:`NOut <astshim-Mapping_NOut>` attribute of a :cpp:any:`~ast::FrameSet` is equal to the number of axes
  (:ref:`NAxes <astshim-Frame_NAxes>` attribute) of its current Frame
  (or the base frame if the :cpp:any:`~ast::FrameSet` is inverted).
  The :ref:`NOut <astshim-Mapping_NOut>` attribute value may therefore change
  if a new current frame or base frame is selected.

.. _astshim-Mapping_Report:

Report
------

Report transformed coordinates to stdout?

If ``Report`` is ``false`` (the default), no report is made. However, if it is ``true``,
the coordinates of each point are reported (both before and after transformation)
by writing them to standard output.

This attribute is provided as an aid to debugging, and to avoid having to report values explicitly
in simple programs.

.. rubric:: Applicability

- :cpp:any:`~ast::Mapping`

  All Mappings have this attribute.

- :cpp:any:`~ast::CmpMap`

  When applied to a compound :cpp:any:`~ast::Mapping` (:cpp:any:`~ast::CmpMap`), only the :ref:`Report <astshim-Mapping_Report>` attribute
  of the :cpp:any:`~ast::CmpMap`, and not those of its component :cpp:any:`Mappings <ast::Mapping>`, is used.
  Coordinate information is never reported for the component :cpp:any:`Mappings <ast::Mapping>` individually,
  only for the complete :cpp:any:`~ast::CmpMap`.

- :cpp:any:`~ast::Frame`

  When applied to any :cpp:any:`~ast::Frame`, the formatting capabilities of the Frame
  (as provided by the :cpp:any:`Frame::format <ast::Frame::format>`) will be used to format the reported coordinates.

- :cpp:any:`~ast::FrameSet`

  When applied to any :cpp:any:`~ast::FrameSet`, the formatting capabilities of the
  base and current :cpp:any:`Frames <ast::Frame>`
  will be used (as above) to individually format the input and output coordinates, as appropriate.
  The :ref:`Report <astshim-Mapping_Report>` attribute of a :cpp:any:`~ast::FrameSet` is not itself affected by
  selecting a new base or current Frame, but the resulting formatting capabilities may be.

.. rubric:: Notes

- Unlike most other attributes, the value of the :ref:`Report <astshim-Mapping_Report>` attribute is not transferred
  when a :cpp:any:`~ast::Mapping` is copied. Instead, its value is undefined (and therefore defaults to zero) in any copy.
  Similarly, it becomes undefined in any external representation of a :cpp:any:`~ast::Mapping`
  produced by :cpp:any:`Channel::write <ast::Channel::write>`.

.. _astshim-Mapping_TranForward:

TranForward
-----------

Is the forward transformation defined?

This attribute indicates whether a :cpp:any:`~ast::Mapping` is able to transform coordinates
in the "forward" direction (i.e. converting input coordinates into output coordinates).

If this attribute is non-zero, the forward transformation is available. Otherwise, it is not.

.. rubric:: Applicability

- :cpp:any:`~ast::Mapping`

  All Mappings have this attribute.

- :cpp:any:`~ast::CmpMap`

  The :ref:`TranForward <astshim-Mapping_TranForward>` attribute value for a :cpp:any:`~ast::CmpMap` is given by
  the boolean AND of the value for each component :cpp:any:`~ast::Mapping`.

- :cpp:any:`~ast::FrameSet`

  The :ref:`TranForward <astshim-Mapping_TranForward>` attribute of a :cpp:any:`~ast::FrameSet` applies to
  the transformation which converts between the :cpp:any:`~ast::FrameSet`'s base :cpp:any:`~ast::Frame` and its current :cpp:any:`~ast::Frame`
  (as specified by the :ref:`Base <astshim-FrameSet_Base>` and :ref:`Current <astshim-FrameSet_Current>` attributes).

  This value is given by the boolean AND of the :ref:`TranForward <astshim-Mapping_TranForward>` values
  which apply to each of the individual sub-Mappings required to perform this conversion.
  The :ref:`TranForward <astshim-Mapping_TranForward>` attribute value for a :cpp:any:`~ast::FrameSet` may therefore change
  if a new base or current Frame is selected.

.. rubric:: Notes

- An error will result if a Mapping with a TranForward value of zero is used to transform coordinates
  in the forward direction.

.. _astshim-Mapping_TranInverse:

TranInverse
-----------

Is the inverse transformation defined?

This attribute indicates whether a :cpp:any:`~ast::Mapping` is able to transform coordinates
in the "inverse" direction (i.e. converting input coordinates into output coordinates).

If this attribute is non-zero, the inverse transformation is available. Otherwise, it is not.

.. rubric:: Applicability

- :cpp:any:`~ast::Mapping`

  All Mappings have this attribute.

- :cpp:any:`~ast::CmpMap`

  The :ref:`TranInverse <astshim-Mapping_TranInverse>` attribute value for a :cpp:any:`~ast::CmpMap` is given by
  the boolean AND of the value for each component :cpp:any:`~ast::Mapping`.

- :cpp:any:`~ast::FrameSet`

  The :ref:`TranInverse <astshim-Mapping_TranInverse>` attribute of a :cpp:any:`~ast::FrameSet` applies to
  the transformation which converts between the :cpp:any:`~ast::FrameSet`'s current :cpp:any:`~ast::Frame` and its base :cpp:any:`~ast::Frame`
  (as specified by the :ref:`Current <astshim-FrameSet_Current>` and :ref:`Base <astshim-FrameSet_Base>` attributes).

  This value is given by the boolean AND of the :ref:`TranInverse <astshim-Mapping_TranInverse>` values
  which apply to each of the individual sub-Mappings required to perform this conversion.
  The :ref:`TranInverse <astshim-Mapping_TranInverse>` attribute value for a :cpp:any:`~ast::FrameSet` may therefore change
  if a new current or base Frame is selected.

.. rubric:: Notes

- An error will result if a Mapping with a TranInverse value of zero is used to transform coordinates
  in the inverse direction.
