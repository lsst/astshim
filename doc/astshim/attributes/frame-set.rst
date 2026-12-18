.. _astshim-FrameSet_Attributes:

###################
FrameSet attributes
###################

.. _astshim-FrameSet_AllVariants:

AllVariants
-----------

A list of the variant :cpp:any:`Mappings <ast::Mapping>` associated with the current :cpp:any:`~ast::Frame`. (string, read only)

This attribute gives a space separated list of the names of all the
variant :cpp:any:`Mappings <ast::Mapping>` associated with the current :cpp:any:`~ast::Frame` (see attribute
:ref:`Variant <astshim-FrameSet_Variant>`). If the current :cpp:any:`~ast::Frame` has no variant :cpp:any:`Mappings <ast::Mapping>`, then the
list will hold a single entry equal to the :ref:`Domain <astshim-Frame_Domain>` name of the
current :cpp:any:`~ast::Frame`.

.. _astshim-FrameSet_Base:

Base
----

Index of base :cpp:any:`~ast::Frame`, starting from 1. (int)

This attribute gives the index of the :cpp:any:`~ast::Frame` which is to be
regarded as the "base" :cpp:any:`~ast::Frame` within a :cpp:any:`~ast::FrameSet`. The default is
the first :cpp:any:`~ast::Frame` added to the :cpp:any:`~ast::FrameSet` when it is created (this
:cpp:any:`~ast::Frame` always has an index of 1).

When setting a new value for this attribute, a string may be
supplied instead of an integer index. In this case a search
is made within the :cpp:any:`~ast::FrameSet` for a :cpp:any:`~ast::Frame` that has its :ref:`Domain <astshim-Frame_Domain>`
attribute value equal to the supplied string (the comparison is
case-insensitive). If found, the :cpp:any:`~ast::Frame` is made the base :cpp:any:`~ast::Frame`.
Otherwise an error is reported.

.. rubric:: Notes

- The :cpp:any:`Inverse <ast::Mapping::inverted>` of a :cpp:any:`~ast::FrameSet`
  has the values of its :ref:`Base <astshim-FrameSet_Base>` and :ref:`Current <astshim-FrameSet_Current>` attributes interchanged.

.. _astshim-FrameSet_Current:

Current
-------

Index of current :cpp:any:`~ast::Frame`, starting from 1. (int)

This attribute gives the index of the :cpp:any:`~ast::Frame` which is to be
regarded as the "current" :cpp:any:`~ast::Frame` within a :cpp:any:`~ast::FrameSet`. The default
is the most recent :cpp:any:`~ast::Frame` added to the :cpp:any:`~ast::FrameSet` (this :cpp:any:`~ast::Frame`
always has an index equal to the :cpp:any:`~ast::FrameSet`'s NFrame attribute).

When setting a new value for this attribute, a string may be
supplied instead of an integer index. In this case a search
is made within the :cpp:any:`~ast::FrameSet` for a :cpp:any:`~ast::Frame` that has its :ref:`Domain <astshim-Frame_Domain>`
attribute value equal to the supplied string (the comparison is
case-insensitive). If found, the :cpp:any:`~ast::Frame` is made the current :cpp:any:`~ast::Frame`.
Otherwise an error is reported.

.. rubric:: Notes

- The :cpp:any:`Inverse <ast::Mapping::inverted>` of a :cpp:any:`~ast::FrameSet`
  has the values of its :ref:`Base <astshim-FrameSet_Base>` and :ref:`Current <astshim-FrameSet_Current>` attributes interchanged.

.. _astshim-FrameSet_NFrame:

NFrame
------

Number of :cpp:any:`Frames <ast::Frame>` in a :cpp:any:`~ast::FrameSet`. (int, read only)

This attribute gives the number of :cpp:any:`Frames <ast::Frame>` in a :cpp:any:`~ast::FrameSet`. This
value will change as :cpp:any:`Frames <ast::Frame>` are added or removed, but will
always be at least one.

.. _astshim-FrameSet_Variant:

Variant
-------

Indicates which variant of the current :cpp:any:`~ast::Frame` is to be used. (string)

This attribute can be used to change the :cpp:any:`~ast::Mapping` that connects the
current :cpp:any:`~ast::Frame` to the other :cpp:any:`Frames <ast::Frame>` in the :cpp:any:`~ast::FrameSet`. By default, each
:cpp:any:`~ast::Frame` in a :cpp:any:`~ast::FrameSet` is connected to the other :cpp:any:`Frames <ast::Frame>` by a single
:cpp:any:`~ast::Mapping` that can only be changed by using :cpp:any:`FrameSet::remapFrame <ast::FrameSet::remapFrame>`.
However, it is also possible to associate multiple :cpp:any:`Mappings <ast::Mapping>`
with a :cpp:any:`~ast::Frame`, each :cpp:any:`~ast::Mapping` having an identifying name. If this is
done, the :ref:`Variant <astshim-FrameSet_Variant>` attribute can be set to indicate the name of
the :cpp:any:`~ast::Mapping` that is to be used with the current :cpp:any:`~ast::Frame`.

A possible (if unlikely) use-case is to create a :cpp:any:`~ast::FrameSet` that can
be used to describe the WCS of an image formed by co-adding images
of two different parts of the sky. In such an image, each pixel contains
flux from two points on the sky.and so the WCS for the image should
ideally contain one pixel :cpp:any:`~ast::Frame` and two SkyFrames - one describing
each of the two co-added images. There is nothing to prevent a
:cpp:any:`~ast::FrameSet` containing two explicit SkyFrames, but the problem then arises
of how to distinguish between them. The two primary characteristics of
a :cpp:any:`~ast::Frame` that distinguishes it from other :cpp:any:`Frames <ast::Frame>` are its class and its
:ref:`Domain <astshim-Frame_Domain>` attribute value. The class of a :cpp:any:`~ast::Frame` cannot be changed, but we
could in principle use two different :ref:`Domain <astshim-Frame_Domain>` values to distinguish the
two SkyFrames. However, in practice it is not uncommon for application
software to assume that SkyFrames will have the default :ref:`Domain <astshim-Frame_Domain>` value
of "SKY". That is, instead of searching for :cpp:any:`Frames <ast::Frame>` that have a class
of "SkyFrame", such software searches for :cpp:any:`Frames <ast::Frame>` that have a :ref:`Domain <astshim-Frame_Domain>`
of "SKY". To alleviate this problem, it is possible to add a single
SkyFrame to the :cpp:any:`~ast::FrameSet`, but specifying two alternate :cpp:any:`Mappings <ast::Mapping>` to
use with the SkyFrame. Setting the :ref:`Variant <astshim-FrameSet_Variant>` attribute to the name
of one or the other of these alternate :cpp:any:`Mappings <ast::Mapping>` will cause the
SkyFrame to be remapped within the :cpp:any:`~ast::FrameSet` so that it uses the
specified :cpp:any:`~ast::Mapping`. The same facility can be used with any class of
:cpp:any:`~ast::Frame`, not just SkyFrames.

To use this facility, the :cpp:any:`~ast::Frame` should first be added to the
:cpp:any:`~ast::FrameSet` in the usual manner using :cpp:any:`FrameSet::addFrame <ast::FrameSet::addFrame>`.
By default, the :cpp:any:`~ast::Mapping` supplied to :cpp:any:`FrameSet::addFrame <ast::FrameSet::addFrame>`
is assigned a name equal to the :ref:`Domain <astshim-Frame_Domain>` name of the :cpp:any:`~ast::Frame`.
To assign a different name to it, call :cpp:any:`FrameSet::renameVariant <ast::FrameSet::renameVariant>`.
The :cpp:any:`FrameSet::addVariant <ast::FrameSet::addVariant>` method should then be called repeatedly
to add each required extra :cpp:any:`~ast::Mapping` to the current :cpp:any:`~ast::Frame`,
supplying a unique name for each one.

Each :cpp:any:`~ast::Frame` in a :cpp:any:`~ast::FrameSet` can have its own set of variant :cpp:any:`Mappings <ast::Mapping>`.
To control the :cpp:any:`Mappings <ast::Mapping>` in use with a specific :cpp:any:`~ast::Frame`, you need first
to make it the current :cpp:any:`~ast::Frame` in the :cpp:any:`~ast::FrameSet`.

The :cpp:any:`FrameSet::mirrorVariants <ast::FrameSet::mirrorVariants>` function
allows the effects of variant :cpp:any:`Mappings <ast::Mapping>` associated with a nominated
:cpp:any:`~ast::Frame` to be propagated to other :cpp:any:`Frames <ast::Frame>` in the :cpp:any:`~ast::FrameSet`.

Once this has been done, setting a new value for the :ref:`Variant <astshim-FrameSet_Variant>`
attribute of a :cpp:any:`~ast::FrameSet` will cause the current :cpp:any:`~ast::Frame` in the
:cpp:any:`~ast::FrameSet` to be remapped to use the specified variant :cpp:any:`~ast::Mapping`. An
error will be reported if the current :cpp:any:`~ast::Frame` has no variant :cpp:any:`~ast::Mapping`
with the supplied name.

Getting the value of the :ref:`Variant <astshim-FrameSet_Variant>` attribute will return the name
of the variant :cpp:any:`~ast::Mapping` currently in use with the current :cpp:any:`~ast::Frame`. If
the :cpp:any:`~ast::Frame` has no variant :cpp:any:`Mappings <ast::Mapping>`, the value will default to the
:ref:`Domain <astshim-Frame_Domain>` name of the current :cpp:any:`~ast::Frame`.

Clearing the :ref:`Variant <astshim-FrameSet_Variant>` attribute will have the effect of removing
all variant :cpp:any:`Mappings <ast::Mapping>` (except for the currently selected :cpp:any:`~ast::Mapping`) from
the current :cpp:any:`~ast::Frame`.

Testing the :ref:`Variant <astshim-FrameSet_Variant>` attribute will return
a non-zero value if the current :cpp:any:`~ast::Frame` contains any variant :cpp:any:`Mappings <ast::Mapping>`,
and zero otherwise.

A complete list of the names associated with all the available
variant :cpp:any:`Mappings <ast::Mapping>` in the current :cpp:any:`~ast::Frame` can be obtained from the
:ref:`AllVariants <astshim-FrameSet_AllVariants>` attribute.

If a :cpp:any:`~ast::Frame` with variant :cpp:any:`Mappings <ast::Mapping>` is remapped using
:cpp:any:`FrameSet::remapFrame <ast::FrameSet::remapFrame>`, the currently selected variant :cpp:any:`~ast::Mapping` is used by
:cpp:any:`FrameSet::remapFrame <ast::FrameSet::remapFrame>`
and the other variant :cpp:any:`Mappings <ast::Mapping>` are removed from the :cpp:any:`~ast::Frame`.
