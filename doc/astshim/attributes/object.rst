.. _astshim-Object_Attributes:

#################
Object attributes
#################

.. _astshim-Object_Class:

Class
-----

The name of the class to which an :cpp:any:`~ast::Object` belongs. (string, read-only)

.. _astshim-Object_ID:

ID
--

:cpp:any:`~ast::Object` identification string that is not copied. (string)

This attribute contains a string which may be used to identify
the :cpp:any:`~ast::Object` to which it is attached. There is no restriction on
the contents of this string, which is not used internally by the
AST library, and is simply returned without change when
required. The default value is an empty string.

An identification string can be valuable when, for example,
several Objects have been stored in a file (using :cpp:any:`Channel::write <ast::Channel::write>`) and
are later retrieved (using :cpp:any:`Channel::read <ast::Channel::read>`). Consistent use of the :ref:`ID <astshim-Object_ID>`
attribute allows the retrieved Objects to be identified without
depending simply on the order in which they were stored.

This attribute may also be useful during debugging, to
distinguish similar Objects when using astShow to display them.

.. rubric:: Notes

- Unlike most other attributes, the value of :ref:`ID <astshim-Object_ID>` is
  not transferred when an :cpp:any:`~ast::Object` is copied. Instead, its value is
  undefined (and therefore defaults to an empty string) in any
  copy. However, it is retained in any external representation of
  an :cpp:any:`~ast::Object` produced by :cpp:any:`Channel::write <ast::Channel::write>`

.. _astshim-Object_Ident:

Ident
-----

Permanent :cpp:any:`~ast::Object` identification string that is copied. (string)

This attribute is like :ref:`ID <astshim-Object_ID>`, in that it contains a
string which may be used to identify the :cpp:any:`~ast::Object` to which it is
attached. The only difference between :ref:`ID <astshim-Object_ID>`
and :ref:`Ident <astshim-Object_Ident>` is that :ref:`Ident <astshim-Object_Ident>`
is transferred when an :cpp:any:`~ast::Object` is copied, but :ref:`ID <astshim-Object_ID>` is not.

.. _astshim-Object_NObject:

NObject
-------

Number of Objects in class. (int, read only)

This attribute gives the total number of Objects currently in
existence in the same class as the :cpp:any:`~ast::Object` whose attribute value
is requested. This count does not include Objects which belong
to derived (more specialised) classes.

This attribute is mainly intended for debugging. It can be used
to detect whether Objects which should have been deleted have,
in fact, been deleted.

.. _astshim-Object_ObjSize:

ObjSize
-------

The in-memory size of the :cpp:any:`~ast::Object`, in bytes. (int, read-only)

This attribute gives the total number of bytes of memory used by
the :cpp:any:`~ast::Object`. This includes any Objects which are encapsulated within
the supplied :cpp:any:`~ast::Object`.

.. _astshim-Object_RefCount:

RefCount
--------

Count of active :cpp:any:`~ast::Object` pointers. (int, read-only)

This attribute gives the number of active pointers associated
with an :cpp:any:`~ast::Object`. It is modified whenever pointers are created or
annulled. The count
includes the initial pointer issued when the :cpp:any:`~ast::Object` was created.

If the reference count for an :cpp:any:`~ast::Object` falls to zero, then the :cpp:any:`~ast::Object` will be deleted.

.. _astshim-Object_UseDefs:

UseDefs
-------

Use default values for unspecified attributes? (bool)

This attribute specifies whether default values should be used
internally for object attributes which have not been assigned a
value explicitly. If a non-zero value (the default) is supplied for
:ref:`UseDefs <astshim-Object_UseDefs>`, then default values will be used for attributes which have
not explicitly been assigned a value. If zero is supplied for :ref:`UseDefs <astshim-Object_UseDefs>`,
then an error will be reported if an attribute for which no explicit
value has been supplied is needed internally within AST.

Many attributes (including the :ref:`UseDefs <astshim-Object_UseDefs>` attribute itself) are unaffected
by the setting of :ref:`UseDefs <astshim-Object_UseDefs>`, and default values will always
be used without error for such attributes. The "Applicability:" section
below lists the attributes which are affected by the setting of :ref:`UseDefs <astshim-Object_UseDefs>`.

Note, :ref:`UseDefs <astshim-Object_UseDefs>` only affects access to attributes internally within
AST. The public accessor functions such as :cpp:any:`Object::getC <ast::Object::getC>`
are unaffected by the :ref:`UseDefs <astshim-Object_UseDefs>` attribute - default values will always
be returned if no value has been set. Application code should use
:cpp:any:`Object::test <ast::Object::test>` if required to determine if a value has been set for an
attribute.

.. rubric:: Applicability

- :cpp:any:`~ast::Object`

  All Objects have this attribute, but ignore its setting except
  as described below for individual classes.

- :cpp:any:`~ast::FrameSet`

  The default value of :ref:`UseDefs <astshim-Object_UseDefs>` for a FrameSet is redefined to be
  the :ref:`UseDefs <astshim-Object_UseDefs>` value of its current Frame.

- :cpp:any:`~ast::CmpFrame`

  The default value of :ref:`UseDefs <astshim-Object_UseDefs>` for a CmpFrame is redefined to be
  the :ref:`UseDefs <astshim-Object_UseDefs>` value of its first component Frame.

- :ref:`Region <astshim-Region>`

  The default value of :ref:`UseDefs <astshim-Object_UseDefs>` for a Region is redefined to be
  the :ref:`UseDefs <astshim-Object_UseDefs>` value of its encapsulated Frame.

- :cpp:any:`~ast::Frame`

  If :ref:`UseDefs <astshim-Object_UseDefs>` is zero, an error is reported when aligning Frames if the
  Epoch, ObsLat or ObsLon attribute is required but has not been
  assigned a value explicitly.

- :cpp:any:`~ast::SkyFrame`

  If :ref:`UseDefs <astshim-Object_UseDefs>` is zero, an error is reported when aligning SkyFrames
  if any of the following attributes are required but have not been
  assigned a value explicitly: Epoch, Equinox.

- :cpp:any:`~ast::SpecFrame`

  If :ref:`UseDefs <astshim-Object_UseDefs>` is zero, an error is reported when aligning SpecFrames
  if any of the following attributes are required but have not been
  assigned a value explicitly: Epoch, RefRA, RefDec, RestFreq,
  SourceVel, StdOfRest.

- :ref:`DSBSpecFrame <astshim-DSBSpecFrame>`

  If :ref:`UseDefs <astshim-Object_UseDefs>` is zero, an error is reported when aligning DSBSpecFrames
  or when accessing the ImagFreq attribute if any of the following
  attributes are required but have not been assigned a value explicitly:
  Epoch, DSBCentre, IF.
