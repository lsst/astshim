.. cpp:namespace:: ast

.. _astshim:

#######
astshim
#######

astshim is a C++ and Python shim around a subset of `Starlink AST <https://starlink.eao.hawaii.edu/starlink/AST>`_, a library for handling world coordinate systems in astronomy.
For detailed documentation of AST, see `SUN/211 <https://starlink.eao.hawaii.edu/devdocs/sun211.htx/sun211.html>`_.

The focus of astshim is on support for spatial mappings for use by LSST.
Thus few of AST's functions that support time, spectra and tables have yet been wrapped.
The Python wrapper uses pybind11.
The C++ API is documented in the :ref:`ast <cpp-api-ast>` namespace of the C++ API reference, and the attributes of AST objects are described in :ref:`astshim-attributes`.

.. _astshim-differences:

Differences between astshim and Starlink AST
============================================

- Most functions in AST are classes or methods in this shim.
- New class :cpp:class:`FrameDict`, which is a :cpp:class:`FrameSet` that can reference frames by domain name.
- The :cpp:func:`Mapping::applyForward` and :cpp:func:`Mapping::applyInverse` methods transform single points or lists of points.
  These replace AST's ``astTran<X>`` functions, and no ``invert`` flag is supported.
  There are three versions of each method:

  - Accept a ``std::vector<double>`` and return a new ``std::vector<double>``.
    This is the simplest version to use if you wish to transform a single point.
  - Accept a 2-dimensional ndarray and return a newly allocated 2-dimensional ndarray.
  - Accept a 2-dimensional ndarray and fill a pre-allocated 2-dimensional ndarray.

- :cpp:class:`Mappings <Mapping>` may not be inverted in place.
  Instead, call :cpp:func:`Mapping::inverted` to get an inverse mapping, and :cpp:func:`Mapping::isInverted` to find out if a mapping is inverted.
- Compound mappings and frames have a few minor changes:

  - New classes :cpp:class:`SeriesMap` and :cpp:class:`ParallelMap` are subclasses of :cpp:class:`CmpMap`, and any compound mapping is always an instance of one or the other of these subclasses.
    Thus ``Object.getClassName`` returns "SeriesMap" or "ParallelMap" for all compound maps.
  - Added :cpp:func:`Mapping::then` as a convenient way to make a :cpp:class:`SeriesMap`, and :cpp:func:`Mapping::under` as a convenient way to make a :cpp:class:`ParallelMap`.
  - Added :cpp:func:`Frame::under` as a convenient way to make a :cpp:class:`CmpFrame`.
  - Instead of wrapping ``astDecompose``:

    - Call ``CmpMap.operator[]`` to retrieve a mapping from a compound mapping.
    - Call :cpp:func:`CmpMap::getSeries` to find out if a compound mapping is in series.
    - Call ``CmpFrame.operator[]`` to retrieve a :cpp:class:`Frame` from a :cpp:class:`CmpFrame`.

- Exceptions are raised on errors, leaving AST in a normal (non-error) state:

  - Where practical, the wrapper checks arguments and throws ``std::invalid_argument`` before calling AST code.
  - After calling AST code, the wrapper checks AST's error state, and if it's invalid, the wrapper resets the AST status code and throws ``std::runtime_error``.

- The AST functions ``set``, ``set<X>``, and ``get<X>`` are hidden; instead, each class has explicit accessors for its attributes, such as :cpp:func:`Object::getID`.
  :cpp:class:`Mappings <Mapping>` are mostly immutable, so they have getters, but no setters beyond a few generic setters from :cpp:class:`Object`.
  :cpp:class:`SlaMap` and :cpp:class:`TimeMap` both violate immutability by having ``add`` methods; if this is a problem, the ``add`` methods could be replaced with constructor arguments.
  :cpp:class:`Frames <Frame>` are mutable, so all frame-specific attributes have setters as well as getters.
- :cpp:class:`Channels <Channel>` are constructed with a :cpp:class:`Stream`; subclasses are available for files and strings, and it's easy (in C++, but not Python) to construct a :cpp:class:`Stream` to use standard input and output.
- astshim manages memory with C++ smart pointers.
  Thus the following AST functions aren't wrapped: ``astAnnul``, ``astBegin``, ``astClone``, ``astDelete``, ``astEnd``, and ``astExport``.
- Methods that output floating point data have ``AST__BAD`` replaced with ``nan``.

.. _astshim-smaller-differences:

Smaller differences
-------------------

This isn't a complete list:

- Methods such as :cpp:func:`Object::set` and the attributes argument of constructors don't support printf formatting and extra arguments (and this may cause warnings with some compilers).
- :cpp:func:`Object::show` prints its output to a provided output stream or returns a string, rather than printing to stdout.
- Get the class name with :cpp:func:`Object::getClassName` instead of ``getClass()``, because the latter sounds like a class, not a string, and Python doesn't allow ``class`` as a property name.
- :cpp:func:`FrameSet::addAxes` and :cpp:func:`FrameSet::addFrame` implement AST's ``astAddFrame(AST__ALLFRAMES, map, frame)`` function, because the AST function does two very different things.
- :cpp:class:`FitsChan` doesn't offer methods for getting or setting complex integers (``astGetFitsCI`` and ``astSetFitsCI``), because that data type isn't supported by standard C++.
- :cpp:class:`KeyMap` has several differences:

  - Methods ``get<X>`` and ``put<X>`` work with both scalars and vectors (implementing ``astMapGet0<X>``, ``astMapGet1<X>``, ``astMapPut0<X>`` and ``astMapPut1<X>``).
  - Methods ``append`` and ``replace`` are used to alter values in existing entries (implementing ``astMapPutElem<X>``).

- :cpp:class:`PolyMap` has two separate constructors, one that takes forward and inverse coefficients, and one that takes only forward coefficients.
  Neither provides an iterative inverse by default.

.. _astshim-ast-versions:

Supported AST versions
======================

astshim works with Starlink AST 9.3.x and 9.5.0 or later.
**AST 9.4.x doesn't pass the package's tests.**
This is because there is an edge case in one of the tests that causes a FITS solution to fail.
This problem is fixed in 9.5.0.
Where appropriate, the tests do change their behavior based on the AST version, since the role of this library is to assert that the result agrees with the C library, even if that result depended on a bug.

.. _astshim-thread-safety:

Thread safety
=============

astshim requires a build of AST that does **not** have POSIX thread support, which is how the ``starlink-ast`` conda-forge package is built (its recipe passes ``--without-pthreads`` to AST's ``configure``).
Against an AST built with thread support, astshim is unsafe to use from more than one Python thread, and the failure is a process-level crash rather than an exception.

In a thread-safe AST, every object is locked to the thread that created it, and moving one to another thread requires the creating thread to unlock it and the receiving thread to lock it.
:cpp:func:`Object::lock` and :cpp:func:`Object::unlock` wrap those calls, but nothing inside astshim uses them, so any object that is created on one thread and used on another is rejected by AST.

This is easy to hit without writing threaded code.
Pickling an :cpp:class:`Object` serializes it to text and rebuilds it with :cpp:func:`Channel::read`, so the object that arrives is a genuinely separate AST object rather than a shared pointer, but it is created by whichever thread performs the unpickling.
`multiprocessing.pool.Pool` unpickles results on its internal result-handler thread while the main thread consumes them, so ``pool.map`` returning astshim objects is enough to trigger it.
Against a thread-safe AST, that reports "Invalid Object pointer ... owned by another thread" and then terminates the process, because the error escapes from a destructor.

What makes the current arrangement safe is CPython's global interpreter lock.
The pybind11 bindings never release it, so two threads are never inside AST at the same time, and no astshim method leaves an AST operation open across calls: AST's global error status is checked, and the static buffers that functions such as ``astGetC`` return are copied into a ``std::string``, before each wrapper function returns.
AST's remaining global state is therefore only ever read and written while one thread holds the GIL.

Two changes would remove that protection and require a real locking discipline: running under a free-threaded CPython build (:pep:`703`), or releasing the GIL around AST calls in the bindings.

.. _astshim-missing:

Missing functionality
=====================

Many portions of AST haven't been wrapped yet.
Here are some highlights:

- Rebinning and resampling (``astRebin<X>``, ``astRebinSeq<X>``, and ``astResample<X>``).
- .. _astshim-DSBSpecFrame:

  ``astDSBSpecFrame``.
- .. _astshim-FluxFrame:

  ``astFluxFrame``.
- .. _astshim-Region:

  ``astRegion``, ``astRemoveRegions``, and other region support.
- .. _astshim-Plot:

  ``astPlot`` and other plotting support.
- .. _astshim-SpecFluxFrame:

  ``astSpecFluxFrame``.
- .. _astshim-StcsChan:

  ``astStcsChan``.
- .. _astshim-Table:

  ``astTable`` and other table support.
- .. _astshim-astIsA:

  ``astIsA<Class>``.
  These are probably not needed (one can always use RTTI or call :cpp:func:`Object::getClassName`), but if they are, then it probably makes sense to wrap them as ``isInstance(Object const & obj)`` static methods on all classes.
- .. _astshim-astTune:

  ``astTune`` and ``astTuneC``.

The Python interface could present a more dict-like view of :cpp:class:`KeyMap` and :cpp:class:`FitsChan`, as pyast does.

.. _astshim-examples:

Examples
========

See the unit tests in the ``tests`` directory, and the examples in the ``examples`` directory, of the `astshim <https://github.com/lsst/astshim>`_ package.

.. _astshim-attributes:

Attributes
==========

AST objects have attributes, which astshim exposes as getters (and, for mutable objects such as :cpp:class:`Frames <Frame>`, setters) of its classes.
These pages describe the attributes of each class:

.. toctree::
   :maxdepth: 1

   attributes/object
   attributes/mapping
   attributes/frame
   attributes/frame-set
   attributes/sky-frame
   attributes/spec-frame
   attributes/time-frame
   attributes/channel
   attributes/fits-chan
   attributes/xml-chan
   attributes/lut-map
   attributes/math-map
   attributes/poly-map
   attributes/sph-map
   attributes/wcs-map

.. _astshim-contributing:

Contributing
============

astshim is developed at https://github.com/lsst/astshim.
You can find Jira issues for this package under the `astshim <https://rubinobs.atlassian.net/issues/?jql=project%20%3D%20DM%20AND%20component%20%3D%20astshim>`_ component.
