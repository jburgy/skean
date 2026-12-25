#cython: language_level=3
#cython: freethreading_compatible=True

from functools import _CacheInfo, _lru_cache_wrapper
import sys
import sysconfig
from threading import Lock, RLock, local

import cython
from cpython.function cimport PyFunction_GetCode
from cpython.object cimport PyObject_CallObject
from cpython.pystate cimport PyInterpreterState, PyThreadState
from cpython.exc cimport PyErr_SetObject
from cpython.ref cimport Py_INCREF, Py_XDECREF
from cpython.tuple cimport PyTuple_New, PyTuple_SET_ITEM

if sysconfig.get_config_var("Py_GIL_DISABLED") and sys.version_info < (3, 14):
    # PyUnstable_Code_GetExtra/SetExtra are only thread-safe from 3.14
    raise ImportError("skean requires Python 3.14+ on free-threaded builds")

_local = local()
_create_lock = Lock()
# Serializes cache lookups: functools' lru_cache may hand two threads racing on
# the same key different nodes.  Reentrant because hashing arguments can call
# sheathed functions.
_lookup_lock = RLock()
_tracing_lock = Lock()
cdef Py_ssize_t g_tracing = 0
cdef object _MISS = object()


cdef void _release_extra(void *extra) noexcept:
    # CPython also calls this with NULL for code objects without a wrapper
    Py_XDECREF(<PyObject *>extra)


# Indices are global to the interpreter, so one request at import time (which
# is serialized by the import lock) suffices.
cdef Py_ssize_t g_extra_index = PyUnstable_Eval_RequestCodeExtraIndex(_release_extra)
if g_extra_index < 0:
    raise SystemError("unable to request a code extra index")


@cython.final
cdef class Node:
    cdef public object value
    cdef public bint valid
    cdef public set callers
    cdef Py_ssize_t version  # bumped by invalidate() so stale evaluations are dropped

    def __cinit__(self, *args):  # args: the cache calls Node(*call_args) on a miss
        self.value = None
        self.valid = False
        self.callers = set()
        self.version = 0

    cpdef void invalidate(self):
        cdef list callers
        with cython.critical_section(self):
            self.valid = False
            self.version += 1
            callers = list(self.callers)
        for caller in callers:
            caller.invalidate()

    cdef object _cached(self, Py_ssize_t *version):
        """The cached value or _MISS, along with the version it belongs to"""
        cdef object result
        with cython.critical_section(self):
            version[0] = self.version
            result = self.value if self.valid else _MISS
        return result

    cdef void _store(self, object value, Py_ssize_t version):
        """Cache `value` unless the node was invalidated since `version`"""
        with cython.critical_section(self):
            if self.version == version:
                self.value = value
                self.valid = True


cdef object _lookup(object wrapper, tuple args):
    with _lookup_lock:
        return PyObject_CallObject(wrapper, args)


cdef object _code_wrapper(PyObject *code, bint create):
    """Create or retrieve LRU cache attached to code object

    PEP 523 adds a new `extra` field to code objects.  `skean` leverages that
    field to store a `functools._lru_cache_wrapper` to hold on to nodes which
    wrap function return values.

    Understanding how `skean` uses the wrapper differently from `functools` is
    important.  `functools` wraps the function directly.  This does not let us
    distinguish between wrapped and unwrapped results since only the wrapped
    function can be called.

    `skean` returns the _original_ function.  Calling it outside a `tracing`
    block bypasses the LRU cache.  In a `tracing` context, the default frame
    evaluation has been replaced by a custom function which calls this function
    with `create` set to `False`.
    """
    cdef PyObject *extra
    PyUnstable_Code_GetExtra(code, g_extra_index, <void **>&extra)
    if extra is not NULL:
        return <object>extra
    if not create:
        return None

    # Serialize creation so that an existing wrapper is never replaced (and
    # freed) while another thread may be borrowing it.
    cdef object wrapper
    with _create_lock:
        PyUnstable_Code_GetExtra(code, g_extra_index, <void **>&extra)
        if extra is not NULL:
            return <object>extra
        wrapper = _lru_cache_wrapper(Node, 128, True, _CacheInfo)
        PyUnstable_Code_SetExtra(code, g_extra_index, <PyObject *>wrapper)
        Py_INCREF(wrapper)  # the extra slot owns a reference, released by _release_extra
        return wrapper


cdef list _active_nodes():
    """Nodes of the sheathed calls being evaluated on this thread, innermost last"""
    try:
        return _local.nodes
    except AttributeError:
        _local.nodes = []
        return _local.nodes


cdef tuple _frame_args(PyObject *code, _PyInterpreterFrame *_frame):
    cdef PyCodeObject *code_obj = <PyCodeObject *>code
    cdef Py_ssize_t argc = <Py_ssize_t>(code_obj.co_argcount + code_obj.co_kwonlyargcount)
    cdef tuple args = PyTuple_New(argc)

    for i in range(argc):
        PyTuple_SET_ITEM(args, i, <object>skean_frame_local(_frame, i))
    return args


cdef PyObject *_PyEval_EvalFrameCache(PyThreadState *tstate, _PyInterpreterFrame *_frame, int throwflag) noexcept:
    # _frame must be consumed exactly once, either by the default evaluator or
    # by skean_frame_discard, and the result is a new reference.  Everything
    # which can raise happens before that, so the handler can always discard.
    cdef PyObject *code_obj = PyUnstable_InterpreterFrame_GetCode(_frame)  # new reference
    cdef PyObject *value
    cdef list active
    cdef object wrapper, cached
    cdef tuple args
    cdef Node node
    cdef Py_ssize_t version
    try:
        # the hook is interpreter-wide, so only threads inside a tracing block use the cache
        if not _local.__dict__.get("depth"):
            return _PyEval_EvalFrameDefault(tstate, _frame, throwflag)
        wrapper = _code_wrapper(code_obj, 0)
        if wrapper is None:
            return _PyEval_EvalFrameDefault(tstate, _frame, throwflag)

        args = _frame_args(code_obj, _frame)
        node = _lookup(wrapper, args)
        active = _active_nodes()
        if active:
            node.callers.add(active[-1])
        cached = node._cached(&version)
        if cached is not _MISS and skean_frame_discard(tstate, _frame) == 0:
            value = <PyObject *>cached
            Py_INCREF(cached)  # callers own the result of a frame evaluation
            return value

        # a miss, or a hit whose frame cannot be discarded safely
        active.append(node)
        value = _PyEval_EvalFrameDefault(tstate, _frame, throwflag)
        del active[-1]  # not .pop(): the evaluation may have left an exception set
        if value is not NULL:
            node._store(<object>value, version)
        return value
    except BaseException as e:
        skean_frame_discard(tstate, _frame)
        PyErr_SetObject(type(e), e)
        return NULL
    finally:
        Py_XDECREF(code_obj)


@cython.final
cdef class sheath:
    cdef object func
    cdef object wrapper

    def __cinit__(self, func):
        self.func = func
        self.wrapper = _code_wrapper(PyFunction_GetCode(func), 1)

    def __call__(self, *args):
        return self.func(*args)

    def __getitem__(self, args):
        return _lookup(self.wrapper, args if isinstance(args, tuple) else (args,))


@cython.final
cdef class tracing:
    """Evaluate sheathed functions through the cache while any block is active

    The evaluation hook is interpreter-wide and stays installed until the
    outermost block (in any thread) exits, but only threads which entered a
    block themselves evaluate through the cache.
    """
    cdef PyInterpreterState *interp

    def __init__(self):
        self.interp = PyInterpreterState_Get()

    def __enter__(self):
        global g_tracing
        _local.depth = _local.__dict__.get("depth", 0) + 1
        with _tracing_lock:
            g_tracing += 1
            if g_tracing == 1:
                _PyInterpreterState_SetEvalFrameFunc(self.interp, _PyEval_EvalFrameCache)
        return self

    def __exit__(self, type, value, traceback):
        global g_tracing
        _local.depth -= 1
        with _tracing_lock:
            g_tracing -= 1
            if g_tracing == 0:
                _PyInterpreterState_SetEvalFrameFunc(self.interp, _PyEval_EvalFrameDefault)
