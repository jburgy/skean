#cython: language_level=3

from functools import _CacheInfo, _lru_cache_wrapper

import cython
from cpython.function cimport PyFunction_GetCode
from cpython.object cimport PyObject_CallObject, PyObject_GetAttrString, PyObject_SetAttrString
from cpython.pystate cimport PyInterpreterState, PyThreadState
from cpython.pythread cimport PyThread_tss_alloc, PyThread_tss_create, PyThread_tss_get, PyThread_tss_is_created, PyThread_tss_set
from cpython.exc cimport PyErr_SetObject
from cpython.ref cimport Py_INCREF, Py_XDECREF, Py_XINCREF
from cpython.tuple cimport PyTuple_New, PyTuple_SET_ITEM

cdef Py_tss_t *g_extra_slot = NULL


cdef void _release_extra(void *extra) noexcept:
    # CPython also calls this with NULL for code objects without a wrapper
    Py_XDECREF(<PyObject *>extra)


cdef Py_ssize_t _ensure_extra_index() except -1:
    global g_extra_slot
    if g_extra_slot is NULL:
        g_extra_slot = PyThread_tss_alloc()
    if not PyThread_tss_is_created(g_extra_slot):
        if PyThread_tss_create(g_extra_slot):
            return -1
    cdef Py_ssize_t index = <Py_ssize_t>PyThread_tss_get(g_extra_slot)
    if index == 0:
        index = PyUnstable_Eval_RequestCodeExtraIndex(_release_extra)
        if index < 0:
            return index
        if PyThread_tss_set(g_extra_slot, <void *>((index << 1) | 0x01)):
            return -1
    else:
        index >>= 1

    return index


@cython.final
cdef class Node:
    cdef public object value
    cdef public bint valid
    cdef public set callers

    def __cinit__(self):
        self.value = None
        self.valid = False
        self.callers = set()

    cpdef void invalidate(self):
        self.valid = False
        for caller in self.callers:
            caller.invalidate()


def _trampoline(*args):
    return Node()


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
    cdef Py_ssize_t index = _ensure_extra_index()
    cdef PyObject *extra

    PyUnstable_Code_GetExtra(code, index, <void **>&extra)
    if extra is not NULL:
        return <object>extra

    cdef object wrapper = None
    if create:
        wrapper = _lru_cache_wrapper(_trampoline, 128, True, _CacheInfo)
        PyUnstable_Code_SetExtra(code, index, <PyObject *>wrapper)
        Py_INCREF(wrapper)  # the extra slot owns a reference, released by _release_extra

    return wrapper


cdef object _frame_caller(PyFrameObject *frame):
    """Find the nearest `f_trace` node starting at (and borrowing) `frame`"""
    cdef PyFrameObject *cur = frame
    cdef PyFrameObject *back
    cdef object f_trace

    Py_XINCREF(<PyObject *>cur)
    try:
        while cur:
            f_trace = PyObject_GetAttrString(<object><PyObject *>cur, "f_trace")
            if f_trace is not None:
                return f_trace
            back = PyFrame_GetBack(cur)  # new reference
            Py_XDECREF(<PyObject *>cur)
            cur = back
    finally:
        Py_XDECREF(<PyObject *>cur)
    return None


cdef tuple _frame_args(PyObject *code, _PyInterpreterFrame *_frame):
    cdef PyCodeObject *code_obj = <PyCodeObject *>code
    cdef Py_ssize_t argc = <Py_ssize_t>(code_obj.co_argcount + code_obj.co_kwonlyargcount)
    cdef tuple args = PyTuple_New(argc)

    for i in range(argc):
        PyTuple_SET_ITEM(args, i, <object>skean_frame_local(_frame, i))
    return args


cdef PyObject *_PyEval_EvalFrameCache(PyThreadState *tstate, _PyInterpreterFrame *_frame, int throwflag) noexcept:
    # Whatever happens, _frame must be consumed exactly once (by the default
    # evaluator or skean_frame_discard) and a returned value is a new reference.
    cdef PyObject *code_obj = PyUnstable_InterpreterFrame_GetCode(_frame)  # new reference
    cdef PyFrameObject *frame = NULL
    cdef PyObject *value = NULL
    cdef bint consumed = False
    cdef object wrapper, caller
    cdef tuple args
    cdef Node node
    try:
        wrapper = _code_wrapper(code_obj, 0)
        if wrapper is None:
            consumed = True
            return _PyEval_EvalFrameDefault(tstate, _frame, throwflag)

        frame = PyThreadState_GetFrame(tstate)  # new reference
        caller = _frame_caller(frame)
        args = _frame_args(code_obj, _frame)
        node = PyObject_CallObject(wrapper, args)  # TODO: _PyObject_Call(tstate, ...)

        if node.valid:
            if caller is not None:
                node.callers.add(<Node?>caller)
            if skean_frame_discard(tstate, _frame) == 0:  # skips the default evaluator
                consumed = True
                value = <PyObject *>node.value
                Py_INCREF(node.value)  # callers own the result of a frame evaluation
                return value
            # the frame cannot be discarded safely: evaluate it as on a miss
            node.valid = False
        if frame is not NULL:
            PyObject_SetAttrString(<object><PyObject *>frame, "f_trace", node)
        consumed = True
        value = _PyEval_EvalFrameDefault(tstate, _frame, throwflag)
        if value is NULL:
            return NULL
        node.valid = True
        node.value = <object>value
        if caller is not None:
            node.callers.add(<Node?>caller)
        return value
    except BaseException as e:
        if not consumed:
            skean_frame_discard(tstate, _frame)
        Py_XDECREF(value)
        PyErr_SetObject(type(e), e)
        return NULL
    finally:
        Py_XDECREF(<PyObject *>frame)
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
        return PyObject_CallObject(self.wrapper, args if isinstance(args, tuple) else (args,))


@cython.final
cdef class tracing:
    cdef PyInterpreterState *interp

    def __init__(self):
        self.interp = PyInterpreterState_Get()

    def __enter__(self):
        _PyInterpreterState_SetEvalFrameFunc(self.interp, _PyEval_EvalFrameCache)
        return self

    def __exit__(self, type, value, traceback):
        _PyInterpreterState_SetEvalFrameFunc(self.interp, _PyEval_EvalFrameDefault)
