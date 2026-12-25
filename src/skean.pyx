#cython: language_level=3
#cython: freethreading_compatible=True

from functools import _CacheInfo, _lru_cache_wrapper
from inspect import isasyncgenfunction, iscoroutinefunction, isgeneratorfunction
import sys
import sysconfig
from threading import RLock, local
from weakref import ref

import cython
from cpython.function cimport PyFunction_Check, PyFunction_GetCode
from cpython.object cimport PyObject_CallObject
from cpython.pystate cimport PyInterpreterState, PyThreadState
from cpython.exc cimport PyErr_SetObject
from cpython.ref cimport Py_INCREF, Py_XDECREF
from cpython.tuple cimport PyTuple_New, PyTuple_SET_ITEM

if sysconfig.get_config_var("Py_GIL_DISABLED") and sys.version_info < (3, 14):
    # PyUnstable_Code_GetExtra/SetExtra are only thread-safe from 3.14
    raise ImportError("skean requires Python 3.14+ on free-threaded builds")

class _ThreadState(local):
    def __init__(self):
        self.nodes = []  # sheathed calls being evaluated by this thread, innermost last


_local = _ThreadState()
# Serializes the first lookup of a node (functools' lru_cache may hand two
# threads racing on the same key different nodes), wrapper creation and the
# tracing hook count.  Reentrant because hashing arguments can call sheathed
# functions.
_lock = RLock()
cdef Py_ssize_t g_tracing = 0  # tracing blocks entered by all threads
# the evaluator which was installed before ours (another tool's hook, or the default)
cdef _PyFrameEvalFunction g_previous = _PyEval_EvalFrameDefault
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
    cdef object __weakref__
    cdef set _callers  # weak references, because callers may be evicted from their cache
    cdef Py_ssize_t prune_at  # size of _callers which triggers dropping dead references
    cdef Py_ssize_t version  # bumped by invalidate() so stale evaluations are dropped
    cdef bint canonical  # set once _lookup has confirmed that the cache holds this node

    def __cinit__(self, *args):  # args: the cache calls Node(*call_args) on a miss
        self.value = None
        self.valid = False
        self._callers = None  # most nodes are leaves of the call graph
        self.prune_at = 64
        self.version = 0
        self.canonical = False

    cdef list _live_callers(self):
        cdef list callers = []
        with cython.critical_section(self):
            if self._callers is not None:
                for caller_ref in self._callers:
                    caller = caller_ref()
                    if caller is not None:
                        callers.append(caller)
        return callers

    @property
    def callers(self):
        return set(self._live_callers())

    cdef void _add_caller(self, Node caller):
        caller_ref = ref(caller)
        callers = self._callers
        if callers is not None and caller_ref in callers:  # the common case: no lock
            return
        with cython.critical_section(self):
            if self._callers is None:
                self._callers = set()
            self._callers.add(caller_ref)
            if len(self._callers) > self.prune_at:
                self._callers = {r for r in self._callers if r() is not None}
                self.prune_at = max(64, 2 * len(self._callers))

    cpdef void invalidate(self):
        with cython.critical_section(self):
            self.valid = False
            self.version += 1
        for caller in self._live_callers():
            caller.invalidate()

    cdef tuple _cached(self):
        """The cached value or _MISS, along with the version it belongs to"""
        with cython.critical_section(self):
            return (self.value if self.valid else _MISS, self.version)

    cdef void _store(self, object value, Py_ssize_t version):
        """Cache `value` unless the node was invalidated since `version`"""
        with cython.critical_section(self):
            if self.version == version:
                self.value = value
                self.valid = True


cdef Node _lookup(object wrapper, tuple args):
    cdef Node node = PyObject_CallObject(wrapper, args)
    if node.canonical:
        return node
    # Threads racing on a missing key each get the node they created, and the
    # cache keeps only one of them.  Asking again under the lock returns the
    # one it kept, so a hit never needs the lock.
    with _lock:
        node = PyObject_CallObject(wrapper, args)
        node.canonical = True
    return node


cdef object _code_wrapper(PyObject *code, bint create, object maxsize=128):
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
    with _lock:
        PyUnstable_Code_GetExtra(code, g_extra_index, <void **>&extra)
        if extra is not NULL:
            return <object>extra
        wrapper = _lru_cache_wrapper(Node, maxsize, True, _CacheInfo)
        PyUnstable_Code_SetExtra(code, g_extra_index, <PyObject *>wrapper)
        Py_INCREF(wrapper)  # the extra slot owns a reference, released by _release_extra
        return wrapper


cdef tuple _key(tuple args, object func):
    """Arguments plus captured variable values, which distinguish closures sharing a code object

    Like arguments they must be hashable, otherwise the cache lookup raises.
    """
    closure = func.__closure__
    if closure is None:
        return args

    cdef Py_ssize_t n = len(args)
    cdef tuple key = PyTuple_New(n + len(closure))
    for i in range(n):
        item = args[i]
        Py_INCREF(item)  # PyTuple_SET_ITEM steals a reference
        PyTuple_SET_ITEM(key, i, item)
    for i, cell in enumerate(closure, n):
        # an empty cell (variable not bound yet) has no cell_contents
        item = getattr(cell, "cell_contents", _MISS)
        Py_INCREF(item)
        PyTuple_SET_ITEM(key, i, item)
    return key


cdef tuple _frame_args(object func, _PyInterpreterFrame *_frame):
    cdef PyCodeObject *code = <PyCodeObject *>PyFunction_GetCode(func)
    cdef Py_ssize_t argc = <Py_ssize_t>(code.co_argcount + code.co_kwonlyargcount)
    cdef tuple args = PyTuple_New(argc)

    for i in range(argc):
        PyTuple_SET_ITEM(args, i, <object>skean_frame_local(_frame, i))
    # the frame's own free variable slots are only filled once evaluation starts
    return _key(args, func)


cdef PyObject *_PyEval_EvalFrameCache(PyThreadState *tstate, _PyInterpreterFrame *_frame, int throwflag) noexcept:
    # _frame must be consumed exactly once, either by the default evaluator or
    # by skean_frame_discard, and the result is a new reference.  Everything
    # which can raise happens before that, so the handler can always discard.
    cdef PyObject *value
    cdef list active
    cdef object func, wrapper, cached, version
    cdef Node node
    try:
        # the hook is interpreter-wide, so only threads inside a tracing block use the cache
        wrapper = None
        if skean_depth():
            func = <object>skean_frame_function(_frame)
            if not PyFunction_Check(func):
                raise TypeError(f"cannot cache a frame of {func!r}, which is not a function")
            wrapper = _code_wrapper(PyFunction_GetCode(func), 0)
        if wrapper is None:
            return g_previous(tstate, _frame, throwflag)

        node = _lookup(wrapper, _frame_args(func, _frame))
        active = _local.nodes
        if active:
            node._add_caller(active[-1])
        cached, version = node._cached()
        if cached is not _MISS and skean_frame_discard(tstate, _frame) == 0:
            value = <PyObject *>cached
            Py_INCREF(cached)  # callers own the result of a frame evaluation
            return value

        # a miss, or a hit whose frame cannot be discarded safely
        active.append(node)
        value = g_previous(tstate, _frame, throwflag)
        del active[-1]  # not .pop(): the evaluation may have left an exception set
        if value is not NULL:
            node._store(<object>value, version)
        return value
    except BaseException as e:
        # if the discard fails the frame leaks, but there is nothing better to do
        skean_frame_discard(tstate, _frame)
        PyErr_SetObject(type(e), e)
        return NULL


@cython.final
cdef class sheath:
    cdef object func
    cdef object wrapper

    def __cinit__(self, func, maxsize=128):
        # nested calls must complete in order, which suspended frames do not
        if isgeneratorfunction(func) or iscoroutinefunction(func) or isasyncgenfunction(func):
            raise TypeError(f"cannot sheath {func!r}: generators and coroutines are not supported")
        self.func = func
        self.wrapper = _code_wrapper(PyFunction_GetCode(func), 1, maxsize)
        # the cache belongs to the code object, which several sheaths may share
        if self.wrapper.cache_info().maxsize != maxsize:
            raise ValueError(f"{func!r} is already sheathed with a different maxsize")

    def __call__(self, *args):
        return self.func(*args)

    def __getitem__(self, args):
        return _lookup(self.wrapper, _key(args if isinstance(args, tuple) else (args,), self.func))


@cython.final
cdef class tracing:
    """Evaluate sheathed functions through the cache while any block is active

    The evaluation hook is interpreter-wide and stays installed until the
    outermost block (in any thread) exits, but only threads which entered a
    block themselves evaluate through the cache.  It chains to any hook which
    was installed before it.
    """
    cdef PyInterpreterState *interp

    def __init__(self):
        self.interp = PyInterpreterState_Get()

    def __enter__(self):
        global g_tracing, g_previous
        with _lock:
            skean_depth_add(1)
            g_tracing += 1
            if g_tracing == 1:
                # NULL stands for the default evaluator on some versions
                g_previous = _PyInterpreterState_GetEvalFrameFunc(self.interp) or _PyEval_EvalFrameDefault
                _PyInterpreterState_SetEvalFrameFunc(self.interp, _PyEval_EvalFrameCache)
        return self

    def __exit__(self, type, value, traceback):
        global g_tracing
        with _lock:
            skean_depth_add(-1)
            g_tracing -= 1
            # if another tool installed its hook on top of ours, leave it in place
            if g_tracing == 0 and _PyInterpreterState_GetEvalFrameFunc(self.interp) == _PyEval_EvalFrameCache:
                _PyInterpreterState_SetEvalFrameFunc(self.interp, g_previous)
