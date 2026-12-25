from cpython.pystate cimport PyInterpreterState, PyThreadState
from cpython.ref cimport PyObject

cdef extern from "Python.h":
    ctypedef struct PyCodeObject:
        int co_argcount         # arguments, except *args
        int co_posonlyargcount  # #positional only arguments
        int co_kwonlyargcount   # #keyword only arguments
        # ...
    # see https://cython.readthedocs.io/en/latest/src/tutorial/clibraries.html#id4
    cdef struct _PyInterpreterFrame
    ctypedef void freefunc(void *)

    int PyUnstable_Code_GetExtra(PyObject *code, Py_ssize_t index, void **extra) except -1
    int PyUnstable_Code_SetExtra(PyObject *code, Py_ssize_t index, void *extra) except -1

    PyInterpreterState *PyInterpreterState_Get()

    ctypedef PyObject *(*_PyFrameEvalFunction)(PyThreadState *tstate, _PyInterpreterFrame *frame, int exc)
    _PyFrameEvalFunction _PyInterpreterState_GetEvalFrameFunc(PyInterpreterState *interp)
    void _PyInterpreterState_SetEvalFrameFunc(PyInterpreterState *interp, _PyFrameEvalFunction eval_frame)

    PyObject *_PyEval_EvalFrameDefault(PyThreadState *tstate, _PyInterpreterFrame *frame, int exc)
    Py_ssize_t PyUnstable_Eval_RequestCodeExtraIndex(freefunc)

cdef extern from *:
    """
    #define Py_BUILD_CORE
    #if PY_MINOR_VERSION >= 14
    /* Python 3.14 stores frame references as tagged stack references. */
    #include "internal/pycore_interpframe_structs.h"
    #include "internal/pycore_stackref.h"
    #define SKEAN_BORROW(ref) PyStackRef_AsPyObjectBorrow(ref)
    #define SKEAN_XCLOSE(ref) PyStackRef_XCLOSE(ref)
    #define SKEAN_CLEAR(ref) PyStackRef_CLEAR(ref)
    #define SKEAN_CODE f_executable
    #define SKEAN_NLOCALS(f) ((f)->stackpointer - (f)->localsplus)
    #else
    #include "internal/pycore_frame.h"
    #define SKEAN_BORROW(ref) (ref)
    #define SKEAN_XCLOSE(ref) Py_XDECREF(ref)
    #define SKEAN_CLEAR(ref) Py_CLEAR(ref)
    #define SKEAN_NLOCALS(f) ((f)->stacktop)
    #if PY_MINOR_VERSION >= 13
    #define SKEAN_CODE f_executable
    #else
    #define SKEAN_CODE f_code
    #endif
    #endif
    #undef Py_BUILD_CORE

    static PyObject *skean_frame_local(void *frame, Py_ssize_t index) {
        _PyInterpreterFrame *f = frame;
        return Py_NewRef(SKEAN_BORROW(f->localsplus[index]));  /* for PyTuple_SET_ITEM, which steals */
    }

    #if defined(_MSC_VER)
    #define SKEAN_THREAD_LOCAL __declspec(thread)
    #else
    #define SKEAN_THREAD_LOCAL _Thread_local
    #endif
    /* tracing blocks entered by the current thread: a C variable is much
       cheaper to read than a Python thread-local on every frame evaluation */
    static SKEAN_THREAD_LOCAL Py_ssize_t skean_tracing_depth = 0;
    static Py_ssize_t skean_depth(void) { return skean_tracing_depth; }
    static void skean_depth_add(Py_ssize_t delta) { skean_tracing_depth += delta; }

    static PyObject *skean_frame_function(void *frame) {
        _PyInterpreterFrame *f = frame;
        return SKEAN_BORROW(f->f_funcobj);
    }

    /* Release a frame without evaluating it, as _PyEval_EvalFrameDefault would
       on return. CPython's own helpers are not exported, so this reimplements
       them for the common case and returns -1 (frame left untouched) when it
       cannot, in which case the caller must evaluate the frame instead. */
    static int skean_frame_discard(PyThreadState *tstate, void *frame) {
        _PyInterpreterFrame *f = frame;
        PyObject **base = (PyObject **)f;
        /* Popping the first frame of a stack chunk must free the chunk. */
        if (f->frame_obj != NULL || base == &tstate->datastack_chunk->data[0])
            return -1;
        for (Py_ssize_t i = 0; i < SKEAN_NLOCALS(f); i++)
            SKEAN_XCLOSE(f->localsplus[i]);
        Py_CLEAR(f->f_locals);
        SKEAN_CLEAR(f->f_funcobj);
        SKEAN_CLEAR(f->SKEAN_CODE);
        tstate->datastack_top = base;
        return 0;
    }
    """
    PyObject *skean_frame_local(void *frame, Py_ssize_t index)
    PyObject *skean_frame_function(void *frame)
    Py_ssize_t skean_depth()
    void skean_depth_add(Py_ssize_t delta)
    int skean_frame_discard(PyThreadState *tstate, void *frame)
