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
    ctypedef struct PyFrameObject
    ctypedef void freefunc(void *)

    int PyUnstable_Code_GetExtra(PyObject *code, Py_ssize_t index, void **extra)
    int PyUnstable_Code_SetExtra(PyObject *code, Py_ssize_t index, void *extra)

    PyFrameObject *PyThreadState_GetFrame(PyThreadState *tstate)
    PyFrameObject *PyFrame_GetBack(PyFrameObject *frame)

    PyInterpreterState *PyInterpreterState_Get()

    ctypedef PyObject *(*_PyFrameEvalFunction)(PyThreadState *tstate, _PyInterpreterFrame *frame, int exc)
    void _PyInterpreterState_SetEvalFrameFunc(PyInterpreterState *interp, _PyFrameEvalFunction eval_frame)
    PyObject *PyUnstable_InterpreterFrame_GetCode(_PyInterpreterFrame *frame)

    PyObject *_PyEval_EvalFrameDefault(PyThreadState *tstate, _PyInterpreterFrame *frame, int exc)
    Py_ssize_t PyUnstable_Eval_RequestCodeExtraIndex(freefunc)

cdef extern from *:
    """
    #define Py_BUILD_CORE
    #if PY_MINOR_VERSION >= 14
    /* Python 3.14 stores localsplus entries as tagged stack references. */
    #include "internal/pycore_interpframe_structs.h"
    #include "internal/pycore_stackref.h"
    #define SKEAN_STACKREF_AS_PYOBJECT_BORROW(ref) PyStackRef_AsPyObjectBorrow(ref)
    #else
    #include "internal/pycore_frame.h"
    #define SKEAN_STACKREF_AS_PYOBJECT_BORROW(ref) (ref)
    #endif
    #undef Py_BUILD_CORE
    static PyObject *skean_frame_local(void *frame, Py_ssize_t index) {
        _PyInterpreterFrame *interpreter_frame = frame;
        return Py_NewRef(SKEAN_STACKREF_AS_PYOBJECT_BORROW(interpreter_frame->localsplus[index]));
    }
    #undef SKEAN_STACKREF_AS_PYOBJECT_BORROW
    """
    PyObject *skean_frame_local(void *frame, Py_ssize_t index)
