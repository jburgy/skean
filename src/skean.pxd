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

    /* Release a frame without evaluating it, as _PyEval_EvalFrameDefault would
       on return. CPython's own helpers are not exported, so this reimplements
       them for the common case and reports -1 (frame left untouched) when it
       cannot, in which case the caller must evaluate the frame instead. */
    static int skean_frame_discard(PyThreadState *tstate, void *frame) {
        _PyInterpreterFrame *f = frame;
        PyObject **base = (PyObject **)f;
        /* Popping the first frame of a stack chunk must free the chunk. */
        if (f->frame_obj != NULL || base == &tstate->datastack_chunk->data[0])
            return -1;
    #if PY_MINOR_VERSION >= 14
        while (f->stackpointer > f->localsplus) {
            f->stackpointer--;
            PyStackRef_XCLOSE(*f->stackpointer);
        }
        Py_CLEAR(f->f_locals);
        PyStackRef_CLEAR(f->f_funcobj);
        PyStackRef_CLEAR(f->f_executable);
    #else
        for (int i = 0; i < f->stacktop; i++)
            Py_XDECREF(f->localsplus[i]);
        Py_XDECREF(f->f_locals);
        Py_DECREF(f->f_funcobj);
    #if PY_MINOR_VERSION >= 13
        Py_DECREF(f->f_executable);
    #else
        Py_DECREF(f->f_code);
    #endif
    #endif
        tstate->datastack_top = base;
        return 0;
    }
    """
    PyObject *skean_frame_local(void *frame, Py_ssize_t index)
    int skean_frame_discard(PyThreadState *tstate, void *frame)
