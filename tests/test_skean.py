"""Tests for `skean` package."""
import gc
import math
import os
import subprocess
import sys
import sysconfig
import threading
from typing import cast

import pytest

from skean import sheath, tracing


@pytest.fixture
def cached_factorial() -> sheath:
    """Sample pytest fixture.

    See more at: http://doc.pytest.org/en/latest/fixture.html
    """

    @sheath
    def factorial(n: int) -> int:
        return n * factorial(n - 1) if n else 1

    with tracing():
        factorial(10)

    return factorial


def test_callers(cached_factorial):
    """Sample pytest test function with the pytest fixture as an argument."""
    root = cached_factorial[0]

    n, factorial = 0, 1

    stack = [root]
    while stack:
        node = stack.pop()
        assert node.valid and node.value == factorial
        n += 1
        factorial *= n
        stack.extend(node.callers)


def test_invalidate(cached_factorial):
    root = cached_factorial[0]
    root.invalidate()
    stack = [root]
    while stack:
        node = stack.pop()
        assert not node.valid
        stack.extend(node.callers)


def test_cache_keys_include_second_argument():
    @sheath
    def choose(n: int, k: int) -> int:
        return math.comb(n, k)

    with tracing():
        choose(6, 2)
        choose(6, 3)

    cached_choose = cast(sheath, choose)
    choose_2 = cached_choose[(6, 2)]
    choose_3 = cached_choose[(6, 3)]
    assert choose_2 is not choose_3
    assert choose_2.valid and choose_2.value == 15
    assert choose_3.valid and choose_3.value == 20


def test_sheath_rejects_builtins():
    with pytest.raises(SystemError):
        sheath(abs)


def test_cache_hits_return_owned_references():
    @sheath
    def box(n: int) -> list[int]:
        return [n]

    with tracing():
        box(1)

    value = cast(sheath, box)[1].value
    before = sys.getrefcount(value)
    with tracing():
        box(1)
    assert sys.getrefcount(value) == before


def test_exceptions_propagate_and_are_not_cached():
    failing = True

    @sheath
    def flaky(n: int) -> int:
        if failing:
            raise ValueError(n)
        return n

    with tracing(), pytest.raises(ValueError):
        flaky(1)
    assert not cast(sheath, flaky)[1].valid

    failing = False
    with tracing():
        assert flaky(1) == 1
    assert cast(sheath, flaky)[1].valid


def test_code_deallocation_releases_wrapper():
    """Freeing a sheathed function's code object must not corrupt the heap.

    The debug allocator turns a mismatched free, which otherwise only crashes
    intermittently, into a reliable abort. Hence the subprocess.
    """
    script = """
from skean import sheath

cached = sheath(eval("lambda n: n"))
del cached
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONMALLOC": "debug"},
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_cache_hits_release_argument_references():
    @sheath
    def first(x: object) -> int:
        return 1

    arg = object()
    with tracing():
        first(arg)
        before = sys.getrefcount(arg)
        for _ in range(100):
            first(arg)
    assert sys.getrefcount(arg) == before


def test_callers_are_the_calling_node():
    @sheath
    def leaf(x: int) -> int:
        return x

    @sheath
    def mid(x: int) -> int:
        return leaf(x) + leaf(x + 1)

    @sheath
    def top(x: int) -> int:
        return mid(x) + mid(x + 10)

    with tracing():
        top(0)

    cached_leaf, cached_mid = cast(sheath, leaf), cast(sheath, mid)
    nodes = {
        cached_leaf: {a: cached_leaf[a] for a in (0, 1, 10)},
        cached_mid: {a: cached_mid[a] for a in (0, 1, 10)},
    }
    top_node = cast(sheath, top)[0]
    mid_0, mid_10 = nodes[cached_mid][0], nodes[cached_mid][10]
    assert nodes[cached_leaf][0].callers == {mid_0}
    assert nodes[cached_leaf][1].callers == {mid_0}
    assert mid_0.callers == {top_node}
    assert mid_10.callers == {top_node}
    assert not top_node.callers


def _workloads():
    @sheath
    def echo(x: object) -> object:
        return x

    @sheath
    def outer(x: int) -> int:
        return cast(int, echo(x))

    @sheath
    def boom(x: int) -> int:
        raise ValueError(x)

    def hit():
        with tracing():
            for i in range(50):
                outer(i % 5)  # all but the first 5 calls are cache hits

    def miss():
        with tracing():
            for i in range(50):
                outer(i + 1000)  # LRU size is 128: constantly evicting

    def raising():
        with tracing():
            for i in range(50):
                with pytest.raises(ValueError):
                    boom(i % 5)

    def make_adder(offset: int):
        @sheath
        def add(x: int) -> int:
            return x + offset

        return add

    adder = make_adder(1000)  # not an immortal small int, so leaked references show up

    def closure():
        with tracing():
            for i in range(50):
                adder(i % 5)  # hits, with captured values in the key
                make_adder(1000 + i % 3)(i % 5)  # new closures sharing one code object
        adder[1]

    return {"hit": hit, "miss": miss, "raising": raising, "closure": closure}


@pytest.mark.parametrize("name", ["hit", "miss", "raising", "closure"])
def test_no_memory_block_leaks(name):
    """Leaked frames, code, nodes... show up as a steady growth of blocks."""
    workload = _workloads()[name]
    for _ in range(3):  # warm up caches and freelists
        workload()
    gc.collect()
    before = sys.getallocatedblocks()
    for _ in range(20):
        workload()
    gc.collect()
    # at least 1000 calls ran: a per-call leak would add >= 1000 blocks
    assert sys.getallocatedblocks() - before < 100


@pytest.mark.skipif(
    not hasattr(sys, "gettotalrefcount"), reason="requires a debug build of Python"
)
@pytest.mark.parametrize("name", ["hit", "miss", "raising", "closure"])
def test_no_reference_leaks(name):
    workload = _workloads()[name]
    for _ in range(3):
        workload()
    gc.collect()
    before = sys.gettotalrefcount()  # type: ignore[attr-defined]
    for _ in range(20):
        workload()
    gc.collect()
    assert sys.gettotalrefcount() - before < 100  # type: ignore[attr-defined]


def test_cache_is_shared_across_threads():
    @sheath
    def square(x: int) -> int:
        return x * x

    cached = cast(sheath, square)

    def run():
        with tracing():
            square(7)

    for _ in range(2):  # a per-thread cache index would miss the first sheath's wrapper
        worker = threading.Thread(target=run)
        worker.start()
        worker.join()

    assert cached[7].valid and cached[7].value == 49


class _Calls(list):
    __hash__ = object.__hash__  # closures must capture hashable values


def test_threads_outside_tracing_bypass_the_cache():
    calls = _Calls()

    @sheath
    def record(x: int) -> int:
        calls.append(x)
        return x

    entered, release = threading.Event(), threading.Event()

    def hold():
        with tracing():
            entered.set()
            release.wait()

    holder = threading.Thread(target=hold)
    holder.start()
    entered.wait()
    try:
        record(1)
        record(1)
    finally:
        release.set()
        holder.join()

    assert calls == [1, 1]
    assert not cast(sheath, record)[1].valid


def test_closures_with_different_captures_do_not_share_results():
    def make(offset: int):
        @sheath
        def add(x: int) -> int:
            return x + offset

        return add

    first, second = make(10), make(20)
    with tracing():
        assert first(1) == 11
        assert second(1) == 21
        assert first(1) == 11
    assert cast(sheath, first)[1].value == 11
    assert cast(sheath, second)[1].value == 21


def test_unhashable_captures_are_rejected():
    captured: list[int] = []

    @sheath
    def total(x: int) -> int:
        return x + len(captured)

    with tracing(), pytest.raises(TypeError, match="unhashable"):
        total(1)


def test_nested_tracing_blocks():
    @sheath
    def double(x: int) -> int:
        return 2 * x

    cached = cast(sheath, double)
    with tracing():
        with tracing():
            double(1)
        double(2)  # the inner exit must not uninstall the outer block's hook
    assert cached[1].valid and cached[2].valid
    double(3)  # outside any block: bypasses the cache
    assert not cached[3].valid


def test_concurrent_evaluation_and_invalidation():
    @sheath
    def fib(n: int) -> int:
        return n if n < 2 else fib(n - 1) + fib(n - 2)

    cached = cast(sheath, fib)
    barrier = threading.Barrier(5)
    errors = []

    def compute():
        barrier.wait()
        try:
            with tracing():
                for n in range(25, 5, -1):
                    assert fib(n) == _fib(n)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    def invalidate():
        barrier.wait()
        for _ in range(200):
            for n in (3, 8, 13):
                cached[n].invalidate()

    threads = [threading.Thread(target=compute) for _ in range(4)]
    threads.append(threading.Thread(target=invalidate))
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    # one canonical node per key, whatever the interleaving
    assert all(cached[n] is cached[n] for n in range(26))


def _fib(n: int) -> int:
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


@pytest.mark.skipif(
    not sysconfig.get_config_var("Py_GIL_DISABLED"),
    reason="requires a free-threaded build of Python",
)
def test_import_keeps_gil_disabled():
    result = subprocess.run(
        [sys.executable, "-W", "error", "-c", "import sys, skean; assert not sys._is_gil_enabled()"],
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_generators_and_coroutines_are_rejected():
    def gen():
        yield 1

    async def coro():
        return 1

    async def agen():
        yield 1

    for func in (gen, coro, agen):
        with pytest.raises(TypeError, match="not supported"):
            sheath(func)


def test_tracing_chains_to_an_existing_hook():
    testinternalcapi = pytest.importorskip("_testinternalcapi")

    @sheath
    def triple(x: int) -> int:
        return 3 * x

    def untraced() -> int:
        return 1

    recorded: list[str] = []
    testinternalcapi.set_eval_frame_record(recorded)
    try:
        with tracing():
            assert triple(2) == 6
        assert "triple" in recorded  # the existing hook still ran under tracing
        del recorded[:]
        untraced()
        assert "untraced" in recorded  # and was restored afterwards
    finally:
        testinternalcapi.set_eval_frame_default()


def test_evicted_callers_are_not_kept_alive():
    @sheath
    def leaf(x: int) -> int:
        return x

    def caller(i: int) -> int:
        return leaf(0) + i

    bounded = sheath(caller, maxsize=2)
    with tracing():
        for i in range(500):
            bounded(i)
    gc.collect()
    assert len(cast(sheath, leaf)[0].callers) <= 2


def test_maxsize_must_agree_for_a_shared_code_object():
    def func(x: int) -> int:
        return x

    sheath(func, maxsize=4)
    with pytest.raises(ValueError, match="maxsize"):
        sheath(func, maxsize=8)


def test_subinterpreters_are_rejected():
    interpreters = pytest.importorskip("concurrent.interpreters")
    interp = interpreters.create()
    try:
        with pytest.raises(interpreters.ExecutionFailed, match="subinterpreters"):
            interp.exec("import skean")
    finally:
        interp.close()


_calls: list = []


def test_variadic_arguments_are_part_of_the_cache_key():
    calls = _calls
    calls.clear()

    @sheath
    def total(first, *rest):
        _calls.append(rest)
        return first + sum(rest)

    with tracing():
        assert total(1, 2) == 3
        assert total(1, 3) == 4
        assert total(1, 3) == 4
    assert calls == [(2,), (3,)]


def test_keyword_arguments_are_forwarded_and_cached():
    calls = _calls
    calls.clear()

    @sheath
    def scale(x, *, factor=1):
        _calls.append((x, factor))
        return x * factor

    assert scale(2, factor=3) == 6
    with tracing():
        assert scale(2, factor=3) == 6
        assert scale(2, factor=4) == 8
        assert scale(2, factor=3) == 6
    assert calls[1:] == [(2, 3), (2, 4)]


def test_var_keyword_functions_are_rejected():
    def f(**kwargs):
        return kwargs

    with pytest.raises(TypeError, match="kwargs"):
        sheath(f)
