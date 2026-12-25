"""Tests for `skean` package."""
import math
import os
import subprocess
import sys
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

    nodes = {fn: {a: fn[a] for a in (0, 1, 10)} for fn in (leaf, mid)}
    top_node = cast(sheath, top)[0]
    mid_0, mid_10 = nodes[mid][0], nodes[mid][10]
    assert nodes[leaf][0].callers == {mid_0}
    assert nodes[leaf][1].callers == {mid_0}
    assert mid_0.callers == {top_node}
    assert mid_10.callers == {top_node}
    assert not top_node.callers
