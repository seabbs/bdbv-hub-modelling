"""Values computed from files, one kept a file."""

from flowlib.dashboard import stamped


def test_a_value_is_computed_once_a_stamp():
    cache, calls = {}, []

    def compute():
        calls.append(1)
        return len(calls)

    assert stamped.get(cache, "f", (1, 2), compute) == 1
    assert stamped.get(cache, "f", (1, 2), compute) == 1
    assert calls == [1]


def test_a_new_stamp_replaces_the_value_kept():
    cache = {}
    for i in range(5):
        assert stamped.get(cache, "f", (i,), lambda i=i: i) == i
    assert cache == {"f": ((4,), 4)}
