"""Each job's memory from its own benchmarks (`flowlib.memory`)."""

from types import SimpleNamespace

import pytest
from flowlib import memory


def _bench(path, rss):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"s\th:m:s\tmax_rss\tmax_vms\n10.0\t0:00:10\t{rss}\t9999\n")


def test_a_job_asks_for_its_last_peak_with_a_margin(tmp_path):
    pattern = str(tmp_path / "bench" / "{model}@{key}.tsv")
    mem = memory.from_benchmark(pattern, 1024, like=("key",))
    wc = SimpleNamespace(model="zero", key="k1")
    # Never run: the rule's minimum.
    assert mem(wc, 1) == 1024
    _bench(tmp_path / "bench" / "zero@k0.tsv", 8000)
    # A new key takes the same model's peak under another key.
    assert mem(wc, 1) == memory.padded(8000)
    _bench(tmp_path / "bench" / "zero@k1.tsv", 3000)
    # Its own peak once it has one.
    assert mem(wc, 1) == memory.padded(3000)
    assert memory.padded(3000) >= 3000 * memory.MARGIN
    # Each retry after running out doubles it.
    assert mem(wc, 2) == 2 * memory.padded(3000)
    assert mem(wc, 3) == 4 * memory.padded(3000)


def test_the_minimum_stands_under_a_small_peak(tmp_path):
    pattern = str(tmp_path / "{n}.tsv")
    _bench(tmp_path / "1.tsv", 10)
    assert (
        memory.from_benchmark(pattern, 2048)(SimpleNamespace(n="1"), 1) == 2048
    )


def test_a_benchmark_without_a_peak_counts_as_none(tmp_path):
    path = tmp_path / "1.tsv"
    path.write_text("s\th:m:s\tmax_rss\n1\t0:00:01\tNA\n")
    assert memory.peak_mb(path) is None
    assert memory.peak_mb(tmp_path / "missing.tsv") is None


def test_a_rule_without_a_benchmark_doubles_at_each_attempt():
    mem = memory.per_attempt(2048)
    wc = SimpleNamespace()
    assert [mem(wc, a) for a in (1, 2, 3)] == [2048, 4096, 8192]


def test_on_a_cluster_a_rule_without_a_benchmark_takes_its_floor():
    mem = memory.per_attempt(4096, cluster="ft_check_forecast")
    floor = memory.cluster_mb("ft_check_forecast")
    assert floor >= 2 * 4096
    assert mem(SimpleNamespace(), 1) == floor
    assert mem(SimpleNamespace(), 2) == 2 * floor


def test_the_node_s_memory_caps_the_growth_but_never_the_floor(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(memory, "NODE_MB", 10_000)
    pattern = str(tmp_path / "{n}.tsv")
    mem = memory.from_benchmark(pattern, 4096)
    wc = SimpleNamespace(n="1")
    assert [mem(wc, a) for a in (1, 2, 3)] == [4096, 8192, 10_000]
    # A floor above the node's memory stands: the doctor flags it.
    assert memory.per_attempt(16_384)(wc, 2) == 16_384


def test_without_a_known_node_memory_the_growth_is_not_capped(monkeypatch):
    monkeypatch.setattr(memory, "NODE_MB", None)
    assert memory.per_attempt(4096)(SimpleNamespace(), 4) == 8 * 4096


@pytest.mark.parametrize(
    "rule", ["score_germany_shard", "score_run_germany_shard"]
)
def test_on_a_cluster_a_german_shard_starts_above_its_measured_peak(rule):
    # A German shard peaked at 10.1 GB on the LSHTM cluster (a smoke run)
    # and another ended near its 7.7 GB request.
    assert memory.cluster_mb(rule) >= 16_384


def test_a_rule_s_cluster_floor_may_hold_for_some_of_its_jobs(
    tmp_path, monkeypatch
):
    # A BDBV check shard of a baseline peaked under 1 GB, a Chronos-3
    # model's near 15 GB: only the latter takes the rule's 32 GB floor.
    monkeypatch.setattr(memory, "NODE_MB", None)
    pattern = str(tmp_path / "bench" / "{fmodel}@{key}-{shard}.tsv")
    floored = memory.cluster_floor(
        "ft_check_forecast_shard",
        lambda wc: wc.fmodel.startswith("foundation"),
    )
    mem = memory.from_benchmark(
        pattern,
        2048,
        like=(("key", "shard"), ("fmodel", "key", "shard")),
        cluster=floored,
    )
    _bench(tmp_path / "bench" / "randomwalknowcast@k0-0.tsv", 750)
    _bench(tmp_path / "bench" / "foundation_zeroshot@k0-0.tsv", 15_000)
    walk = SimpleNamespace(fmodel="randomwalknowcast", key="k1", shard="0")
    zero = SimpleNamespace(fmodel="foundation_zeroshot", key="k1", shard="0")
    assert mem(walk, 1) == 2048
    assert mem(walk, 2) == 4096
    assert mem(zero, 1) == memory.cluster_mb("ft_check_forecast_shard")
    assert mem(zero, 1) >= 32_768
    # Off a cluster there is no floor.
    off = memory.cluster_floor(None, lambda _wc: True)
    assert off(zero) is None
