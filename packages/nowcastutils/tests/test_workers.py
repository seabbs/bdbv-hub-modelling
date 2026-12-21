"""Worker processes sharing out a job's threads and cores."""

import os

import pytest

from nowcastutils import workers


@pytest.mark.parametrize(
    ("threads", "n", "each"), [(4, 4, 1), (8, 4, 2), (2, 4, 1)]
)
def test_workers_share_the_job_s_threads(threads, n, each) -> None:
    assert workers.worker_threads(threads, n) == each


@pytest.mark.parametrize(
    ("index", "n", "cores"),
    [(0, 2, [10, 11]), (1, 2, [12, 13]), (2, 2, [10, 11]), (0, 8, [10])],
)
def test_each_worker_takes_its_own_of_the_job_s_cores(index, n, cores) -> None:
    assert workers.worker_cores([10, 11, 12, 13], index, n) == cores


def _start(n_tasks, counter, n, parent) -> None:
    # Each worker is given the job's shared counter, its count and its
    # coordinator.
    assert counter.value >= 0
    assert n == min(3, n_tasks)
    assert parent == os.getppid()


def _square(x: int) -> tuple[int, str]:
    return x * x, os.environ["TORCH_THREADS"]


@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded")
def test_pooled_tasks_return_their_results_with_a_share_of_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TORCH_THREADS", "6")
    got = dict(
        workers.pooled(_square, [(i,) for i in range(5)], 3, _start, (5,))
    )
    assert got == {(i,): (i * i, "2") for i in range(5)}
    # The coordinator's own threads are as they were.
    assert os.environ["TORCH_THREADS"] == "6"


GIB = 2**30


def _holds(share, needs, budget) -> list[int]:
    """Run a pass of each of `needs` bytes at once; the card used in turn."""
    import threading
    import time

    seen: list[int] = []

    def one(need: int) -> None:
        with share.hold(need, budget):
            seen.append(share.used.value)
            time.sleep(0.02)

    threads = [threading.Thread(target=one, args=(n,)) for n in needs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return seen


def test_workers_on_one_card_never_hold_more_of_it_than_it_has() -> None:
    # Job 8216318: 8 workers of reference-tiny on one A40 (44.42 GiB),
    # each idle at 402 MiB, three in a pass at about 13 GiB each when the
    # fourth's group mask (3.54 GiB) found 0.96 GiB free.
    card, idle, peak = int(44.42 * GIB), 402 * 2**20, int(13.19 * GIB)
    n = 8
    budget = int(0.85 * card) - n * idle
    share = workers.CardShare.make(n)
    seen = _holds(share, [peak - idle] * n, budget)
    assert len(seen) == n
    # Every pass ran, never more at once than fit beside the idle workers.
    assert max(seen) + n * idle <= card
    assert max(seen) // (peak - idle) == 2
    # The workers' passes all at once, as before, did not fit.
    assert n * (peak - idle) + n * idle > card
    assert share.used.value == 0


def test_a_pass_over_the_budget_runs_alone() -> None:
    share = workers.CardShare.make(4)
    seen = _holds(share, [5, 5, 5], budget=3)
    assert seen == [5, 5, 5]


def _card_workers(counter, n, parent) -> None:
    del counter, parent
    assert n >= 1


def _share_of_worker(_i: int) -> int:
    share = workers.card_share()
    assert share is not None
    return share.workers


@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded")
def test_a_pool_s_workers_share_one_card() -> None:
    got = dict(
        workers.pooled(
            _share_of_worker, [(i,) for i in range(3)], 2, _card_workers
        )
    )
    assert set(got.values()) == {2}
    # The coordinator holds no share: it forecasts in its own process.
    assert workers.card_share() is None
