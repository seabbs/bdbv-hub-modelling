"""Training segments: one per checkpoint prefix, resumed in turn."""

import pytest
from flowlib import segments


def test_each_prefix_resumes_from_the_one_before():
    assert segments.segments([250, 500, 1000]) == [
        (None, 250),
        (250, 500),
        (500, 1000),
    ]


def test_prefixes_are_sorted_and_unique():
    assert segments.segments([1000, 250, 250]) == [(None, 250), (250, 1000)]


def test_prefixes_must_end_chunks():
    segments.check_chunks([250, 500, 750, 1000], 250)
    with pytest.raises(ValueError, match="600"):
        segments.check_chunks([250, 600], 250)


def test_the_last_prefix_ends_the_run_s_last_chunk():
    # The trainer's last chunk ends at the run's outbreaks, 8,400 = 33.6
    # chunks of 250.
    segments.check_chunks([250, 4000, 8400], 250, outbreaks=8400)
    with pytest.raises(ValueError, match="8400"):
        segments.check_chunks([250, 8400], 250, outbreaks=9000)


def test_a_round_is_its_batches_seeds():
    seeds = segments.round_seeds(4, base=30000, batches=40)
    assert seeds == list(range(30400, 30440))


def test_seeds_for_counts_outbreaks_in_list_order():
    kept = {30101: 25, 30100: 20, 30103: 25, 30102: 25}
    order = [30101, 30100, 30103, 30102]
    assert segments.seeds_for(45, order, kept.__getitem__) == [30101, 30100]
    # A short batch pushes the prefix into the next batch.
    assert segments.seeds_for(46, order, kept.__getitem__) == [
        30101,
        30100,
        30103,
    ]


def test_seeds_for_stops_asking_once_it_has_enough():
    asked = []

    def kept(seed):
        asked.append(seed)
        return 25

    segments.seeds_for(50, [1, 2, 3, 4], kept)
    assert asked == [1, 2]


def test_seeds_for_fails_when_the_list_is_too_short():
    with pytest.raises(ValueError, match="only 50"):
        segments.seeds_for(60, [1, 2], lambda _s: 25)


def test_batch_outbreaks_counts_the_settings_rows(tmp_path):
    settings = tmp_path / "settings-30101.csv"
    settings.write_text(
        "outbreak,r0\n30101-0001,1\n30101-0002,1\n30101-0003,1\n"
    )
    assert segments.batch_outbreaks(settings) == 3


def _state(path, done):
    path.mkdir(parents=True)
    (path / "state.json").write_text(f'{{"done": {done}}}')


def test_a_segment_starts_from_the_prefix_before(tmp_path):
    run, prev = tmp_path / "state", tmp_path / "n250" / "state"
    _state(prev, 250)
    assert segments.resume_state(run, prev, 250) == "copied"
    assert (run / "state.json").read_text() == '{"done": 250}'


@pytest.mark.parametrize(
    ("prev_n", "run_n", "action", "kept"),
    [
        # A segment that stopped part way resumes from its own saves.
        (250, 375, "kept", 375),
        (500, 250, "copied", 500),
    ],
)
def test_a_state_further_on_is_kept_and_one_behind_replaced(
    tmp_path, prev_n, run_n, action, kept
):
    run, prev = tmp_path / "state", tmp_path / f"n{prev_n}" / "state"
    _state(prev, prev_n)
    _state(run, run_n)
    assert segments.resume_state(run, prev, prev_n) == action
    assert (run / "state.json").read_text() == f'{{"done": {kept}}}'


def test_a_run_state_alone_is_enough(tmp_path):
    # The live run's checkpoints have no state of their own.
    run = tmp_path / "state"
    _state(run, 875)
    assert segments.resume_state(run, tmp_path / "n750" / "state", 750) == (
        "kept"
    )


def test_no_state_to_resume_from_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="n750"):
        segments.resume_state(
            tmp_path / "state", tmp_path / "n750" / "state", 750
        )


def test_the_first_segment_starts_from_base(tmp_path):
    assert segments.resume_state(tmp_path / "state", None, None) == "base"


def test_reachable_prefixes_fit_the_seed_list():
    assert segments.reachable(500, [1] * 21, lambda _s: 25)
    assert not segments.reachable(2000, [1] * 21, lambda _s: 25)


def test_batches_run_in_seed_order():
    # Training reads the batches in seed order, so a run over several
    # rounds finishes the first round's batches before the next's.
    got = [
        segments.batch_priority(s, 15, 30000)
        for s in (32100, 32101, 32139, 32200, 33039)
    ]
    assert got == sorted(got, reverse=True)
    assert len(set(got)) == len(got)


def test_a_batch_s_priority_stays_between_the_trainer_and_scoring():
    for seed in (30000, 32100, 39999, 45000):
        assert 15 <= segments.batch_priority(seed, 15, 30000) < 16


def test_check_eval_accepts_local_and_offload_only():
    segments.check_eval("local")
    segments.check_eval("offload")
    with pytest.raises(ValueError, match="elsewhere"):
        segments.check_eval("elsewhere")


def test_training_seeds_are_the_seed_file_s_else_the_rounds(tmp_path):
    def of(r):
        return [r * 10, r * 10 + 1]

    assert segments.training_seeds(None, [2, 1], of) == [20, 21, 10, 11]
    (tmp_path / "s.txt").write_text("5\n3\n")
    assert segments.training_seeds(tmp_path / "s.txt", [2], of) == [5, 3]


def test_training_seeds_never_include_validation_or_test_seeds(tmp_path):
    def of(r):
        return [r * 10, r * 10 + 1]

    # Disjoint: the seeds as before.
    assert segments.training_seeds(None, [2], of, held=[30, 31]) == [20, 21]
    # A round's seeds that are held out fail.
    with pytest.raises(ValueError, match="21"):
        segments.training_seeds(None, [2], of, held=[21])
    # So does a seed file that lists one.
    (tmp_path / "s.txt").write_text("5\n31\n")
    with pytest.raises(ValueError, match="31"):
        segments.training_seeds(tmp_path / "s.txt", [2], of, held=[30, 31])


def test_available_seeds_stop_at_the_first_unlisted_batch():
    order, held = [1, 2, 3, 4], [9]
    assert segments.available_seeds(order, held, None) == order
    assert segments.available_seeds(order, held, {1, 2, 4}) == []
    assert segments.available_seeds(order, held, {1, 2, 4, 9}) == [1, 2]
    assert segments.available_seeds(order, held, {1, 2, 3, 4, 9}) == order


def test_outbreaks_come_from_the_first_settings_found(tmp_path):
    settings = tmp_path / "b.csv"
    assert segments.outbreaks_or_full([tmp_path / "a.csv", settings], 20) == 20
    settings.write_text("outbreak\n1-1\n1-1\n1-2\n")
    assert segments.outbreaks_or_full([tmp_path / "a.csv", settings], 20) == 2


def test_a_segment_takes_its_seeds_one_spare_and_the_validation():
    got = segments.segment_seeds(40, [1, 2, 3, 4], [9], lambda _: 20)
    assert got == [1, 2, 3, 9]


def test_prefixes_need_a_spare_batch_but_the_last():
    def kept(_):
        return 20

    def none(_):
        return False

    order = [1, 2, 3]
    # 40 needs 60 (a spare batch); 60, the run's last, needs 60.
    got = segments.trainable([20, 40, 60], 60, 20, order, none, kept)
    assert got == [20, 40, 60]
    got = segments.trainable([20, 40, 60], 80, 20, order, none, kept)
    assert got == [20, 40]
    got = segments.trainable([80], 80, 20, order, lambda n: n == 80, kept)
    assert got == [80]
