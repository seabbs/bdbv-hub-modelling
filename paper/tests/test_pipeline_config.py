from pathlib import Path

import pandas as pd
import pytest
import yaml

from paperpipe.config import (
    MODES,
    check_no_heldout,
    check_no_heldout_releases,
    last_release,
    run_settings,
    seed_of,
    synthetic_location,
)

CONFIG = Path(__file__).parents[1] / "workflow" / "config.yaml"


def _config() -> dict:
    return yaml.safe_load(CONFIG.read_text())


def test_modes() -> None:
    assert MODES == ("development", "paper")


def test_development_leaves_out_the_heldout_sets() -> None:
    cfg = _config()
    dev = run_settings(cfg, "development")
    held = set(cfg["heldout"]["synthetic_seeds"])
    assert dev.synthetic_seeds
    assert not held & set(dev.synthetic_seeds)
    assert dev.germany_before == pd.Timestamp(cfg["heldout"]["germany_from"])
    assert dev.germany_split is None


def test_paper_includes_the_heldout_sets() -> None:
    cfg = _config()
    paper = run_settings(cfg, "paper")
    assert paper.synthetic_seeds == tuple(cfg["heldout"]["synthetic_seeds"])
    assert paper.germany_before is None
    assert paper.germany_split == pd.Timestamp(cfg["heldout"]["germany_from"])


def test_unknown_mode_raises() -> None:
    with pytest.raises(ValueError, match="mode"):
        run_settings(_config(), "tuning")


def test_overlapping_seeds_raise() -> None:
    cfg = _config()
    held = cfg["heldout"]["synthetic_seeds"][0]
    cfg["development"]["synthetic_seeds"] = [held]
    with pytest.raises(ValueError, match=str(held)):
        run_settings(cfg, "development")


def test_missing_heldout_entry_raises() -> None:
    cfg = _config()
    del cfg["heldout"]["germany_from"]
    with pytest.raises(ValueError, match="germany_from"):
        run_settings(cfg, "development")


def test_synthetic_location_carries_its_seed() -> None:
    loc = synthetic_location(9001, "sim03")
    assert seed_of(loc) == 9001
    assert seed_of("DE-BY") is None


def _table(study: str, location: str, origin: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "study": [study],
            "location": [location],
            "origin_date": [pd.Timestamp(origin)],
        }
    )


def test_guard_passes_development_rows() -> None:
    dev = run_settings(_config(), "development")
    ok = pd.concat(
        [
            _table("germany", "DE", "2022-02-09"),
            _table(
                "synthetic", synthetic_location(7001, "sim01"), "2024-03-01"
            ),
        ]
    )
    check_no_heldout(ok, dev)


def test_guard_rejects_heldout_german_dates() -> None:
    dev = run_settings(_config(), "development")
    with pytest.raises(ValueError, match="held-out"):
        check_no_heldout(_table("germany", "DE", "2022-02-10"), dev)


def test_guard_rejects_heldout_seeds() -> None:
    dev = run_settings(_config(), "development")
    held = _config()["heldout"]["synthetic_seeds"][-1]
    bad = _table("synthetic", synthetic_location(held, "sim01"), "2024-03-01")
    with pytest.raises(ValueError, match="held-out"):
        check_no_heldout(bad, dev)


def test_guard_allows_everything_in_paper_mode() -> None:
    paper = run_settings(_config(), "paper")
    check_no_heldout(_table("germany", "DE", "2022-04-01"), paper)


def _obs(target: str, as_of: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "study": ["germany"],
            "target_date": [pd.Timestamp(target)],
            "as_of_date": [pd.Timestamp(as_of)],
        }
    )


def test_development_reads_releases_up_to_d_days_after_the_split() -> None:
    dev = run_settings(_config(), "development")
    assert last_release(dev.heldout_from, 40) == pd.Timestamp("2022-03-21")
    check_no_heldout_releases(_obs("2022-02-09", "2022-03-21"), dev, 40)
    with pytest.raises(ValueError, match="held out"):
        check_no_heldout_releases(_obs("2022-02-09", "2022-03-22"), dev, 40)
    with pytest.raises(ValueError, match="held out"):
        check_no_heldout_releases(_obs("2022-02-10", "2022-03-01"), dev, 40)
    paper = run_settings(_config(), "paper")
    check_no_heldout_releases(_obs("2022-04-01", "2022-06-01"), paper, 40)


def test_development_runs_every_study() -> None:
    from paperpipe.config import run_studies

    studies = ("synthetic", "germany", "ebola")
    assert run_studies(studies, "development") == studies
    assert run_studies(studies, "paper") == studies


def _ebola_start(day: str | None) -> dict:
    cfg = _config()
    cfg["heldout"]["ebola_from"] = day
    return cfg


def test_the_ebola_test_part_waits_for_the_first_submission() -> None:
    assert _config()["heldout"]["ebola_from"] is None
    dev = run_settings(_config(), "development")
    paper = run_settings(_config(), "paper")
    assert (dev.ebola_before, dev.ebola_split) == (None, None)
    assert (paper.ebola_before, paper.ebola_split) == (None, None)


def test_a_set_ebola_start_splits_development_from_test() -> None:
    start = pd.Timestamp("2026-12-07")
    cfg = _ebola_start("2026-12-07")
    dev = run_settings(cfg, "development")
    paper = run_settings(cfg, "paper")
    assert (dev.ebola_before, dev.ebola_split) == (start, None)
    assert (paper.ebola_before, paper.ebola_split) == (None, start)


def test_development_keeps_the_ebola_rounds_so_far() -> None:
    dev = run_settings(_config(), "development")
    check_no_heldout(_table("ebola", "CD", "2026-11-23"), dev)


def test_guard_rejects_ebola_rows_from_the_start() -> None:
    cfg = _ebola_start("2026-12-07")
    dev = run_settings(cfg, "development")
    check_no_heldout(_table("ebola", "CD", "2026-11-30"), dev)
    with pytest.raises(ValueError, match="Ebola"):
        check_no_heldout(_table("ebola", "CD", "2026-12-07"), dev)
    paper = run_settings(cfg, "paper")
    check_no_heldout(_table("ebola", "CD", "2026-12-07"), paper)


def test_a_paper_run_needs_the_ebola_start() -> None:
    from paperpipe.config import check_ebola_start

    check_ebola_start(run_settings(_config(), "development"))
    with pytest.raises(ValueError, match="ebola_from"):
        check_ebola_start(run_settings(_config(), "paper"))
    check_ebola_start(run_settings(_ebola_start("2026-12-07"), "paper"))


def test_fine_tuned_rows_wait_for_a_checkpoint_of_the_final_run() -> None:
    from paperpipe.config import keep_finetuned

    fc = pd.DataFrame(
        {
            "model": [
                "randomwalknowcast",
                "foundation_zeroshot",
                "foundation",
                "foundation_n1000",
                "foundation_real",
            ]
        }
    )
    pending = keep_finetuned(fc, {"finetuned_record": None})
    assert list(pending["model"]) == [
        "randomwalknowcast",
        "foundation_zeroshot",
        "foundation_real",
    ]
    pinned = keep_finetuned(fc, {"finetuned_record": "n9/published.json"})
    assert len(pinned) == len(fc)


def test_a_paper_run_needs_the_reported_checkpoint() -> None:
    # A paper run never leaves the fine-tuned models out because the
    # final run's checkpoint is not yet selected.
    from paperpipe.config import check_finetuned

    waiting = {"final_run": "runs/finetuned", "finetuned_record": None}
    check_finetuned(waiting, "development")
    with pytest.raises(ValueError, match="select_checkpoint"):
        check_finetuned(waiting, "paper")
    check_finetuned(
        {**waiting, "finetuned_record": "n9/published.json"}, "paper"
    )
    check_finetuned({"final_run": None, "finetuned_record": None}, "paper")
    # A development pin (`finetuned_pin`) never reaches a paper table.
    pinned = {
        "final_run": "runs/finetuned",
        "finetuned_pin": "stage/n4800",
        "finetuned_record": "stage/n4800/published.json",
    }
    check_finetuned(pinned, "development")
    with pytest.raises(ValueError, match="development"):
        check_finetuned(pinned, "paper")


def test_the_heldout_set_is_the_runs_test_round() -> None:
    cfg = _config()
    # The run's test round (workflow config `grid_rounds`): `batches`
    # batches of `batch` simulations from seed `seed_base` + 100 r.
    flow = yaml.safe_load(
        (Path(__file__).parents[2] / "workflow" / "config.yaml").read_text()
    )
    sim = flow["simulate"]
    r = flow["grid_rounds"]["test_round"]
    first = sim["seed_base"] + 100 * r
    assert cfg["heldout"]["synthetic_seeds"] == list(
        range(first, first + sim["batches"])
    )
    assert cfg["synthetic"]["simulations_per_seed"] == sim["batch"]
    assert cfg["synthetic"]["simulations"]["paper"].endswith(
        f"rounds/r{r}/sims"
    )
    assert (
        Path(cfg["synthetic"]["grid_file"]).name == Path(sim["grid_file"]).name
    )


def test_development_synthetic_set_is_the_validation_round() -> None:
    # The run's validation round: `batches` batches from seed
    # `seed_base` + 100 r, never a test or training round.
    cfg = _config()
    flow = yaml.safe_load(
        (Path(__file__).parents[2] / "workflow" / "config.yaml").read_text()
    )
    sim = flow["simulate"]
    r = flow["grid_rounds"]["validation_round"]
    first = sim["seed_base"] + 100 * r
    assert cfg["development"]["synthetic_seeds"] == list(
        range(first, first + sim["batches"])
    )
    assert cfg["synthetic"]["simulations"]["development"].endswith(
        f"rounds/r{r}/sims"
    )


def test_german_daily_scores_are_relative_to_the_random_walk_nowcast() -> None:
    # The German config's daily baseline is the checkpoint comparisons'
    # reference only; the paper scores every target against REFERENCE.
    import paperpipe.config as config

    assert not hasattr(config, "daily_baseline")


def test_ebola_models_draw_as_many_samples_as_the_hub_takes() -> None:
    # Every Ebola model is scored on 100 samples, the hub's trajectories.
    assert _config()["ebola"]["n_samples"] == 100
