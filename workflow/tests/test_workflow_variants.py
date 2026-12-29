"""A variant is a committed config overlay; its runs carry its name."""

import json

import pytest
from flowlib import localconfig, variants

CONFIG = {
    "finetune": {"learning_rate": 1e-5, "outbreaks": 100},
    "runs": {
        "finetuned": {},
        "realonly": {"data": "real", "series_from": "finetuned"},
        "realtuned": {
            "data": "real",
            "start_from": "finetuned",
            "blocks_from": "realonly",
        },
        "nobiases": {"series_bias": False},
    },
    "train_runs": ["finetuned", "nobiases"],
    "live_run": "finetuned",
}


def test_without_a_variant_or_runs_the_config_is_the_repository_s():
    assert variants.apply(CONFIG, "", []) == CONFIG


def test_a_variant_overlays_only_the_keys_it_sets(tmp_path):
    overlay = tmp_path / "lowlr.yaml"
    overlay.write_text("finetune:\n  learning_rate: 1.0e-6\n")
    got = variants.apply(CONFIG, "lowlr", [], folder=tmp_path)
    assert got["finetune"] == {"learning_rate": 1e-6, "outbreaks": 100}
    assert CONFIG["finetune"]["learning_rate"] == 1e-5


def test_a_variant_s_runs_live_under_its_name(tmp_path):
    (tmp_path / "lowlr.yaml").write_text("{}\n")
    got = variants.apply(CONFIG, "lowlr", [], folder=tmp_path)
    assert list(got["runs"]) == [
        "lowlr-finetuned",
        "lowlr-realonly",
        "lowlr-realtuned",
        "lowlr-nobiases",
    ]
    assert got["runs"]["lowlr-realonly"]["series_from"] == "lowlr-finetuned"
    tuned = got["runs"]["lowlr-realtuned"]
    assert tuned["start_from"] == "lowlr-finetuned"
    assert tuned["blocks_from"] == "lowlr-realonly"
    assert got["train_runs"] == ["lowlr-finetuned", "lowlr-nobiases"]
    assert got["live_run"] == "lowlr-finetuned"


def test_runs_limit_what_trains():
    got = variants.apply(CONFIG, "", ["nobiases"])
    assert got["train_runs"] == ["nobiases"]
    with pytest.raises(ValueError, match="nosuchrun"):
        variants.apply(CONFIG, "", ["nosuchrun"])


def test_an_unknown_variant_names_the_ones_there_are(tmp_path):
    (tmp_path / "lowlr.yaml").write_text("{}\n")
    with pytest.raises(ValueError, match="lowlr"):
        variants.apply(CONFIG, "nope", [], folder=tmp_path)


def test_each_run_records_its_variant_ref_and_overlay(tmp_path):
    overlay = tmp_path / "lowlr.yaml"
    overlay.write_text("finetune:\n  learning_rate: 1.0e-6\n")
    run = tmp_path / "runs" / "lowlr-finetuned"
    variants.record(run, "lowlr", "abc123", folder=tmp_path)
    got = json.loads((run / "variant.json").read_text())
    assert got["variant"] == "lowlr"
    assert got["commit"] == "abc123"
    assert got["overlay"] == "finetune:\n  learning_rate: 1.0e-6\n"


def test_variant_and_runs_are_run_settings_a_worker_takes():
    from flowlib import compute

    keys = dict(localconfig.DEFAULTS)
    assert keys["VARIANT"] == ""
    assert keys["RUNS"] == ""
    assert "VARIANT" not in compute.MACHINE_KEYS
    assert "RUNS" not in compute.MACHINE_KEYS


def test_the_committed_variants_apply_to_the_workflow_config():
    from pathlib import Path

    import yaml

    root = Path(__file__).parents[2]
    config = yaml.safe_load((root / "workflow" / "config.yaml").read_text())
    for overlay in sorted(variants.FOLDER.glob("*.yaml")):
        got = variants.apply(config, overlay.stem, [])
        assert all(r.startswith(f"{overlay.stem}-") for r in got["runs"])


def test_a_variant_s_dry_run_trains_its_own_runs_only(tmp_path):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    from test_workflow_dryrun import dry_run

    (tmp_path / "local.env").write_text(
        f"ROOT={tmp_path}\nHOST_NAME=test-host\nVARIANT=half-lr\n"
        "RUNS=finetuned\n"
    )
    out = dry_run(tmp_path, "finetune", quiet=False)
    assert out.returncode == 0, out.stderr + out.stdout
    assert f"{tmp_path}/runs/half-lr-finetuned/" in out.stdout
    assert f"{tmp_path}/runs/finetuned/" not in out.stdout
    assert "half-lr-nobiases/train" not in out.stdout
    # A dry run records nothing.
    assert not list(tmp_path.glob("runs/*/variant.json"))


def test_the_bias_heads_pilot_trains_tiny_per_head_and_without_biases():
    from flowlib import runs as flowruns

    cfg = variants.apply(flowruns.load_config(), "bias-heads", [])
    assert cfg["train_runs"] == [
        "bias-heads-tiny-per-head",
        "bias-heads-tiny-nobiases",
    ]
    got = flowruns.resolve(cfg, {"ROOT": "/data", "SIMS_FROM": ""})
    head = got["bias-heads-tiny-per-head"]
    none = got["bias-heads-tiny-nobiases"]
    for run in (head, none):
        # tiny-finetuned's schedule, stopped at its n1600 checkpoint.
        assert run.ft["size"] == "tiny"
        assert run.ft["outbreaks"] == 8000
        assert run.ft["prefixes"][-1] == 1600
    assert head.ft["series_bias"]
    assert not none.ft["series_bias"]


def test_the_update_size_variant_s_runs_differ_only_in_what_they_train():
    from flowlib import runs as flowruns

    cfg = variants.apply(flowruns.load_config(), "update-size", [])
    found = flowruns.resolve(cfg, {"ROOT": "/data", "SIMS_FROM": ""})
    trained = [found[name] for name in cfg["train_runs"]]
    assert [r.name for r in trained] == [
        "update-size-lora-r8",
        "update-size-lora-r8-ff",
        "update-size-lora-r32",
        "update-size-all",
    ]
    differ = {
        "note",
        "learning_rate",
        "lora_rank",
        "lora_alpha",
        "lora_feed_forward",
        "train_all",
    }
    first = trained[0].ft
    for run in trained:
        # Each its own full decay, on the same simulations and steps.
        assert run.ft["size"] == "tiny"
        assert run.ft["outbreaks"] == run.ft["prefixes"][-1] == 1600
        assert isinstance(run.ft["batch_size"], int)
        assert isinstance(run.ft["block_limit"], int)
        changed = {k for k in run.ft if run.ft[k] != first.get(k)}
        assert changed <= differ
    # The repository's runs adapt the feed-forward layers; here one does.
    wide = [r.name for r in trained if r.ft.get("lora_feed_forward")]
    assert wide == ["update-size-lora-r8-ff"]
    for run in trained:
        # What the trainer refuses (`adapter.Update.of`).
        if run.ft.get("train_all"):
            assert "--lora-feed-forward" not in flowruns.trainer_options(run)
    rates = [r.ft["learning_rate"] for r in trained]
    assert rates == [1e-5, 1e-5, 1e-5, 1e-6]


def test_runs_limit_a_variant_s_own_runs():
    from flowlib import runs as flowruns

    chosen = ["lora-r8", "lora-r8-ff"]
    cfg = variants.apply(flowruns.load_config(), "update-size", chosen)
    assert cfg["train_runs"] == [f"update-size-{r}" for r in chosen]


def test_the_delay_layer_variant_adds_only_the_layer():
    from flowlib import runs as flowruns

    config = flowruns.load_config()
    cfg = variants.apply(config, "delay-layer", [])
    env = {"ROOT": "/data", "SIMS_FROM": ""}
    plain, found = (flowruns.resolve(c, env) for c in (config, cfg))
    kinds = ("finetuned", "realdata", "realdata-finetuned")
    want = {f"{size}{k}" for size in ("", "tiny-", "mini-") for k in kinds}
    assert {n.removeprefix("delay-layer-") for n in cfg["train_runs"]} == want
    links = ("start_from", "blocks_from")
    for name in want:
        ours, theirs = found[f"delay-layer-{name}"].ft, plain[name].ft
        changed = {k for k in ours if ours[k] != theirs.get(k)}
        assert changed - set(links) == {"delay_lr"}
        for link in links:
            if theirs.get(link):
                assert ours[link] == f"delay-layer-{theirs[link]}"
        make = (
            flowruns.real_trainer_options
            if ours["data"] == "real"
            else flowruns.trainer_options
        )
        rate = f"--delay-lr {ours['delay_lr']}"
        assert rate in make(found[f"delay-layer-{name}"])
        assert "--delay-lr" not in make(plain[name])
