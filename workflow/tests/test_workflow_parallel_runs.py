"""Runs train at once, a GPU each, and take turns when GPUs are fewer.

`PARALLEL_RUNS` caps the runs that train at once below the GPUs.

Snakemake schedules two runs' first segments for real, with the
simulator and the trainer stood in for by a `uv` that writes their
outputs and logs when each trainer ran and on which GPU.
"""

import pytest

pytest.importorskip("snakemake")

from test_workflow_dryrun import FT, dry_run

pytestmark = pytest.mark.slow

UV = """#!/bin/bash
now() { python3 -c 'import time; print(time.time())'; }
case "$*" in
*finetune-stream*)
  set -- $(echo "$@" | sed -E 's/.*finetune-stream //')
  train=$2
  n=$(echo "$@" | sed -E 's/.*--until ([0-9]+).*/\\1/')
  start=$(now)
  sleep 3
  mkdir -p "$train/n$n/finetuned-ckpt"
  echo '{"hash": "x"}' > "$train/n$n/settings.json"
  touch "$train/n$n/finetuned-ckpt/adapter_model.safetensors"
  echo "$train $CUDA_VISIBLE_DEVICES $start $(now)" >> LOG
  ;;
*nowcastfoundation.simulator*)
  set -- $(echo "$@" | sed -E 's/.*simulator //')
  mkdir -p "$4"
  echo x | gzip > "$4/counts-$3.csv.gz"
  echo x | gzip > "$4/latent-$3.csv.gz"
  (echo outbreak; seq 1 "$2") > "$4/settings-$3.csv"
  ;;
esac
"""


def _train(tmp_path, gpus, parallel=""):
    """Return each trainer's run, GPU, start and end, trained on `gpus`.

    At most `parallel` runs at once (`PARALLEL_RUNS`; empty: unset).
    """
    log = tmp_path / "trainers.log"
    ids = ",".join(str(i) for i in range(gpus))
    (tmp_path / "local.env").write_text(
        f"ROOT={tmp_path}\nHOST_NAME=test-host\nGPUS={ids}\n"
        f"PARALLEL_RUNS={parallel}\n"
    )
    (tmp_path / "bin").mkdir()
    uv = tmp_path / "bin" / "uv"
    uv.write_text(UV.replace("LOG", str(log)))
    uv.chmod(0o755)
    config = {**FT, "runs": {"a": {}, "b": {}}, "train_runs": ["a", "b"]}
    targets = [
        f"{tmp_path}/runs/{run}/train/n250/settings.json" for run in "ab"
    ]
    out = dry_run(
        tmp_path,
        *targets,
        config=config,
        dry=False,
        extra=(
            "--cores",
            "16",
            "--resources",
            f"gpu={gpus}",
            "sim_slots=16",
            "awaiting=1",
            "--latency-wait",
            "1",
        ),
    )
    assert out.returncode == 0, out.stderr[-3000:]
    rows = [line.split() for line in log.read_text().splitlines()]
    return {
        train.split("/")[-2]: (gpu, float(start), float(end))
        for train, gpu, start, end in rows
    }


def test_two_gpus_train_two_runs_at_once(tmp_path):
    got = _train(tmp_path, 2)
    assert set(got) == {"a", "b"}
    (ga, sa, ea), (gb, sb, eb) = got["a"], got["b"]
    assert {ga, gb} == {"0", "1"}
    assert sa < eb
    assert sb < ea


def test_one_gpu_trains_the_runs_in_turn(tmp_path):
    got = _train(tmp_path, 1)
    assert set(got) == {"a", "b"}
    (ga, sa, ea), (gb, sb, eb) = got["a"], got["b"]
    assert ga == gb == "0"
    assert ea <= sb or eb <= sa


def test_parallel_runs_one_trains_the_runs_in_turn_on_two_gpus(tmp_path):
    got = _train(tmp_path, 2, parallel="1")
    assert set(got) == {"a", "b"}
    (_, sa, ea), (_, sb, eb) = got["a"], got["b"]
    # In the order of `train_runs`.
    assert ea <= sb


def _trainer_commands(tmp_path, parallel):
    """Return the trainer commands of a dry run on two GPUs."""
    tmp_path.mkdir()
    (tmp_path / "local.env").write_text(
        f"ROOT={tmp_path}\nHOST_NAME=test-host\nGPUS=0,1\n"
        f"PARALLEL_RUNS={parallel}\n"
    )
    config = {**FT, "runs": {"a": {}, "b": {}}, "train_runs": ["a", "b"]}
    targets = [
        f"{tmp_path}/runs/{run}/train/n250/settings.json" for run in "ab"
    ]
    out = dry_run(tmp_path, *targets, config=config, quiet=False)
    assert out.returncode == 0, out.stderr[-3000:]
    return sorted(
        line.strip()
        for line in out.stdout.splitlines()
        if "finetune-stream" in line
    )


def test_parallel_runs_leaves_the_trainers_commands_as_they_are(tmp_path):
    # The settings each checkpoint's hash is made from reach the trainer
    # on its command line: scheduling leaves them as they are.
    one = _trainer_commands(tmp_path / "one", "1")
    two = _trainer_commands(tmp_path / "two", "2")
    assert len(one) == 2
    assert [c.replace("/one/", "/") for c in one] == [
        c.replace("/two/", "/") for c in two
    ]
