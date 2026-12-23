"""Each Taskfile lives beside its code; the root only includes them."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]

pytestmark = pytest.mark.skipif(not shutil.which("task"), reason="needs task")

# Each task before the projects had Taskfiles, and its task now.
MOVED = {
    "setup": "setup",
    "test": "test",
    "test-slow": "test-slow",
    "test-all": "test-all",
    "lint": "lint",
    "format": "format",
    "docs": "docs",
    "package-docs": "package-docs",
    "serve": "serve",
    "getting-started": "getting-started",
    "paper": "paper",
    "paper:targets": "paper:targets",
    "paper:render": "paper",
    "data": "nowcastbdbv:data",
    "data-bvd": "nowcastbdbv:data-bvd",
    "backtest": "bdbvhub:backtest",
    "backtest-lopo": "bdbvhub:backtest-lopo",
    "backtest-zones": "bdbvhub:backtest-zones",
    "results": "bdbvhub:results",
    "score-history": "nowcasteval:score-history",
    "germany": "nowcastgermany:benchmark",
    "compare-hub": "bdbvhub:compare-hub",
    "plots": "bdbvhub:plots",
    "simulate": "workflow:simulate",
    "push": "workflow:push",
    "release": "workflow:release-sims",
    "finetune": "workflow:finetune",
    "publish": "workflow:publish",
    "score": "workflow:score",
    "land": "workflow:land",
    "dashboard": "workflow:dashboard",
    "dashboard:static": "workflow:dashboard-write",
    "all": "workflow:this-machine",
    "tick": "workflow:tick",
    "run": "workflow:run",
    "monitor": "workflow:monitor",
    "dag": "workflow:dag",
    "rulegraph": "workflow:rulegraph",
    "progress": "workflow:progress",
    "report": "workflow:report",
    "workflow:check": "workflow:check",
    "nowcast": "bdbvhub:nowcast",
    "metadata": "bdbvhub:metadata",
    "validate-hub": "bdbvhub:validate",
    "submission-preflight": "submission:preflight",
    "ci-test": "submission:test",
    "ci-dry": "submission:dry",
    "ci-fit": "bdbvhub:ci-fit",
    "fit-store": "bdbvhub:fit-store",
    "fit-store-plan": "bdbvhub:fit-store-plan",
}

# The named dry runs.
DRY = ["dry:tick", "dry:paper", "dry:submit", "dry:fit-store"]

# Each included Taskfile's namespace and its folder.
LOCATIONS = {
    "nowcastutils": "packages/nowcastutils",
    "nowcasteval": "packages/nowcasteval",
    "nowcastbaselines": "packages/nowcastbaselines",
    "nowcastrenewal": "packages/nowcastrenewal",
    "nowcastfoundation": "packages/nowcastfoundation",
    "nowcastgermany": "packages/nowcastgermany",
    "nowcastbdbv": "packages/nowcastbdbv",
    "bdbvhub": "packages/bdbvhub",
    "workflow": "workflow",
    "submission": "packages/bdbvsubmission",
    "paper": "paper",
    "demo": "demo/huggingface",
}


def _tasks() -> dict[str, dict]:
    out = subprocess.run(
        ["task", "--list-all", "--json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return {t["name"]: t for t in json.loads(out)["tasks"]}


def test_every_task_has_a_home():
    tasks = _tasks()
    missing = sorted(new for new in MOVED.values() if new not in tasks)
    assert missing == []


def test_the_dry_runs_are_named():
    tasks = _tasks()
    assert [name for name in DRY if name not in tasks] == []


def test_the_root_keeps_only_top_level_tasks():
    tasks = _tasks()
    top = {name for name in tasks if ":" not in name}
    assert top == {new for new in MOVED.values() if ":" not in new}


def test_the_root_includes_each_taskfile_from_its_folder():
    import yaml

    root = yaml.safe_load((ROOT / "Taskfile.yml").read_text())
    got = {
        ns: (inc["taskfile"], inc["dir"])
        for ns, inc in root["includes"].items()
    }
    assert got == {
        ns: (f"{folder}/Taskfile.yml", folder)
        for ns, folder in LOCATIONS.items()
    }
    assert not (ROOT / "taskfiles").exists()


@pytest.mark.parametrize("namespace", sorted(LOCATIONS))
def test_each_taskfile_exists_and_holds_its_namespace(namespace):
    folder = ROOT / LOCATIONS[namespace]
    assert (folder / "Taskfile.yml").is_file()
    mine = [t for n, t in _tasks().items() if n.startswith(f"{namespace}:")]
    assert mine
    for task in mine:
        assert task["location"]["taskfile"] == str(folder / "Taskfile.yml")


@pytest.mark.parametrize("namespace", sorted(LOCATIONS))
def test_each_folder_lists_its_tasks_on_its_own(namespace):
    out = subprocess.run(
        ["task", "--list-all"],
        cwd=ROOT / LOCATIONS[namespace],
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr


def test_contributing_has_the_old_to_new_table():
    text = (ROOT / "CONTRIBUTING.md").read_text()
    for old, new in MOVED.items():
        if old != new:
            assert f"| `{old}` | `{new}` |" in text, old


@pytest.mark.parametrize(
    ("where", "task"),
    [
        (".", "workflow:monitor"),
        ("workflow", "monitor"),
        (".", "submission:preflight"),
        ("packages/bdbvsubmission", "preflight"),
        (".", "nowcastutils:test"),
        ("packages/nowcastutils", "test"),
        (".", "bdbvhub:fit-store-plan"),
        ("packages/bdbvhub", "fit-store-plan"),
    ],
)
def test_a_task_runs_at_the_repository_root_from_anywhere(where, task):
    # The commands and the `sh:` vars alike: a dry run resolves the vars
    # (localconfig.py, the hub config, the ci project) and prints the
    # commands, and makes no folder of its own.
    before = {p for p in ROOT.rglob("home") if ".venv" not in p.parts}
    out = subprocess.run(
        ["task", "--dry", task],
        cwd=ROOT / where,
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    after = {p for p in ROOT.rglob("home") if ".venv" not in p.parts}
    assert after == before


@pytest.mark.parametrize(
    ("task", "command"),
    [
        (
            ["workflow:paper-inputs"],
            "paper_run.py --targets paper_inputs",
        ),
        (["workflow:paper"], "paper_run.py development"),
        (["workflow:paper", "MODE=paper"], "paper_run.py paper"),
        (["workflow:finetune-realdata"], "finetune_realdata"),
        (["workflow:render"], "--targets render --config render=development"),
        (
            ["workflow:render", "MODE=paper"],
            "--targets render --config render=paper",
        ),
    ],
)
def test_each_paper_step_has_a_workflow_task(task, command):
    # The stored inputs, the real-data run, the paper in either mode and
    # its render each have a command beside the other workflow targets.
    out = subprocess.run(
        ["task", "--dry", *task],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    assert command in out.stdout + out.stderr


def test_no_scheduled_tick_runs_the_paper():
    # The paper's tasks are run by hand: a tick never reads held-out data.
    from flowlib import schedule

    for target in ("paper", "paper_inputs", "finetune_realdata"):
        assert target not in schedule.TARGETS


def test_every_workflow_task_is_in_the_readme():
    # Each stage is run by hand, so each task has a desc and a line in
    # workflow/README.md.
    readme = (ROOT / "workflow" / "README.md").read_text()
    tasks = {n: t for n, t in _tasks().items() if n.startswith("workflow:")}
    assert [n for n, t in tasks.items() if not t["desc"]] == []
    missing = [
        n
        for n in tasks
        # A run's own task, `workflow:*`, is `task workflow:<run>`.
        if not re.search(
            rf"task {re.escape(n.replace('*', '<run>'))}(?![\w-])", readme
        )
    ]
    assert missing == []


@pytest.mark.parametrize(
    ("task", "has", "lacks"),
    [
        (
            ["workflow:publish-hf", "CK=n4800"],
            [
                "runs/finetuned/train/n4800/huggingface.json",
                # It never simulates or trains to reach the checkpoint.
                'n4800/settings.json" ||',
            ],
            ["huggingface-upload.yaml"],
        ),
        (
            ["workflow:publish-hf", "CK=n100", "RUN=nobiases", "UPLOAD=true"],
            [
                "runs/nobiases/train/n100/huggingface.json",
                "--configfile workflow/huggingface-upload.yaml",
            ],
            [],
        ),
        (
            ["submission:foundation-dry"],
            ["packages/bdbvsubmission/steps/foundation_dry.sh"],
            [],
        ),
        (
            ["submission:foundation-dry", "HASH=slots-abc"],
            ["HASH=slots-abc", "steps/foundation_dry.sh"],
            [],
        ),
    ],
)
def test_the_manual_release_steps_are_dry_runs_by_default(task, has, lacks):
    # Publishing to the Hugging Face Hub and the fine-tuned
    # Chronos-3 hub track are run by hand: the Hub upload only
    # with UPLOAD=true, and the track always a dry run.
    out = subprocess.run(
        ["task", "--dry", *task],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    text = out.stdout + out.stderr
    assert [h for h in has if h not in text] == []
    assert [x for x in lacks if x in text] == []


def test_publish_hf_needs_a_checkpoint():
    out = subprocess.run(
        ["task", "--dry", "workflow:publish-hf"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert out.returncode != 0


def test_the_upload_overlay_only_turns_the_dry_run_off():
    import yaml

    overlay = ROOT / "workflow" / "huggingface-upload.yaml"
    assert yaml.safe_load(overlay.read_text()) == {
        "huggingface": {"dry_run": False}
    }


@pytest.mark.parametrize(
    ("task", "command"),
    [
        (["workflow:release-sims", "ROUNDS=34"], "release_endpoint.py sims 34"),
        (
            ["workflow:release-checkpoint", "RUN=finetuned", "FORCE=1"],
            'hpc.py release --run "finetuned" --force',
        ),
        (
            ["workflow:release-checkpoint", "RUN=finetuned", "CK=/s/n4800"],
            'hpc.py release --run "finetuned" --ck "/s/n4800"',
        ),
        (
            [
                "workflow:release-hub-checkpoint",
                "ROUND=2026-12-05",
                "CK=n3200",
                "REPLACE=1",
            ],
            "release_hub_checkpoint.py --round 2026-12-05 "
            "--checkpoint n3200 --replace",
        ),
        (
            ["workflow:release-paper-inputs", "SETS=germany"],
            "paperpipe.stored release germany",
        ),
    ],
)
def test_each_release_is_a_task_of_its_own(task, command):
    # Uploading is only ever one of these, by hand, with FORCE and DRY_RUN.
    out = subprocess.run(
        ["task", "--dry", *task], cwd=ROOT, capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr
    assert command in " ".join((out.stdout + out.stderr).split("\n"))


@pytest.mark.parametrize(
    ("given", "command"),
    [
        (["WHAT=sims"], "publish_zenodo.py sims  "),
        (
            ["WHAT=checkpoints", "PUBLISH=1"],
            "publish_zenodo.py checkpoints --publish",
        ),
        (["WHAT=outputs", "DRY_RUN=1"], "publish_zenodo.py outputs  --dry-run"),
        (
            ["WHAT=sims", "TEST_ROUND=1"],
            "publish_zenodo.py sims   --test-round",
        ),
        (["WHAT=sims", "TEST_ROUND=0"], "publish_zenodo.py sims  "),
        (
            ["WHAT=sims", "PUBLISH=true", "DRY_RUN=0"],
            "publish_zenodo.py sims  ",
        ),
    ],
)
def test_a_zenodo_record_publishes_or_dry_runs_only_with_1(given, command):
    # A draft unless PUBLISH=1; a dry run only with DRY_RUN=1.
    out = subprocess.run(
        ["task", "--dry", "workflow:publish-zenodo", *given],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    assert command in " ".join((out.stdout + out.stderr).split("\n")) + " "


def test_a_zenodo_record_needs_what():
    out = subprocess.run(
        ["task", "--dry", "workflow:publish-zenodo"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert out.returncode != 0


@pytest.mark.parametrize(
    "task",
    [
        "workflow:release-sims",
        "workflow:release-checkpoint",
        "workflow:release-paper-inputs",
    ],
)
@pytest.mark.parametrize(
    ("given", "has", "lacks"),
    [
        ([], [], ["--force", "--dry-run"]),
        (["FORCE=0", "DRY_RUN=false"], [], ["--force", "--dry-run"]),
        (["FORCE=1", "DRY_RUN=1"], ["--force", "--dry-run"], []),
    ],
)
def test_a_release_forces_or_dry_runs_only_with_1(task, given, has, lacks):
    # FORCE=0 or DRY_RUN=false is not a request: only 1 is.
    out = subprocess.run(
        ["task", "--dry", task, "ROUNDS=34", "RUN=finetuned", *given],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    text = out.stdout + out.stderr
    assert [h for h in has if h not in text] == []
    assert [x for x in lacks if x in text] == []


def test_release_paper_inputs_names_no_set_unless_given():
    # With no SETS, paperpipe.stored releases every staged set itself.
    out = subprocess.run(
        ["task", "--dry", "workflow:release-paper-inputs"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    text = " ".join((out.stdout + out.stderr).split())
    assert "paperpipe.stored release" in text
    assert "synthetic" not in text


@pytest.mark.parametrize(
    ("task", "has", "lacks"),
    [
        (
            "workflow:hub-reports",
            ["ALWAYS=true", "ONCE=true", "workflow/scripts/hub_watch.sh"],
            [],
        ),
        ("workflow:hub-watch", ["workflow/scripts/hub_watch.sh"], ["ONCE"]),
    ],
)
def test_the_hub_reports_build_on_demand_or_watched(task, has, lacks):
    out = subprocess.run(
        ["task", "--dry", task], cwd=ROOT, capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr
    text = out.stdout + out.stderr
    assert [h for h in has if h not in text] == []
    assert [x for x in lacks if x in text] == []


def test_cache_folders_in_a_shared_temp_folder_are_each_users_own():
    # On a shared login node /tmp/uvcache belongs to whoever made it first.
    files = [
        ROOT / "Taskfile.yml",
        ROOT / "packages/bdbvhub/Taskfile.yml",
        ROOT / "packages/bdbvsubmission/run_dry.sh",
    ]
    lines = [
        line
        for f in files
        for line in f.read_text().splitlines()
        if "/tmp" in line
        and "cache" in line.lower()
        and not line.lstrip().startswith("#")
    ]
    assert lines
    for line in lines:
        assert 'env "USER"' in line or "${USER" in line, line


LAPTOP = ("train", "status", "logs", "stop", "results")
"""The tasks that start and watch a run, where it lives."""


@pytest.mark.parametrize("name", LAPTOP)
def test_each_run_task_goes_to_where_the_run_lives(name):
    def dry(*extra):
        out = subprocess.run(
            ["task", "--dry", f"workflow:{name}", *extra],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        assert out.returncode == 0, out.stderr
        return out.stdout + out.stderr

    assert f"hpc.py {name}" in dry()
    assert "--local" not in dry() + dry("LOCAL=1")
    assert "CLUSTER= python3" in dry("LOCAL=1")


def _dry(*args):
    out = subprocess.run(
        ["task", "--dry", *args], cwd=ROOT, capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr
    return out.stdout + out.stderr


def test_the_dashboard_works_out_where_the_run_lives():
    got = _dry("workflow:dashboard", "RUN=tiny")
    assert 'hpc.py dashboard --run "tiny"' in got
    assert "--local" not in got
    assert "--local" not in _dry("workflow:dashboard", "LOCAL=1")


@pytest.mark.parametrize(
    "name", ["dashboard-write", "dashboard-snapshot", "dashboard-static"]
)
def test_one_task_writes_the_dashboard_once(name):
    got = _dry(f"workflow:{name}", "RUN=tiny")
    assert 'hpc.py dashboard-write --run "tiny"' in got


def test_the_dashboard_tasks_name_no_backend():
    tasks = _tasks()
    for name in ("workflow:dashboard", "workflow:dashboard-write"):
        desc = tasks[name]["desc"]
        assert "HPC" not in desc
        assert "LOCAL" not in desc


def test_the_run_tasks_have_one_name_each():
    tasks = _tasks()
    old = ("hpc-submit", "hpc-status", "hpc-stop", "hpc-results")
    assert [n for n in old if f"workflow:{n}" in tasks] == []
    assert "workflow:dashboard-remote" not in tasks


def _config_runs():
    import yaml

    return list(
        yaml.safe_load((ROOT / "workflow/config.yaml").read_text())["runs"]
    )


@pytest.mark.parametrize("run", _config_runs())
def test_each_run_starts_by_its_own_name(run):
    # `task workflow:<run>` starts that run where it lives,
    # through `hpc.py train`, with the same options as `train`.
    def dry(*extra):
        out = subprocess.run(
            ["task", "--dry", f"workflow:{run}", *extra],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        assert out.returncode == 0, out.stderr
        return " ".join((out.stdout + out.stderr).split("\n"))

    assert f'hpc.py train --run "{run}"' in dry()
    assert "CLUSTER=" not in dry()
    assert f'CLUSTER= python3 workflow/scripts/hpc.py train --run "{run}"' in (
        dry("LOCAL=1")
    )
    assert '--parallel-runs "2"' in dry("PARALLEL_RUNS=2")
    assert f'--fresh "{run}"' in dry(f"FRESH={run}")


def test_train_passes_the_runs_to_start_afresh():
    out = subprocess.run(
        ["task", "--dry", "workflow:train", "FRESH=a,b"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    assert '--fresh "a,b"' in out.stdout + out.stderr


def test_the_real_data_run_alone_waits_on_no_run_before_it():
    out = subprocess.run(
        ["task", "--dry", "workflow:finetune-realdata"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    assert 'RUNS="realdata" ' in out.stdout + out.stderr
