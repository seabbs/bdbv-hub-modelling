"""A cluster run keeps under the site's per-user job limits.

The LSHTM cluster allows 32 jobs a user. The profile holds at most 32
in flight by default (`SLURM_JOBS` sets another number), and the doctor
reads the user's real limits from Slurm and warns if the run would pass
them.
"""

import subprocess
from pathlib import Path

import yaml
from flowlib import compute, doctor, localconfig

ROOT = Path(__file__).parents[2]
PROFILE = ROOT / "workflow" / "profiles" / "slurm" / "config.yaml"


def test_the_profile_holds_32_jobs_by_default():
    assert yaml.safe_load(PROFILE.read_text())["jobs"] == 32
    assert doctor.profile_jobs() == 32
    assert "--jobs" not in compute.args({"COMPUTE": "slurm"})


def test_slurm_jobs_sets_another_number(tmp_path):
    args = compute.args({"COMPUTE": "slurm", "SLURM_JOBS": "20"})
    assert args[args.index("--jobs") + 1] == "20"
    local = tmp_path / "local.env"
    local.write_text("COMPUTE=slurm\nSLURM_JOBS=20\n")
    localconfig.check(local, {})
    assert localconfig.read(local, {})["SLURM_JOBS"] == "20"


def _runner(answers):
    """Answer each command by its first words, as Slurm would."""
    seen = []

    def run(cmd, **_kwargs):
        seen.append(cmd)
        for start, (code, out) in answers.items():
            if cmd[: len(start)] == list(start):
                return subprocess.CompletedProcess(cmd, code, out, "")
        return subprocess.CompletedProcess(cmd, 1, "", "unknown")

    run.seen = seen
    return run


ASSOC = ("sacctmgr", "show", "assoc")
QOS = ("sacctmgr", "show", "qos")


def test_the_limits_come_from_the_association_and_its_qos():
    run = _runner(
        {
            ASSOC: (0, "lshtmusers|ch|||cpu=64,gres/gpu=2|normal,gpu\n"),
            QOS: (0, "normal|32|40|\ngpu|8||\n"),
        }
    )
    got = doctor.slurm_limits(user="ch", run=run)
    assert got == {"MaxJobs": 8, "MaxSubmit": 40, "cpu": 64, "gpu": 2}
    assert run.seen[0][:3] == list(ASSOC)
    assert "user=ch" in run.seen[0]
    assert "format=Account,User,MaxJobs,MaxSubmit,GrpTRES,QOS" in run.seen[0]


def test_an_association_s_own_limits_count_too():
    run = _runner(
        {ASSOC: (0, "acct|ch|32|32||normal\n"), QOS: (0, "normal|||\n")}
    )
    assert doctor.slurm_limits(user="ch", run=run) == {
        "MaxJobs": 32,
        "MaxSubmit": 32,
    }


def test_only_the_run_s_account_counts_where_it_is_set():
    run = _runner(
        {
            ASSOC: (0, "other|ch|4|4||\nlshtmusers|ch|32|||\n"),
            QOS: (0, ""),
        }
    )
    got = doctor.slurm_limits(user="ch", account="lshtmusers", run=run)
    assert got == {"MaxJobs": 32}


def test_unreadable_limits_are_none():
    assert doctor.slurm_limits(user="ch", run=_runner({})) is None


def test_more_jobs_than_the_site_allows_warns_naming_the_setting():
    got = doctor.check_job_limits({"COMPUTE": "slurm"}, 50, {"MaxSubmit": 32})
    assert got.status == doctor.WARN
    assert "32" in got.detail
    assert "SLURM_JOBS=31" in got.fix


def test_the_controller_job_counts_against_a_submit_limit():
    # The controller is a Slurm job too: 32 work jobs and it are 33.
    got = doctor.check_job_limits({"COMPUTE": "slurm"}, 32, {"MaxSubmit": 32})
    assert got.status == doctor.WARN
    assert "controller" in got.detail


def test_jobs_within_the_limits_pass():
    got = doctor.check_job_limits(
        {"COMPUTE": "slurm"}, 32, {"MaxJobs": 32, "MaxSubmit": 100}
    )
    assert got.status == doctor.OK
    assert "32" in got.detail


def test_a_share_beyond_the_group_s_cores_or_gpus_warns():
    cfg = {"COMPUTE": "slurm", "MAX_CORES": "64", "MAX_GPUS": "2"}
    got = doctor.check_job_limits(cfg, 20, {"cpu": 32, "gpu": 1})
    assert got.status == doctor.WARN
    assert "MAX_CORES" in got.fix


def test_unread_limits_are_reported_not_failed():
    got = doctor.check_job_limits({"COMPUTE": "slurm"}, 32, None)
    assert got.status == doctor.OK
    assert "sacctmgr" in got.detail
