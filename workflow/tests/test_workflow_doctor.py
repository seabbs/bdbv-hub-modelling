"""`task workflow:doctor` names each problem a run would meet late, with
its fix, before anything is submitted."""

import socket
import subprocess

from flowlib import doctor

SLURM = {
    "COMPUTE": "slurm",
    "DEVICE": "cuda",
    "FORECAST_DEVICE": "cpu",
    "TARGETS": "simulate finetune",
    "SLURM_PARTITIONS": "/site/partitions.yaml",
}

PARTITIONS = {
    "normal": {"max_runtime": 25200, "max_mem_mb": 500000, "max_gpu": 0},
    "gpu": {"max_runtime": 4320, "max_mem_mb": 500000, "max_gpu": 2},
}
PROFILE = {
    "simulate_batch": {"mem_mb": "8192", "runtime": "120"},
    "train_segment": {"runtime": "720"},
}
SINFO = "normal* (null)\ngpu gpu:a100:2\n"


def _statuses(checks):
    return {c.name: c.status for c in checks}


def test_a_missing_local_config_is_a_warning_naming_the_copy(tmp_path):
    got = doctor.check_local_config(tmp_path / "local.env", {})
    assert got.status == doctor.WARN
    assert "local.env.example" in got.fix


def test_a_misspelt_setting_fails_naming_it(tmp_path):
    path = tmp_path / "local.env"
    path.write_text("COMPUT=slurm\n")
    got = doctor.check_local_config(path, {})
    assert got.status == doctor.FAIL
    assert "COMPUT" in got.detail


def test_on_a_cluster_the_device_must_be_set():
    assert doctor.check_device({**SLURM, "DEVICE": "auto"}).status == (
        doctor.FAIL
    )
    assert doctor.check_device(SLURM).status == doctor.OK
    assert doctor.check_device({"DEVICE": "auto"}).status == doctor.OK


def test_chronos_is_found_in_the_cache_jobs_read(tmp_path):
    cfg = {"HF_HOME": str(tmp_path / "hf")}
    got = doctor.check_chronos(cfg, tmp_path)
    assert got.status == doctor.FAIL
    assert "snapshot_download" in got.fix
    assert str(tmp_path / "hf") in got.fix
    snap = (
        tmp_path
        / "hf"
        / "hub"
        / "models--amazon--chronos-2"
        / "snapshots"
        / "a"
    )
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    (snap / "model.safetensors").write_bytes(b"x")
    assert doctor.check_chronos(cfg, tmp_path).status == doctor.OK


def test_the_hub_data_is_there_or_fetchable(tmp_path):
    cfg = {"ROOT": str(tmp_path)}
    assert doctor.check_hub_data(cfg, left=lambda: 60).status == doctor.OK
    low = doctor.check_hub_data(cfg, left=lambda: 3)
    assert low.status == doctor.FAIL
    assert "GITHUB_TOKEN" in low.fix

    def offline():
        raise OSError("no route")

    assert doctor.check_hub_data(cfg, left=offline).status == doctor.FAIL
    data = tmp_path / "hub" / "data"
    data.mkdir(parents=True)
    (data / "target.csv").write_text("x\n")
    assert doctor.check_hub_data(cfg, left=offline).status == doctor.OK


def test_the_partitions_fit_the_jobs_and_slurm_lists_the_gpu_one():
    checks = doctor.check_partitions(SLURM, PARTITIONS, PROFILE, SINFO)
    assert set(_statuses(checks).values()) == {doctor.OK}


def test_no_gpu_partition_fails_when_training_on_cuda():
    cpu_only = {"normal": PARTITIONS["normal"]}
    checks = doctor.check_partitions(SLURM, cpu_only, PROFILE, SINFO)
    assert doctor.FAIL in _statuses(checks).values()


def test_a_gpu_partition_slurm_does_not_list_fails():
    checks = doctor.check_partitions(SLURM, PARTITIONS, PROFILE, "normal*\n")
    failed = [c for c in checks if c.status == doctor.FAIL]
    assert failed
    assert "gpu" in failed[0].detail


def test_a_trainer_longer_than_the_gpu_partition_allows_fails():
    short = {**PARTITIONS, "gpu": {**PARTITIONS["gpu"], "max_runtime": 60}}
    checks = doctor.check_partitions(SLURM, short, PROFILE, SINFO)
    assert doctor.FAIL in _statuses(checks).values()


def test_an_unreadable_partitions_file_fails_with_the_reader_s_error():
    checks = doctor.check_partitions(
        SLURM, "bad yaml at line 3", PROFILE, SINFO
    )
    assert checks[0].status == doctor.FAIL
    assert "bad yaml" in checks[0].detail


def test_the_score_target_needs_a_gh_login():
    with_score = {**SLURM, "TARGETS": "simulate finetune score"}
    got = doctor.check_score_target(with_score, logged_in=False)
    assert got.status == doctor.WARN
    assert "gh auth login" in got.fix
    assert doctor.check_score_target(SLURM, logged_in=False).status == (
        doctor.OK
    )


def test_a_taken_dashboard_port_warns_with_a_free_one(tmp_path):
    taken = socket.socket()
    taken.bind(("127.0.0.1", 0))
    taken.listen()
    port = taken.getsockname()[1]
    cfg = {
        "ROOT": str(tmp_path),
        "DASHBOARD_ROOT": str(tmp_path),
        "DASHBOARD_HOST": "127.0.0.1",
        "DASHBOARD_PORT": str(port),
    }
    try:
        checks = {c.name: c for c in doctor.check_dashboard(cfg)}
    finally:
        taken.close()
    port_check = checks["dashboard port"]
    assert port_check.status == doctor.WARN
    assert "DASHBOARD_PORT=" in port_check.fix
    assert checks["dashboard state"].status == doctor.OK


def test_a_dashboard_open_beyond_this_machine_warns(tmp_path):
    cfg = {
        "ROOT": str(tmp_path),
        "DASHBOARD_ROOT": str(tmp_path),
        "DASHBOARD_HOST": "0.0.0.0",
        "DASHBOARD_PORT": "0",
    }
    checks = {c.name: c for c in doctor.check_dashboard(cfg)}
    assert checks["dashboard host"].status == doctor.WARN


def test_an_edited_simulator_fails_the_code_check(tmp_path):
    (tmp_path / "sim").mkdir()
    (tmp_path / "sim" / "m.py").write_text("x = 1\n")
    (tmp_path / "grid.yaml").write_text("a: 1\n")
    for args in (
        ["init", "-q"],
        ["add", "."],
        ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c"],
    ):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True)
    ok = doctor.check_code(tmp_path, "grid.yaml", engine=("sim",))
    assert ok.status == doctor.OK
    (tmp_path / "sim" / "m.py").write_text("x = 2\n")
    bad = doctor.check_code(tmp_path, "grid.yaml", engine=("sim",))
    assert bad.status == doctor.FAIL
    assert "commit" in bad.fix


def test_the_report_fails_on_any_failure():
    checks = [
        doctor.Check("a", doctor.OK, "fine"),
        doctor.Check("b", doctor.WARN, "hm", "do x"),
    ]
    text, code = doctor.report(checks)
    assert code == 0
    assert "do x" in text
    text, code = doctor.report([*checks, doctor.Check("c", doctor.FAIL, "no")])
    assert code == 1


def test_a_token_in_the_jobs_environment_warns(tmp_path):
    # On Slurm every job inherits the shell's environment: a token there
    # would sit in every job's environment on the nodes.
    local = tmp_path / "local.env"
    local.write_text("COMPUTE=slurm\n")
    got = doctor.check_tokens(SLURM, local, {"GH_TOKEN": "x"}, tmp_path)
    assert got.status == doctor.WARN
    assert "GH_TOKEN" in got.detail
    assert "gh auth login --with-token" in got.fix
    assert doctor.check_tokens(SLURM, local, {}, tmp_path).status == doctor.OK


def test_a_token_in_the_local_config_warns(tmp_path):
    local = tmp_path / "local.env"
    local.write_text("COMPUTE=slurm\nGITHUB_TOKEN=abc\n")
    got = doctor.check_tokens(SLURM, local, {}, tmp_path)
    assert got.status == doctor.WARN
    assert "local.env" in got.detail


def test_a_gh_login_others_can_read_warns(tmp_path):
    hosts = tmp_path / ".config" / "gh" / "hosts.yml"
    hosts.parent.mkdir(parents=True)
    hosts.write_text("github.com: {}\n")
    hosts.chmod(0o644)
    local = tmp_path / "local.env"
    local.write_text("")
    got = doctor.check_tokens(SLURM, local, {}, tmp_path)
    assert got.status == doctor.WARN
    assert "chmod" in got.fix
    hosts.chmod(0o600)
    assert doctor.check_tokens(SLURM, local, {}, tmp_path).status == doctor.OK
