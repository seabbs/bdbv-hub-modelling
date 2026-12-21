"""The dashboard's Workflow panel: a Snakemake run's progress, by rule."""

import os
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

from flowlib.dashboard import context, page, progress

LOG = """\
Building DAG of jobs...
Job stats:
job                       count
----------------------  -------
germany_nowcasts_shard        3
evaluate_base_shard           1
checkpoint_check              1
await_segment                 1
finetune                      1
total                         7

Select jobs to execute...
Execute 4 jobs...

[Sun Dec 20 00:48:10 2026]
rule germany_nowcasts_shard:
    input: a, b
    jobid: 1
    wildcards: shard=0

[Sun Dec 20 00:48:10 2026]
rule germany_nowcasts_shard:
    jobid: 2

[Sun Dec 20 00:48:10 2026]
checkpoint checkpoint_check:
    jobid: 4

[Sun Dec 20 00:48:10 2026]
localrule await_segment:
    jobid: 6

[Sun Dec 20 00:49:40 2026]
Finished jobid: 1 (Rule: germany_nowcasts_shard)
1 of 7 steps (14%) done
[Sun Dec 20 00:49:41 2026]
Finished jobid: 6 (Rule: await_segment)
2 of 7 steps (29%) done
[Sun Dec 20 00:50:00 2026]
Error in rule germany_nowcasts_shard:
    message: SLURM-job '8216300' failed
    jobid: 2
    output: x

Execute 1 jobs...
[Sun Dec 20 01:00:11 2026] Group job gpu-z (jobs in lexicogr. order):

    [Sun Dec 20 01:00:11 2026]
    rule evaluate_base_shard:
        input: y
        jobid: 5
        resources: tmpdir=<TBD>
Shell command: ( flock 9; true )
Job 61dbe1b2-4e2a-5d68-9444-89511cecfb76 has been submitted with SLURM jobid 1.
"""


def test_a_log_gives_the_steps_done_of_the_whole_run():
    got = progress.parse(LOG)
    assert (got.done, got.total) == (2, 7)


def test_each_rule_is_done_running_queued_or_failed():
    rules = progress.parse(LOG).rules
    assert rules["germany_nowcasts_shard"] == {
        "planned": 3,
        "done": 1,
        "running": 0,
        "queued": 1,
        "failed": 1,
    }
    # A group job's member, a checkpoint and a local rule all count.
    assert rules["evaluate_base_shard"]["running"] == 1
    assert rules["checkpoint_check"]["running"] == 1
    assert rules["await_segment"]["done"] == 1
    assert rules["finetune"]["queued"] == 1
    assert list(rules)[:2] == ["germany_nowcasts_shard", "evaluate_base_shard"]


def test_a_failed_job_retried_is_running_again():
    again = LOG + (
        "\n[Sun Dec 20 01:01:00 2026]\n"
        "rule germany_nowcasts_shard:\n    jobid: 2\n"
    )
    rules = progress.parse(again).rules
    assert rules["germany_nowcasts_shard"]["running"] == 1
    assert rules["germany_nowcasts_shard"]["failed"] == 0


def test_a_failed_group_job_fails_its_members():
    failed = LOG + (
        "[Sun Dec 20 01:30:00 2026]\n"
        "Error in group gpu-zero-shot-tiny:\n"
        "    jobs:\n"
        "        rule evaluate_base_shard:\n"
        "            jobid: 5\n"
    )
    rules = progress.parse(failed).rules
    assert rules["evaluate_base_shard"]["failed"] == 1
    assert rules["evaluate_base_shard"]["running"] == 0


def test_before_any_job_ends_the_total_is_the_planned_jobs():
    head = LOG.split("[Sun Dec 20 00:49:40 2026]")[0]
    assert (progress.parse(head).done, progress.parse(head).total) == (0, 7)


def test_the_newest_snakemake_log_is_the_run_s(tmp_path):
    assert progress.newest(tmp_path) is None
    old = tmp_path / "2026-12-19T230000.000000.snakemake.log"
    new = tmp_path / "2026-12-20T004703.853289.snakemake.log"
    old.write_text("")
    new.write_text("")
    os.utime(old, (1, 1))
    assert progress.newest(tmp_path) == new


def test_the_panel_shows_steps_and_rules(tmp_path):
    (tmp_path / "2026-12-20T004703.853289.snakemake.log").write_text(LOG)
    out = progress.section(tmp_path)
    assert "2 of 7" in out
    assert "germany_nowcasts_shard" in out
    assert "2026-12-20T004703.853289.snakemake.log" in out
    assert "<table" in out


def test_with_no_run_logged_the_panel_says_so(tmp_path):
    assert "no Snakemake run" in progress.section(tmp_path)


def test_the_page_has_a_workflow_panel(tmp_path):
    from test_workflow_dashboard_page import _machine

    ctx = _machine(tmp_path)
    logs = tmp_path / "snakemake-log"
    logs.mkdir()
    (logs / "2026-12-20T004703.853289.snakemake.log").write_text(LOG)
    ctx.snakemake_logs = logs
    out = page.build(ctx)
    assert "<h2>Workflow</h2>" in out
    assert '<a href="#workflow">' in out
    assert "2 of 7" in page.sections(ctx)["workflow"]


def test_the_workflow_panel_reads_the_checkout_s_snakemake_logs(tmp_path):
    from test_workflow_dashboard_context import CONFIG

    local = {"ROOT": str(tmp_path), "SCORE_CACHE": "/x", "MAILBOX": ""}
    ctx = context.build(CONFIG, local)
    checkout = Path(__file__).parents[2]
    assert ctx.snakemake_logs == checkout / ".snakemake" / "log"


def test_the_panel_is_one_line_of_counts_with_the_rules_folded(tmp_path):
    (tmp_path / "2026-12-20T004703.853289.snakemake.log").write_text(LOG)
    out = progress.section(tmp_path)
    head, folded = out.split("<details", 1)
    # The counts across rules, before the fold.
    assert "2 running" in head
    assert "1 failed" in head
    assert "2 queued" in head
    assert "<table" not in head
    # The full table is folded, closed, and keeps its state.
    assert "<table" in folded
    assert " open" not in folded.split(">", 1)[0]
    assert "data-keep=workflow-rules" in folded.split(">", 1)[0]


def test_failed_and_running_rules_show_unfolded(tmp_path):
    (tmp_path / "2026-12-20T004703.853289.snakemake.log").write_text(LOG)
    head = progress.section(tmp_path).split("<details", 1)[0]
    assert "germany_nowcasts_shard" in head
    assert "evaluate_base_shard" in head
    assert "checkpoint_check" in head
    # Rules only done or queued wait in the fold.
    assert "await_segment" not in head
    assert "finetune" not in head


def test_with_nothing_failed_or_running_only_the_counts_show(tmp_path):
    head = LOG.split("[Sun Dec 20 00:48:10 2026]")[0]
    (tmp_path / "2026-12-20T004703.853289.snakemake.log").write_text(head)
    shown = progress.section(tmp_path).split("<details", 1)[0]
    assert "7 queued" in shown
    assert "failed" not in shown
    assert "running" not in shown


def test_folds_keep_their_state_across_updates(tmp_path):
    from test_workflow_dashboard_page import _machine

    out = page.build(_machine(tmp_path))
    assert "data-keep" in out
    assert "localStorage" in out
