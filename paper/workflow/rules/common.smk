# The paper workflow's settings, kept apart from its rules
# (paper/workflow/Snakefile). Paths and arguments come from
# `paperpipe.flow.PaperFlow`.

# This file is a module of the project workflow (workflow/Snakefile), which
# runs from the repository root; paper/ is two folders up from this file.
PAPER = Path(workflow.current_basedir).parents[1]


sys.path.insert(0, str(PAPER))


sys.path.append(str(PAPER.parent / "workflow"))


from flowlib import (
    compute,
    forecast,
    localconfig,
    machine,
    memory,
    scoring,
)  # noqa: E402


from paperpipe.config import MODES  # noqa: E402


from paperpipe.evidence import EVIDENCE as EVIDENCE_NAMES  # noqa: E402


from paperpipe import stored  # noqa: E402


from paperpipe.flow import BDBV, GERMANY_CLI, PYTHON, PaperFlow  # noqa: E402
from paperfigs.checkpoints import ABLATIONS  # noqa: E402
from paperpipe.outputs import FAIR_STUDIES  # noqa: E402

# Evidence rows (`evidence` in the config): a file the workflow writes,
# or rows pinned by commit.
EVIDENCE = {
    name: entry for name, entry in (config.get("evidence") or {}).items() if entry
}


# A machine that does not train reads what the fine-tuning workflow's
# machine scores, and leaves what it has not made pending
# (`PaperFlow.reads_only`): a German unit once its done stamp is no older
# than its code key and the German data (`flowlib.scoring.unit_inputs`).
FLOW = PaperFlow.load(
    config,
    EVIDENCE,
    PAPER.parent,
    localconfig.expand,
    localconfig.read(),
    functools.partial(scoring.unit_inputs, localconfig.read()),
)
# Every forecasting rule's device and threads (`forecast` in the workflow
# config, overridden by this machine's FORECAST_DEVICE/FORECAST_THREADS).
FORECAST = forecast.settings(config, localconfig.read())
# A cluster holds each job to its request: there a rule with an estimated
# floor asks for at least it (flowlib.memory.cluster_mb), as the
# workflow's do (workflow/rules/common.smk).
ON_CLUSTER = (localconfig.read().get("COMPUTE") or "single") not in compute.MODES


def cluster_rule(rule):
    """`rule` on a cluster, whose floor its jobs ask for at least; None
    elsewhere (`memory.from_benchmark`'s `cluster`)."""
    return rule if ON_CLUSTER else None


# The folder of the baselinenowcast models' nowcasts, shared with the
# fine-tuning workflow's scoring jobs (`flowlib.scoring.NOWCAST_CACHE`).
NOWCAST_CACHE = f"{localconfig.read()['SCORE_CACHE']}/baselinenowcast"
# The folder of Chronos-3's quantiles of each group, shared the same way
# (`flowlib.scoring.QUANTILE_CACHE`).
QUANTILE_CACHE = f"{localconfig.read()['SCORE_CACHE']}/chronos-quantiles"


R = FLOW.results


# The final run's reported checkpoint, which every rule running an `_ft`
# model takes as an input and loads (`PaperFlow.finetuned_env`); empty
# while the fine-tuned models are pending.
FINETUNED = FLOW.finetuned_inputs()
FT_EXPORT = f"export {FLOW.finetuned_env()};" if FINETUNED else ""
# Each real-data run's reported checkpoint, which its model loads
# (`paperpipe.flow.REAL_RUNS`, `PaperFlow.realdata_env`) in the German
# held-out and Ebola rules.
REALDATA = FLOW.realdata_inputs()
REAL_EXPORT = f"export {FLOW.realdata_env()};" if REALDATA else ""


# The ablation runs, a wildcard of their rules.
ABLATION_NAMES = "|".join(ABLATIONS)


BUILD = FLOW.build


STUDIES = config["studies"]


GERMANY = FLOW.germany


EBOLA = FLOW.ebola


SYNTHETIC = FLOW.synthetic


TRIANGLE = FLOW.triangle


EBOLA_DRAWS = FLOW.ebola_draws


# The tools the shell rules call, as the project workflow's.
TOOLS_ENV = "../../workflow/envs/tools.yaml"


wildcard_constraints:
    mode="|".join(MODES),
    study="|".join(STUDIES),


# The release layer of the run the paper reports (`final_run`), if it has
# one: the grid table's last group.
def final_release_layer():
    run = Path(config["final_run"]).name if config.get("final_run") else None
    entry = (config.get("runs") or {}).get(run) or {}
    return entry.get(
        "release_layer", (config.get("finetune") or {}).get("release_layer")
    )
