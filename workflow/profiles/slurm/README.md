# Slurm profile

`COMPUTE=slurm` runs every workflow job as a Slurm job with this profile, through Snakemake's Slurm executor plugin (`snakemake-executor-plugin-slurm`).
The steps to set it up and launch it, the settings and troubleshooting are on the docs site, [Run on a Slurm cluster](https://samabbott.co.uk/bdbv-hub-modelling/foundation/slurm/) (`docs/foundation/slurm.md`).

- `config.yaml`: the profile, with each rule's threads and runtime, and its groups: 16 simulation batches a job, and with `SLURM_SCORING=gpu` one GPU job for each checkpoint's or reference's scoring shards, run in turn; a retry of a failed one reruns only its unfinished shards (`flowlib.claims.kept`). A scoring shard's runtime is in its rule (`SHARD_LIMIT` in `rules/common.smk`), so a checkpoint's job fits the GPU partitions' limit. Each rule's memory is its measured peak (`flowlib.memory.CLUSTER_PEAK_MB`).
- `partitions.example.yaml`: the example site file. Copy it outside the repository, set the cluster's partitions in it and point `SLURM_PARTITIONS` in `config/local.env` at the copy. The plugin sends each GPU job to a partition with GPUs; where the file names several, each GPU job goes to all of them and starts on the first with a free GPU.

The account goes in `SLURM_ACCOUNT` in `config/local.env`.
