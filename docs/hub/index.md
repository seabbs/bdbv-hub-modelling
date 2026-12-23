# Hub submission

Each week we submit forecasts to the [BDBV Modeling Hub](https://github.com/InsightNet-US/BDBV-Modeling-Hub).
We evaluate every model against the random walk and the random walk nowcast on the hub's own releases, and compare them with the other hub teams.
We submit the random walk nowcast as `seabbs-rwnowcast`, the first renewal model to pass its checks as `seabbs-renewal`, and the fine-tuned foundation model as `seabbs-foundation` once it is opted in ([Submission workflow](../submission/workflow.md)).

![An example submitted nowcast.](../assets/example-submission-nowcast.png)

## Where to start

- To see each round's forecasts, start with the [submission log](../submission/rounds/index.md).
- To run a model yourself, start with the `bdbvhub` command ([CLI](../development/cli.md)): `bdbvhub data`, then `bdbvhub nowcast`.
- To see how a round is submitted, start with the [Submission workflow](../submission/workflow.md).

## In this section

- Data: the [hub data](../data.md) and how we [read it](../methods/data.md).
- Methods: the [foundation models](../methods/foundation.md), the [baseline models](../methods/baselines.md) and [evaluation](../methods/evaluation.md).
- Submission: the [workflow](../submission/workflow.md), the [hub specification](../submission/hub-spec.md), [opting in](../submission/opting-in.md) and the [submission log](../submission/rounds/index.md).

Every model's forecasts and scores at a round are in its [release](https://github.com/seabbs/bdbv-hub-modelling/releases).
The code is in [bdbvhub](../packages/index.md#bdbvhub).

Next: [Hub data](../data.md).
