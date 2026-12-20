# Renewal models

The three renewal models, and what their fits give the site and the hub.
{ .page-subtitle }

`renewal` fits the health zones with recent cases together, nests them in their provinces, pools them and links them by importation.
`renewalbvd` is `renewal` with a down-weighted likelihood term on the Rt of BVDOutbreakSize.
`renewalsp` fits the same model to each health zone on its own, with no pooling or importation.
Their methods, equations, priors and limitations are in the paper's [supporting information](../paper/si.html#renewal-model).
How the models are built in code and sampled is on the [Implementation](implementation.md) page.

The zone fits are in [`zones.py`](https://github.com/seabbs/bdbv-hub-modelling/blob/main/packages/nowcastrenewal/src/nowcastrenewal/zones.py) and [`model/zones.py`](https://github.com/seabbs/bdbv-hub-modelling/blob/main/packages/nowcastrenewal/src/nowcastrenewal/model/zones.py).
`seabbs-renewal` submits the first of `renewalbvd`, `renewalsp`, `renewal`, `randomwalknowcast` and `randomwalk`, in that order, to pass its checks ([Submission workflow](../submission/workflow.md#renewal-chain)).
A release with national cases in no province stops the fit (`check_national`), since no release has had any (`data/national-coherence.csv`).

```mermaid
flowchart TD
    PM["<b>Place model</b><br/>Rt walk<br/>generation interval<br/>onsets and delay<br/>missing onsets<br/>three data streams"]
    RN["<b>renewal</b><br/>zones with recent cases<br/>fitted together<br/>+ pooled log R walk<br/>+ province and zone<br/>sum-to-zero AR(1) deviations<br/>+ importation between zones<br/>+ share at risk<br/>+ delay pooled by province<br/>+ silent zones by the<br/>fitted importation<br/>provinces are zone sums"]
    BV["<b>renewalbvd</b><br/>+ BVDOutbreakSize Rt,<br/>SDs inflated (κ = 1.5)"]
    SP["<b>renewalsp</b><br/>each zone fitted alone<br/>no pooling or importation<br/>+ share at risk"]

    PM -- "nest zones in provinces" --> RN
    RN -- "add external Rt" --> BV
    PM -- "fit each zone alone" --> SP
```

## Weekly Rt { #weekly-rt }

Each fit also gives the hub's `wk R_t` target, the weekly effective reproduction number by week of infection.
For fitted place $p$ and week $w$ it is the daily effective Rt (Rt times the susceptible share) weighted by that day's infection pressure $\Lambda_p(t) = \sum_{s \ge 1} g_s I_p(t - s)$,
$$R_{p,w} = \frac{\sum_{t \in w} \Lambda_p(t) R^{\text{eff}}_p(t)}{\sum_{t \in w} \Lambda_p(t)}.$$
A province above fitted zones and the country take the Rt of their summed infections, as BVDOutbreakSize's national Rt is,
$$R_{G,w} = \frac{\sum_{p \in G} \sum_{t \in w} I_p(t)}{\sum_{p \in G} \sum_{t \in w} \Lambda_p(t)},$$
draw by draw.
This is the Rt a renewal fitted to the area's infections gives.
With no mixing between zones it equals each zone's Rt weighted by its pressure, to first order in the depletion.
The seeding days have no renewal, so their weeks have no Rt.
Rt is given for the fitted zones, the provinces above them and the country.
A zone is fitted if it had a case in the 9 weeks to the cut-off, the random walks' walk window ([Baseline models](baselines.md)).
Places outside the fit have no Rt and add nothing to their province or the country.
We submit every location in `rt.csv.gz`, for every week the round's `wk R_t` task takes up to the reference week that the file covers.
For the country and each province, the weeks before the place's first fitted week take BVDOutbreakSize's Rt, so the submission switches to the fit in one round.
They come from the release the fit's BVD term used, recorded in its `diagnostics.json`; a fit with no BVD term takes the release chosen for the vintage's cut-off, as `renewalbvd` would.
Each week is a log-normal with the mean of the daily log medians and the mean of the daily log-scale SDs from the 90% intervals, as the release gives only daily medians and intervals.
Only weeks the release covers on all seven days are used.
A province with no fitted zones takes every such week.
Zones have no BVDOutbreakSize series, so their weeks before the fit are left out.
Fits of zones on their own (`renewalsp`) pair draws by index, as their trajectories do.
The quantiles are taken over every posterior draw, not the 100 trajectories, and weeks after the data take the forecast Rt.
The fit directory holds them as `rt.csv.gz` (`location`, `target_end_date`, `output_type_id`, `value`).
This Rt is estimated from the hub's onsets, including its imputed onsets, so it is likely to react more slowly than transmission ([hub issue 61](https://github.com/InsightNet-US/BDBV-Modeling-Hub/issues/61)).

## Health zones

Zones do not enter the national value.
`renewal` and `renewalbvd` forecast the zones themselves, and their provinces are the zone sums.
`randomwalk` and `randomwalknowcast` forecast each zone from its own data ([supporting information](../paper/si.html#baselines)).
The foundation models take their zones straight from their joint block, as their provinces and country, so their zones need not sum to the provinces either ([Foundation models](foundation.md#health-zones)).
`renewalsp` fits each zone on its own, and its provinces are the zone sums too.
The stored fits, the scores, the site and the submission all read these zone samples.
