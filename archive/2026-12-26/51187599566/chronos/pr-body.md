<!-- bdbv-submission:seabbs-foundation:2026-12-26 -->
Submission of `seabbs-foundation` for 2026-12-26, from data as of 2026-12-20, for 546 locations.

Signed off by Sam Abbott (@seabbs).

Model: fine-tuned Chronos-3 (`foundation`).

Forecast: read from the fit store, the `foundation` forecast at 2026-12-20 (key `0780a538ab69f9e4`, made at `e5514e8`, fit store version `81668ff`).

Checkpoint: Chronos-3 base, release `foundation-hub-submission-2026-12-26` of seabbs/bdbv-hub-modelling, settings hash `slots-3865df1f1dcd`, adapter SHA-256 `428116d5d982`.

Copula: rho 0.02, s 0.00 from 7 earlier releases, fitted with the stored forecast.

![Nowcast and forecast for 2026-12-26](https://raw.githubusercontent.com/seabbs-bot/BDBV-Modeling-Hub/2ac82854bf4e4a7b2b30227715728500691a39cb/plots/seabbs-foundation/2026-12-26/51187599566.png)

|  | reported, mean of last 2 complete weeks | nowcast, week ending 2026-12-19 | forecast, week ending 2026-12-26 | forecast / reported |
| --- | --- | --- | --- | --- |
| DRC | 508 | 410 (286 to 492) | 410 (286 to 536) | 0.81 |
| Bas Uele | 0 | 0 (0 to 3) | 0 (0 to 4) | n/a |
| Haut Uele | 39.5 | 8 (3.95 to 21.3) | 9.5 (2 to 35.1) | 0.24 |
| Ituri | 240 | 162 (116 to 226) | 151 (91.7 to 222) | 0.63 |
| Nord Kivu | 222 | 258 (194 to 359) | 268 (190 to 415) | 1.20 |
| Nord Ubangi | 0.5 | 0 (0 to 3.05) | 0 (0 to 4) | 0.00 |
| Sud Kivu | 0 | 0 (0 to 0) | 0 (0 to 0) | n/a |
| Sud Ubangi | 0 | 0 (0 to 0) | 0 (0 to 1) | n/a |
| Tshopo | 6.5 | 3 (0 to 5.05) | 4 (0.95 to 18) | 0.62 |

| check | status |
| --- | --- |
| Convergence | N/A |
| Posterior predictive checks | N/A |
| Forecast checks | WARN |
| Hub validation | PASS |
| Data coherence | PASS |

This round in our docs: https://samabbott.co.uk/bdbv-hub-modelling/submission/rounds/2026-12-26/

<details><summary>Details</summary>

**National (`CD`) by week**

| week ending | median | 90% interval |
| --- | --- | --- |
| 2026-12-05 | 494 | 466 to 548 |
| 2026-12-12 | 424 | 376 to 496 |
| 2026-12-19 | 410 | 286 to 492 |
| 2026-12-26 | 410 | 286 to 536 |
| 2027-01-02 | 382 | 237 to 527 |
| 2027-01-09 | 372 | 143 to 539 |
| 2027-01-16 | 321 | 168 to 725 |

**Forecast checks**

- WARN zones: 519 zones; 4481 province sample-weeks differ from the sum of their zones
- WARN baseline: CD-HU: median 25.5 against random walk baseline 102 over 2027-01-02 to 2027-01-16 (ratio 0.284) (and 3 more)
- WARN previous: CD-NU: median 2 against last week's submission 13 over 2026-11-14 to 2027-01-09 (ratio 0.389)
- Passed: schema, values, samples, coverage, bounds, plausible, growth, observed.

</details>

This was opened by a bot. Please ping @seabbs for any questions.
