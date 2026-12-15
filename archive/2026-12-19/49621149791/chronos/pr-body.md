<!-- bdbv-submission:seabbs-foundation:2026-12-19 -->
Submission of `seabbs-foundation` for 2026-12-19, from data as of 2026-12-13, for 545 locations.

Signed off by Sam Abbott (@seabbs).

Model: fine-tuned Chronos-2 (`foundation`).

Checkpoint: release `foundation-hub-submission-2026-12-19` of seabbs/bdbv-hub-modelling, adapter SHA-256 `277aecf1908d`.

Copula: rho 0.72, s 0.21 from 7 earlier releases, fitted ahead for this round.

Left out:

- CD-HU-13 left out: 95th centile 1.09e+08 is 5.43e+06 times its bound base 20, over the limit of 100 times

![Nowcast and forecast for 2026-12-19](https://raw.githubusercontent.com/seabbs-bot/BDBV-Modeling-Hub/62d7ef464b6e62c899ffa3b50fb57fb6b3cc6aea/plots/seabbs-foundation/2026-12-19/49621149791.png)

|  | reported, mean of last 2 complete weeks | nowcast, week ending 2026-12-12 | forecast, week ending 2026-12-19 | forecast / reported |
| --- | --- | --- | --- | --- |
| DRC | 480 | 392 (206 to 523) | 380 (155 to 545) | 0.79 |
| Bas Uele | 0 | 0 (0 to 0) | 0 (0 to 1) | n/a |
| Haut Uele | 39 | 13 (1.95 to 38) | 8.5 (0.95 to 36.2) | 0.22 |
| Ituri | 238 | 136 (52.5 to 254) | 120 (37.7 to 291) | 0.51 |
| Nord Kivu | 198 | 288 (177 to 381) | 278 (123 to 425) | 1.40 |
| Nord Ubangi | 0.5 | 0 (0 to 6.05) | 0 (0 to 6.1) | 0.00 |
| Sud Kivu | 0 | 0 (0 to 0) | 0 (0 to 1) | n/a |
| Sud Ubangi | 0 | 0 (0 to 0) | 0 (0 to 0) | n/a |
| Tshopo | 5.5 | 6 (0 to 15) | 5 (0 to 17) | 0.91 |

| check | status |
| --- | --- |
| Convergence | N/A |
| Posterior predictive checks | N/A |
| Forecast checks | WARN |
| Hub validation | PASS |
| Data coherence | PASS |

This round in our docs: https://samabbott.co.uk/bdbv-hub-modelling/submission/rounds/2026-12-19/

<details><summary>Details</summary>

**National (`CD`) by week**

| week ending | median | 90% interval |
| --- | --- | --- |
| 2026-11-28 | 480 | 393 to 548 |
| 2026-12-05 | 410 | 243 to 530 |
| 2026-12-12 | 392 | 206 to 523 |
| 2026-12-19 | 380 | 155 to 545 |
| 2026-12-26 | 376 | 181 to 700 |
| 2027-01-02 | 334 | 43.8 to 582 |
| 2027-01-09 | 290 | 25.9 to 595 |

**Forecast checks**

- WARN coverage: left out past their bounds ['CD-HU-13']
- WARN zones: 518 zones; 3836 province sample-weeks differ from the sum of their zones
- WARN bounds: CD-NK-15: 95th centile 100 is 5.01 times the bound base 20
- WARN plausible: CD-NK-01 2027-01-02: 97.5% quantile 86.1 is over 15 times 5.57, the upper limit of the recent maximum 1 (and 1 more)
- WARN baseline: CD-HU: median 21.5 against random walk baseline 102 over 2026-12-26 to 2027-01-09 (ratio 0.249) (and 5 more)
- WARN previous: CD-IT-05: median 0 against last week's submission 8 over 2026-11-07 to 2027-01-02 (ratio 0.385) (and 6 more)
- Passed: schema, values, samples, growth, observed.

</details>

This was opened by a bot. Please ping @seabbs for any questions.
