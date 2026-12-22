<!-- bdbv-submission:seabbs-rwnowcast:2026-12-26 -->
Submission of `seabbs-rwnowcast` for 2026-12-26, from data as of 2026-12-20, for 546 locations.

Signed off by Sam Abbott (@seabbs).

Model: random walk on a nowcast (`randomwalknowcast`).

Forecast: read from the fit store, the `randomwalknowcast` forecast at 2026-12-20 (key `60465729a6f24723`, made at `2a4a7b3`, fit store version `81668ff`).

![Nowcast and forecast for 2026-12-26](https://raw.githubusercontent.com/seabbs-bot/BDBV-Modeling-Hub/355a7ac2a3d7ae85519558e2b2efc3a32ab64b10/plots/seabbs-rwnowcast/2026-12-26/51187599566.png)

|  | reported, mean of last 2 complete weeks | nowcast, week ending 2026-12-19 | forecast, week ending 2026-12-26 | forecast / reported |
| --- | --- | --- | --- | --- |
| DRC | 508 | 435 (278 to 625) | 434 (260 to 663) | 0.85 |
| Bas Uele | 0 | 0 (0 to 0) | 0 (0 to 0) | n/a |
| Haut Uele | 39.5 | 1 (0 to 5) | 1 (0 to 5) | 0.03 |
| Ituri | 240 | 164 (112 to 238) | 156 (87 to 260) | 0.65 |
| Nord Kivu | 222 | 262 (122 to 396) | 254 (109 to 455) | 1.14 |
| Nord Ubangi | 0.5 | 1 (0 to 3.05) | 1 (0 to 3.05) | 2.00 |
| Sud Kivu | 0 | 0 (0 to 0) | 0 (0 to 0) | n/a |
| Sud Ubangi | 0 | 0 (0 to 0) | 0 (0 to 0) | n/a |
| Tshopo | 6.5 | 2 (0 to 6) | 1.5 (0 to 7) | 0.23 |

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
| 2026-12-05 | 518 | 490 to 566 |
| 2026-12-12 | 446 | 385 to 538 |
| 2026-12-19 | 435 | 278 to 625 |
| 2026-12-26 | 434 | 260 to 663 |
| 2027-01-02 | 428 | 229 to 659 |
| 2027-01-09 | 442 | 227 to 711 |
| 2027-01-16 | 412 | 208 to 756 |

**Forecast checks**

- WARN zones: 519 zones; 5787 province sample-weeks differ from the sum of their zones
- WARN previous: CD-IT-07: median 23 against last week's submission 5 over 2026-11-14 to 2027-01-09 (ratio 2.8) (and 2 more)
- Passed: schema, values, samples, coverage, national_sum, bounds, plausible, growth, observed.

</details>

This was opened by a bot. Please ping @seabbs for any questions.
