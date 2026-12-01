<!-- bdbv-submission:seabbs-rwnowcast:2026-12-05 -->
Submission of `seabbs-rwnowcast` for 2026-12-05, from data as of 2026-11-29, for 546 locations.

Signed off by Sam Abbott (@seabbs).

Model: random walk on a nowcast (`randomwalknowcast`).

Forecast: `randomwalknowcast` forecast from commit `5b77610` (key `a53840bf52c1d56a`, made 2026-12-01T16:52:49+00:00); current code key `76e6584c21f47664`, which the fit store lacks (fit store version `29efa9a`).

![Nowcast and forecast for 2026-12-05](https://raw.githubusercontent.com/seabbs-bot/BDBV-Modeling-Hub/9a526b902174518b9a1238a639d7b2b5167dbae1/plots/seabbs-rwnowcast/2026-12-05/46754540011.png)

|  | reported, mean of last 2 complete weeks | nowcast, week ending 2026-11-28 | forecast, week ending 2026-12-05 | forecast / reported |
| --- | --- | --- | --- | --- |
| DRC | 512 | 557 (346 to 906) | 564 (310 to 977) | 1.10 |
| Bas Uele | 0 | 1 (0 to 3) | 1 (0 to 4) | n/a |
| Haut Uele | 26 | 23.5 (11 to 60.1) | 23 (8 to 62.3) | 0.88 |
| Ituri | 257 | 320 (190 to 427) | 314 (182 to 507) | 1.22 |
| Nord Kivu | 214 | 172 (56.9 to 501) | 182 (66.7 to 567) | 0.85 |
| Nord Ubangi | 2.5 | 1 (0 to 3) | 1 (0 to 3) | 0.40 |
| Sud Kivu | 0 | 0 (0 to 0) | 0 (0 to 0) | n/a |
| Sud Ubangi | 0 | 0 (0 to 2) | 0 (0 to 1) | n/a |
| Tshopo | 11.5 | 12 (3 to 29) | 12 (3 to 31.1) | 1.04 |

| check | status |
| --- | --- |
| Convergence | N/A |
| Posterior predictive checks | N/A |
| Forecast checks | WARN |
| Hub validation | PASS |
| Data coherence | PASS |

This round in our docs: https://samabbott.co.uk/bdbv-hub-modelling/submission/rounds/2026-12-05/

<details><summary>Details</summary>

**National (`CD`) by week**

| week ending | median | 90% interval |
| --- | --- | --- |
| 2026-11-14 | 536 | 493 to 596 |
| 2026-11-21 | 566 | 484 to 727 |
| 2026-11-28 | 557 | 346 to 906 |
| 2026-12-05 | 564 | 310 to 977 |
| 2026-12-12 | 566 | 311 to 942 |
| 2026-12-19 | 572 | 302 to 1.19e+03 |
| 2026-12-26 | 569 | 270 to 1.07e+03 |

**Forecast checks**

- WARN zones: 519 zones; 5897 province sample-weeks differ from the sum of their zones
- WARN bounds: CD-IT-21: 95th centile 259 is 9.6 times the bound base 27 (and 1 more)
- WARN previous: CD-BU: median 7 against last week's submission 0 over 2026-10-24 to 2026-12-19 (ratio 2.4) (and 8 more)
- Passed: schema, values, samples, coverage, national_sum, plausible, growth, observed.

</details>

This was opened by a bot. Please ping @seabbs for any questions.
