<!-- bdbv-submission:seabbs-rwnowcast:2026-12-19 -->
Submission of `seabbs-rwnowcast` for 2026-12-19, from data as of 2026-12-13, for 546 locations.

Signed off by Sam Abbott (@seabbs).

Model: random walk on a nowcast (`randomwalknowcast`).

Forecast: read from the fit store, the `randomwalknowcast` forecast at 2026-12-13 (key `b3a90836b2eb6ec9`, made at `ae3f26f`, fit store version `9f88a92`).

![Nowcast and forecast for 2026-12-19](https://raw.githubusercontent.com/seabbs-bot/BDBV-Modeling-Hub/ee6720d6a40f049ab108d292a4af459dad9e40e7/plots/seabbs-rwnowcast/2026-12-19/49621149791.png)

|  | reported, mean of last 2 complete weeks | nowcast, week ending 2026-12-12 | forecast, week ending 2026-12-19 | forecast / reported |
| --- | --- | --- | --- | --- |
| DRC | 480 | 468 (236 to 798) | 444 (213 to 832) | 0.92 |
| Bas Uele | 0 | 0 (0 to 0) | 0 (0 to 0) | n/a |
| Haut Uele | 39 | 12 (4 to 32.1) | 11.5 (3 to 29.2) | 0.29 |
| Ituri | 238 | 152 (102 to 232) | 152 (92.8 to 249) | 0.64 |
| Nord Kivu | 198 | 270 (77 to 620) | 251 (68.7 to 617) | 1.27 |
| Nord Ubangi | 0.5 | 1 (0 to 3.05) | 1 (0 to 4) | 2.00 |
| Sud Kivu | 0 | 0 (0 to 0) | 0 (0 to 0) | n/a |
| Sud Ubangi | 0 | 0 (0 to 0) | 0 (0 to 0) | n/a |
| Tshopo | 5.5 | 14 (6.95 to 38) | 16 (4.95 to 39) | 2.91 |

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
| 2026-11-28 | 488 | 456 to 551 |
| 2026-12-05 | 548 | 445 to 767 |
| 2026-12-12 | 468 | 236 to 798 |
| 2026-12-19 | 444 | 213 to 832 |
| 2026-12-26 | 448 | 189 to 955 |
| 2027-01-02 | 482 | 191 to 931 |
| 2027-01-09 | 458 | 221 to 1.04e+03 |

**Forecast checks**

- WARN zones: 519 zones; 5698 province sample-weeks differ from the sum of their zones
- WARN previous: CD-IT-18: median 34 against last week's submission 3 over 2026-11-07 to 2027-01-02 (ratio 4.88) (and 4 more)
- Passed: schema, values, samples, coverage, national_sum, bounds, plausible, growth, observed.

</details>

This was opened by a bot. Please ping @seabbs for any questions.
