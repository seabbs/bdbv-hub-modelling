<!-- bdbv-submission:seabbs-rwnowcast:2026-12-12 -->
Submission of `seabbs-rwnowcast` for 2026-12-12, from data as of 2026-12-06, for 546 locations.

Signed off by Sam Abbott (@seabbs).

Model: random walk on a nowcast (`randomwalknowcast`).

Forecast: read from the fit store, the `randomwalknowcast` forecast at 2026-12-06 (key `a1fcb82d743ed6ee`, made at `9dfce8b`, fit store version `2c413d2`).

![Nowcast and forecast for 2026-12-12](https://raw.githubusercontent.com/seabbs-bot/BDBV-Modeling-Hub/89063a65e9274d8ce5873e6dd1e19293fd1b7438/plots/seabbs-rwnowcast/2026-12-12/48160510228.png)

|  | reported, mean of last 2 complete weeks | nowcast, week ending 2026-12-05 | forecast, week ending 2026-12-12 | forecast / reported |
| --- | --- | --- | --- | --- |
| DRC | 473 | 431 (254 to 791) | 426 (240 to 868) | 0.90 |
| Bas Uele | 0 | 0 (0 to 0) | 0 (0 to 0) | n/a |
| Haut Uele | 32.5 | 4 (1 to 14) | 3.5 (0 to 13) | 0.11 |
| Ituri | 238 | 191 (129 to 277) | 192 (114 to 308) | 0.81 |
| Nord Kivu | 194 | 203 (83.8 to 558) | 203 (85 to 628) | 1.04 |
| Nord Ubangi | 1 | 1 (0 to 3) | 1 (0 to 2) | 1.00 |
| Sud Kivu | 0 | 0 (0 to 0) | 0 (0 to 0) | n/a |
| Sud Ubangi | 0 | 0 (0 to 0) | 0 (0 to 0) | n/a |
| Tshopo | 7 | 2 (0 to 6) | 1.5 (0 to 8) | 0.21 |

| check | status |
| --- | --- |
| Convergence | N/A |
| Posterior predictive checks | N/A |
| Forecast checks | WARN |
| Hub validation | PASS |
| Data coherence | PASS |

This round in our docs: https://samabbott.co.uk/bdbv-hub-modelling/submission/rounds/2026-12-12/

<details><summary>Details</summary>

**National (`CD`) by week**

| week ending | median | 90% interval |
| --- | --- | --- |
| 2026-11-21 | 538 | 505 to 591 |
| 2026-11-28 | 512 | 416 to 635 |
| 2026-12-05 | 431 | 254 to 791 |
| 2026-12-12 | 426 | 240 to 868 |
| 2026-12-19 | 408 | 210 to 897 |
| 2026-12-26 | 396 | 205 to 884 |
| 2027-01-02 | 419 | 217 to 980 |

**Forecast checks**

- WARN zones: 519 zones; 5350 province sample-weeks differ from the sum of their zones
- WARN bounds: CD-NK-29: 95th centile 168 is 6.73 times the bound base 25
- WARN previous: CD-HU: median 180 against last week's submission 366 over 2026-10-31 to 2026-12-26 (ratio 0.499) (and 6 more)
- Passed: schema, values, samples, coverage, national_sum, plausible, growth, observed.

</details>

This was opened by a bot. Please ping @seabbs for any questions.
