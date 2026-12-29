<!-- bdbv-submission:seabbs-rwnowcast:2027-01-02 -->
Submission of `seabbs-rwnowcast` for 2027-01-02, from data as of 2026-12-27, for 546 locations.

Signed off by Sam Abbott (@seabbs).

Model: random walk on a nowcast (`randomwalknowcast`).

Forecast: read from the fit store, the `randomwalknowcast` forecast at 2026-12-27 (key `078f0bd72ec2e014`, made at `9ab8721`, fit store version `1cafa8e`).

![Nowcast and forecast for 2027-01-02](https://raw.githubusercontent.com/seabbs-bot/BDBV-Modeling-Hub/804df09dce7e12988bce5185363285aad4d4703a/plots/seabbs-rwnowcast/2027-01-02/52594601906.png)

|  | reported, mean of last 2 complete weeks | nowcast, week ending 2026-12-26 | forecast, week ending 2027-01-02 | forecast / reported |
| --- | --- | --- | --- | --- |
| DRC | 499 | 548 (360 to 920) | 537 (324 to 941) | 1.08 |
| Bas Uele | 0 | 0 (0 to 0) | 0 (0 to 0) | n/a |
| Haut Uele | 27 | 1 (0 to 5.05) | 0 (0 to 5.05) | 0.00 |
| Ituri | 217 | 109 (72.8 to 168) | 108 (69.3 to 182) | 0.50 |
| Nord Kivu | 248 | 414 (246 to 834) | 428 (228 to 791) | 1.72 |
| Nord Ubangi | 1 | 1 (0 to 4) | 1 (0 to 5) | 1.00 |
| Sud Kivu | 0 | 0 (0 to 0) | 0 (0 to 0) | n/a |
| Sud Ubangi | 0 | 0 (0 to 0) | 0 (0 to 0) | n/a |
| Tshopo | 6 | 9 (3 to 19) | 9 (2 to 24) | 1.50 |

| check | status |
| --- | --- |
| Convergence | N/A |
| Posterior predictive checks | N/A |
| Forecast checks | WARN |
| Hub validation | PASS |
| Data coherence | PASS |

This round in our docs: https://samabbott.co.uk/bdbv-hub-modelling/submission/rounds/2027-01-02/

<details><summary>Details</summary>

**National (`CD`) by week**

| week ending | median | 90% interval |
| --- | --- | --- |
| 2026-12-12 | 486 | 446 to 559 |
| 2026-12-19 | 567 | 479 to 694 |
| 2026-12-26 | 548 | 360 to 920 |
| 2027-01-02 | 537 | 324 to 941 |
| 2027-01-09 | 541 | 306 to 996 |
| 2027-01-16 | 534 | 321 to 1.14e+03 |
| 2027-01-23 | 508 | 304 to 1.23e+03 |

**Forecast checks**

- WARN zones: 519 zones; 5592 province sample-weeks differ from the sum of their zones
- WARN bounds: CD-NK-03: 95th centile 952 is 7.56 times the bound base 126
- WARN previous: CD-HU-11: median 8 against last week's submission 1 over 2026-11-21 to 2027-01-16 (ratio 2.17) (and 8 more)
- Passed: schema, values, samples, coverage, national_sum, plausible, growth, observed.

</details>

This was opened by a bot. Please ping @seabbs for any questions.
