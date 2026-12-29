<!-- bdbv-submission:seabbs-foundation:2027-01-02 -->
Submission of `seabbs-foundation` for 2027-01-02, from data as of 2026-12-27, for 546 locations.

Signed off by Sam Abbott (@seabbs).

Model: fine-tuned Chronos-3 (`foundation`).

Forecast: read from the fit store, the `foundation` forecast at 2026-12-27 (key `45be613f4b50ee56`, made at `9ab8721`, fit store version `1cafa8e`).

Checkpoint: Chronos-3 base, release `foundation-hub-submission-2027-01-02` of seabbs/bdbv-hub-modelling, settings hash `slots-3865df1f1dcd`, adapter SHA-256 `428116d5d982`.

Copula: rho 0.02, s 0.00 from 8 earlier releases, fitted with the stored forecast.

![Nowcast and forecast for 2027-01-02](https://raw.githubusercontent.com/seabbs-bot/BDBV-Modeling-Hub/28813b6c7c2dbb89c529e3f6ab4cb0f9512c708a/plots/seabbs-foundation/2027-01-02/52594601906.png)

|  | reported, mean of last 2 complete weeks | nowcast, week ending 2026-12-26 | forecast, week ending 2027-01-02 | forecast / reported |
| --- | --- | --- | --- | --- |
| DRC | 499 | 542 (450 to 676) | 570 (392 to 781) | 1.14 |
| Bas Uele | 0 | 0 (0 to 2) | 0 (0 to 2) | n/a |
| Haut Uele | 27 | 5 (1 to 19) | 6 (1 to 21.1) | 0.22 |
| Ituri | 217 | 124 (91.8 to 168) | 126 (72.9 to 206) | 0.58 |
| Nord Kivu | 248 | 436 (299 to 625) | 584 (321 to 1.25e+03) | 2.35 |
| Nord Ubangi | 1 | 0 (0 to 3) | 0 (0 to 3.05) | 0.00 |
| Sud Kivu | 0 | 0 (0 to 0) | 0 (0 to 0) | n/a |
| Sud Ubangi | 0 | 0 (0 to 0) | 0 (0 to 1) | n/a |
| Tshopo | 6 | 3 (2 to 7.05) | 3 (0 to 9.05) | 0.50 |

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
| 2026-12-12 | 460 | 422 to 529 |
| 2026-12-19 | 502 | 449 to 587 |
| 2026-12-26 | 542 | 450 to 676 |
| 2027-01-02 | 570 | 392 to 781 |
| 2027-01-09 | 596 | 409 to 1.01e+03 |
| 2027-01-16 | 613 | 278 to 3.25e+03 |
| 2027-01-23 | 553 | 358 to 1.98e+03 |

**Forecast checks**

- WARN zones: 519 zones; 4348 province sample-weeks differ from the sum of their zones
- WARN bounds: CD: 95th centile 3.25e+03 is 5.45 times the bound base 596 (and 4 more)
- WARN baseline: CD-IT-18: median 0 against random walk baseline 11 over 2027-01-09 to 2027-01-23 (ratio 0.312) (and 2 more)
- WARN previous: CD-NK-03: median 1738 against last week's submission 668 over 2026-11-21 to 2027-01-16 (ratio 2.59) (and 2 more)
- Passed: schema, values, samples, coverage, plausible, growth, observed.

</details>

This was opened by a bot. Please ping @seabbs for any questions.
