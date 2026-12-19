# Haut Uele fixture

`daily.csv` holds Haut Uele's (`CD-HU`) rows of the tidy daily table (`data/daily.csv`, `bdbvhub data`) for every release up to 2026-11-22.
The delay tests read it for the newest week at that release, whose days first show few cases.
The data are the BDBV Modeling Hub's, as in `tests/fixtures/data/`.

It was cut from the tidy table built on 2026-12-19:

```sh
awk -F, 'NR==1 || ($2=="CD-HU" && $1<="2026-11-22")' data/daily.csv > tests/fixtures/haut-uele/daily.csv
```
