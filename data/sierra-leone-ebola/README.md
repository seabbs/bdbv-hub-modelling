# Sierra Leone Ebola line list

`sierra_leone_ebola_data.csv` is the line list of 8,358 confirmed Ebola virus disease cases in Sierra Leone collated by Fang et al. (2016).
Symptom onsets run from 18 May 2014 to 6 September 2015 and sample tests from 23 May 2014 to 13 September 2015.
The real-data fine-tune and the simulation reports' delay reference read it from here.

## Citation

If you use these data, cite the original paper:

> Fang L-Q, Yang Y, Jiang J-F, Yao H-W, Kargbo D, Li X-L, Jiang B-G, Kargbo B, Tong Y-G, Wang Y-W, Liu K, Kamara A, Dafae F, Kanu A, Jiang R-R, Sun Y, Sun R-X, Chen W-J, Ma M-J, Dean NE, Thomas H, Longini IM, Halloran ME, Cao W-C.
> Transmission dynamics of Ebola virus disease and intervention effectiveness in Sierra Leone.
> *Proceedings of the National Academy of Sciences*. 2016;113(16):4488-4493.
> [doi:10.1073/pnas.1518587113](https://doi.org/10.1073/pnas.1518587113)

## Source

The data are from the paper's supplementary information.
This file is `sierra_leone_ebola_data` of the epidist R package ([epinowcast/epidist](https://github.com/epinowcast/epidist), `data/sierra_leone_ebola_data.rda` at commit `acbdfb2cb2935ad7d9fe4b8334b94f3f491097f3`), written as CSV.
epidist drops the redacted names and spells out the sexes.

It was read without R, with [rdata](https://pypi.org/project/rdata/) 1.1.0 and pandas 3.1.2:

```python
import csv

import pandas as pd
import rdata

d = rdata.read_rda("sierra_leone_ebola_data.rda")["sierra_leone_ebola_data"]
epoch = pd.Timestamp("1970-01-01")
for col in ("date_of_symptom_onset", "date_of_sample_tested"):
    days = pd.to_timedelta(d[col], "D")
    d[col] = (epoch + days).dt.strftime("%Y-%m-%d")


def age(x):
    if pd.isna(x):
        return ""
    return str(int(x)) if x == int(x) else repr(float(x))


cols = [
    "id",
    "age",
    "sex",
    "date_of_symptom_onset",
    "date_of_sample_tested",
    "district",
    "chiefdom",
]
with open("sierra_leone_ebola_data.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(cols)
    for r in d.sort_values("id").itertuples(index=False):
        w.writerow(
            [
                int(r.id),
                age(r.age),
                "" if pd.isna(r.sex) else r.sex,
                r.date_of_symptom_onset,
                r.date_of_sample_tested,
                r.district,
                r.chiefdom,
            ]
        )
```

## Licence

Crossref lists the article under the [PNAS standard user licence](http://www.pnas.org/preview_site/misc/userlicense.xhtml), not an open licence.
No separate licence is given for the supplementary data, so the terms of the original are unclear.
epidist redistributes the rows under its MIT licence (copyright 2022-2026 epidist authors) and asks users to cite the paper.
They are redistributed here on the same terms; see [LICENSE](LICENSE).
Check the PNAS terms before reuse beyond this project.

## Columns

| Column | Holds |
|---|---|
| `id` | Case number |
| `age` | Age in years, blank if unknown |
| `sex` | `Female`, `Male` or blank if unknown |
| `date_of_symptom_onset` | Onset date (ISO) |
| `date_of_sample_tested` | Sample test date (ISO) |
| `district` | District (14) |
| `chiefdom` | Chiefdom within the district |

## Checksum

SHA-256 `c3e91b3ca90245fc55da04524976ac2b66fda1995ff476b173d23cdff159f249`, recorded as `sha256` in `[realdata_sierra_leone]` of `packages/nowcastfoundation/config/finetune.toml`.
`bdbvhub.sierra_leone_blocks` and `workflow/scripts/sim_report.py delays` check the file against it before reading.

## Use

`bdbvhub.sierra_leone_blocks` reads the file (`load_linelist`), takes the sample test date as the report date and cuts the real-data training and validation blocks (workflow rule `realdata_blocks_sierra_leone`).
`workflow/scripts/sim_report.py delays` compares the simulated reporting delays with its onset to test delays by district (rule `delay_reference`).
