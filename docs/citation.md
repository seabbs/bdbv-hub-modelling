# Citation and licence

How to cite the software and the data, the funding and the licence.
{ .page-subtitle }

## Citing this software

Each subproject has its own citation, with its own authors and abstract: cite the one you used.
The entry below is the repository as a whole ([CITATION.cff](https://github.com/seabbs/bdbv-hub-modelling/blob/main/CITATION.cff), the "Cite this repository" button on GitHub).

```bibtex
@software{holt_bdbv_hub_modelling,
  author = {Holt, Charlotte and Schmid, Nina and Brand, Samuel P. C. and Abbott, Sam},
  title = {Nowcasts and forecasts of the 2026 {Bundibugyo} virus disease outbreak in the {Democratic Republic of the Congo} for the {BDBV} Modeling Hub},
  year = {2026},
  publisher = {Zenodo},
  doi = {10.5281/zenodo.23942616},
  url = {https://doi.org/10.5281/zenodo.23942616}
}
```

## Each subproject

<!-- subproject citations -->

## Archived results

Each submitted round has a [GitHub release](https://github.com/seabbs/bdbv-hub-modelling/releases), `round-<reference date>`, at the commit it was submitted from.
Once every stored fit at the round's hub release is of the current code, the Pages build adds every model's results to it: each model's forecast in the hub's format for the country, provinces and health zones, the scores, the fit summaries, the data and the rendered site.
Zenodo archives each release with a DOI.
A model added to a released round later, such as one submitted outside CI, is added to the release's notes and assets on GitHub.
The Zenodo version keeps the release as first published.
The Zenodo copy holds the code only.
The results are on the GitHub release.

## Citing the data

The data come from the [BDBV Modeling Hub](https://github.com/InsightNet-US/BDBV-Modeling-Hub).
Credit them as the hub asks.
The surveillance data are from the Institut National de Santé Publique (INSP) and the Incident Management Support Team (IMST), Democratic Republic of the Congo.
They are processed by the Atlantic Coast Center for Infectious Disease Dynamics and Analytics (ACCIDDA) and the Kinshasa School of Public Health, University of Kinshasa.

## Funding

This study is funded by the National Institute for Health and Care Research (NIHR) Health Protection Research Unit in Health Analytics & Modelling, a partnership between the UK Health Security Agency, Imperial College London and the London School of Hygiene & Tropical Medicine (grant code NIHR207404).
The views expressed are those of the author(s) and not necessarily those of the NIHR, UK Health Security Agency or the Department of Health and Social Care.

## Licence

The code is under the MIT licence.
See [LICENSE](https://github.com/seabbs/bdbv-hub-modelling/blob/main/LICENSE).
The fine-tuned models on the Hugging Face Hub are under Apache-2.0, as Chronos-3 is.
The simulated outbreaks are under CC-BY-4.0.
See [Use the models and data](foundation/index.md#use-the-models-and-data).
