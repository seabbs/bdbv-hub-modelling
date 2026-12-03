"""Training blocks total places in the regions the simulation drew."""

import pandas as pd

PLACES = [f"P{i:02d}" for i in range(1, 7)]
REGION = [1, 2, 1, 2, 3, 3]


def _write(tmp_path, place_rt, place_region):
    """One simulation of six places, two draws; returns its id."""
    simulation = "7001-0001"
    rows = [
        (
            f"{simulation}-{draw}",
            place,
            onset.date().isoformat(),
            (onset + pd.Timedelta(days=d)).date().isoformat(),
            i + draw,
        )
        for draw in (1, 2)
        for i, place in enumerate(PLACES, 1)
        for onset in pd.date_range("2026-01-03", periods=120)
        for d in (0, 2, 6)
    ]
    pd.DataFrame(
        rows,
        columns=[
            "outbreak",
            "location",
            "reference_date",
            "report_date",
            "count",
        ],
    ).to_csv(tmp_path / "counts-7001.csv.gz", index=False)
    pd.DataFrame(
        {
            "outbreak": [simulation],
            "n_places": [len(PLACES)],
            "n_ages": [1],
            "max_delay": [28],
            "place_rt": [place_rt],
            "place_region": [place_region],
        }
    ).to_csv(tmp_path / "settings-7001.csv", index=False)
    return simulation


def _grouping(blocks):
    """Each place's region in the blocks, failing on two for one place."""
    seen: dict[str, str] = {}
    for b in blocks:
        for name in b["places"]:
            if "-" not in name:
                continue
            region, place = name.split("-")
            assert seen.setdefault(place, region) == region
    return seen


def _cut(tmp_path, simulation, seed):
    from nowcastfoundation.finetune.stream import cut

    return [b for _, b in cut(tmp_path, [simulation], seed, 64)]


def test_blocks_group_places_by_the_simulated_regions(tmp_path):
    # Every simulation with regions, nested place R or not.
    for place_rt in ("nested", "shared"):
        simulation = _write(tmp_path, place_rt, ";".join(map(str, REGION)))
        for seed in (1, 2, 3):
            grouping = _grouping(_cut(tmp_path, simulation, seed))
            assert grouping
            for place, region in grouping.items():
                assert region == f"R{REGION[PLACES.index(place)]}"


def test_a_simulation_without_its_regions_has_one_grouping(tmp_path):
    # Independent strata record their first stratum's values, so no region
    # per place: every draw and pass takes one seeded grouping.
    from nowcastfoundation.finetune.chronos import simulation_regions

    simulation = _write(tmp_path, "independent", 1)
    row = pd.read_csv(tmp_path / "settings-7001.csv").iloc[0]
    nest = simulation_regions(row, simulation)
    assert set(nest) == set(PLACES)
    assert 2 <= len({v.split("-")[0] for v in nest.values()}) <= 3
    assert simulation_regions(row, simulation) == nest
    for seed in (1, 2, 3):
        grouping = _grouping(_cut(tmp_path, simulation, seed))
        assert grouping
        for place, region in grouping.items():
            assert nest[place] == f"{region}-{place}"
    others = {
        tuple(sorted(simulation_regions(row, f"7001-{i:04d}").items()))
        for i in range(2, 12)
    }
    assert len(others) > 1
