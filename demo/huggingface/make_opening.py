"""Make `opening.csv`, the result that the Space opens on.

A ZeroGPU Space runs the models only when a visitor asks, so its first plot
is made here, on the CPU, with the fine-tuned Tiny and the random walk
nowcast. Run again whenever the model's pin changes.
"""

import pandas as pd

import app
import baseline
import model
import triangle


def main() -> None:
    """Run the first example at its opening dates and write the results."""
    first = next(iter(app.EXAMPLES.values()))
    dates = app.OPENING[first]
    tris = [triangle.read(app.example(first), date=d) for d in dates]
    ran = {
        "ours": model.forecast(tris, 14, "tiny"),
        "simple": [baseline.forecast(t, 14) for t in tris],
    }
    rows = pd.concat(
        t.assign(model=name, nowcast_date=date)
        for name, tables in ran.items()
        for date, t in zip(dates, tables, strict=True)
    )
    pin = model.CHECKPOINTS["tiny"]
    app.OPENED.write_text(
        f"# {pin.repo} {pin.revision}\n"
        + rows.to_csv(index=False, float_format="%.4f", date_format="%Y-%m-%d")
    )


if __name__ == "__main__":
    main()
