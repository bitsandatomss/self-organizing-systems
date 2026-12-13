"""Standalone tables for comparing held-out families."""

from html import escape


def table(frame):
    return frame.to_html(border=0, classes="results", float_format=lambda x: f"{x:.4f}")


def write_report(path, c, summary, curves, by_seed):
    parts = [
        STYLE,
        f"""<main><small>PAS &nbsp; / &nbsp; TRANSFER STUDY</small>
    <h1>Does collective order transfer?</h1>
    <p>Each fold removes one family from source training. Forecast the next {c.horizon} steps
    of global order from {c.window} observed frames. Order is the length of the average
    unit phase vector, from 0 to 1. For binary Life this is the absolute imbalance between live and dead cells.</p>
    <p>{c.repeats} seed(s) · 3 regimes per family · {c.test} test paths per regime and size per seed.
    Lower mean absolute error is better. Each row weights all three regimes equally.</p>
    <nav><a href="#test">Original size</a> <a href="#large">Larger systems</a>
    <a href="#bands">Uncertainty</a></nav>
    <section><b>Before seeing target examples</b><p>Persistence repeats the last order.
    Cycle 2 repeats the last pair. Frozen predicts changes using a forest trained on other families.</p>
    <b>After {c.adapt} labeled paths per target regime</b><p>Drift adds the mean observed change to persistence.
    Local trains a fresh forest. Adapted corrects the frozen model’s average error at each lead.</p></section>""",
    ]
    for size, title in [("test", "Original size"), ("large", "Larger systems")]:
        s = summary[summary["size"] == size]
        grid = s.pivot(index="family", columns="method", values="mae")
        parts.append(f'<h2 id="{size}">{title}</h2>')
        parts.append(
            "<p>"
            + (
                "16 × 16 lattices and 64 moving agents."
                if size == "test"
                else "24 × 24 lattices and 144 moving agents. All models and calibration radii remain frozen."
            )
            + "</p>"
        )
        parts.append(table(grid[["persistence", "cycle2", "frozen", "drift", "local", "adapted"]]))
        delta = (
            by_seed[by_seed["size"] == size].set_index(["family", "seed"]).filter(like="_minus_")
        )
        delta.columns = [label.replace("_minus_", " − ") for label in delta.columns]
        parts.append(
            "<details><summary>Paired differences by seed · negative favors the first method</summary>"
            + table(delta)
            + "</details>"
        )
        subset = curves[curves["size"] == size]
        regimes = subset.pivot_table(index=["family", "regime"], columns="method", values="mae")
        parts.append("<details><summary>All regimes</summary>" + table(regimes) + "</details>")
        for family in grid.index:
            leads = subset[subset.family == family].pivot_table(
                index="lead", columns="method", values="mae"
            )
            parts.append(
                f"<details><summary>{escape(family.title())} · error by forecast step</summary>"
                + table(leads)
                + "</details>"
            )
    parts.append(f"""<h2 id="bands">Can uncertainty transfer?</h2>
    <p>Frozen forecasts only. Source uses pooled calibration from the three training families.
    Target uses {c.calibration} independent original-size paths per target regime.
    Coverage counts entire paths inside the band. The nominal target is {1 - c.alpha:.0%}.
    Compare coverage alongside radius. Only matched target calibration has the usual
    within-regime exchangeability assumption.</p>""")
    bands = summary[summary.method == "frozen"].set_index(["size", "family"])[
        ["source_radius", "source_covered", "radius", "covered"]
    ]
    bands.columns = ["Source radius", "Source coverage", "Target radius", "Target coverage"]
    parts.append(table(bands))
    parts.append("""<p>Global order does not identify geometry, structures or individual trajectories.
    A homogeneous empty lattice has order one. For moving agents, future noise is unknown.
    All results are empirical and specific to these regimes.</p></main></html>""")
    (path / "report.html").write_text("".join(parts), encoding="utf8")


STYLE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Collective order · Transfer study</title><style>
body{margin:0;background:#f3f5f2;color:#172f34;font:16px/1.55 system-ui}
main{max-width:1020px;margin:auto;padding:5vw 4vw}h1{font-size:clamp(34px,5vw,60px);line-height:1.08;letter-spacing:-.05em}
p{max-width:80ch;color:#385459}small,a,summary{color:#006756;font-weight:650}
nav{display:flex;gap:22px;flex-wrap:wrap}h2{margin-top:48px}
section,details{background:white;padding:16px 20px;border-radius:10px;margin:12px 0;overflow:auto}
table{background:white;width:100%;font-size:15px;font-variant-numeric:tabular-nums;border-collapse:collapse;display:block;overflow:auto}
tbody,thead{width:100%}td,th{padding:10px 16px;border-bottom:1px solid #e4eae6;text-align:right;min-width:80px}
thead{background:#173e42;color:white}summary{cursor:pointer}tr:hover td{background:#ddf6ed}
</style>"""
