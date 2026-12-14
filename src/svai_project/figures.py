"""Report figures: one panel, one message each, from the CSV files in results/ (no verifier is run).

  Q1  q1_score_change          how much the score changes when a person becomes African-American
  Q2  q2_violations_by_juv     P3 violations against the largest juvenile count, and where the data end
      q2_real_people           score change with one more prior on real people
  Q3  q3_encoding              cells verified on P3 with the shared input vs two passes
      q3_incomplete_vs_complete  share of cells each method resolves, small vs large cells
      q3_complete_methods      verified / falsified / unknown of the complete methods
  Q4  q4_fpr_by_group          false positive rate per race group, fS vs fB
      q4_race_proxies          correlation of each feature with race

Each figure is written as PDF (for the report) and PNG to results/figures/. Two tables replace
figures, as CSV and Markdown in results/tables/:
  q1_flips       people whose decision flips when only race changes, per network and group
  q2_violations  P3 violations: whole domain, plausible, extrapolated, real people
matplotlib is not a project dependency, so run it with:
    uv run --with matplotlib python -m svai_project.figures
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

RESULTS = Path(__file__).resolve().parents[2] / "results"
OUT = RESULTS / "figures"

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
AA, CAU = "#257de0", "#f47230"  # race groups: categorical slots 1 and 2
NET_COLOR = {"fS": "#257de0", "fB": "#00b894"}  # the two networks: slots 1 and 3
# Outcomes are states; "falsified" is also hatched, so it never relies on hue alone.
STATUS = {"verified": "#0aac23", "falsified": "#dc3c3d", "unknown": "#c8c8c8"}
STATUS_LABEL = {"verified": "verified", "falsified": "falsified", "unknown": "unknown / timeout"}
HATCH = {"falsified": "///"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.labelsize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "figure.dpi": 200, "savefig.bbox": "tight", "pdf.fonttype": 42,
    "hatch.color": "white", "hatch.linewidth": 0.8, "legend.frameon": False,
})
SIZE = (4.2, 2.6)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote {OUT / name}.pdf/.png")


def bar_labels(ax, bars, fmt) -> None:
    for b in bars:
        ax.annotate(fmt(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8)


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / name)


# --- Q1 ----------------------------------------------------------------------------------------
def q1_score_change() -> None:
    d = read("people.csv").fS_d
    fig, ax = plt.subplots(figsize=SIZE)
    bins = np.linspace(-1, 1.75, 45)
    ax.hist(d[d < 0], bins=bins, color=CAU, edgecolor="white", lw=0.4, label=f"lower ({(d < 0).mean():.0%})")
    ax.hist(d[d >= 0], bins=bins, color=AA, edgecolor="white", lw=0.4, label=f"higher ({(d >= 0).mean():.0%})")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("change of the fS score (logit) when race becomes African-American")
    ax.set_ylabel("people")
    ax.legend(title="score as African-American", loc="upper right", title_fontsize=8)
    ax.set_title("For most people the score rises as African-American")
    save(fig, "q1_score_change")


# --- Q2 ----------------------------------------------------------------------------------------
def q2_violations_by_juv() -> None:
    j = read("p3_by_juv.csv")
    fig, ax = plt.subplots(figsize=SIZE)
    for net in ("fS", "fB"):
        ax.plot(j.juv_max, j[f"{net}_p3_viol"].clip(lower=0.8), marker="o", ms=3.5, lw=1.8,
                color=NET_COLOR[net], label=net)
    ax.axvspan(2.5, j.juv_max.max() + 0.5, color=GRID, alpha=0.6, lw=0)
    ax.text(2.7, 2e5, "beyond 99% of the data", fontsize=8, color=INK2, va="center")
    ax.set_yscale("log")
    ax.set_ylim(0.8, 1e6)
    ax.set_xlim(-0.5, j.juv_max.max() + 0.5)
    ax.set_xlabel("largest juvenile count of the profile")
    ax.set_ylabel("profiles violating P3")
    ax.legend(loc="center right")
    ax.set_title("fB breaks monotonicity mostly far from the data")
    save(fig, "q2_violations_by_juv")


def q2_real_people() -> None:
    p = read("people.csv")
    fig, ax = plt.subplots(figsize=SIZE)
    bins = np.linspace(0, 0.6, 25)
    for net in ("fS", "fB"):
        ax.hist(p[f"{net}_gM"].dropna(), bins=bins, histtype="step", lw=1.8, color=NET_COLOR[net],
                label=f"{net} (min {p[f'{net}_gM'].min():+.3f})")
    ax.axvspan(-0.2, 0, color="#fdeaea", lw=0)
    ax.text(-0.1, 0.5, "violation\nzone", transform=ax.get_xaxis_transform(), ha="center", va="center",
            fontsize=8, color="#dc3c3d")
    ax.set_xlim(-0.2, 0.62)
    ax.set_ylim(0, 950)
    ax.set_xlabel("change of the score (logit) with one more prior")
    ax.set_ylabel("people")
    ax.legend(loc="upper right")
    ax.set_title("On real people one more prior always raises the score")
    save(fig, "q2_real_people")


# --- Q3 ----------------------------------------------------------------------------------------
LIRPA = [("IBP", "IBP"), ("CROWN", "CROWN"), ("alpha-CROWN", "α-CROWN")]


def q3_encoding() -> None:
    o = read("outcomes.csv")
    o = o[o.prop == "P3"]
    fig, ax = plt.subplots(figsize=SIZE)
    x = np.arange(len(LIRPA))
    w = 0.36
    for k, (enc, label, hatch) in enumerate((("shared", "shared input", ""), ("two-pass", "two passes", "////"))):
        vals = [o[(o.method == m) & (o.encoding == enc)].verified.sum() for m, _ in LIRPA]
        bars = ax.bar(x + (k - 0.5) * w, vals, w * 0.92, color=AA if enc == "shared" else "white",
                      edgecolor=AA, lw=1.2, hatch=hatch, label=label)
        bar_labels(ax, bars, lambda v: f"{int(v)}")
    true = int(o[o.method == "MILP"].cells.sum() - o[o.method == "MILP"].unsafe_cells.sum())
    ax.axhline(true, color=INK2, ls=":", lw=1)
    ax.text(len(LIRPA) - 0.5, true, f"{true} true cells", ha="right", va="bottom", fontsize=8, color=INK2)
    ax.set_xticks(x, [lbl for _, lbl in LIRPA])
    ax.set_ylim(0, 200)
    ax.set_ylabel("cells verified (of 200)")
    ax.legend(loc="upper left")
    ax.set_title("With two passes no cell is verified (P3)")
    save(fig, "q3_encoding")


def q3_incomplete_vs_complete() -> None:
    methods = [("IBP", "IBP"), ("CROWN", "CROWN"), ("alpha-CROWN", "α-CROWN"),
               ("MILP", "MILP"), ("abcrown", "α,β-CROWN"), ("split-CROWN", "split")]
    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    x = np.arange(len(methods))
    w = 0.36
    for k, (sfx, label, color) in enumerate((("", "small cells (2-D)", AA), ("_juv", "large cells", CAU))):
        o = read(f"outcomes{sfx}.csv")
        o = o[(o.prop == "P3") & (o.encoding == "shared")]
        vals = []
        for m, _ in methods:
            r = o[o.method == m]
            vals.append(100 * (r.verified.sum() + r.falsified.sum()) / r.cells.sum())
        bars = ax.bar(x + (k - 0.5) * w, vals, w * 0.92, color=color, label=label)
        bar_labels(ax, bars, lambda v: f"{v:.0f}")
    ax.axvline(2.5, color=INK2, ls=":", lw=1)
    ax.text(1, 112, "incomplete", ha="center", fontsize=8, color=INK2)
    ax.text(4, 112, "complete", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(x, [lbl for _, lbl in methods])
    ax.set_ylim(0, 120)
    ax.set_ylabel("cells answered (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.38), ncol=2)
    ax.set_title("On large cells only the complete methods answer (P3)")
    save(fig, "q3_incomplete_vs_complete")


def q3_complete_methods() -> None:
    o = read("outcomes_juv.csv")
    o = o[o.prop == "P3"]
    methods = [("MILP", "MILP"), ("abcrown", "α,β-CROWN"), ("split-CROWN", "split")]
    fig, ax = plt.subplots(figsize=SIZE)
    y = np.arange(len(methods))[::-1]
    left = np.zeros(len(methods))
    for st in ("verified", "falsified", "unknown"):
        vals = np.array([o[o.method == m][st].sum() for m, _ in methods], dtype=float)
        ax.barh(y, vals, 0.6, left=left, color=STATUS[st], hatch=HATCH.get(st, ""), edgecolor="white",
                label=STATUS_LABEL[st])
        for yi, v, l0 in zip(y, vals, left):
            if v >= 4:
                ax.text(l0 + v / 2, yi, f"{int(v)}", ha="center", va="center", fontsize=8,
                        color=INK if st == "unknown" else "white", fontweight="bold")
        left += vals
    truth = o[o.method == "MILP"]
    true, viol = int(truth.cells.sum() - truth.unsafe_cells.sum()), int(truth.unsafe_cells.sum())
    ax.axvline(true, color=INK, ls=":", lw=1)
    ax.set_yticks(y, [lbl for _, lbl in methods])
    ax.set_xlim(0, truth.cells.sum())
    ax.set_xlabel(f"large cells (truth: {true} true, {viol} violated)")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=3)
    ax.set_title("split leaves the fewest cells unanswered (P3)")
    save(fig, "q3_complete_methods")


# --- Q4 ----------------------------------------------------------------------------------------
def q4_fpr_by_group() -> None:
    p = read("proxy.csv")
    fig, ax = plt.subplots(figsize=SIZE)
    x = np.arange(2)
    w = 0.36
    for k, (g, color) in enumerate((("African-American", AA), ("Caucasian", CAU))):
        vals = [100 * p[(p.net == n) & (p.group == g)].fpr.iloc[0] for n in ("fS", "fB")]
        bars = ax.bar(x + (k - 0.5) * w, vals, w * 0.92, color=color, label=g)
        bar_labels(ax, bars, lambda v: f"{v:.0f}%")
    ax.set_xticks(x, ["fS", "fB (race-blind)"])
    ax.set_ylabel("false positive rate (%)")
    ax.set_ylim(0, 60)
    ax.legend(loc="upper right")
    ax.set_title("A race-blind network keeps the gap in false positives")
    save(fig, "q4_fpr_by_group")


def q4_race_proxies() -> None:
    f = read("data_features.csv")
    f = f[f.feature != "race"].assign(abs_corr=lambda d: d.corr_race.abs()).sort_values("abs_corr")
    names = {"age": "age", "sex": "sex", "priors_count": "priors count", "juv_fel_count": "juvenile felonies",
             "juv_misd_count": "juvenile misdemeanors", "juv_other_count": "other juvenile counts",
             "c_charge_degree": "felony charge"}
    fig, ax = plt.subplots(figsize=SIZE)
    colors = [AA if v > 0 else CAU for v in f.corr_race]
    ax.barh([names[n] for n in f.feature], f.corr_race, color=colors, height=0.6)
    for yi, v in enumerate(f.corr_race):
        ax.text(v + (0.008 if v >= 0 else -0.008), yi, f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlim(-0.3, 0.3)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("correlation with race (+ = African-American)")
    ax.set_title("Age and priors carry information on race")
    save(fig, "q4_race_proxies")


FIGURES = [q1_score_change, q2_violations_by_juv, q2_real_people, q3_encoding, q3_incomplete_vs_complete, q3_complete_methods, q4_fpr_by_group,
           q4_race_proxies]


# --- tables ------------------------------------------------------------------------------------
TABLES = RESULTS / "tables"


def write_table(df: pd.DataFrame, name: str) -> None:
    """CSV and Markdown (to paste in the report) in results/tables/."""
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"{name}.csv", index=False)
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    (TABLES / f"{name}.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {TABLES / name}.csv/.md")


def table_q1_flips() -> None:
    """Q1: people of the data whose decision flips when only race changes, per network and group."""
    p = read("people.csv")
    rows = []
    for net in ("fS", "fB"):
        row = {"network": net}
        for label, m in (("all", p.race >= 0), ("African-American", p.race == 1), ("Caucasian", p.race == 0)):
            k, n = int(p[m][f"{net}_flip"].sum()), int(m.sum())
            row[label] = f"{k:,} / {n:,} ({100 * k / n:.1f}%)"
        rows.append(row)
    write_table(pd.DataFrame(rows), "q1_flips")


def table_q2_violations() -> None:
    """Q2: P3 violations over the whole domain, split into plausible (juvenile counts <= 2) and
    extrapolated profiles, and on the real people of the data."""
    b, p = read("bands.csv"), read("people.csv")
    rows = []
    for net in ("fS", "fB"):
        total, plaus = int(b[f"{net}_p3_viol"].sum()), int(b[f"{net}_p3_viol_plaus"].sum())
        real = int((p[f"{net}_gM"] < -1e-4).sum())
        rows.append({"network": net, "profiles": f"{int(b[f'{net}_p3_n'].sum()):,}", "violations": f"{total:,}",
                     "plausible": f"{plaus:,}", "extrapolated": f"{total - plaus:,}",
                     "real people": f"{real} / {int(p[f'{net}_gM'].notna().sum()):,}"})
    write_table(pd.DataFrame(rows), "q2_violations")


def main() -> None:
    for fig in FIGURES:
        fig()
    table_q1_flips()
    table_q2_violations()


if __name__ == "__main__":
    main()
