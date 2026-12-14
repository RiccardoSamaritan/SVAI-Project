# SVAI-Project: fairness and monotonicity verification on COMPAS

## Setup

```bash
# alpha,beta-CROWN (with the auto_LiRPA submodule) in vendor/
git clone --depth 1 --recursive --shallow-submodules \
    https://github.com/Verified-Intelligence/alpha-beta-CROWN.git vendor/alpha-beta-CROWN
uv sync   # Python 3.11, required by alpha,beta-CROWN
```

auto_LiRPA is installed as an editable package from `vendor/alpha-beta-CROWN/auto_LiRPA`.
abcrown is not installed, because its editable install maps `auto_LiRPA` to the
submodule folder and breaks imports. Run it as a script:

```bash
uv run python vendor/alpha-beta-CROWN/complete_verifier/abcrown.py \
    --config <config.yaml> --onnx_path <net.onnx> --vnnlib_path <prop.vnnlib>
```

CPU config with input split: [configs/abcrown_cpu.yaml](configs/abcrown_cpu.yaml).

## Pipeline

```bash
uv run python -m svai_project.train      # fS, fB -> models/*.pt
uv run python -m svai_project.compose    # h, d, gM -> models/*.onnx
uv run python -m svai_project.cells      # enumeration of all candidate cells + sample -> results/ (~3 min)
uv run python -m svai_project.run --pilot                        # one sampled cell per stratum
uv run python -m svai_project.run --methods lirpa,milp,abcrown   # the whole sample -> results/runs.jsonl
uv run python -m svai_project.run --methods split,abcrown-p1     # splitting + P1 tau scan (alpha,beta-CROWN)
uv run python -m svai_project.analysis   # tables -> results/*.csv
```

Second design, cells with the juvenile counts free (only sex and c_charge_degree fixed: 400 cells,
40 sampled). This is where the complete methods differ (see `pilot_juv.py` and `scan.py`); P2 is
left out, and every solver call gets the same 60 s:

```bash
uv run python -m svai_project.cells --juv   # needs candidates.pkl -> sample_juv.csv, enum_juv.csv
uv run python -m svai_project.run --design juv --props P1,P3 --taus 0.1,0.3,1 \
    --methods lirpa,milp,abcrown,abcrown-p1,split --milp-time 60 --abcrown-time 60 --split-time 60
uv run python -m svai_project.analysis --juv   # tables -> results/*_juv.csv
uv run python -m svai_project.abcrown_times    # internal alpha,beta-CROWN times of both designs
```

Report material:

```bash
uv run python -m svai_project.data       # leakage checks and group statistics -> results/data_*.csv
uv run --with matplotlib python -m svai_project.figures   # -> results/figures/*.pdf, *.png
```

`abcrown_times` rebuilds its CSV from the logs in `results/abcrown/`, which is not in git: run it
only on a machine that has every log, otherwise rows of instances run elsewhere are lost.

Cells: 10 age bands x 10 priors_count bands, with sex, c_charge_degree and the three juv_* counts
fixed inside each cell (492,800 candidates); for P3 race is fixed too, one box per race, and
priors_count <= 37 so that priors + 1 stays in the observed range. The width scan
(`python -m svai_project.scan`) showed why: with those features free no method certifies anything.
100 cells are sampled with a fixed rule, stratified on the enumeration outcome (see `cells.py`).

Properties: P1 `|f(x, race=1) - f(x, race=0)| <= tau` for every tau in `cells.TAUS` (the graded,
main fairness property: P2, "the decision does not flip", is kept for comparison but is violated
near the boundary on almost every cell of fS and borderline on fB); P3 monotonicity in priors.
P1 for IBP/CROWN/alpha-CROWN and the MILP comes from their bounds on d (`analysis.p1_scan`).

Splitting (`split.py`, Urban et al.): each cell is partitioned on integer age/priors until every
piece is certified by CROWN or has at most 20 unstable ReLUs, where the integer MILP closes it;
the cell is verified iff all pieces are. Counterexamples are integer profiles, never spurious.
