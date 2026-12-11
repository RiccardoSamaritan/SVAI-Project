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
uv run python -m svai_project.cells      # exhaustive enumeration -> results/enum.csv (~2 min)
uv run python -m svai_project.run --pilot --methods lirpa   # 10 cells, IBP/CROWN/alpha-CROWN
uv run python -m svai_project.run --methods lirpa,milp,abcrown   # all cells -> results/runs.jsonl
uv run python -m svai_project.analysis   # tables -> results/*.csv
```

Cells: 10 age bands x 10 priors_count bands; the other features range over their observed
domain. P3 uses priors_count <= 37 so that priors + 1 stays in the observed range.
