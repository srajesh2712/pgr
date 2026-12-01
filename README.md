# PGR Training — 12 weeks of coursework and experiments

Everything from my first term of PhD training, organised one module per course/topic.

| Module | What it is |
|---|---|
| [01-physical-meteorology](01-physical-meteorology/) | ACM41070 — weekly analysis (station data, satellite, ERA5, radiosondes/tephigrams, Storm Bert case study) + interactive explainers |
| [02-ai-weather-climate](02-ai-weather-climate/) | STAT41140 — lecture notebooks, HW2 CNN, HW3 ERA5 gap-filling, HW4 GNN + autoresearch experiments |
| [03-numerical-weather-prediction](03-numerical-weather-prediction/) | NWP session notes |
| [04-ml-foundations](04-ml-foundations/) | PyTorch basics, transformers, agents experiments |
| [05-operations-research](05-operations-research/) | PV location optimisation |
| [06-presentations](06-presentations/) | Talks given |
| [docs](docs/) | Git session, Meluxina HPC session notes |
| [external](external/) | Third-party code (AIMSIR convml_tt) kept as-is |

## Setup
One shared environment managed with [uv](https://docs.astral.sh/uv/) (Python 3.10–3.12, CUDA 12.8 PyTorch on Windows):

```
uv sync
```

## Data and models
Large data, model weights and the textbook PDF are **not committed** (see `.gitignore`). They live on disk in
`<module>/.../data/` folders; each script/notebook documents or downloads what it needs
(e.g. `01-physical-meteorology/weeks/week06-radiosonde/download_soundings.py`,
`02-ai-weather-climate/hw4-gnn/download-met-data.py`).
Generated figures go in a `figures/` folder next to the script that makes them.
