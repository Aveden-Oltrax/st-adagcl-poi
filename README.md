# ST-AdaGCL: Adaptive Graph Contrastive Learning for Spatiotemporal-Aware Next POI Recommendation

Experiment pipeline of the M.E. (Data Science) dissertation *Adaptive Graph Contrastive Representation Learning for Spatiotemporal-Aware Next Point-of-Interest Recommendation* (Department of Computer Engineering, AIT Pune).

The Streamlit application that serves the trained model is in the companion repository [st-adagcl-poi-app](https://github.com/Aveden-Oltrax/st-adagcl-poi-app).

## Contents
1. [What this repository does](#what-this-repository-does)
2. [Requirements](#requirements)
3. [How to run: step by step](#how-to-run-step-by-step)
4. [Reproducing all experiments](#reproducing-all-experiments)
5. [Exporting the model to the app](#exporting-the-model-to-the-app)
6. [Running the tests](#running-the-tests)
7. [Results](#results)
8. [Repository layout](#repository-layout)
9. [Troubleshooting](#troubleshooting)

## What this repository does
**ST-AdaGCL-lite** recommends the next point of interest (POI) a user is likely to visit. It learns from the user–POI check-in graph with a LightGCN encoder and regularises the encoder with two learned contrastive views:

- **Generative view:** SimGCL-style embedding noise. A learned gate decides the noise strength for each node, and a budget penalty limits it. No edges are removed, which protects users with few check-ins.
- **Denoising view:** a low-rank edge scorer re-weights interactions through a relaxed Bernoulli mask, so that unreliable check-ins count less.
- **Time context:** a 48-slot embedding (hour of day × weekday/weekend) is added to the user query.

Training combines BPR with λ·InfoNCE between the two views. At inference only the embeddings and one vector addition are needed.

The pipeline compares ST-AdaGCL with five baselines: MostPop, MF-BPR, LightGCN, SGL and SimGCL.

## Requirements
| | Minimum | Used in the dissertation |
|---|---|---|
| Python | 3.12 | 3.12.7 |
| OS | Windows, Linux or macOS | Windows 11 |
| GPU | Optional for NYC; recommended for Gowalla | NVIDIA GTX 1660 Ti (6 GB), CUDA 12.1 |
| Disk | about 1 GB (raw data, splits, environment) | |
| Git | any recent version | |

`run_all.ps1` is a PowerShell script. Every other step also works on Linux and macOS.

## How to run: step by step
The commands are given for **Windows PowerShell**. On Linux or macOS, use the alternative shown in the comments.

### Step 1: Clone the repository
```powershell
git clone https://github.com/Aveden-Oltrax/st-adagcl-poi.git
cd st-adagcl-poi
```

### Step 2: Create a virtual environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Linux/macOS: source .venv/bin/activate
python --version                    # should print Python 3.12.x
```
If PowerShell refuses to run `Activate.ps1`, see [Troubleshooting](#troubleshooting).

### Step 3: Install the packages
With an NVIDIA GPU, install the CUDA build of PyTorch first:
```powershell
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```
Then install everything else. On a CPU-only machine, skip the command above; this step installs the CPU build of PyTorch.
```powershell
pip install -r requirements.txt
```
Check the installation:
```powershell
python -c "import torch; print(torch.__version__, 'CUDA:', torch.cuda.is_available())"
```

### Step 4: Download the datasets
The raw files are not part of the repository. Download both into `data/raw/`:

```powershell
mkdir data\raw                      # Linux/macOS: mkdir -p data/raw
curl.exe -L -o data/raw/loc-gowalla_totalCheckins.txt.gz https://huggingface.co/datasets/Davidham3/loc-gowalla_totalCheckins/resolve/main/loc-gowalla_totalCheckins.txt.gz
curl.exe -L -o data/raw/FS_NYC.csv https://huggingface.co/datasets/yyh11/FourSquare_checkin/resolve/main/FS_NYC.csv
```
(On Linux/macOS use `curl` instead of `curl.exe`.)

| File | Size | Original source |
|---|---|---|
| `loc-gowalla_totalCheckins.txt.gz` | about 105 MB | SNAP Gowalla (Cho, Myers and Leskovec, KDD 2011) |
| `FS_NYC.csv` | about 29 MB | Foursquare NYC (Yang et al., 2015) |

### Step 5: Prepare the data
```powershell
python prepare.py                   # both datasets; or: python prepare.py --datasets nyc
```
This parses the check-ins and keeps the 10-core (users and POIs with at least 10 distinct partners). It then splits each user's history in time order into 80 % train, 10 % validation and 10 % test. It writes `data/<dataset>/{train,val,test}.parquet`, `pois.parquet` and `stats.json`.

| Dataset | Users | POIs | Interactions |
|---|---|---|---|
| Gowalla | 29,858 | 40,988 | 1.03 M |
| Foursquare NYC | 829 | 1,089 | 21,367 |

### Step 6: Train and evaluate one model
Start with NYC: it takes under a minute on a GPU and a few minutes on a CPU.
```powershell
python train.py --model st_adagcl --dataset nyc --seed 0 --tag quickstart
```
The script prints the loss and the validation NDCG@20 every 5 epochs, stops early, and ends with the test metrics, for example (the last digits vary slightly between runs and GPUs):
```
TEST event {'Acc@10': 0.0871, 'NDCG@10': 0.0459, 'Acc@20': 0.1366, 'NDCG@20': 0.0583, 'MRR@20': 0.0367}
```
The result (configuration, history, metrics, timing) is saved to `results/nyc/quickstart_seed0.json`.

> Use your own `--tag` (as above). The `results/` folder already holds the dissertation's result files; running without a tag would overwrite `st_adagcl_seed0.json`.

### More training options
| Option | Meaning |
|---|---|
| `--model` | `mostpop`, `mf`, `lightgcn`, `sgl`, `simgcl` or `st_adagcl` |
| `--dataset` | `nyc` or `gowalla` |
| `--seed` | random seed (the dissertation uses 0, 1 and 2) |
| `--tag` | name of the result file; default: the model name |
| `--set key=value ...` | override any setting in `configs/default.yaml` |
| `--save-emb` | also save the user, POI and time-slot embeddings |

Examples:
```powershell
python train.py --model lightgcn --dataset nyc --tag lightgcn_test
python train.py --model st_adagcl --dataset nyc --set lambda_cl=0.2 --tag lam02
python train.py --model st_adagcl --dataset nyc --set time=false --tag no_time
python train.py --model st_adagcl --dataset gowalla --tag gowalla_test    # about 25 min on a GTX 1660 Ti
```

## Reproducing all experiments
`run_all.ps1` runs the complete schedule from the dissertation:
- 6 models × 3 seeds on both datasets
- the λ sweep on NYC validation
- the ablations

It then builds the tables and figures. Finished runs are skipped, so you can restart it after an interruption.
```powershell
powershell -ExecutionPolicy Bypass -File run_all.ps1                     # both datasets
powershell -ExecutionPolicy Bypass -File run_all.ps1 -Datasets nyc       # NYC only (minutes)
```
NYC takes minutes. Gowalla takes several hours on a GTX 1660 Ti: ST-AdaGCL needs about 17 s per epoch there. Logs go to `logs/` and results to `results/`.

To rebuild the tables and figures from the result files only:
```powershell
python make_tables.py               # writes to ./paper_out (or to the folder in PAPER_DIR)
```

## Exporting the model to the app
Clone the app repository next to this one:
```powershell
cd ..
git clone https://github.com/Aveden-Oltrax/st-adagcl-poi-app.git
cd st-adagcl-poi
```
Then train with saved embeddings and export them (about 25 minutes on a GTX 1660 Ti):
```powershell
python train.py --model st_adagcl --dataset gowalla --seed 0 --save-emb --tag app_model
python export_app.py --tag app_model    # default output: ../st-adagcl-poi-app/model
```
The separate tag keeps the dissertation's result file `results/gowalla/st_adagcl_seed0.json` unchanged.
`export_app.py` writes the embeddings, POI coordinates and check-in history that the app loads. See the app's README for how to start it.

## Running the tests
```powershell
pytest -v
flake8 --max-line-length 120 --exclude .venv .
```
The suite has 59 tests:

| File | Tests | What it checks |
|---|---|---|
| `test_unit.py` | 21 | k-core filter, split, time slots, adjacency, sparse gradients, losses, views, metrics |
| `test_app.py` | 8 | the app's ranking logic, including that it matches the training pipeline |
| `test_integration.py` | 9 | every model trains, the loss decreases, models beat random ranking |
| `test_system.py` | 21 | dataset statistics, reported numbers = result files, latency, regression re-training |

Expected result:
- **58 passed, 1 skipped** on the development machine. MostPop has no trainable loss, so its loss test is skipped by design.
- **56 passed, 3 skipped** in a fresh clone. The two serving tests also skip, because the trained embeddings are not stored in git.

Notes:
- Most tests need the prepared data from Step 5.
- The regression test re-trains on NYC, which takes about one minute on a GPU.
- `test_app.py` looks for the app repository at `../st-adagcl-poi-app`. Set the `APP_DIR` environment variable to use another path. If the app is not found, these tests are skipped.

## Results
Full ranking over all POIs the user has not visited, scored at the event level; mean of 3 seeds.

ST-AdaGCL-lite is the best of the six models on every metric on both datasets. Compared with the strongest baseline, it improves Acc@20 by 3.9 % on Gowalla and 18.9 % on NYC. It improves NDCG@20 by 4.0 % on Gowalla and 15.5 % on NYC.

Removing the time-slot embedding lowers Acc@20 by 7.8 % on Gowalla and 31 % on NYC. A Top-20 request takes about 0.3 ms.

All result files are in `results/` and all training logs are in `logs/`.

## Repository layout
| Path | Contents |
|---|---|
| `prepare.py` | Raw check-ins → k-core → chronological split, local time and time slots |
| `data.py` | Dataset loading, normalised adjacency, symmetric sparse matmul with a custom backward |
| `models/` | `base.py` (LightGCN propagation, BPR, InfoNCE), `baselines.py`, `st_adagcl.py` |
| `train.py` | Training loop with early stopping, test evaluation, result file |
| `evaluate.py` | Full-ranking Acc@K, NDCG@K, MRR, Recall@K |
| `configs/default.yaml` | All hyperparameters, with per-dataset and per-model overrides |
| `run_all.ps1` | Complete experiment schedule |
| `make_tables.py` | LaTeX tables and PDF figures from the result files |
| `export_app.py` | Exports the trained model for the Streamlit app |
| `tests/` | pytest suite |
| `results/`, `logs/` | Result files and training logs of all runs in the dissertation |

## Troubleshooting
| Problem | Fix |
|---|---|
| `Activate.ps1 cannot be loaded because running scripts is disabled` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or activate with `.venv\Scripts\activate.bat` in Command Prompt |
| `CUDA: False` although you have an NVIDIA GPU | Reinstall PyTorch with the CUDA command in Step 3, and update the NVIDIA driver |
| `FileNotFoundError` for `data/raw/...` | Download the raw files (Step 4) with exactly these file names |
| `FileNotFoundError` for `data/<dataset>/train.parquet` | Run `python prepare.py` (Step 5) |
| Out of GPU memory on Gowalla | Lower the batch size, e.g. `--set batch=4096` |
| Gowalla is very slow | It needs a GPU; use NYC on a CPU |
