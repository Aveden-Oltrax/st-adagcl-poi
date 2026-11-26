# ST-AdaGCL: Adaptive Graph Contrastive Learning for Spatiotemporal-Aware Next POI Recommendation

Experiment pipeline of the M.E. (Data Science) dissertation *Adaptive Graph Contrastive Representation Learning for Spatiotemporal-Aware Next Point-of-Interest Recommendation* (Department of Computer Engineering, AIT Pune).

**ST-AdaGCL-lite** encodes the user–POI check-in graph with LightGCN and regularises it with two learned contrastive views:
- **Generative view:** SimGCL-style embedding noise, scaled per node by a learned gate with a budget penalty. No edges are removed, which protects users with few check-ins.
- **Denoising view:** a low-rank edge scorer re-weights interactions through a relaxed Bernoulli mask, so that unreliable check-ins count less.
- **Time context:** a 48-slot embedding (hour of day × weekday/weekend) is added to the user query.

Training uses BPR plus λ·InfoNCE between the two views. At inference only the embeddings and one vector addition are needed.

The Streamlit application that serves the trained model is in the companion repository [st-adagcl-poi-app](https://github.com/Aveden-Oltrax/st-adagcl-poi-app).

## Setup
Requires Python 3.12. A CUDA GPU is recommended for Gowalla (the experiments used a GTX 1660 Ti).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121   # GPU build; skip for CPU
pip install -r requirements.txt
```

## Data
Put the raw files in `data/raw/`. They are not part of the repository.

| Dataset | File | Source |
|---|---|---|
| Gowalla | `loc-gowalla_totalCheckins.txt.gz` | SNAP (Cho, Myers and Leskovec, KDD 2011); mirror on Hugging Face: `Davidham3/loc-gowalla_totalCheckins` |
| Foursquare NYC | `FS_NYC.csv` | Yang et al. (2015); mirror on Hugging Face: `yyh11/FourSquare_checkin` |

Then run:

```bash
python prepare.py          # 10-core filter, per-user chronological 80/10/10 split
```

After filtering, Gowalla has 29,858 users and 40,988 POIs (1.03 M check-ins), and NYC has 829 users and 1,089 POIs.

## Usage
```bash
# one run (results/<dataset>/<tag>_seed<k>.json)
python train.py --model st_adagcl --dataset nyc --seed 0
python train.py --model st_adagcl --dataset nyc --seed 0 --set lambda_cl=0.2 time=false --tag my_variant

# all experiments: 6 models x 3 seeds, lambda sweep and ablations (Windows PowerShell)
powershell -ExecutionPolicy Bypass -File run_all.ps1

# tables and figures from the result files
python make_tables.py

# export the trained Gowalla model for the Streamlit app
python train.py --model st_adagcl --dataset gowalla --seed 0 --save-emb
python export_app.py --out ../st-adagcl-poi-app/model
```

The models are `mostpop`, `mf`, `lightgcn`, `sgl`, `simgcl` and `st_adagcl`. Hyperparameters are in `configs/default.yaml`; any of them can be overridden with `--set key=value`.

## Evaluation
- Full ranking over all POIs the user has not visited, scored at the event level
- Acc@K and NDCG@K for K = 10 and 20
- Mean and standard deviation over 3 seeds

`results/` contains every result file used in the dissertation and the paper. `logs/` contains the training logs.

ST-AdaGCL-lite is the best of the six models on every metric on both datasets. Compared with the strongest baseline, it improves:
- **Acc@20:** by 3.9 % on Gowalla and 18.9 % on NYC
- **NDCG@20:** by 4.0 % on Gowalla and 15.5 % on NYC

Removing the time-slot embedding lowers Acc@20 by 7.8 % on Gowalla and 31 % on NYC.

## Tests
```bash
pytest -v             # 59 tests: unit, application, integration, system and regression
flake8 --max-line-length 120
```
- One test is skipped by design: MostPop has no trainable loss.
- The application tests look for the app repository next to this one (`../st-adagcl-poi-app`). Set `APP_DIR` to use another path. If the app is not found, these tests are skipped.
- The regression test re-trains on NYC and needs the prepared data.

## Repository layout
| Path | Contents |
|---|---|
| `prepare.py` | Raw check-ins → k-core → chronological split, time slots |
| `data.py` | Dataset loading, normalised adjacency, symmetric sparse matmul with a custom backward |
| `models/` | `base.py` (LightGCN propagation, BPR, InfoNCE), `baselines.py`, `st_adagcl.py` |
| `train.py`, `evaluate.py` | Training loop with early stopping; full-ranking evaluation |
| `make_tables.py`, `export_app.py`, `run_all.ps1` | Tables and figures, app export, full experiment schedule |
| `tests/` | pytest suite |
