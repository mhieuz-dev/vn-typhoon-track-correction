# Correcting AI-model tropical cyclone tracks with advisory-time inputs

Code for the manuscript *Correcting Tropical Cyclone Track Errors of AI Weather Models with Advisory-Time
Inputs in the Western North Pacific* (Ho, Le, Nguyen, and Nguyen; submitted to *Weather and Forecasting*).

A small network (98 915 parameters) learns an offset to the track of a public AI weather model
(Pangu-Weather, GraphCast, FourCastNet v2) run from the GFS analysis. It is trained on best-track inputs and,
at test time, fed only what exists at advisory time: the ATCF CARQ position, intensity, and past motion, GFS
fields around that position, and an analysis SST. Evaluation is leave-one-season-out over 2021-2025 in the
western North Pacific, with statistical families registered in the docstring of `scripts/bang_van_hanh.py`
before the runs they cover, and hashed hypotheses for 2026 in `hypotheses_2026/`.

Comments and docstrings are written in Vietnamese. Each script states at the top what it reads, what it
writes, and how to run it.

## Environment

Python 3.12, CUDA 12.4 build of PyTorch 2.6. With [uv](https://github.com/astral-sh/uv):

```bash
uv venv .venv --python 3.12
uv pip install --no-deps --extra-index-url https://download.pytorch.org/whl/cu124 \
    --index-strategy unsafe-best-match -r requirements.lock.txt
uv pip install --no-deps -e .
.venv/bin/python -m pytest          # fast tests; network tests run with -m network
```

`requirements.txt` lists the direct dependencies and `requirements.lock.txt` the exact versions used.

## Layout

| Path | Content |
|---|---|
| `src/stormtrack/` | tracker, track errors, environmental predictors (steering, ventilation, shear), datasets, the corrector network (`mang.py`), training and inner model selection (`huan_luyen.py`), calibration of the cone (`hieu_chuan.py`), advisory-time inputs (`van_hanh.py`), baselines (CLIPER5, XGBoost, retrained TianXing-TC) |
| `src/stormtrack/tianxing/` | TianXing-TC model code from the authors' release, with its MIT license |
| `scripts/tai_*.py` | downloads: AI forecasts from the NOAA/CIRA archive, GFS fields, OISST, GFS SST, Himawari-8/9, open ATCF a-decks |
| `scripts/bang_sai_so_tho.py`, `bam_tam_mo_rong.py`, `bang_carq.py`, `bam_lai_co.py` | tracking of base models, raw errors, CARQ matching and quality control |
| `scripts/chay_doi_chung.py`, `chay_mang.py`, `chay_trong.py`, `hieu_chuan_sigma.py` | baselines, corrector runs (all variants), inner out-of-fold forecasts, cone calibration |
| `scripts/bang_*.py`, `so_sanh_cap.py` | paired tests with Holm correction, sensitivity tables, mechanism tables |
| `scripts/bang_bai_bao.py`, `ve_hinh_bai_bao.py` | the seasonal table against JMA official errors and the figures of the paper |
| `scripts/h3_khoi_tao.py`, `lai_15_05.py`, `kiem_*.py` | ERA5 versus GFS initialization, grid checks, CLIPER5 check |
| `tests/` | unit and regression tests |
| `hypotheses_2026/` | the registered 2026 hypotheses and how to check their hashes |

Input data are not stored here; all are public (NOAA/CIRA AI forecast archive, IBTrACS v04r01, open ATCF
a-decks, GFS on NOAA Open Data Dissemination, OISST v2.1, Himawari-8/9, WeatherBench 2). The download scripts
write to `du_lieu/` and the runs write to `ket_qua/`, both outside version control.

## License

MIT (see `LICENSE`). The TianXing-TC code in `src/stormtrack/tianxing/` keeps its own MIT license.
