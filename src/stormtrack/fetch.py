"""Tải và cắt dự báo nền AI (khởi tạo GFS) từ kho NOAA/CIRA noaa-oar-mlwp-data."""
from pathlib import Path

import fsspec
import xarray as xr

BUCKET = "https://noaa-oar-mlwp-data.s3.amazonaws.com"
MODELS = ("PANG_v100", "GRAP_v100", "FOUR_v200")
# Kiểm ngày 28/10/2026: ba mô hình cùng tên biến cho các trường cần dùng.
VARNAMES = {m: {"msl": "msl", "u": "u", "v": "v", "z": "z"} for m in MODELS}


def forecast_url(model, t0):
    name = f"{model}_GFS"
    return f"{BUCKET}/{name}/{t0:%Y}/{t0:%m%d}/{name}_{t0:%Y%m%d%H}_f000_f240_06.nc"


def _open_remote(url):
    return xr.open_dataset(fsspec.open(url, block_size=2**22).open(), engine="h5netcdf")


def fetch_crop(model, t0, out_dir, box=(0, 50, 95, 180), variables=("msl",), n_steps=21):
    """Lưu out_dir/model/YYYYmmddhh.nc (n_steps bước 6 h, mặc định 0-120 h, nén zlib);
    None nếu kho không có file khởi tạo này."""
    out = Path(out_dir) / model / f"{t0:%Y%m%d%H}.nc"
    if out.exists():
        return out
    try:
        ds = _open_remote(forecast_url(model, t0))
    except FileNotFoundError:
        return None
    lat0, lat1, lon0, lon1 = box
    names = [VARNAMES[model][v] for v in variables]
    with ds:
        crop = ds[names].isel(time=slice(0, n_steps)).sortby("latitude", ascending=False).sel(
            latitude=slice(lat1, lat0), longitude=slice(lon0, lon1)).load()
    crop = crop.astype("float32")
    # file hỏng mà ghi "ok" thì lần chạy lại sẽ bỏ qua nó mãi, nên chặn trước khi ghi
    if crop[names[0]].size == 0 or ("msl" in variables and not float(crop[VARNAMES[model]["msl"]].median()) > 9e4):
        raise ValueError(f"crop sai cho {model} {t0}: rỗng hoặc msl không theo Pa")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    crop.to_netcdf(tmp, engine="h5netcdf",
                   encoding={v: {"zlib": True, "complevel": 4} for v in names})
    tmp.rename(out)
    return out
