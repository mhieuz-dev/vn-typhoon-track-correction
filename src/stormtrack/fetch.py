"""Tải và cắt dự báo nền AI từ kho NOAA/CIRA noaa-oar-mlwp-data (khởi tạo GFS) và WeatherBench2 (Pangu khởi tạo ERA5)."""
import functools
from pathlib import Path

import fsspec
import numpy as np
import pandas as pd
import xarray as xr

BUCKET = "https://noaa-oar-mlwp-data.s3.amazonaws.com"
MODELS = ("PANG_v100", "GRAP_v100", "FOUR_v200")
# Kiểm ngày 28/10/2026: ba mô hình cùng tên biến cho các trường cần dùng.
VARNAMES = {m: {"msl": "msl", "u": "u", "v": "v", "z": "z"} for m in MODELS}
# Ô cắt (lat0, lat1, lon0, lon1) theo lưu vực, lon liền mạch (NA vượt 360). Chọn từ phân vị 0,5-99,5 % vị trí best track
# tc 2018-2025 (đo 03/11/2026) cộng lề khoảng 5 độ; WP giữ ô bước 2. Ô bán cầu Nam ghi theo vĩ độ thật.
BOX_LUU_VUC = {"WP": (0, 50, 95, 180), "EP": (0, 45, 175, 285), "NA": (0, 60, 250, 365), "NI": (0, 35, 35, 105),
               "SI": (-45, 5, 10, 140), "SP": (-55, 5, 130, 230)}
BAN_CAU_NAM = ("SI", "SP")
WB2 = "https://storage.googleapis.com/weatherbench2/datasets"
# kho ERA5 "1959-2022-6h-1440x721" thật ra dừng ở 31/12/2021 nên Pangu 2022 thiếu bước 0; kho wb13 dưới đây phủ tới
# 10/01/2023, cùng lưới và mức, msl trùng từng bit với kho cũ (kiểm 2021-09-10 00Z, lệch tối đa 0,0 Pa)
WB2_ZARR = {"pangu": "pangu/2018-2022_0012_0p25.zarr",
            "era5": "era5/1959-2023_01_10-wb13-6h-1440x721_with_derived_variables.zarr"}


def forecast_url(model, t0):
    name = f"{model}_GFS"
    return f"{BUCKET}/{name}/{t0:%Y}/{t0:%m%d}/{name}_{t0:%Y%m%d%H}_f000_f240_06.nc"


def _open_remote(url):
    return xr.open_dataset(fsspec.open(url, block_size=2**22).open(), engine="h5netcdf")


def cat_o(ds, box, nam=False):
    """Cắt ô trên lưới lon 0-360: lon1 > 360 nối phần đầu lưới với lon cộng 360; vĩ độ giảm dần. nam: lật gương bán cầu
    Nam sang Bắc (vĩ độ đổi dấu, thành phần v đổi dấu)."""
    lat0, lat1, lon0, lon1 = box
    ds = ds.sortby("latitude", ascending=False).sel(latitude=slice(lat1, lat0))
    if lon1 <= 360:
        ds = ds.sel(longitude=slice(lon0, lon1))
    else:
        a = ds.sel(longitude=slice(lon0, 360))
        b = ds.sel(longitude=slice(0, lon1 - 360))
        ds = xr.concat([a, b.assign_coords(longitude=b.longitude + 360)], dim="longitude")
    if nam:
        ds = ds.assign_coords(latitude=-ds.latitude).sortby("latitude", ascending=False)
        for v in ("v", "v_component_of_wind"):
            if v in ds:
                ds[v] = -ds[v]
    return ds


def _ghi(crop, out, names):
    # file hỏng mà ghi "ok" thì lần chạy lại sẽ bỏ qua nó mãi, nên chặn trước khi ghi
    if crop[names[0]].size == 0 or ("msl" in names and not float(crop["msl"].median()) > 9e4):
        raise ValueError(f"crop sai cho {out}: rỗng hoặc msl không theo Pa")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    crop.to_netcdf(tmp, engine="h5netcdf", encoding={v: {"zlib": True, "complevel": 4} for v in names})
    tmp.rename(out)
    return out


def fetch_crop(model, t0, out_dir, box=(0, 50, 95, 180), variables=("msl",), n_steps=21, luu_vuc=None):
    """Lưu out_dir/model/YYYYmmddhh.nc (n_steps bước 6 h, mặc định 0-120 h, nén zlib); có luu_vuc thì ô và thư mục theo
    lưu vực (out_dir/model/luu_vuc/...), bán cầu Nam lật gương. None nếu kho không có file khởi tạo này."""
    if luu_vuc is not None:
        box = BOX_LUU_VUC[luu_vuc]
    out = Path(out_dir) / model / (luu_vuc or "") / f"{t0:%Y%m%d%H}.nc"
    if out.exists():
        return out
    try:
        ds = _open_remote(forecast_url(model, t0))
    except FileNotFoundError:
        return None
    names = [VARNAMES[model][v] for v in variables]
    with ds:
        crop = cat_o(ds[names].isel(time=slice(0, n_steps)), box, luu_vuc in BAN_CAU_NAM).load()
    return _ghi(crop.astype("float32"), out, names)


@functools.lru_cache(maxsize=None)   # mở kho zarr tốn vài giây: mỗi tiến trình mở một lần
def _open_wb2(ten):
    return xr.open_zarr(f"{WB2}/{WB2_ZARR[ten]}", consolidated=True)


def fetch_crop_wb2(t0, out_dir, luu_vuc, n_steps=21):
    """Pangu khởi tạo ERA5 (WeatherBench2) cùng định dạng fetch_crop: kho không có f000 nên bước 0 là msl ERA5 tại t0
    (phân tích lúc khởi tạo, không phải tương lai), bước k là Pangu hạn 6k giờ. Lưu out_dir/PANG_ERA5/luu_vuc/..."""
    out = Path(out_dir) / "PANG_ERA5" / luu_vuc / f"{t0:%Y%m%d%H}.nc"
    if out.exists():
        return out
    box, nam = BOX_LUU_VUC[luu_vuc], luu_vuc in BAN_CAU_NAM
    pg = _open_wb2("pangu").mean_sea_level_pressure.sel(time=t0)
    # kho lưu prediction_timedelta là số nguyên giờ (attrs units = hours), không phải timedelta64
    pg = pg.sel(prediction_timedelta=np.arange(6, 6 * n_steps, 6))
    e5 = _open_wb2("era5").mean_sea_level_pressure.sel(time=t0)
    pg = cat_o(pg.to_dataset(name="msl"), box, nam).msl.load()
    e5 = cat_o(e5.to_dataset(name="msl"), box, nam).msl.load()
    pg = pg.drop_vars("time", errors="ignore")
    pg = pg.assign_coords(prediction_timedelta=t0 + pd.to_timedelta(pg.prediction_timedelta.values, "h"))
    pg = pg.rename(prediction_timedelta="time")
    msl = xr.concat([e5.drop_vars("time", errors="ignore").expand_dims(time=[t0]), pg.transpose("time", ...)], dim="time")
    crop = msl.to_dataset(name="msl").transpose("time", "latitude", "longitude").astype("float32")
    return _ghi(crop, out, ["msl"])
