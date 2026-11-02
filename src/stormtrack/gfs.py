"""Tải đúng từng trường GFS 0,5° (phân tích và dự báo) theo khoảng byte nhờ file chỉ mục .idx."""
import eccodes
import numpy as np
import requests
import xarray as xr

BUCKET = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
LEVELS = (850, 700, 600, 500, 400, 300, 200)
LEVELS_R = (700, 500)
FIELDS = tuple((c, p) for c in ("u", "v") for p in LEVELS) + tuple(("r", p) for p in LEVELS_R)
_GRIB = {"u": "UGRD", "v": "VGRD", "r": "RH"}


def gfs_urls(t0, lead_h):
    """Đường dẫn thử lần lượt: kiểu mới có atmos/, kiểu cũ (trước khoảng 03/2021) không có."""
    day, hh, name = f"gfs.{t0:%Y%m%d}", f"{t0:%H}", f"gfs.t{t0:%H}z.pgrb2.0p50.f{lead_h:03d}"
    return [f"{BUCKET}/{day}/{hh}/atmos/{name}", f"{BUCKET}/{day}/{hh}/{name}"]


def parse_idx(text):
    """[(tên "UGRD:850 mb", byte đầu, byte cuối hoặc None ở bản ghi cuối)]."""
    rows = [l.split(":") for l in text.splitlines() if l.strip()]
    out = []
    for i, r in enumerate(rows):
        end = int(rows[i + 1][1]) - 1 if i + 1 < len(rows) else None
        out.append((f"{r[3]}:{r[4]}", int(r[1]), end))
    return out


def _ranges(recs, keys):
    """Gộp các bản ghi cần lấy nằm liền nhau trong file: [(byte đầu, byte cuối hoặc None, [(tên, vị trí tương đối,
    độ dài hoặc None)])]."""
    order = [r for r in recs if r[0] in set(keys)]
    groups = []
    for name, a, b in order:
        if groups and groups[-1][1] is not None and groups[-1][1] + 1 == a:
            ga, _, parts = groups[-1]
            groups[-1] = (ga, b, parts + [(name, a - ga, None if b is None else b - a + 1)])
        else:
            groups.append((a, b, [(name, 0, None if b is None else b - a + 1)]))
    return groups


def _crop(arr, lat, lon, box):
    """Cắt ô (lat0, lat1, lon0, lon1) trên lưới lon 0-359,5; lon1 > 360 không xảy ra, lon > 180 giữ nguyên."""
    lat0, lat1, lon0, lon1 = box
    ri = np.where((lat >= lat0) & (lat <= lat1))[0]
    want = np.arange(lon0, lon1 + 0.25, 0.5)
    ci = np.searchsorted(lon, want % 360)
    return arr[..., ri, :][..., ci], lat[ri], want


def _raise_if_retryable(r):
    """429 và 5xx (S3 SlowDown, lỗi máy chủ) là lỗi tạm: báo lỗi để t0 không bị ghi "missing" vĩnh viễn."""
    if r.status_code == 429 or r.status_code >= 500:
        raise requests.HTTPError(f"{r.status_code} tạm thời", response=r)


def fetch_fields(t0, lead_h, box=(-5, 60, 85, 195), session=None):
    """Dataset u, v (level, latitude, longitude) m/s và r (level_r, ...) %; None khi thiếu file hoặc trường."""
    s = session or requests.Session()
    for url in gfs_urls(t0, lead_h):
        r = s.get(url + ".idx", timeout=60)
        _raise_if_retryable(r)
        if r.status_code == 200:
            break
    else:
        return None
    recs = parse_idx(r.text)
    keys = {f"{_GRIB[c]}:{p} mb": (c, p) for c, p in FIELDS}
    if not set(keys) <= {name for name, _, _ in recs}:
        return None
    grids = {}
    for a, b, parts in _ranges(recs, keys):
        resp = s.get(url, headers={"Range": f"bytes={a}-{'' if b is None else b}"}, timeout=120)
        _raise_if_retryable(resp)
        if resp.status_code == 200:
            # máy chủ bỏ qua Range trả cả file: content[off:] sẽ là bản ghi đầu file, không phải trường cần
            raise ValueError(f"{url}: máy chủ không trả theo khoảng byte (200 thay vì 206)")
        if resp.status_code != 206:
            return None
        for key, off, n in parts:
            h = eccodes.codes_new_from_message(resp.content[off:None if n is None else off + n])
            try:
                g = {k: eccodes.codes_get(h, k) for k in ("shortName", "level", "Ni", "Nj",
                                                            "latitudeOfFirstGridPointInDegrees",
                                                            "longitudeOfFirstGridPointInDegrees",
                                                            "iDirectionIncrementInDegrees", "jDirectionIncrementInDegrees")}
                vals = eccodes.codes_get_values(h).reshape(g["Nj"], g["Ni"])
            finally:
                eccodes.codes_release(h)
            c, p = keys[key]
            if (g["shortName"], g["level"]) != (c, p):
                raise ValueError(f"{url} {key}: giải ra {g['shortName']} {g['level']} thay vì {c} {p}")
            # lưới 0,5 độ toàn cầu, bắt đầu từ 90N, lon 0; khác thì cắt sai toàn bộ
            if (g["Ni"], g["Nj"], g["latitudeOfFirstGridPointInDegrees"], g["longitudeOfFirstGridPointInDegrees"],
                    g["iDirectionIncrementInDegrees"], g["jDirectionIncrementInDegrees"]) != (720, 361, 90.0, 0.0, 0.5, 0.5):
                raise ValueError(f"{url} {key}: lưới lạ {g}")
            grids[keys[key]] = vals
    lat = np.arange(90, -90.25, -0.5)
    lon = np.arange(0, 360, 0.5)
    crop = {k: _crop(v, lat, lon, box) for k, v in grids.items()}
    _, la, lo = next(iter(crop.values()))
    u = np.stack([crop[("u", p)][0] for p in LEVELS]).astype("float32")
    v = np.stack([crop[("v", p)][0] for p in LEVELS]).astype("float32")
    rh = np.stack([crop[("r", p)][0] for p in LEVELS_R]).astype("float32")
    if np.abs(u).max() > 150 or np.abs(v).max() > 150 or rh.min() < 0 or rh.max() > 105:
        raise ValueError(f"{url}: giá trị ngoài khoảng vật lý (gió m/s, RH %)")
    return xr.Dataset(
        {"u": (("level", "latitude", "longitude"), u), "v": (("level", "latitude", "longitude"), v),
         "r": (("level_r", "latitude", "longitude"), rh)},
        coords={"level": list(LEVELS), "level_r": list(LEVELS_R), "latitude": la, "longitude": lo})


def guong_truong(ds):
    """Lật gương ô cắt bán cầu Nam sang quy ước bán cầu Bắc: vĩ độ đổi dấu (giữ giảm dần), v đổi dấu."""
    ds = ds.assign_coords(latitude=-ds.latitude).sortby("latitude", ascending=False)
    return ds.assign(v=-ds.v)
