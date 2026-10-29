import numpy as np
import pandas as pd
import pytest

from stormtrack.errors import add_storm_groups, chon_mau, coverage, holm, homogeneous, match_errors, paired_diff, summary

T0 = pd.Timestamp("2024-09-04 00:00")


def _storms():
    times = pd.date_range(T0, periods=9, freq="3h")
    return pd.DataFrame({"sid": "S1", "season": 2024, "name": "YAGI", "time": times,
                         "lat": 15 + 0.1 * np.arange(9), "lon": 115.0, "wind": 80, "tc": True})


def _tracks(model, lat_shift):
    return pd.DataFrame({"model": model, "sid": "S1", "t0": T0, "lead_h": [0, 6, 12, 18, 24],
                         "lat": 15 + 0.2 * np.arange(5) + lat_shift, "lon": 115.0})


def test_lead_matches_best_track_time():
    e = match_errors(_tracks("A", 0.0), _storms())
    # best track tại t0+6h là 15.2, dự báo 15.2 -> sai số 0
    assert e.set_index("lead_h").err_km.loc[6] == pytest.approx(0, abs=1e-6)
    assert 24 in set(e.lead_h) and e.in_scs.all()


def test_lead_beyond_best_track_dropped():
    tr = _tracks("A", 0.0)
    tr = pd.concat([tr, tr.iloc[[-1]].assign(lead_h=120)])
    assert 120 not in set(match_errors(tr, _storms()).lead_h)


def test_homogeneous_drops_missing_model():
    e = pd.concat([match_errors(_tracks("A", 0), _storms()),
                   match_errors(_tracks("B", 0.5).query("lead_h < 24"), _storms())])
    h = homogeneous(e, models=("A", "B"))
    assert 24 not in set(h.lead_h) and set(h.model) == {"A", "B"}


def test_bootstrap_by_storm():
    e = pd.DataFrame({"model": "A", "sid": ["S1", "S2", "S3", "S4", "S5"] * 4, "t0": T0, "lead_h": 24,
                      "err_km": [100.0, 300.0, 200.0, 100.0, 300.0] * 4})
    s = summary(e).iloc[0]
    assert s.n == 20 and s.mean_km == pytest.approx(200)
    assert 100 <= s.ci_lo <= s.ci_hi <= 300


def test_homogeneous_requires_expected_models():
    e = pd.concat([match_errors(_tracks("A", 0), _storms()), match_errors(_tracks("B", 0.5), _storms())])
    assert homogeneous(e, models=("A", "B", "C")).empty


def _pairs(err_a, err_b, sids):
    rows = [("A", sid, T0 + pd.Timedelta(hours=12 * k), 24, ea) for k, (sid, ea) in enumerate(zip(sids, err_a))]
    rows += [("B", sid, T0 + pd.Timedelta(hours=12 * k), 24, eb) for k, (sid, eb) in enumerate(zip(sids, err_b))]
    return pd.DataFrame(rows, columns=["model", "sid", "t0", "lead_h", "err_km"])


def test_paired_diff_constant_gap_is_significant():
    sids = [f"S{i}" for i in range(8)] * 2
    d = paired_diff(_pairs([100.0] * 16, [150.0] * 16, sids), "A", "B").iloc[0]
    assert d.n == 16 and d.n_bao == 8
    assert d.diff_km == pytest.approx(-50) and d.ci_lo == pytest.approx(-50) and d.ci_hi == pytest.approx(-50)
    # kiểm định đổi dấu chính xác theo cơn bão: 2 / 2^8
    assert d.p == pytest.approx(2 / 256)


def test_paired_diff_one_storm_proves_nothing():
    # review 29/10: bootstrap với 1 cơn bão cho p = 0 và CI rộng 0 (bảng VN 2026 có 41 dòng như vậy)
    d = paired_diff(_pairs([100.0] * 4, [150.0] * 4, ["S1"] * 4), "A", "B").iloc[0]
    assert d.p == pytest.approx(1.0)
    assert np.isnan(d.ci_lo) and np.isnan(d.ci_hi)


def test_paired_diff_two_storms_same_sign_not_significant():
    d = paired_diff(_pairs([100.0, 120.0] * 3, [150.0, 150.0] * 3, ["S1", "S2"] * 3), "A", "B").iloc[0]
    assert d.p == pytest.approx(0.5)


def test_summary_hides_ci_below_min_storms_and_reports_storm_count():
    e = pd.DataFrame({"model": "A", "sid": ["S1", "S2"] * 5, "t0": T0, "lead_h": 24, "err_km": [100.0, 300.0] * 5})
    s = summary(e).iloc[0]
    assert s.n_bao == 2 and s.mean_km == pytest.approx(200)
    assert np.isnan(s.ci_lo) and np.isnan(s.ci_hi)


def test_holm_adjusts_and_keeps_nan():
    p = holm(pd.Series([0.01, 0.04, np.nan, 0.03]))
    assert p.iloc[0] == pytest.approx(0.03) and p.iloc[1] == pytest.approx(0.06)
    assert p.iloc[3] == pytest.approx(0.06) and np.isnan(p.iloc[2])


def test_coverage_counts_lost_tracks():
    # mẫu đồng nhất bỏ đúng các ca mô hình mất dấu bão nên phải báo tỉ lệ còn bám theo hạn
    tr = _tracks("A", 0.0)
    tr.loc[tr.lead_h >= 18, ["lat", "lon"]] = np.nan
    c = coverage(tr, _storms()).set_index("lead_h")
    assert c.loc[12, "n_co_obs"] == 1 and c.loc[12, "n_bam"] == 1
    assert c.loc[24, "n_co_obs"] == 1 and c.loc[24, "n_bam"] == 0


def test_paired_diff_uses_only_common_cases():
    e = _pairs([100.0, 100.0], [150.0, 900.0], ["S1", "S2"])
    e = e.drop(e.index[(e.model == "A") & (e.sid == "S2")])
    d = paired_diff(e, "A", "B").iloc[0]
    assert d.n == 1 and d.diff_km == pytest.approx(-50)


def test_paired_diff_resamples_storms_not_cases():
    # S1 luôn A tốt hơn 50 km, S2 luôn A kém hơn 50 km: chỉ 2 cơn bão nên không kết luận được
    sids = ["S1", "S2"] * 10
    d = paired_diff(_pairs([100.0, 200.0] * 10, [150.0, 150.0] * 10, sids), "A", "B", min_storms=2).iloc[0]
    assert d.diff_km == pytest.approx(0)
    assert d.ci_lo < 0 < d.ci_hi and d.p > 0.5


def test_summary_of_signed_bias_skips_missing():
    # lệch dọc quỹ đạo có dấu; NaN khi best track đứng yên (không xác định được hướng)
    e = pd.DataFrame({"model": "A", "sid": ["S1", "S2", "S3"] * 4, "t0": T0, "lead_h": 24,
                      "along_km": [-40.0, -60.0, np.nan] * 4})
    s = summary(e, value="along_km", min_storms=2).iloc[0]
    assert s.n == 8 and s.mean_km == pytest.approx(-50)
    assert -60 <= s.ci_lo <= s.ci_hi <= -40


def test_paired_diff_rejects_duplicate_cases():
    # review 29/10: pivot_table lấy trung bình dòng trùng một cách im lặng
    e = _pairs([100.0, 100.0], [150.0, 150.0], ["S1", "S2"])
    with pytest.raises(ValueError):
        paired_diff(pd.concat([e, e.iloc[[0]]]), "A", "B")


def test_paired_diff_requires_lead_in_by():
    e = _pairs([100.0, 100.0], [150.0, 150.0], ["S1", "S2"]).assign(in_scs=True)
    with pytest.raises(ValueError):
        paired_diff(e, "A", "B", by=("in_scs",))


def test_storm_groups_join_storms_sharing_a_run():
    # các cơn bão cùng tồn tại chung một lần chạy mô hình nên sai số không độc lập
    t = pd.Timestamp("2024-09-01")
    e = pd.DataFrame({"sid": ["S1", "S1", "S2", "S3", "S4"],
                      "t0": [t, t + pd.Timedelta(hours=12), t + pd.Timedelta(hours=12), t + pd.Timedelta(days=9),
                             t + pd.Timedelta(days=20)]})
    g = add_storm_groups(e).drop_duplicates("sid").set_index("sid").nhom
    assert g["S1"] == g["S2"] and g["S3"] != g["S1"] and g["S4"] != g["S3"]


def test_summary_resamples_groups_when_asked():
    # 6 cơn bão nhưng cùng một nhóm: chỉ 1 đơn vị lấy mẫu lại nên không có CI
    e = pd.DataFrame({"model": "A", "sid": [f"S{i}" for i in range(6)] * 2, "nhom": 0, "t0": T0,
                      "lead_h": 24, "err_km": [100.0, 300.0] * 6})
    s = summary(e, unit="nhom").iloc[0]
    assert s.n_bao == 6 and np.isnan(s.ci_lo)


def test_match_errors_carries_verification_stage():
    # để lọc mẫu kiểm tra theo trạng thái bão tại thời điểm kiểm (như Yamaguchi chỉ chấm bão có tên)
    st = _storms()
    st.loc[st.time == T0 + pd.Timedelta(hours=24), ["tc", "wind"]] = [False, 30]
    e = match_errors(_tracks("A", 0.0), st).set_index("lead_h")
    assert not e.loc[24, "tc_obs"] and e.loc[24, "wind_obs"] == 30
    assert e.loc[12, "tc_obs"] and e.loc[12, "wind_obs"] == 80


def test_chon_mau_rules():
    # mẫu chính "tc": bão còn là xoáy nhiệt đới lúc kiểm tra (gồm áp thấp nhiệt đới, quan trọng khi
    # bão suy yếu trước khi vào Việt Nam); "tc34" thêm gió từ 34 kt để so với Yamaguchi; "tatca" như cũ
    e = pd.DataFrame({"tc_obs": [True, True, False], "wind_obs": [50.0, 25.0, 60.0], "err_km": [1.0, 2.0, 3.0]})
    assert chon_mau(e, "tc").err_km.tolist() == [1.0, 2.0]
    assert chon_mau(e, "tc34").err_km.tolist() == [1.0]
    assert len(chon_mau(e, "tatca")) == 3
    with pytest.raises(ValueError):
        chon_mau(e, "khac")
