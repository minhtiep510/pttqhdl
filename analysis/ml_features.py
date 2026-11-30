"""
Module analysis/ml_features.py:
Pipeline trích xuất 40 biến đặc trưng thuần chuyên môn trước giờ bóng lăn (No Data Leakage):
1. Rolling stats 5 trận gần nhất (Điểm, Bàn thắng, Bàn thua, Sút, Sút trúng đích, Phạt góc, Phạm lỗi, Thẻ vàng, Thẻ đỏ)
2. Phong độ riêng sân nhà / sân khách (Venue rolling 5 trận)
3. Lịch sử đối đầu trực tiếp (Head-to-Head 5 trận gần nhất)
4. 11 biến chênh lệch & độ chính xác dứt điểm (Differentials & Shot Accuracy)
5. 3 biến chênh lệch phong độ mùa giải (Diff_GD_Season, Diff_WinRate_Season, Diff_PPG_Season)
6. Chuẩn hóa nhãn Target: H -> 0, D -> 1, A -> 2
"""

import os
import sys
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

TARGET_MAP = {"H": 0, "D": 1, "A": 2}
CLASS_NAMES = ["Chủ nhà (H)", "Hòa (D)", "Khách (A)"]


def clean_model_filename(name):
    """Chuẩn hóa tên mô hình sang tên file an toàn."""
    return (
        name.lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("[", "")
        .replace("]", "")
    )


def compute_team_rolling_features(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """
    Trích xuất đặc trưng phong độ ngắn hạn (rolling window matches) và các chỉ số chuyên môn
    (sút, sút trúng đích, phạt góc, phạm lỗi, thẻ phạt, bàn thắng, bàn thua, điểm số)
    hoàn toàn dựa trên các trận đấu TRƯỚC trận hiện tại của từng đội (shift(1)).
    """
    df = df.sort_values("Date").reset_index(drop=True).copy()

    home_matches = df[
        [
            "Date", "HomeTeam", "FTHG", "FTAG", "FTR",
            "HS", "HST", "HC", "HF", "HY", "HR",
            "AS", "AST", "AC", "AF", "AY", "AR",
        ]
    ].copy()
    home_matches.columns = [
        "Date", "Team", "GF", "GA", "Result",
        "Shots", "ShotsTarget", "Corners", "Fouls", "YellowCards", "RedCards",
        "OppShots", "OppShotsTarget", "OppCorners", "OppFouls", "OppYellowCards", "OppRedCards",
    ]
    home_matches["Points"] = home_matches["Result"].map({"H": 3, "D": 1, "A": 0})
    home_matches["IsHome"] = 1
    home_matches["MatchIndex"] = df.index

    away_matches = df[
        [
            "Date", "AwayTeam", "FTAG", "FTHG", "FTR",
            "AS", "AST", "AC", "AF", "AY", "AR",
            "HS", "HST", "HC", "HF", "HY", "HR",
        ]
    ].copy()
    away_matches.columns = [
        "Date", "Team", "GF", "GA", "Result",
        "Shots", "ShotsTarget", "Corners", "Fouls", "YellowCards", "RedCards",
        "OppShots", "OppShotsTarget", "OppCorners", "OppFouls", "OppYellowCards", "OppRedCards",
    ]
    away_matches["Points"] = away_matches["Result"].map({"A": 3, "D": 1, "H": 0})
    away_matches["IsHome"] = 0
    away_matches["MatchIndex"] = df.index

    all_team_matches = (
        pd.concat([home_matches, away_matches], ignore_index=True)
        .sort_values(by=["Date", "MatchIndex"])
        .reset_index(drop=True)
    )

    stat_cols = [
        "Points", "GF", "GA", "Shots", "ShotsTarget",
        "Corners", "Fouls", "YellowCards", "RedCards",
    ]

    rolled_records = []
    for _, group in all_team_matches.groupby("Team"):
        group = group.copy()
        for col in stat_cols:
            group[f"{col}_roll_{window}"] = (
                group[col].shift(1).rolling(window=window, min_periods=1).mean()
            )

        home_sub = group[group["IsHome"] == 1].copy()
        away_sub = group[group["IsHome"] == 0].copy()

        for sub in (home_sub, away_sub):
            sub[f"Points_venue_roll_{window}"] = sub["Points"].shift(1).rolling(window=window, min_periods=1).mean()
            sub[f"GF_venue_roll_{window}"] = sub["GF"].shift(1).rolling(window=window, min_periods=1).mean()
            sub[f"GA_venue_roll_{window}"] = sub["GA"].shift(1).rolling(window=window, min_periods=1).mean()

        venue_cols = [
            "MatchIndex",
            f"Points_venue_roll_{window}",
            f"GF_venue_roll_{window}",
            f"GA_venue_roll_{window}",
        ]
        group = group.merge(home_sub[venue_cols], on="MatchIndex", how="left")
        group = group.merge(away_sub[venue_cols], on="MatchIndex", how="left", suffixes=("", "_away"))

        for vc in (f"Points_venue_roll_{window}", f"GF_venue_roll_{window}", f"GA_venue_roll_{window}"):
            group[vc] = group[vc].combine_first(group[f"{vc}_away"])

        group = group.drop(columns=[
            f"Points_venue_roll_{window}_away",
            f"GF_venue_roll_{window}_away",
            f"GA_venue_roll_{window}_away",
        ])
        rolled_records.append(group)

    rolled_df = pd.concat(rolled_records, ignore_index=True)

    drop_raw = [
        "Date", "Team", "GF", "GA", "Result",
        "Shots", "ShotsTarget", "Corners", "Fouls", "YellowCards", "RedCards",
        "OppShots", "OppShotsTarget", "OppCorners", "OppFouls", "OppYellowCards", "OppRedCards",
        "Points", "IsHome",
    ]
    home_feats = rolled_df[rolled_df["IsHome"] == 1].copy().drop(columns=drop_raw)
    away_feats = rolled_df[rolled_df["IsHome"] == 0].copy().drop(columns=drop_raw)

    home_feats.columns = [f"Home_{c}" if c != "MatchIndex" else c for c in home_feats.columns]
    away_feats.columns = [f"Away_{c}" if c != "MatchIndex" else c for c in away_feats.columns]

    df = df.merge(home_feats, left_index=True, right_on="MatchIndex", how="left")
    df = df.merge(away_feats, on="MatchIndex", how="left")
    df = df.drop(columns=["MatchIndex"]).reset_index(drop=True)

    return df


def compute_h2h_features(df: pd.DataFrame, h2h_window: int = 5) -> pd.DataFrame:
    """
    Tính toán lịch sử đối đầu (Head-to-Head - H2H) giữa 2 đội trong các lần gặp gỡ trước đó:
    - Điểm số đối đầu trung bình của HomeTeam trước AwayTeam
    - Hiệu số bàn thắng đối đầu trung bình
    """
    df = df.copy()
    h2h_home_pts = []
    h2h_home_gd = []
    pair_history = {}

    for _, row in df.iterrows():
        h = row["HomeTeam"]
        a = row["AwayTeam"]
        pair_key = tuple(sorted([h, a]))

        if pair_key not in pair_history or len(pair_history[pair_key]) == 0:
            h2h_home_pts.append(1.3)
            h2h_home_gd.append(0.0)
        else:
            past_matches = pair_history[pair_key][-h2h_window:]
            pts, gds = [], []
            for prev_h, prev_a, prev_hg, prev_ag in past_matches:
                if prev_h == h and prev_a == a:
                    gd = prev_hg - prev_ag
                else:
                    gd = prev_ag - prev_hg
                pt = 3 if gd > 0 else (1 if gd == 0 else 0)
                pts.append(pt)
                gds.append(gd)
            h2h_home_pts.append(float(np.mean(pts)))
            h2h_home_gd.append(float(np.mean(gds)))

        pair_history.setdefault(pair_key, []).append(
            (row["HomeTeam"], row["AwayTeam"], int(row["FTHG"]), int(row["FTAG"]))
        )

    df["H2H_Home_Points_Avg"] = h2h_home_pts
    df["H2H_Home_GoalDiff_Avg"] = h2h_home_gd
    return df


def compute_season_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tính toán 3 đặc trưng chênh lệch phong độ tích lũy trong mùa giải hiện tại
    (tính nghiêm ngặt TRƯỚC giờ bóng lăn của từng trận - No Data Leakage):
    1. Diff_GD_Season: Chênh lệch hiệu số bàn thắng của hai đội trong mùa giải.
    2. Diff_WinRate_Season: Chênh lệch tỷ lệ thắng của hai đội trong mùa giải.
    3. Diff_PPG_Season: Chênh lệch điểm trung bình mỗi trận của hai đội trong mùa giải.
    """
    df = df.copy()
    # season_stats[(season, team)] = [played, wins, points, gd]
    season_stats = {}

    diff_gd_list = []
    diff_wr_list = []
    diff_ppg_list = []

    for _, row in df.iterrows():
        season = row.get("Season", "All")
        h = row["HomeTeam"]
        a = row["AwayTeam"]

        h_p, h_w, h_pts, h_gd = season_stats.get((season, h), [0, 0, 0, 0])
        a_p, a_w, a_pts, a_gd = season_stats.get((season, a), [0, 0, 0, 0])

        h_wr = (h_w / h_p) if h_p > 0 else 0.35
        a_wr = (a_w / a_p) if a_p > 0 else 0.35

        h_ppg = (h_pts / h_p) if h_p > 0 else 1.35
        a_ppg = (a_pts / a_p) if a_p > 0 else 1.35

        diff_gd_list.append(float(h_gd - a_gd))
        diff_wr_list.append(float(h_wr - a_wr))
        diff_ppg_list.append(float(h_ppg - a_ppg))

        # Cập nhật bảng tích lũy mùa giải SAU trận đấu
        hg = int(row["FTHG"])
        ag = int(row["FTAG"])
        ftr = row["FTR"]

        h_new_pts = 3 if ftr == "H" else (1 if ftr == "D" else 0)
        a_new_pts = 3 if ftr == "A" else (1 if ftr == "D" else 0)

        season_stats[(season, h)] = [h_p + 1, h_w + (1 if ftr == "H" else 0), h_pts + h_new_pts, h_gd + (hg - ag)]
        season_stats[(season, a)] = [a_p + 1, a_w + (1 if ftr == "A" else 0), a_pts + a_new_pts, a_gd + (ag - hg)]

    df["Diff_GD_Season"] = diff_gd_list
    df["Diff_WinRate_Season"] = diff_wr_list
    df["Diff_PPG_Season"] = diff_ppg_list
    return df


def build_feature_dataset(df: pd.DataFrame, window: int = 5) -> tuple[pd.DataFrame, list[str]]:
    # Tổng hợp pipeline trích xuất 40 đặc trưng thuần chuyên môn (không dùng odds nhà cái):
    # 1. Rolling stats 5 trận gần nhất
    # 2. Phong độ sân nhà / sân khách
    # 3. Head-to-Head
    # 4. Các biến chênh lệch (Differentials) & Tỷ lệ sút trúng đích
    # 5. 3 biến chênh lệch phong độ mùa giải (Diff_GD_Season, Diff_WinRate_Season, Diff_PPG_Season)
    # 6. Chuẩn hóa nhãn Target: H -> 0, D -> 1, A -> 2
    df_feat = compute_team_rolling_features(df, window=window)
    df_feat = compute_h2h_features(df_feat, h2h_window=window)
    df_feat = compute_season_features(df_feat)

    # Các đặc trưng chênh lệch (Home - Away)
    df_feat["Diff_Points_Roll"] = df_feat[f"Home_Points_roll_{window}"] - df_feat[f"Away_Points_roll_{window}"]
    df_feat["Diff_GF_Roll"] = df_feat[f"Home_GF_roll_{window}"] - df_feat[f"Away_GF_roll_{window}"]
    df_feat["Diff_GA_Roll"] = df_feat[f"Home_GA_roll_{window}"] - df_feat[f"Away_GA_roll_{window}"]
    df_feat["Diff_GoalDiff_Roll"] = (
        df_feat[f"Home_GF_roll_{window}"] - df_feat[f"Home_GA_roll_{window}"]
    ) - (df_feat[f"Away_GF_roll_{window}"] - df_feat[f"Away_GA_roll_{window}"])
    df_feat["Diff_Shots_Roll"] = df_feat[f"Home_Shots_roll_{window}"] - df_feat[f"Away_Shots_roll_{window}"]
    df_feat["Diff_ShotsTarget_Roll"] = df_feat[f"Home_ShotsTarget_roll_{window}"] - df_feat[f"Away_ShotsTarget_roll_{window}"]
    df_feat["Diff_Corners_Roll"] = df_feat[f"Home_Corners_roll_{window}"] - df_feat[f"Away_Corners_roll_{window}"]
    df_feat["Diff_Venue_Points_Roll"] = df_feat[f"Home_Points_venue_roll_{window}"] - df_feat[f"Away_Points_venue_roll_{window}"]

    # Tỷ lệ sút trúng đích
    df_feat["Home_ShotAccuracy_Roll"] = df_feat[f"Home_ShotsTarget_roll_{window}"] / (df_feat[f"Home_Shots_roll_{window}"] + 1e-5)
    df_feat["Away_ShotAccuracy_Roll"] = df_feat[f"Away_ShotsTarget_roll_{window}"] / (df_feat[f"Away_Shots_roll_{window}"] + 1e-5)
    df_feat["Diff_ShotAccuracy_Roll"] = df_feat["Home_ShotAccuracy_Roll"] - df_feat["Away_ShotAccuracy_Roll"]

    feature_cols = [
        f"Home_Points_roll_{window}", f"Away_Points_roll_{window}",
        f"Home_GF_roll_{window}", f"Away_GF_roll_{window}",
        f"Home_GA_roll_{window}", f"Away_GA_roll_{window}",
        f"Home_Shots_roll_{window}", f"Away_Shots_roll_{window}",
        f"Home_ShotsTarget_roll_{window}", f"Away_ShotsTarget_roll_{window}",
        f"Home_Corners_roll_{window}", f"Away_Corners_roll_{window}",
        f"Home_Fouls_roll_{window}", f"Away_Fouls_roll_{window}",
        f"Home_YellowCards_roll_{window}", f"Away_YellowCards_roll_{window}",
        f"Home_RedCards_roll_{window}", f"Away_RedCards_roll_{window}",
        f"Home_Points_venue_roll_{window}", f"Away_Points_venue_roll_{window}",
        f"Home_GF_venue_roll_{window}", f"Away_GF_venue_roll_{window}",
        f"Home_GA_venue_roll_{window}", f"Away_GA_venue_roll_{window}",
        "H2H_Home_Points_Avg", "H2H_Home_GoalDiff_Avg",
        "Diff_Points_Roll", "Diff_GF_Roll", "Diff_GA_Roll", "Diff_GoalDiff_Roll",
        "Diff_Shots_Roll", "Diff_ShotsTarget_Roll", "Diff_Corners_Roll", "Diff_Venue_Points_Roll",
        "Home_ShotAccuracy_Roll", "Away_ShotAccuracy_Roll", "Diff_ShotAccuracy_Roll",
        "Diff_GD_Season", "Diff_WinRate_Season", "Diff_PPG_Season",
    ]

    df_feat["Target"] = df_feat["FTR"].map(TARGET_MAP)
    df_feat[feature_cols] = df_feat[feature_cols].fillna(df_feat[feature_cols].median())

    return df_feat, feature_cols


def build_single_match_features(
    df: pd.DataFrame,
    home_team: str,
    away_team: str,
    feature_cols: list[str],
    window: int = 5,
):
    """
    Tạo vector 40 đặc trưng cho 1 trận sắp diễn ra (home_team vs away_team)
    bằng cách lấy đúng phong độ 5 trận mới nhất, phong độ sân bãi, H2H 5 trận gần nhất
    và tự động ước lượng xác suất ngụ ý thị trường từ lịch sử gần nhất của 2 đội.
    """
    data = df.sort_values("Date").reset_index(drop=True).copy()

    def _team_perspective(team: str):
        hm = data[data["HomeTeam"] == team].copy()
        hm_df = pd.DataFrame({
            "Date": hm["Date"],
            "GF": hm["FTHG"], "GA": hm["FTAG"],
            "Points": hm["FTR"].map({"H": 3, "D": 1, "A": 0}),
            "Shots": hm["HS"], "ShotsTarget": hm["HST"],
            "Corners": hm["HC"], "Fouls": hm["HF"],
            "YellowCards": hm["HY"], "RedCards": hm["HR"],
            "IsHome": 1,
            "ImpliedWin": (1.0 / pd.to_numeric(hm["B365H"], errors="coerce")) if "B365H" in hm.columns else np.nan,
        })
        am = data[data["AwayTeam"] == team].copy()
        am_df = pd.DataFrame({
            "Date": am["Date"],
            "GF": am["FTAG"], "GA": am["FTHG"],
            "Points": am["FTR"].map({"A": 3, "D": 1, "H": 0}),
            "Shots": am["AS"], "ShotsTarget": am["AST"],
            "Corners": am["AC"], "Fouls": am["AF"],
            "YellowCards": am["AY"], "RedCards": am["AR"],
            "IsHome": 0,
            "ImpliedWin": (1.0 / pd.to_numeric(am["B365A"], errors="coerce")) if "B365A" in am.columns else np.nan,
        })
        return pd.concat([hm_df, am_df], ignore_index=True).sort_values("Date").reset_index(drop=True)

    h_all = _team_perspective(home_team)
    a_all = _team_perspective(away_team)
    h_rec = h_all.tail(window)
    a_rec = a_all.tail(window)
    h_venue = h_all[h_all["IsHome"] == 1].tail(window)
    a_venue = a_all[a_all["IsHome"] == 0].tail(window)

    def _m(sub, col, default):
        return float(sub[col].mean()) if len(sub) > 0 and col in sub.columns else default

    row = {
        f"Home_Points_roll_{window}": _m(h_rec, "Points", 1.35),
        f"Away_Points_roll_{window}": _m(a_rec, "Points", 1.35),
        f"Home_GF_roll_{window}": _m(h_rec, "GF", 1.40),
        f"Away_GF_roll_{window}": _m(a_rec, "GF", 1.35),
        f"Home_GA_roll_{window}": _m(h_rec, "GA", 1.35),
        f"Away_GA_roll_{window}": _m(a_rec, "GA", 1.40),
        f"Home_Shots_roll_{window}": _m(h_rec, "Shots", 12.5),
        f"Away_Shots_roll_{window}": _m(a_rec, "Shots", 12.0),
        f"Home_ShotsTarget_roll_{window}": _m(h_rec, "ShotsTarget", 4.3),
        f"Away_ShotsTarget_roll_{window}": _m(a_rec, "ShotsTarget", 4.1),
        f"Home_Corners_roll_{window}": _m(h_rec, "Corners", 5.2),
        f"Away_Corners_roll_{window}": _m(a_rec, "Corners", 5.0),
        f"Home_Fouls_roll_{window}": _m(h_rec, "Fouls", 10.5),
        f"Away_Fouls_roll_{window}": _m(a_rec, "Fouls", 10.8),
        f"Home_YellowCards_roll_{window}": _m(h_rec, "YellowCards", 1.7),
        f"Away_YellowCards_roll_{window}": _m(a_rec, "YellowCards", 1.8),
        f"Home_RedCards_roll_{window}": _m(h_rec, "RedCards", 0.05),
        f"Away_RedCards_roll_{window}": _m(a_rec, "RedCards", 0.05),
        f"Home_Points_venue_roll_{window}": _m(h_venue, "Points", 1.55),
        f"Away_Points_venue_roll_{window}": _m(a_venue, "Points", 1.15),
        f"Home_GF_venue_roll_{window}": _m(h_venue, "GF", 1.50),
        f"Away_GF_venue_roll_{window}": _m(a_venue, "GF", 1.20),
        f"Home_GA_venue_roll_{window}": _m(h_venue, "GA", 1.25),
        f"Away_GA_venue_roll_{window}": _m(a_venue, "GA", 1.50),
    }

    # H2H 5 trận gặp nhau gần nhất
    h2h_sub = data[
        ((data["HomeTeam"] == home_team) & (data["AwayTeam"] == away_team))
        | ((data["HomeTeam"] == away_team) & (data["AwayTeam"] == home_team))
    ].tail(window)
    if len(h2h_sub) == 0:
        row["H2H_Home_Points_Avg"] = 1.3
        row["H2H_Home_GoalDiff_Avg"] = 0.0
    else:
        pts, gds = [], []
        for _, r in h2h_sub.iterrows():
            gd = int(r["FTHG"] - r["FTAG"]) if r["HomeTeam"] == home_team else int(r["FTAG"] - r["FTHG"])
            pts.append(3 if gd > 0 else (1 if gd == 0 else 0))
            gds.append(gd)
        row["H2H_Home_Points_Avg"] = float(np.mean(pts))
        row["H2H_Home_GoalDiff_Avg"] = float(np.mean(gds))

    # Differentials & Shot Accuracy
    row["Diff_Points_Roll"] = row[f"Home_Points_roll_{window}"] - row[f"Away_Points_roll_{window}"]
    row["Diff_GF_Roll"] = row[f"Home_GF_roll_{window}"] - row[f"Away_GF_roll_{window}"]
    row["Diff_GA_Roll"] = row[f"Home_GA_roll_{window}"] - row[f"Away_GA_roll_{window}"]
    row["Diff_GoalDiff_Roll"] = (
        row[f"Home_GF_roll_{window}"] - row[f"Home_GA_roll_{window}"]
    ) - (row[f"Away_GF_roll_{window}"] - row[f"Away_GA_roll_{window}"])
    row["Diff_Shots_Roll"] = row[f"Home_Shots_roll_{window}"] - row[f"Away_Shots_roll_{window}"]
    row["Diff_ShotsTarget_Roll"] = row[f"Home_ShotsTarget_roll_{window}"] - row[f"Away_ShotsTarget_roll_{window}"]
    row["Diff_Corners_Roll"] = row[f"Home_Corners_roll_{window}"] - row[f"Away_Corners_roll_{window}"]
    row["Diff_Venue_Points_Roll"] = row[f"Home_Points_venue_roll_{window}"] - row[f"Away_Points_venue_roll_{window}"]

    row["Home_ShotAccuracy_Roll"] = row[f"Home_ShotsTarget_roll_{window}"] / (row[f"Home_Shots_roll_{window}"] + 1e-5)
    row["Away_ShotAccuracy_Roll"] = row[f"Away_ShotsTarget_roll_{window}"] / (row[f"Away_Shots_roll_{window}"] + 1e-5)
    row["Diff_ShotAccuracy_Roll"] = row["Home_ShotAccuracy_Roll"] - row["Away_ShotAccuracy_Roll"]

    # Tính 3 đặc trưng mùa giải hiện tại cho 2 đội (cùng công thức với compute_season_features)
    def _team_season_stats(team: str):
        if "Season" in data.columns:
            team_seasons = data[(data["HomeTeam"] == team) | (data["AwayTeam"] == team)]["Season"]
            target_season = team_seasons.iloc[-1] if len(team_seasons) > 0 else data["Season"].iloc[-1]
            sub_s = data[data["Season"] == target_season]
        else:
            sub_s = data

        hm = sub_s[sub_s["HomeTeam"] == team]
        am = sub_s[sub_s["AwayTeam"] == team]
        p = len(hm) + len(am)
        if p == 0:
            return 0.0, 0.35, 1.35
        w = int((hm["FTR"] == "H").sum() + (am["FTR"] == "A").sum())
        d = int((hm["FTR"] == "D").sum() + (am["FTR"] == "D").sum())
        pts = w * 3 + d
        gd = int((hm["FTHG"] - hm["FTAG"]).sum() + (am["FTAG"] - am["FTHG"]).sum())
        return float(gd), float(w / p), float(pts / p)

    h_gd_s, h_wr_s, h_ppg_s = _team_season_stats(home_team)
    a_gd_s, a_wr_s, a_ppg_s = _team_season_stats(away_team)

    row["Home_GD_Season"] = h_gd_s
    row["Away_GD_Season"] = a_gd_s
    row["Home_WinRate_Season"] = h_wr_s
    row["Away_WinRate_Season"] = a_wr_s
    row["Home_PPG_Season"] = h_ppg_s
    row["Away_PPG_Season"] = a_ppg_s

    row["Diff_GD_Season"] = h_gd_s - a_gd_s
    row["Diff_WinRate_Season"] = h_wr_s - a_wr_s
    row["Diff_PPG_Season"] = h_ppg_s - a_ppg_s

    X_live = pd.DataFrame([[row.get(c, 0.0) for c in feature_cols]], columns=feature_cols)
    return X_live, row
