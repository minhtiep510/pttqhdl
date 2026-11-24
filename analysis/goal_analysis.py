"""
Module phân tích bàn thắng và tương quan thống kê:
1. Thống kê mô tả toàn giải: Phân phối số bàn thắng trung bình (~2.72 bàn/trận), tỷ lệ Thắng nhà (~45%), Hòa (~25%), Khách (~30%).
2. Ma trận tương quan (Correlation Matrix): Khảo sát tương quan giữa Sút trúng đích (HST/AST), Tổng cú sút (HS/AS) và Chiến thắng.
3. Mô hình phân phối xác suất Poisson nhận định trận đấu.
"""

import pandas as pd
import numpy as np
from scipy.stats import poisson

def get_descriptive_stats(df, season=None):
   
    
    data = df[df["Season"] == season].copy() if season and "Season" in df.columns else df.copy()
    total = len(data)
    if total == 0:
        return {}

    home_wins = int((data["FTR"] == "H").sum())
    draws = int((data["FTR"] == "D").sum())
    away_wins = int((data["FTR"] == "A").sum())

    total_h_goals = int(data["FTHG"].sum())
    total_a_goals = int(data["FTAG"].sum())
    total_goals = total_h_goals + total_a_goals

    # Phân phối bàn thắng
    goals_dist = data["TotalGoals"].value_counts().sort_index().to_dict()

    return {
        "TotalMatches": total,
        "TotalGoals": total_goals,
        "AvgGoalsPerMatch": round(total_goals / total, 2),
        "AvgHomeGoals": round(total_h_goals / total, 2),
        "AvgAwayGoals": round(total_a_goals / total, 2),
        "HomeWinRate": round(home_wins / total * 100, 1),
        "DrawRate": round(draws / total * 100, 1),
        "AwayWinRate": round(away_wins / total * 100, 1),
        "Over25Rate": round((data["Over25"].sum() / total) * 100, 1) if "Over25" in data.columns else 0.0,
        "BTTS_Rate": round((data["BTTS"].sum() / total) * 100, 1) if "BTTS" in data.columns else 0.0,
        "GoalsDistribution": goals_dist
    }

def get_correlation_analysis(df):
    """
    Tính ma trận tương quan giữa các chỉ số kỹ thuật và kết quả chiến thắng.
    """
    data = df.copy()
    
    # Biến nhị phân đại diện cho chiến thắng
    data["HomeWin"] = (data["FTR"] == "H").astype(int)
    data["AwayWin"] = (data["FTR"] == "A").astype(int)

    analysis_cols = [
        "FTHG", "FTAG", "HS", "AS", "HST", "AST", 
        "HC", "AC", "HY", "AY", "GoalDifference", "TotalGoals", "HomeWin", "AwayWin"
    ]
    available_cols = [c for c in analysis_cols if c in data.columns]
    
    corr_matrix = data[available_cols].corr().round(3)
    
    # Rút trích nhận định tương quan chính
    hst_corr_win = corr_matrix.loc["HST", "HomeWin"] if "HST" in corr_matrix.index else 0
    hs_corr_win = corr_matrix.loc["HS", "HomeWin"] if "HS" in corr_matrix.index else 0
    fthg_corr_win = corr_matrix.loc["FTHG", "HomeWin"] if "FTHG" in corr_matrix.index else 0

    insights = [
        f"Số cú sút trúng đích của chủ nhà (HST) có tương quan dương mạnh với chiến thắng (r = {hst_corr_win}).",
        f"Tổng số cú sút (HS) có tương quan dương ở mức vừa phải (r = {hs_corr_win}), cho thấy độ chính xác quan trọng hơn số lượng.",
        f"Bàn thắng ghi được (FTHG) có tương quan trực tiếp mạnh nhất với chiến thắng (r = {fthg_corr_win})."
    ]

    return {
        "CorrelationMatrix": corr_matrix,
        "Insights": insights
    }

def get_team_goal_stats(df, team, season=None):
    """
    Thống kê chuyên sâu bàn thắng của một đội.
    """
    data = df[df["Season"] == season] if season and "Season" in df.columns else df
    h = data[data["HomeTeam"] == team]
    a = data[data["AwayTeam"] == team]
    tot = len(h) + len(a)
    if tot == 0:
        return {}

    gf = int(h["FTHG"].sum() + a["FTAG"].sum())
    ga = int(h["FTAG"].sum() + a["FTHG"].sum())
    cs = int((h["FTAG"] == 0).sum() + (a["FTHG"] == 0).sum())
    fts = int((h["FTHG"] == 0).sum() + (a["FTAG"] == 0).sum())

    shots = int(h["HS"].sum() + a["AS"].sum()) if "HS" in h.columns else 0
    sot = int(h["HST"].sum() + a["AST"].sum()) if "HST" in h.columns else 0

    return {
        "Team": team,
        "Matches": tot,
        "GoalsScored": gf,
        "GoalsConceded": ga,
        "AvgScored": round(gf / tot, 2),
        "AvgConceded": round(ga / tot, 2),
        "CleanSheets": cs,
        "CleanSheetRate": round(cs / tot * 100, 1),
        "FailedToScore": fts,
        "FailedToScoreRate": round(fts / tot * 100, 1),
        "Shots": shots,
        "ShotsOnTarget": sot,
        "ShotConversionRate": round(gf / shots * 100, 1) if shots > 0 else 0
    }

def predict_poisson_goals(df, home_team, away_team, max_goals=5):
    """
    Mô hình phân phối xác suất Poisson dự đoán tỷ số và xác suất 1X2.
    """
    avg_h = float(df["FTHG"].mean())
    avg_a = float(df["FTAG"].mean())

    h_home = df[df["HomeTeam"] == home_team]
    h_gf = float(h_home["FTHG"].mean()) if len(h_home) > 0 else avg_h
    h_ga = float(h_home["FTAG"].mean()) if len(h_home) > 0 else avg_a

    a_away = df[df["AwayTeam"] == away_team]
    a_gf = float(a_away["FTAG"].mean()) if len(a_away) > 0 else avg_a
    a_ga = float(a_away["FTHG"].mean()) if len(a_away) > 0 else avg_h

    home_att = h_gf / avg_h if avg_h > 0 else 1.0
    home_def = h_ga / avg_a if avg_a > 0 else 1.0
    away_att = a_gf / avg_a if avg_a > 0 else 1.0
    away_def = a_ga / avg_h if avg_h > 0 else 1.0

    exp_h = max(0.2, home_att * away_def * avg_h)
    exp_a = max(0.2, away_att * home_def * avg_a)

    matrix = np.zeros((max_goals + 1, max_goals + 1))
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            matrix[i, j] = poisson.pmf(i, exp_h) * poisson.pmf(j, exp_a)

    home_win = float(np.sum(np.tril(matrix, -1)))
    draw = float(np.sum(np.diag(matrix)))
    away_win = float(np.sum(np.triu(matrix, 1)))

    total_prob = home_win + draw + away_win
    hw_pct = round((home_win / total_prob) * 100, 1)
    d_pct = round((draw / total_prob) * 100, 1)
    aw_pct = round((away_win / total_prob) * 100, 1)

    top_scores = []
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            top_scores.append({"Score": f"{i} - {j}", "Prob": matrix[i, j], "ProbPct": round(matrix[i, j] * 100, 2)})
    top_scores.sort(key=lambda x: x["Prob"], reverse=True)

    return {
        "HomeTeam": home_team,
        "AwayTeam": away_team,
        "ExpHomeGoals": round(exp_h, 2),
        "ExpAwayGoals": round(exp_a, 2),
        "HomeWinProb": hw_pct,
        "DrawProb": d_pct,
        "AwayWinProb": aw_pct,
        "TopScores": top_scores[:5],
        "ScoreMatrix": matrix.tolist()
    }
