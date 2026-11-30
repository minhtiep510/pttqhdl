"""
Module phân tích bàn thắng và tương quan thống kê:
1. Thống kê mô tả toàn giải: Phân phối số bàn thắng trung bình (~2.84 bàn/trận), tỷ lệ Thắng nhà (~44%), Hòa (~24%), Khách (~32%).
2. Ma trận tương quan (Correlation Matrix): Khảo sát tương quan giữa Sút trúng đích (HST/AST), Tổng cú sút (HS/AS) và Chiến thắng.
"""

import pandas as pd
import numpy as np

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
