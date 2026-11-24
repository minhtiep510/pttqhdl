"""
Module phân tích lịch sử đối đầu trực tiếp (Head-to-Head - H2H):
Cung cấp cấu trúc truy vấn thống kê thành tích đối đầu trong 5-10 lần chạm trán gần nhất giữa hai đội bất kỳ.
"""

import pandas as pd
import numpy as np

def get_head_to_head_summary(df, team1, team2, n=10):
    """
    Truy vấn thống kê thành tích đối đầu trong n lần chạm trán gần nhất (mặc định n=10 hoặc n=5)
    giữa hai đội bất kỳ:
    - Số trận Thắng - Hòa - Thua của mỗi đội
    - Tổng số bàn thắng và trung bình bàn thắng
   
    """
    h2h = df[
        ((df["HomeTeam"] == team1) & (df["AwayTeam"] == team2)) |
        ((df["HomeTeam"] == team2) & (df["AwayTeam"] == team1))
    ].sort_values("Date", ascending=False).copy()

    if n is not None and n > 0:
        h2h = h2h.head(n)

    total = len(h2h)
    if total == 0:
        return {
            "TotalMatches": 0,
            "Team1": team1, "Team2": team2,
            "Team1_Wins": 0, "Draws": 0, "Team2_Wins": 0,
            "Team1_Goals": 0, "Team2_Goals": 0,
            "Team1_AvgGoals": 0.0, "Team2_AvgGoals": 0.0,
            "TotalGoals": 0, "AvgTotalGoals": 0.0,
            "Over25Rate": 0.0, "BTTS_Rate": 0.0
        }

    t1_wins = 0
    draws = 0
    t2_wins = 0
    t1_goals = 0
    t2_goals = 0
    over25_count = 0
    btts_count = 0

    for _, row in h2h.iterrows():
        is_t1_home = (row["HomeTeam"] == team1)
        g1 = int(row["FTHG"] if is_t1_home else row["FTAG"])
        g2 = int(row["FTAG"] if is_t1_home else row["FTHG"])

        t1_goals += g1
        t2_goals += g2

        if g1 > g2:
            t1_wins += 1
        elif g1 < g2:
            t2_wins += 1
        else:
            draws += 1

        if (g1 + g2) > 2.5:
            over25_count += 1
        if g1 > 0 and g2 > 0:
            btts_count += 1

    return {
        "TotalMatches": total,
        "QueryLimit": n,
        "Team1": team1,
        "Team2": team2,
        "Team1_Wins": t1_wins,
        "Draws": draws,
        "Team2_Wins": t2_wins,
        "Team1_WinRate": round(t1_wins / total * 100, 1),
        "DrawRate": round(draws / total * 100, 1),
        "Team2_WinRate": round(t2_wins / total * 100, 1),
        "Team1_Goals": t1_goals,
        "Team2_Goals": t2_goals,
        "Team1_AvgGoals": round(t1_goals / total, 2),
        "Team2_AvgGoals": round(t2_goals / total, 2),
        "TotalGoals": t1_goals + t2_goals,
        "AvgTotalGoals": round((t1_goals + t2_goals) / total, 2),
        "Over25Rate": round(over25_count / total * 100, 1),
        "BTTS_Rate": round(btts_count / total * 100, 1)
    }

def get_head_to_head_matches(df, team1, team2, n=10):
    """
    Trả về danh sách chi tiết các trận đối đầu lịch sử (giới hạn n trận gần nhất).
    """
    h2h = df[
        ((df["HomeTeam"] == team1) & (df["AwayTeam"] == team2)) |
        ((df["HomeTeam"] == team2) & (df["AwayTeam"] == team1))
    ].sort_values("Date", ascending=False).copy()

    if n is not None and n > 0:
        h2h = h2h.head(n)

    records = []
    for _, row in h2h.iterrows():
        date_str = row["Date_ISO"] if "Date_ISO" in row else (row["Date"].strftime("%Y-%m-%d") if hasattr(row["Date"], "strftime") else str(row["Date"]))
        h = row["HomeTeam"]
        a = row["AwayTeam"]
        hg = int(row["FTHG"])
        ag = int(row["FTAG"])

        if hg > ag:
            outcome = f"{h} thắng"
        elif hg < ag:
            outcome = f"{a} thắng"
        else:
            outcome = "Hòa"

        records.append({
            "Date": date_str,
            "Season": row.get("Season", "N/A"),
            "HomeTeam": h,
            "AwayTeam": a,
            "Score": f"{hg} - {ag}",
            "Outcome": outcome,
            "TotalGoals": hg + ag
        })
    return records
