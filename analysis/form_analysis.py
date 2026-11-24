"""
Module phân tích phong độ và thành tích sân nhà/khách:
1. Chuỗi phong độ Rolling 5 & 10 trận gần nhất (Điểm số TB, Bàn thắng TB, Bàn thua TB).
2. Tách biệt bảng tổng hợp thành tích Sân nhà (Home Form) và Sân khách (Away Form) cho từng đội.
3. Bảng xếp hạng mùa giải đầy đủ.
"""

import pandas as pd
import numpy as np

def get_recent_form(df, team, n=5, before_date=None):
    """
    Phân tích chuỗi phong độ n trận gần nhất (mặc định n=5 hoặc n=10)
    tính đến trước thời điểm `before_date`.
    """
    matches = df[(df["HomeTeam"] == team) | (df["AwayTeam"] == team)].sort_values("Date")
    if before_date:
        matches = matches[matches["Date"] < pd.to_datetime(before_date)]

    last_n = matches.tail(n).copy()
    if len(last_n) == 0:
        return {
            "Team": team,
            "FormList": [],
            "FormString": "",
            "TotalPoints": 0,
            "AvgPoints": 0.0,
            "TotalGF": 0,
            "TotalGA": 0,
            "AvgGF": 0.0,
            "AvgGA": 0.0,
            "CleanSheets": 0,
            "Matches": pd.DataFrame()
        }

    form_list = []
    points_list = []
    gf_list = []
    ga_list = []
    clean_sheets = 0

    for _, row in last_n.iterrows():
        is_home = (row["HomeTeam"] == team)
        gf = int(row["FTHG"] if is_home else row["FTAG"])
        ga = int(row["FTAG"] if is_home else row["FTHG"])

        if gf > ga:
            res = "W"
            pts = 3
        elif gf == ga:
            res = "D"
            pts = 1
        else:
            res = "L"
            pts = 0

        if ga == 0:
            clean_sheets += 1

        form_list.append(res)
        points_list.append(pts)
        gf_list.append(gf)
        ga_list.append(ga)

    return {
        "Team": team,
        "N": n,
        "FormList": form_list,
        "FormString": "".join(form_list),
        "TotalPoints": sum(points_list),
        "AvgPoints": round(float(np.mean(points_list)), 2),
        "TotalGF": sum(gf_list),
        "TotalGA": sum(ga_list),
        "AvgGF": round(float(np.mean(gf_list)), 2),
        "AvgGA": round(float(np.mean(ga_list)), 2),
        "CleanSheets": clean_sheets,
        "Matches": last_n
    }

def get_home_form_table(df, season=None):
    """
    Bảng tổng hợp riêng thành tích Sân nhà (Home Form) của tất cả các đội.
    """
    data = df[df["Season"] == season].copy() if season and "Season" in df.columns else df.copy()
    teams = sorted(list(data["HomeTeam"].unique()))
    rows = []

    for t in teams:
        h = data[data["HomeTeam"] == t]
        p = len(h)
        if p == 0:
            continue
        w = int((h["FTR"] == "H").sum())
        d = int((h["FTR"] == "D").sum())
        l = int((h["FTR"] == "A").sum())
        gf = int(h["FTHG"].sum())
        ga = int(h["FTAG"].sum())
        gd = gf - ga
        pts = w * 3 + d
        shots = int(h["HS"].sum()) if "HS" in h.columns else 0
        sot = int(h["HST"].sum()) if "HST" in h.columns else 0

        rows.append({
            "Team": t,
            "P": p, "W": w, "D": d, "L": l,
            "GF": gf, "GA": ga, "GD": gd, "PTS": pts,
            "WinRate": round(w / p * 100, 1),
            "GF_Avg": round(gf / p, 2),
            "GA_Avg": round(ga / p, 2),
            "Pts_Avg": round(pts / p, 2),
            "Shots_Avg": round(shots / p, 1),
            "SoT_Avg": round(sot / p, 1)
        })

    table = pd.DataFrame(rows).sort_values(by=["PTS", "GD", "GF"], ascending=False).reset_index(drop=True)
    table["Rank"] = table.index + 1
    cols = ["Rank", "Team", "P", "W", "D", "L", "GF", "GA", "GD", "PTS", "WinRate", "GF_Avg", "GA_Avg", "Shots_Avg", "SoT_Avg"]
    return table[cols]

def get_away_form_table(df, season=None):
    """
    Bảng tổng hợp riêng thành tích Sân khách (Away Form) của tất cả các đội.
    """
    data = df[df["Season"] == season].copy() if season and "Season" in df.columns else df.copy()
    teams = sorted(list(data["AwayTeam"].unique()))
    rows = []

    for t in teams:
        a = data[data["AwayTeam"] == t]
        p = len(a)
        if p == 0:
            continue
        w = int((a["FTR"] == "A").sum())
        d = int((a["FTR"] == "D").sum())
        l = int((a["FTR"] == "H").sum())
        gf = int(a["FTAG"].sum())
        ga = int(a["FTHG"].sum())
        gd = gf - ga
        pts = w * 3 + d
        shots = int(a["AS"].sum()) if "AS" in a.columns else 0
        sot = int(a["AST"].sum()) if "AST" in a.columns else 0

        rows.append({
            "Team": t,
            "P": p, "W": w, "D": d, "L": l,
            "GF": gf, "GA": ga, "GD": gd, "PTS": pts,
            "WinRate": round(w / p * 100, 1),
            "GF_Avg": round(gf / p, 2),
            "GA_Avg": round(ga / p, 2),
            "Pts_Avg": round(pts / p, 2),
            "Shots_Avg": round(shots / p, 1),
            "SoT_Avg": round(sot / p, 1)
        })

    table = pd.DataFrame(rows).sort_values(by=["PTS", "GD", "GF"], ascending=False).reset_index(drop=True)
    table["Rank"] = table.index + 1
    cols = ["Rank", "Team", "P", "W", "D", "L", "GF", "GA", "GD", "PTS", "WinRate", "GF_Avg", "GA_Avg", "Shots_Avg", "SoT_Avg"]
    return table[cols]

def get_home_away_form(df, team, season=None):
    """
    Đối chiếu so sánh trực tiếp Sân nhà vs Sân khách của 1 đội.
    """
    h_tab = get_home_form_table(df, season)
    a_tab = get_away_form_table(df, season)

    h_row = h_tab[h_tab["Team"] == team]
    a_row = a_tab[a_tab["Team"] == team]

    return {
        "Team": team,
        "Home": h_row.iloc[0].to_dict() if len(h_row) > 0 else {},
        "Away": a_row.iloc[0].to_dict() if len(a_row) > 0 else {}
    }

def get_points_momentum(df, team, season=None):
    """
    Chuỗi biến thiên điểm số tích lũy qua từng vòng đấu.
    """
    data = df[df["Season"] == season] if season and "Season" in df.columns else df
    matches = data[(data["HomeTeam"] == team) | (data["AwayTeam"] == team)].sort_values("Date")

    points = []
    dates = []
    opponents = []

    for _, row in matches.iterrows():
        is_home = (row["HomeTeam"] == team)
        opp = row["AwayTeam"] if is_home else row["HomeTeam"]
        res = row["FTR"]
        pts = 3 if ((is_home and res == "H") or (not is_home and res == "A")) else (1 if res == "D" else 0)

        points.append(pts)
        dates.append(row["Date"])
        opponents.append(opp)

    return {
        "Team": team,
        "MatchIndex": list(range(1, len(points) + 1)),
        "Points": points,
        "CumulativePoints": [int(p) for p in np.cumsum(points)],
        "Dates": dates,
        "Opponents": opponents
    }

def get_league_standings(df, season=None):
    """
    Bảng xếp hạng tổng thể của giải đấu.
    """
    data = df[df["Season"] == season].copy() if season and "Season" in df.columns else df.copy()
    teams = sorted(list(set(data["HomeTeam"]).union(set(data["AwayTeam"]))))
    rows = []

    for t in teams:
        h = data[data["HomeTeam"] == t]
        a = data[data["AwayTeam"] == t]
        p = len(h) + len(a)
        if p == 0:
            continue

        w = int((h["FTR"] == "H").sum() + (a["FTR"] == "A").sum())
        d = int((h["FTR"] == "D").sum() + (a["FTR"] == "D").sum())
        l = int((h["FTR"] == "A").sum() + (a["FTR"] == "H").sum())
        gf = int(h["FTHG"].sum() + a["FTAG"].sum())
        ga = int(h["FTAG"].sum() + a["FTHG"].sum())
        gd = gf - ga
        pts = w * 3 + d

        form5 = get_recent_form(data, t, n=5)

        rows.append({
            "Team": t,
            "P": p, "W": w, "D": d, "L": l,
            "GF": gf, "GA": ga, "GD": gd, "PTS": pts,
            "WinRate": round(w / p * 100, 1),
            "Form5": form5["FormString"]
        })

    table = pd.DataFrame(rows).sort_values(by=["PTS", "GD", "GF"], ascending=False).reset_index(drop=True)
    table["Rank"] = table.index + 1
    return table[["Rank", "Team", "P", "W", "D", "L", "GF", "GA", "GD", "PTS", "WinRate", "Form5"]]

def get_team_matches_detail(df, team, season=None):
    """
    Trả về danh sách chi tiết toàn bộ các trận đấu của một đội bóng cụ thể.
    """
    data = df[df["Season"] == season].copy() if season and "Season" in df.columns else df.copy()
    matches = data[(data["HomeTeam"] == team) | (data["AwayTeam"] == team)].sort_values("Date").reset_index(drop=True)

    records = []
    for idx, row in matches.iterrows():
        is_home = (row["HomeTeam"] == team)
        opp = row["AwayTeam"] if is_home else row["HomeTeam"]
        venue = "Sân nhà" if is_home else "Sân khách"
        gf = int(row["FTHG"] if is_home else row["FTAG"])
        ga = int(row["FTAG"] if is_home else row["FTHG"])

        if gf > ga:
            res_text = "Thắng"
            pts = 3
            badge = "W"
        elif gf == ga:
            res_text = "Hòa"
            pts = 1
            badge = "D"
        else:
            res_text = "Thua"
            pts = 0
            badge = "L"

        date_str = row["Date_ISO"] if "Date_ISO" in row else (row["Date"].strftime("%Y-%m-%d") if hasattr(row["Date"], "strftime") else str(row["Date"]))
        shots = int(row["HS"] if is_home else row["AS"]) if "HS" in row else 0
        sot = int(row["HST"] if is_home else row["AST"]) if "HST" in row else 0

        records.append({
            "Round": idx + 1,
            "Date": date_str,
            "Venue": venue,
            "Opponent": opp,
            "Score": f"{gf} - {ga}",
            "Result": res_text,
            "Badge": badge,
            "Points": pts,
            "GF": gf,
            "GA": ga,
            "Shots": shots,
            "SoT": sot
        })

    return pd.DataFrame(records)

def get_all_teams_summary(df):
    """
    Tổng hợp thống kê toàn diện của tất cả 34 câu lạc bộ có mặt trong 10 mùa giải:
    - Số mùa giải tham gia
    - Danh sách mùa giải
    - Tổng số trận đã đá
    - Thành tích Thắng - Hòa - Thua
    - Tổng điểm và điểm trung bình mỗi trận
    - Tỷ lệ thắng, Bàn thắng, Bàn thua, Hiệu số
    """
    records = []
    all_teams = sorted(set(df["HomeTeam"]).union(set(df["AwayTeam"])))
    for team in all_teams:
        m_h = df[df["HomeTeam"] == team]
        m_a = df[df["AwayTeam"] == team]
        tot_m = len(m_h) + len(m_a)
        if tot_m == 0:
            continue
        seasons = sorted(set(m_h["Season"]).union(set(m_a["Season"])))
        w_h = len(m_h[m_h["FTR"] == "H"])
        w_a = len(m_a[m_a["FTR"] == "A"])
        d_h = len(m_h[m_h["FTR"] == "D"])
        d_a = len(m_a[m_a["FTR"] == "D"])
        l_h = len(m_h[m_h["FTR"] == "A"])
        l_a = len(m_a[m_a["FTR"] == "H"])

        w = w_h + w_a
        d = d_h + d_a
        l = l_h + l_a
        pts = w * 3 + d
        gf = int(m_h["FTHG"].sum() + m_a["FTAG"].sum())
        ga = int(m_h["FTAG"].sum() + m_a["FTHG"].sum())
        gd = gf - ga

        records.append({
            "Team": team,
            "SeasonsCount": len(seasons),
            "Seasons": ", ".join([s.split("-")[0] + "/" + s.split("-")[1][-2:] for s in seasons]),
            "P": tot_m,
            "W": w,
            "D": d,
            "L": l,
            "PTS": pts,
            "PtsPerMatch": round(pts / tot_m, 2),
            "WinRate": round(w / tot_m * 100, 1),
            "GF": gf,
            "GA": ga,
            "GD": gd,
            "GF_Avg": round(gf / tot_m, 2),
            "GA_Avg": round(ga / tot_m, 2)
        })

    res_df = pd.DataFrame(records).sort_values(by=["PTS", "GD", "GF"], ascending=False).reset_index(drop=True)
    res_df["Rank"] = res_df.index + 1
    return res_df[["Rank", "Team", "SeasonsCount", "Seasons", "P", "W", "D", "L", "PTS", "PtsPerMatch", "WinRate", "GF", "GA", "GD", "GF_Avg", "GA_Avg"]]

