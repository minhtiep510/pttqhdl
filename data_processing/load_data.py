"""
Module tải, làm sạch và tạo đặc trưng dữ liệu bóng đá chuẩn theo yêu cầu đồ án:
1. Đồng bộ hóa tên đội bóng (Chuẩn hóa các biến thể tên gọi).
2. Xử lý dữ liệu khuyết thiếu & ngoại lai (Loại bỏ trận hoãn/hủy, điền giá trị hợp lý cho chỉ số phụ).
3. Chuẩn hóa định dạng thời gian ISO (YYYY-MM-DD) và ép kiểu số.
4. Tương thích mọi định dạng file CSV trong thư mục data/ (17-18.csv, EPL_2122.csv,...).
5. Tạo biến đặc trưng:
   - Điểm số từng trận (HomePoints, AwayPoints)
   - Hiệu số bàn thắng (GoalDifference), Tổng số bàn thắng (TotalGoals)
   - Chuỗi phong độ lăn 5 trận và 10 trận gần nhất (Rolling Averages).
"""

import os
import glob
import pandas as pd
import numpy as np

DEFAULT_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

# 1. Bảng đồng bộ hóa tên đội bóng chuẩn xác
TEAM_NAME_MAPPING = {
    "Manchester United": "Man United",
    "Manchester Utd": "Man United",
    "Man Utd": "Man United",
    "Manchester City": "Man City",
    "Man. City": "Man City",
    "Tottenham Hotspur": "Tottenham",
    "Spurs": "Tottenham",
    "Newcastle United": "Newcastle",
    "Newcastle Utd": "Newcastle",
    "Wolverhampton Wanderers": "Wolves",
    "Wolverhampton": "Wolves",
    "Nottingham Forest": "Nott'm Forest",
    "Nottingham": "Nott'm Forest",
    "Sheffield United": "Sheffield United",
    "Sheffield Utd": "Sheffield United",
    "Brighton and Hove Albion": "Brighton",
    "Brighton & Hove Albion": "Brighton",
    "West Ham United": "West Ham",
    "West Ham Utd": "West Ham",
    "Leicester City": "Leicester",
    "Leeds United": "Leeds",
    "Norwich City": "Norwich",
    "Luton Town": "Luton",
    "Aston Villa": "Aston Villa",
    "Crystal Palace": "Crystal Palace",
    "Bournemouth": "Bournemouth",
    "Brentford": "Brentford",
    "Fulham": "Fulham",
    "Everton": "Everton",
    "Burnley": "Burnley",
    "Watford": "Watford",
    "Southampton": "Southampton",
    "Ipswich Town": "Ipswich",
    "Ipswich": "Ipswich",
    "Huddersfield Town": "Huddersfield",
    "Huddersfield": "Huddersfield",
    "West Bromwich Albion": "West Brom",
    "West Brom": "West Brom",
    "Swansea City": "Swansea",
    "Swansea": "Swansea",
    "Stoke City": "Stoke",
    "Stoke": "Stoke",
    "Cardiff City": "Cardiff",
    "Cardiff": "Cardiff"
}

def clean_match_data(df, season_code=None):
    """
    Tiền xử lý và chuẩn hóa dữ liệu sơ bộ.
    """
    df = df.copy()

    # Dọn dẹp tên cột
    cleaned_cols = []
    for c in df.columns:
        c_str = str(c).strip()
        if " " in c_str and ("Div" in c_str or "Date" in c_str):
            c_str = c_str.split()[-1].strip()
        cleaned_cols.append(c_str)
    df.columns = cleaned_cols

    # Kiểm tra các cột bắt buộc
    required_cols = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Thiếu các cột dữ liệu bắt buộc: {missing}")

    # Xử lý các trận đấu hoãn/hủy (loại bỏ nếu FTHG, FTAG hoặc FTR bị trống)
    df = df.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]).copy()
    
    # Lọc bỏ các dòng ngoại lai nếu FTR không phải H, D, A
    df = df[df["FTR"].astype(str).str.strip().isin(["H", "D", "A"])].copy()

    # Chuẩn hóa thời gian sang định dạng chuẩn ISO (YYYY-MM-DD)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date"]).copy()
    df["Date_ISO"] = df["Date"].dt.strftime("%Y-%m-%d")

    # Ép kiểu dữ liệu số cho các cột bàn thắng
    df["FTHG"] = pd.to_numeric(df["FTHG"], errors="coerce").fillna(0).astype(int)
    df["FTAG"] = pd.to_numeric(df["FTAG"], errors="coerce").fillna(0).astype(int)
    df["FTR"] = df["FTR"].astype(str).str.strip()

    # Đồng bộ hóa tên đội bóng
    df["HomeTeam"] = df["HomeTeam"].astype(str).str.strip().replace(TEAM_NAME_MAPPING)
    df["AwayTeam"] = df["AwayTeam"].astype(str).str.strip().replace(TEAM_NAME_MAPPING)

    # Điền giá trị mặc định hợp lý cho các trường thống kê phụ nếu bị khuyết
    numeric_defaults = {
        "HTHG": 0, "HTAG": 0,
        "HS": 10, "AS": 10,
        "HST": 3, "AST": 3,
        "HC": 4, "AC": 4,
        "HF": 10, "AF": 10,
        "HY": 1, "AY": 1,
        "HR": 0, "AR": 0
    }
    for col, def_val in numeric_defaults.items():
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(def_val).astype(int)
        else:
            df[col] = def_val

    # Gán mùa giải
    if season_code:
        df["Season"] = season_code
    elif "Season" not in df.columns:
        df["Season"] = "Unknown"

    # ==================== TẠO BIẾN ĐẶC TRƯNG ====================
    df["HomePoints"] = df["FTR"].map({"H": 3, "D": 1, "A": 0}).astype(int)
    df["AwayPoints"] = df["FTR"].map({"A": 3, "D": 1, "H": 0}).astype(int)
    df["GoalDifference"] = df["FTHG"] - df["FTAG"]
    df["TotalGoals"] = df["FTHG"] + df["FTAG"]
    df["Over25"] = (df["TotalGoals"] > 2.5).astype(int)
    df["BTTS"] = ((df["FTHG"] > 0) & (df["FTAG"] > 0)).astype(int)

    df = df.sort_values("Date").reset_index(drop=True)
    return df

def add_rolling_features(df):
    """
    Tính chuỗi phong độ lăn 5 trận và 10 trận gần nhất (Rolling Averages 5 & 10 matches)
    TÍNH ĐẾN TRƯỚC THỜI ĐIỂM DIỄN RA MỖI TRẬN ĐẤU (Không bị data leakage).
    Tối ưu hóa bộ nhớ và tốc độ thực thi.
    """
    df = df.sort_values("Date").reset_index(drop=True)
    teams = sorted(list(set(df["HomeTeam"]).union(set(df["AwayTeam"]))))

    roll_cols = {
        "Home_Roll_Pts_5": [], "Home_Roll_GF_5": [], "Home_Roll_GA_5": [],
        "Away_Roll_Pts_5": [], "Away_Roll_GF_5": [], "Away_Roll_GA_5": [],
        "Home_Roll_Pts_10": [], "Home_Roll_GF_10": [], "Home_Roll_GA_10": [],
        "Away_Roll_Pts_10": [], "Away_Roll_GF_10": [], "Away_Roll_GA_10": []
    }

    team_history = {t: [] for t in teams}

    for idx, row in df.iterrows():
        h_team = row["HomeTeam"]
        a_team = row["AwayTeam"]

        # 1. HomeTeam rolling
        h_hist = team_history.get(h_team, [])
        for n in [5, 10]:
            recent = h_hist[-n:] if len(h_hist) > 0 else []
            if recent:
                roll_cols[f"Home_Roll_Pts_{n}"].append(round(float(np.mean([x[0] for x in recent])), 2))
                roll_cols[f"Home_Roll_GF_{n}"].append(round(float(np.mean([x[1] for x in recent])), 2))
                roll_cols[f"Home_Roll_GA_{n}"].append(round(float(np.mean([x[2] for x in recent])), 2))
            else:
                roll_cols[f"Home_Roll_Pts_{n}"].append(1.0)
                roll_cols[f"Home_Roll_GF_{n}"].append(1.2)
                roll_cols[f"Home_Roll_GA_{n}"].append(1.2)

        # 2. AwayTeam rolling
        a_hist = team_history.get(a_team, [])
        for n in [5, 10]:
            recent = a_hist[-n:] if len(a_hist) > 0 else []
            if recent:
                roll_cols[f"Away_Roll_Pts_{n}"].append(round(float(np.mean([x[0] for x in recent])), 2))
                roll_cols[f"Away_Roll_GF_{n}"].append(round(float(np.mean([x[1] for x in recent])), 2))
                roll_cols[f"Away_Roll_GA_{n}"].append(round(float(np.mean([x[2] for x in recent])), 2))
            else:
                roll_cols[f"Away_Roll_Pts_{n}"].append(1.0)
                roll_cols[f"Away_Roll_GF_{n}"].append(1.0)
                roll_cols[f"Away_Roll_GA_{n}"].append(1.4)

        # 3. Update history
        if h_team not in team_history:
            team_history[h_team] = []
        if a_team not in team_history:
            team_history[a_team] = []

        team_history[h_team].append((row["HomePoints"], row["FTHG"], row["FTAG"]))
        team_history[a_team].append((row["AwayPoints"], row["FTAG"], row["FTHG"]))

    rolling_df = pd.DataFrame(roll_cols, index=df.index)
    return pd.concat([df, rolling_df], axis=1)

def parse_season_from_filename(filename):
    """
    Nhận diện mùa giải thông minh từ tên file:
    - 17-18.csv -> 2017-2018
    - 26-27.csv -> 2026-2027
    - EPL_17-18.csv -> 2017-2018
    - EPL_2122.csv  -> 2021-2022
    """
    base = os.path.basename(filename).replace(".csv", "").replace("EPL_", "").replace("premier_league_", "").strip()
    if "-" in base:
        parts = base.split("-")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            y1 = parts[0] if len(parts[0]) == 4 else f"20{parts[0]}"
            y2 = parts[1] if len(parts[1]) == 4 else f"20{parts[1]}"
            return f"{y1}-{y2}"
    elif "_" in base:
        parts = base.split("_")
        if len(parts) >= 2 and parts[-2].isdigit() and parts[-1].isdigit():
            y1 = parts[-2] if len(parts[-2]) == 4 else f"20{parts[-2]}"
            y2 = parts[-1] if len(parts[-1]) == 4 else f"20{parts[-1]}"
            return f"{y1}-{y2}"
    elif len(base) == 4 and base.isdigit():
        return f"20{base[:2]}-20{base[2:]}"
    return base

def load_all_data(data_dir=DEFAULT_DATA_DIR, add_rolling=True):
    """
    Tải toàn bộ dữ liệu từ TẤT CẢ các file CSV trong thư mục data/, làm sạch và tạo đặc trưng đầy đủ.
    """
    pattern = os.path.join(data_dir, "*.csv")
    files = sorted(glob.glob(pattern))

    if not files:
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu nào trong: {data_dir}")

    dfs = []
    for filepath in files:
        season_name = parse_season_from_filename(filepath)
        try:
            raw_df = pd.read_csv(filepath)
            cleaned = clean_match_data(raw_df, season_code=season_name)
            dfs.append(cleaned)
        except Exception as e:
            print(f"Lỗi khi đọc file {os.path.basename(filepath)}: {e}")

    if not dfs:
        raise ValueError("Không có dữ liệu hợp lệ nào được tải.")

    combined = pd.concat(dfs, ignore_index=True)
    combined = combined.drop_duplicates(subset=["Season", "Date", "HomeTeam", "AwayTeam"]).sort_values("Date").reset_index(drop=True)

    if add_rolling:
        combined = add_rolling_features(combined)

    return combined

def load_season_data(season="2324", data_dir=DEFAULT_DATA_DIR):
    """Tải một mùa giải cụ thể."""
    pattern = os.path.join(data_dir, f"*{season}*.csv")
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f"Không tìm thấy file mùa giải {season}")
    raw_df = pd.read_csv(files[0])
    season_name = parse_season_from_filename(files[0])
    cleaned = clean_match_data(raw_df, season_code=season_name)
    return add_rolling_features(cleaned)

if __name__ == "__main__":
    df = load_all_data()
    print("=== DỮ LIỆU SAU KHI TIỀN XỬ LÝ & TẠO ĐẶC TRƯNG ===")
    print(f"Tổng số trận: {len(df)}")
    print(f"Các mùa giải đã nạp: {sorted(list(df['Season'].unique()))}")
    print("\nVí dụ các cột Rolling 5 & 10 trận:")
    print(df[["Date_ISO", "Season", "HomeTeam", "AwayTeam", "Home_Roll_Pts_5", "Away_Roll_Pts_5", "GoalDifference", "TotalGoals"]].head(10))
