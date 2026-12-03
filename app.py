"""
Football Analytics & Match Prediction Application
Giao diện trực quan hóa thể thao cao cấp (Sports Analytics Dashboard):
1.  Hồ sơ & Thống kê Chi tiết Từng Đội Bóng (Single Team Explorer)
2.  So sánh Đối đầu & Dự đoán Đội Thắng (5 Mô hình ML & Deep Learning)
3.  Khám phá Dữ liệu Toàn giải (League Overview & Correlation EDA)
4.  Bảng Xếp Hạng & Thống kê Sân nhà / Sân khách (Standings)
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from data_processing.load_data import load_all_data, load_season_data
from analysis.form_analysis import (
    get_recent_form,
    get_points_momentum,
    get_home_away_form,
    get_home_form_table,
    get_away_form_table,
    get_league_standings,
    get_team_matches_detail,
    get_all_teams_summary
)
from analysis.goal_analysis import (
    get_descriptive_stats,
    get_correlation_analysis,
    get_team_goal_stats
)
from analysis.h2h_analysis import (
    get_head_to_head_summary,
    get_head_to_head_matches
)
import importlib
import analysis.ml_features as _ml_feat_mod
import analysis.train_models as _ml_train_mod
import analysis.predict_models as _ml_pred_mod
import visualization.charts as _charts_mod
importlib.reload(_ml_feat_mod)
importlib.reload(_ml_train_mod)
importlib.reload(_ml_pred_mod)
importlib.reload(_charts_mod)

from analysis.train_models import train_and_compare_models
from analysis.predict_models import (
    load_ml_artifacts,
    predict_match_all_models
)

from visualization.charts import (
    plot_radar_metrics,
    plot_single_team_radar,
    plot_momentum_trend,
    plot_single_team_momentum,
    plot_h2h_donut,
    plot_home_away_bars,
    plot_single_team_home_away,
    plot_correlation_heatmap,
    plot_goal_distribution,
    plot_step21_time_series,
    plot_standings_overview,
    plot_ml_benchmark,
    plot_ml_confusion_matrix,
    plot_ml_win_probabilities
)

def render_form_badges_html(form_list):
    """Tạo HTML hiển thị huy hiệu W/D/L bo góc hiện đại."""
    if not form_list:
        return "<span>Chưa có dữ liệu</span>"
    html = "<div style='display: flex; gap: 8px; align-items: center;'>"
    color_map = {
        "W": ("#16a34a", "Thắng"),
        "D": ("#d97706", "Hòa"),
        "L": ("#dc2626", "Thua")
    }
    for res in form_list:
        bg, title = color_map.get(res, ("#64748b", "Không xác định"))
        html += f"<span title='{title}' style='background-color: {bg}; color: white; font-weight: 800; font-size: 13px; width: 28px; height: 28px; border-radius: 6px; display: inline-flex; align-items: center; justify-content: center; box-shadow: 0 2px 4px rgba(0,0,0,0.15);'>{res}</span>"
    html += "</div>"
    return html

def calculate_league_average_metrics(df):
    """Tính đúng chỉ số trung bình thực tế của toàn giải trên cùng thang đo 6 trục Radar."""
    n_matches = len(df)
    if n_matches == 0:
        return {"Attack": 50, "Defense": 50, "Accuracy": 50, "ChanceCreation": 50, "CornerThreat": 50, "Discipline": 50}

    tot_appearances = n_matches * 2.0
    total_goals = float(df["FTHG"].sum() + df["FTAG"].sum())
    total_shots = float((df["HS"].sum() if "HS" in df.columns else 0) + (df["AS"].sum() if "AS" in df.columns else 0))
    total_corners = float((df["HC"].sum() if "HC" in df.columns else 0) + (df["AC"].sum() if "AC" in df.columns else 0))
    total_cards = float((df["HY"].sum() if "HY" in df.columns else 0) + (df["AY"].sum() if "AY" in df.columns else 0))

    avg_scored = total_goals / tot_appearances
    avg_conceded = total_goals / tot_appearances
    shot_conv_rate = (total_goals / total_shots * 100.0) if total_shots > 0 else 11.0
    avg_shots = total_shots / tot_appearances
    avg_corners = total_corners / tot_appearances
    avg_cards = total_cards / tot_appearances

    return {
        "Attack": min(100, max(10, (avg_scored / 2.5) * 100)),
        "Defense": min(100, max(10, (2.5 - avg_conceded) / 2.0 * 100)),
        "Accuracy": min(100, max(10, shot_conv_rate * 4.0)),
        "ChanceCreation": min(100, max(10, (avg_shots / 18.0) * 100)),
        "CornerThreat": min(100, max(10, (avg_corners / 8.0) * 100)),
        "Discipline": min(100, max(10, (4.0 - avg_cards) / 3.0 * 100)),
    }


def calculate_single_team_metrics(df, team):
    """Tính các chỉ số năng lực 6 chiều cho Radar Chart."""
    s = get_team_goal_stats(df, team)
    m_h = df[df["HomeTeam"] == team]
    m_a = df[df["AwayTeam"] == team]
    tot = len(m_h) + len(m_a)
    if tot == 0:
        return {"Attack": 50, "Defense": 50, "Accuracy": 50, "ChanceCreation": 50, "CornerThreat": 50, "Discipline": 50}

    cards = (m_h["HY"].sum() if "HY" in m_h.columns else 0) + (m_a["AY"].sum() if "AY" in m_a.columns else 0)
    corners = (m_h["HC"].sum() if "HC" in m_h.columns else 0) + (m_a["AC"].sum() if "AC" in m_a.columns else 0)
    
    return {
        "Attack": min(100, max(10, (s.get("AvgScored", 1.2) / 2.5) * 100)),
        "Defense": min(100, max(10, (2.5 - s.get("AvgConceded", 1.2)) / 2.0 * 100)),
        "Accuracy": min(100, max(10, s.get("ShotConversionRate", 15) * 4.0)),
        "ChanceCreation": min(100, max(10, ((s.get("Shots", 0) / tot) / 18.0) * 100)),
        "CornerThreat": min(100, max(10, ((corners / tot) / 8.0) * 100)),
        "Discipline": min(100, max(10, (4.0 - (cards / tot)) / 3.0 * 100))
    }

def run_streamlit_app():
    import streamlit as st

    st.set_page_config(
        page_title="Football Analytics & Match Prediction",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Custom CSS giao diện bóng đá cao cấp
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&display=swap');
        html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', sans-serif; }
        
        /* Banner Header */
        .app-hero {
            background: linear-gradient(135deg, #1e1b4b 0%, #312e81 50%, #0369a1 100%);
            color: #ffffff;
            padding: 22px 28px;
            border-radius: 14px;
            margin-bottom: 22px;
            box-shadow: 0 10px 25px -5px rgba(30, 27, 75, 0.4);
            border: 1px solid rgba(255, 255, 255, 0.1);
        }
        .app-hero h1 { font-size: 26px; font-weight: 800; margin: 0; color: #ffffff; }
        .app-hero p { margin: 6px 0 0 0; color: #cbd5e1; font-size: 14px; }

        /* Metric Box */
        .metric-box {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 16px;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
            transition: transform 0.15s ease;
        }
        .metric-box:hover { transform: translateY(-2px); box-shadow: 0 8px 15px -3px rgba(0, 0, 0, 0.08); }
        .metric-label { font-size: 12px; font-weight: 700; color: #64748b; text-transform: uppercase; letter-spacing: 0.5px; }
        .metric-value { font-size: 24px; font-weight: 800; color: #0f172a; margin-top: 4px; }
        .metric-sub { font-size: 12px; color: #0284c7; font-weight: 600; margin-top: 2px; }

        /* Matchup Banner */
        .matchup-card {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            color: white;
            border-radius: 16px;
            padding: 24px;
            margin-bottom: 24px;
            border: 1px solid #334155;
            box-shadow: 0 10px 20px -5px rgba(0,0,0,0.3);
        }
        </style>
    """, unsafe_allow_html=True)

    # Header Banner
    st.markdown("""
        <div class="app-hero">
            <h1>HỆ THỐNG PHÂN TÍCH DỮ LIỆU & NHẬN ĐỊNH BÓNG ĐÁ</h1>
            <p>Môn Phân tích và Trực quan hóa Dữ liệu • Khám phá phong độ, lịch sử đối đầu &amp; dự đoán đội thắng bằng 5 mô hình ML/DL</p>
        </div>
    """, unsafe_allow_html=True)

    # Tải dữ liệu
    @st.cache_data
    def get_data():
        return load_all_data()

    @st.cache_resource
    def _load_ml_cached(cache_key):
        return load_ml_artifacts(df=get_data())

    def get_ml_bundle():
        csv_p = os.path.join(PROJECT_ROOT, "results", "model_comparison.csv")
        mlp_p = os.path.join(PROJECT_ROOT, "models", "neural_network_mlp.joblib")
        k1 = os.path.getmtime(csv_p) if os.path.exists(csv_p) else 0.0
        k2 = os.path.getmtime(mlp_p) if os.path.exists(mlp_p) else 0.0
        return _load_ml_cached((k1, k2))

    try:
        df = get_data()
    except Exception as e:
        st.error(f"Lỗi tải dữ liệu: {e}")
        return

    seasons = ["Tất cả mùa giải"] + sorted(list(df["Season"].dropna().unique()), reverse=True)
    all_teams = sorted(list(set(df["HomeTeam"]).union(set(df["AwayTeam"]))))

    # Sidebar Navigation - Tách bạch rõ ràng các chế độ
    st.sidebar.markdown("### ĐIỀU HƯỚNG DASHBOARD")
    nav_mode = st.sidebar.radio(
        "Chọn chế độ xem:",
        [
            "Xem Chi Tiết Từng Đội",
            "So Sánh & Nhận Định Cặp Đấu",
            "Khám Phá Toàn Giải (EDA)",
            "Bảng Xếp Hạng & Sân Nhà/Khách",
            "Tra Cứu Toàn Bộ Dữ Liệu (All Data)",
            "Dự Đoán AI & So Sánh 5 Mô Hình"
        ],
        index=0
    )

    if nav_mode not in ("Tra Cứu Toàn Bộ Dữ Liệu (All Data)", "Dự Đoán AI & So Sánh 5 Mô Hình"):
        st.sidebar.markdown("---")
        st.sidebar.markdown("### BỘ LỌC DỮ LIỆU")
        selected_season = st.sidebar.selectbox("Mùa giải:", seasons, index=0)
        df_filtered = df if selected_season == "Tất cả mùa giải" else df[df["Season"] == selected_season]
        # Danh sách các đội bóng khả dụng (Tất cả 34 đội nếu chọn Tất cả mùa giải, hoặc 20 đội của mùa đó)
        available_teams = all_teams if selected_season == "Tất cả mùa giải" else sorted(list(set(df_filtered["HomeTeam"]).union(set(df_filtered["AwayTeam"]))))
    else:
        selected_season = "Tất cả mùa giải"
        df_filtered = df
        available_teams = all_teams

    # =========================================================================
    # CHẾ ĐỘ 1: XEM CHI TIẾT TỪNG ĐỘI (SINGLE TEAM EXPLORER)
    # =========================================================================
    if nav_mode == "Xem Chi Tiết Từng Đội":
        st.sidebar.markdown("---")
        st.sidebar.markdown("### CHỌN ĐỘI BÓNG")
        default_team_idx = available_teams.index("Arsenal") if "Arsenal" in available_teams else 0
        selected_team = st.sidebar.selectbox("Câu lạc bộ:", available_teams, index=default_team_idx)
        n_form = st.sidebar.radio("Số trận chuỗi phong độ:", [5, 10], index=0)

        # Lấy thông tin đội
        standings = get_league_standings(df_filtered)
        team_stand = standings[standings["Team"] == selected_team]
        rank_val = int(team_stand["Rank"].iloc[0]) if len(team_stand) > 0 else "N/A"
        pts_val = int(team_stand["PTS"].iloc[0]) if len(team_stand) > 0 else 0
        w_val = int(team_stand["W"].iloc[0]) if len(team_stand) > 0 else 0
        d_val = int(team_stand["D"].iloc[0]) if len(team_stand) > 0 else 0
        l_val = int(team_stand["L"].iloc[0]) if len(team_stand) > 0 else 0
        gf_val = int(team_stand["GF"].iloc[0]) if len(team_stand) > 0 else 0
        ga_val = int(team_stand["GA"].iloc[0]) if len(team_stand) > 0 else 0
        gd_val = int(team_stand["GD"].iloc[0]) if len(team_stand) > 0 else 0
        win_rate = float(team_stand["WinRate"].iloc[0]) if len(team_stand) > 0 else 0.0

        form_data = get_recent_form(df_filtered, selected_team, n=n_form)
        goal_stats = get_team_goal_stats(df_filtered, selected_team)
        ha_stats = get_home_away_form(df_filtered, selected_team)
        momentum = get_points_momentum(df_filtered, selected_team)

        st.subheader(f"HỒ SƠ CÂU LẠC BỘ: {selected_team.upper()} ({selected_season})")

        # 4 Thẻ KPI lớn
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        with kpi1:
            st.markdown(f"""
                <div class="metric-box">
                    <div class="metric-label">Thứ hạng hiện tại</div>
                    <div class="metric-value">Hạng {rank_val} <span style="font-size: 16px; color: #64748b;">({pts_val} điểm)</span></div>
                    <div class="metric-sub">{w_val} Thắng • {d_val} Hòa • {l_val} Thua</div>
                </div>
            """, unsafe_allow_html=True)

        with kpi2:
            st.markdown(f"""
                <div class="metric-box">
                    <div class="metric-label">Hiệu số bàn thắng</div>
                    <div class="metric-value">{'+' if gd_val > 0 else ''}{gd_val}</div>
                    <div class="metric-sub">{gf_val} Bàn thắng • {ga_val} Bàn thua</div>
                </div>
            """, unsafe_allow_html=True)

        with kpi3:
            st.markdown(f"""
                <div class="metric-box">
                    <div class="metric-label">Tỷ lệ thắng chung cuộc</div>
                    <div class="metric-value">{win_rate}%</div>
                    <div class="metric-sub">Sút trúng đích: {goal_stats.get('ShotsOnTarget', 0)} lần</div>
                </div>
            """, unsafe_allow_html=True)

        with kpi4:
            badges_html = render_form_badges_html(form_data["FormList"])
            st.markdown(f"""
                <div class="metric-box">
                    <div class="metric-label">Phong độ {n_form} trận gần nhất</div>
                    <div style="margin-top: 6px;">{badges_html}</div>
                    <div class="metric-sub">{form_data['TotalPoints']} điểm • TB {form_data['AvgPoints']} đ/trận</div>
                </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # 2 Cột biểu đồ: Radar năng lực 1 đội + So sánh sân nhà/khách
        c_radar, c_ha = st.columns([1, 1])
        with c_radar:
            st.subheader("1. Hồ Sơ Năng Lực Chiến Thuật (Radar Chart)")
            team_metrics = calculate_single_team_metrics(df_filtered, selected_team)
            league_metrics = calculate_league_average_metrics(df_filtered)
            fig_team_radar = plot_single_team_radar(team_metrics, selected_team, league_metrics=league_metrics)
            st.pyplot(fig_team_radar)
            st.caption("💡 **Cách đọc biểu đồ:** Đa giác đứt đoạn đỏ được tính trực tiếp từ trung bình thực tế của toàn giải ở từng chỉ số. Trục vươn ra ngoài đường đỏ là thế mạnh vượt trên mức TB giải, nằm bên trong là điểm cần cải thiện.")

        with c_ha:
            st.subheader("2. Hiệu Suất Sân Nhà vs Sân Khách")
            h_stat = ha_stats.get("Home", {})
            a_stat = ha_stats.get("Away", {})
            
            sub_col1, sub_col2 = st.columns(2)
            with sub_col1:
                st.markdown(f"""
                    <div class="metric-box" style="border-left: 4px solid #0284c7;">
                        <div class="metric-label">Sân nhà (Home)</div>
                        <div class="metric-value">{h_stat.get('WinRate', 0)}% <span style="font-size: 14px; font-weight: normal;">thắng</span></div>
                        <div class="metric-sub">{h_stat.get('W', 0)}T - {h_stat.get('D', 0)}H - {h_stat.get('L', 0)}B • TB {h_stat.get('GF_Avg', 0)} bàn</div>
                    </div>
                """, unsafe_allow_html=True)
            with sub_col2:
                st.markdown(f"""
                    <div class="metric-box" style="border-left: 4px solid #e11d48;">
                        <div class="metric-label">Sân khách (Away)</div>
                        <div class="metric-value">{a_stat.get('WinRate', 0)}% <span style="font-size: 14px; font-weight: normal;">thắng</span></div>
                        <div class="metric-sub">{a_stat.get('W', 0)}T - {a_stat.get('D', 0)}H - {a_stat.get('L', 0)}B • TB {a_stat.get('GF_Avg', 0)} bàn</div>
                    </div>
                """, unsafe_allow_html=True)

            # Vẽ bar chart sân nhà vs sân khách của riêng đội
            fig_ha_single = plot_single_team_home_away(h_stat, a_stat, selected_team)
            st.pyplot(fig_ha_single)
            st.caption("💡 **Ghi chú trực quan:** Cột tỷ lệ thắng (%) và các chỉ số bàn thắng, bàn thua trung bình mỗi trận được phân tách thành 2 thang đo chuẩn hóa giúp đối chiếu rõ ràng ưu thế sân nhà.")

        st.markdown("---")
        st.subheader("3. Tiến Trình Tích Lũy Điểm Số Theo Vòng Đấu (Gameweek Momentum)")
        mom = get_points_momentum(df_filtered, selected_team)
        fig_mom = plot_single_team_momentum(mom, selected_team)
        st.pyplot(fig_mom)
        st.caption("💡 **Cách đọc biểu đồ:** Đường biểu diễn điểm tích lũy của đội qua từng vòng đấu. Các điểm màu: Xanh lá (Thắng +3đ), Vàng (Hòa +1đ), Đỏ (Thua +0đ).")

        st.markdown("---")
        # Bảng Lịch sử thi đấu chi tiết
        st.subheader("4. Chi Tiết Toàn Bộ Trận Đấu Trong Mùa Giải")
        matches_detail = get_team_matches_detail(df_filtered, selected_team)

        venue_filter = st.radio("Lọc theo địa điểm:", ["Tất cả trận đấu", "Chỉ sân nhà", "Chỉ sân khách"], horizontal=True)
        if venue_filter == "Chỉ sân nhà":
            matches_display = matches_detail[matches_detail["Venue"] == "Sân nhà"]
        elif venue_filter == "Chỉ sân khách":
            matches_display = matches_detail[matches_detail["Venue"] == "Sân khách"]
        else:
            matches_display = matches_detail

        st.dataframe(
            matches_display[["Round", "Date", "Venue", "Opponent", "Score", "Result", "Points", "GF", "GA", "Shots", "SoT"]].rename(columns={
                "Round": "Vòng",
                "Date": "Ngày",
                "Venue": "Sân đấu",
                "Opponent": "Đối thủ",
                "Score": "Tỷ số",
                "Result": "Kết quả",
                "Points": "Điểm",
                "GF": "Bàn thắng",
                "GA": "Bàn thua",
                "Shots": "Cú sút",
                "SoT": "Sút trúng đích"
            }),
            use_container_width=True,
            hide_index=True
        )

    # =========================================================================
    # CHẾ ĐỘ 2: SO SÁNH & NHẬN ĐỊNH CẶP ĐẤU (HEAD-TO-HEAD PREDICTOR)
    # =========================================================================
    elif nav_mode == "So Sánh & Nhận Định Cặp Đấu":
        st.sidebar.markdown("---")
        st.sidebar.markdown("### CHỌN CẶP ĐẤU")
        home_default = available_teams.index("Arsenal") if "Arsenal" in available_teams else 0
        away_default = available_teams.index("Man City") if "Man City" in available_teams else min(1, len(available_teams)-1)

        home_team = st.sidebar.selectbox("Đội Nhà (Home Team):", available_teams, index=home_default)
        away_team = st.sidebar.selectbox("Đội Khách (Away Team):", available_teams, index=away_default)
        h2h_limit = st.sidebar.slider("Số trận đối đầu gần nhất tra cứu:", 5, 20, 10)

        if home_team == away_team:
            st.error("Vui lòng chọn 2 đội bóng khác nhau để nhận định đối đầu!")
            return

        loaded_models, feature_cols, ml_results_df, _ = get_ml_bundle()
        ml_out = predict_match_all_models(df, home_team, away_team, loaded_models, feature_cols, ml_results_df)
        best_pred = ml_out.get("BestPrediction", {})
        ens = ml_out.get("Ensemble", {})
        h2h_sum = get_head_to_head_summary(df, home_team, away_team, n=h2h_limit)
        h2h_matches = get_head_to_head_matches(df, home_team, away_team, n=h2h_limit)

        # Matchup Live Banner (Dự đoán đội thắng theo 5 mô hình ML/DL - 40 đặc trưng)
        f_live = ml_out["Features"]
        st.markdown(f"""
            <div class="matchup-card">
                <div style="display: flex; justify-content: space-between; align-items: center; text-align: center;">
                    <div style="flex: 1;">
                        <span style="font-size: 12px; font-weight: 700; color: #38bdf8; text-transform: uppercase;">CHỦ NHÀ • SÂN NHÀ {f_live['Home_Points_venue_roll_5']:.2f} đ/trận</span>
                        <h2 style="font-size: 26px; font-weight: 800; color: #ffffff; margin: 4px 0;">{home_team}</h2>
                        <span style="font-size: 13px; color: #94a3b8;">5 trận gần nhất: <b>{f_live['Home_Points_roll_5']:.2f} đ/trận</b> • <b>{f_live['Home_GF_roll_5']:.2f} bàn</b></span>
                    </div>
                    <div style="padding: 0 24px;">
                        <span style="background: #22c55e; color: #0f172a; font-weight: 900; font-size: 13px; padding: 6px 14px; border-radius: 20px;">{best_pred.get('Predicted', 'VS').upper()}</span>
                        <div style="font-size: 12px; color: #cbd5e1; margin-top: 8px;">Mô hình tối ưu: <b>{ml_out['BestModel']}</b></div>
                    </div>
                    <div style="flex: 1;">
                        <span style="font-size: 12px; font-weight: 700; color: #f43f5e; text-transform: uppercase;">ĐỘI KHÁCH • SÂN KHÁCH {f_live['Away_Points_venue_roll_5']:.2f} đ/trận</span>
                        <h2 style="font-size: 26px; font-weight: 800; color: #ffffff; margin: 4px 0;">{away_team}</h2>
                        <span style="font-size: 13px; color: #94a3b8;">5 trận gần nhất: <b>{f_live['Away_Points_roll_5']:.2f} đ/trận</b> • <b>{f_live['Away_GF_roll_5']:.2f} bàn</b></span>
                    </div>
                </div>
            </div>
        """, unsafe_allow_html=True)

        # Thanh xác suất dự đoán đội thắng từ 5 mô hình ML/DL
        st.subheader(f"Xác Suất Dự Đoán Đội Thắng — {ml_out['BestModel']} (Tối ưu Log-Loss)")
        m_c1, m_c2, m_c3 = st.columns(3)
        m_c1.metric(f"{home_team} Thắng (H)", f"{best_pred.get('HomeWinProb', 0)}%", delta=f"TB 5 mô hình: {ens.get('Home', 0)}%")
        m_c2.metric("Kết quả Hòa (D)", f"{best_pred.get('DrawProb', 0)}%", delta=f"TB 5 mô hình: {ens.get('Draw', 0)}%")
        m_c3.metric(f"{away_team} Thắng (A)", f"{best_pred.get('AwayWinProb', 0)}%", delta=f"TB 5 mô hình: {ens.get('Away', 0)}%")

        st.markdown("<br>", unsafe_allow_html=True)

        col_left, col_right = st.columns([1, 1])
        with col_left:
            st.subheader("1. So Sánh Tương Quan Sức Mạnh (Radar Chart)")
            m1 = calculate_single_team_metrics(df_filtered, home_team)
            m2 = calculate_single_team_metrics(df_filtered, away_team)
            league_metrics_cmp = calculate_league_average_metrics(df_filtered)
            fig_radar_cmp = plot_radar_metrics(m1, m2, home_team, away_team, league_metrics=league_metrics_cmp)
            st.pyplot(fig_radar_cmp)
            st.caption("💡 **Cách đọc biểu đồ:** Đa giác đứt đoạn xám thể hiện mức trung bình thực tế của toàn giải trên từng trục. Điểm số cụ thể của 2 đội và TB giải được ghi trực tiếp tại mỗi tiêu chí.")

        with col_right:
            st.subheader("2. Dự Đoán Đội Thắng Theo 5 Mô Hình ML & Deep Learning")
            fig_ml_cmp = plot_ml_win_probabilities(ml_out["ProbsDict"], home_team, away_team)
            st.pyplot(fig_ml_cmp)
            st.caption("💡 **Cách đọc biểu đồ:** Mỗi thanh thể hiện phân bổ xác suất Thắng nhà (Xanh) – Hòa (Xám) – Thắng khách (Đỏ) của từng mô hình học máy.")

            st.write("**Tổng hợp nhận định chi tiết từ cả 5 mô hình:**")
            ml_tbl = pd.DataFrame(ml_out["PerModel"])[
                ["Model", "HomeWinProb", "DrawProb", "AwayWinProb", "Predicted", "Test_Accuracy", "Test_LogLoss"]
            ].rename(columns={
                "Model": "Mô hình",
                "HomeWinProb": f"{home_team} (%)",
                "DrawProb": "Hòa (%)",
                "AwayWinProb": f"{away_team} (%)",
                "Predicted": "Dự đoán",
                "Test_Accuracy": "Acc (%)",
                "Test_LogLoss": "Log-Loss"
            })
            st.dataframe(ml_tbl, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.subheader(f"3. Lịch Sử Đối Đầu Trực Tiếp ({h2h_sum.get('TotalMatches', 0)} trận gần nhất)")
        h_col1, h_col2 = st.columns([1, 1.4])
        with h_col1:
            fig_donut = plot_h2h_donut(h2h_sum)
            st.pyplot(fig_donut)
            st.write(f"- Tổng số bàn thắng xuất hiện: **{h2h_sum.get('TotalGoals', 0)} bàn**")
            st.write(f"- Trung bình bàn thắng mỗi trận đối đầu: **{h2h_sum.get('AvgTotalGoals', 0)} bàn**")
        with h_col2:
            st.write("**Chi tiết các trận đối đầu lịch sử:**")
            if h2h_matches:
                df_h2h_disp = pd.DataFrame(h2h_matches)
                desired_cols = ["Date", "HomeTeam", "Score", "AwayTeam", "Outcome", "TotalGoals"]
                avail_cols = [c for c in desired_cols if c in df_h2h_disp.columns]
                st.dataframe(df_h2h_disp[avail_cols].rename(columns={
                    "Date": "Ngày", "HomeTeam": "Đội nhà", "Score": "Tỷ số", "AwayTeam": "Đội khách", "Outcome": "Kết quả", "TotalGoals": "Tổng bàn thắng"
                }), hide_index=True)
            else:
                st.info("Chưa có dữ liệu đối đầu trong tập hiện tại.")

        st.markdown("---")
        c_m_trend, c_ha_bar = st.columns([1, 1])
        with c_m_trend:
            st.subheader("4. So Sánh Đà Điểm Số (Momentum Trend)")
            mom1 = get_points_momentum(df_filtered, home_team)
            mom2 = get_points_momentum(df_filtered, away_team)
            fig_mom_cmp = plot_momentum_trend(mom1, mom2, home_team, away_team)
            st.pyplot(fig_mom_cmp)
            st.caption("💡 **Ý nghĩa:** Đối chiếu đường đua điểm số tích lũy qua từng vòng đấu giữa hai đội để nhận biết đội bóng nào đang giữ phong độ ổn định hơn.")

        with c_ha_bar:
            st.subheader(f"5. Sân Nhà ({home_team}) vs Sân Khách ({away_team})")
            ha1 = get_home_away_form(df_filtered, home_team)
            ha2 = get_home_away_form(df_filtered, away_team)
            fig_ha_cmp = plot_home_away_bars(ha1, ha2, home_team, away_team)
            st.pyplot(fig_ha_cmp)
            st.caption("💡 **Ý nghĩa:** So sánh khả năng tận dụng lợi thế sân nhà của đội chủ nhà với bản lĩnh thi đấu xa nhà của đội khách.")

    # =========================================================================
    # CHẾ ĐỘ 3: KHÁM PHÁ TOÀN GIẢI (EDA & CORRELATION)
    # =========================================================================
    elif nav_mode == "Khám Phá Toàn Giải (EDA)":
        st.subheader(f"KHÁM PHÁ DỮ LIỆU TOÀN GIẢI ({selected_season})")
        desc = get_descriptive_stats(df_filtered)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Tổng số trận đấu", f"{desc.get('TotalMatches', 0)}")
        m2.metric("Bàn thắng TB/trận", f"{desc.get('AvgGoalsPerMatch', 0)} bàn")
        m3.metric("Chủ nhà Thắng (~45%)", f"{desc.get('HomeWinRate', 0)}%")
        m4.metric("Tỷ lệ Hòa (~25%)", f"{desc.get('DrawRate', 0)}%")
        m5.metric("Khách Thắng (~30%)", f"{desc.get('AwayWinRate', 0)}%")

        st.markdown("<br>", unsafe_allow_html=True)
        st.subheader("1. Phân Phối Bàn Thắng & Tỷ Lệ Ưu Thế Sân Nhà")
        fig_goal_dist = plot_goal_distribution(desc)
        st.pyplot(fig_goal_dist)
        st.caption("💡 **Ý nghĩa phân tích:** Ngoại hạng Anh có trung bình ~2.7 bàn/trận. Kịch bản 2 hoặc 3 bàn thắng chiếm đa số (~50% trận đấu), và đội chủ nhà nắm ưu thế lớn với tỷ lệ thắng áp đảo ~45%.")

        st.markdown("---")
        st.subheader("2. Ma Trận Tương Quan Kỹ Thuật (Correlation Matrix)")
        st.write("Khảo sát mức độ ảnh hưởng của các chỉ số chuyên môn tới khả năng giành chiến thắng:")
        corr_res = get_correlation_analysis(df_filtered)
        fig_corr = plot_correlation_heatmap(corr_res["CorrelationMatrix"])
        st.pyplot(fig_corr)
        st.caption("💡 **Cách đọc ma trận:** Các ô màu đỏ biểu thị tương quan thuận mạnh với chiến thắng. Trong đó, sút trúng đích (HST) và số bàn thắng (FTHG) là hai nhân tố quyết định chiến thắng lớn nhất.")

        st.markdown("**Nhận định rút trích từ phân tích tương quan:**")
        for ins in corr_res["Insights"]:
            st.markdown(f"- {ins}")

    # =========================================================================
    # CHẾ ĐỘ 4: BẢNG XẾP HẠNG & SÂN NHÀ / SÂN KHÁCH
    # =========================================================================
    elif nav_mode == "Bảng Xếp Hạng & Sân Nhà/Khách":
        st.subheader(f"BẢNG XẾP HẠNG GIẢI ĐẤU ({selected_season})")
        standings = get_league_standings(df_filtered)
        st.dataframe(
            standings.rename(columns={
                "Rank": "Hạng", "Team": "Câu lạc bộ", "P": "Trận", "W": "Thắng", "D": "Hòa", "L": "Thua",
                "GF": "Bàn thắng", "GA": "Bàn thua", "GD": "Hiệu số", "PTS": "Điểm", "WinRate": "Tỷ lệ thắng (%)", "Form5": "Phong độ 5 trận"
            }),
            use_container_width=True,
            hide_index=True
        )

        st.markdown("<br>", unsafe_allow_html=True)
        st.subheader("Trực Quan Hóa Bảng Xếp Hạng & Phân Tầng Mục Tiêu")
        fig_standings = plot_standings_overview(standings, selected_season)
        st.pyplot(fig_standings)
        st.caption("💡 **Phân tầng BXH:** Xanh dương (Top 4 - Champions League), Xanh ngọc (Top 5-6 - Europa League), Xám (Nhóm an toàn giữa bảng), Đỏ (Top 3 cuối bảng - Nguy cơ xuống hạng).")

        st.markdown("---")
        tab_h, tab_a = st.tabs(["Bảng Xếp Hạng Sân Nhà (Home Form)", "Bảng Xếp Hạng Sân Khách (Away Form)"])
        with tab_h:
            st.dataframe(get_home_form_table(df_filtered).rename(columns={
                "Rank": "Hạng", "Team": "Câu lạc bộ", "P": "Trận", "W": "Thắng", "D": "Hòa", "L": "Thua",
                "GF": "Bàn thắng", "GA": "Bàn thua", "GD": "Hiệu số", "PTS": "Điểm", "WinRate": "Tỷ lệ thắng (%)",
                "GF_Avg": "BT TB", "GA_Avg": "BThua TB", "Shots_Avg": "Sút TB", "SoT_Avg": "Trúng đích TB"
            }), use_container_width=True, hide_index=True)
        with tab_a:
            st.dataframe(get_away_form_table(df_filtered).rename(columns={
                "Rank": "Hạng", "Team": "Câu lạc bộ", "P": "Trận", "W": "Thắng", "D": "Hòa", "L": "Thua",
                "GF": "Bàn thắng", "GA": "Bàn thua", "GD": "Hiệu số", "PTS": "Điểm", "WinRate": "Tỷ lệ thắng (%)",
                "GF_Avg": "BT TB", "GA_Avg": "BThua TB", "Shots_Avg": "Sút TB", "SoT_Avg": "Trúng đích TB"
            }), use_container_width=True, hide_index=True)

    # =========================================================================
    # CHẾ ĐỘ 5: TRA CỨU TOÀN BỘ DỮ LIỆU (ALL DATA EXPLORER)
    # =========================================================================
    elif nav_mode == "Tra Cứu Toàn Bộ Dữ Liệu (All Data)":
        st.subheader("TRA CỨU & KHAI THÁC TOÀN BỘ DỮ LIỆU GIẢI ĐẤU (3,530 TRẬN)")
        st.write("Toàn bộ dữ liệu lịch sử các mùa giải Premier League đã được làm sạch, đồng bộ hóa tên đội và trích xuất các biến kỹ thuật.")

        tab_matches, tab_teams, tab_timeseries = st.tabs([
            "Danh Sách Chi Tiết Trận Đấu (3,530 Trận)",
            "Tổng Hợp Tất Cả 34 Câu Lạc Bộ (10 Mùa Giải)",
            "Biến Động Bàn Thắng & Top 5 CLB (10 Mùa)",
        ])

        with tab_matches:
            # Thống kê nhanh dữ liệu
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Tổng số trận đấu", f"{len(df):,} trận")
            c2.metric("Số mùa giải", f"{df['Season'].nunique()} mùa")
            c3.metric("Số câu lạc bộ", f"{len(all_teams)} đội")
            c4.metric("Tổng số cột đặc trưng", f"{len(df.columns)} cột")

            st.markdown("---")
            st.markdown("### Bộ Lọc & Tìm Kiếm Trận Đấu")

            f_col1, f_col2, f_col3, f_col4 = st.columns(4)
            with f_col1:
                season_pick = st.selectbox("Chọn Mùa giải:", ["Tất cả"] + sorted(list(df["Season"].dropna().unique()), reverse=True))
            with f_col2:
                team_pick = st.selectbox("Chọn Đội bóng (Nhà hoặc Khách):", ["Tất cả"] + all_teams)
            with f_col3:
                outcome_pick = st.selectbox("Kết quả trận đấu:", ["Tất cả", "Chủ nhà thắng (H)", "Hòa (D)", "Đội khách thắng (A)"])
            with f_col4:
                view_mode = st.radio("Chế độ xem cột:", ["Dữ liệu trọng tâm (Cleaned)", "Toàn bộ biến (Raw + Engineered)"], horizontal=True)

            # Lọc DataFrame
            df_view = df.copy()
            if season_pick != "Tất cả":
                df_view = df_view[df_view["Season"] == season_pick]
            if team_pick != "Tất cả":
                df_view = df_view[(df_view["HomeTeam"] == team_pick) | (df_view["AwayTeam"] == team_pick)]
            if outcome_pick == "Chủ nhà thắng (H)":
                df_view = df_view[df_view["FTR"] == "H"]
            elif outcome_pick == "Hòa (D)":
                df_view = df_view[df_view["FTR"] == "D"]
            elif outcome_pick == "Đội khách thắng (A)":
                df_view = df_view[df_view["FTR"] == "A"]

            # Chọn cột hiển thị
            if view_mode == "Dữ liệu trọng tâm (Cleaned)":
                core_cols = [
                    "Date", "Season", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR",
                    "HomePoints", "AwayPoints", "GoalDifference", "TotalGoals",
                    "HS", "AS", "HST", "AST", "HC", "AC", "HY", "AY", "HR", "AR",
                    "Home_Roll_Pts_5", "Away_Roll_Pts_5", "Home_Roll_GF_5", "Away_Roll_GF_5"
                ]
                display_cols = [c for c in core_cols if c in df_view.columns]
                df_display = df_view[display_cols].rename(columns={
                    "Date": "Ngày",
                    "Season": "Mùa giải",
                    "HomeTeam": "Đội nhà",
                    "AwayTeam": "Đội khách",
                    "FTHG": "Bàn nhà",
                    "FTAG": "Bàn khách",
                    "FTR": "Kết quả",
                    "HomePoints": "Điểm nhà",
                    "AwayPoints": "Điểm khách",
                    "GoalDifference": "Hiệu số",
                    "TotalGoals": "Tổng bàn",
                    "HS": "Sút nhà",
                    "AS": "Sút khách",
                    "HST": "Trúng đích nhà",
                    "AST": "Trúng đích khách",
                    "HC": "Phạt góc nhà",
                    "AC": "Phạt góc khách",
                    "HY": "Thẻ vàng nhà",
                    "AY": "Thẻ vàng khách",
                    "HR": "Thẻ đỏ nhà",
                    "AR": "Thẻ đỏ khách",
                    "Home_Roll_Pts_5": "Phong độ 5T nhà (Điểm)",
                    "Away_Roll_Pts_5": "Phong độ 5T khách (Điểm)",
                    "Home_Roll_GF_5": "Bàn thắng 5T nhà",
                    "Away_Roll_GF_5": "Bàn thắng 5T khách"
                })
            else:
                df_display = df_view

            st.markdown(f"**Kết quả lọc: Hiển thị `{len(df_display):,}` trên tổng số `{len(df):,}` trận đấu**")

            # Nút Download CSV
            csv_matches = df_display.to_csv(index=False).encode('utf-8-sig')
            st.download_button(
                label="Tải xuống dữ liệu trận đấu đang lọc (CSV)",
                data=csv_matches,
                file_name=f"EPL_Matches_{season_pick}_{team_pick}.csv",
                mime="text/csv"
            )

            st.dataframe(df_display, use_container_width=True, height=500)

        with tab_teams:
            st.subheader("BẢNG TỔNG HỢP TOÀN BỘ 34 CÂU LẠC BỘ (10 MÙA GIẢI)")
            st.markdown("Thống kê sự hiện diện, tổng số trận, điểm tích lũy và hiệu suất ghi bàn của tất cả 34 đội bóng từng tham gia Premier League từ mùa 2017/18 đến 2026/27.")

            teams_sum_df = get_all_teams_summary(df)

            t1, t2, t3, t4 = st.columns(4)
            t1.metric("Tổng số câu lạc bộ", f"{len(teams_sum_df)} đội")
            t2.metric("Trọn vẹn 10 mùa giải", f"{len(teams_sum_df[teams_sum_df['SeasonsCount'] == 10])} đội")
            t3.metric("CLB thăng / xuống hạng", f"{len(teams_sum_df[teams_sum_df['SeasonsCount'] < 10])} đội")
            t4.metric("Dẫn đầu tích lũy", f"{teams_sum_df.iloc[0]['Team']} ({teams_sum_df.iloc[0]['PTS']} điểm)")

            # Lọc theo tên đội
            search_team = st.text_input("Tìm kiếm tên câu lạc bộ:", placeholder="Nhập tên câu lạc bộ, ví dụ: Arsenal, Chelsea, Luton...")
            if search_team:
                teams_display = teams_sum_df[teams_sum_df["Team"].str.contains(search_team, case=False)]
            else:
                teams_display = teams_sum_df

            # Nút download CSV bảng tổng hợp các đội
            csv_teams = teams_display.to_csv(index=False).encode('utf-8-sig')
            st.download_button(
                label="Tải xuống bảng thống kê 34 câu lạc bộ (CSV)",
                data=csv_teams,
                file_name="EPL_34_Clubs_All_Seasons.csv",
                mime="text/csv"
            )

            st.dataframe(
                teams_display.rename(columns={
                    "Rank": "Hạng",
                    "Team": "Câu lạc bộ",
                    "SeasonsCount": "Số mùa (/10)",
                    "Seasons": "Danh sách các mùa giải",
                    "P": "Tổng trận",
                    "W": "Thắng",
                    "D": "Hòa",
                    "L": "Thua",
                    "PTS": "Điểm tích lũy",
                    "PtsPerMatch": "Điểm TB/trận",
                    "WinRate": "Tỷ lệ thắng (%)",
                    "GF": "Bàn thắng",
                    "GA": "Bàn thua",
                    "GD": "Hiệu số",
                    "GF_Avg": "BT TB",
                    "GA_Avg": "BThua TB"
                }),
                use_container_width=True,
                height=520,
                hide_index=True
            )

        with tab_timeseries:
            st.markdown("""
                <div style="margin-top: 6px; margin-bottom: 4px;">
                    <span style="color: #0284c7; font-weight: 700; font-size: 13px; letter-spacing: 0.5px; text-transform: uppercase;">BƯỚC 2.1 • CHUỖI THỜI GIAN</span>
                    <h2 style="font-size: 24px; font-weight: 800; color: #0f172a; margin-top: 2px; margin-bottom: 18px;">Biến động bàn thắng, lợi thế sân nhà & Top 5 CLB qua 10 mùa</h2>
                </div>
            """, unsafe_allow_html=True)

            with st.container(border=True):
                fig_ts = plot_step21_time_series(df)
                st.pyplot(fig_ts, use_container_width=True)

            col_anom, col_top5 = st.columns([1, 1.45])
            with col_anom:
                st.markdown("""
                    <div style="border: 1px solid #e2e8f0; border-radius: 8px; padding: 18px 20px; background: #ffffff; height: 100%; box-shadow: 0 1px 3px rgba(0,0,0,0.05);">
                        <div style="font-weight: 800; color: #dc2626; font-size: 16px; margin-bottom: 14px;">2 Điểm bất thường nổi bật</div>
                        <ul style="margin: 0; padding-left: 20px; line-height: 1.8; font-size: 13.5px; color: #1e293b;">
                            <li><b>Mùa 2020-2021 (không khán giả):</b> Lợi thế sân nhà đảo chiều, thắng nhà chỉ <b>37,9%</b> &lt; thắng khách <b>40,3%</b>.</li>
                            <li style="margin-top: 12px;"><b>Mùa 2023-2024 (bùng nổ):</b> Kỷ lục <b>1.246 bàn</b> (<b>3,28 bàn/trận</b>), Over 2.5 đạt <b>64,7%</b>.</li>
                        </ul>
                    </div>
                """, unsafe_allow_html=True)

            with col_top5:
                st.markdown("""
                    <div style="overflow-x: auto; border: 1px solid #e2e8f0; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.05);">
                    <table style="width: 100%; border-collapse: collapse; font-size: 13.5px; text-align: center;">
                        <thead>
                            <tr style="background-color: #0f172a; color: #ffffff; font-weight: 700; height: 38px;">
                                <th style="padding: 8px 12px; border-right: 1px solid #334155;">Hạng</th>
                                <th style="padding: 8px 14px; text-align: left; border-right: 1px solid #334155;">CLB (353 trận)</th>
                                <th style="padding: 8px 12px; border-right: 1px solid #334155;">Thắng</th>
                                <th style="padding: 8px 12px; border-right: 1px solid #334155;">Hòa/Thua</th>
                                <th style="padding: 8px 12px; border-right: 1px solid #334155;">Điểm</th>
                                <th style="padding: 8px 12px; border-right: 1px solid #334155;">TB/trận</th>
                                <th style="padding: 8px 12px; border-right: 1px solid #334155;">Win%</th>
                                <th style="padding: 8px 12px;">Hiệu số</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr style="border-bottom: 1px solid #f1f5f9; background: #ffffff;">
                                <td style="padding: 9px; font-weight: 700;">1</td>
                                <td style="padding: 9px 14px; text-align: left; font-weight: 600;">Man City</td>
                                <td style="padding: 9px;">253</td>
                                <td style="padding: 9px;">50 / 50</td>
                                <td style="padding: 9px; font-weight: 700;">809</td>
                                <td style="padding: 9px;">2,29</td>
                                <td style="padding: 9px;">71,7%</td>
                                <td style="padding: 9px; color: #16a34a; font-weight: 700;">+543</td>
                            </tr>
                            <tr style="border-bottom: 1px solid #f1f5f9; background: #f8fafc;">
                                <td style="padding: 9px; font-weight: 700;">2</td>
                                <td style="padding: 9px 14px; text-align: left; font-weight: 600;">Liverpool</td>
                                <td style="padding: 9px;">222</td>
                                <td style="padding: 9px;">80 / 51</td>
                                <td style="padding: 9px; font-weight: 700;">746</td>
                                <td style="padding: 9px;">2,11</td>
                                <td style="padding: 9px;">62,9%</td>
                                <td style="padding: 9px; color: #16a34a; font-weight: 700;">+395</td>
                            </tr>
                            <tr style="border-bottom: 1px solid #f1f5f9; background: #ffffff;">
                                <td style="padding: 9px; font-weight: 700;">3</td>
                                <td style="padding: 9px 14px; text-align: left; font-weight: 600;">Arsenal</td>
                                <td style="padding: 9px;">203</td>
                                <td style="padding: 9px;">70 / 80</td>
                                <td style="padding: 9px; font-weight: 700;">679</td>
                                <td style="padding: 9px;">1,92</td>
                                <td style="padding: 9px;">57,5%</td>
                                <td style="padding: 9px; color: #16a34a; font-weight: 700;">+278</td>
                            </tr>
                            <tr style="border-bottom: 1px solid #f1f5f9; background: #f8fafc;">
                                <td style="padding: 9px; font-weight: 700;">4</td>
                                <td style="padding: 9px 14px; text-align: left; font-weight: 600;">Man United</td>
                                <td style="padding: 9px;">172</td>
                                <td style="padding: 9px;">85 / 96</td>
                                <td style="padding: 9px; font-weight: 700;">601</td>
                                <td style="padding: 9px;">1,70</td>
                                <td style="padding: 9px;">48,7%</td>
                                <td style="padding: 9px; color: #16a34a; font-weight: 700;">+124</td>
                            </tr>
                            <tr style="background: #ffffff;">
                                <td style="padding: 9px; font-weight: 700;">5</td>
                                <td style="padding: 9px 14px; text-align: left; font-weight: 600;">Chelsea</td>
                                <td style="padding: 9px;">170</td>
                                <td style="padding: 9px;">83 / 100</td>
                                <td style="padding: 9px; font-weight: 700;">593</td>
                                <td style="padding: 9px;">1,68</td>
                                <td style="padding: 9px;">48,2%</td>
                                <td style="padding: 9px; color: #16a34a; font-weight: 700;">+160</td>
                            </tr>
                        </tbody>
                    </table>
                    </div>
                """, unsafe_allow_html=True)

            st.markdown("""
                <div style="font-size: 11px; color: #64748b; margin-top: 14px; margin-bottom: 24px;">
                    Nguồn dữ liệu: Premier League (10 mùa) • Tổng số: 3.530 trận • Cập nhật: 2026/2027
                </div>
            """, unsafe_allow_html=True)

    # =========================================================================
    # CHẾ ĐỘ 6: DỰ ĐOÁN AI & SO SÁNH 5 MÔ HÌNH (ML + DEEP LEARNING)
    # =========================================================================
    elif nav_mode == "Dự Đoán AI & So Sánh 5 Mô Hình":
        st.subheader("HỆ THỐNG DỰ ĐOÁN KẾT QUẢ TRẬN ĐẤU BẰNG 5 MÔ HÌNH MACHINE LEARNING & DEEP LEARNING")
        st.write(
            "Tích hợp 4 mô hình Machine Learning (Logistic Regression, Random Forest, SVM, XGBoost) "
            "và 1 mô hình Deep Learning (Neural Network MLP), huấn luyện và kiểm thử theo chuẩn chuỗi thời gian 80/20 (No Data Leakage)."
        )

        loaded_models, feature_cols, ml_results_df, ml_meta = get_ml_bundle()

        tab_pred, tab_bench = st.tabs([
            "Dự Đoán Đội Thắng (5 Mô Hình ML & DL)",
            "Đánh Giá & Ma Trận Nhầm Lẫn (Train/Test 80/20)"
        ])

        with tab_pred:
            sel_c1, sel_c2 = st.columns(2)
            with sel_c1:
                h_def = all_teams.index("Arsenal") if "Arsenal" in all_teams else 0
                ml_home = st.selectbox("Chọn Đội Nhà (Home Team):", all_teams, index=h_def, key="ml_home_team")
            with sel_c2:
                a_def = all_teams.index("Man City") if "Man City" in all_teams else min(1, len(all_teams) - 1)
                ml_away = st.selectbox("Chọn Đội Khách (Away Team):", all_teams, index=a_def, key="ml_away_team")

            if ml_home == ml_away:
                st.error("Vui lòng chọn 2 câu lạc bộ khác nhau để chạy dự đoán!")
            else:
                ml_out = predict_match_all_models(
                    df, ml_home, ml_away, loaded_models, feature_cols, ml_results_df
                )
                best_pred = ml_out["BestPrediction"]
                ens = ml_out["Ensemble"]
                f_raw = ml_out["Features"]

                # Banner kết quả dự đoán nổi bật
                st.markdown(f"""
                    <div class="matchup-card">
                        <div style="display: flex; justify-content: space-between; align-items: center; text-align: center;">
                            <div style="flex: 1;">
                                <span style="font-size: 12px; font-weight: 700; color: #38bdf8; text-transform: uppercase;">CHỦ NHÀ • SÂN NHÀ {f_raw['Home_Points_venue_roll_5']:.2f} đ/trận</span>
                                <h2 style="font-size: 26px; font-weight: 800; color: #ffffff; margin: 4px 0;">{ml_home}</h2>
                                <span style="font-size: 13px; color: #94a3b8;">5 trận gần nhất: <b>{f_raw['Home_Points_roll_5']:.2f} đ/trận</b> • <b>{f_raw['Home_GF_roll_5']:.2f} bàn</b></span>
                            </div>
                            <div style="padding: 0 24px;">
                                <span style="background: #22c55e; color: #0f172a; font-weight: 900; font-size: 13px; padding: 6px 14px; border-radius: 20px;">{best_pred.get('Predicted', '').upper()}</span>
                                <div style="font-size: 12px; color: #cbd5e1; margin-top: 8px;">Mô hình tối ưu: <b>{ml_out['BestModel']}</b></div>
                            </div>
                            <div style="flex: 1;">
                                <span style="font-size: 12px; font-weight: 700; color: #f43f5e; text-transform: uppercase;">ĐỘI KHÁCH • SÂN KHÁCH {f_raw['Away_Points_venue_roll_5']:.2f} đ/trận</span>
                                <h2 style="font-size: 26px; font-weight: 800; color: #ffffff; margin: 4px 0;">{ml_away}</h2>
                                <span style="font-size: 13px; color: #94a3b8;">5 trận gần nhất: <b>{f_raw['Away_Points_roll_5']:.2f} đ/trận</b> • <b>{f_raw['Away_GF_roll_5']:.2f} bàn</b></span>
                            </div>
                        </div>
                    </div>
                """, unsafe_allow_html=True)

                # KPI Xác suất Ensemble 5 mô hình
                st.markdown("**Xác suất dự đoán đội thắng (Trung bình 5 mô hình AI — Ensemble):**")
                ec1, ec2, ec3 = st.columns(3)
                ec1.metric(f"{ml_home} Thắng (H)", f"{ens['Home']}%", delta=f"{ml_out['BestModel']}: {best_pred['HomeWinProb']}%")
                ec2.metric("Hòa (D)", f"{ens['Draw']}%", delta=f"{ml_out['BestModel']}: {best_pred['DrawProb']}%")
                ec3.metric(f"{ml_away} Thắng (A)", f"{ens['Away']}%", delta=f"{ml_out['BestModel']}: {best_pred['AwayWinProb']}%")

                st.markdown("<br>", unsafe_allow_html=True)
                st.subheader("1. Biểu Đồ So Sánh Xác Suất Đội Thắng (1X2) Của 5 Mô Hình AI")
                fig_probs = plot_ml_win_probabilities(ml_out["ProbsDict"], ml_home, ml_away)
                st.pyplot(fig_probs)

                st.subheader("2. Bảng Kết Quả Chi Tiết Từng Mô Hình")
                df_ml_res = pd.DataFrame(ml_out["PerModel"])
                df_ml_res["Tag"] = df_ml_res["IsBest"].apply(lambda x: "Tối ưu (Log-Loss)" if x else "")
                st.dataframe(
                    df_ml_res[["Model", "HomeWinProb", "DrawProb", "AwayWinProb", "Predicted", "Confidence", "Test_Accuracy", "Test_LogLoss", "Tag"]].rename(columns={
                        "Model": "Mô hình",
                        "HomeWinProb": f"{ml_home} thắng (%)",
                        "DrawProb": "Hòa (%)",
                        "AwayWinProb": f"{ml_away} thắng (%)",
                        "Predicted": "Kết quả dự đoán",
                        "Confidence": "Độ tự tin (%)",
                        "Test_Accuracy": "Accuracy Test (%)",
                        "Test_LogLoss": "Log-Loss Test",
                        "Tag": "Ghi chú"
                    }),
                    use_container_width=True,
                    hide_index=True
                )

                st.subheader(f"3. Các Đặc Trưng Đầu Vào Trọng Tâm ({len(feature_cols)} Biến — No Data Leakage)")
                feat_cmp_df = pd.DataFrame([
                    {"Chỉ số đặc trưng": "Điểm TB 5 trận gần nhất (Rolling 5)", ml_home: f"{f_raw['Home_Points_roll_5']:.2f}", ml_away: f"{f_raw['Away_Points_roll_5']:.2f}"},
                    {"Chỉ số đặc trưng": "Điểm TB 5 trận theo sân (Nhà / Khách)", ml_home: f"{f_raw['Home_Points_venue_roll_5']:.2f}", ml_away: f"{f_raw['Away_Points_venue_roll_5']:.2f}"},
                    {"Chỉ số đặc trưng": "Bàn thắng TB 5 trận gần nhất", ml_home: f"{f_raw['Home_GF_roll_5']:.2f}", ml_away: f"{f_raw['Away_GF_roll_5']:.2f}"},
                    {"Chỉ số đặc trưng": "Bàn thua TB 5 trận gần nhất", ml_home: f"{f_raw['Home_GA_roll_5']:.2f}", ml_away: f"{f_raw['Away_GA_roll_5']:.2f}"},
                    {"Chỉ số đặc trưng": "Cú sút / Trúng đích TB 5 trận", ml_home: f"{f_raw['Home_Shots_roll_5']:.1f} / {f_raw['Home_ShotsTarget_roll_5']:.1f}", ml_away: f"{f_raw['Away_Shots_roll_5']:.1f} / {f_raw['Away_ShotsTarget_roll_5']:.1f}"},
                    {"Chỉ số đặc trưng": "Tỷ lệ sút trúng đích (Shot Accuracy)", ml_home: f"{f_raw['Home_ShotAccuracy_Roll']*100:.1f}%", ml_away: f"{f_raw['Away_ShotAccuracy_Roll']*100:.1f}%"},
                    {"Chỉ số đặc trưng": "Phạt góc / Thẻ vàng TB 5 trận", ml_home: f"{f_raw['Home_Corners_roll_5']:.1f} / {f_raw['Home_YellowCards_roll_5']:.1f}", ml_away: f"{f_raw['Away_Corners_roll_5']:.1f} / {f_raw['Away_YellowCards_roll_5']:.1f}"},
                    {"Chỉ số đặc trưng": "Lịch sử H2H 5 trận (Điểm TB / Hiệu số TB chủ nhà)", ml_home: f"{f_raw['H2H_Home_Points_Avg']:.2f} đ | {f_raw['H2H_Home_GoalDiff_Avg']:+.2f}", ml_away: "—"},
                    {"Chỉ số đặc trưng": "Hiệu số bàn thắng mùa giải (Diff_GD_Season)", ml_home: f"{f_raw['Home_GD_Season']:+.0f} (Lệch: {f_raw['Diff_GD_Season']:+.0f})", ml_away: f"{f_raw['Away_GD_Season']:+.0f}"},
                    {"Chỉ số đặc trưng": "Tỷ lệ thắng mùa giải (Diff_WinRate_Season)", ml_home: f"{f_raw['Home_WinRate_Season']*100:.1f}% (Lệch: {f_raw['Diff_WinRate_Season']*100:+.1f}%)", ml_away: f"{f_raw['Away_WinRate_Season']*100:.1f}%"},
                    {"Chỉ số đặc trưng": "Điểm TB/trận mùa giải (Diff_PPG_Season)", ml_home: f"{f_raw['Home_PPG_Season']:.2f} (Lệch: {f_raw['Diff_PPG_Season']:+.2f})", ml_away: f"{f_raw['Away_PPG_Season']:.2f}"},
                ])
                st.dataframe(feat_cmp_df, use_container_width=True, hide_index=True)

        with tab_bench:
            best_row_bench = ml_results_df.sort_values("Log_Loss", ascending=True).iloc[0]
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Tập Huấn Luyện (80%)", f"{ml_meta['train_samples']:,} trận")
            b2.metric("Tập Kiểm Thử (20%)", f"{ml_meta['test_samples']:,} trận")
            b3.metric("Mốc chia Time-Series", ml_meta["split_date"])
            b4.metric("Tối ưu Log-Loss", f"{best_row_bench['Model']}", delta=f"Log-Loss: {best_row_bench['Log_Loss']:.4f}")

            st.markdown("<br>", unsafe_allow_html=True)
            st.subheader("1. Biểu Đồ So Sánh Đa Chiều 5 Mô Hình (Accuracy, F1-Macro & Log-Loss)")
            fig_bench = plot_ml_benchmark(ml_results_df)
            st.pyplot(fig_bench)

            st.markdown("---")
            st.subheader("2. Bảng Tổng Hợp Đánh Giá & Ma Trận Nhầm Lẫn (Confusion Matrix)")
            cm_col1, cm_col2 = st.columns([1.15, 1])
            with cm_col1:
                disp_bench = ml_results_df.copy()
                disp_bench["Accuracy (%)"] = (disp_bench["Accuracy"] * 100).round(2)
                st.dataframe(
                    disp_bench[["Model", "Accuracy (%)", "F1_Macro", "Log_Loss"]].rename(columns={
                        "Model": "Mô hình",
                        "F1_Macro": "F1-Macro",
                        "Log_Loss": "Log-Loss (Thấp hơn = Tốt hơn)"
                    }),
                    use_container_width=True,
                    hide_index=True
                )
                st.caption(
                    f"Dữ liệu huấn luyện sử dụng **{ml_meta['n_features']} biến đặc trưng thuần chuyên môn** trước giờ bóng lăn "
                    f"(Rolling {ml_meta['window']} trận + phong độ sân bãi + H2H + chênh lệch + 3 biến mùa giải Diff_GD / Diff_WinRate / Diff_PPG)."
                )
                if st.button("Huấn luyện lại toàn bộ 5 mô hình (Retrain)", type="primary"):
                    with st.spinner("Đang huấn luyện lại 5 mô hình trên toàn bộ dữ liệu 10 mùa..."):
                        train_and_compare_models(df=df)
                        _load_ml_cached.clear()
                    st.success("Đã huấn luyện lại và cập nhật thành công cả 5 mô hình!")
                    st.rerun()

            with cm_col2:
                cm_model_pick = st.selectbox(
                    "Chọn mô hình xem Ma trận nhầm lẫn:",
                    list(ml_results_df["Model"]),
                    index=list(ml_results_df["Model"]).index(best_row_bench["Model"])
                )
                cm_data = ml_meta.get("confusion_matrices", {}).get(cm_model_pick)
                if cm_data is not None:
                    fig_cm = plot_ml_confusion_matrix(cm_data, cm_model_pick)
                    st.pyplot(fig_cm)

def run_cli_mode():
    """Chạy kiểm tra trên terminal khi gọi python app.py."""
    print("=" * 70)
    print(" HỆ THỐNG PHÂN TÍCH PHONG ĐỘ & TRỰC QUAN HÓA BÓNG ĐÁ")
    print("   Môn: Phân tích và Trực quan hóa Dữ liệu")
    print("=" * 70)

    df = load_all_data()
    print(f"\n Đã tải và tiền xử lý thành công {len(df)} trận đấu.")
    
    # Thống kê mẫu
    desc = get_descriptive_stats(df)
    print("\n[THỐNG KÊ MÔ TẢ GIẢI ĐẤU]")
    print(f"- Số bàn thắng TB/trận: {desc['AvgGoalsPerMatch']} bàn")
    print(f"- Tỷ lệ Thắng sân nhà: {desc['HomeWinRate']}% | Hòa: {desc['DrawRate']}% | Thắng sân khách: {desc['AwayWinRate']}%")

    print("\n[PHÂN TÍCH MẪU ĐỘI BÓNG: Arsenal]")
    m = calculate_single_team_metrics(df, "Arsenal")
    print(f"- Chỉ số năng lực: Tấn công {m['Attack']:.1f} | Phòng ngự {m['Defense']:.1f} | Dứt điểm {m['Accuracy']:.1f}")

    print("\n" + "=" * 70)
    print(" ĐỂ MỞ DASHBOARD GIAO DIỆN MỚI TƯƠNG TÁC ĐẦY ĐỦ:")
    print("   python -m streamlit run app.py")
    print("=" * 70)

if __name__ == "__main__":
    if "streamlit" in sys.modules or os.environ.get("STREAMLIT_SERVER_PORT"):
        run_streamlit_app()
    else:
        try:
            import streamlit
            run_cli_mode()
        except ImportError:
            run_cli_mode()
