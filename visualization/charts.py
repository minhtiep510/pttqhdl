import os
import tempfile
os.environ['MPLCONFIGDIR'] = os.path.join(tempfile.gettempdir(), "matplotlib_cache")

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams['font.sans-serif'] = ['Segoe UI', 'Arial', 'DejaVu Sans', 'sans-serif']

def plot_correlation_heatmap(corr_matrix, save_path=None):
    """
    Vẽ ma trận tương quan giữa các chỉ số kỹ thuật và kết quả chiến thắng.
    Hiển thị tên biến bằng tiếng Việt rõ ràng, kèm hướng dẫn đọc trực quan.
    """
    col_names_map = {
        "FTHG": "Bàn thắng nhà (FTHG)",
        "FTAG": "Bàn thắng khách (FTAG)",
        "HS": "Cú sút nhà (HS)",
        "AS": "Cú sút khách (AS)",
        "HST": "Sút trúng đích nhà (HST)",
        "AST": "Sút trúng đích khách (AST)",
        "HC": "Phạt góc nhà (HC)",
        "AC": "Phạt góc khách (AC)",
        "HY": "Thẻ vàng nhà (HY)",
        "AY": "Thẻ vàng khách (AY)",
        "GoalDifference": "Hiệu số bàn thắng",
        "TotalGoals": "Tổng bàn thắng",
        "HomeWin": "Chủ nhà thắng",
        "AwayWin": "Đội khách thắng"
    }

    display_df = corr_matrix.rename(index=col_names_map, columns=col_names_map)

    fig, ax = plt.subplots(figsize=(11, 8.5))
    sns.heatmap(display_df, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
                linewidths=0.8, linecolor='white', ax=ax,
                cbar_kws={'label': 'Hệ số tương quan Pearson (-1 đến +1)'},
                annot_kws={"size": 9.5, "weight": "bold"})

    ax.set_title("MA TRẬN TƯƠNG QUAN CHỈ SỐ KỸ THUẬT VÀ KẾT QUẢ TRẬN ĐẤU\n"
                 "(Đỏ: Tương quan thuận | Trắng: Không tương quan | Xanh: Tương quan nghịch)",
                 fontsize=12, weight='bold', pad=15)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha='right', fontsize=9.5, weight='bold')
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9.5, weight='bold')

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    return fig

def plot_goal_distribution(desc_stats, save_path=None):
    """
    Vẽ biểu đồ khảo sát phân phối bàn thắng và tỷ lệ kết quả.
    Hiển thị rõ số lượng trận đấu cụ thể và tỷ lệ phần trăm trên từng thành phần.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    tot_m = desc_stats.get("TotalMatches", 0)
    hw = desc_stats.get('HomeWinRate', 45.0)
    dr = desc_stats.get('DrawRate', 25.0)
    aw = desc_stats.get('AwayWinRate', 30.0)

    h_cnt = int(round(tot_m * hw / 100)) if tot_m else 0
    d_cnt = int(round(tot_m * dr / 100)) if tot_m else 0
    a_cnt = max(0, tot_m - h_cnt - d_cnt) if tot_m else 0

    labels = [
        f"Chủ nhà thắng\n{h_cnt} trận ({hw:.1f}%)",
        f"Hòa\n{d_cnt} trận ({dr:.1f}%)",
        f"Khách thắng\n{a_cnt} trận ({aw:.1f}%)"
    ]
    sizes = [hw, dr, aw]
    colors = ['#0284c7', '#94a3b8', '#e11d48']

    wedges, texts, autotexts = axes[0].pie(
        sizes, labels=labels, autopct='%1.1f%%', startangle=140, colors=colors,
        wedgeprops=dict(width=0.45, edgecolor='white', linewidth=2.5),
        pctdistance=0.75
    )
    for at in autotexts:
        at.set_color('white')
        at.set_weight('bold')
        at.set_fontsize(10)
    for t in texts:
        t.set_fontsize(9.5)
        t.set_weight('bold')

    axes[0].text(0, 0, f"TỔNG CỘNG\n{tot_m:,}\ntrận đấu", ha='center', va='center',
                 fontsize=11, weight='bold', color='#1e293b')
    axes[0].set_title("TỶ LỆ KẾT QUẢ CHUNG CUỘC\n(Ưu thế sân nhà vượt trội với ~45% trận thắng)", weight='bold', fontsize=12, pad=12)

    dist = desc_stats.get("GoalsDistribution", {})
    if dist:
        goals = list(dist.keys())[:7]
        counts = [dist[k] for k in goals]
        tot_dist = sum(counts) if sum(counts) > 0 else 1
        max_idx = int(np.argmax(counts))

        bar_colors = ['#f59e0b' if i == max_idx else '#0284c7' for i in range(len(goals))]
        bars = axes[1].bar(goals, counts, color=bar_colors, edgecolor='#0369a1', width=0.6, zorder=3)

        for i, (bar, c) in enumerate(zip(bars, counts)):
            pct = (c / tot_dist) * 100
            h = bar.get_height()
            label_text = f"{c}\n({pct:.1f}%)"
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + (max(counts) * 0.02), label_text,
                         ha='center', va='bottom', fontsize=8.5, weight='bold', color='#0f172a')

        avg_g = desc_stats.get("AvgGoalsPerMatch", 2.72)
        axes[1].axvline(avg_g, color='#ef4444', linestyle='--', linewidth=2.2, zorder=4,
                        label=f"Bàn thắng TB: {avg_g:.2f} bàn/trận")

        axes[1].set_title(f"PHÂN PHỐI SỐ BÀN THẮNG MỖI TRẬN\n(Cột vàng: Kịch bản phổ biến nhất)", weight='bold', fontsize=12, pad=12)
        axes[1].set_xlabel("Tổng số bàn thắng được ghi trong 90 phút", fontsize=10, weight='bold')
        axes[1].set_ylabel("Số lượng trận đấu ghi nhận", fontsize=10, weight='bold')
        axes[1].set_ylim(0, max(counts) * 1.25)
        axes[1].legend(loc='upper right', frameon=True)
        axes[1].grid(axis='y', linestyle='--', alpha=0.6, zorder=0)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    return fig

def plot_single_team_radar(metrics, team_name, save_path=None, league_metrics=None):
    """
    Vẽ Radar Chart chỉ số năng lực của riêng 1 đội bóng đối chiếu với trung bình thực tế của giải đấu.
    Hiển thị rõ điểm số của đội và mức trung bình giải trên từng tiêu chí.
    """
    categories = ['Tấn công', 'Phòng ngự', 'Chính xác sút', 'Tạo cơ hội', 'Phạt góc', 'Kỷ luật']
    keys = ['Attack', 'Defense', 'Accuracy', 'ChanceCreation', 'CornerThreat', 'Discipline']

    raw_vals = [round(metrics.get(k, 50), 1) for k in keys]
    vals = raw_vals + [raw_vals[0]]
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]

    if league_metrics is not None:
        bench_raw = [round(league_metrics.get(k, 50), 1) for k in keys]
        annotated_labels = [
            f"{cat}\n{int(round(score))}đ (TB: {int(round(b))}đ)"
            for cat, score, b in zip(categories, raw_vals, bench_raw)
        ]
        bench_label = "TB thực tế toàn giải"
        sub_note = "(Đường đứt đoạn đỏ là mức trung bình thực tế của toàn giải)"
    else:
        bench_raw = [50.0] * len(categories)
        annotated_labels = [f"{cat}\n({int(round(score))}đ)" for cat, score in zip(categories, raw_vals)]
        bench_label = "Chuẩn tham chiếu (50đ)"
        sub_note = "(Đường đứt đoạn đỏ là mốc tham chiếu)"

    fig, ax = plt.subplots(figsize=(7.5, 7.5), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    plt.xticks(angles[:-1], annotated_labels, color='#0f172a', size=10, weight='bold')
    ax.tick_params(axis='x', pad=18)
    plt.yticks([20, 40, 60, 80, 100], ["20", "40", "60", "80", "100"], color="#94a3b8", size=8.5)
    plt.ylim(0, 105)

    bench = bench_raw + [bench_raw[0]]
    ax.plot(angles, bench, linewidth=1.8, linestyle='--', color='#dc2626', label=bench_label, zorder=4)
    ax.fill(angles, bench, color='#dc2626', alpha=0.06)

    ax.plot(angles, vals, linewidth=2.5, linestyle='solid', color='#0284c7', label=f"{team_name}", zorder=5)
    ax.fill(angles, vals, color='#0284c7', alpha=0.32)
    ax.scatter(angles[:-1], raw_vals, color='#0369a1', s=50, zorder=6)

    plt.title(f"HỒ SƠ NĂNG LỰC CHIẾN THUẬT: {team_name.upper()}\n{sub_note}",
              size=12, weight='bold', pad=26)
    plt.legend(loc='upper right', bbox_to_anchor=(1.26, 1.14), frameon=True)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    return fig

def plot_radar_metrics(metrics1, metrics2, team1, team2, save_path=None, league_metrics=None):
    """
    Vẽ Radar Chart so sánh tương quan sức mạnh giữa 2 đội bóng kèm đường trung bình thực tế toàn giải.
    """
    categories = ['Tấn công', 'Phòng ngự', 'Chính xác sút', 'Tạo cơ hội', 'Phạt góc', 'Kỷ luật']
    keys = ['Attack', 'Defense', 'Accuracy', 'ChanceCreation', 'CornerThreat', 'Discipline']

    v1 = [round(metrics1.get(k, 50), 1) for k in keys]
    v2 = [round(metrics2.get(k, 50), 1) for k in keys]

    vals1 = v1 + [v1[0]]
    vals2 = v2 + [v2[0]]
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]

    t1_short = team1[:8]
    t2_short = team2[:8]

    if league_metrics is not None:
        bench_raw = [round(league_metrics.get(k, 50), 1) for k in keys]
        annotated_labels = [
            f"{cat}\n{t1_short}: {int(round(s1))} | {t2_short}: {int(round(s2))}\n(TB giải: {int(round(b))})"
            for cat, s1, s2, b in zip(categories, v1, v2, bench_raw)
        ]
        bench_label = "TB thực tế toàn giải"
    else:
        bench_raw = [50.0] * len(categories)
        annotated_labels = [
            f"{cat}\n{t1_short}: {int(round(s1))} | {t2_short}: {int(round(s2))}"
            for cat, s1, s2 in zip(categories, v1, v2)
        ]
        bench_label = "Chuẩn tham chiếu (50đ)"

    fig, ax = plt.subplots(figsize=(8.5, 8.5), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    plt.xticks(angles[:-1], annotated_labels, color='#1e293b', size=9.5, weight='bold')
    ax.tick_params(axis='x', pad=24)
    plt.yticks([20, 40, 60, 80, 100], ["20", "40", "60", "80", "100"], color="#94a3b8", size=8.5)
    plt.ylim(0, 105)

    bench = bench_raw + [bench_raw[0]]
    ax.plot(angles, bench, linewidth=1.6, linestyle='--', color='#475569', label=bench_label, zorder=3)

    ax.plot(angles, vals1, linewidth=2.5, linestyle='solid', label=f"{team1} (Chủ nhà)", color='#0284c7', zorder=4)
    ax.fill(angles, vals1, color='#0284c7', alpha=0.28)
    ax.scatter(angles[:-1], v1, color='#0369a1', s=45, zorder=5)

    ax.plot(angles, vals2, linewidth=2.5, linestyle='solid', label=f"{team2} (Đội khách)", color='#e11d48', zorder=4)
    ax.fill(angles, vals2, color='#e11d48', alpha=0.28)
    ax.scatter(angles[:-1], v2, color='#be123c', s=45, zorder=5)

    plt.title(f"SO SÁNH TƯƠNG QUAN NĂNG LỰC CHIẾN THUẬT\n{team1.upper()} vs {team2.upper()}",
              size=13, weight='bold', pad=30)
    plt.legend(loc='upper right', bbox_to_anchor=(1.28, 1.14), frameon=True)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    return fig

def plot_single_team_home_away(h_stat, a_stat, team_name, save_path=None):
    """
    Vẽ biểu đồ đối chiếu Sân nhà vs Sân khách của một đội bóng.
    Tách biệt riêng trục Tỷ lệ thắng (%) và trục Hiệu suất (Bàn thắng TB / Bàn thua TB)
    để người xem không bị nhầm lẫn giữa tỷ lệ phần trăm và số lượng trung bình.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={'width_ratios': [1, 1.7]})

    # Subplot 1: Tỷ lệ thắng Sân nhà vs Sân khách (%)
    h_win = h_stat.get("WinRate", 0)
    a_win = a_stat.get("WinRate", 0)
    x1 = np.arange(2)
    bars1 = axes[0].bar(x1, [h_win, a_win], color=['#0284c7', '#e11d48'], width=0.55, edgecolor=['#0369a1', '#be123c'], zorder=3)
    axes[0].set_xticks(x1)
    axes[0].set_xticklabels(['Sân nhà', 'Sân khách'], weight='bold', fontsize=10)
    axes[0].set_ylabel("Tỷ lệ thắng (%)", weight='bold', fontsize=10)
    axes[0].set_ylim(0, 105)
    axes[0].set_title("TỶ LỆ CHIẾN THẮNG", weight='bold', fontsize=11, pad=10)
    axes[0].grid(axis='y', linestyle='--', alpha=0.5, zorder=0)

    for bar, val in zip(bars1, [h_win, a_win]):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, f"{val:.1f}%",
                     ha='center', va='bottom', fontsize=9.5, weight='bold', color='#0f172a')

    # Subplot 2: Các chỉ số bàn thắng & bàn thua trung bình mỗi trận
    metrics_labels = ['Bàn thắng TB', 'Bàn thua TB']
    v_h = [h_stat.get("GF_Avg", 0), h_stat.get("GA_Avg", 0)]
    v_a = [a_stat.get("GF_Avg", 0), a_stat.get("GA_Avg", 0)]

    x2 = np.arange(len(metrics_labels))
    w = 0.28
    b_h = axes[1].bar(x2 - w/2, v_h, w, label='Sân nhà', color='#0284c7', edgecolor='#0369a1', zorder=3)
    b_a = axes[1].bar(x2 + w/2, v_a, w, label='Sân khách', color='#e11d48', edgecolor='#be123c', zorder=3)

    for bar, val in zip(b_h, v_h):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05, f"{val:.2f}",
                     ha='center', va='bottom', fontsize=9, weight='bold', color='#0369a1')
    for bar, val in zip(b_a, v_a):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05, f"{val:.2f}",
                     ha='center', va='bottom', fontsize=9, weight='bold', color='#be123c')

    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(metrics_labels, weight='bold', fontsize=10)
    max_val = max(v_h + v_a + [2.5])
    axes[1].set_ylim(0, max_val * 1.25)
    axes[1].set_ylabel("Chỉ số trung bình mỗi trận", weight='bold', fontsize=10)
    axes[1].set_title(f"HIỆU SUẤT THI ĐẤU MỖI TRẬN: {team_name.upper()}", weight='bold', fontsize=11, pad=10)
    axes[1].legend(loc='upper right', frameon=True)
    axes[1].grid(axis='y', linestyle='--', alpha=0.5, zorder=0)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    return fig

def plot_home_away_bars(ha1, ha2, team1, team2, save_path=None):
    """
    Vẽ biểu đồ so sánh hiệu suất Sân nhà (Đội 1) vs Sân khách (Đội 2).
    Phân tách thang % tỷ lệ thắng và thang trung bình trận.
    """
    h_stats = ha1.get("Home", {}) if "Home" in ha1 else ha1
    a_stats = ha2.get("Away", {}) if "Away" in ha2 else ha2
    return plot_single_team_home_away(h_stats, a_stats, f"{team1} (Nhà) vs {team2} (Khách)", save_path=save_path)

def plot_h2h_donut(h2h_summary, save_path=None):
    """
    Vẽ biểu đồ Donut tỷ lệ đối đầu Thắng - Hòa - Thua.
    Hiển thị rõ cả số trận thắng cụ thể và tỷ lệ phần trăm tương ứng.
    """
    t1 = h2h_summary.get("Team1", "Đội 1")
    t2 = h2h_summary.get("Team2", "Đội 2")
    tot = h2h_summary.get("TotalMatches", 0)

    w1 = h2h_summary.get("Team1_Wins", 0)
    d = h2h_summary.get("Draws", 0)
    w2 = h2h_summary.get("Team2_Wins", 0)

    if tot == 0:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "Chưa có dữ liệu đối đầu trong giai đoạn này", ha='center', va='center', fontsize=11, weight='bold')
        ax.axis('off')
        return fig

    sizes = [w1, d, w2]
    pct1 = (w1 / tot * 100) if tot else 0
    pct_d = (d / tot * 100) if tot else 0
    pct2 = (w2 / tot * 100) if tot else 0

    labels = [
        f"{t1} Thắng\n{w1} trận ({pct1:.1f}%)",
        f"Hòa\n{d} trận ({pct_d:.1f}%)",
        f"{t2} Thắng\n{w2} trận ({pct2:.1f}%)"
    ]
    colors = ['#0284c7', '#94a3b8', '#e11d48']

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, autopct='%1.1f%%',
        startangle=90, colors=colors,
        wedgeprops=dict(width=0.45, edgecolor='white', linewidth=2.5),
        pctdistance=0.75
    )

    for at in autotexts:
        at.set_color('white')
        at.set_weight('bold')
        at.set_fontsize(10)
    for t in texts:
        t.set_fontsize(9.5)
        t.set_weight('bold')

    ax.text(0, 0, f"TỔNG CỘNG\n{tot}\ntrận đối đầu", ha='center', va='center',
            fontsize=11, weight='bold', color='#0f172a')
    ax.set_title(f"LỊCH SỬ ĐỐI ĐẦU ({tot} TRẬN GẦN NHẤT)\n{t1} vs {t2}", weight='bold', fontsize=12, pad=15)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    return fig

def plot_single_team_momentum(momentum, team_name, save_path=None):
    """
    Vẽ đồ thị tích lũy điểm số qua từng vòng đấu của riêng 1 đội bóng.
    Có chú thích rõ ý nghĩa các điểm màu: Xanh lá (Thắng), Vàng (Hòa), Đỏ (Thua).
    """
    cum = momentum.get("CumulativePoints", [])
    pts = momentum.get("Points", [])
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = list(range(1, len(cum) + 1))

    if cum:
        ax.plot(x, cum, marker='o', color='#0284c7', linewidth=2.5, zorder=3,
                label=f"Điểm tích lũy (Tổng: {cum[-1]}đ)")
        ax.annotate(f"Hiện tại: {cum[-1]}đ", (x[-1], cum[-1] + 1),
                    fontsize=9.5, weight='bold', color='#0369a1', ha='left')

    for i, p in enumerate(pts):
        c = '#16a34a' if p == 3 else ('#ca8a04' if p == 1 else '#dc2626')
        ax.scatter(i + 1, cum[i], color=c, s=55, zorder=5)

    # Chú thích màu sắc kết quả trận đấu
    legend_elements = [
        Line2D([0], [0], color='#0284c7', lw=2.5, label=f'Đường tích lũy điểm (Tổng: {cum[-1] if cum else 0}đ)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#16a34a', markersize=8, label='Thắng (+3 điểm)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#ca8a04', markersize=8, label='Hòa (+1 điểm)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#dc2626', markersize=8, label='Thua (+0 điểm)')
    ]

    ax.set_title(f"TIẾN TRÌNH TÍCH LŨY ĐIỂM SỐ CỦA {team_name.upper()} THEO TỪNG VÒNG ĐẤU",
                 weight='bold', fontsize=12, pad=12)
    ax.set_xlabel("Vòng đấu (Gameweek)", fontsize=10, weight='bold')
    ax.set_ylabel("Điểm số tích lũy", fontsize=10, weight='bold')
    ax.legend(handles=legend_elements, loc='upper left', frameon=True)
    ax.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    return fig

def plot_momentum_trend(momentum1, momentum2, team1, team2, save_path=None):
    """
    Vẽ đồ thị xu hướng tích lũy điểm số qua các vòng đấu của 2 đội đối đầu.
    """
    cum1 = momentum1.get("CumulativePoints", [])
    cum2 = momentum2.get("CumulativePoints", [])

    fig, ax = plt.subplots(figsize=(10, 5))
    x1 = list(range(1, len(cum1) + 1))
    x2 = list(range(1, len(cum2) + 1))
    max_len = max(len(x1), len(x2), 1)
    ms = 5 if max_len <= 50 else 0

    if cum1:
        ax.plot(x1, cum1, marker='o' if ms else None, markersize=ms, color='#0284c7', linewidth=2.4, label=f"{team1} ({cum1[-1]} điểm)", zorder=3)
        ax.annotate(f"{team1}: {cum1[-1]}đ", (x1[-1], cum1[-1]), xytext=(5, 0), textcoords='offset points',
                    fontsize=9, weight='bold', color='#0284c7', ha='left', va='center')
    if cum2:
        ax.plot(x2, cum2, marker='s' if ms else None, markersize=ms, color='#e11d48', linewidth=2.4, label=f"{team2} ({cum2[-1]} điểm)", zorder=3)
        ax.annotate(f"{team2}: {cum2[-1]}đ", (x2[-1], cum2[-1]), xytext=(5, 0), textcoords='offset points',
                    fontsize=9, weight='bold', color='#e11d48', ha='left', va='center')

    ax.set_xlim(0, max_len * 1.22)
    ax.set_title(f"XU HƯỚNG TÍCH LŨY ĐIỂM SỐ THEO VÒNG ĐẤU\n{team1.upper()} vs {team2.upper()}",
                 weight='bold', fontsize=12.5, pad=12)
    ax.set_xlabel("Vòng đấu (Gameweek)", fontsize=10.5, weight='bold')
    ax.set_ylabel("Điểm số tích lũy", fontsize=10.5, weight='bold')
    ax.legend(loc='upper left', frameon=True)
    ax.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    return fig

def plot_step21_time_series(df, save_path=None):
    """
    Vẽ 2 biểu đồ chuỗi thời gian phân tích 10 mùa giải Premier League theo thiết kế:
    1. BÀN THẮNG TRUNG BÌNH / TRẬN QUA 10 MÙA (Area Line Chart)
    2. TỶ LỆ THẮNG SÂN NHÀ VS SÂN KHÁCH (%) với chú thích điểm bất thường mùa 20/21
    """
    seasons_raw = sorted(df['Season'].dropna().unique())
    s_labels = [s.split('-')[0][-2:] + '/' + s.split('-')[1][-2:] if '-' in s else s for s in seasons_raw]

    avg_goals = []
    home_win = []
    away_win = []

    for s in seasons_raw:
        sub = df[df['Season'] == s]
        tot = len(sub)
        gf = sub['FTHG'].sum() + sub['FTAG'].sum()
        avg_goals.append(round(gf / tot, 2))
        home_win.append(round(len(sub[sub['FTR'] == 'H']) / tot * 100, 1))
        away_win.append(round(len(sub[sub['FTR'] == 'A']) / tot * 100, 1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.8))
    x = np.arange(len(s_labels))

    # BIỂU ĐỒ 1: BÀN THẮNG TB / TRẬN
    ax1.plot(x, avg_goals, color='#0284c7', marker='s', markersize=5, linewidth=2.5, zorder=4)
    ax1.fill_between(x, avg_goals, 2.58, color='#e0f2fe', alpha=0.6, zorder=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(s_labels, fontsize=9.5, weight='bold')
    ax1.set_ylabel("Bàn / trận", fontsize=10, weight='bold', color='#475569')
    ax1.set_ylim(2.4, 3.55)
    ax1.set_yticks([2.4, 2.6, 2.8, 3.0, 3.2, 3.4])
    ax1.set_title("BÀN THẮNG TRUNG BÌNH / TRẬN QUA 10 MÙA", fontsize=11, weight='bold', pad=12, color='#0f172a')
    ax1.grid(axis='y', linestyle='-', color='#e2e8f0', alpha=0.8, zorder=1)
    ax1.grid(axis='x', linestyle='-', color='#f1f5f9', alpha=0.8, zorder=1)

    for i, txt in enumerate(avg_goals):
        y_off = 0.05 if i not in (5, 7) else 0.06
        ax1.annotate(f"{txt:.2f}", (x[i], txt + y_off), ha='center', fontsize=8.5, weight='bold', color='#0f172a',
                     bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.75), zorder=6)

    # BIỂU ĐỒ 2: TỶ LỆ THẮNG SÂN NHÀ VS SÂN KHÁCH
    ax2.plot(x, home_win, color='#0284c7', marker='o', markersize=5.5, linewidth=2.2, label='Chủ nhà thắng (%)', zorder=4)
    ax2.plot(x, away_win, color='#dc2626', marker='s', markersize=5, linewidth=2.2, label='Khách thắng (%)', zorder=4)
    ax2.set_xticks(x)
    ax2.set_xticklabels(s_labels, fontsize=9.5, weight='bold')
    ax2.set_ylabel("Tỷ lệ (%)", fontsize=10, weight='bold', color='#475569')
    ax2.set_ylim(25, 53)
    ax2.set_yticks([25, 30, 35, 40, 45, 50])
    ax2.set_title("TỶ LỆ THẮNG SÂN NHÀ VS SÂN KHÁCH (%)", fontsize=11, weight='bold', pad=12, color='#0f172a')
    ax2.legend(loc='upper right', fontsize=8.5, frameon=True, facecolor='white', edgecolor='#cbd5e1')
    ax2.grid(axis='y', linestyle='-', color='#e2e8f0', alpha=0.8, zorder=1)
    ax2.grid(axis='x', linestyle='-', color='#f1f5f9', alpha=0.8, zorder=1)

    # Chú thích điểm bất thường mùa 2020-2021 (Không khán giả)
    idx_covid = 3
    ax2.annotate("20/21 (Không khán giả)\nNhà 37.9% < Khách 40.3%",
                 xy=(idx_covid, 38.6), xycoords='data',
                 xytext=(idx_covid - 2.85, 39.2), textcoords='data',
                 arrowprops=dict(arrowstyle="->", color='#334155', lw=1.2),
                 bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#94a3b8", lw=1, alpha=0.95),
                 fontsize=8.2, weight='bold', color='#0f172a', zorder=6)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    return fig

def plot_standings_overview(standings_df, season_name="", save_path=None):
    """
    Vẽ biểu đồ thanh ngang trực quan hóa bảng xếp hạng điểm số và hiệu số giải đấu.
    Phân tầng màu sắc: Top 4 (C1), Top 5-6 (C2/C3), Nhóm giữa BXH, Top 3 cuối bảng (Xuống hạng).
    """
    df_sorted = standings_df.sort_values(by="Rank", ascending=False).copy()
    fig, ax = plt.subplots(figsize=(10, max(6, len(df_sorted) * 0.38)))

    n_teams = len(df_sorted)
    colors = []
    for rank in df_sorted['Rank']:
        if rank <= 4:
            colors.append('#0284c7')
        elif rank <= 6:
            colors.append('#0d9488')
        elif rank > n_teams - 3:
            colors.append('#dc2626')
        else:
            colors.append('#64748b')

    bars = ax.barh(df_sorted['Team'], df_sorted['PTS'], color=colors, height=0.65, zorder=3)
    ax.set_xlabel("Điểm số (PTS)", fontsize=10.5, weight='bold')
    title_suffix = f" - MÙA GIẢI {season_name}" if season_name else ""
    ax.set_title(f"BẢNG XẾP HẠNG ĐIỂM SỐ VÀ HIỆU SỐ BÀN THẮNG{title_suffix}", fontsize=12, weight='bold', pad=12)
    ax.grid(axis='x', linestyle='--', alpha=0.5, zorder=0)

    for bar, (_, row) in zip(bars, df_sorted.iterrows()):
        pts = int(row['PTS'])
        gd = int(row['GD'])
        gd_str = f"+{gd}" if gd > 0 else str(gd)
        ax.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height() / 2,
                f"{pts}đ (HS: {gd_str})", va='center', ha='left', fontsize=8.5, weight='bold', color='#1e293b')

    max_pts = df_sorted['PTS'].max() if not df_sorted.empty else 100
    ax.set_xlim(0, max_pts * 1.18)

    legend_elements = [
        Line2D([0], [0], color='#0284c7', lw=6, label='Top 4 (Champions League)'),
        Line2D([0], [0], color='#0d9488', lw=6, label='Top 5-6 (Europa / Conference League)'),
        Line2D([0], [0], color='#64748b', lw=6, label='Nhóm an toàn giữa BXH'),
        Line2D([0], [0], color='#dc2626', lw=6, label='Top 3 cuối bảng (Nguy cơ xuống hạng)')
    ]
    ax.legend(handles=legend_elements, loc='lower right', frameon=True, fontsize=8.5)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    return fig


def plot_ml_benchmark(results_df, save_path=None):
    """
    Vẽ biểu đồ đôi so sánh đa chiều giữa 5 mô hình ML/DL:
    - Trái: Độ chính xác (Accuracy %) & F1-Macro (x100)
    - Phải: Log-Loss (Cột xanh lá đánh dấu mô hình tối ưu nhất)
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.5))

    models_names = results_df["Model"]
    x_pos = np.arange(len(models_names))
    width = 0.35

    ax1.bar(
        x_pos - width / 2,
        results_df["Accuracy"] * 100,
        width,
        label="Độ chính xác - Accuracy (%)",
        color="#0284c7",
        zorder=3,
    )
    ax1.bar(
        x_pos + width / 2,
        results_df["F1_Macro"] * 100,
        width,
        label="F1-Macro (x100)",
        color="#10b981",
        zorder=3,
    )
    ax1.set_title("SO SÁNH ĐỘ CHÍNH XÁC (ACCURACY) & F1-MACRO", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(models_names, rotation=16, ha="right", fontsize=9.5, weight="bold")
    ax1.set_ylabel("Tỷ lệ (%)", fontsize=10, weight="bold")
    max_metric = max(results_df["Accuracy"].max() * 100, results_df["F1_Macro"].max() * 100, 55)
    ax1.set_ylim(0, min(100, max_metric + 14))
    ax1.grid(axis="y", linestyle="--", alpha=0.6, zorder=0)
    ax1.legend(loc="upper left", frameon=True)

    for i, v in enumerate(results_df["Accuracy"]):
        ax1.text(i - width / 2, v * 100 + 0.8, f"{v * 100:.1f}%", ha="center", fontsize=9, fontweight="bold", color="#0369a1")
    for i, v in enumerate(results_df["F1_Macro"]):
        ax1.text(i + width / 2, v * 100 + 0.8, f"{v * 100:.1f}%", ha="center", fontsize=9, fontweight="bold", color="#047857")

    min_loss = results_df["Log_Loss"].min()
    max_loss = results_df["Log_Loss"].max()
    colors = ["#16a34a" if v == min_loss else "#0ea5e9" for v in results_df["Log_Loss"]]
    bars = ax2.bar(x_pos, results_df["Log_Loss"], color=colors, width=0.52, zorder=3)
    ax2.set_title("SO SÁNH LOG-LOSS (CÀNG THẤP CÀNG TỐI ƯU)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(models_names, rotation=16, ha="right", fontsize=9.5, weight="bold")
    ax2.set_ylabel("Log-Loss", fontsize=10, weight="bold")
    ax2.set_ylim(min_loss * 0.94, max_loss * 1.06)
    ax2.grid(axis="y", linestyle="--", alpha=0.6, zorder=0)

    for bar in bars:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0, yval + (max_loss - min_loss + 0.05) * 0.04,
                 f"{yval:.4f}", ha="center", fontsize=9, fontweight="bold", color="#0f172a")

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=250, bbox_inches="tight")
        plt.close()
    return fig


def plot_ml_confusion_matrix(cm, model_name, save_path=None):
    """Vẽ Ma trận nhầm lẫn (Confusion Matrix) 3 lớp H / D / A."""
    class_names = ["Chủ nhà (H)", "Hòa (D)", "Khách (A)"]
    fig, ax = plt.subplots(figsize=(5.5, 4.4))
    sns.heatmap(
        np.array(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.8,
        linecolor="white",
        annot_kws={"size": 11, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(f"MA TRẬN NHẦM LẪN - {model_name.upper()}", fontsize=11, fontweight="bold", pad=10)
    ax.set_ylabel("Thực tế (Actual)", fontsize=10, weight="bold")
    ax.set_xlabel("Dự đoán (Predicted)", fontsize=10, weight="bold")
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=250, bbox_inches="tight")
        plt.close()
    return fig


def plot_ml_win_probabilities(probs_dict, home_team, away_team, save_path=None):
    """
    Vẽ biểu đồ thanh ngang xếp chồng (100% Stacked Horizontal Bar)
    so sánh xác suất dự đoán đội thắng (1X2) giữa 5 mô hình ML & Deep Learning.
    """
    labels = list(probs_dict.keys())
    h_vals = [probs_dict[k]["Home"] for k in labels]
    d_vals = [probs_dict[k]["Draw"] for k in labels]
    a_vals = [probs_dict[k]["Away"] for k in labels]

    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10.5, max(4.2, len(labels) * 0.68)))

    ax.barh(y, h_vals, color="#0284c7", height=0.58, label=f"{home_team} thắng (H)", zorder=3)
    ax.barh(y, d_vals, left=h_vals, color="#94a3b8", height=0.58, label="Hòa (D)", zorder=3)
    left_a = [h + d for h, d in zip(h_vals, d_vals)]
    ax.barh(y, a_vals, left=left_a, color="#e11d48", height=0.58, label=f"{away_team} thắng (A)", zorder=3)

    for i in range(len(labels)):
        if h_vals[i] >= 8:
            ax.text(h_vals[i] / 2, y[i], f"{h_vals[i]:.1f}%", va="center", ha="center", color="white", fontsize=9, weight="bold")
        if d_vals[i] >= 8:
            ax.text(h_vals[i] + d_vals[i] / 2, y[i], f"{d_vals[i]:.1f}%", va="center", ha="center", color="white", fontsize=9, weight="bold")
        if a_vals[i] >= 8:
            ax.text(left_a[i] + a_vals[i] / 2, y[i], f"{a_vals[i]:.1f}%", va="center", ha="center", color="white", fontsize=9, weight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5, weight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Xác suất dự đoán (%)", fontsize=10, weight="bold")
    ax.set_title(f"SO SÁNH XÁC SUẤT DỰ ĐOÁN ĐỘI THẮNG (1X2) — 5 MÔ HÌNH ML & DL\n{home_team.upper()} vs {away_team.upper()}",
                 fontsize=11.5, weight="bold", pad=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=True, fontsize=9)
    ax.grid(axis="x", linestyle="--", alpha=0.4, zorder=0)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=250, bbox_inches="tight")
        plt.close()
    return fig
