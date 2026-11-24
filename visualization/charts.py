import os
import tempfile
os.environ['MPLCONFIGDIR'] = os.path.join(tempfile.gettempdir(), "matplotlib_cache")

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'sans-serif']

def plot_correlation_heatmap(corr_matrix, save_path=None):
    """
    Vẽ ma trận tương quan giữa các chỉ số kỹ thuật và kết quả chiến thắng.
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
                linewidths=0.5, linecolor='white', ax=ax, cbar_kws={'label': 'Hệ số tương quan Pearson'})
    ax.set_title("MA TRẬN TƯƠNG QUAN (CORRELATION MATRIX)\nGIỮA CÁC CHỈ SỐ KỸ THUẬT VÀ KẾT QUẢ TRẬN ĐẤU",
                 fontsize=13, weight='bold', pad=15)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    return fig

def plot_goal_distribution(desc_stats, save_path=None):
    """
    Vẽ biểu đồ khảo sát phân phối bàn thắng và tỷ lệ kết quả (Home Win ~45%, Draw ~25%, Away Win ~30%).
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    labels = [
        f"Chủ nhà thắng\n({desc_stats.get('HomeWinRate', 45.0)}%)",
        f"Hòa\n({desc_stats.get('DrawRate', 25.0)}%)",
        f"Khách thắng\n({desc_stats.get('AwayWinRate', 30.0)}%)"
    ]
    sizes = [desc_stats.get('HomeWinRate', 45.0), desc_stats.get('DrawRate', 25.0), desc_stats.get('AwayWinRate', 30.0)]
    colors = ['#0284c7', '#94a3b8', '#e11d48']

    wedges, texts, autotexts = axes[0].pie(
        sizes, labels=labels, autopct='%1.1f%%', startangle=140, colors=colors,
        wedgeprops=dict(width=0.45, edgecolor='white', linewidth=2)
    )
    for at in autotexts:
        at.set_color('white')
        at.set_weight('bold')
    axes[0].set_title("TỶ LỆ KẾT QUẢ TRẬN ĐẤU\n(Ưu thế sân nhà ~45%)", weight='bold', fontsize=12)

    dist = desc_stats.get("GoalsDistribution", {})
    if dist:
        goals = list(dist.keys())[:7]
        counts = [dist[k] for k in goals]
        bars = axes[1].bar(goals, counts, color='#3b82f6', edgecolor='#1d4ed8', width=0.6)
        axes[1].axvline(desc_stats.get("AvgGoalsPerMatch", 2.72), color='#ef4444', linestyle='--', linewidth=2,
                        label=f"TB: {desc_stats.get('AvgGoalsPerMatch', 2.72)} bàn/trận")
        axes[1].set_title(f"PHÂN PHỐI SỐ BÀN THẮNG MỖI TRẬN\n(Trung bình: ~{desc_stats.get('AvgGoalsPerMatch', 2.72)} bàn/trận)", weight='bold', fontsize=12)
        axes[1].set_xlabel("Tổng số bàn thắng trong trận")
        axes[1].set_ylabel("Số lượng trận đấu")
        axes[1].legend()

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    return fig

def plot_radar_metrics(metrics1, metrics2, team1, team2, save_path=None):
    """
    Vẽ Radar Chart so sánh tương quan sức mạnh giữa 2 đội bóng.
    """
    categories = ['Tấn công', 'Phòng ngự', 'Chính xác sút', 'Tạo cơ hội', 'Phạt góc', 'Kỷ luật']
    keys = ['Attack', 'Defense', 'Accuracy', 'ChanceCreation', 'CornerThreat', 'Discipline']

    vals1 = [metrics1.get(k, 50) for k in keys]
    vals2 = [metrics2.get(k, 50) for k in keys]

    vals1 += vals1[:1]
    vals2 += vals2[:1]
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    plt.xticks(angles[:-1], categories, color='#1e293b', size=11, weight='bold')
    plt.yticks([20, 40, 60, 80, 100], ["20", "40", "60", "80", "100"], color="#64748b", size=9)
    plt.ylim(0, 105)

    ax.plot(angles, vals1, linewidth=2.5, linestyle='solid', label=f"{team1} (Chủ nhà)", color='#0284c7')
    ax.fill(angles, vals1, color='#0284c7', alpha=0.3)

    ax.plot(angles, vals2, linewidth=2.5, linestyle='solid', label=f"{team2} (Khách)", color='#e11d48')
    ax.fill(angles, vals2, color='#e11d48', alpha=0.3)

    plt.title(f"SO SÁNH TƯƠNG QUAN SỨC MẠNH\n{team1.upper()} vs {team2.upper()}", size=14, weight='bold', pad=25)
    plt.legend(loc='upper right', bbox_to_anchor=(1.25, 1.1), frameon=True)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    return fig

def plot_single_team_radar(metrics, team_name, save_path=None):
    """
    Vẽ Radar Chart chỉ số năng lực của riêng 1 đội bóng (so sánh với mức chuẩn trung bình giải 50).
    """
    categories = ['Tấn công', 'Phòng ngự', 'Chính xác sút', 'Tạo cơ hội', 'Phạt góc', 'Kỷ luật']
    keys = ['Attack', 'Defense', 'Accuracy', 'ChanceCreation', 'CornerThreat', 'Discipline']

    vals = [metrics.get(k, 50) for k in keys]
    vals += vals[:1]
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    plt.xticks(angles[:-1], categories, color='#0f172a', size=11, weight='bold')
    plt.yticks([20, 40, 60, 80, 100], ["20", "40", "60", "80", "100"], color="#64748b", size=9)
    plt.ylim(0, 105)

    bench = [50] * len(categories)
    bench += bench[:1]
    ax.plot(angles, bench, linewidth=1.2, linestyle='--', color='#94a3b8', label='Mức chuẩn TB giải (50)')

    ax.plot(angles, vals, linewidth=2.5, linestyle='solid', color='#0284c7', label=f"{team_name}")
    ax.fill(angles, vals, color='#0284c7', alpha=0.35)

    plt.title(f"HỒ SƠ NĂNG LỰC CHIẾN THUẬT: {team_name.upper()}", size=13, weight='bold', pad=20)
    plt.legend(loc='upper right', bbox_to_anchor=(1.25, 1.1), frameon=True)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    return fig

def plot_single_team_momentum(momentum, team_name, save_path=None):
    """
    Vẽ đồ thị tích lũy điểm số qua từng vòng đấu của riêng 1 đội bóng.
    """
    cum = momentum.get("CumulativePoints", [])
    pts = momentum.get("Points", [])
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = range(1, len(cum) + 1)
    ax.plot(x, cum, marker='o', color='#0284c7', linewidth=2.5, label=f"Điểm tích lũy (Tổng: {cum[-1] if cum else 0}đ)")

    for i, p in enumerate(pts):
        c = '#16a34a' if p == 3 else ('#ca8a04' if p == 1 else '#dc2626')
        ax.scatter(i + 1, cum[i], color=c, s=50, zorder=5)

    ax.set_title(f"TIẾN TRÌNH TÍCH LŨY ĐIỂM SỐ CỦA {team_name.upper()} THEO VÒNG ĐẤU", weight='bold', fontsize=12, pad=10)
    ax.set_xlabel("Vòng đấu (Gameweek)", fontsize=10)
    ax.set_ylabel("Điểm số", fontsize=10)
    ax.legend(frameon=True)
    ax.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    return fig

def plot_momentum_trend(momentum1, momentum2, team1, team2, save_path=None):
    """
    Vẽ đồ thị xu hướng tích lũy điểm số qua các vòng đấu của 2 đội.
    """
    cum1 = momentum1.get("CumulativePoints", [])
    cum2 = momentum2.get("CumulativePoints", [])

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(range(1, len(cum1) + 1), cum1, marker='o', color='#0284c7', linewidth=2.5, label=f"{team1} ({cum1[-1] if cum1 else 0}đ)")
    ax.plot(range(1, len(cum2) + 1), cum2, marker='s', color='#e11d48', linewidth=2.5, label=f"{team2} ({cum2[-1] if cum2 else 0}đ)")

    ax.set_title("XU HƯỚNG TÍCH LŨY ĐIỂM SỐ THEO VÒNG ĐẤU", weight='bold', fontsize=13, pad=12)
    ax.set_xlabel("Vòng đấu (Gameweek)", fontsize=11)
    ax.set_ylabel("Điểm tích lũy (Cumulative Points)", fontsize=11)
    ax.legend(frameon=True)
    ax.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    return fig

def plot_h2h_donut(h2h_summary, save_path=None):
    """
    Vẽ biểu đồ Donut tỷ lệ đối đầu Thắng - Hòa - Thua.
    """
    t1 = h2h_summary.get("Team1", "Đội 1")
    t2 = h2h_summary.get("Team2", "Đội 2")
    sizes = [h2h_summary.get("Team1_Wins", 0), h2h_summary.get("Draws", 0), h2h_summary.get("Team2_Wins", 0)]
    labels = [f"{t1} Thắng", "Hòa", f"{t2} Thắng"]
    colors = ['#0284c7', '#94a3b8', '#e11d48']

    fig, ax = plt.subplots(figsize=(7, 5))
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, autopct='%1.1f%%',
        startangle=90, colors=colors,
        wedgeprops=dict(width=0.4, edgecolor='white', linewidth=2)
    )

    for at in autotexts:
        at.set_color('white')
        at.set_weight('bold')

    ax.set_title(f"LỊCH SỬ ĐỐI ĐẦU ({h2h_summary.get('TotalMatches', 0)} TRẬN)\n{t1} vs {t2}", weight='bold', fontsize=12, pad=15)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    return fig

def plot_home_away_bars(ha1, ha2, team1, team2, save_path=None):
    """
    Vẽ biểu đồ cột so sánh hiệu suất Sân nhà (Đội 1) vs Sân khách (Đội 2).
    """
    h_stats = ha1.get("Home", {})
    a_stats = ha2.get("Away", {})

    labels = ['Tỷ lệ Thắng (%)', 'Bàn thắng TB', 'Bàn thua TB', 'Điểm TB']
    v_home = [h_stats.get("WinRate", 0), h_stats.get("GF_Avg", 0), h_stats.get("GA_Avg", 0), h_stats.get("Pts_Avg", 0)]
    v_away = [a_stats.get("WinRate", 0), a_stats.get("GF_Avg", 0), a_stats.get("GA_Avg", 0), a_stats.get("Pts_Avg", 0)]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width/2, v_home, width, label=f"{team1} (Sân nhà)", color='#0284c7')
    ax.bar(x + width/2, v_away, width, label=f"{team2} (Sân khách)", color='#e11d48')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, weight='bold')
    ax.set_title("HIỆU SUẤT SÂN NHÀ VS SÂN KHÁCH", weight='bold', fontsize=12)
    ax.legend()

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    return fig

def plot_poisson_heatmap(score_matrix, team1, team2, save_path=None):
    """
    Vẽ Heatmap ma trận xác suất tỷ số Poisson.
    """
    fig, ax = plt.subplots(figsize=(7, 6))
    matrix_arr = np.array(score_matrix) * 100

    sns.heatmap(matrix_arr, annot=True, fmt=".1f", cmap="YlGnBu", cbar_kws={'label': 'Xác suất (%)'}, ax=ax,
                linewidths=0.5, linecolor='white')

    ax.set_title(f"MA TRẬN XÁC SUẤT TỶ SỐ (POISSON MODEL)\n{team1} vs {team2}", fontsize=13, weight='bold', pad=15)
    ax.set_xlabel(f"Bàn thắng của {team2} (Đội khách)", fontsize=11, weight='bold')
    ax.set_ylabel(f"Bàn thắng của {team1} (Đội nhà)", fontsize=11, weight='bold')

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    return fig
