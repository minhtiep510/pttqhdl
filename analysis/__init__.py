"""
Module analysis:
Chứa các thuật toán phân tích phong độ, thống kê bàn thắng, tương quan và lịch sử đối đầu.
"""

from .form_analysis import (
    get_recent_form,
    get_points_momentum,
    get_league_standings,
    get_home_away_form,
    get_home_form_table,
    get_away_form_table,
    get_team_matches_detail
)
from .goal_analysis import (
    get_descriptive_stats,
    get_correlation_analysis,
    get_team_goal_stats,
    predict_poisson_goals
)
from .h2h_analysis import (
    get_head_to_head_summary,
    get_head_to_head_matches
)

__all__ = [
    "get_recent_form",
    "get_points_momentum",
    "get_league_standings",
    "get_home_away_form",
    "get_home_form_table",
    "get_away_form_table",
    "get_team_matches_detail",
    "get_descriptive_stats",
    "get_correlation_analysis",
    "get_team_goal_stats",
    "predict_poisson_goals",
    "get_head_to_head_summary",
    "get_head_to_head_matches"
]
