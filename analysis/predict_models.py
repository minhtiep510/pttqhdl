"""
Module analysis/predict_models.py:
File DỰ ĐOÁN riêng biệt — nạp các mô hình đã huấn luyện (.joblib) từ thư mục models/
và thực hiện dự đoán xác suất đội thắng (1X2) cho bất kỳ cặp đấu nào.

Chạy kiểm tra nhanh từ terminal:
    python analysis/predict_models.py
"""

import json
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import joblib
import numpy as np
import pandas as pd

from analysis.ml_features import (
    MODELS_DIR,
    RESULTS_DIR,
    build_single_match_features,
    clean_model_filename,
)


def load_ml_artifacts(df=None):
    """
    Nạp các mô hình (.joblib), danh sách đặc trưng, bảng kết quả và metadata.
    Nếu chưa có file đã huấn luyện, tự động gọi train_models.train_and_compare_models().
    """
    feat_path = os.path.join(MODELS_DIR, "feature_columns.json")
    csv_path = os.path.join(RESULTS_DIR, "model_comparison.csv")
    meta_path = os.path.join(RESULTS_DIR, "benchmark_metadata.json")

    if not (os.path.exists(feat_path) and os.path.exists(csv_path) and os.path.exists(meta_path)):
        from analysis.train_models import train_and_compare_models
        train_and_compare_models(df=df, verbose=False)

    with open(feat_path, "r", encoding="utf-8") as f:
        feature_cols = json.load(f)
    results_df = pd.read_csv(csv_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    loaded_models = {}
    for name in results_df["Model"]:
        clean_name = clean_model_filename(name)
        m_path = os.path.join(MODELS_DIR, f"{clean_name}.joblib")
        if os.path.exists(m_path):
            loaded_models[name] = joblib.load(m_path)

    return loaded_models, feature_cols, results_df, meta


def predict_match_all_models(
    df,
    home_team,
    away_team,
    loaded_models=None,
    feature_cols=None,
    results_df=None,
    b365_odds=None,
):
    """
    Dự đoán xác suất đội thắng 1X2 (Chủ nhà thắng / Hòa / Khách thắng)
    bằng toàn bộ 5 mô hình ML/DL + Ensemble trung bình.
    """
    if loaded_models is None or feature_cols is None or results_df is None:
        loaded_models, feature_cols, results_df, _ = load_ml_artifacts(df=df)

    X_live, raw_feats = build_single_match_features(
        df, home_team, away_team, feature_cols, b365_odds=b365_odds
    )

    per_model = []
    probs_dict = {}
    all_h, all_d, all_a = [], [], []

    best_model_name = results_df.sort_values("Log_Loss", ascending=True).iloc[0]["Model"]

    for _, r in results_df.iterrows():
        name = r["Model"]
        model = loaded_models.get(name)
        if model is None:
            continue

        proba = model.predict_proba(X_live)[0]
        p_h = round(float(proba[0]) * 100, 1)
        p_d = round(float(proba[1]) * 100, 1)
        p_a = round(float(proba[2]) * 100, 1)

        all_h.append(p_h)
        all_d.append(p_d)
        all_a.append(p_a)

        pred_idx = int(np.argmax(proba))
        pred_label = f"{home_team} thắng" if pred_idx == 0 else ("Hòa" if pred_idx == 1 else f"{away_team} thắng")

        probs_dict[name] = {"Home": p_h, "Draw": p_d, "Away": p_a}
        per_model.append({
            "Model": name,
            "HomeWinProb": p_h,
            "DrawProb": p_d,
            "AwayWinProb": p_a,
            "Predicted": pred_label,
            "Confidence": round(float(np.max(proba)) * 100, 1),
            "Test_Accuracy": round(float(r["Accuracy"]) * 100, 2),
            "Test_LogLoss": round(float(r["Log_Loss"]), 4),
            "IsBest": name == best_model_name,
        })

    ens_h = round(float(np.mean(all_h)), 1) if all_h else 33.3
    ens_d = round(float(np.mean(all_d)), 1) if all_d else 33.3
    ens_a = round(float(np.mean(all_a)), 1) if all_a else 33.4

    best_row = next((x for x in per_model if x["IsBest"]), per_model[0] if per_model else {})

    return {
        "BestModel": best_model_name,
        "BestPrediction": best_row,
        "Ensemble": {"Home": ens_h, "Draw": ens_d, "Away": ens_a},
        "PerModel": per_model,
        "ProbsDict": probs_dict,
        "Features": raw_feats,
    }


if __name__ == "__main__":
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass
    from data_processing.load_data import load_all_data

    df_all = load_all_data()
    home = sys.argv[1] if len(sys.argv) > 1 else "Arsenal"
    away = sys.argv[2] if len(sys.argv) > 2 else "Man City"

    out = predict_match_all_models(df_all, home, away)
    print(f"=== DỰ ĐOÁN ĐỘI THẮNG: {home} (Nhà) vs {away} (Khách) ===")
    print(f"Mô hình tối ưu: {out['BestModel']} -> {out['BestPrediction']['Predicted']} ({out['BestPrediction']['Confidence']}%)")
    print(f"Ensemble 5 mô hình: {home} {out['Ensemble']['Home']}% | Hòa {out['Ensemble']['Draw']}% | {away} {out['Ensemble']['Away']}%")
    print(pd.DataFrame(out["PerModel"])[["Model", "HomeWinProb", "DrawProb", "AwayWinProb", "Predicted", "Test_LogLoss"]].to_string(index=False))
