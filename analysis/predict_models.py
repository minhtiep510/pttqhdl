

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
):
    """
    Dự đoán xác suất đội thắng 1X2 (Chủ nhà thắng / Hòa / Khách thắng)
    bằng toàn bộ 5 mô hình ML/DL + Ensemble trung bình.
    """
    if loaded_models is None or feature_cols is None or results_df is None:
        loaded_models, feature_cols, results_df, _ = load_ml_artifacts(df=df)

    X_live, raw_feats = build_single_match_features(
        df, home_team, away_team, feature_cols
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


def _select_team_interactive(teams, prompt_text, exclude_team=None):
    """Cho phép người dùng chọn đội bằng số thứ tự hoặc nhập tên đội từ bàn phím."""
    while True:
        raw = input(prompt_text).strip()
        if raw.lower() in ("q", "quit", "exit"):
            return None
        if not raw:
            print("  [!] Vui lòng nhập số thứ tự hoặc tên câu lạc bộ.")
            continue

        chosen = None
        if raw.isdigit():
            idx = int(raw)
            if 1 <= idx <= len(teams):
                chosen = teams[idx - 1]
            else:
                print(f"  [!] Số thứ tự phải nằm trong khoảng 1 đến {len(teams)}.")
                continue
        else:
            exact = [t for t in teams if t.lower() == raw.lower()]
            if exact:
                chosen = exact[0]
            else:
                matches = [t for t in teams if raw.lower() in t.lower()]
                if len(matches) == 1:
                    chosen = matches[0]
                elif len(matches) > 1:
                    print(f"  [!] Có nhiều đội khớp '{raw}': {', '.join(matches)}. Vui lòng nhập rõ hơn hoặc chọn số.")
                    continue
                else:
                    print(f"  [!] Không tìm thấy câu lạc bộ '{raw}'. Vui lòng nhập lại.")
                    continue

        if exclude_team and chosen == exclude_team:
            print(f"  [!] Đội khách không được trùng với đội chủ nhà ({exclude_team}). Vui lòng chọn đội khác!")
            continue
        return chosen


def _print_prediction_report(out, home, away):
    print("\n" + "=" * 78)
    print(f" KẾT QUẢ DỰ ĐOÁN ĐỘI THẮNG: {home.upper()} (CHỦ NHÀ) vs {away.upper()} (KHÁCH)")
    print("=" * 78)
    best = out["BestPrediction"]
    ens = out["Ensemble"]
    print(f" • Mô hình tối ưu nhất : {out['BestModel']} (Log-Loss Test: {best['Test_LogLoss']})")
    print(f" • Nhận định chính     : {best['Predicted'].upper()} (Độ tự tin: {best['Confidence']}%)")
    print(f" • Trung bình 5 mô hình: {home} thắng {ens['Home']}%  |  Hòa {ens['Draw']}%  |  {away} thắng {ens['Away']}%")
    print("-" * 78)
    disp_df = pd.DataFrame(out["PerModel"])[
        ["Model", "HomeWinProb", "DrawProb", "AwayWinProb", "Predicted", "Test_Accuracy", "Test_LogLoss"]
    ].rename(columns={
        "Model": "Mô hình",
        "HomeWinProb": f"{home} (%)",
        "DrawProb": "Hòa (%)",
        "AwayWinProb": f"{away} (%)",
        "Predicted": "Dự đoán",
        "Test_Accuracy": "Acc Test (%)",
        "Test_LogLoss": "Log-Loss",
    })
    print(disp_df.to_string(index=False))
    print("=" * 78 + "\n")


def run_interactive_cli():
    """Chạy giao diện chọn đội trực tiếp trên terminal."""
    from data_processing.load_data import load_all_data

    print("Đang tải dữ liệu và nạp 5 mô hình dự đoán...")
    df_all = load_all_data()
    loaded_models, feature_cols, results_df, _ = load_ml_artifacts(df=df_all)
    teams = sorted(list(set(df_all["HomeTeam"]).union(set(df_all["AwayTeam"]))))

    # Nếu truyền sẵn 2 đội qua tham số dòng lệnh thì chạy thẳng 1 lần
    if len(sys.argv) >= 3:
        h_arg, a_arg = sys.argv[1].strip(), sys.argv[2].strip()
        h_match = next((t for t in teams if t.lower() == h_arg.lower()), None)
        a_match = next((t for t in teams if t.lower() == a_arg.lower()), None)
        if not h_match or not a_match:
            print(f"[LỖI] Không tìm thấy tên đội hợp lệ. Danh sách CLB: {', '.join(teams)}")
            return
        if h_match == a_match:
            print("[LỖI] Đội chủ nhà và đội khách phải khác nhau!")
            return
        out = predict_match_all_models(df_all, h_match, a_match, loaded_models, feature_cols, results_df)
        _print_prediction_report(out, h_match, a_match)
        return

    # Chế độ tương tác cho phép người dùng tự chọn đội
    print("\n" + "=" * 78)
    print(" DANH SÁCH 34 CÂU LẠC BỘ NGOẠI HẠNG ANH (CHỌN SỐ HOẶC NHẬP TÊN ĐỘI)")
    print("=" * 78)
    cols = 3
    rows = (len(teams) + cols - 1) // cols
    for r in range(rows):
        line_parts = []
        for c in range(cols):
            idx = r + c * rows
            if idx < len(teams):
                line_parts.append(f"{idx + 1:>2}. {teams[idx]:<20}")
        print("  " + "".join(line_parts))
    print("=" * 78)
    print(" (Gõ 'q' bất kỳ lúc nào để thoát)\n")

    while True:
        home = _select_team_interactive(teams, ">> Chọn Đội Chủ Nhà (nhập số 1-34 hoặc tên CLB): ")
        if home is None:
            print("Đã thoát chương trình dự đoán.")
            break

        away = _select_team_interactive(
            teams,
            f">> Chọn Đội Khách đối đầu với {home} (nhập số 1-34 hoặc tên CLB): ",
            exclude_team=home,
        )
        if away is None:
            print("Đã thoát chương trình dự đoán.")
            break

        out = predict_match_all_models(df_all, home, away, loaded_models, feature_cols, results_df)
        _print_prediction_report(out, home, away)

        cont = input("Bạn có muốn dự đoán cặp đấu khác không? (y/n, mặc định n): ").strip().lower()
        if cont not in ("y", "yes", "c", "co"):
            print("Đã kết thúc phiên dự đoán.")
            break
        print()


if __name__ == "__main__":
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass
    run_interactive_cli()
