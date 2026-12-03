"""
Module analysis/train_models.py:
File HUẤN LUYỆN & ĐÁNH GIÁ riêng biệt cho 5 mô hình dự đoán kết quả trận đấu:
- 4 mô hình Machine Learning: Logistic Regression, Random Forest, SVM, XGBoost
- 1 mô hình Deep Learning: Neural Network (MLPClassifier)

Chạy trực tiếp từ terminal:
    python analysis/train_models.py
"""

import json
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.svm import SVC
import xgboost as xgb

from analysis.ml_features import (
    CLASS_NAMES,
    MODELS_DIR,
    RESULTS_DIR,
    build_feature_dataset,
    clean_model_filename,
)


def get_default_models():
    """Khởi tạo 5 mô hình đại diện độc lập: 4 Machine Learning + 1 Deep Learning (MLP)."""
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, C=0.05, random_state=42)),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=7,
            min_samples_split=6,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
        "Support Vector Machine (SVM)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", C=1.0, probability=True, random_state=42)),
            ]
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=1.0,
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1,
        ),
        "Neural Network (MLP)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("sel", SelectKBest(f_classif, k=16)),
                (
                    "mlp",
                    MLPClassifier(
                        hidden_layer_sizes=(16,),
                        activation="tanh",
                        alpha=5.0,
                        learning_rate_init=0.005,
                        max_iter=150,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def train_and_compare_models(df=None, window=5, verbose=True):
    """
    Huấn luyện và đánh giá 5 mô hình theo chuỗi thời gian (Train 80% / Test 20%),
    lưu toàn bộ file .joblib vào models/ và kết quả benchmark/biểu đồ vào results/.
    """
    if df is None:
        from data_processing.load_data import load_all_data
        df = load_all_data()

    df_feat, feature_cols = build_feature_dataset(df, window=window)
    X = df_feat[feature_cols].copy()
    y = df_feat["Target"].copy()

    # Phân chia Train/Test theo chuỗi thời gian (Time-Series)
    split_idx = int(len(df_feat) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    split_date_str = df_feat.iloc[split_idx]["Date"].strftime("%d/%m/%Y")

    if verbose:
        print(f"[THÔNG BÁO] Số mẫu huấn luyện (Train): {len(X_train)} trận (Đến ngày {split_date_str})")
        print(f"[THÔNG BÁO] Số mẫu kiểm thử (Test):     {len(X_test)} trận (Các trận tiếp theo trong tương lai)")
        print("\n" + "=" * 68)
        print(f"{'MÔ HÌNH':<30} | {'ĐỘ CHÍNH XÁC':<13} | {'F1-MACRO':<10} | {'LOG-LOSS':<10}")
        print("=" * 68)

    models = get_default_models()
    results = []
    confusion_matrices = {}

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average="macro")
        loss = log_loss(y_test, y_proba)
        cm = confusion_matrix(y_test, y_pred)

        results.append({
            "Model": name,
            "Accuracy": round(float(acc), 4),
            "F1_Macro": round(float(f1_macro), 4),
            "Log_Loss": round(float(loss), 4),
        })
        confusion_matrices[name] = cm.tolist()

        if verbose:
            print(f"{name:<30} | {acc * 100:>10.2f}% | {f1_macro:>10.4f} | {loss:>10.4f}")

        # Sau khi chấm điểm khách quan trên tập Test 20%, fit lại trên toàn bộ 100% dữ liệu (3.530 trận)
        # để lưu model .joblib phục vụ dự đoán thực tế với đầy đủ tri thức mới nhất
        model.fit(X, y)

        clean_name = clean_model_filename(name)
        joblib.dump(model, os.path.join(MODELS_DIR, f"{clean_name}.joblib"))

        # Lưu ảnh Confusion Matrix
        plt.figure(figsize=(5.5, 4.5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
        )
        plt.title(f"Ma trận nhầm lẫn - {name}", fontsize=11, fontweight="bold")
        plt.ylabel("Thực tế")
        plt.xlabel("Dự đoán")
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, f"confusion_matrix_{clean_name}.png"), dpi=200)
        plt.close()

    if verbose:
        print("=" * 68 + "\n")

    results_df = pd.DataFrame(results)
    csv_path = os.path.join(RESULTS_DIR, "model_comparison.csv")
    results_df.to_csv(csv_path, index=False)

    with open(os.path.join(MODELS_DIR, "feature_columns.json"), "w", encoding="utf-8") as f:
        json.dump(feature_cols, f, indent=4, ensure_ascii=False)

    meta = {
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "total_samples": int(len(df_feat)),
        "production_fit_samples": int(len(X)),
        "split_date": split_date_str,
        "window": int(window),
        "n_features": int(len(feature_cols)),
        "confusion_matrices": confusion_matrices,
    }
    with open(os.path.join(RESULTS_DIR, "benchmark_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=4, ensure_ascii=False)

    # Lưu biểu đồ cột đôi so sánh 5 mô hình
    from visualization.charts import plot_ml_benchmark
    chart_path = os.path.join(RESULTS_DIR, "model_benchmark_barchart.png")
    plot_ml_benchmark(results_df, save_path=chart_path)

    if verbose:
        print(f"[THÀNH CÔNG] Đã refit toàn bộ 5 mô hình trên 100% dữ liệu ({len(X)} trận) và lưu vào '{MODELS_DIR}'")
        print(f"[THÀNH CÔNG] Đã lưu bảng so sánh tại: '{csv_path}'")
        print(f"[THÀNH CÔNG] Đã lưu biểu đồ benchmark tại: '{chart_path}'")

    return results_df, meta


if __name__ == "__main__":
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass
    train_and_compare_models(verbose=True)
