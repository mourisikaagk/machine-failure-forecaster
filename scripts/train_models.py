"""CLI script to train & evaluate failure classification and RUL regression models.

Usage (Windows PowerShell):
    python scripts/train_models.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.ml_pipeline import train_and_evaluate


def main():
    print("Training Failure Classification & RUL Regression models on NASA IMS features...")
    res = train_and_evaluate()
    print(f"\nBest Classifier: {res['classification']['best_model']}")
    print("Classification Models (LOEO 3-Fold CV / Held-out Test 2):")
    for m in res["classification"]["models"]:
        t = m["test"]
        cv = m["loeo_cv"]
        print(
            f"  {m['model']:20s} | Test2 F1={t['f1']:.3f} PR-AUC={t['pr_auc']} ROC-AUC={t['roc_auc']} "
            f"| LOEO F1={cv['f1']:.3f} PR-AUC={cv['pr_auc']} ROC-AUC={cv['roc_auc']} FA={cv['false_alarms']}"
        )

    print(f"\nBest RUL Regressor: {res['rul_regression']['best_model']}")
    print("RUL Regression Models (LOBO 4-Fold CV / Held-out T2_B1):")
    for m in res["rul_regression"]["models"]:
        t = m["test"]
        cv = m["lobo_cv"]
        print(
            f"  {m['model']:20s} | T2_B1 MAE={t['mae']:.2f}h RMSE={t['rmse']:.2f}h R2={t['r2']} "
            f"| LOBO MAE={cv['mae']:.2f}h RMSE={cv['rmse']:.2f}h R2={cv['r2']}"
        )
    print("\nSaved models and evaluation_results.json successfully.")


if __name__ == "__main__":
    main()
