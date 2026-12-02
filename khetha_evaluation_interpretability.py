# khetha_evaluation_interpretability.py
"""
Khetha Mutual - Evaluation, Interpretability & Drift
Milestone 4

Depends on:
  - Milestone 1: khetha_data_pipeline.py        (KhethaDataPipeline)
  - Milestone 2: khetha_baseline_models.py      (KhethaBaselineEngine)
  - Milestone 3: khetha_ensemble_optimizer.py   (KhethaEnsembleOptimizer)
Run from repository root so all CSVs are discoverable.
"""

import os
import json
import warnings
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
    classification_report as sk_classification_report,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    f1_score,
    recall_score,
    accuracy_score,
    r2_score,
    mean_absolute_error,
)
from sklearn.model_selection import TimeSeriesSplit, train_test_split

import shap
shap.initjs()  # safe in headless; force_plot HTML only built when requested

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ----------------------------------------------------------------------
# Import Milestones 1-3 (graceful fallback for standalone use)
# ----------------------------------------------------------------------
try:
    from khetha_data_pipeline import KhethaDataPipeline
    _HAS_M1 = True
except Exception as exc:  # pragma: no cover
    _HAS_M1 = False
    KhethaDataPipeline = None
    print(f"[warn] KhethaDataPipeline unavailable: {exc}")

try:
    from khetha_baseline_models import KhethaBaselineEngine
    _HAS_M2 = True
except Exception as exc:  # pragma: no cover
    _HAS_M2 = False
    KhethaBaselineEngine = None
    print(f"[warn] KhethaBaselineEngine unavailable: {exc}")

try:
    from khetha_ensemble_optimizer import KhethaEnsembleOptimizer
    _HAS_M3 = True
except Exception as exc:  # pragma: no cover
    _HAS_M3 = False
    KhethaEnsembleOptimizer = None
    print(f"[warn] KhethaEnsembleOptimizer unavailable: {exc}")


# ======================================================================
class KhethaEvaluator:
    """Handles advanced model evaluation, explainability, and temporal
    stability checks for Khetha Mutual's fraud-detection pipeline."""

    # Business cost assumptions (ZAR) — audit-friendly, documented defaults
    FP_COST_ZAR = 1_500.0     # cost of investigating a false positive
    FN_COST_ZAR = 25_000.0    # average loss when a fraudulent claim is paid

    # PSI industry thresholds
    PSI_STABLE = 0.10
    PSI_MONITOR = 0.25

    def __init__(self, model, X_train, y_train, X_test, y_test,
                 task_type="classification", random_state=42):
        self.model = model
        self.X_train = self._to_numeric(X_train)
        self.X_test = self._to_numeric(X_test)
        self.y_train = y_train
        self.y_test = y_test
        self.task_type = task_type
        self.random_state = random_state

        # Cache probabilities if available
        if hasattr(model, "predict_proba"):
            self.y_proba = model.predict_proba(self.X_test)[:, 1]
        else:
            self.y_proba = None

        # Bookkeeping
        self.classification_report_ = None
        self.advanced_models_ = {}
        self.shap_report_ = None
        self.temporal_report_ = None
        self.psi_report_ = None
        self.retraining_triggers_ = None

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _to_numeric(X):
        if X is None:
            raise ValueError("X is None")
        Xn = X.copy()
        for col in Xn.columns:
            if not pd.api.types.is_numeric_dtype(Xn[col]):
                Xn[col] = pd.factorize(Xn[col].astype(str))[0]
        return Xn.fillna(0)

    # ------------------------------------------------------------------
    # 1. ADVANCED MODELS (SVM / KNN + PCA)
    # ------------------------------------------------------------------
    def run_advanced_models(self, model_type, pca_components=15):
        """
        Trains SVM (SVC/SVR) or KNN variants.

        - SVC uses kernel='rbf' (default) or 'poly' via `kernel` kwarg
        - SVR uses epsilon-tube tolerance
        - KNN uses algorithm='ball_tree', metric='manhattan'
        - KNN is preceded by PCA(n_components=15) for computational efficiency
        """
        model_type = model_type.lower()

        # ---------- SVM ----------
        if model_type in ("svc", "svm", "svc_rbf", "svc_poly"):
            kernel = "poly" if model_type == "svc_poly" else "rbf"
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", SVC(
                    kernel=kernel,
                    C=1.0,
                    gamma="scale",
                    probability=True,
                    class_weight="balanced",
                    random_state=self.random_state,
                )),
            ])
            pipe.fit(self.X_train, self.y_train)
            self.advanced_models_["SVC"] = {
                "model": pipe,
                "kernel": kernel,
                "C": 1.0,
                "gamma": "scale",
            }
            print(f"[run_advanced_models] SVC kernel={kernel} C=1.0 gamma='scale'")
            return pipe

        if model_type in ("svr", "svm_regression"):
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("reg", SVR(
                    kernel="rbf",
                    C=1.0,
                    epsilon=0.1,        # epsilon-tube tolerance
                    gamma="scale",
                )),
            ])
            pipe.fit(self.X_train, self.y_train)
            self.advanced_models_["SVR"] = {
                "model": pipe, "kernel": "rbf", "epsilon": 0.1,
            }
            print("[run_advanced_models] SVR kernel='rbf' epsilon=0.1")
            return pipe

        # ---------- KNN (with PCA) ----------
        if model_type in ("knn", "knn_classifier", "knn_regressor"):
            n_comp = min(pca_components, self.X_train.shape[1])
            steps = [
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=n_comp, random_state=self.random_state)),
            ]
            if model_type == "knn_regressor":
                steps.append(("knn", KNeighborsRegressor(
                    n_neighbors=7, algorithm="ball_tree",
                    metric="manhattan", n_jobs=-1,
                )))
            else:
                steps.append(("knn", KNeighborsClassifier(
                    n_neighbors=7, algorithm="ball_tree",
                    metric="manhattan", n_jobs=-1,
                )))
            pipe = Pipeline(steps)
            pipe.fit(self.X_train, self.y_train)
            self.advanced_models_["KNN"] = {
                "model": pipe,
                "algorithm": "ball_tree",
                "metric": "manhattan",
                "pca_components": n_comp,
            }
            print(f"[run_advanced_models] KNN ball_tree/manhattan | PCA n={n_comp}")
            return pipe

        raise ValueError(
            f"Unknown model_type {model_type!r}. Use 'svc', 'svc_poly', "
            "'svr', 'knn', or 'knn_regressor'."
        )

    # ------------------------------------------------------------------
    # 2. CLASSIFICATION REPORT WITH BUSINESS COSTS
    # ------------------------------------------------------------------
    def generate_classification_report(self):
        """
        Returns dict with confusion matrix, precision/recall/F1, ROC-AUC,
        PR-AUC, ROC/PR curve arrays, and FP/FN business costs in ZAR.
        """
        if self.task_type != "classification":
            raise ValueError("generate_classification_report requires classification")

        y_true = np.asarray(self.y_test)
        y_pred = self.model.predict(self.X_test)
        y_proba = (
            self.y_proba if self.y_proba is not None
            else self.model.predict_proba(self.X_test)[:, 1]
        )

        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = self._unpack_confusion(cm)

        prec, rec, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="binary", zero_division=0
        )
        # Weighted macro for multi-class safety
        prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
            y_true, y_pred, average="weighted", zero_division=0
        )

        try:
            roc_auc = float(roc_auc_score(y_true, y_proba))
        except Exception:
            roc_auc = float("nan")

        try:
            pr_auc = float(average_precision_score(y_true, y_proba))
        except Exception:
            pr_auc = float("nan")

        # ROC/PR curves (arrays downsized for JSON dump)
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        p_prec, p_rec, _ = precision_recall_curve(y_true, y_proba)

        fp_cost = fp * self.FP_COST_ZAR
        fn_cost = fn * self.FN_COST_ZAR
        total_cost = fp_cost + fn_cost
        # Business baseline: predict-all-negative cost = FN * n_positives
        baseline_cost = int(np.sum(y_true == 1)) * self.FN_COST_ZAR
        cost_saving = baseline_cost - total_cost

        report = {
            "confusion_matrix": {
                "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
                "raw": cm.tolist(),
            },
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "precision_weighted": round(float(prec_w), 4),
            "recall_weighted": round(float(rec_w), 4),
            "f1_weighted": round(float(f1_w), 4),
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
            "curves": {
                "roc_fpr": np.round(fpr, 4).tolist(),
                "roc_tpr": np.round(tpr, 4).tolist(),
                "pr_precision": np.round(p_prec, 4).tolist(),
                "pr_recall": np.round(p_rec, 4).tolist(),
            },
            "business_costs_zar": {
                "fp_cost_per_claim": self.FP_COST_ZAR,
                "fn_cost_per_claim": self.FN_COST_ZAR,
                "total_fp_cost": round(fp_cost, 2),
                "total_fn_cost": round(fn_cost, 2),
                "total_expected_cost": round(total_cost, 2),
                "baseline_predict_all_negative_cost": round(baseline_cost, 2),
                "cost_saving_vs_baseline": round(cost_saving, 2),
            },
        }

        self.classification_report_ = report
        print(
            f"[generate_classification_report] "
            f"F1={report['f1']:.4f} ROC-AUC={report['roc_auc']:.4f} "
            f"PR-AUC={report['pr_auc']:.4f} "
            f"total_cost=ZAR {report['business_costs_zar']['total_expected_cost']:,.2f} "
            f"saving=ZAR {report['business_costs_zar']['cost_saving_vs_baseline']:,.2f}"
        )
        return report

    @staticmethod
    def _unpack_confusion(cm):
        """Returns (tn, fp, fn, tp) even for single-class edge cases."""
        if cm.shape == (2, 2):
            return cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
        # Degenerate: one class only present
        if cm.shape == (1, 1):
            if np.any(cm):
                return 0, 0, 0, int(cm[0, 0])
            return 0, 0, 0, 0
        raise ValueError(f"Unexpected confusion matrix shape {cm.shape}")

    # ------------------------------------------------------------------
    # 3. SHAP EXPLANATIONS
    # ------------------------------------------------------------------
    def apply_shap_explanations(self, n_samples=50, n_force_plots=3, out_dir="outputs"):
        """
        Generates global SHAP summary + local force plots for top n claims.
        Persists PNG artefacts; returns plot data in a dict.
        """
        os.makedirs(out_dir, exist_ok=True)

        # Unwrap Pipeline if necessary
        estimator = self.model
        scaler = None
        pca = None
        if hasattr(estimator, "named_steps"):
            steps = estimator.named_steps
            if "clf" in steps:
                estimator = steps["clf"]
            elif "knn" in steps:
                # KNN itself isn't SHAP-friendly via TreeExplainer — fall back
                estimator = steps["knn"]
            if "scaler" in steps:
                scaler = steps["scaler"]
            if "pca" in steps:
                pca = steps["pca"]

        # Sample a validation subset
        rng = np.random.default_rng(self.random_state)
        n = min(n_samples, len(self.X_test))
        idx = rng.choice(len(self.X_test), size=n, replace=False)
        X_sub_raw = self.X_test.iloc[idx].copy()

        # Apply preprocessing for tree-based interpretation
        X_sub = X_sub_raw
        if scaler is not None:
            X_sub = pd.DataFrame(
                scaler.transform(X_sub), columns=X_sub.columns, index=X_sub.index
            )
        if pca is not None:
            X_sub = pd.DataFrame(
                pca.transform(X_sub),
                columns=[f"PC{i+1}" for i in range(pca.n_components_)],
                index=X_sub.index,
            )

        # Choose explainer
        explainer_kind = None
        try:
            if type(estimator).__name__ in (
                "RandomForestClassifier", "GradientBoostingClassifier",
                "AdaBoostClassifier", "DecisionTreeClassifier",
                "RandomForestRegressor", "DecisionTreeRegressor",
            ):
                explainer = shap.TreeExplainer(estimator)
                explainer_kind = "TreeExplainer"
                shap_values = explainer.shap_values(X_sub)
            else:
                # KernelExplainer for non-tree estimators
                background = shap.sample(X_sub, min(50, len(X_sub)),
                                         random_state=self.random_state)
                explainer = shap.KernelExplainer(
                    estimator.predict_proba if hasattr(estimator, "predict_proba")
                    else estimator.predict,
                    background,
                )
                explainer_kind = "KernelExplainer"
                shap_values = explainer.shap_values(X_sub, nsamples=100)
        except Exception as exc:
            print(f"[apply_shap_explanations] fallback to KernelExplainer: {exc}")
            background = shap.sample(X_sub, min(50, len(X_sub)),
                                     random_state=self.random_state)
            explainer = shap.KernelExplainer(
                estimator.predict_proba if hasattr(estimator, "predict_proba")
                else estimator.predict,
                background,
            )
            explainer_kind = "KernelExplainer (fallback)"
            shap_values = explainer.shap_values(X_sub, nsamples=100)

        # For classifiers, shap_values is list [class0, class1]; pick class1
        if isinstance(shap_values, list):
            sv_positive = np.asarray(shap_values[-1])
        else:
            sv_positive = np.asarray(shap_values)

        # ---------- Global summary ----------
        summary_path = os.path.join(out_dir, "shap_global_summary.png")
        try:
            fig = plt.figure(figsize=(12, 6))
            shap.summary_plot(
                sv_positive, X_sub,
                feature_names=list(X_sub.columns),
                show=False, plot_type="bar",
            )
            fig.tight_layout()
            fig.savefig(summary_path, dpi=120, bbox_inches="tight")
            plt.close(fig)
            print(f"[apply_shap_explanations] saved {summary_path}")
        except Exception as exc:
            print(f"[apply_shap_explanations] summary plot failed: {exc}")

        # ---------- Local force plots (n_force_plots claims) ----------
        force_paths = []
        force_data = []
        n_force = min(n_force_plots, len(X_sub))
        for i in range(n_force):
            try:
                force_fig = plt.figure(figsize=(14, 3))
                shap.waterfall_plot(
                    shap.Explanation(
                        values=sv_positive[i],
                        base_values=(
                            explainer.expected_value[-1]
                            if isinstance(explainer.expected_value, (list, np.ndarray))
                            else explainer.expected_value
                        ),
                        data=X_sub.iloc[i].values,
                        feature_names=list(X_sub.columns),
                    ),
                    max_display=10,
                    show=False,
                )
                force_path = os.path.join(out_dir, f"shap_force_claim_{i+1}.png")
                force_fig.tight_layout()
                force_fig.savefig(force_path, dpi=120, bbox_inches="tight")
                plt.close(force_fig)
                force_paths.append(force_path)

                # Feature-level attribution data for this claim
                contribs = dict(zip(X_sub.columns, sv_positive[i].round(4).tolist()))
                top5 = sorted(contribs.items(),
                              key=lambda kv: abs(kv[1]), reverse=True)[:5]
                force_data.append({
                    "claim_index": int(i),
                    "top_contributions": [
                        {"feature": k, "shap": float(v)} for k, v in top5
                    ],
                    "plot_path": force_path,
                })
            except Exception as exc:
                print(f"[apply_shap_explanations] force plot {i+1} failed: {exc}")

        # Global feature importance ranking (mean |SHAP|)
        mean_abs = np.mean(np.abs(sv_positive), axis=0)
        ranking = sorted(
            zip(X_sub.columns, mean_abs), key=lambda kv: kv[1], reverse=True
        )
        global_importance = [
            {"feature": k, "mean_abs_shap": round(float(v), 4)} for k, v in ranking
        ]

        report = {
            "explainer": explainer_kind,
            "n_samples": int(n),
            "summary_plot_path": summary_path,
            "global_importance": global_importance[:10],
            "local_force_plots": force_data,
            "force_plot_paths": force_paths,
        }
        self.shap_report_ = report
        print(
            f"[apply_shap_explanations] explainer={explainer_kind} | "
            f"n={n} | top_feature={global_importance[0]['feature']} | "
            f"force_plots={len(force_paths)}"
        )
        return report

    # ------------------------------------------------------------------
    # 4. TEMPORAL VALIDATION (TimeSeriesSplit)
    # ------------------------------------------------------------------
    def temporal_validation(self, X_historical, y_historical, current_date_col,
                             n_splits=4, latest_drop_threshold=0.10):
        """
        Uses TimeSeriesSplit(n_splits=4) on chronologically-sorted data.
        Computes rolling F1 and recall per fold. Flags if the latest
        quarter drops >10% vs prior average.
        """
        Xh = self._to_numeric(X_historical).copy()
        yh = pd.Series(y_historical).reset_index(drop=True)
        Xh = Xh.reset_index(drop=True)

        if current_date_col not in Xh.columns and current_date_col in X_historical.columns:
            Xh[current_date_col] = pd.to_datetime(
                X_historical[current_date_col].values
            )

        # Sort chronologically
        if current_date_col in Xh.columns:
            order = np.argsort(pd.to_datetime(Xh[current_date_col]).values)
            Xh = Xh.iloc[order].reset_index(drop=True)
            yh = yh.iloc[order].reset_index(drop=True)

        # Drop date column from features used for fitting
        feature_cols = [c for c in Xh.columns if c != current_date_col]
        Xf = Xh[feature_cols]

        # Build model — clone shape via best we have; KNN is not refittable easily
        # Use RandomForest on same schema
        from sklearn.ensemble import RandomForestClassifier
        cv_model_factory = lambda: RandomForestClassifier(
            n_estimators=100, max_depth=6, n_jobs=-1,
            random_state=self.random_state,
        )

        tscv = TimeSeriesSplit(n_splits=n_splits)
        fold_metrics = []
        quarters = []

        for fold, (tr_idx, te_idx) in enumerate(tscv.split(Xf)):
            X_tr, X_te = Xf.iloc[tr_idx], Xf.iloc[te_idx]
            y_tr, y_te = yh.iloc[tr_idx], yh.iloc[te_idx]

            if y_tr.nunique() < 2:
                print(f"[temporal_validation] fold {fold+1}: single-class "
                      f"train set — skipping")
                continue

            m = cv_model_factory()
            m.fit(X_tr, y_tr)
            y_pred = m.predict(X_te)

            f1 = float(f1_score(y_te, y_pred, average="weighted", zero_division=0))
            rec = float(recall_score(y_te, y_pred, average="weighted", zero_division=0))
            acc = float(accuracy_score(y_te, y_pred))

            q_label = "unknown"
            if current_date_col in Xh.columns:
                try:
                    dates = pd.to_datetime(X_te[current_date_col])
                    q_label = f"{dates.min().year}Q{pd.Timestamp(dates.min()).quarter}"
                except Exception:
                    pass

            fold_metrics.append({
                "fold": fold + 1,
                "quarter": q_label,
                "n_train": int(len(tr_idx)),
                "n_test": int(len(te_idx)),
                "f1": round(f1, 4),
                "recall": round(rec, 4),
                "accuracy": round(acc, 4),
            })
            quarters.append(q_label)

        if len(fold_metrics) < 2:
            print("[temporal_validation] Not enough folds to compute drift")
            self.temporal_report_ = {"folds": fold_metrics, "flagged": False}
            return self.temporal_report_

        f1_series = np.array([m["f1"] for m in fold_metrics], dtype=float)
        rec_series = np.array([m["recall"] for m in fold_metrics], dtype=float)

        # Rolling comparison: latest fold vs mean of previous folds
        latest_f1 = float(f1_series[-1])
        prior_mean_f1 = float(f1_series[:-1].mean())
        latest_rec = float(rec_series[-1])
        prior_mean_rec = float(rec_series[:-1].mean())

        f1_drop = (prior_mean_f1 - latest_f1) / max(prior_mean_f1, 1e-9)
        rec_drop = (prior_mean_rec - latest_rec) / max(prior_mean_rec, 1e-9)
        flagged = (f1_drop > latest_drop_threshold) or (rec_drop > latest_drop_threshold)

        report = {
            "folds": fold_metrics,
            "rolling_f1": np.round(f1_series, 4).tolist(),
            "rolling_recall": np.round(rec_series, 4).tolist(),
            "latest_f1": round(latest_f1, 4),
            "prior_mean_f1": round(prior_mean_f1, 4),
            "f1_relative_drop": round(float(f1_drop), 4),
            "latest_recall": round(latest_rec, 4),
            "prior_mean_recall": round(prior_mean_rec, 4),
            "recall_relative_drop": round(float(rec_drop), 4),
            "drop_threshold": latest_drop_threshold,
            "flagged": bool(flagged),
            "cv_type": "TimeSeriesSplit",
            "n_splits": n_splits,
        }
        self.temporal_report_ = report

        marker = "⚠️" if flagged else "✅"
        print(
            f"[temporal_validation] {marker} rolling_F1={report['rolling_f1']} | "
            f"latest={latest_f1:.4f} vs prior_mean={prior_mean_f1:.4f} | "
            f"drop={f1_drop:.2%} | flagged={flagged}"
        )
        return report

    # ------------------------------------------------------------------
    # 5. PSI DRIFT DETECTION
    # ------------------------------------------------------------------
    def calculate_psi_drift(self, feature_name, expected_dist, actual_dist,
                             n_bins=10):
        """
        Computes PSI = Σ (act% - exp%) * ln(act% / exp%)
        Returns drift_level in {'stable', 'monitor', 'retrain'}.

        Both inputs may be:
          - raw pd.Series of feature values (preferred, gets binned), OR
          - pre-binned proportion arrays of equal length.
        """
        # Coerce to arrays
        exp_arr = np.asarray(expected_dist, dtype=float)
        act_arr = np.asarray(actual_dist, dtype=float)

        binning_method = "precomputed"
        # If both are raw series → derive bins from expected distribution
        if (isinstance(expected_dist, pd.Series)
                and isinstance(actual_dist, pd.Series)
                and exp_arr.ndim == 1 and act_arr.ndim == 1
                and len(exp_arr) > n_bins and len(act_arr) > n_bins):
            binning_method = "quantile"
            try:
                bin_edges = np.quantile(
                    exp_arr, np.linspace(0, 1, n_bins + 1)
                )
                bin_edges = np.unique(bin_edges)
                if len(bin_edges) < 2:
                    raise ValueError("degenerate bins")
            except Exception:
                bin_edges = np.linspace(
                    np.nanmin(exp_arr), np.nanmax(exp_arr), n_bins + 1
                )
            exp_counts, _ = np.histogram(exp_arr, bins=bin_edges)
            act_counts, _ = np.histogram(act_arr, bins=bin_edges)
        else:
            # Pre-binned: normalize to percentages
            exp_counts = exp_arr
            act_counts = act_arr
            if len(exp_counts) != len(act_counts):
                raise ValueError(
                    "Pre-binned expected/actual arrays must have equal length"
                )

        # Convert to percentages with epsilon smoothing
        eps = 1e-6
        exp_pct = np.maximum(exp_counts / max(exp_counts.sum(), eps), eps)
        act_pct = np.maximum(act_counts / max(act_counts.sum(), eps), eps)

        # PSI contribution per bin
        contributions = (act_pct - exp_pct) * np.log(act_pct / exp_pct)
        psi = float(np.sum(contributions))

        if psi < self.PSI_STABLE:
            drift_level = "stable"
        elif psi < self.PSI_MONITOR:
            drift_level = "monitor"
        else:
            drift_level = "retrain"

        report = {
            "feature": feature_name,
            "psi": round(psi, 4),
            "drift_level": drift_level,
            "thresholds": {
                "stable": f"< {self.PSI_STABLE}",
                "monitor": f"< {self.PSI_MONITOR}",
                "retrain": f">= {self.PSI_MONITOR}",
            },
            "n_bins": int(len(exp_pct)),
            "binning_method": binning_method,
            "expected_pct": np.round(exp_pct, 4).tolist(),
            "actual_pct": np.round(act_pct, 4).tolist(),
            "bin_contributions": np.round(contributions, 4).tolist(),
        }
        # Store per-feature
        if self.psi_report_ is None:
            self.psi_report_ = {}
        self.psi_report_[feature_name] = report

        print(
            f"[calculate_psi_drift] {feature_name}: PSI={psi:.4f} "
            f"-> {drift_level}"
        )
        return report

    # ------------------------------------------------------------------
    # 6. AUTOMATED RETRAINING TRIGGERS
    # ------------------------------------------------------------------
    def define_retraining_triggers(self, psi_thresholds=None, f1_drop_threshold=0.10):
        """
        Aggregates PSI report and temporal report to decide whether the
        production model needs retraining.

        Triggers:
          * any feature PSI >= PSI_MONITOR (0.25)
          * temporal rolling F1 drop > 10%
          * (optional) latest absolute F1 < psi_thresholds['f1_floor']
        """
        if psi_thresholds is None:
            psi_thresholds = {
                "psi_retrain": self.PSI_MONITOR,
                "psi_monitor": self.PSI_STABLE,
                "f1_floor": 0.65,
            }

        triggers = []
        detail = {}

        # PSI-based
        if self.psi_report_:
            for feat, r in self.psi_report_.items():
                if r["drift_level"] == "retrain":
                    triggers.append(f"PSI_RETRAIN:{feat}={r['psi']:.4f}")
                elif r["drift_level"] == "monitor":
                    triggers.append(f"PSI_MONITOR:{feat}={r['psi']:.4f}")

        # Temporal F1 drop
        if self.temporal_report_ and self.temporal_report_.get("flagged"):
            triggers.append(
                f"TEMPORAL_F1_DROP:{self.temporal_report_['f1_relative_drop']:.2%}"
            )

        # Absolute floor
        if self.classification_report_:
            latest_f1 = self.classification_report_["f1"]
            if latest_f1 < psi_thresholds["f1_floor"]:
                triggers.append(f"F1_FLOOR_BREACHED:{latest_f1:.4f}")

        retrain_required = any(
            t.startswith(("PSI_RETRAIN", "TEMPORAL_F1_DROP", "F1_FLOOR_BREACHED"))
            for t in triggers
        )

        report = {
            "retrain_required": bool(retrain_required),
            "triggers_fired": triggers,
            "n_triggers": len(triggers),
            "thresholds": psi_thresholds,
            "f1_drop_threshold": f1_drop_threshold,
        }
        self.retraining_triggers_ = report

        marker = "🚨" if retrain_required else "✅"
        print(
            f"[define_retraining_triggers] {marker} "
            f"retrain_required={retrain_required} | triggers={triggers}"
        )
        return report

    # ------------------------------------------------------------------
    # 7. PERSIST REPORT
    # ------------------------------------------------------------------
    def dump_reports(self, out_dir="outputs"):
        os.makedirs(out_dir, exist_ok=True)
        payload = {
            "task_type": self.task_type,
            "classification_report": self.classification_report_,
            "shap_report": self.shap_report_,
            "temporal_report": self.temporal_report_,
            "psi_report": self.psi_report_,
            "retraining_triggers": self.retraining_triggers_,
        }
        path = os.path.join(out_dir, "evaluation_reports.json")
        with open(path, "w") as f:
            json.dump(payload, f, indent=2, default=str)
        print(f"[dump_reports] wrote {path}")
        return path


# ======================================================================
# ENTRYPOINT
# ======================================================================
def _load_if_present(name):
    try:
        return pd.read_csv(name)
    except FileNotFoundError:
        return None


def _build_frame():
    claims = _load_if_present("claims_data.csv")
    if claims is None:
        rng = np.random.default_rng(0)
        n = 400
        claims = pd.DataFrame({
            "claim_id": [f"SA-{i}" for i in range(n)],
            "claim_date": pd.date_range("2023-01-01", periods=n, freq="D")
                            .astype(str).tolist(),
            "province": rng.choice(
                ["Gauteng", "Western Cape", "KwaZulu-Natal",
                 "Eastern Cape", "Limpopo"], n),
            "claim_type": rng.choice(
                ["collision", "theft", "windscreen", "weather", "fire"], n),
            "claim_amount": rng.lognormal(9.5, 1.2, n).round(2),
            "submission_channel": rng.choice(
                ["web_portal", "branch", "mobile_app", "USSD", "call_centre"], n),
            "vehicle_age_years": rng.integers(0, 15, n),
            "policyholder_tenure_months": rng.integers(1, 121, n),
            "prior_claims_count": rng.integers(0, 4, n),
            "tracking_device_installed": rng.choice([True, False], n),
            "fraud_label": rng.choice([0, 1], n, p=[0.85, 0.15]),
            "claim_settlement_date": ["2024-01-01"] * n,
            "investigation_outcome": ["cleared"] * n,
        })
    else:
        for aux in ("policyholders.csv", "vehicles.csv",
                    "fraud_labels.csv", "geographic_risks.csv"):
            extra = _load_if_present(aux)
            if extra is not None and "claim_id" in extra.columns:
                claims = claims.merge(extra, on="claim_id", how="left",
                                      suffixes=("", f"_{aux.split('.')[0]}"))
    return claims


def _prepare_via_milestone1(df, target_col):
    if _HAS_M1:
        key_feats = [c for c in [
            "province", "claim_type", "submission_channel",
            "vehicle_age_years", "policyholder_tenure_months",
            "prior_claims_count", "tracking_device_installed",
        ] if c in df.columns]
        pipe = KhethaDataPipeline(df)
        Xtr, Xte, ytr, yte = pipe.run(target_col, key_feats)
        return Xtr, Xte, ytr, yte, pipe.task_type

    drop = ["claim_id", "claim_settlement_date", "investigation_outcome",
            "fraud_label", target_col, "claim_date"]
    X = df.drop(columns=[c for c in drop if c in df.columns], errors="ignore")
    y = df[target_col]
    strat = y if y.nunique() <= 20 else None
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=strat
    )
    return Xtr, Xte, ytr, yte, (
        "classification" if y.nunique() <= 20 else "regression"
    )


def _ensure_min_class_counts(y, min_each=15):
    s = pd.Series(y).reset_index(drop=True)
    counts = s.value_counts()
    if (counts < min_each).any():
        idx = []
        for cls, n in counts.items():
            need = min_each - int(n)
            if need > 0:
                idx.extend(s[s == cls].sample(need, replace=True,
                                              random_state=0).index.tolist())
        if idx:
            s = pd.concat([s, s.loc[idx]], ignore_index=True)
    return s


def _train_milestone3_model(Xtr, ytr, Xte, yte):
    """Train RF via M3 optimizer; fall back to direct RF."""
    if _HAS_M3:
        try:
            eng = KhethaEnsembleOptimizer(Xtr, ytr, Xte, yte,
                                          task_type="classification")
            rf = eng.build_ensembles("random_forest")
            return rf, eng
        except Exception as exc:
            print(f"[main] M3 optimizer failed ({exc}); using fallback RF")
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_estimators=150, max_depth=8,
                                n_jobs=-1, random_state=42).fit(Xtr, ytr)
    return rf, None


def main():
    print("=" * 70)
    print("Khetha Mutual — Milestone 4: Evaluation Self-Test")
    print("=" * 70)

    df = _build_frame()
    print(f"[main] Modelling frame shape: {df.shape}")

    if "fraud_label" not in df.columns or df["fraud_label"].nunique() < 2:
        print("[main] fraud_label unavailable — aborting")
        return

    df_cls = df.copy()
    padded = _ensure_min_class_counts(df_cls["fraud_label"], min_each=20)
    if len(padded) > len(df_cls):
        extra = padded.iloc[len(df_cls):].copy()
        for c in extra.columns:
            if c not in df_cls.columns:
                extra[c] = 0
        df_cls = pd.concat([df_cls, extra[df_cls.columns]], ignore_index=True)

    Xtr, Xte, ytr, yte, task = _prepare_via_milestone1(df_cls, "fraud_label")
    assert task == "classification"

    # ---------- Train a Milestone-3 RF ----------
    print("\n--- Training Milestone-3 Random Forest ---")
    model, _ = _train_milestone3_model(Xtr, ytr, Xte, yte)

    ev = KhethaEvaluator(model, Xtr, ytr, Xte, yte, task_type="classification")

    # ---------- (1) Advanced models ----------
    print("\n--- Advanced Models (SVM / KNN) ---")
    svc = ev.run_advanced_models("svc")
    svc_poly = ev.run_advanced_models("svc_poly")
    knn = ev.run_advanced_models("knn")
    assert ev.advanced_models_["KNN"]["metric"] == "manhattan"
    assert ev.advanced_models_["KNN"]["algorithm"] == "ball_tree"
    assert "pca" in knn.named_steps

    # ---------- (2) Classification report ----------
    print("\n--- Classification Report ---")
    cr = ev.generate_classification_report()
    assert "confusion_matrix" in cr
    assert "roc_auc" in cr and "pr_auc" in cr
    assert "business_costs_zar" in cr
    assert cr["business_costs_zar"]["total_expected_cost"] >= 0

    # ---------- (3) SHAP ----------
    print("\n--- SHAP Explanations ---")
    shap_report = ev.apply_shap_explanations(n_samples=30, n_force_plots=3)
    assert shap_report["explainer"] in ("TreeExplainer", "KernelExplainer",
                                        "KernelExplainer (fallback)")
    assert len(shap_report["force_plot_paths"]) >= 1

    # ---------- (4) Temporal validation ----------
    print("\n--- Temporal Validation ---")
    # Need chronological data — construct a dated frame
    if "claim_date" in df.columns:
        temporal_df = df.dropna(subset=["fraud_label"]).reset_index(drop=True)
    else:
        temporal_df = df.copy()
        temporal_df["claim_date"] = pd.date_range(
            "2023-01-01", periods=len(temporal_df), freq="D"
        ).astype(str)
    # shuffle dates to break sort-induced single-class bias
    rng = np.random.default_rng(0)
    date_order = np.argsort(rng.random(len(temporal_df)))
    temporal_df = temporal_df.iloc[date_order].reset_index(drop=True)
    # drop leakage before passing in
    drop_cols = ["claim_id", "claim_settlement_date", "investigation_outcome",
                 "fraud_label", "claim_date"]
    Xh = temporal_df.drop(columns=[c for c in drop_cols if c in temporal_df.columns],
                           errors="ignore")
    Xh["claim_date"] = temporal_df["claim_date"]
    temporal = ev.temporal_validation(
        Xh, temporal_df["fraud_label"], current_date_col="claim_date",
        n_splits=4, latest_drop_threshold=0.10,
    )
    assert "rolling_f1" in temporal
    assert temporal["cv_type"] == "TimeSeriesSplit"

    # ---------- (5) PSI drift ----------
    print("\n--- PSI Drift Detection ---")
    # Use vehicle_age_years for drift comparison train vs test
    psi1 = ev.calculate_psi_drift(
        "vehicle_age_years",
        Xtr["vehicle_age_years"].values,
        Xte["vehicle_age_years"].values,
    )
    assert psi1["drift_level"] in ("stable", "monitor", "retrain")

    # Pretend feature shifted significantly
    shifted = Xte["vehicle_age_years"].copy() + 5
    psi2 = ev.calculate_psi_drift(
        "vehicle_age_years_shifted",
        Xtr["vehicle_age_years"].values,
        shifted.values,
    )
    assert psi2["psi"] >= psi1["psi"]

    # ---------- (6) Retraining triggers ----------
    print("\n--- Retraining Triggers ---")
    triggers = ev.define_retraining_triggers()
    assert "retrain_required" in triggers

    # ---------- (7) Persist reports ----------
    ev.dump_reports("outputs")

    print("\n" + "=" * 70)
    print("ALL MILESTONE 4 SELF-TESTS PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()