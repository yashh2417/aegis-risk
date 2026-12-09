import json
import pickle
from typing import Dict

import numpy as np
import pandas as pd
import xgboost as xgb

from aegis_risk.config import settings
from aegis_risk.schemas import ApplicantRequest, QuantitativeResult


class RiskScoringEngine:
    """Loads frozen NB 01 & NB 02 models and scores applicants."""

    def __init__(self) -> None:
        nb01_dir = settings.artifacts_dir / "nb01_scorecard"
        nb02_dir = settings.artifacts_dir / "nb02_tabular_ml"

        with open(nb01_dir / "scorecard_lr.pkl", "rb") as f:
            self.scorecard_lr = pickle.load(f)
        self.nb01_schema = json.loads((nb01_dir / "credit_schema.json").read_text())

        self.xgb_pd = xgb.XGBClassifier(enable_categorical=True)
        self.xgb_pd.load_model(nb02_dir / "xgb_pd_model.json")
        with open(nb02_dir / "iso_forest.pkl", "rb") as f:
            self.iso_forest = pickle.load(f)
        with open(nb02_dir / "shap_explainer_pd.pkl", "rb") as f:
            self.shap_explainer = pickle.load(f)
        self.nb02_schema = json.loads((nb02_dir / "nb02_schema.json").read_text())

        # Load processed dataset for ID lookups and full category dtypes
        hc_path = settings.processed_dir / "hc_features_train.parquet"
        self.hc_df = pd.read_parquet(hc_path) if hc_path.exists() else pd.DataFrame()
        self.cat_dtypes: Dict[str, pd.CategoricalDtype] = {}
        if not self.hc_df.empty:
            for col in self.hc_df.select_dtypes(include=["object"]).columns:
                self.cat_dtypes[col] = self.hc_df[col].astype("category").dtype

    def _get_row(self, req: ApplicantRequest) -> pd.DataFrame:
        if req.features is not None:
            row = pd.DataFrame([req.features])
            if "SK_ID_CURR" not in row.columns:
                row["SK_ID_CURR"] = req.sk_id_curr or 0
            return row

        if self.hc_df.empty:
            raise ValueError("Processed dataset not found; pass `features` in the request.")

        if req.sk_id_curr is None:
            return self.hc_df.sample(1, random_state=42)

        match = self.hc_df[self.hc_df["SK_ID_CURR"] == req.sk_id_curr]
        if match.empty:
            raise ValueError(f"Applicant SK_ID_CURR={req.sk_id_curr} not found.")
        return match.iloc[[0]]

    def score(self, req: ApplicantRequest) -> QuantitativeResult:
        row_df = self._get_row(req)
        feat_cols = self.nb01_schema["all_input_features"]
        X_in = row_df.reindex(columns=feat_cols).copy()

        # 1. Logistic Scorecard (300-850)
        credit_score = float(self.scorecard_lr.score(X_in)[0])
        lr_pd = float(self.scorecard_lr.predict_proba(X_in)[0, 1])

        # 2. XGBoost PD & Top 4 SHAP drivers
        for col, dtype in self.cat_dtypes.items():
            if col in X_in.columns:
                X_in[col] = X_in[col].astype(dtype)
        for col in X_in.select_dtypes(include=["object"]).columns:
            X_in[col] = X_in[col].astype("category")

        xgb_prob = float(self.xgb_pd.predict_proba(X_in)[0, 1])
        shap_vals = pd.Series(self.shap_explainer.shap_values(X_in)[0], index=feat_cols)
        top_drivers = shap_vals.reindex(shap_vals.abs().sort_values(ascending=False).index).head(4)

        # 3. Isolation Forest outlier check
        unsup_in = row_df.reindex(columns=self.nb02_schema["unsup_features"])
        is_outlier = bool(self.iso_forest.predict(unsup_in)[0] == -1)

        # 4. Expected Loss = PD * LGD * EAD
        pay_ratio = row_df.get("INSTALLMENT_MEAN_PAYMENT_RATIO", pd.Series([0.55])).fillna(0.55).iloc[0]
        lgd = float(np.clip(1.0 - float(pay_ratio), 0.25, 0.85))
        ead = float(row_df.get("AMT_CREDIT", pd.Series([0.0])).fillna(0.0).iloc[0])
        expected_loss = xgb_prob * lgd * ead

        # 5. Gray-zone routing rule
        needs_agents = (
            (0.05 <= xgb_prob <= 0.18)
            or is_outlier
            or (req.gnn_ring_prob > 0.70)
            or (req.vae_anomaly_score > 1.0)
        )

        return QuantitativeResult(
            sk_id_curr=int(row_df["SK_ID_CURR"].iloc[0]),
            credit_score=round(credit_score, 0),
            lr_pd=round(lr_pd, 4),
            xgb_pd=round(xgb_prob, 4),
            expected_loss_usd=round(expected_loss, 2),
            is_outlier=is_outlier,
            vae_anomaly_score=req.vae_anomaly_score,
            gnn_ring_prob=req.gnn_ring_prob,
            top_shap_drivers={k: round(float(v), 4) for k, v in top_drivers.items()},
            route_to_agents=needs_agents,
        )
