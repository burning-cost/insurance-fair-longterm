"""In-processing: Adversarial debiasing for multi-state transition models.

Implements the encoder/regressor/adversary architecture from Section 6.3
of arXiv:2602.04791, adapted from Beutel et al. (2017).

Architecture:
- Encoder f(z) -> w: shared representation, age-free
- M transition regressors g_m(w, x) -> lambda_hat_m: one per transition
- Adversary h(w) -> s_hat: predicts sensitive attribute from representation

Training alternates:
  maximise h (adversary); minimise (f, g_1..g_M) net loss - alpha * adversary

This is the most flexible method but hardest to audit. Recommended for
research comparison, not primary compliance path.

Requires: torch (PyTorch). Install with:
    pip install insurance-fair-longterm[nn]
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def _check_torch() -> None:
    try:
        import torch  # noqa: F401
    except ImportError:
        raise ImportError(
            "PyTorch is required for AdversarialDebiaser. "
            "Install it with: pip install insurance-fair-longterm[nn] "
            "or: pip install torch"
        )


class AdversarialDebiaser:
    """In-processing fairness via adversarial debiasing.

    Trains an encoder-regressor-adversary network where the encoder is
    penalised for producing representations that predict the sensitive
    attribute. The regressors then produce transition rates that are
    approximately independent of S.

    Parameters
    ----------
    states:
        State space.
    transitions:
        Dict mapping label to (from_state, to_state).
    encoder_dims:
        Hidden layer sizes for the encoder MLP. Default [64, 32].
    regressor_dims:
        Hidden layer sizes for the per-transition regressors. Default [16].
    adversary_dims:
        Hidden layer sizes for the adversary. Default [16].
    alpha:
        Fairness penalty coefficient. Higher = stronger fairness constraint,
        lower accuracy. Default 1.0.
    lr:
        Learning rate. Default 1e-3.
    epochs:
        Number of training epochs. Default 100.
    batch_size:
        Batch size. Default 256.
    covariate_cols:
        Covariate column names.
    age_col:
        Age column name.
    exposure_col:
        Exposure column name.
    sensitive_col:
        Sensitive attribute column name.
    """

    def __init__(
        self,
        states: list[str],
        transitions: dict[str, tuple[str, str]],
        encoder_dims: Optional[list[int]] = None,
        regressor_dims: Optional[list[int]] = None,
        adversary_dims: Optional[list[int]] = None,
        alpha: float = 1.0,
        lr: float = 1e-3,
        epochs: int = 100,
        batch_size: int = 256,
        covariate_cols: Optional[list[str]] = None,
        age_col: str = "age",
        exposure_col: str = "exposure",
        sensitive_col: str = "sensitive",
    ) -> None:
        _check_torch()

        self.states = states
        self.transitions = transitions
        self.encoder_dims = encoder_dims or [64, 32]
        self.regressor_dims = regressor_dims or [16]
        self.adversary_dims = adversary_dims or [16]
        self.alpha = alpha
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.covariate_cols = covariate_cols or []
        self.age_col = age_col
        self.exposure_col = exposure_col
        self.sensitive_col = sensitive_col

        self._encoder = None
        self._regressors: dict = {}
        self._adversary = None
        self._fitted = False
        self._state_idx = {s: i for i, s in enumerate(states)}
        self._transition_labels = list(transitions.keys())

    def _build_network(self, in_dim: int, hidden_dims: list[int], out_dim: int):
        """Build a simple MLP."""
        import torch.nn as nn
        layers = []
        prev = in_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(prev, h), nn.ReLU()])
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        return nn.Sequential(*layers)

    def fit(self, df: pd.DataFrame) -> "AdversarialDebiaser":
        """Train the adversarial network on the Poisson GLM dataset.

        Parameters
        ----------
        df:
            Poisson GLM dataset with event, exposure, age, covariate, and
            sensitive columns.

        Returns
        -------
        self
        """
        import torch
        import torch.nn as nn
        from sklearn.preprocessing import LabelEncoder, StandardScaler

        # Encode sensitive attribute
        le = LabelEncoder()
        s_encoded = le.fit_transform(df[self.sensitive_col].values)
        n_classes = len(le.classes_)
        self._label_encoder = le
        self._n_classes = n_classes

        # Standardise continuous features
        feature_cols = self.covariate_cols.copy()
        # Get dummies for categorical covariates
        X_raw = pd.get_dummies(df[feature_cols], drop_first=False).values.astype(float)
        age_vals = df[self.age_col].values.astype(float).reshape(-1, 1)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_raw)
        self._scaler = scaler
        self._feature_cols_dummies = pd.get_dummies(df[feature_cols], drop_first=False).columns.tolist()

        age_scaled = (age_vals - age_vals.mean()) / (age_vals.std() + 1e-8)

        # Encoder input: covariates (without age — age enters regressors directly)
        in_dim = X_scaled.shape[1]
        repr_dim = self.encoder_dims[-1]

        self._encoder = self._build_network(in_dim, self.encoder_dims[:-1] or [32], repr_dim)

        # One regressor per transition: input = repr + age
        for label in self._transition_labels:
            self._regressors[label] = self._build_network(
                repr_dim + 1, self.regressor_dims, 1
            )

        # Adversary: input = repr, output = n_classes
        self._adversary = self._build_network(repr_dim, self.adversary_dims, n_classes)

        # Optimisers
        enc_reg_params = list(self._encoder.parameters())
        for reg in self._regressors.values():
            enc_reg_params.extend(reg.parameters())

        opt_model = torch.optim.Adam(enc_reg_params, lr=self.lr)
        opt_adv = torch.optim.Adam(self._adversary.parameters(), lr=self.lr)

        # Build per-transition datasets
        trans_data: dict[str, dict] = {}
        for label in self._transition_labels:
            mask = df["transition"] == label
            df_t = df[mask]
            idx_t = df_t.index
            trans_data[label] = {
                "X": torch.tensor(X_scaled[mask.values], dtype=torch.float32),
                "age": torch.tensor(age_scaled[mask.values], dtype=torch.float32),
                "event": torch.tensor(df_t["event"].values, dtype=torch.float32),
                "exposure": torch.tensor(df_t[self.exposure_col].values, dtype=torch.float32),
                "s": torch.tensor(s_encoded[mask.values], dtype=torch.long),
            }

        poisson_loss_fn = nn.PoissonNLLLoss(log_input=True, reduction="mean")
        adv_loss_fn = nn.CrossEntropyLoss()

        for epoch in range(self.epochs):
            # --- Step 1: Update adversary ---
            opt_adv.zero_grad()
            X_all = torch.tensor(X_scaled, dtype=torch.float32)
            s_all = torch.tensor(s_encoded, dtype=torch.long)

            with torch.no_grad():
                w = self._encoder(X_all)
            s_pred = self._adversary(w)
            adv_loss = adv_loss_fn(s_pred, s_all)
            adv_loss.backward()
            opt_adv.step()

            # --- Step 2: Update encoder + regressors ---
            opt_model.zero_grad()

            w_all = self._encoder(X_all)
            s_pred_all = self._adversary(w_all)
            adv_for_model = adv_loss_fn(s_pred_all, s_all)

            total_poisson = torch.tensor(0.0)
            for label in self._transition_labels:
                td = trans_data[label]
                # Get matching w for this transition's rows
                mask_t = df["transition"] == label
                w_t = self._encoder(td["X"])
                age_in = td["age"].unsqueeze(1) if td["age"].dim() == 1 else td["age"]
                reg_in = torch.cat([w_t, age_in], dim=1)
                log_lambda = self._regressors[label](reg_in).squeeze(1)
                log_mu = log_lambda + torch.log(td["exposure"] + 1e-8)
                loss_t = poisson_loss_fn(log_mu, td["event"])
                total_poisson = total_poisson + loss_t

            # Minimise Poisson loss, maximise adversary loss
            model_loss = total_poisson - self.alpha * adv_for_model
            model_loss.backward()
            opt_model.step()

        self._fitted = True
        return self

    def transition_rates(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        """Predict transition rates using the trained adversarial network."""
        if not self._fitted:
            raise RuntimeError("Call fit() before transition_rates().")

        import torch

        X_raw = pd.get_dummies(df[self.covariate_cols], drop_first=False)
        # Align columns
        for col in self._feature_cols_dummies:
            if col not in X_raw.columns:
                X_raw[col] = 0.0
        X_raw = X_raw[self._feature_cols_dummies]
        X_scaled = self._scaler.transform(X_raw.values.astype(float))
        age_vals = df[self.age_col].values.astype(float).reshape(-1, 1)
        age_mean = np.mean(age_vals)
        age_std = np.std(age_vals) + 1e-8
        age_scaled = (age_vals - age_mean) / age_std

        X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
        age_tensor = torch.tensor(age_scaled, dtype=torch.float32)

        result = {}
        with torch.no_grad():
            w = self._encoder(X_tensor)
            for label in self._transition_labels:
                reg_in = torch.cat([w, age_tensor], dim=1)
                log_lambda = self._regressors[label](reg_in).squeeze(1)
                result[label] = np.exp(log_lambda.numpy())

        return result

    def __repr__(self) -> str:
        status = "fitted" if self._fitted else "unfitted"
        return (
            f"AdversarialDebiaser({status}, "
            f"alpha={self.alpha}, "
            f"epochs={self.epochs})"
        )
