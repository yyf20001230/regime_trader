"""Gaussian HMM volatility classifier with filtered inference (no look-ahead)."""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler

from core.hmm_features import hmm_feature_columns

logger = logging.getLogger(__name__)

# Regime name sets by component count (sorted by mean return ascending)
REGIME_LABELS: dict[int, list[str]] = {
    3: ["BEAR", "NEUTRAL", "BULL"],
    4: ["CRASH", "BEAR", "BULL", "EUPHORIA"],
    5: ["CRASH", "BEAR", "NEUTRAL", "BULL", "EUPHORIA"],
    6: ["CRASH", "STRONG_BEAR", "WEAK_BEAR", "WEAK_BULL", "STRONG_BULL", "EUPHORIA"],
    7: [
        "CRASH",
        "STRONG_BEAR",
        "WEAK_BEAR",
        "NEUTRAL",
        "WEAK_BULL",
        "STRONG_BULL",
        "EUPHORIA",
    ],
}

# Volatility environment buckets for strategy layer
TURBULENT_REGIMES = frozenset(
    {"CRASH", "STRONG_BEAR", "BEAR"}
)
MODERATE_REGIMES = frozenset(
    {"NEUTRAL", "WEAK_BEAR", "WEAK_BULL"}
)
CALM_REGIMES = frozenset(
    {"BULL", "STRONG_BULL", "EUPHORIA"}
)


class VolTier(str, Enum):
    """Volatility environment for allocation (derived from regime metadata)."""

    CALM = "calm"
    MODERATE = "moderate"
    TURBULENT = "turbulent"


@dataclass
class RegimeInfo:
    regime_id: int
    regime_name: str
    expected_return: float
    expected_volatility: float
    recommended_strategy_type: str
    max_leverage_allowed: float
    max_position_size_pct: float
    min_confidence_to_act: float


@dataclass
class RegimeState:
    """Filtered regime inference at a single timestep."""

    label: str
    state_id: int
    probability: float
    state_probabilities: dict[int, float]
    timestamp: datetime | None
    is_confirmed: bool
    consecutive_bars: int
    vol_tier: VolTier = VolTier.MODERATE
    in_transition: bool = False
    size_multiplier: float = 1.0
    is_flickering: bool = False

    # Backward compatibility
    @property
    def regime(self) -> str:
        return self.label

    @property
    def confidence(self) -> float:
        return self.probability

    @property
    def raw_state(self) -> int:
        return self.state_id

    @property
    def stable(self) -> bool:
        return self.is_confirmed and not self.is_flickering


@dataclass
class TrainingMetadata:
    n_regimes: int
    bic: float
    log_likelihood: float
    training_date: str
    labels: dict[int, str]
    bic_scores: dict[int, float] = field(default_factory=dict)
    n_iter: int = 0
    converged: bool = True


class HMMEngine:
    """
    Volatility classifier using Gaussian HMM.
    Uses forward filtering only — never Viterbi / model.predict() for live inference.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        hmm_cfg = config.get("hmm", config)
        self.n_candidates: list[int] = list(hmm_cfg.get("n_candidates", [3, 4, 5, 6, 7]))
        self.n_init: int = int(hmm_cfg.get("n_init", 10))
        self.covariance_type: str = str(hmm_cfg.get("covariance_type", "full"))
        self.min_train_bars: int = int(hmm_cfg.get("min_train_bars", 504))
        self.stability_bars: int = int(hmm_cfg.get("stability_bars", 3))
        self.flicker_window: int = int(hmm_cfg.get("flicker_window", 20))
        self.flicker_threshold: int = int(hmm_cfg.get("flicker_threshold", 4))
        self.min_confidence: float = float(hmm_cfg.get("min_confidence", 0.55))
        self.transition_size_mult: float = float(
            hmm_cfg.get("transition_size_mult", 0.75)
        )

        self._model: GaussianHMM | None = None
        self._scaler = StandardScaler()
        self._state_labels: dict[int, str] = {}
        self._regime_info: dict[int, RegimeInfo] = {}
        self._metadata: TrainingMetadata | None = None
        self._returns_col: str | None = None
        self._vol_col: str | None = None
        self._feature_columns: tuple[str, ...] = hmm_feature_columns(config)

        # Inference state (forward filter cache)
        self._log_alpha: np.ndarray | None = None
        self._filtered_len: int = 0
        self._raw_state_history: list[int] = []
        self._confirmed_label: str | None = None
        self._pending_label: str | None = None
        self._pending_count: int = 0
        self._consecutive_bars: int = 0

    # ------------------------------------------------------------------ training
    def fit(
        self,
        features: pd.DataFrame,
        raw_returns: pd.Series | None = None,
    ) -> "HMMEngine":
        """Fit HMM with BIC model selection and return-sorted regime labels."""
        if len(features) < self.min_train_bars - 1:
            raise ValueError(
                f"Need at least {self.min_train_bars} bars (2yr daily), got {len(features)}"
            )
        if len(features) < self.min_train_bars:
            logger.warning(
                "Training with %d feature rows (target %d); "
                "consider more history or lower hmm.min_train_bars",
                len(features),
                self.min_train_bars,
            )

        self._resolve_feature_columns(features)
        X = self._scaler.fit_transform(self._matrix_from_features(features))

        best_model: GaussianHMM | None = None
        best_bic = np.inf
        best_n = 0
        bic_scores: dict[int, float] = {}

        for n_states in self.n_candidates:
            if n_states > len(X) // 10:
                continue
            model, bic, ll, n_iter, converged = self._fit_candidate(X, n_states)
            bic_scores[n_states] = bic
            logger.info(
                "HMM candidate n=%d BIC=%.2f log_lik=%.2f converged=%s iter=%d",
                n_states,
                bic,
                ll,
                converged,
                n_iter,
            )
            if bic < best_bic:
                best_bic = bic
                best_model = model
                best_n = n_states

        if best_model is None:
            raise RuntimeError("HMM fitting failed for all candidate state counts")

        logger.info(
            "HMM selected n_regimes=%d BIC=%.2f (candidates: %s)",
            best_n,
            best_bic,
            {k: round(v, 2) for k, v in bic_scores.items()},
        )

        self._model = best_model
        self._metadata = TrainingMetadata(
            n_regimes=best_n,
            bic=best_bic,
            log_likelihood=float(best_model.score(X)),
            training_date=datetime.now().astimezone().isoformat(),
            labels={},
            bic_scores=bic_scores,
            n_iter=best_model.n_iter,
            converged=best_model.monitor_.converged,
        )

        rets = raw_returns if raw_returns is not None else self._infer_returns(features)
        self._build_regime_labels(X, np.asarray(rets))
        self.reset_inference_state()
        return self

    def _fit_candidate(
        self, X: np.ndarray, n_states: int
    ) -> tuple[GaussianHMM | None, float, float, int, bool]:
        best_model: GaussianHMM | None = None
        best_bic = np.inf
        best_ll = -np.inf
        best_iter = 0
        converged = False

        for seed in range(self.n_init):
            try:
                model = GaussianHMM(
                    n_components=n_states,
                    covariance_type=self.covariance_type,
                    n_iter=200,
                    random_state=seed,
                    init_params="stmc",
                    params="stmc",
                )
                model.fit(X)
                bic = self._compute_bic(model, X)
                ll = float(model.score(X))
                if bic < best_bic:
                    best_bic = bic
                    best_model = model
                    best_ll = ll
                    best_iter = model.n_iter
                    converged = model.monitor_.converged
            except Exception as exc:
                logger.debug("HMM init seed=%d n=%d failed: %s", seed, n_states, exc)
                continue

        return best_model, best_bic, best_ll, best_iter, converged

    def _compute_bic(self, model: GaussianHMM, X: np.ndarray) -> float:
        log_lik = model.score(X)
        n, d = X.shape
        k = model.n_components
        n_params = int(k * k + k * d + k * (d * (d + 1) / 2))
        return -2 * log_lik + n_params * np.log(n)

    def _matrix_from_features(self, features: pd.DataFrame) -> np.ndarray:
        cols = [c for c in self._feature_columns if c in features.columns]
        if not cols:
            cols = [c for c in features.columns if c != "returns"]
        missing = [c for c in self._feature_columns if c not in features.columns]
        if missing:
            raise ValueError(f"Feature matrix missing columns: {missing}")
        return features[cols].values

    def _resolve_feature_columns(self, features: pd.DataFrame) -> None:
        present = [c for c in self._feature_columns if c in features.columns]
        if present:
            self._feature_columns = tuple(present)
        cols = list(features.columns)
        for c in ("log_return_1", "returns", "log_return_20"):
            if c in cols:
                self._returns_col = c
                break
        for c in ("realized_vol_20", "vol_ratio_5_20", "atr_norm_14"):
            if c in cols:
                self._vol_col = c
                break

    def _infer_returns(self, features: pd.DataFrame) -> pd.Series:
        if self._returns_col and self._returns_col in features.columns:
            return features[self._returns_col]
        return pd.Series(features.iloc[:, 0].values, index=features.index)

    def _build_regime_labels(self, X: np.ndarray, returns: np.ndarray) -> None:
        assert self._model is not None
        n_states = self._model.n_components
        filtered_states = self._forward_filter_sequence(X)

        state_returns: dict[int, float] = {}
        state_vols: dict[int, float] = {}
        features_df = pd.DataFrame(X)
        vol_col_idx = 1 if X.shape[1] > 1 else 0

        for s in range(n_states):
            mask = np.array(filtered_states) == s
            if mask.sum() == 0:
                state_returns[s] = 0.0
                state_vols[s] = 0.0
            else:
                state_returns[s] = float(np.mean(returns[mask]))
                state_vols[s] = float(features_df.iloc[mask, vol_col_idx].mean())

        sorted_states = sorted(state_returns.keys(), key=lambda s: state_returns[s])
        names = REGIME_LABELS.get(n_states)
        if not names:
            names = [f"STATE_{i}" for i in range(n_states)]

        self._state_labels = {
            state_id: names[i] for i, state_id in enumerate(sorted_states)
        }
        if self._metadata:
            self._metadata.labels = dict(self._state_labels)

        vol_sorted = sorted(state_vols.keys(), key=lambda s: state_vols[s])
        vol_rank = {s: i for i, s in enumerate(vol_sorted)}

        for state_id, name in self._state_labels.items():
            tier = self._name_to_vol_tier(name)
            exp_vol = state_vols[state_id]
            exp_ret = state_returns[state_id]
            n = len(vol_sorted)
            rank_pct = vol_rank[state_id] / max(n - 1, 1)

            if tier == VolTier.CALM:
                strat_type, max_lev, max_pos = "aggressive", 1.25, 0.95
            elif tier == VolTier.TURBULENT:
                strat_type, max_lev, max_pos = "defensive", 1.0, 0.60
            else:
                strat_type, max_lev, max_pos = "balanced", 1.1, 0.75

            self._regime_info[state_id] = RegimeInfo(
                regime_id=state_id,
                regime_name=name,
                expected_return=exp_ret,
                expected_volatility=exp_vol,
                recommended_strategy_type=strat_type,
                max_leverage_allowed=max_lev,
                max_position_size_pct=max_pos,
                min_confidence_to_act=self.min_confidence,
            )
            logger.info(
                "Regime state=%d name=%s E[r]=%.4f E[vol]=%.4f vol_rank=%.2f",
                state_id,
                name,
                exp_ret,
                exp_vol,
                rank_pct,
            )

    @staticmethod
    def _name_to_vol_tier(name: str) -> VolTier:
        if name in TURBULENT_REGIMES:
            return VolTier.TURBULENT
        if name in CALM_REGIMES:
            return VolTier.CALM
        return VolTier.MODERATE

    # --------------------------------------------------------- filtered inference
    def reset_inference_state(self) -> None:
        """Clear forward-filter cache and stability trackers."""
        self._log_alpha = None
        self._filtered_len = 0
        self._raw_state_history.clear()
        self._confirmed_label = None
        self._pending_label = None
        self._pending_count = 0
        self._consecutive_bars = 0

    def predict_regime_filtered(
        self,
        features_up_to_now: pd.DataFrame,
        timestamp: datetime | None = None,
    ) -> RegimeState:
        """
        Compute P(state_t | obs_1:t) via forward algorithm only.
        Uses cached alpha for incremental updates in live/backtest loops.
        """
        if self._model is None:
            raise RuntimeError("HMM not fitted; call fit() first")

        X = self._scaler.transform(self._matrix_from_features(features_up_to_now))
        n = len(X)

        if n < self._filtered_len:
            self.reset_inference_state()

        if self._log_alpha is None or self._filtered_len == 0:
            self._log_alpha = self._forward_step(X[0], None)
            self._filtered_len = 1
            for t in range(1, n):
                self._log_alpha = self._forward_step(X[t], self._log_alpha)
                self._filtered_len += 1
        elif n > self._filtered_len:
            for t in range(self._filtered_len, n):
                self._log_alpha = self._forward_step(X[t], self._log_alpha)
                self._filtered_len += 1

        return self._state_from_alpha(
            self._log_alpha,
            timestamp or self._index_timestamp(features_up_to_now, -1),
        )

    def predict_regime_filtered_at(
        self,
        features: pd.DataFrame,
        end_index: int,
    ) -> RegimeState:
        """Regime at absolute index `end_index` using only features[:end_index+1]."""
        self.reset_inference_state()
        subset = features.iloc[: end_index + 1]
        return self.predict_regime_filtered(subset)

    def predict_regime_filtered_history(
        self,
        features: pd.DataFrame,
    ) -> list[RegimeState]:
        """Full filtered sequence (recomputes from scratch; for analysis/tests)."""
        self.reset_inference_state()
        states: list[RegimeState] = []
        for i in range(len(features)):
            states.append(
                self.predict_regime_filtered(features.iloc[: i + 1], self._index_timestamp(features, i))
            )
        return states

    def predict_regime(self, features: pd.DataFrame) -> RegimeState:
        """Alias for filtered inference (never calls model.predict / Viterbi)."""
        return self.predict_regime_filtered(features)

    def predict_regime_proba(self, features_up_to_now: pd.DataFrame) -> dict[int, float]:
        """Filtered probability distribution at current time."""
        state = self.predict_regime_filtered(features_up_to_now)
        return state.state_probabilities

    def _forward_step(
        self,
        x_t: np.ndarray,
        log_alpha_prev: np.ndarray | None,
    ) -> np.ndarray:
        model = self._model
        assert model is not None
        log_emission = model._compute_log_likelihood(x_t.reshape(1, -1))[0]
        log_trans = np.log(model.transmat_ + 1e-300)

        if log_alpha_prev is None:
            log_alpha = np.log(model.startprob_ + 1e-300) + log_emission
        else:
            log_alpha = log_emission + logsumexp(
                log_alpha_prev[:, np.newaxis] + log_trans, axis=0
            )
        log_alpha -= logsumexp(log_alpha)
        return log_alpha

    def _forward_filter_sequence(self, X: np.ndarray) -> list[int]:
        """Causal state sequence for training statistics."""
        log_alpha = None
        states: list[int] = []
        for t in range(len(X)):
            log_alpha = self._forward_step(X[t], log_alpha)
            states.append(int(np.argmax(log_alpha)))
        return states

    def _state_from_alpha(
        self,
        log_alpha: np.ndarray,
        timestamp: datetime | None,
    ) -> RegimeState:
        probs = np.exp(log_alpha)
        state_id = int(np.argmax(probs))
        raw_label = self._state_labels.get(state_id, f"STATE_{state_id}")
        probability = float(probs[state_id])

        self._raw_state_history.append(state_id)
        if len(self._raw_state_history) > self.flicker_window:
            self._raw_state_history.pop(0)

        flickering = self.is_flickering()
        confirmed_label, is_confirmed, in_transition = self._apply_stability_filter(
            raw_label, state_id, probability, flickering
        )

        if is_confirmed and confirmed_label == raw_label:
            self._consecutive_bars += 1
        else:
            self._consecutive_bars = 1

        info = self._regime_info.get(state_id)
        vol_tier = self._name_to_vol_tier(confirmed_label)
        size_mult = 1.0
        if in_transition:
            size_mult = self.transition_size_mult
        if flickering:
            size_mult *= 0.5

        state_probs = {i: float(probs[i]) for i in range(len(probs))}

        if self._confirmed_label and confirmed_label != self._confirmed_label:
            logger.warning(
                "Regime change: %s -> %s (raw=%s, P=%.2f)",
                self._confirmed_label,
                confirmed_label,
                raw_label,
                probability,
            )
        if is_confirmed and in_transition is False and self._pending_count == self.stability_bars:
            logger.info(
                "Regime confirmed: %s (state=%d, P=%.2f, bars=%d)",
                confirmed_label,
                state_id,
                probability,
                self._consecutive_bars,
            )

        self._confirmed_label = confirmed_label

        return RegimeState(
            label=confirmed_label,
            state_id=state_id,
            probability=probability,
            state_probabilities=state_probs,
            timestamp=timestamp,
            is_confirmed=is_confirmed and not flickering,
            consecutive_bars=self._consecutive_bars,
            vol_tier=vol_tier,
            in_transition=in_transition,
            size_multiplier=size_mult,
            is_flickering=flickering,
        )

    def _apply_stability_filter(
        self,
        raw_label: str,
        state_id: int,
        probability: float,
        flickering: bool,
    ) -> tuple[str, bool, bool]:
        """Confirm regime only after N consecutive bars; hold previous during transition."""
        if flickering or probability < self.min_confidence:
            prev = self._confirmed_label or raw_label
            return prev, False, True

        if self._confirmed_label is None:
            self._pending_label = raw_label
            self._pending_count = 1
            return raw_label, False, True

        if raw_label == self._pending_label:
            self._pending_count += 1
        else:
            self._pending_label = raw_label
            self._pending_count = 1

        if self._pending_count >= self.stability_bars:
            return raw_label, True, False

        return self._confirmed_label, False, True

    # ------------------------------------------------------------------ accessors
    def get_regime_stability(self) -> int:
        """Consecutive bars in the current confirmed regime."""
        return self._consecutive_bars

    def get_transition_matrix(self) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("HMM not fitted")
        return self._model.transmat_.copy()

    def detect_regime_change(self) -> bool:
        """True only if a new regime is confirmed (not merely raw state flicker)."""
        if self._pending_count == self.stability_bars and self._pending_label:
            if self._confirmed_label and self._pending_label != self._confirmed_label:
                return True
        return False

    def get_regime_flicker_rate(self) -> int:
        """Number of raw state changes in the flicker window."""
        if len(self._raw_state_history) < 2:
            return 0
        return sum(
            1
            for i in range(1, len(self._raw_state_history))
            if self._raw_state_history[i] != self._raw_state_history[i - 1]
        )

    def is_flickering(self) -> bool:
        return self.get_regime_flicker_rate() > self.flicker_threshold

    def get_regime_info(self, state_id: int | None = None) -> RegimeInfo | dict[int, RegimeInfo]:
        if state_id is not None:
            if state_id not in self._regime_info:
                raise KeyError(f"Unknown state_id {state_id}")
            return self._regime_info[state_id]
        return dict(self._regime_info)

    @property
    def metadata(self) -> TrainingMetadata | None:
        return self._metadata

    # ---------------------------------------------------------------- persistence
    def save_model(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self._model,
            "scaler": self._scaler,
            "state_labels": self._state_labels,
            "regime_info": self._regime_info,
            "metadata": self._metadata,
            "config": {
                "n_candidates": self.n_candidates,
                "covariance_type": self.covariance_type,
                "min_train_bars": self.min_train_bars,
                "feature_columns": self._feature_columns,
            },
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)
        logger.info("Saved HMM model to %s", path)

    def load_model(self, path: str | Path) -> "HMMEngine":
        with open(path, "rb") as f:
            payload = pickle.load(f)
        self._model = payload["model"]
        self._scaler = payload["scaler"]
        self._state_labels = payload["state_labels"]
        self._regime_info = payload.get("regime_info", {})
        self._metadata = payload.get("metadata")
        saved_cfg = payload.get("config") or {}
        if saved_cfg.get("feature_columns"):
            self._feature_columns = tuple(saved_cfg["feature_columns"])
        self.reset_inference_state()
        logger.info("Loaded HMM model from %s", path)
        return self

    @staticmethod
    def _index_timestamp(features: pd.DataFrame, idx: int) -> datetime | None:
        if not isinstance(features.index, pd.DatetimeIndex):
            return None
        try:
            ts = features.index[idx]
            return ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts
        except Exception:
            return None


def resolve_hmm_model_path(
    symbol: str | None,
    config: dict[str, Any],
    *,
    root: Path | None = None,
    override: Path | None = None,
) -> Path:
    """Return pickle path for shared or per-symbol HMM models."""
    if override is not None:
        return override
    base = root or Path(__file__).resolve().parent.parent
    hmm_cfg = config.get("hmm", {})
    experiment = hmm_cfg.get("experiment")
    model_dir = Path(hmm_cfg.get("model_dir", "models/hmm"))
    if experiment:
        model_dir = model_dir / str(experiment)
    if hmm_cfg.get("per_symbol", True) and symbol:
        return base / model_dir / f"{symbol.upper()}.pkl"
    shared = hmm_cfg.get("shared_model_path", "models/hmm.pkl")
    shared_path = base / shared
    if experiment:
        return base / model_dir / "shared.pkl"
    return shared_path


# Backward compatibility alias
VolRegimeLabel = VolTier
