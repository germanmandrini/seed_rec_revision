"""Model families: Optuna search spaces and fit/predict.

Model code and preprocessing were copied from earlier project scripts:
  * CatBoost / CatBoostRanker: scripts/grid_factorial_no_weather_vhsimple.py
  * XGBoost, LightGBM, RandomForest: build_X_tree (ordinal cats, mean imputation)
  * Ridge, Lasso, ElasticNet: build_X_linear (scaled numerics, ordinal cats)
  * MLPs, TabNet, FT-Transformer: scripts/revision_hp_tune.py (encoding, spaces)
  * FTTransformer, WeatherLSTM: scripts/run_nn_grid.py
Every preprocessing step (imputation, scaling, encoding, target standardisation) is
fitted on the training fold only.

Interface:
  suggest_params(trial, family, smoke) -> dict
  fit_predict(family, params, train, heldout, num, target, seed, threads) -> ndarray
"""

from __future__ import annotations

import numpy as np
import optuna
import pandas as pd

import common as C

CATBOOST_FAMILIES = {
    "CatBoost": None,
    "CatBoostRanker-QueryRMSE": "QueryRMSE",
    "CatBoostRanker-YetiRank": "YetiRank",
    # phase C (preseason improvement round)
    "CatBoostRanker-YetiRankPairwise": "YetiRankPairwise",
    "CatBoostRanker-YetiRank-CTR": "YetiRank",  # + categorical (CTR) settings tuned
    # NDCG@3 round: YetiRank optimising NDCG truncated at 3 with linear gain, label =
    # target - trial minimum (= yield - trial minimum for yield_kg_ha / yield_gap)
    "CatBoostRanker-YetiRank-NDCG3": "YetiRank:mode=NDCG;top=3;dcg_type=Base",
}
NDCG3_FAMILIES = [
    "CatBoostRanker-YetiRank-NDCG3",
    "LightGBM-LambdaRank-NDCG3",
    "XGBoost-NDCG3",
]
TREE_FAMILIES = ["XGBoost", "LightGBM", "RandomForest"]
# phase C: learning-to-rank objectives on within-trial relevance labels
RANK_TREE_FAMILIES = [
    "LightGBM-LambdaRank",
    "XGBoost-NDCG",
    "LightGBM-LambdaRank-NDCG3",
    "XGBoost-NDCG3",
]
N_RELEVANCE = 10  # relevance label = within-trial percentile of the target in 10 bins
# NDCG@3 round: integer label = round(N_LINEAR * (t - trial min) / (trial range)),
# linear gain, truncation at 3. NDCG is scale-invariant per trial, so this is the
# reported NDCG@3 (gain = yield - trial minimum) up to rounding.
N_LINEAR = 30
LINEAR_FAMILIES = ["Ridge", "Lasso", "ElasticNet"]
MLP_FAMILIES = {"MLP-128x64": (128, 64), "MLP-256x128x64": (256, 128, 64)}
GPU_FAMILIES = ["FT-Transformer", "TabNet", "LSTM-weather"]
FAMILIES = (
    list(CATBOOST_FAMILIES)
    + TREE_FAMILIES
    + RANK_TREE_FAMILIES
    + LINEAR_FAMILIES
    + list(MLP_FAMILIES)
    + GPU_FAMILIES
)
INSEASON_ONLY = ["LSTM-weather"]


# --------------------------------------------------------------------------------
# Search spaces
# --------------------------------------------------------------------------------
def suggest_params(trial: optuna.Trial, family: str, smoke: bool = False) -> dict:
    if smoke:
        return SMOKE_PARAMS[family]
    s = trial
    if family == "CatBoostRanker-YetiRank-CTR":
        return dict(
            iterations=s.suggest_int("iterations", 300, 2000),
            depth=s.suggest_int("depth", 4, 10),
            learning_rate=s.suggest_float("learning_rate", 0.01, 0.3, log=True),
            l2_leaf_reg=s.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
            random_strength=s.suggest_float("random_strength", 0.1, 10.0, log=True),
            max_ctr_complexity=s.suggest_int("max_ctr_complexity", 1, 4),
            one_hot_max_size=s.suggest_int("one_hot_max_size", 2, 64, log=True),
            bagging_temperature=s.suggest_float("bagging_temperature", 0.0, 10.0),
        )
    if family == "CatBoostRanker-YetiRankPairwise":
        # reduced space: ~2x slower per tree than YetiRank (smoke test); run with
        # 20 tuning iterations (submit_preseason_improve.sh, phase C)
        return dict(
            iterations=s.suggest_int("iterations", 200, 800),
            depth=s.suggest_int("depth", 4, 8),
            learning_rate=s.suggest_float("learning_rate", 0.01, 0.3, log=True),
            l2_leaf_reg=s.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
            random_strength=s.suggest_float("random_strength", 0.1, 10.0, log=True),
        )
    if family == "LightGBM-LambdaRank-NDCG3":
        p = suggest_params(trial, "LightGBM-LambdaRank")
        p.pop("lambdarank_truncation_level")
        return p
    if family == "XGBoost-NDCG3":
        p = suggest_params(trial, "XGBoost-NDCG")
        p.pop("lambdarank_num_pair_per_sample")
        return p
    if family == "LightGBM-LambdaRank":
        return dict(
            n_estimators=s.suggest_int("n_estimators", 300, 2000),
            num_leaves=s.suggest_int("num_leaves", 15, 255, log=True),
            learning_rate=s.suggest_float("learning_rate", 0.01, 0.3, log=True),
            min_child_samples=s.suggest_int("min_child_samples", 5, 100, log=True),
            subsample=s.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=s.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_lambda=s.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            lambdarank_truncation_level=s.suggest_int(
                "lambdarank_truncation_level", 1, 10
            ),
        )
    if family == "XGBoost-NDCG":
        return dict(
            n_estimators=s.suggest_int("n_estimators", 300, 2000),
            max_depth=s.suggest_int("max_depth", 3, 10),
            learning_rate=s.suggest_float("learning_rate", 0.01, 0.3, log=True),
            subsample=s.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=s.suggest_float("colsample_bytree", 0.5, 1.0),
            min_child_weight=s.suggest_float("min_child_weight", 1.0, 20.0, log=True),
            reg_lambda=s.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            lambdarank_num_pair_per_sample=s.suggest_int(
                "lambdarank_num_pair_per_sample", 1, 10
            ),
        )
    if family in CATBOOST_FAMILIES:
        return dict(
            iterations=s.suggest_int("iterations", 300, 2000),
            depth=s.suggest_int("depth", 4, 10),
            learning_rate=s.suggest_float("learning_rate", 0.01, 0.3, log=True),
            l2_leaf_reg=s.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
            random_strength=s.suggest_float("random_strength", 0.1, 10.0, log=True),
        )
    if family == "XGBoost":
        return dict(
            n_estimators=s.suggest_int("n_estimators", 300, 2000),
            max_depth=s.suggest_int("max_depth", 3, 10),
            learning_rate=s.suggest_float("learning_rate", 0.01, 0.3, log=True),
            subsample=s.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=s.suggest_float("colsample_bytree", 0.5, 1.0),
            min_child_weight=s.suggest_float("min_child_weight", 1.0, 20.0, log=True),
            reg_lambda=s.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        )
    if family == "LightGBM":
        return dict(
            n_estimators=s.suggest_int("n_estimators", 300, 2000),
            num_leaves=s.suggest_int("num_leaves", 15, 255, log=True),
            learning_rate=s.suggest_float("learning_rate", 0.01, 0.3, log=True),
            min_child_samples=s.suggest_int("min_child_samples", 5, 100, log=True),
            subsample=s.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=s.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_lambda=s.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        )
    if family == "RandomForest":
        return dict(
            n_estimators=s.suggest_int("n_estimators", 100, 600),
            max_depth=s.suggest_categorical("max_depth", [None, 8, 12, 16, 24, 32]),
            min_samples_leaf=s.suggest_int("min_samples_leaf", 1, 50, log=True),
            max_features=s.suggest_categorical(
                "max_features", ["sqrt", 0.33, 0.5, 1.0]
            ),
        )
    if family == "Ridge":
        return dict(alpha=s.suggest_float("alpha", 1e-3, 1e3, log=True))
    if family == "Lasso":
        return dict(alpha=s.suggest_float("alpha", 1e-4, 10.0, log=True))
    if family == "ElasticNet":
        return dict(
            alpha=s.suggest_float("alpha", 1e-4, 10.0, log=True),
            l1_ratio=s.suggest_float("l1_ratio", 0.05, 0.95),
        )
    if family in MLP_FAMILIES:
        return dict(
            alpha=s.suggest_float("alpha", 1e-6, 1e-2, log=True),
            lr=s.suggest_float("lr", 1e-4, 1e-2, log=True),
            batch_size=s.suggest_categorical("batch_size", [512, 1024, 2048]),
            max_iter=300,
        )
    if family == "TabNet":
        return dict(
            n_d=s.suggest_categorical("n_d", [8, 16, 32, 64]),
            n_steps=s.suggest_int("n_steps", 3, 7),
            gamma=s.suggest_float("gamma", 1.0, 2.0),
            lambda_sparse=s.suggest_float("lambda_sparse", 1e-6, 1e-2, log=True),
            cat_emb_dim=s.suggest_categorical("cat_emb_dim", [4, 8, 16]),
            lr=s.suggest_float("lr", 5e-4, 5e-2, log=True),
            batch_size=s.suggest_categorical("batch_size", [1024, 2048, 4096]),
            max_epochs=s.suggest_int("max_epochs", 50, 150),
        )
    if family == "FT-Transformer":
        return dict(
            d=s.suggest_categorical("d", [32, 64, 128]),
            n_blocks=s.suggest_int("n_blocks", 1, 4),
            lr=s.suggest_float("lr", 1e-4, 3e-3, log=True),
            weight_decay=s.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
            batch_size=s.suggest_categorical("batch_size", [1024, 2048, 4096]),
            max_epochs=s.suggest_int("max_epochs", 20, 80),
        )
    if family == "LSTM-weather":
        return dict(
            hidden=s.suggest_categorical("hidden", [32, 64, 128]),
            lr=s.suggest_float("lr", 1e-4, 3e-3, log=True),
            weight_decay=s.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
            batch_size=s.suggest_categorical("batch_size", [1024, 2048, 4096]),
            max_epochs=s.suggest_int("max_epochs", 20, 80),
        )
    raise ValueError(f"unknown family {family}")


SMOKE_PARAMS = {
    **{
        f: dict(
            iterations=50,
            depth=4,
            learning_rate=0.1,
            l2_leaf_reg=3.0,
            random_strength=1,
        )
        for f in CATBOOST_FAMILIES
    },
    "XGBoost": dict(n_estimators=50, max_depth=4, learning_rate=0.1),
    "LightGBM": dict(n_estimators=50, num_leaves=15, learning_rate=0.1),
    "LightGBM-LambdaRank": dict(n_estimators=50, num_leaves=15, learning_rate=0.1),
    "XGBoost-NDCG": dict(n_estimators=50, max_depth=4, learning_rate=0.1),
    "LightGBM-LambdaRank-NDCG3": dict(
        n_estimators=50, num_leaves=15, learning_rate=0.1
    ),
    "XGBoost-NDCG3": dict(n_estimators=50, max_depth=4, learning_rate=0.1),
    "RandomForest": dict(n_estimators=20, max_depth=8, min_samples_leaf=5),
    "Ridge": dict(alpha=1.0),
    "Lasso": dict(alpha=0.01),
    "ElasticNet": dict(alpha=0.01, l1_ratio=0.5),
    **{f: dict(alpha=1e-4, lr=1e-3, batch_size=2048, max_iter=3) for f in MLP_FAMILIES},
    "TabNet": dict(
        n_d=8,
        n_steps=3,
        gamma=1.3,
        lambda_sparse=1e-4,
        cat_emb_dim=4,
        lr=2e-2,
        batch_size=4096,
        max_epochs=1,
    ),
    "FT-Transformer": dict(
        d=32, n_blocks=1, lr=1e-3, weight_decay=1e-5, batch_size=4096, max_epochs=1
    ),
    "LSTM-weather": dict(
        hidden=32, lr=1e-3, weight_decay=1e-5, batch_size=4096, max_epochs=1
    ),
}


# --------------------------------------------------------------------------------
# Preprocessing (fitted on the training fold only)
# --------------------------------------------------------------------------------
def _ordinal(train, heldout, cat, shift=0):
    from sklearn.preprocessing import OrdinalEncoder

    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    enc.fit(train[cat])
    return enc.transform(train[cat]) + shift, enc.transform(heldout[cat]) + shift


def _num(train, heldout, num, scale):
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    imp = SimpleImputer(strategy="mean").fit(train[num])
    tr, te = imp.transform(train[num]), imp.transform(heldout[num])
    if scale:
        sc = StandardScaler().fit(tr)
        tr, te = sc.transform(tr), sc.transform(te)
    return tr, te


def _tree_X(train, heldout, num, cat):
    """Copy of build_X_tree: mean-imputed numerics + ordinal categoricals."""
    ntr, nte = _num(train, heldout, num, scale=False)
    ctr, cte = _ordinal(train, heldout, cat)
    return np.hstack([ntr, ctr]), np.hstack([nte, cte])


def _linear_X(train, heldout, num, cat):
    """Copy of build_X_linear: imputed + scaled numerics, ordinal categoricals."""
    ntr, nte = _num(train, heldout, num, scale=True)
    ctr, cte = _ordinal(train, heldout, cat)
    return np.hstack([ntr, ctr]), np.hstack([nte, cte])


def _dense(train, heldout, num, cat):
    """NN encoding: scaled numerics (float32) and categorical codes shifted by +1 so
    unseen categories map to 0 (fix of commit a822c62). cat_dims cover all codes."""
    ntr, nte = _num(train, heldout, num, scale=True)
    ctr, cte = _ordinal(train, heldout, cat, shift=1)
    ctr, cte = ctr.astype(np.int64), cte.astype(np.int64)
    cat_dims = [int(ctr[:, i].max()) + 2 for i in range(len(cat))]
    return ntr.astype(np.float32), nte.astype(np.float32), ctr, cte, cat_dims


def _std_target(y):
    mu, sd = float(y.mean()), float(y.std() + 1e-9)
    return ((y - mu) / sd).astype(np.float32), mu, sd


# --------------------------------------------------------------------------------
# Torch models (copied from scripts/run_nn_grid.py)
# --------------------------------------------------------------------------------
def _torch():
    import torch
    import torch.nn as nn

    return torch, nn


def _build_ft(n_num, cat_dims, d, n_blocks):
    torch, nn = _torch()

    class FTBlock(nn.Module):
        def __init__(self, d, heads=4, dropout=0.1):
            super().__init__()
            self.attn = nn.MultiheadAttention(
                d, heads, dropout=dropout, batch_first=True
            )
            self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.ff = nn.Sequential(
                nn.Linear(d, d * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d * 2, d),
                nn.Dropout(dropout),
            )

        def forward(self, x):
            h = self.ln1(x)
            a, _ = self.attn(h, h, h)
            x = x + a
            return x + self.ff(self.ln2(x))

    class FTTransformer(nn.Module):
        def __init__(self, n_num, cat_dims, d, n_blocks):
            super().__init__()
            self.num_w = nn.Parameter(torch.randn(n_num, d) * 0.02)
            self.num_b = nn.Parameter(torch.zeros(n_num, d))
            self.cat_embs = nn.ModuleList(
                [nn.Embedding(dim + 2, d) for dim in cat_dims]
            )
            self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            self.blocks = nn.Sequential(*[FTBlock(d) for _ in range(n_blocks)])
            self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

        def forward(self, x_num, x_cat):
            num_tok = x_num.unsqueeze(-1) * self.num_w + self.num_b
            cat_tok = torch.stack(
                [emb(x_cat[:, i]) for i, emb in enumerate(self.cat_embs)], dim=1
            )
            cls = self.cls.expand(x_num.size(0), -1, -1)
            h = self.blocks(torch.cat([cls, num_tok, cat_tok], dim=1))
            return self.head(h[:, 0]).squeeze(-1)

    return FTTransformer(n_num, cat_dims, d, n_blocks)


def _build_lstm(n_weather, n_static, hidden):
    torch, nn = _torch()

    class WeatherLSTM(nn.Module):
        """LSTM over 5 monthly weather bins + dense head fusing static features."""

        def __init__(self, n_weather, n_static, hidden):
            super().__init__()
            self.lstm = nn.LSTM(
                n_weather, hidden, num_layers=2, batch_first=True, dropout=0.1
            )
            self.head = nn.Sequential(
                nn.Linear(hidden + n_static, 128),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(128, 1),
            )

        def forward(self, x_seq, x_static):
            out, _ = self.lstm(x_seq)
            return self.head(torch.cat([out[:, -1], x_static], dim=1)).squeeze(-1)

    return WeatherLSTM(n_weather, n_static, hidden)


def _train_torch(model, inputs_tr, y, inputs_te, p, seed, patience):
    """AdamW + MSE, early stopping on a seeded 5% split of the training rows (as in
    run_nn_grid.py). Returns predictions for inputs_te (standardised scale)."""
    torch, nn = _torch()
    dev = next(model.parameters()).device
    tr = [torch.as_tensor(a, device=dev) for a in inputs_tr]
    te = [torch.as_tensor(a, device=dev) for a in inputs_te]
    yt = torch.as_tensor(y, device=dev)
    n = len(yt)
    g = torch.Generator(device="cpu").manual_seed(seed)
    perm0 = torch.randperm(n, generator=g)
    n_val = max(200, int(0.05 * n))
    val_idx, fit_idx = perm0[:n_val].to(dev), perm0[n_val:].to(dev)

    opt = torch.optim.AdamW(
        model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"]
    )
    loss_fn, bs = nn.MSELoss(), p["batch_size"]
    best, bad, best_state = float("inf"), 0, None
    for _ in range(p["max_epochs"]):
        model.train()
        order = fit_idx[torch.randperm(len(fit_idx), generator=g).to(dev)]
        for i in range(0, len(order), bs):
            idx = order[i : i + bs]
            opt.zero_grad()
            loss = loss_fn(model(*[a[idx] for a in tr]), yt[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(*[a[val_idx] for a in tr]), yt[val_idx]).item()
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(te[0]), 8192):
            out.append(model(*[a[i : i + 8192] for a in te]).cpu().numpy())
    return np.concatenate(out)


# --------------------------------------------------------------------------------
# Fit / predict
# --------------------------------------------------------------------------------
def fit_predict(family, params, train, heldout, num, target, seed, threads, cat=None):
    """Train on `train` (one LOYO fold) and return predictions for `heldout`."""
    cat = list(cat) if cat is not None else C.CAT
    y = train[target].to_numpy()

    if family in CATBOOST_FAMILIES:
        import catboost as cb

        common = dict(
            cat_features=cat,
            random_seed=seed,
            thread_count=threads,
            logging_level="Silent",
            allow_writing_files=False,
            **params,
        )
        loss = CATBOOST_FAMILIES[family]
        if loss is None:
            m = cb.CatBoostRegressor(loss_function="RMSE", **common)
            m.fit(train[num + cat], y)
        else:
            tr = train.sort_values("id_trial", kind="stable")
            grp = pd.factorize(tr["id_trial"])[0].astype(np.int64)
            m = cb.CatBoostRanker(loss_function=loss, **common)
            # optional per-trial weights (phase C recency variant), column "_gw"
            gw = tr["_gw"].to_numpy() if "_gw" in tr else None
            lab = tr[target]
            if family in NDCG3_FAMILIES:  # non-negative linear gain
                lab = lab - lab.groupby(tr["id_trial"]).transform("min")
            m.fit(tr[num + cat], lab.to_numpy(), group_id=grp, group_weight=gw)
        return m.predict(heldout[num + cat])

    if family in RANK_TREE_FAMILIES:
        tr = train.sort_values(["id_trial", "year"], kind="stable")
        if family in NDCG3_FAMILIES:
            g = tr.groupby(["id_trial", "year"])[target]
            lo, hi = g.transform("min"), g.transform("max")
            span = (hi - lo).where(hi > lo, 1.0)
            rel = np.rint(N_LINEAR * (tr[target] - lo) / span).astype(int)
        else:
            pct = tr.groupby(["id_trial", "year"])[target].rank(pct=True)
            rel = (np.ceil(pct * N_RELEVANCE) - 1).clip(0, N_RELEVANCE - 1).astype(int)
        qid = pd.factorize(tr["id_trial"].astype(str) + tr["year"].astype(str))[0]
        Xtr, Xte = _tree_X(tr, heldout, num, cat)
        if family.startswith("LightGBM-LambdaRank"):
            import lightgbm as lgb

            if family in NDCG3_FAMILIES:
                params = dict(
                    params,
                    lambdarank_truncation_level=3,
                    label_gain=list(range(N_LINEAR + 1)),
                )
            m = lgb.LGBMRanker(
                objective="lambdarank",
                subsample_freq=1,
                n_jobs=threads,
                random_state=seed,
                verbose=-1,
                **params,
            )
            m.fit(Xtr, rel.to_numpy(), group=np.bincount(qid))
        else:
            import xgboost as xgb

            if family in NDCG3_FAMILIES:
                params = dict(
                    params,
                    lambdarank_pair_method="topk",
                    lambdarank_num_pair_per_sample=3,
                    ndcg_exp_gain=False,
                )
            m = xgb.XGBRanker(
                objective="rank:ndcg",
                tree_method="hist",
                n_jobs=threads,
                random_state=seed,
                verbosity=0,
                **params,
            )
            m.fit(Xtr, rel.to_numpy(), qid=qid)
        return m.predict(Xte)

    if family in TREE_FAMILIES:
        Xtr, Xte = _tree_X(train, heldout, num, cat)
        if family == "XGBoost":
            import xgboost as xgb

            m = xgb.XGBRegressor(
                tree_method="hist",
                n_jobs=threads,
                random_state=seed,
                verbosity=0,
                **params,
            )
        elif family == "LightGBM":
            import lightgbm as lgb

            m = lgb.LGBMRegressor(
                subsample_freq=1,
                n_jobs=threads,
                random_state=seed,
                verbose=-1,
                **params,
            )
        else:
            from sklearn.ensemble import RandomForestRegressor

            m = RandomForestRegressor(n_jobs=threads, random_state=seed, **params)
        m.fit(Xtr, y)
        return m.predict(Xte)

    if family in LINEAR_FAMILIES:
        from sklearn.linear_model import ElasticNet, Lasso, Ridge

        Xtr, Xte = _linear_X(train, heldout, num, cat)
        if family == "Ridge":
            m = Ridge(random_state=seed, **params)
        elif family == "Lasso":
            m = Lasso(max_iter=10_000, random_state=seed, **params)
        else:
            m = ElasticNet(max_iter=10_000, random_state=seed, **params)
        m.fit(Xtr, y)
        return m.predict(Xte)

    # ---- neural networks: standardised target, dense encoding ----
    ys, mu, sd = _std_target(y.astype(np.float64))

    if family in MLP_FAMILIES:
        from sklearn.neural_network import MLPRegressor

        ntr, nte, ctr, cte, _ = _dense(train, heldout, num, cat)
        m = MLPRegressor(
            hidden_layer_sizes=MLP_FAMILIES[family],
            alpha=params["alpha"],
            learning_rate_init=params["lr"],
            batch_size=params["batch_size"],
            max_iter=params["max_iter"],
            early_stopping=True,
            n_iter_no_change=15,
            random_state=seed,
        )
        m.fit(np.hstack([ntr, ctr]), ys)
        return m.predict(np.hstack([nte, cte])) * sd + mu

    torch, _ = _torch()
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    if family == "TabNet":
        from pytorch_tabnet.tab_model import TabNetRegressor

        ntr, nte, ctr, cte, cat_dims = _dense(train, heldout, num, cat)
        Xtr, Xte = np.hstack([ntr, ctr]), np.hstack([nte, cte])
        cat_idx = list(range(ntr.shape[1], ntr.shape[1] + len(cat)))
        rng = np.random.default_rng(seed)
        val = np.zeros(len(Xtr), dtype=bool)
        val[
            rng.choice(len(Xtr), size=max(200, int(0.05 * len(Xtr))), replace=False)
        ] = True
        m = TabNetRegressor(
            n_d=params["n_d"],
            n_a=params["n_d"],
            n_steps=params["n_steps"],
            gamma=params["gamma"],
            lambda_sparse=params["lambda_sparse"],
            cat_idxs=cat_idx,
            cat_dims=cat_dims,
            cat_emb_dim=params["cat_emb_dim"],
            optimizer_params=dict(lr=params["lr"]),
            seed=seed,
            verbose=0,
            device_name=dev,
        )
        m.fit(
            Xtr[~val],
            ys[~val].reshape(-1, 1),
            eval_set=[(Xtr[val], ys[val].reshape(-1, 1))],
            max_epochs=params["max_epochs"],
            patience=15,
            batch_size=params["batch_size"],
            virtual_batch_size=max(128, params["batch_size"] // 8),
        )
        return m.predict(Xte).ravel() * sd + mu

    if family == "FT-Transformer":
        ntr, nte, ctr, cte, cat_dims = _dense(train, heldout, num, cat)
        model = _build_ft(len(num), cat_dims, params["d"], params["n_blocks"]).to(dev)
        pred = _train_torch(model, [ntr, ctr], ys, [nte, cte], params, seed, 10)
        return pred * sd + mu

    if family == "LSTM-weather":
        static = [c for c in num if c not in C.WEATHER]
        assert len(static) < len(num), "LSTM-weather needs the in-season feature set"
        ntr, nte, ctr, cte, _ = _dense(train, heldout, static, cat)
        str_ = np.hstack([ntr, ctr]).astype(np.float32)
        ste = np.hstack([nte, cte]).astype(np.float32)
        # weather sequence (rows, 5 months, 6 vars): mean-imputed + scaled on train
        wtr, wte = _num(train, heldout, C.WEATHER, scale=True)
        nv = len(C.WEATHER_VARS)  # C.WEATHER is var-major: var0_M0..M4, var1_M0..
        to_seq = lambda a: a.reshape(len(a), nv, 5).transpose(0, 2, 1).copy()
        qtr, qte = to_seq(wtr).astype(np.float32), to_seq(wte).astype(np.float32)
        model = _build_lstm(nv, str_.shape[1], params["hidden"]).to(dev)
        pred = _train_torch(model, [qtr, str_], ys, [qte, ste], params, seed, 8)
        return pred * sd + mu

    raise ValueError(f"unknown family {family}")
