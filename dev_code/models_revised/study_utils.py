"""Study paths and the hyperparameters of a study's best tuning iteration."""

from __future__ import annotations

import json
import os

import optuna

import models as M


def best_params(study_dir: str, best_iter: int, family: str) -> dict:
    """From best_params.json (copied studies) or else study.db (new studies)."""
    f = os.path.join(study_dir, "best_params.json")
    if os.path.exists(f):
        with open(f) as fh:
            saved = json.load(fh)
        if saved["iteration"] == best_iter:
            return M.suggest_params(optuna.trial.FixedTrial(saved["params"]), family)
    storage = f"sqlite:///{os.path.join(study_dir, 'study.db')}"
    study = optuna.load_study(study_name=None, storage=storage)
    trial = [t for t in study.trials if t.number == best_iter][0]
    return M.suggest_params(optuna.trial.FixedTrial(trial.params), family)
