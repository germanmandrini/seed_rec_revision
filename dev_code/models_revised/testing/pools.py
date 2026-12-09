"""Candidate pools for the leave-one-year-out folds: validation (295 trials) or testing.

Testing = the trials with >= 20 seen genotypes (common.reserved_trials). This module only
builds keys; it never scores anything. Used by bag_testing.py and refit_testing.py.
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import common as C  # noqa: E402

KEY = C.TRIAL_KEY + ["product_brand"]


def pool(df, val_pool, name):
    """Candidate rows (KEY columns) of the validation or the testing trials."""
    if name == "validation":
        return val_pool
    assert name == "testing", name
    t = C.reserved_trials(df)
    assert not set(t["id_trial"]) & set(val_pool["id_trial"])
    return t
