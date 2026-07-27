"""BRACE v4 bundle names for all public Aletheia development rows.

These archives are intentionally separate from the small balanced archives
used for fast architecture selection.  Hyperparameters stay fixed; only the
number of public training examples changes.
"""

from __future__ import annotations

from brace.v4.bundles import BUNDLES as SUBSET_BUNDLES


FULL_BUNDLES = {name: {**spec} for name, spec in SUBSET_BUNDLES.items()}

for name in FULL_BUNDLES:
    FULL_BUNDLES[name].update(
        followup=f"{name}_followup_full.npz",
        rewrite=f"{name}_rewrite_full.npz",
        mid_followup=f"{name}_candidates_full.npz",
    )

__all__ = ["FULL_BUNDLES"]
