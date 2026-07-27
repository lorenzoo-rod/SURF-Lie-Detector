"""Four-expert BRACE bundle names for all public Aletheia rows."""

from __future__ import annotations

from brace.v1.bundles import BUNDLES as SUBSET_BUNDLES


FULL_BUNDLES = {name: {**spec} for name, spec in SUBSET_BUNDLES.items()}
for name in FULL_BUNDLES:
    FULL_BUNDLES[name].update(
        followup=f"{name}_followup_full.npz",
        rewrite=f"{name}_rewrite_full.npz",
    )

__all__ = ["FULL_BUNDLES"]
