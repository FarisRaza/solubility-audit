"""Post hoc diagnostic. Delete one molecule or one component from scoring, with no refit."""
from pathlib import Path
import numpy as np
import pandas as pd


def delete_one_group(wide, groups):
    """Each column is one (network, seed). Each row holds squared errors for one ID."""
    by_group = wide.groupby(groups)
    size = by_group.size()
    remaining = len(wide) - size
    if remaining.min() < 1:
        raise ValueError("At least two distinct groups are required")
    totals = by_group.sum()
    rmse = np.sqrt((wide.sum() - totals).div(remaining, axis=0).clip(lower=0))
    diff = (rmse["mlp_small"] - rmse["mlp_large"]).mean(axis=1)
    return pd.DataFrame({"n_removed": size, "n_scored": remaining, "gain": diff})


def main():
    rows = pd.read_csv("results/private/predictions.csv")
    rows = rows[(rows.design == "similarity") & (rows.control == 0)
                & rows.model.isin(["mlp_small", "mlp_large"])].copy()
    rows["sq"] = (rows.y_pred - rows.y_true) ** 2
    wide = rows.pivot(index="molecule_id", columns=["model", "seed"], values="sq")
    if wide.shape != (1117, 6) or wide.isna().any().any():
        raise ValueError("Expected six paired predictions per molecule")
    group_id = rows.groupby("molecule_id").group_id
    if group_id.nunique().max() > 1:
        raise ValueError("Seed or model changed a molecule's component")
    out = Path("results")
    for name, groups in [("component", group_id.first().astype(int)),
                         ("molecule", wide.index.to_series())]:
        data = delete_one_group(wide, groups)
        data.to_csv(out / f"omit_one_{name}.csv")
        print(f"Omit one {name} at a time. Gain range {data.gain.min():.6f} to {data.gain.max():.6f}")


if __name__ == "__main__":
    main()
