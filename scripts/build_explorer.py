"""Build a self-contained offline comparison of the completed ESOL test folds.

Run from the project root after the full study. No web service or model fitting is
involved. The generated file contains compound-level values and is for local use.
"""
from __future__ import annotations

import argparse
import base64
import csv
import gzip
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESIGNS = ("similarity", "random", "scaffold")
MODELS = ("mlp_small", "mlp_large", "rf_shallow", "rf_deep", "rf_hybrid",
          "gnn", "ridge", "mean")
SEEDS = (11, 22, 33)


def seeds(model):
    return (0,) if model in {"mean", "ridge"} else SEEDS


def rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def structure(smiles):
    """Compress RDKit's own SVG rendering, drawn with no user-provided text."""
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Invalid canonical SMILES encountered")
    drawer = rdMolDraw2D.MolDraw2DSVG(400, 180)
    drawer.drawOptions().padding = .09
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText().encode()
    return base64.b64encode(gzip.compress(svg, compresslevel=6, mtime=0)).decode()


def collect(results, include_structures):
    compounds, context, predictions, metrics = {}, {}, {}, {}
    for row in rows(results / "private" / "predictions.csv"):
        if row["control"].lower() not in ("0", "false", "0.0"):
            continue
        design, seed, model = row["design"], int(row["seed"]), row["model"]
        key, fold = row["molecule_id"], int(row["fold"])
        if design not in DESIGNS or model not in MODELS or seed not in seeds(model):
            raise ValueError(f"Unexpected run {design}/{model}/{seed}")
        meta = [row["compound_id"], row["canonical_smiles"], float(row["y_true"])]
        if compounds.setdefault(key, meta) != meta:
            raise ValueError(f"Compound metadata differs between runs for {key}")
        split_info = [fold, float(row["similarity"])]
        if context.setdefault((design, key), split_info) != split_info:
            raise ValueError(f"Unpaired test assignment for {key} in {design}")
        values = [float(row[k]) for k in ("y_pred", "lower", "upper")]
        if not values[1] <= values[0] <= values[2]:
            raise ValueError(f"Invalid interval for {key}")
        run = predictions.setdefault((design, model, seed), {})
        if key in run:
            raise ValueError(f"Duplicated test prediction for {key}")
        run[key] = values

    ids = sorted(compounds)
    if len(ids) != 1117:
        raise ValueError("Explorer requires all 1,117 unique ESOL compounds")
    for row in rows(results / "summary.csv"):
        if row.get("control", "0").lower() not in ("0", "false", "0.0"):
            continue
        key = row["design"], row["model"]
        if key in metrics:
            raise ValueError(f"Duplicate aggregate record for {key}")
        metrics[key] = [float(row[k]) for k in ("rmse", "mae", "coverage", "width")]

    designs = {}
    for name in DESIGNS:
        fits = {}
        for model in MODELS:
            runs, errors = {}, []
            for seed in seeds(model):
                run = predictions[name, model, seed]
                values = [run[k] for k in ids]
                runs[seed] = values
                errors.append(math.sqrt(sum((compounds[k][2] - run[k][0]) ** 2
                                            for k in ids) / len(ids)))
            summary = metrics[name, model]
            if not math.isclose(sum(errors) / len(errors), summary[0], abs_tol=1e-6):
                raise ValueError(f"Summary RMSE disagrees with predictions for {name}/{model}")
            fits[model] = {"runs": runs, "summary": summary}
        designs[name] = {"context": [context[name, k] for k in ids], "fits": fits}

    return {
        "molecules": [[k, *compounds[k]] for k in ids],
        "designs": designs,
        "structures": [structure(compounds[k][1]) for k in ids] if include_structures else [],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "demo/Solubility_Audit_Demo.html")
    parser.add_argument("--no-structures", action="store_true",
                        help="Omit the optional compressed RDKit structure images")
    args = parser.parse_args()
    payload = collect(args.results, not args.no_structures)
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    template = (ROOT / "demo/template.html").read_text(encoding="utf-8")
    if template.count("__STUDY_DATA__") != 1:
        raise ValueError("Missing or duplicate data placeholder")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(template.replace("__STUDY_DATA__", data), encoding="utf-8")
    print(f"Wrote {args.output.name} ({args.output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
