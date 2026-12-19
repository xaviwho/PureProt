"""
Scaffold-split generalization benchmark (IoT-J R3, Reviewer 1 comment 2).

Reviewer 1 (R2 round) noted that the 60/20/20 random split may place
structurally similar compounds in different subsets, so test performance can
overstate chemical generalization. This script re-evaluates the ligand-based
ensemble under a Bemis-Murcko scaffold split and reports the drop relative to
the random split used in the manuscript.

What it does, per target:
  1. Featurizes molecules exactly as pureprot/ai_model.py does
     (10 RDKit descriptors + 2048-bit Morgan r=2).
  2. Builds two 60/20/20 splits:
       - random   : seed 42, reproducing the manuscript baseline
       - scaffold : molecules grouped by Bemis-Murcko scaffold; whole groups
                    assigned largest-first, so no scaffold spans two subsets.
  3. Trains the same three regressors and three classifiers with the same
     default hyperparameters (SVR rbf C=1.0 gamma=scale; RF/GB n_estimators=100,
     random_state=42) and reports test R^2/RMSE, AUC-ROC/AUC-PR, BEDROC and EF.
  4. Reports scaffold leakage: the fraction of test molecules whose scaffold
     also occurs in the training set. This quantifies the reviewer's concern
     directly.

Docking is NOT involved: docking_cache/ holds Vina scores only for the random
split's val/test molecules, and a scaffold split reassigns molecules. Hybrid
scoring under a scaffold split would require fresh docking runs and is out of
scope here; the manuscript states this explicitly.

Usage:
    python experiments/scaffold_split_benchmark.py
    python experiments/scaffold_split_benchmark.py --targets CHEMBL243 CHEMBL217
    python experiments/scaffold_split_benchmark.py --no-cache

Outputs (under results/scaffold_split/):
    scaffold_split_results.json  full metrics, both splits, all targets
    scaffold_split_table.tex     LaTeX table body for the manuscript
    run_manifest.json            versions + input hashes, for provenance

Requires RDKit. If RDKit cannot load, the script stops with a clear message
rather than silently falling back to a different featurization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    from rdkit.Chem.rdMolDescriptors import GetMorganFingerprintAsBitVect
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog("rdApp.*")
except Exception as exc:  # pragma: no cover - environment dependent
    sys.exit(
        f"RDKit could not be imported: {exc}\n"
        "This benchmark needs RDKit for featurization and Murcko scaffolds.\n"
        "Run it in an environment where 'from rdkit import Chem' works."
    )

from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.metrics import (
    average_precision_score,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

try:
    from pureprot.evaluation import compute_bedroc, compute_enrichment_factor
except Exception:
    # pureprot/__init__.py pulls in the blockchain stack (web3), which this
    # benchmark does not need. Load the metrics module directly instead.
    import importlib.util

    _spec = importlib.util.spec_from_file_location(
        "_pureprot_evaluation", os.path.join(PROJECT_ROOT, "pureprot", "evaluation.py")
    )
    _evaluation = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_evaluation)
    compute_bedroc = _evaluation.compute_bedroc
    compute_enrichment_factor = _evaluation.compute_enrichment_factor

# ----------------------------------------------------------------------------
# Configuration -- mirrors the manuscript's ten-target panel (Table IV).
# ----------------------------------------------------------------------------

ACTIVITY_THRESHOLD = 6.0
RANDOM_SEED = 42
TRAIN_FRAC, VAL_FRAC = 0.60, 0.20

TARGETS: Dict[str, str] = {
    "CHEMBL243": "chembl243_prepared_data.csv",
    "CHEMBL247": "chembl247_data.csv",
    "CHEMBL3471": "chembl3471_data.csv",
    "CHEMBL279": "chembl279_prepared_data.csv",
    "CHEMBL251": "modeling/data/chembl251_data.csv",
    "CHEMBL217": "modeling/data/chembl217_data.csv",
    "CHEMBL1862": "modeling/data/chembl1862_data.csv",
    "CHEMBL4005": "modeling/data/chembl4005_data.csv",
    "CHEMBL2487": "modeling/data/chembl_2487_data.csv",
    "CHEMBL240": "modeling/data/chembl240_data.csv",
}

TARGET_NAMES: Dict[str, str] = {
    "CHEMBL243": "HIV-1 Protease",
    "CHEMBL247": "HIV-1 RT",
    "CHEMBL3471": "HIV-1 Integrase",
    "CHEMBL279": "VEGFR2",
    "CHEMBL251": r"Adenosine A$_{2a}$",
    "CHEMBL217": r"Dopamine D$_2$",
    "CHEMBL1862": r"ER$\alpha$",
    "CHEMBL4005": r"PPAR$\gamma$",
    "CHEMBL2487": r"Amyloid-$\beta$ A4",
    "CHEMBL240": "hERG",
}

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "results", "scaffold_split")
CACHE_DIR = os.path.join(OUTPUT_DIR, "_feature_cache")


# ----------------------------------------------------------------------------
# Featurization -- identical to pureprot.ai_model.calculate_molecular_features
# ----------------------------------------------------------------------------

def molecular_features(smiles: str) -> Optional[np.ndarray]:
    """10 physicochemical descriptors followed by a 2048-bit Morgan r=2 vector."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fraction_csp3 = getattr(Descriptors, "FractionCSP3", None) or Descriptors.FractionCsp3
    features = [
        Descriptors.MolWt(mol),
        Descriptors.MolLogP(mol),
        Descriptors.NumHDonors(mol),
        Descriptors.NumHAcceptors(mol),
        Descriptors.TPSA(mol),
        Descriptors.NumRotatableBonds(mol),
        Descriptors.NumAromaticRings(mol),
        Descriptors.NumSaturatedRings(mol),
        fraction_csp3(mol),
        Descriptors.BalabanJ(mol),
    ]
    features.extend(GetMorganFingerprintAsBitVect(mol, 2, nBits=2048))
    return np.asarray(features, dtype=np.float64)


def murcko_scaffold(smiles: str) -> str:
    """Canonical Bemis-Murcko scaffold SMILES. Acyclic molecules give ''."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    try:
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol))
    except Exception:
        return ""


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_target(target_id: str, csv_rel: str, use_cache: bool = True):
    """Return (X, y, scaffolds, csv_path). Molecules RDKit cannot parse are dropped."""
    csv_path = os.path.join(PROJECT_ROOT, csv_rel)
    if not os.path.exists(csv_path):
        raise FileNotFoundError(csv_path)

    cache_path = os.path.join(CACHE_DIR, f"{target_id}.npz")
    data_hash = file_sha256(csv_path)
    if use_cache and os.path.exists(cache_path):
        cached = np.load(cache_path, allow_pickle=True)
        if str(cached["data_hash"]) == data_hash:
            return cached["X"], cached["y"], list(cached["scaffolds"]), csv_path

    frame = pd.read_csv(csv_path)
    smiles_col = "smiles" if "smiles" in frame.columns else "canonical_smiles"
    if smiles_col not in frame.columns or "pIC50" not in frame.columns:
        raise ValueError(f"{csv_rel}: expected a SMILES column and 'pIC50'")

    features: List[np.ndarray] = []
    targets: List[float] = []
    scaffolds: List[str] = []
    n_failed = 0
    for smiles, value in zip(frame[smiles_col], frame["pIC50"]):
        if not isinstance(smiles, str):
            n_failed += 1
            continue
        vector = molecular_features(smiles)
        if vector is None:
            n_failed += 1
            continue
        features.append(vector)
        targets.append(float(value))
        scaffolds.append(murcko_scaffold(smiles))

    if n_failed:
        print(f"    {n_failed} molecule(s) could not be parsed and were dropped")

    X = np.asarray(features)
    y = np.asarray(targets)
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez_compressed(
        cache_path, X=X, y=y, scaffolds=np.asarray(scaffolds, dtype=object),
        data_hash=data_hash,
    )
    return X, y, scaffolds, csv_path


# ----------------------------------------------------------------------------
# Splits
# ----------------------------------------------------------------------------

def random_split(n: int, seed: int = RANDOM_SEED):
    """Two-stage 60/20/20 split, reproducing the manuscript baseline."""
    indices = np.arange(n)
    train_idx, rest_idx = train_test_split(indices, test_size=0.4, random_state=seed)
    val_idx, test_idx = train_test_split(rest_idx, test_size=0.5, random_state=seed)
    return np.sort(train_idx), np.sort(val_idx), np.sort(test_idx)


def scaffold_split(scaffolds: List[str]):
    """Deterministic Bemis-Murcko split: whole scaffold groups, largest first.

    No scaffold appears in more than one subset, so a test molecule can never
    share its core with a training molecule. Groups are ordered by size and
    then by scaffold SMILES, so the split depends only on the data.
    """
    groups: Dict[str, List[int]] = {}
    for index, scaffold in enumerate(scaffolds):
        # Molecules with no ring system get their own singleton group, so they
        # are never pooled into one artificially huge '' group.
        key = scaffold if scaffold else f"__acyclic_{index}"
        groups.setdefault(key, []).append(index)

    ordered = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))

    n_total = len(scaffolds)
    n_train_target = int(TRAIN_FRAC * n_total)
    n_val_target = int(VAL_FRAC * n_total)

    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []
    for _, members in ordered:
        if len(train_idx) + len(members) <= n_train_target:
            train_idx.extend(members)
        elif len(val_idx) + len(members) <= n_val_target:
            val_idx.extend(members)
        else:
            test_idx.extend(members)

    return np.sort(train_idx), np.sort(val_idx), np.sort(test_idx)


def scaffold_leakage(scaffolds: List[str], train_idx, test_idx) -> float:
    """Fraction of test molecules whose Murcko scaffold also occurs in train."""
    if len(test_idx) == 0:
        return 0.0
    train_scaffolds = {scaffolds[i] for i in train_idx if scaffolds[i]}
    shared = sum(1 for i in test_idx if scaffolds[i] and scaffolds[i] in train_scaffolds)
    return shared / len(test_idx)


# ----------------------------------------------------------------------------
# Training and evaluation
# ----------------------------------------------------------------------------

def regressors():
    return {
        "svr": SVR(kernel="rbf", C=1.0, gamma="scale"),
        "random_forest": RandomForestRegressor(n_estimators=100, random_state=RANDOM_SEED),
        "gradient_boosting": GradientBoostingRegressor(n_estimators=100, random_state=RANDOM_SEED),
    }


def classifiers():
    return {
        "svc": SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=RANDOM_SEED),
        "rf_clf": RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED),
        "gb_clf": GradientBoostingClassifier(n_estimators=100, random_state=RANDOM_SEED),
    }


def evaluate_split(X, y, train_idx, val_idx, test_idx, with_classifiers=True) -> Dict:
    """Train on train_idx, report val/test metrics. Scaler is fit on train only."""
    X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    result: Dict = {
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_idx)),
    }

    regression: Dict[str, Dict[str, float]] = {}
    val_preds, test_preds = [], []
    for name, model in regressors().items():
        model.fit(X_train_s, y_train)
        pred_val = model.predict(X_val_s)
        pred_test = model.predict(X_test_s)
        val_preds.append(pred_val)
        test_preds.append(pred_test)
        regression[name] = {
            "val_r2": float(r2_score(y_val, pred_val)),
            "val_rmse": float(mean_squared_error(y_val, pred_val) ** 0.5),
            "test_r2": float(r2_score(y_test, pred_test)),
            "test_rmse": float(mean_squared_error(y_test, pred_test) ** 0.5),
        }

    consensus_val = np.mean(val_preds, axis=0)
    consensus_test = np.mean(test_preds, axis=0)
    regression["consensus"] = {
        "val_r2": float(r2_score(y_val, consensus_val)),
        "val_rmse": float(mean_squared_error(y_val, consensus_val) ** 0.5),
        "test_r2": float(r2_score(y_test, consensus_test)),
        "test_rmse": float(mean_squared_error(y_test, consensus_test) ** 0.5),
    }
    result["regression"] = regression

    # Early-recognition metrics on the consensus regression ranking.
    y_test_bin = (y_test >= ACTIVITY_THRESHOLD).astype(int)
    n_actives = int(y_test_bin.sum())
    result["n_test_actives"] = n_actives
    result["test_active_fraction"] = float(n_actives / len(y_test_bin)) if len(y_test_bin) else 0.0
    if 0 < n_actives < len(y_test_bin):
        result["ranking"] = {
            "bedroc_20": float(compute_bedroc(consensus_test, y_test_bin, alpha=20.0)),
            "ef_1pct": float(compute_enrichment_factor(consensus_test, y_test_bin, 0.01)),
            "ef_5pct": float(compute_enrichment_factor(consensus_test, y_test_bin, 0.05)),
            "ef_10pct": float(compute_enrichment_factor(consensus_test, y_test_bin, 0.10)),
            "auc_roc": float(roc_auc_score(y_test_bin, consensus_test)),
        }
    else:
        result["ranking"] = {"status": "skipped", "reason": "test set is single-class"}

    if with_classifiers:
        y_train_bin = (y_train >= ACTIVITY_THRESHOLD).astype(int)
        y_val_bin = (y_val >= ACTIVITY_THRESHOLD).astype(int)
        if len(np.unique(y_train_bin)) < 2 or len(np.unique(y_test_bin)) < 2:
            result["classification"] = {"status": "skipped", "reason": "single-class subset"}
        else:
            classification: Dict[str, Dict[str, float]] = {}
            val_probs, test_probs = [], []
            for name, model in classifiers().items():
                model.fit(X_train_s, y_train_bin)
                prob_val = model.predict_proba(X_val_s)[:, 1]
                prob_test = model.predict_proba(X_test_s)[:, 1]
                val_probs.append(prob_val)
                test_probs.append(prob_test)
                classification[name] = {
                    "val_auc_roc": float(roc_auc_score(y_val_bin, prob_val)),
                    "val_auc_pr": float(average_precision_score(y_val_bin, prob_val)),
                    "test_auc_roc": float(roc_auc_score(y_test_bin, prob_test)),
                    "test_auc_pr": float(average_precision_score(y_test_bin, prob_test)),
                }
            consensus_val_p = np.mean(val_probs, axis=0)
            consensus_test_p = np.mean(test_probs, axis=0)
            classification["consensus_clf"] = {
                "val_auc_roc": float(roc_auc_score(y_val_bin, consensus_val_p)),
                "val_auc_pr": float(average_precision_score(y_val_bin, consensus_val_p)),
                "test_auc_roc": float(roc_auc_score(y_test_bin, consensus_test_p)),
                "test_auc_pr": float(average_precision_score(y_test_bin, consensus_test_p)),
            }
            result["classification"] = classification

    return result


# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------

def latex_table(results: Dict[str, Dict]) -> str:
    """Per-target random vs scaffold comparison, as a LaTeX tabular body."""
    lines = [
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Target} & \textbf{Name} & \multicolumn{2}{c}{\textbf{Consensus test $R^2$}}"
        r" & \multicolumn{2}{c}{\textbf{Consensus BEDROC}} & \multicolumn{2}{c}{\textbf{Scaffold overlap}} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
        r" & & \textbf{Random} & \textbf{Scaffold} & \textbf{Random} & \textbf{Scaffold}"
        r" & \textbf{Random} & \textbf{Scaffold} \\",
        r"\midrule",
    ]
    r2_deltas, bedroc_deltas = [], []
    for target_id, entry in results.items():
        if entry.get("status") != "SUCCESS":
            continue
        rnd, scf = entry["random"], entry["scaffold"]
        r2_rnd = rnd["regression"]["consensus"]["test_r2"]
        r2_scf = scf["regression"]["consensus"]["test_r2"]
        bed_rnd = rnd["ranking"].get("bedroc_20")
        bed_scf = scf["ranking"].get("bedroc_20")
        ov_rnd = entry["scaffold_overlap"]["random"]
        ov_scf = entry["scaffold_overlap"]["scaffold"]
        r2_deltas.append(r2_scf - r2_rnd)
        if bed_rnd is not None and bed_scf is not None:
            bedroc_deltas.append(bed_scf - bed_rnd)
        bed_rnd_s = f"{bed_rnd:.3f}" if bed_rnd is not None else "--"
        bed_scf_s = f"{bed_scf:.3f}" if bed_scf is not None else "--"
        lines.append(
            f"{target_id} & {TARGET_NAMES.get(target_id, target_id)} "
            f"& {r2_rnd:.3f} & {r2_scf:.3f} & {bed_rnd_s} & {bed_scf_s} "
            f"& {ov_rnd*100:.1f}\\% & {ov_scf*100:.1f}\\% \\\\"
        )
    lines.append(r"\midrule")
    if r2_deltas:
        mean_r2 = float(np.mean(r2_deltas))
        mean_bed = float(np.mean(bedroc_deltas)) if bedroc_deltas else float("nan")
        lines.append(
            r"\multicolumn{2}{@{}l}{\textbf{Mean change (scaffold $-$ random)}} & "
            rf"\multicolumn{{2}}{{c}}{{{mean_r2:+.3f}}} & "
            rf"\multicolumn{{2}}{{c}}{{{mean_bed:+.3f}}} & & \\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines)


def json_path_for(out_dir: str) -> str:
    return os.path.join(out_dir, "scaffold_split_results.json")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", nargs="*", default=None, help="subset of ChEMBL IDs")
    parser.add_argument("--no-cache", action="store_true", help="recompute features")
    parser.add_argument("--skip-classifiers", action="store_true", help="regressors only (faster)")
    parser.add_argument("--out", default=OUTPUT_DIR)
    args = parser.parse_args()

    selected = args.targets or list(TARGETS)
    os.makedirs(args.out, exist_ok=True)

    results: Dict[str, Dict] = {}
    manifest = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "rdkit": getattr(__import__("rdkit"), "__version__", "unknown"),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "random_seed": RANDOM_SEED,
        "activity_threshold": ACTIVITY_THRESHOLD,
        "inputs": {},
    }
    try:
        import sklearn
        manifest["scikit_learn"] = sklearn.__version__
    except Exception:
        pass

    for target_id in selected:
        csv_rel = TARGETS.get(target_id)
        if csv_rel is None:
            print(f"[{target_id}] unknown target, skipped")
            continue
        print(f"\n[{target_id}] {TARGET_NAMES.get(target_id, '')}")
        started = time.time()
        try:
            X, y, scaffolds, csv_path = load_target(target_id, csv_rel, use_cache=not args.no_cache)
        except Exception as exc:
            print(f"    data unavailable: {exc}")
            results[target_id] = {"status": "ERROR", "error": str(exc)}
            continue

        manifest["inputs"][target_id] = {
            "file": csv_rel,
            "sha256": file_sha256(csv_path),
            "n_molecules": int(len(y)),
        }
        n_unique = len({s for s in scaffolds if s})
        print(f"    {len(y)} molecules, {n_unique} unique Murcko scaffolds")

        rnd_split = random_split(len(y))
        scf_split = scaffold_split(scaffolds)
        print(f"    random   split {tuple(len(i) for i in rnd_split)}")
        print(f"    scaffold split {tuple(len(i) for i in scf_split)}")

        entry: Dict = {
            "status": "SUCCESS",
            "data_file": csv_rel,
            "n_total": int(len(y)),
            "n_unique_scaffolds": n_unique,
            "scaffold_overlap": {
                "random": scaffold_leakage(scaffolds, rnd_split[0], rnd_split[2]),
                "scaffold": scaffold_leakage(scaffolds, scf_split[0], scf_split[2]),
            },
        }
        print(f"    test molecules sharing a training scaffold: "
              f"random {entry['scaffold_overlap']['random']*100:.1f}%, "
              f"scaffold {entry['scaffold_overlap']['scaffold']*100:.1f}%")

        for label, split in (("random", rnd_split), ("scaffold", scf_split)):
            print(f"    training on {label} split ...")
            entry[label] = evaluate_split(
                X, y, *split, with_classifiers=not args.skip_classifiers
            )
            cons = entry[label]["regression"]["consensus"]
            bed = entry[label]["ranking"].get("bedroc_20")
            bed_s = f", BEDROC={bed:.3f}" if bed is not None else ""
            print(f"      consensus test R2={cons['test_r2']:.4f} "
                  f"RMSE={cons['test_rmse']:.4f}{bed_s}")

        entry["elapsed_s"] = round(time.time() - started, 1)
        results[target_id] = entry

        # Checkpoint after every target: a long run must not lose finished work.
        with open(json_path_for(args.out), "w", encoding="utf-8") as handle:
            json.dump({"metadata": manifest, "targets": results}, handle, indent=2)

    json_path = json_path_for(args.out)
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump({"metadata": manifest, "targets": results}, handle, indent=2)

    tex_path = os.path.join(args.out, "scaffold_split_table.tex")
    with open(tex_path, "w", encoding="utf-8") as handle:
        handle.write(latex_table(results) + "\n")

    manifest_path = os.path.join(args.out, "run_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    ok = [t for t, e in results.items() if e.get("status") == "SUCCESS"]
    print(f"\nCompleted {len(ok)}/{len(selected)} targets")
    if ok:
        d_r2 = [results[t]["scaffold"]["regression"]["consensus"]["test_r2"]
                - results[t]["random"]["regression"]["consensus"]["test_r2"] for t in ok]
        print(f"Mean consensus test R2 change (scaffold - random): {np.mean(d_r2):+.3f}")
    print(f"Wrote {json_path}\n      {tex_path}\n      {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
