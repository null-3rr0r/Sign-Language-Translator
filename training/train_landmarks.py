"""Train the landmark classifier.

    python training/train_landmarks.py                      # one split by person
    python training/train_landmarks.py --cv 5               # every person tested once (more reliable)
    python training/train_landmarks.py --cv 5 --features coords   # same, without the extra features (comparison)
    python training/train_landmarks.py --holdout MENDELEY   # test on a whole other dataset

--cv N: grouped N-fold cross-validation by person/session. Prints one accuracy per
fold and a per-letter report built from all out-of-fold predictions, so every letter
is judged on people the model did not train on.

--holdout TAG: train on every other dataset, test on TAG (the most honest estimate
of real-world accuracy once you have several datasets).

Output: models/landmark_mlp.joblib  (retrained on ALL data after evaluation)
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.landmark_features import featurize  # noqa: E402

SEED = 42
rng = np.random.default_rng(SEED)

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default=str(ROOT / "datasets" / "landmarks.csv"))
ap.add_argument("--holdout", default=None, help="dataset TAG to use as the test set")
ap.add_argument("--cv", type=int, default=0, help="grouped k-fold by person/session (e.g. 5)")
ap.add_argument("--features", choices=["coords", "coords_dist"], default="coords_dist",
                help="coords = 63 landmark coordinates; coords_dist = coordinates + pairwise distances")
ap.add_argument("--model-out", default=str(ROOT / "models" / "landmark_mlp.joblib"))
args = ap.parse_args()

df = pd.read_csv(args.csv, dtype={"session": str})
X = df.iloc[:, 2:].to_numpy(dtype=np.float32)
y = df["label"].astype(str).to_numpy()
sessions = df["session"].to_numpy()
sources = np.array([s.split("_")[0] for s in sessions])

# scikit-learn 1.6.x crashes on string labels + early_stopping, so train on integer ids.
le = LabelEncoder().fit(y)
yi = le.transform(y)

prep = featurize if args.features == "coords_dist" else (lambda a: a)

print(f"{len(df)} samples, {len(np.unique(y))} classes, {len(np.unique(sessions))} sessions | features: {args.features}")
print("per source:", dict(pd.Series(sources).value_counts()))
counts = pd.Series(y).value_counts()
if counts.min() < 100:
    print(f"WARNING: weakest classes have few samples: {dict(counts[counts < 100])}")


def augment(X, copies=3):
    """Small random in-plane rotation, scale and jitter (applied to the 63 coordinates)."""
    out = [X]
    for _ in range(copies):
        pts = X.reshape(-1, 21, 3).copy()
        ang = np.deg2rad(rng.uniform(-10, 10, size=(len(pts), 1)))
        c, s = np.cos(ang), np.sin(ang)
        x, yy = pts[:, :, 0].copy(), pts[:, :, 1].copy()
        pts[:, :, 0] = c * x - s * yy
        pts[:, :, 1] = s * x + c * yy
        pts *= rng.uniform(0.92, 1.08, size=(len(pts), 1, 1))
        pts += rng.normal(0, 0.015, size=pts.shape)
        out.append(pts.reshape(len(pts), -1))
    return np.vstack(out)


def fit(Xtr, ytr):
    clf = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300,
                        early_stopping=True, random_state=SEED)
    clf.fit(prep(augment(Xtr)), np.tile(ytr, 4))  # original + 3 augmented copies
    return clf


def predict(clf, Xte):
    return le.inverse_transform(clf.predict(prep(Xte)))


def report(y_true, pred, title):
    print(f"\n{title}: {(pred == y_true).mean() * 100:.2f}%\n")
    print(classification_report(y_true, pred, zero_division=0))
    labels = sorted(np.unique(np.concatenate([y_true, pred])))
    cm = confusion_matrix(y_true, pred, labels=labels)
    off = sorted(((labels[i], labels[j], int(cm[i, j]))
                  for i in range(len(labels)) for j in range(len(labels))
                  if i != j and cm[i, j] > 0), key=lambda t: -t[2])
    print("Most common confusions (true, predicted, count):", off[:12])


if args.cv:
    n_groups = len(np.unique(sessions))
    if args.cv > n_groups:
        raise SystemExit(f"--cv {args.cv} needs at least that many sessions; found {n_groups}")
    oof = np.empty(len(y), dtype=object)
    accs = []
    for k, (tr, te) in enumerate(GroupKFold(n_splits=args.cv).split(X, yi, sessions), 1):
        clf = fit(X[tr], yi[tr])
        oof[te] = predict(clf, X[te])
        accs.append((oof[te] == y[te]).mean())
        held = sorted(set(sessions[te]))
        print(f"fold {k}/{args.cv}: {accs[-1] * 100:.2f}%  (held out: {', '.join(held)})")
    print(f"\nMean fold accuracy: {np.mean(accs) * 100:.2f}%  (min {min(accs) * 100:.2f}%, max {max(accs) * 100:.2f}%)")
    report(y, oof.astype(str), "Out-of-fold accuracy, every person tested once")
else:
    if args.holdout:
        te = np.where(sources == args.holdout)[0]
        tr = np.where(sources != args.holdout)[0]
        if len(te) == 0 or len(tr) == 0:
            raise SystemExit(f"--holdout {args.holdout}: need data from it AND from other sources. "
                             f"Sources found: {sorted(set(sources))}")
        print(f"\nSplit: train on {sorted(set(sources[tr]))}, test on {args.holdout}")
    elif len(np.unique(sessions)) >= 3:
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED).split(X, y, sessions))
        print("\nSplit: by session (person / frame chunk)")
    else:
        tr, te = train_test_split(np.arange(len(X)), test_size=0.25, random_state=SEED, stratify=y)
        print("\nWARNING: <3 sessions, using a random split. Scores will be optimistic.")
    clf = fit(X[tr], yi[tr])
    report(y[te], predict(clf, X[te]), "Held-out accuracy")

final = fit(X, yi)
Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
# Bundle: classes[i] is the letter for column i of final.predict_proba()
joblib.dump({"model": final,
             "classes": [str(le.classes_[c]) for c in final.classes_],
             "features": args.features}, args.model_out)
print(f"\nSaved {args.model_out}")
