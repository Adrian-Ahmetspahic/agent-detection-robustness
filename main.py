"""Baseline for agent-vs-human session classification with a held-out evasion level.

Without --data this runs on synthetic sessions so the pipeline can be tested end to end.
Expected CSV columns: numeric feature columns, `label` (1 = agent, 0 = human),
and `evasion_level` (0-4 for agents, -1 for humans).
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def synthetic_sessions(n_agents=1500, n_humans=100, n_features=12, seed=0):
    """Agents drift toward the human distribution as the evasion level rises."""
    rng = np.random.default_rng(seed)
    levels = rng.integers(0, 5, n_agents)
    agents = rng.normal(loc=(2.0 - 0.45 * levels)[:, None], scale=1.0, size=(n_agents, n_features))
    humans = rng.normal(loc=0.0, scale=1.0, size=(n_humans, n_features))
    df = pd.DataFrame(np.vstack([agents, humans]), columns=[f"f{i}" for i in range(n_features)])
    df["label"] = np.r_[np.ones(n_agents, int), np.zeros(n_humans, int)]
    df["evasion_level"] = np.r_[levels, -np.ones(n_humans, int)]
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", help="CSV of sessions; synthetic data is used if omitted")
    p.add_argument("--holdout-level", type=int, default=4, help="evasion level kept out of training")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    df = pd.read_csv(args.data) if args.data else synthetic_sessions(seed=args.seed)
    features = [c for c in df.columns if c not in ("label", "evasion_level")]

    held = df[df.evasion_level == args.holdout_level]
    rest = df[df.evasion_level != args.holdout_level]
    train, test = train_test_split(rest, test_size=0.3, stratify=rest.label, random_state=args.seed)
    test = pd.concat([test, held])

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    model.fit(train[features], train.label)

    prob = model.predict_proba(test[features])[:, 1]
    pred = (prob >= 0.5).astype(int)
    print(f"train sessions: {len(train)}  test sessions: {len(test)}  held-out level: {args.holdout_level}")
    print(f"ROC-AUC: {roc_auc_score(test.label, prob):.3f}  F1: {f1_score(test.label, pred):.3f}")
    seen = (test.label == 1) & (test.evasion_level != args.holdout_level)
    unseen = test.evasion_level == args.holdout_level
    print(f"agent recall, seen levels: {recall_score(test.label[seen], pred[seen]):.3f}")
    print(f"agent recall, held-out level: {recall_score(test.label[unseen], pred[unseen]):.3f}")


if __name__ == "__main__":
    main()
