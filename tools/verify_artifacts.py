"""Проверка сохранённых результатов без повторного обучения."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from musicrec.sources import sha256


def verify(root):
    checks = {}
    for dataset in ("amazon", "lastfm"):
        folder = root / dataset
        audit = json.loads((folder / "data_audit.json").read_text(encoding="utf-8"))
        split = json.loads((folder / "split_membership.json").read_text(encoding="utf-8"))
        train, validation, test = [set((row[0], row[1]) for row in split[name]) for name in ("train", "validation", "test")]
        assert not train & validation and not train & test and not validation & test
        counts = pd.DataFrame(list(train), columns=["user", "item"])
        assert counts.groupby("user").size().min() >= 5
        assert counts.groupby("item").size().min() >= 5
        if dataset == "amazon":
            assert max(row[2] for row in split["train"]) < min(row[2] for row in split["validation"])
            assert max(row[2] for row in split["validation"]) < min(row[2] for row in split["test"])
        metrics = pd.read_csv(folder / "metrics.csv")
        expected = {"popular", "content", "bpr", "itemknn"} | ({"svd"} if dataset == "amazon" else set())
        for model in expected:
            for k in (5, 10, 20):
                subset = metrics[(metrics.model == model) & (metrics.K == k) & (metrics.segment == "all")]
                assert {"precision", "recall", "map", "ndcg", "coverage", "text_ild"} <= set(subset.metric)
                ranking = subset[subset.metric.isin(["precision", "recall", "map", "ndcg"])]
                assert ranking.value.between(0, 1).all()
                assert (ranking.n_users == audit["test_evaluable_users"]).all()
                coverage = subset.loc[subset.metric == "coverage"].iloc[0]
                assert coverage.n_users == audit["train_users"]
        per_user = pd.read_csv(folder / "per_user_metrics.csv", dtype={"user_id": str})
        for (model, k), group in per_user.groupby(["model", "K"]):
            for metric in ("precision", "recall", "map", "ndcg"):
                published = metrics[(metrics.model == model) & (metrics.K == k) & (metrics.segment == "all") & (metrics.metric == metric)].value.iloc[0]
                assert np.isclose(published, group[metric].mean(), atol=1e-9, rtol=0)
        export = json.loads((folder / "recs.json").read_text(encoding="utf-8"))
        seen_pairs = train | validation
        for user in export["users"]:
            for recommendations in user["recommendations"].values():
                ids = [item["item_id"] for item in recommendations]
                assert len(ids) == len(set(ids))
                assert all((user["user_id"], item) not in seen_pairs for item in ids)
        log = json.loads((folder / "run_log.json").read_text(encoding="utf-8"))
        for filename, digest in log["deterministic_files_sha256"].items():
            assert sha256(folder / filename) == digest, filename
        checks[dataset] = {"status": "passed", "models": sorted(expected), "evaluation_users": audit["test_evaluable_users"],
                           "training_users": audit["train_users"], "checked_files": len(log["deterministic_files_sha256"])}
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "main")
    args = parser.parse_args()
    print(json.dumps(verify(args.results), ensure_ascii=False, indent=2))
