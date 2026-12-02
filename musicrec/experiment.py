"""Полный цикл: аудит данных -> валидация -> один финальный тест -> артефакты."""
from __future__ import annotations

import importlib.metadata
import json
import logging
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .features import prepare_training
from .metrics import bootstrap_interval, catalogue_metrics, ranking_metrics, tail_quota_rerank
from .models import create_model
from .sources import ensure_data, load_catalogue, sha256
from .split import make_partitions

LOG = logging.getLogger(__name__)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def relevant_sets(frame, explicit, threshold):
    frame = frame.loc[frame.rating >= threshold] if explicit else frame
    return {int(user): set(group.i.astype(int)) for user, group in frame.groupby("u", sort=True)}


def metric_arrays(recommendations, users, relevance, k):
    return pd.DataFrame([ranking_metrics(recommendations[u], relevance[u], k) for u in users], index=users)


def select_parameters(name, training, validation, config):
    rows = []
    users = np.array(sorted(validation), dtype=int)
    if not len(users):
        raise ValueError("В валидации нет оцениваемых пользователей")
    for factors in config["factors"]:
        model = create_model(name, factors, config["seed"], config["svd_epochs"], config["bpr_iterations"], config["neighbors"])
        model.fit(training)
        recommendations = model.recommend(users, 10)
        result = np.mean([ranking_metrics(row, validation[u], 10)["ndcg"] for u, row in zip(users, recommendations)])
        rows.append({"model": name, "factors": factors, "validation_ndcg_at_10": float(result), "users": len(users)})
        LOG.info("Валидация %s: factors=%s, NDCG@10=%.6f", name, factors, result)
    best = sorted(rows, key=lambda row: (-row["validation_ndcg_at_10"], row["factors"]))[0]["factors"]
    return best, rows


def run_dataset(name, config, data_root, output, evaluate, download, model_names, profile="full"):
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    sources = ensure_data(name, data_root, download)
    catalogue = load_catalogue(name, data_root)
    if profile == "smoke":
        # Только диагностика установки; результаты явно отделены от научного эксперимента.
        top_users = catalogue.events.groupby("user_id").size().sort_values(ascending=False, kind="stable").head(200).index
        catalogue.events = catalogue.events.loc[catalogue.events.user_id.isin(top_users)].copy()
    partitions = make_partitions(catalogue, config["min_interactions"], config["seed"])
    LOG.info("%s: train=%d, validation=%d, test=%d; users=%d, items=%d; sparsity=%.4f",
             name, len(partitions.train), len(partitions.validation), len(partitions.test),
             len(partitions.user_ids), len(partitions.item_ids), partitions.audit["train_sparsity"])
    training = prepare_training(catalogue, partitions, partitions.train, config["positive_threshold"])
    validation = relevant_sets(partitions.validation, catalogue.explicit, config["positive_threshold"])
    test = relevant_sets(partitions.test, catalogue.explicit, config["positive_threshold"])
    names = [model for model in model_names if catalogue.explicit or model != "svd"]
    final_data = prepare_training(catalogue, partitions, partitions.final_train(), config["positive_threshold"])
    all_users = np.arange(final_data.n_users)
    evaluation_users = np.array(sorted(test), dtype=int)
    if evaluate and not len(evaluation_users):
        raise ValueError("В тесте нет оцениваемых пользователей")
    history_sizes = final_data.seen.getnnz(axis=1)
    segment_cut = float(np.median(history_sizes))  # Только обучающие данные.
    segments = {"all": np.ones(len(evaluation_users), dtype=bool),
                "short": history_sizes[evaluation_users] <= segment_cut,
                "long": history_sizes[evaluation_users] > segment_cut}
    ranking_users = evaluation_users if len(evaluation_users) else all_users
    case_users = []
    for percentile in (0.25, 0.75):
        target = float(np.quantile(history_sizes[ranking_users], percentile))
        ordered = sorted(ranking_users, key=lambda user: (abs(history_sizes[user] - target), partitions.user_ids[user]))
        case_users.append(next(int(user) for user in ordered if int(user) not in case_users))
    rng = np.random.default_rng(config["seed"])
    sample_users = sorted(set(case_users) | set(int(u) for u in rng.choice(all_users, min(10, len(all_users)), replace=False)))
    outputs, predictions, rows, validation_rows, comparisons, timings, selected = {}, {}, [], [], [], {}, {}
    max_k = max(config["k"])
    pool_size = max(max_k, config["candidate_pool"])
    for model_name in names:
        factors = 50
        if evaluate and model_name in ("svd", "bpr"):
            factors, grid = select_parameters(model_name, training, validation, config)
            validation_rows.extend(dict(dataset=name, **row) for row in grid)
        selected[model_name] = factors if model_name in ("svd", "bpr") else None
        model = create_model(model_name, factors, config["seed"], config["svd_epochs"], config["bpr_iterations"], config["neighbors"])
        before_fit = time.perf_counter()
        model.fit(final_data)
        before_recommend = time.perf_counter()
        candidates = model.recommend(all_users, pool_size)
        finished_recommend = time.perf_counter()
        recommendations = candidates[:, :max_k]
        predictions[model_name] = recommendations
        timings[model_name] = {"fit_seconds": before_recommend - before_fit,
                               "recommend_seconds": finished_recommend - before_recommend}
        outputs[model_name] = candidates
        LOG.info("%s/%s: fit=%.2fs, recommend=%.2fs", name, model_name,
                 timings[model_name]["fit_seconds"], timings[model_name]["recommend_seconds"])

    # Дополнительный эксперимент выбирает модель заранее (BPR), а не по тесту.
    if evaluate and "bpr" in outputs:
        popularity = np.asarray(final_data.seen.sum(axis=0)).ravel()
        head = np.lexsort((np.arange(final_data.n_items), -popularity))[:max(1, int(np.ceil(0.2 * final_data.n_items)))]
        tail_mask = np.ones(final_data.n_items, dtype=bool)
        tail_mask[head] = False
        for quota in config["tail_quotas"]:
            if quota:
                # Для каждого K квота рассчитывается отдельно ниже.
                predictions[f"bpr_tail_{quota:.1f}"] = tail_quota_rerank(outputs["bpr"], tail_mask, max_k, quota)

    per_user_rows, cached_arrays = [], {}
    if evaluate:
        for model_name, recommendations in predictions.items():
            for k in config["k"]:
                current = (tail_quota_rerank(outputs["bpr"], tail_mask, k, float(model_name.rsplit("_", 1)[1]))
                           if model_name.startswith("bpr_tail_") else recommendations[:, :k])
                arrays = metric_arrays(current, evaluation_users, test, k)
                cached_arrays[model_name, k] = arrays
                for user, values in arrays.iterrows():
                    per_user_rows.append(dict(dataset=name, model=model_name, K=k, user_id=partitions.user_ids[user], **values.to_dict()))
                for segment, mask in segments.items():
                    for metric in arrays:
                        values = arrays[metric].to_numpy()[mask]
                        if not len(values):
                            continue
                        lower, upper = bootstrap_interval(values, config["seed"], config["bootstrap_samples"])
                        rows.append(dict(dataset=name, model=model_name, segment=segment, population="test_positive_users",
                                         metric=metric, K=k, value=float(values.mean()), ci_low=lower, ci_high=upper, n_users=len(values)))
                for metric, value in catalogue_metrics(current, final_data, k).items():
                    rows.append(dict(dataset=name, model=model_name, segment="all", population="all_train_users",
                                     metric=metric, K=k, value=value, ci_low=None, ci_high=None, n_users=final_data.n_users))
        if "popular" in predictions:
            for model_name in predictions:
                if model_name == "popular":
                    continue
                for k in config["k"]:
                    for metric in ("ndcg", "map"):
                        difference = (cached_arrays[model_name, k][metric] - cached_arrays["popular", k][metric]).to_numpy()
                        lower, upper = bootstrap_interval(difference, config["seed"], config["bootstrap_samples"])
                        comparisons.append(dict(dataset=name, model=model_name, baseline="popular", metric=metric, K=k,
                                                mean_difference=float(difference.mean()), ci_low=lower, ci_high=upper,
                                                n_users=len(difference)))
        pd.DataFrame(rows).to_csv(output / "metrics.csv", index=False, float_format="%.10f", encoding="utf-8")
        pd.DataFrame(per_user_rows).to_csv(output / "per_user_metrics.csv", index=False, float_format="%.10f", encoding="utf-8")
        pd.DataFrame(validation_rows, columns=["dataset", "model", "factors", "validation_ndcg_at_10", "users"]).to_csv(output / "validation.csv", index=False, float_format="%.10f")
        pd.DataFrame(comparisons).to_csv(output / "paired_comparisons.csv", index=False, float_format="%.10f")

    def item_record(item):
        original_title = str(final_data.items.iloc[item].title)
        return {"item_id": partitions.item_ids[item], "title": original_title or f"ASIN {partitions.item_ids[item]}",
                "title_available": bool(original_title),
                "categories": sorted(final_data.categories[item])}

    export = {"dataset": name, "profile": profile, "seed": config["seed"], "K": max_k, "users": []}
    for user in sample_users:
        export["users"].append({"user_id": partitions.user_ids[user], "train_interactions": int(history_sizes[user]),
                                "recommendations": {model: [item_record(i) for i in recs[user] if i >= 0]
                                                    for model, recs in predictions.items()}})
    write_json(output / "recs.json", export)
    cases = []
    if evaluate:
        for user in case_users:
            history = final_data.events.loc[final_data.events.u == user].sort_values(
                ["rating", "timestamp", "item_id"], ascending=[False, False, True], kind="stable").head(15)
            cases.append({"user_id": partitions.user_ids[user], "train_interactions": int(history_sizes[user]),
                          "segment": "short" if history_sizes[user] <= segment_cut else "long",
                          "history": [dict(item_record(row.i), rating=float(row.rating)) for row in history.itertuples()],
                          "test_relevant": [item_record(i) for i in sorted(test[user])],
                          "recommendations": {model: [dict(item_record(i), hit=i in test[user]) for i in recs[user, :10] if i >= 0]
                                              for model, recs in predictions.items() if not model.startswith("bpr_tail_")}})
        write_json(output / "cases.json", cases)
    splits = {stage: [(partitions.user_ids[row.u], partitions.item_ids[row.i], int(row.timestamp)) for row in frame.itertuples()]
              for stage, frame in (("train", partitions.train), ("validation", partitions.validation), ("test", partitions.test))}
    write_json(output / "split_membership.json", splits)
    audit = {**partitions.audit, "validation_evaluable_users": len(validation), "test_evaluable_users": len(test),
             "test_users_without_known_positive": int(partitions.test.u.nunique()) - len(test),
             "final_train_rows": len(final_data.events), "final_train_sparsity": 1 - len(final_data.events) / (final_data.n_users * final_data.n_items),
             "segment_cut_train_median": segment_cut, "feature_audit_validation": training.audit,
             "feature_audit_final": final_data.audit, "case_user_ids": [partitions.user_ids[u] for u in case_users]}
    write_json(output / "data_audit.json", audit)
    if evaluate:
        from .plots import make_figures
        make_figures(catalogue, final_data, pd.DataFrame(rows), pd.DataFrame(validation_rows), output)
    versions = {package: importlib.metadata.version(package) for package in (
        "numpy", "scipy", "pandas", "scikit-learn", "scikit-surprise", "implicit", "matplotlib")}
    hashes = {path.name: sha256(path) for path in sorted(output.glob("*")) if path.suffix in (".csv", ".json") and path.name != "run_log.json"}
    write_json(output / "run_log.json", {"dataset": name, "profile": profile, "config": config, "evaluate": evaluate,
                                        "models": names, "selected_factors": selected, "versions": versions,
                                        "python": platform.python_version(), "platform": platform.platform(), "sources": sources,
                                        "timings": timings, "elapsed_seconds": time.perf_counter() - started,
                                        "deterministic_files_sha256": hashes})
    return rows
