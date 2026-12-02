"""Бинарная релевантность; AP@K нормируется на min(K, |R_u|)."""
from __future__ import annotations

import numpy as np


def ranking_metrics(recommended, relevant, k):
    if k <= 0:
        raise ValueError("K должен быть положительным")
    relevant = set(relevant)
    # Дубли не могут приносить повторное попадание, но занимают позицию.
    encountered, hits = set(), np.zeros(k, dtype=float)
    for position, item in enumerate(recommended[:k]):
        hits[position] = item >= 0 and item in relevant and item not in encountered
        encountered.add(item)
    count = len(relevant)
    precision = float(hits.sum() / k)
    if not count:
        return {"precision": precision, "recall": 0.0, "map": 0.0, "ndcg": 0.0}
    positions = np.arange(1, k + 1)
    weights = 1.0 / np.log2(positions + 1)
    return {"precision": precision, "recall": float(hits.sum() / count),
            "map": float(np.sum(hits * np.cumsum(hits) / positions) / min(count, k)),
            "ndcg": float(np.sum(hits * weights) / weights[:min(count, k)].sum())}


def bootstrap_interval(values, seed=73, samples=2000):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None, None
    generator = np.random.default_rng(seed)
    means = np.empty(samples)
    # Ограничиваем пиковую память при большом числе пользователей.
    for offset in range(0, samples, 100):
        n = min(100, samples - offset)
        indices = generator.integers(0, len(values), size=(n, len(values)))
        means[offset:offset + n] = values[indices].mean(axis=1)
    lower, upper = np.quantile(means, [0.025, 0.975])
    return float(lower), float(upper)


def catalogue_metrics(recommendations, data, k):
    shown = recommendations[:, :k]
    valid = shown[shown >= 0]
    popularity = np.asarray(data.seen.sum(axis=0)).ravel()
    order = np.lexsort((np.arange(data.n_items), -popularity))
    head = set(order[:max(1, int(np.ceil(0.2 * data.n_items)))])
    ild, genre_ild, n_categories, known_pairs = [], [], [], []
    for row in shown:
        ids = row[row >= 0]
        cats = [data.categories[i] for i in ids]
        n_categories.append(len(set().union(*cats)) if cats else 0)
        # Нулевой текстовый вектор не считается максимально непохожим на всё.
        text_ids = ids[data.text_vectors[ids].getnnz(axis=1) > 0]
        if len(text_ids) >= 2:
            matrix = (data.text_vectors[text_ids] @ data.text_vectors[text_ids].T).toarray()
            values = 1 - matrix[np.triu_indices(len(text_ids), 1)]
            ild.append(float(np.clip(values, 0, 1).mean()))
        distances = [1 - len(a & b) / len(a | b) for i, a in enumerate(cats) for b in cats[i+1:] if a and b]
        if distances:
            genre_ild.append(float(np.mean(distances)))
        total_pairs = len(ids) * (len(ids) - 1) / 2
        known_pairs.append(len(distances) / total_pairs if total_pairs else 0)
    return {
        "coverage": len(np.unique(valid)) / data.n_items,
        "recommended_unique": len(np.unique(valid)),
        "text_ild": float(np.mean(ild)) if ild else None,
        "text_ild_users": len(ild),
        "category_ild": float(np.mean(genre_ild)) if genre_ild else None,
        "category_pair_coverage": float(np.mean(known_pairs)),
        "categories_per_list": float(np.mean(n_categories)),
        "novelty": float(np.mean(-np.log2(np.maximum(popularity[valid], 1) / data.n_users))) if len(valid) else 0.0,
        "tail_share": float(np.mean([i not in head for i in valid])) if len(valid) else 0.0,
    }


def tail_quota_rerank(candidates, tail_mask, k, fraction):
    """Минимальная квота хвоста в top-K; порядок внутри групп сохраняется.

    Кандидаты берутся только из исходного top-pool. Недостижимая квота не
    заполняется случайными объектами. Возвращаем реальную выдачу и её квоту.
    """
    required = int(np.ceil(fraction * k))
    output = np.full((len(candidates), k), -1, dtype=np.int64)
    for index, row in enumerate(candidates):
        available = [int(i) for i in row if i >= 0]
        base = available[:k]
        missing = max(0, required - sum(bool(tail_mask[i]) for i in base))
        additional = [i for i in available[k:] if tail_mask[i]][:missing]
        removable = [p for p, item in enumerate(base) if not tail_mask[item]][::-1]
        for position, item in zip(removable, additional):
            base[position] = item
        # Восстановление исходного рангового порядка среди выбранных объектов.
        chosen = set(base)
        final = [i for i in available if i in chosen][:k]
        output[index, :len(final)] = final
    return output
