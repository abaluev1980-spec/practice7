from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = {"popular": "#7b8494", "content": "#d88727", "svd": "#9764ad", "bpr": "#168a83", "itemknn": "#416cb0"}


def make_figures(catalogue, training, metrics, validation, output: Path):
    folder = output / "figures"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "figure.facecolor": "white"})
    events = catalogue.events
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), constrained_layout=True)
    if catalogue.explicit:
        counts = events.rating.value_counts().sort_index()
        axes[0, 0].bar(counts.index, counts.values, color="#168a83")
        axes[0, 0].set(xlabel="Оценка", ylabel="Взаимодействия", title="Явная обратная связь")
    else:
        axes[0, 0].hist(np.log10(events.rating + 1), bins=30, color="#168a83")
        axes[0, 0].set(xlabel="log10(число прослушиваний + 1)", ylabel="Пары", title="Неявная обратная связь")
    activity = events.groupby("user_id").size()
    axes[0, 1].hist(activity, bins=40, color="#416cb0")
    axes[0, 1].set(xlabel="Объектов на пользователя", ylabel="Пользователи", yscale="log", title="Активность пользователей")
    popularity = events.groupby("item_id").size().sort_values(ascending=False).to_numpy()
    axes[1, 0].plot(np.arange(1, len(popularity) + 1), popularity, color="#d88727")
    axes[1, 0].set(xlabel="Ранг объекта", ylabel="Пользователей", xscale="log", yscale="log", title="Концентрация популярности")
    sample = training.seen[:min(250, training.n_users), :min(600, training.n_items)]
    axes[1, 1].spy(sample, markersize=1, color="#168a83", aspect="auto")
    axes[1, 1].set(xlabel="Объекты (фрагмент)", ylabel="Пользователи", title=f"Разреженность train: {1-training.seen.nnz/(training.n_users*training.n_items):.2%}")
    fig.savefig(folder / "eda.png", dpi=170)
    plt.close(fig)

    basic = metrics[(metrics.segment == "all") & ~metrics.model.str.startswith("bpr_tail_")]
    max_k = int(metrics.K.max())
    target_k = 10 if 10 in set(metrics.K) else max_k
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), constrained_layout=True)
    for axis, measure, label in zip(axes, ("ndcg", "coverage", "text_ild"), (f"NDCG@{target_k}", "Покрытие каталога", "Разнообразие (текст)")):
        selected = basic[(basic.metric == measure) & (basic.K == target_k)]
        axis.bar(selected.model, selected.value, color=[COLORS.get(model, "#999999") for model in selected.model])
        if measure == "ndcg":
            axis.errorbar(np.arange(len(selected)), selected.value,
                          yerr=np.maximum(0, np.vstack([selected.value-selected.ci_low, selected.ci_high-selected.value])),
                          fmt="none", ecolor="#25304a", capsize=3)
        axis.set_title(label)
        axis.tick_params(axis="x", rotation=35)
        axis.grid(axis="y", alpha=0.15)
    fig.savefig(folder / "model_comparison.png", dpi=170)
    plt.close(fig)

    make_tail_figure(metrics, folder, target_k)


def make_tail_figure(metrics, folder: Path, target_k=10):
    """Легенда вместо подписей у близких точек сохраняет читаемость."""
    tail = metrics[(metrics.segment == "all") & metrics.model.str.startswith("bpr") & (metrics.K == target_k)]
    if len(tail):
        matrix = tail.pivot(index="model", columns="metric", values="value")
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
        for axis, measure, label in zip(axes, ("tail_share", "coverage"), ("Доля длинного хвоста", "Покрытие каталога")):
            for index, (model, row) in enumerate(matrix.iterrows()):
                axis.scatter(row[measure], row.ndcg, s=95,
                             color=["#168a83", "#d88727", "#416cb0"][index % 3],
                             marker=["o", "x", "s"][index % 3],
                             label=model.replace("bpr_tail_", "квота ").replace("bpr", "BPR"))
            axis.set(xlabel=label, ylabel=f"NDCG@{target_k}")
            axis.margins(x=0.12, y=0.15)
            axis.grid(alpha=0.15)
        axes[0].legend(loc="center left", frameon=False, fontsize=9)
        fig.savefig(folder / "tail_tradeoff.png", dpi=170)
        plt.close(fig)
