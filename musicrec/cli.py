import argparse
import json
import logging
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from .experiment import run_dataset, write_json


def main(argv=None):
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Практика 7: музыкальные рекомендации. Все пути допускают пробелы и кириллицу.")
    parser.add_argument("--config", type=Path, default=root / "configs" / "experiment.json")
    parser.add_argument("--dataset", choices=["all", "amazon", "lastfm", "movielens"], default="all")
    parser.add_argument("--data-dir", type=Path, default=root / "data", help="Корень с папками amazon, lastfm, movielens")
    parser.add_argument("--model", default="all", help="all либо popular,content,svd,bpr,itemknn через запятую")
    parser.add_argument("--k", type=int, nargs="+", help="Длины списков; по умолчанию 5 10 20")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", type=Path, default=root / "results" / "main")
    parser.add_argument("--download", action="store_true", help="Скачать недостающие данные из официальных источников")
    parser.add_argument("--evaluate", action="store_true", help="Включить валидацию, метрики, графики и разбор случаев")
    parser.add_argument("--profile", choices=["full", "smoke"], default="full", help="smoke: быстрая проверка установки, не результаты для отчёта")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.k:
        if min(args.k) <= 0:
            parser.error("Все K должны быть положительными")
        config["k"] = sorted(set(args.k))
    if args.seed is not None:
        config["seed"] = args.seed
    models = config["models"] if args.model == "all" else args.model.split(",")
    if any(model not in config["models"] for model in models):
        parser.error("Модели: popular,content,svd,bpr,itemknn")
    if args.dataset == "lastfm" and args.model != "all" and "svd" in models:
        parser.error("Last.fm не содержит явных оценок. Для него используйте content, bpr, itemknn, popular.")
    if args.profile == "smoke":
        config.update(factors=[20], svd_epochs=3, bpr_iterations=5, bootstrap_samples=100, candidate_pool=40)
        if args.output == root / "results" / "main":
            args.output = root / "results" / "smoke"
    datasets = config["datasets"] if args.dataset == "all" else [args.dataset]
    specification = {"config": config, "datasets": datasets, "models": models,
                     "evaluate": args.evaluate, "profile": args.profile}
    # Те же аргументы допускают повторный запуск; другой эксперимент требует нового пути.
    specification_path = args.output / "experiment.json"
    if args.output.exists() and any(args.output.iterdir()):
        if not specification_path.exists() or json.loads(specification_path.read_text(encoding="utf-8")) != specification:
            parser.error(f"В {args.output} другой или неопознанный эксперимент. Выберите новый --output.")
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(specification_path, specification)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(), logging.FileHandler(args.output / "execution.log", mode="w", encoding="utf-8")])
    rows = []
    with threadpool_limits(limits=1):
        for dataset in datasets:
            logging.info("Начало %s (%s)", dataset, args.profile)
            rows.extend(run_dataset(dataset, config, args.data_dir, args.output / dataset,
                                    args.evaluate, args.download, models, args.profile))
    write_json(specification_path, specification)
    if args.evaluate:
        pd.DataFrame(rows).to_csv(args.output / "metrics.csv", index=False, float_format="%.10f")
        logging.info("Готово: %s", args.output / "metrics.csv")
    else:
        logging.info("Рекомендации записаны в <output>/<dataset>/recs.json. Метрики не вычислялись.")
