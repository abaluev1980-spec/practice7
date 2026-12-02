"""Официальные источники, проверяемые загрузки и единый формат данных."""
from __future__ import annotations

import gzip
import hashlib
import html
import json
import logging
import re
import shutil
import ssl
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import certifi
import pandas as pd

LOG = logging.getLogger(__name__)
SOURCES = {
    "amazon": {
        "Digital_Music_5.json.gz": "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFilesSmall/Digital_Music_5.json.gz",
        "meta_Digital_Music.json.gz": "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/metaFiles2/meta_Digital_Music.json.gz",
    },
    "lastfm": {
        "hetrec2011-lastfm-2k.zip": "https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip",
        "README.txt": "https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-readme.txt",
    },
    "movielens": {
        "ml-latest-small.zip": "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_data(dataset: str, root: Path, download: bool = False) -> dict:
    folder = root / dataset
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(__file__).resolve().parents[1] / "configs" / "source_hashes.json"
    expected = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    found = {}
    for filename, url in SOURCES[dataset].items():
        target = folder / filename
        if not target.exists():
            if not download:
                raise FileNotFoundError(f"Нет {target}. Добавьте --download для официальной загрузки.")
            LOG.info("Загрузка %s", url)
            temporary = target.with_suffix(target.suffix + ".part")
            for attempt in range(3):
                try:
                    request = urllib.request.Request(url, headers={"User-Agent": "musicrec-practice7/1.0"})
                    with urllib.request.urlopen(request, timeout=60, context=ssl.create_default_context(cafile=certifi.where())) as response, temporary.open("wb") as stream:
                        shutil.copyfileobj(response, stream)
                    temporary.replace(target)
                    break
                except (OSError, TimeoutError):
                    if attempt == 2:
                        raise
                    time.sleep(attempt + 1)
        digest = sha256(target)
        key = f"{dataset}/{filename}"
        if key in expected and digest != expected[key]:
            raise ValueError(f"SHA256 не совпадает для {target}. Сохраните файл отдельно и проверьте источник.")
        found[key] = {"url": url, "sha256": digest, "bytes": target.stat().st_size}
        if target.suffix == ".zip":
            with zipfile.ZipFile(target) as archive:
                for member in archive.infolist():
                    destination = (folder / member.filename).resolve()
                    if not destination.is_relative_to(folder.resolve()):
                        raise ValueError("Небезопасный путь в архиве")
                    if not destination.exists():
                        archive.extract(member, folder)
    return found


def clean_text(value) -> str:
    if isinstance(value, list):
        value = " ".join(clean_text(part) for part in value)
    if not isinstance(value, str):
        return ""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]*>", " ", html.unescape(value))).strip()


@dataclass
class Catalogue:
    name: str
    events: pd.DataFrame
    items: pd.DataFrame
    explicit: bool
    tags: pd.DataFrame | None = None
    raw_rows: int = 0
    duplicate_rows: int = 0


def _finish(name, events, items, explicit, tags=None):
    events = events.copy()
    original = len(events)
    events["user_id"] = events["user_id"].astype(str)
    events["item_id"] = events["item_id"].astype(str)
    events = events.sort_values(["timestamp", "user_id", "item_id"], kind="stable")
    # Первое наблюдение пары: позднее повторное редактирование не меняет прошлое.
    events = events.drop_duplicates(["user_id", "item_id"], keep="first").reset_index(drop=True)
    items = items.copy()
    items.index = items.index.astype(str)
    items = items[~items.index.duplicated(keep="first")]
    return Catalogue(name, events, items, explicit, tags, original, original - len(events))


def load_amazon(folder: Path) -> Catalogue:
    rows = []
    with gzip.open(folder / "Digital_Music_5.json.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            obj = json.loads(line)
            rows.append((obj["reviewerID"], obj["asin"], float(obj["overall"]), int(obj["unixReviewTime"]),
                         clean_text(obj.get("summary", "") + " " + obj.get("reviewText", ""))[:2500]))
    events = pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "timestamp", "review"])
    wanted = set(events.item_id)
    metadata = []
    with gzip.open(folder / "meta_Digital_Music.json.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            obj = json.loads(line)
            if obj.get("asin") not in wanted:
                continue
            categories = [clean_text(c) for c in obj.get("category", []) if clean_text(c)]
            metadata.append({"item_id": obj["asin"], "title": clean_text(obj.get("title", "")),
                             "description": clean_text(obj.get("description", [])),
                             "categories": "|".join(categories[2:])})
    items = pd.DataFrame(metadata).drop_duplicates("item_id", keep="first").set_index("item_id").reindex(sorted(wanted)).fillna("")
    return _finish("amazon", events, items, True)


def load_lastfm(folder: Path) -> Catalogue:
    events = pd.read_csv(folder / "user_artists.dat", sep="\t").rename(
        columns={"userID": "user_id", "artistID": "item_id", "weight": "rating"})
    events["timestamp"] = 0
    events["review"] = ""
    items = pd.read_csv(folder / "artists.dat", sep="\t", quoting=3).rename(
        columns={"id": "item_id", "name": "title"}).set_index("item_id")[["title"]]
    items["description"], items["categories"] = "", ""
    words = pd.read_csv(folder / "tags.dat", sep="\t", encoding="latin-1").set_index("tagID").tagValue
    tags = pd.read_csv(folder / "user_taggedartists.dat", sep="\t").rename(
        columns={"userID": "user_id", "artistID": "item_id"})
    tags["tag"] = tags.tagID.map(words).fillna("").map(clean_text)
    tags["user_id"], tags["item_id"] = tags.user_id.astype(str), tags.item_id.astype(str)
    return _finish("lastfm", events, items, False, tags[["user_id", "item_id", "tag"]])


def load_movielens(folder: Path) -> Catalogue:
    folder = folder / "ml-latest-small" if (folder / "ml-latest-small").is_dir() else folder
    events = pd.read_csv(folder / "ratings.csv").rename(columns={"userId": "user_id", "movieId": "item_id", "timestamp": "timestamp"})
    events["review"] = ""
    items = pd.read_csv(folder / "movies.csv").rename(columns={"movieId": "item_id", "genres": "categories"}).set_index("item_id")
    items["description"] = items.categories.str.replace("|", " ", regex=False)
    return _finish("movielens", events, items, True)


def load_catalogue(name: str, root: Path) -> Catalogue:
    return {"amazon": load_amazon, "lastfm": load_lastfm, "movielens": load_movielens}[name](root / name)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    result = {}
    for dataset_name in ("amazon", "lastfm"):
        result.update(ensure_data(dataset_name, args.data_dir, True))
    print(json.dumps(result, indent=2))
