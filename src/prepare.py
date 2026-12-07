"""Download, audit and split the aligned plays."""

import hashlib
import json
import re
import unicodedata
from collections import Counter
from itertools import combinations
from pathlib import Path
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REVISION = "ced63d473620e0f301ff87fbe14bdd99d5d9b2c4"
BART_REVISION = "aadd2ab0ae0c8268c7c9693540e9904811f36177"
EMBED_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
TEST_PLAYS = {"romeojuliet", "tempest"}
DEV_PLAY = "macbeth"


def key(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).lower()))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def main():
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer

    raw = ROOT / "data/raw"
    raw.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    for item in manifest["files"]:
        path = raw / Path(item["path"]).name
        if not path.exists():
            url = f"https://raw.githubusercontent.com/cocoxu/Shakespeare/{REVISION}/{item['path']}"
            path.write_bytes(urlopen(url, timeout=60).read())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]

    tokenizer = AutoTokenizer.from_pretrained("facebook/bart-base", revision=BART_REVISION)
    rows, excluded = [], Counter()
    raw_counts = {}
    for path in sorted(raw.glob("*_original.snt.aligned")):
        play = path.name.split("_original")[0]
        sources = path.read_text().splitlines()
        targets = path.with_name(play + "_modern.snt.aligned").read_text().splitlines()
        assert len(sources) == len(targets)
        raw_counts[play] = len(sources)
        source_tokens = tokenizer(sources, add_special_tokens=True)["input_ids"]
        target_tokens = tokenizer(targets, add_special_tokens=True)["input_ids"]
        for index, (source, target, sids, tids) in enumerate(zip(sources, targets, source_tokens, target_tokens)):
            source, target = source.strip(), target.strip()
            if min(len(key(source).split()), len(key(target).split())) < 3:
                excluded["under_three_words"] += 1
                continue
            if max(len(sids), len(tids)) > 128:
                excluded["over_128_bart_tokens"] += 1
                continue
            rows.append({"id": f"{play}:{index + 1}", "play": play, "source": source, "target": target})

    pools = {"test": [], "dev": [], "train": []}
    seen = set()
    # Assign held-out plays first, then remove text overlap from lower-priority splits.
    for split in pools:
        for row in rows:
            actual = "test" if row["play"] in TEST_PLAYS else "dev" if row["play"] == DEV_PLAY else "train"
            if actual != split:
                continue
            keys = {key(row["source"]), key(row["target"])}
            if keys & seen:
                excluded[f"duplicate_or_overlap_{split}"] += 1
                continue
            pools[split].append(row)
            seen.update(keys)

    rng = np.random.default_rng(266)
    test = []
    for play in sorted(TEST_PLAYS):
        candidates = [r for r in pools["test"] if r["play"] == play]
        indices = sorted(rng.choice(len(candidates), size=300, replace=False))
        test.extend(candidates[i] for i in indices)
    dev_indices = sorted(rng.choice(len(pools["dev"]), size=256, replace=False))
    dev = [pools["dev"][i] for i in dev_indices]

    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", revision=EMBED_REVISION, device="cpu")
    train = pools["train"]
    print(f"encoding {len(train)} training pairs", flush=True)
    sources = encoder.encode([r["source"] for r in train], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    targets = encoder.encode([r["target"] for r in train], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    similarities = (sources * targets).sum(axis=1)
    filtered = []
    audit = []
    for row, similarity in zip(train, similarities):
        lengths = [len(key(row[k]).split()) for k in ("source", "target")]
        ratio = max(lengths) / min(lengths)
        keep = float(similarity) >= 0.5 and ratio <= 2.5
        if keep:
            filtered.append(row)
        audit.append({"id": row["id"], "cosine": float(similarity), "length_ratio": ratio, "keep": keep})

    for name, split in [("train", train), ("train_filtered", filtered), ("dev", dev), ("test", test)]:
        write_jsonl(ROOT / f"data/processed/{name}.jsonl", split)
    write_jsonl(ROOT / "results/alignment_audit.jsonl", audit)
    write_jsonl(ROOT / "results/split_ids.jsonl", [{"split": k, "ids": [r["id"] for r in v]} for k, v in [("train", train), ("train_filtered", filtered), ("dev", dev), ("test", test)]])
    summary = {
        "data_revision": REVISION, "seed": 266, "max_bart_tokens": 128,
        "raw_pairs": sum(raw_counts.values()), "raw_by_play": raw_counts,
        "excluded": dict(excluded), "eligible_by_split": {k: len(v) for k, v in pools.items()},
        "train": len(train), "train_filtered": len(filtered), "dev": len(dev), "test": len(test),
        "train_plays": sorted({r["play"] for r in train}), "dev_play": DEV_PLAY,
        "test_by_play": dict(Counter(r["play"] for r in test)),
        "filter": {"min_cosine": 0.5, "max_word_length_ratio": 2.5, "embedding_model": "sentence-transformers/all-MiniLM-L6-v2", "revision": EMBED_REVISION},
        "train_alignment_cosine_quantiles": dict(zip(["0", "10", "25", "50", "75", "90", "100"], np.percentile(similarities, [0, 10, 25, 50, 75, 90, 100]).tolist())),
    }
    (ROOT / "results/data_audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    chosen = {"train": train, "dev": dev, "test": test}
    text_sets = {s: {key(r[k]) for r in rs for k in ("source", "target")} for s, rs in chosen.items()}
    checks = {}
    for left, right in combinations(chosen, 2):
        checks[f"{left}_{right}_text_overlap"] = len(text_sets[left] & text_sets[right])
        checks[f"{left}_{right}_play_overlap"] = len({r["play"] for r in chosen[left]} & {r["play"] for r in chosen[right]})
    assert not any(checks.values())
    checks["filtered_is_training_subset"] = {r["id"] for r in filtered} < {r["id"] for r in train}
    assert checks["filtered_is_training_subset"]
    checks["test_size"] = len(test)
    (ROOT / "results/split_validation.json").write_text(json.dumps(checks, indent=2) + "\n")
    retained_ids = {r["id"] for r in filtered}
    distributions = {}
    for name, rs in [("raw", train), ("retained", filtered), ("rejected", [r for r in train if r["id"] not in retained_ids])]:
        distributions[name] = {"n": len(rs), "mean_source_words": float(np.mean([len(key(r["source"]).split()) for r in rs])),
                               "identical_pairs": sum(key(r["source"]) == key(r["target"]) for r in rs),
                               "source_has_thou_thee_thy": sum(bool(re.search(r"\b(thou|thee|thy)\b", r["source"], re.I)) for r in rs),
                               "by_play": dict(Counter(r["play"] for r in rs))}
    (ROOT / "results/filter_distribution.json").write_text(json.dumps(distributions, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
