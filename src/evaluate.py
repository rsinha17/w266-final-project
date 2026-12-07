"""Score predictions, fit the style probe and bootstrap paired differences."""

import argparse
import json
import re
import unicodedata

import numpy as np
from sacrebleu.metrics import BLEU, CHRF
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline

from prepare import ROOT, key, read_jsonl, write_jsonl

MPNET_REVISION = "e8c3b32edf5434bc2275fc9bab85f82640a19130"
ARCHAIC = re.compile(r"\b(?:thou|thee|thy|thine|ye|hath|doth|dost|art|shalt|wilt|wherefore|ere|hither|thither|whence|hast)\b", re.I)


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})).split())


def style_text(text):
    return normalize(text).lower()


def fit_style():
    train, dev = [read_jsonl(ROOT / f"data/processed/{s}.jsonl") for s in ("train", "dev")]
    distinct = [r for r in train if key(r["source"]) != key(r["target"])]
    x = [r[k] for k in ("source", "target") for r in distinct]
    y = [label for label in (0, 1) for _ in distinct]
    classifier = make_pipeline(TfidfVectorizer(preprocessor=style_text, analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                              max_features=50000, sublinear_tf=True),
                               LogisticRegression(C=1.0, max_iter=1000, random_state=266))
    classifier.fit(x, y)
    x_dev = [r[k] for k in ("source", "target") for r in dev]
    y_dev = [label for label in (0, 1) for _ in dev]
    predicted = classifier.predict(x_dev)
    vectorizer, logistic = classifier.steps[0][1], classifier.steps[1][1]
    features = vectorizer.get_feature_names_out()
    order = np.argsort(logistic.coef_[0])
    audit = {"train_sentences": len(x), "omitted_identical_pairs": len(train) - len(distinct),
             "dev_sentences": len(x_dev), "dev_accuracy": accuracy_score(y_dev, predicted),
             "dev_macro_f1": f1_score(y_dev, predicted, average="macro"),
             "dev_confusion_matrix": confusion_matrix(y_dev, predicted).tolist(),
             "shakespeare_features": features[order[:15]].tolist(), "modern_features": features[order[-15:][::-1]].tolist(),
             "parameters": {"normalization": "NFKC, whitespace, straight quotes, lowercase", "analyzer": "char_wb", "ngram_range": [3, 5], "min_df": 3, "max_features": 50000, "sublinear_tf": True, "C": 1.0}}
    (ROOT / "results/style_validation.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2), flush=True)
    return classifier


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--style-only", action="store_true")
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    classifier = fit_style()
    if args.style_only:
        return
    rows = read_jsonl(ROOT / f"data/processed/{args.split}.jsonl")
    source, references = [[normalize(r[k]) for r in rows] for k in ("source", "target")]
    systems = {"copy": source}
    diagnostics = {}
    for name in ("bart_raw", "bart_filtered", "llama", "gemma"):
        path = ROOT / f"results/{name}_{args.split}.jsonl"
        assert args.split != "test" or path.exists(), f"missing {name} test predictions"
        if path.exists():
            output = read_jsonl(path)
            assert [r["id"] for r in output] == [r["id"] for r in rows], f"incomplete or reordered {name}"
            systems[name] = [normalize(r["prediction"]) for r in output]
            diagnostics[name] = {"empty_outputs": sum(not r["prediction"].strip() for r in output),
                                 "token_limit_hits": sum(r["hit_token_limit"] for r in output),
                                 "max_generated_tokens": max(r["tokens"] for r in output)}
    systems["reference"] = references
    encoder = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", revision=MPNET_REVISION, device="cpu")
    embeddings = {}
    for name, text in systems.items():
        embeddings[name] = encoder.encode(text, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    bleu, chrf = BLEU(), CHRF(word_order=2)
    metrics, per_example, stats, modern = {}, {}, {}, {}
    for name, text in systems.items():
        probabilities = classifier.predict_proba(text)[:, 1]
        modern[name] = (probabilities >= 0.5).astype(float)
        source_cosine = (embeddings[name] * embeddings["copy"]).sum(axis=1)
        reference_cosine = (embeddings[name] * embeddings["reference"]).sum(axis=1)
        # SacreBLEU sufficient statistics allow corpus-level paired bootstrap.
        stats[name] = np.asarray(chrf._extract_corpus_statistics(text, [references]))
        copied = np.array([key(s) == key(t) for s, t in zip(source, text)])
        source_marked = np.array([bool(ARCHAIC.search(s)) for s in source])
        target_marked = np.array([bool(ARCHAIC.search(s)) for s in text])
        sentence_chrf = np.array([chrf.sentence_score(t, [r]).score for t, r in zip(text, references)])

        def aggregate(indices):
            p = [text[i] for i in indices]
            ref = [references[i] for i in indices]
            return {"n": len(indices), "bleu": bleu.corpus_score(p, [ref]).score,
                    "chrf_pp": chrf.corpus_score(p, [ref]).score,
                    "modern_percent": 100 * float(modern[name][indices].mean()),
                    "mean_modern_probability": float(probabilities[indices].mean()),
                    "source_cosine": float(source_cosine[indices].mean()),
                    "reference_cosine": float(reference_cosine[indices].mean()),
                    "copy_percent": 100 * float(copied[indices].mean()),
                    "archaic_percent": 100 * float(target_marked[indices].mean()),
                    "source_archaic_n": int(source_marked[indices].sum()),
                    "marker_retention_percent": 100 * float(target_marked[indices][source_marked[indices]].mean()) if source_marked[indices].any() else None,
                    "word_length_ratio": sum(len(key(t).split()) for t in p) / sum(len(key(source[i]).split()) for i in indices)}

        metrics[name] = {"all": aggregate(np.arange(len(rows))), "by_play": {play: aggregate(np.array([i for i, r in enumerate(rows) if r["play"] == play])) for play in sorted({r["play"] for r in rows})}}
        per_example[name] = [{"id": r["id"], "chrf_pp": float(sentence_chrf[i]), "modern_probability": float(probabilities[i]),
                              "source_cosine": float(source_cosine[i]), "reference_cosine": float(reference_cosine[i]),
                              "copy": bool(copied[i]), "archaic": bool(target_marked[i])} for i, r in enumerate(rows)]
        write_jsonl(ROOT / f"results/{name}_{args.split}_scores.jsonl", per_example[name])
    rng = np.random.default_rng(266)
    groups = [np.array([i for i, r in enumerate(rows) if r["play"] == play]) for play in sorted({r["play"] for r in rows})]
    draws = np.array([np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups]) for _ in range(args.bootstrap)])
    boot = {}
    for name in systems:
        if name == "reference":
            continue
        boot[name] = {"chrf_pp": np.array([chrf._compute_score_from_stats(stats[name][indices].sum(axis=0).tolist()).score for indices in draws]),
                      "modern_percent": modern[name][draws].mean(axis=1) * 100}
    pairs = [(name, "copy") for name in boot if name != "copy"]
    if "bart_raw" in boot and "bart_filtered" in boot:
        pairs.append(("bart_filtered", "bart_raw"))
    if "gemma" in boot and "llama" in boot:
        pairs.append(("gemma", "llama"))
    differences = {}
    for left, right in pairs:
        differences[f"{left}_minus_{right}"] = {
            metric: {"difference": metrics[left]["all"][metric] - metrics[right]["all"][metric],
                     "ci95": np.percentile(boot[left][metric] - boot[right][metric], [2.5, 97.5]).tolist()}
            for metric in ("chrf_pp", "modern_percent")}
    result = {"split": args.split, "n": len(rows), "metrics": metrics, "paired_differences": differences,
              "generation_diagnostics": diagnostics,
              "bootstrap_samples": args.bootstrap, "bootstrap_seed": 266,
              "bleu_signature": str(bleu.get_signature()), "chrf_signature": str(chrf.get_signature()),
              "meaning_model": "sentence-transformers/all-mpnet-base-v2", "meaning_model_revision": MPNET_REVISION,
              "archaic_pattern": ARCHAIC.pattern, "normalization": "NFKC, whitespace and straight quotes for all systems and references"}
    if "bart_raw" in systems and "bart_filtered" in systems:
        result["bart_normalized_output_agreement_percent"] = 100 * np.mean([
            key(a) == key(b) for a, b in zip(systems["bart_raw"], systems["bart_filtered"])])
    (ROOT / f"results/{args.split}_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v["all"] for k, v in metrics.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
