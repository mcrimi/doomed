"""Fit the fixed E11 classifiers. Save correctness only, no example content."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import csv
import hashlib
import io
import json
import subprocess
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "external"
MIRROR = "https://huggingface.co/datasets/barkermrl/mnist-c/resolve/ac8e5493caf159f4f717379cc7f434ad3c52e2f6/data/"
URLS = {
    "XNLI-1.0.zip": "https://dl.fbaipublicfiles.com/XNLI/XNLI-1.0.zip",
    "mnist.npz": "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
}
LANGS = [
    "ar",
    "bg",
    "de",
    "el",
    "en",
    "es",
    "fr",
    "hi",
    "ru",
    "sw",
    "th",
    "tr",
    "ur",
    "vi",
    "zh",
]


def verify(cache, download):
    cache.mkdir(exist_ok=True, parents=True)
    for line in (OUT / "sources.sha256").read_text().splitlines():
        digest, name = line.split()
        file = cache / name
        if not file.exists() and download:
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--silent",
                    "--show-error",
                    "--retry",
                    "2",
                    "--max-time",
                    "150",
                    "--output",
                    str(file),
                    URLS.get(name, MIRROR + name),
                ],
                check=True,
            )
        if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source mismatch {name}")


def digit_data(cache):
    import pyarrow.parquet as pq

    with np.load(cache / "mnist.npz", allow_pickle=False) as d:
        x, y = d["x_train"], d["y_train"]
        clean, labels = d["x_test"], d["y_test"]
    if x.shape != (60000, 28, 28) or clean.shape != (10000, 28, 28):
        raise ValueError("MNIST sizes")
    grid = {}
    for line in (OUT / "sources.sha256").read_text().splitlines():
        file = line.split()[1]
        if not file.endswith(".parquet"):
            continue
        name = file.split("_test")[0]
        # Keep PyArrow's pickle deserialization disabled. Read primitive storage only.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="pickle-based deserialization.*")
            warnings.filterwarnings(
                "ignore", message="pyarrow.PyExtensionType is deprecated.*"
            )
            table = pq.read_table(cache / file)
            np.testing.assert_array_equal(table["label"].to_numpy(), labels)
            a = table["image"].combine_chunks()
            a = getattr(a, "storage", a)
            for dim in (28, 28, 1):
                if not np.all(a.value_lengths().to_numpy() == dim):
                    raise ValueError("Image shape drift")
                a = a.flatten()
            grid[name] = a.to_numpy().reshape(10000, 28, 28).copy()
    np.testing.assert_array_equal(grid.pop("identity"), clean)
    if len(grid) != 15:
        raise ValueError("Corruptions")
    return x, y, grid, labels


def languages(cache):
    splits = []
    with zipfile.ZipFile(cache / "XNLI-1.0.zip") as z:
        for split, n in [("dev", 2490), ("test", 5010)]:
            stem = f"XNLI-1.0/xnli.{split}"
            pairs = {}
            for raw in z.open(stem + ".jsonl"):
                r = json.loads(raw)
                key = (r["language"], r["pairID"])
                if key in pairs:
                    raise ValueError("Duplicate ID")
                pairs[key] = (r["sentence1"], r["sentence2"], r["gold_label"])
            ids = sorted({k[1] for k in pairs})
            if len(ids) != n or set(pairs) != {
                (lang, i) for i in ids for lang in LANGS
            }:
                raise ValueError("Incomplete XNLI grid")
            with io.TextIOWrapper(z.open(stem + ".tsv"), encoding="utf-8") as f:
                tsv = {
                    (r["language"], r["pairID"]): r["gold_label"]
                    for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
                }
            if tsv != {key: p[-1] for key, p in pairs.items()}:
                raise ValueError("Release formats disagree")
            disagreements = {
                (lang, i): (tsv["en", i], tsv[lang, i])
                for lang, i in pairs
                if tsv[lang, i] != tsv["en", i]
            }
            expected = (
                {}
                if split == "dev"
                else {
                    ("ru", "4219"): ("neutral", "contradiction"),
                    ("ru", "4220"): ("contradiction", "neutral"),
                }
            )
            if disagreements != expected:
                raise ValueError("Mismatch outside amendment")
            splits.append((ids, pairs))
    if set(splits[0][0]) & set(splits[1][0]):
        raise ValueError("ID overlap")
    return [
        {lang: [data[lang, i] for i in ids] for lang in LANGS} for ids, data in splits
    ]


def text_scores(train, test):
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import ComplementNB
    from sklearn.svm import LinearSVC

    out = np.empty((5010, 15, 3), dtype=bool)
    for j, lang in enumerate(LANGS):
        p, h, y = zip(*train[lang])
        tp, th, truth = zip(*test[lang])
        tf = TfidfVectorizer(
            analyzer="char", ngram_range=(2, 4), max_features=30000, sublinear_tf=True
        ).fit(p + h)

        def encode(p, h, tf=tf):
            a, b = tf.transform(p), tf.transform(h)
            return hstack([a, b, a.minimum(b)], format="csr")

        x, t = encode(p, h), encode(tp, th)
        for k, model in enumerate(
            [
                ComplementNB(alpha=1),
                LogisticRegression(C=1, solver="lbfgs", max_iter=300),
                LinearSVC(C=1, dual=True, random_state=2029, max_iter=5000),
            ]
        ):
            out[:, j, k] = model.fit(x, y).predict(t) == np.asarray(truth)
        print("XNLI exploratory", lang, flush=True)
    return out, LANGS, ["nb", "logistic", "svm"]


def fit_ridge(pixels, labels):
    from sklearn.linear_model import RidgeClassifier
    from sklearn.preprocessing import LabelBinarizer

    # Unsigned Keras labels can wrap the -1 target to 255 in sklearn 1.8.
    y = labels.astype(np.int64)
    targets = LabelBinarizer(neg_label=-1, pos_label=1).fit_transform(y)
    np.testing.assert_array_equal(np.unique(targets), [-1, 1])
    np.testing.assert_array_equal(targets.argmax(axis=1), y)
    return RidgeClassifier(alpha=1, solver="cholesky").fit(pixels, y)


def digit_scores(x, y, grid, truth, *, reuse_neural=None):
    import torch
    from torch import nn

    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    a = torch.from_numpy(x[:, None]).float() / 255
    b = torch.tensor(y, dtype=torch.long)
    names = sorted(grid)
    out = np.empty((10000, 15, 3), dtype=bool)
    if reuse_neural is not None:
        out[:, :, 1:] = reuse_neural
    for k in range(3 if reuse_neural is None else 1):
        torch.manual_seed(2029)
        rng = torch.Generator().manual_seed(2030)
        if k == 0:
            ridge = fit_ridge(a.flatten(1).numpy().astype(float), y)
        else:
            if k == 1:
                model = nn.Sequential(
                    nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10)
                )
            else:
                model = nn.Sequential(
                    nn.Conv2d(1, 16, 3, padding=1),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Conv2d(16, 32, 3, padding=1),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Flatten(),
                    nn.Linear(32 * 7 * 7, 10),
                )
            opt = torch.optim.Adam(model.parameters(), lr=0.001)
            for _ in range(4):
                for idx in torch.randperm(len(y), generator=rng).split(256):
                    loss = nn.functional.cross_entropy(model(a[idx]), b[idx])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            model.eval()
        with torch.inference_mode():
            for j, name in enumerate(names):
                t = torch.from_numpy(grid[name][:, None]).float() / 255
                if k == 0:
                    pred = ridge.predict(t.flatten(1).numpy().astype(float))
                else:
                    pred = torch.cat([model(z).argmax(1) for z in t.split(256)]).numpy()
                out[:, j, k] = pred == truth
        print("MNIST-C model", k + 1, flush=True)
    return out, names, ["ridge", "mlp", "cnn"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=OUT / "cache")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    start = time.process_time()
    verify(args.cache, args.download)
    text = languages(args.cache)
    digits = digit_data(args.cache)
    print("Verified sources, dimensions and documented XNLI exceptions", flush=True)
    for task, func, inputs in [
        ("digits", digit_scores, digits),
        ("xnli", text_scores, text),
    ]:
        correct, variants, models = func(*inputs)
        np.savez_compressed(
            OUT / f"{task}.npz", correct=correct, variants=variants, models=models
        )
        print(task, "cumulative CPU seconds", time.process_time() - start, flush=True)
