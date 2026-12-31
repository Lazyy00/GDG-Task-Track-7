import time
import matplotlib.pyplot as plt
import nltk
import numpy as np
from gensim.models import Word2Vec

EVAL_WORDS = ["city", "money", "water", "music", "doctor", "war"]
RELATED_PAIRS = [("city", "town"), ("money", "bank"), ("water", "river"), ("music", "song"), ("war", "army")]
UNRELATED_PAIRS = [("city", "banana"), ("money", "forest"), ("water", "piano"), ("music", "hammer"), ("war", "bread")]


def load_brown():
    try:
        sents = nltk.corpus.brown.sents()
    except LookupError:
        nltk.download("brown", quiet=True)
        sents = nltk.corpus.brown.sents()
    return [[t.lower() for t in s if t.isalpha()] for s in sents if any(t.isalpha() for t in s)]


def softplus(x):
    x = np.asarray(x, dtype=np.float64)
    return np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))


def diagnostic(dim=100, ks=(0, 1, 5, 20), seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(0.0, 0.3, size=dim)
    u_pos = v * 0.8 + rng.normal(0.0, 0.1, size=dim)
    print("=== Single-example SGNS diagnostic (not comparable across K) ===", flush=True)
    for k in ks:
        pos_l = float(softplus(-np.dot(v, u_pos)))
        if k == 0:
            neg_l = 0.0
        else:
            u_negs = rng.normal(0.0, 0.3, size=(k, dim))
            neg_l = float(np.sum(softplus(u_negs @ v)))
        print(f"  K={k:2d} | total={pos_l + neg_l:.4f} | pos={pos_l:.4f} | neg={neg_l:.4f}", flush=True)


def evaluate(model):
    kv = model.wv
    return {
        "nb": {w: [(n, round(float(s), 3)) for n, s in kv.most_similar(w, topn=5)] for w in EVAL_WORDS if w in kv},
        "rel": {f"{a}-{b}": round(float(kv.similarity(a, b)), 3) for a, b in RELATED_PAIRS if a in kv and b in kv},
        "unrel": {f"{a}-{b}": round(float(kv.similarity(a, b)), 3) for a, b in UNRELATED_PAIRS if a in kv and b in kv},
    }


def main():
    diagnostic()
    corpus = load_brown()
    ks = [1, 5, 20]
    res, times = {}, {}

    for k in ks:
        t0 = time.perf_counter()
        model = Word2Vec(corpus, vector_size=100, window=5, min_count=5, sg=1, negative=k, sample=1e-4, epochs=10, seed=42, workers=1)
        dt = time.perf_counter() - t0
        m = evaluate(model)
        res[k], times[k] = m, dt
        print(f"\n=== K={k} ({dt:.2f}s) ===", flush=True)
        for w in EVAL_WORDS:
            print(f"  {w}: {m['nb'].get(w, [])}", flush=True)
        print("  related:  ", m["rel"], flush=True)
        print("  unrelated:", m["unrel"], flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(ks, [np.mean(list(res[k]["rel"].values())) for k in ks], marker="o", label="Related")
    axes[0].plot(ks, [np.mean(list(res[k]["unrel"].values())) for k in ks], marker="s", label="Unrelated")
    axes[0].set_title("K vs. Mean Cosine")
    axes[0].set_xlabel("K")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].bar([str(k) for k in ks], [times[k] for k in ks])
    axes[1].set_title("K vs. Runtime (s)")
    axes[1].grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("exp2_negative_sampling.png", dpi=150)
    plt.close()
    print("\nSaved exp2_negative_sampling.png", flush=True)


if __name__ == "__main__":
    main()
