import time
import matplotlib.pyplot as plt
import nltk
import numpy as np
from gensim.models import Word2Vec

EVAL_WORDS = ["city", "money", "water", "music", "doctor", "war"]

RELATED_PAIRS = [
    ("city", "town"),
    ("money", "bank"),
    ("water", "river"),
    ("music", "song"),
    ("war", "army"),
]

UNRELATED_PAIRS = [
    ("city", "banana"),
    ("money", "forest"),
    ("water", "piano"),
    ("music", "hammer"),
    ("war", "bread"),
]


def load_brown_corpus():
    try:
        sents = nltk.corpus.brown.sents()
    except LookupError:
        nltk.download("brown", quiet=True)
        sents = nltk.corpus.brown.sents()

    corpus = []
    byte_count = 0
    for sent in sents:
        tokens = [tok.lower() for tok in sent if tok.isalpha()]
        if tokens:
            corpus.append(tokens)
            byte_count += len(" ".join(tokens).encode("utf-8")) + 1

    print(
        f"Loaded Brown corpus: {len(corpus):,} sentences, "
        f"~{byte_count / (1024 * 1024):.2f} MB"
    )
    return corpus


def train_model(corpus, window):
    t0 = time.perf_counter()
    model = Word2Vec(
        sentences=corpus,
        vector_size=100,
        window=window,
        min_count=5,
        sg=1,          
        negative=5,    
        sample=1e-4,
        epochs=10,
        seed=42,
        workers=1,     
    )
    elapsed = time.perf_counter() - t0
    return model, elapsed


def evaluate(model):
    kv = model.wv
    neighbors = {
        w: [(nb, round(float(score), 3)) for nb, score in kv.most_similar(w, topn=5)]
        for w in EVAL_WORDS
        if w in kv
    }
    related = {
        f"{a}-{b}": round(float(kv.similarity(a, b)), 3)
        for a, b in RELATED_PAIRS
        if a in kv and b in kv
    }
    unrelated = {
        f"{a}-{b}": round(float(kv.similarity(a, b)), 3)
        for a, b in UNRELATED_PAIRS
        if a in kv and b in kv
    }
    return {
        "neighbors": neighbors,
        "related": related,
        "unrelated": unrelated,
        "mean_related": float(np.mean(list(related.values()))),
        "mean_unrelated": float(np.mean(list(unrelated.values()))),
    }


def main():
    corpus = load_brown_corpus()
    windows = [1, 2, 5, 10]
    results = {}
    runtimes = {}

    for w in windows:
        model, dt = train_model(corpus, w)
        if w == windows[0]:
            kv = model.wv
            missing_words = [x for x in EVAL_WORDS if x not in kv]
            missing_pairs = [
                (a, b) for a, b in (RELATED_PAIRS + UNRELATED_PAIRS) if a not in kv or b not in kv
            ]
            print(f"Vocab size: {len(kv):,} | OOV eval words: {missing_words} | OOV pairs: {missing_pairs}")

        metrics = evaluate(model)
        results[w] = metrics
        runtimes[w] = dt

        print(f"\n=== window={w} (runtime: {dt:.2f}s) ===")
        for word in EVAL_WORDS:
            print(f"  {word}: {metrics['neighbors'].get(word, [])}")
        print("  related:  ", metrics["related"])
        print("  unrelated:", metrics["unrelated"])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(windows, [results[w]["mean_related"] for w in windows], marker="o", label="Related pairs")
    axes[0].plot(windows, [results[w]["mean_unrelated"] for w in windows], marker="s", label="Unrelated pairs")
    axes[0].set_title("Window Size vs. Mean Cosine Similarity")
    axes[0].set_xlabel("Window Size")
    axes[0].set_ylabel("Mean Cosine Similarity")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].bar([str(w) for w in windows], [runtimes[w] for w in windows])
    axes[1].set_title("Window Size vs. Runtime")
    axes[1].set_xlabel("Window Size")
    axes[1].set_ylabel("Seconds (workers=1)")
    axes[1].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig("exp1_window_sweep.png", dpi=150)
    plt.close()
    print("\nSaved chart: exp1_window_sweep.png")


if __name__ == "__main__":
    main()
