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


def shuffle_keep_lengths(corpus, seed=42):
    rng = np.random.default_rng(seed)
    flat = [t for s in corpus for t in s]
    rng.shuffle(flat)
    out, i = [], 0
    for s in corpus:
        out.append(flat[i : i + len(s)])
        i += len(s)
    return out


def evaluate(model):
    kv = model.wv
    return {
        "nb": {w: [(n, round(float(s), 3)) for n, s in kv.most_similar(w, topn=5)] for w in EVAL_WORDS if w in kv},
        "rel": {f"{a}-{b}": round(float(kv.similarity(a, b)), 3) for a, b in RELATED_PAIRS if a in kv and b in kv},
        "unrel": {f"{a}-{b}": round(float(kv.similarity(a, b)), 3) for a, b in UNRELATED_PAIRS if a in kv and b in kv},
    }


def train(corpus):
    t0 = time.perf_counter()
    model = Word2Vec(corpus, vector_size=100, window=5, min_count=5, sg=1, negative=5, sample=1e-4, epochs=10, seed=42, workers=1)
    return model, time.perf_counter() - t0


def main():
    orig = load_brown()
    shuf = shuffle_keep_lengths(orig, seed=42)

    m_orig, t_orig = train(orig)
    m_shuf, t_shuf = train(shuf)
    e_orig, e_shuf = evaluate(m_orig), evaluate(m_shuf)

    print(f"Original ({t_orig:.2f}s) | Shuffled ({t_shuf:.2f}s)", flush=True)
    for w in EVAL_WORDS:
        print(f"\nWord: {w}", flush=True)
        print("  orig:", e_orig["nb"].get(w, []), flush=True)
        print("  shuf:", e_shuf["nb"].get(w, []), flush=True)
    print("\nOriginal related: ", e_orig["rel"], flush=True)
    print("Shuffled related: ", e_shuf["rel"], flush=True)
    print("Original unrelated:", e_orig["unrel"], flush=True)
    print("Shuffled unrelated:", e_shuf["unrel"], flush=True)

    labels = list(e_orig["rel"].keys())
    x = np.arange(len(labels))
    plt.figure(figsize=(9, 4))
    plt.bar(x - 0.18, [e_orig["rel"][k] for k in labels], 0.36, label="Original")
    plt.bar(x + 0.18, [e_shuf["rel"][k] for k in labels], 0.36, label="Shuffled")
    plt.xticks(x, labels)
    plt.ylabel("Cosine Similarity")
    plt.title("Related Pairs: Original vs. Shuffled Context")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("exp3_corrupted_context.png", dpi=150)
    plt.close()
    print("\nSaved exp3_corrupted_context.png", flush=True)


if __name__ == "__main__":
    main()
