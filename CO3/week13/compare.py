
import json
import re
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load files
BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "corpus.json", encoding="utf-8") as f:
    notes = json.load(f)

with open(BASE_DIR / "queries.json", encoding="utf-8") as f:
    queries = json.load(f)

ids = [note["id"] for note in notes]
texts = [note["title"] + ". " + note["text"] for note in notes]


# 2. Text preprocessing
def words(text):
    return re.findall(r"\w+", text.lower())


# 3. TF-IDF preparation
tfidf = TfidfVectorizer()
note_tfidf = tfidf.fit_transform(texts)


# 4. BM25 preparation
bm25 = BM25Okapi([words(text) for text in texts])


# 5. Dense embeddings preparation
print("Loading sentence transformer model...")
model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

note_vecs = model.encode(
    texts,
    normalize_embeddings=True
)


# 6. Calculate scores
def get_scores(method, question):

    if method == "TF-IDF":
        return cosine_similarity(
            tfidf.transform([question]),
            note_tfidf
        )[0]

    elif method == "BM25":
        return bm25.get_scores(words(question))

    else:
        query_vec = model.encode(
            question,
            normalize_embeddings=True
        )
        return note_vecs @ query_vec


# 7. Get ranked results
def get_ranked_notes(scores):

    ranked = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    if scores[ranked[0]] <= 0:
        return []

    return [ids[i] for i in ranked[:3]]


# 8. Test all questions
methods = ["TF-IDF", "BM25", "Dense"]

results = []
top1_correct = {method: 0 for method in methods}
top3_correct = {method: 0 for method in methods}

print("\n========== EMBEDDINGS RESULTS ==========")

for q in queries:

    question = q["query"]
    answer = q["answer"]
    qtype = q["type"]

    print("\nQuestion:", question)
    print("Expected answer:", answer)

    for method in methods:

        scores = get_scores(method, question)
        ranked = get_ranked_notes(scores)

        predicted = ranked[0] if ranked else "(no match)"

        correct1 = predicted == answer
        correct3 = answer in ranked

        if correct1:
            top1_correct[method] += 1

        if correct3:
            top3_correct[method] += 1

        status = "OK" if correct1 else "WRONG"

        print(
            f"{method:<8} -> {predicted:<20} "
            f"Top 3: {ranked} {status}"
        )

        results.append({
            "question": question,
            "type": qtype,
            "expected": answer,
            "method": method,
            "predicted": predicted,
            "top3": ", ".join(ranked),
            "top1_correct": correct1,
            "top3_correct": correct3
        })


# 9. Print accuracy
total = len(queries)

print("\n========== FINAL ACCURACY ==========")

for method in methods:

    print(
        f"{method}: Top-1 = "
        f"{top1_correct[method]}/{total}, "
        f"Top-3 = {top3_correct[method]}/{total}"
    )


# 10. Accuracy by question type
print("\n========== ACCURACY BY QUESTION TYPE ==========")

types = sorted(set(q["type"] for q in queries))

for qtype in types:

    print("\nQuestion type:", qtype)

    for method in methods:

        correct = sum(
            1 for r in results
            if r["type"] == qtype
            and r["method"] == method
            and r["top1_correct"]
        )

        count = sum(
            1 for r in results
            if r["type"] == qtype
            and r["method"] == method
        )

        print(f"{method}: {correct}/{count}")


# 11. Save results to CSV
with open(
    BASE_DIR / "results.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)

print("\nSaved results.csv")


# 12. Create accuracy chart
x = range(len(methods))
width = 0.35

top1_values = [top1_correct[m] for m in methods]
top3_values = [top3_correct[m] for m in methods]

plt.figure(figsize=(9, 5))

plt.bar(
    [i - width / 2 for i in x],
    top1_values,
    width,
    label="Top-1 Accuracy"
)

plt.bar(
    [i + width / 2 for i in x],
    top3_values,
    width,
    label="Top-3 Accuracy"
)

plt.xticks(list(x), methods)
plt.ylabel("Number of Correct Answers")
plt.xlabel("Search Methods")
plt.title("TF-IDF vs BM25 vs Dense Embeddings")
plt.legend()
plt.tight_layout()

plt.savefig(BASE_DIR / "accuracy.png")
plt.show()

print("Saved accuracy.png")
print("\nExperiment completed successfully!")
