import json, re
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


def normalize(text):
    """Used only for keyword search. The original text is what we display."""
    text = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", text)
    return re.sub("[أإآ]", "ا", text).replace("ى", "ي").replace("ة", "ه")


def tokens(text):
    words = re.findall(r"\w+", normalize(text))
    return [w[2:] if w.startswith("ال") and len(w) > 4 else w for w in words]


class Searcher:
    def __init__(self):
        with open("articles.json", encoding="utf-8") as f:
            self.articles = {a["id"]: a for a in json.load(f)}
        self.ids = list(self.articles)
        self.model = SentenceTransformer("BAAI/bge-m3")
        self.db = chromadb.PersistentClient("db").get_collection("labour")
        self.bm25 = BM25Okapi([tokens(self.articles[i]["text"]) for i in self.ids])

    def search(self, query, k=8):
        vector = self.model.encode(query, normalize_embeddings=True).tolist()
        by_meaning = self.db.query(query_embeddings=[vector], n_results=20)["ids"][0]
        scores = self.bm25.get_scores(tokens(query))
        ranked = sorted(zip(scores, self.ids), reverse=True)[:20]
        by_words = [i for s, i in ranked if s > 0]
        fused = {}  # reciprocal rank fusion
        for results in (by_meaning, by_words):
            for rank, i in enumerate(results):
                fused[i] = fused.get(i, 0) + 1 / (60 + rank)
        best = sorted(fused, key=fused.get, reverse=True)[:k]
        return [self.articles[i] for i in best]
