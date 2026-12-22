"""Split labour_law.txt into articles, then embed them. Run once."""
import json, re

ARTICLE = re.compile(r"^[#*\s(]*(?:ال)?ماد[ةه]\s*[(\[]?\s*(\d+)\s*[)\]]?[\s:\-–*]*(.*)$")
ISSUING = re.compile(r"^[#*\s(]*(المادة\s+[^\d():]{3,30}?)[\s)*:]*$")
HEADING = re.compile(r"^[#*\s(]*(الكتاب|الباب|الفصل)\s")


def split(text):
    articles, heads, current = [], {}, None
    levels = ["الكتاب", "الباب", "الفصل"]
    for line in text.splitlines():
        line = line.strip()
        if not line or line.isdigit():
            continue
        head, art, issue = HEADING.match(line), ARTICLE.match(line), ISSUING.match(line)
        if head and len(line) < 100:
            level = levels.index(head.group(1))
            heads = {k: v for k, v in heads.items() if k < level}
            heads[level] = line.strip("#* ()")
            current = None
        elif art or issue:
            label = f"مادة {int(art.group(1))}" if art else f"{issue.group(1)} (إصدار)"
            current = {"id": f"a{len(articles)}", "article": label,
                       "path": " / ".join(heads[k] for k in sorted(heads)),
                       "text": art.group(2) if art else ""}
            articles.append(current)
        elif current:
            current["text"] = (current["text"] + "\n" + line).strip()
    return [a for a in articles if a["text"]]


def main():
    import chromadb
    from sentence_transformers import SentenceTransformer

    with open("labour_law.txt", encoding="utf-8-sig") as f:
        articles = split(f.read())
    numbers = [int(a["article"].split()[1]) for a in articles if "إصدار" not in a["article"]]
    if not numbers:
        raise SystemExit("No articles found. Check the format of labour_law.txt")
    print(f"{len(articles)} chunks, highest article {max(numbers)}")
    print("Missing:", sorted(set(range(1, max(numbers) + 1)) - set(numbers)))
    print("Duplicated:", sorted({n for n in numbers if numbers.count(n) > 1}))

    with open("articles.json", "w", encoding="utf-8") as f:
        json.dump(articles, f, ensure_ascii=False, indent=1)

    model = SentenceTransformer("BAAI/bge-m3")
    docs = [f"{a['path']}\n{a['article']}\n{a['text']}" for a in articles]
    vectors = model.encode(docs, normalize_embeddings=True, batch_size=8,
                           show_progress_bar=True).tolist()
    client = chromadb.PersistentClient("db")
    if "labour" in [getattr(c, "name", c) for c in client.list_collections()]:
        client.delete_collection("labour")
    db = client.create_collection("labour", metadata={"hnsw:space": "cosine"})
    db.add(ids=[a["id"] for a in articles], embeddings=vectors, documents=docs)


if __name__ == "__main__":
    main()
