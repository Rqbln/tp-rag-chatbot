"""Questions 5 et 7 : la page ChatGPT, puis le corpus découpé en chunks."""
import re
from collections import Counter

from common import load_corpus, main, save

# Question 5
text = main.get_wikipedia_page("ChatGPT")
headings = [line for line in text.splitlines() if re.match(r"^=+ .* =+$", line)]
print(f"Page ChatGPT : {len(text)} caractères, {len(text.split())} mots, {len(headings)} titres de section")
print("Premiers titres :", headings[:8])
print("Extrait autour du premier titre :", repr(text[text.index(headings[0]) - 80:text.index(headings[0]) + 60]))

# Question 6 : test de la gestion d'erreur (page inexistante)
missing = main.load_documents(["Page_qui_n_existe_pas_du_tout_123"])

# Question 7
docs = load_corpus()
chunks = main.split_documents(docs)
per_page = Counter(c.metadata["title"] for c in chunks)
lengths = [len(c.page_content) for c in chunks]
print(f"\n{len(docs)} documents, {sum(len(d.page_content) for d in docs)} caractères au total")
print(f"{len(chunks)} chunks (chunk_size=1000, chunk_overlap=200), longueur moyenne {sum(lengths) / len(lengths):.0f}")
for title, n in per_page.most_common():
    size = next(len(d.page_content) for d in docs if d.metadata["title"] == title)
    print(f"  {title:<40} {size:>7} caractères  {n:>4} chunks")
print("Métadonnées d'un chunk :", chunks[100].metadata)
for size in (300, 2000):
    print(f"chunk_size={size} : {len(main.split_documents(docs, size, min(200, size // 5)))} chunks")

save("q05_q07", {
    "chatgpt_chars": len(text), "chatgpt_headings": headings[:12], "n_headings": len(headings),
    "n_docs": len(docs), "total_chars": sum(len(d.page_content) for d in docs),
    "n_chunks": len(chunks), "per_page": dict(per_page.most_common()),
    "page_chars": {d.metadata["title"]: len(d.page_content) for d in docs},
    "chunk_metadata_example": chunks[100].metadata,
})
