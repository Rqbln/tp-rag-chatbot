"""Question 10 : recherche par mots-clés (BM25) contre recherche par embeddings, sur les mêmes chunks."""
import re
import unicodedata

from langchain_community.retrievers import BM25Retriever

from common import load_corpus, main, save, titles


def words(text):
    """Découpage simple pour BM25 : minuscules, sans accents, mots de 2 lettres ou plus."""
    text = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return re.findall(r"[a-z0-9]{2,}", text)


chunks = main.split_documents(load_corpus())
bm25 = BM25Retriever.from_documents(chunks, preprocess_func=words, k=4)
dense = main.get_vectorstore().as_retriever(search_kwargs={"k": 4})

# (question, ce qui compte comme réussite) : "page:Titre" = un chunk de cette page, sinon texte attendu dans un chunk
QUERIES = [
    # paraphrases et autre langue : aucun mot en commun avec le passage utile
    ("Who came up with the idea of two neural nets competing against each other?", "page:Réseaux antagonistes génératifs"),
    ("Which company is behind the Llama family of models?", "page:LLaMA"),
    ("Comment une machine apprend-elle seule en étant punie ou félicitée ?", "page:Apprentissage par renforcement"),
    ("Quel logiciel transforme une phrase en tableau ou en photo ?", "page:DALL-E"),
    ("Comment un modèle apprend-il sans que des humains annotent les données ?", "page:Apprentissage auto-supervisé"),
    # termes exacts, rares ou codes : le sens général ne suffit pas
    ("Combien de GPU A100 ont servi à entraîner le modèle ?", "A100"),
    ("Que s'est-il passé le 18 avril 2024 ?", "18 avril 2024"),
    ("Qu'est-ce que LAION-Aesthetics V2 ?", "LAION-Aesthetics"),
    ("Sur quelle architecture repose Stable Cascade ?", "Würstchen"),
    ("Que dit la licence OpenRAIL-M ?", "OpenRAIL-M"),
]


def first_rank(docs, expected):
    """Rang (1 à k) du premier chunk utile, ou None."""
    for rank, d in enumerate(docs, start=1):
        if expected.startswith("page:") and d.metadata["title"] == expected[5:]:
            return rank
        if not expected.startswith("page:") and expected.lower() in d.page_content.lower():
            return rank
    return None


rows = []
for q, expected in QUERIES:
    row = {"question": q, "expected": expected}
    for name, retriever in [("bm25", bm25), ("embeddings", dense)]:
        docs = retriever.invoke(q)
        rank = first_rank(docs, expected)
        row[name] = {"titles": titles(docs), "hit": rank is not None, "rank": rank}
    rows.append(row)
    print(f"\n{q}  (attendu : {expected})")
    for name in ("bm25", "embeddings"):
        print(f"  {name:<10} rang {row[name]['rank'] or '-'}  {row[name]['titles']}")
for name in ("bm25", "embeddings"):
    mrr = lambda rs: sum(1 / r[name]["rank"] for r in rs if r[name]["rank"]) / len(rs)
    print(f"{name} : paraphrases {sum(r[name]['hit'] for r in rows[:5])}/5 (MRR {mrr(rows[:5]):.2f})   "
          f"termes exacts {sum(r[name]['hit'] for r in rows[5:])}/5 (MRR {mrr(rows[5:]):.2f})")
save("q10_bm25", rows)
