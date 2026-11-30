"""Bonus 29 à 37 (sauf 35, qui demande des clés OpenAI et Mistral). Usage : python bonus.py [29 30 31 ...]"""
import sys
import statistics

import tiktoken
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from common import REFERENCE, Timer, evaluate, load_corpus, main, save, titles

DOCS = load_corpus()
LLM = main.get_llm()
LLM.invoke("Bonjour")  # charge le modèle avant de mesurer des temps
HARD = ["Cite tous les modèles de la famille Gemini.",
        "Quel modèle a été publié en premier : DALL-E ou Stable Diffusion ?",
        "Quelle est la différence entre un GAN et un modèle de diffusion ?"]


def answer_with(retriever, question, prompt=main.RAG_PROMPT, llm=LLM):
    with Timer() as t:
        answer, docs = main.rag_answer(question, retriever, stream=False, prompt=prompt, llm=llm)
    return answer, docs, t.seconds


def run_reference(retriever, llm=LLM, label=""):
    rows = []
    for spec in REFERENCE:
        answer, docs, seconds = answer_with(retriever, spec["question"], llm=llm)
        rows.append({"question": spec["question"], "answer": answer, "titles": titles(docs), "seconds": round(seconds, 1),
                     "context_chars": sum(len(d.page_content) for d in docs), **evaluate(spec, answer, docs)})
    ctx, ans = sum(r["context_ok"] for r in rows), sum(r["answer_ok"] for r in rows)
    print(f"{label:<28} contexte {ctx}/5   réponse {ans}/5   "
          f"{statistics.mean(r['context_chars'] for r in rows):>6.0f} car. de contexte   "
          f"{statistics.mean(r['seconds'] for r in rows):.1f} s/question")
    return rows


# --- 29 : multi-query + Reciprocal Rank Fusion ---------------------------------------
REWRITE = ChatPromptTemplate.from_messages([
    ("system", "Propose exactement 3 reformulations différentes de la question de l'utilisateur, pour une recherche "
               "dans des articles de Wikipedia en français. Une reformulation par ligne, sans numéro ni commentaire."),
    ("human", "{question}"),
])


class MultiQueryRetriever:
    """3 reformulations + la question d'origine, une recherche chacune, fusion par Reciprocal Rank Fusion."""

    def __init__(self, base, k=4, c=60):
        self.base, self.k, self.c = base, k, c
        self.rewrite = REWRITE | LLM | StrOutputParser()
        self.last_queries = []

    def invoke(self, question):
        lines = [l.strip(" -•\t") for l in self.rewrite.invoke({"question": question}).splitlines() if l.strip()]
        self.last_queries = [question] + lines[:3]
        scores, by_id = {}, {}
        for q in self.last_queries:
            for rank, d in enumerate(self.base.invoke(q), start=1):
                key = (d.metadata["title"], d.page_content[:80])
                by_id[key] = d
                scores[key] = scores.get(key, 0.0) + 1.0 / (self.c + rank)
        best = sorted(scores, key=scores.get, reverse=True)[:self.k]
        return [by_id[key] for key in best]


def bonus29():
    print("\n=== 29 : multi-query + RRF")
    base = main.get_retriever(k=4)
    multi = MultiQueryRetriever(base)
    out = {"simple": run_reference(base, label="recherche simple"),
           "multi": run_reference(multi, label="multi-query + RRF"), "hard": []}
    for q in HARD:
        a1, d1, _ = answer_with(base, q)
        a2, d2, _ = answer_with(multi, q)
        out["hard"].append({"question": q, "queries": multi.last_queries, "simple": {"answer": a1, "titles": titles(d1)},
                            "multi": {"answer": a2, "titles": titles(d2)}})
        print(f"\n{q}\n  reformulations : {multi.last_queries[1:]}\n  simple : {titles(d1)}\n    {a1}\n"
              f"  multi  : {titles(d2)}\n    {a2}")
    save("bonus29", out)


# --- 30 : chunk_size et k -------------------------------------------------------------
def bonus30():
    print("\n=== 30 : chunk_size x k")
    table = []
    for size in (300, 1000, 2000):
        overlap = 200 if size == 1000 else size // 5
        store = main.get_vectorstore(chunk_size=size, chunk_overlap=overlap, documents=DOCS)
        for k in (2, 4, 8):
            rows = run_reference(store.as_retriever(search_kwargs={"k": k}), label=f"chunk {size}, k = {k}")
            table.append({"chunk_size": size, "overlap": overlap, "k": k, "n_chunks": store._collection.count(),
                          "context_ok": sum(r["context_ok"] for r in rows), "answer_ok": sum(r["answer_ok"] for r in rows),
                          "context_chars": round(statistics.mean(r["context_chars"] for r in rows)),
                          "seconds": round(statistics.mean(r["seconds"] for r in rows), 1), "rows": rows})
    save("bonus30", table)


# --- 31 : MMR -------------------------------------------------------------------------
def bonus31():
    print("\n=== 31 : similarité contre MMR")
    sim = main.get_retriever(k=4)
    mmr = main.get_retriever(k=4, search_type="mmr", fetch_k=20, lambda_mult=0.5)
    out = {"similarity": run_reference(sim, label="similarité"), "mmr": run_reference(mmr, label="MMR (lambda 0,5)"),
           "hard": []}
    for q in HARD:
        a1, d1, _ = answer_with(sim, q)
        a2, d2, _ = answer_with(mmr, q)
        out["hard"].append({"question": q, "similarity": {"answer": a1, "titles": titles(d1)},
                            "mmr": {"answer": a2, "titles": titles(d2)}})
        print(f"\n{q}\n  similarité ({len(set(titles(d1)))} pages) : {titles(d1)}\n    {a1}\n"
              f"  MMR        ({len(set(titles(d2)))} pages) : {titles(d2)}\n    {a2}")
    save("bonus31", out)


# --- 32 : mémoire conversationnelle ---------------------------------------------------
def bonus32():
    print("\n=== 32 : mémoire conversationnelle")
    retriever = main.get_retriever()
    first = "Qu'est-ce que LLaMA ?"
    a1, d1, _ = answer_with(retriever, first)
    history = [("user", first), ("assistant", a1)]
    follow = "Et qui l'a créé ?"
    raw, draw, _ = answer_with(retriever, follow)
    rewritten = main.condense_question(follow, history, llm=LLM)
    mem, dmem, _ = answer_with(retriever, rewritten)
    out = {"first": {"question": first, "answer": a1},
           "without": {"question": follow, "answer": raw, "titles": titles(draw)},
           "with": {"rewritten": rewritten, "answer": mem, "titles": titles(dmem)}}
    print(f"{first} → {a1}\n\nSans mémoire : « {follow} » → {titles(draw)}\n  {raw}\n"
          f"\nAvec mémoire : « {rewritten} » → {titles(dmem)}\n  {mem}")
    save("bonus32", out)


# --- 33 : citations -------------------------------------------------------------------
def bonus33():
    print("\n=== 33 : citations [n]")
    retriever = main.get_retriever()
    out = []
    for q in ["Qui a inventé les réseaux antagonistes génératifs, et dans quelles circonstances ?",
              "Quelles entreprises ont été poursuivies en justice par des artistes, et pourquoi ?"]:
        answer, docs, _ = answer_with(retriever, q, prompt=main.CITATION_PROMPT)
        out.append({"question": q, "answer": answer, "titles": titles(docs)})
        print(f"\n{q}\n{answer}\nPassages : " + ", ".join(f"[{i}] {t}" for i, t in enumerate(titles(docs), 1)))
    save("bonus33", out)


# --- 34 : coûts -----------------------------------------------------------------------
def bonus34():
    print("\n=== 34 : nombre de tokens et coût")
    enc = tiktoken.get_encoding("o200k_base")  # tokenizer des modèles OpenAI récents
    retriever = main.get_retriever()
    rows = []
    for spec in REFERENCE:
        answer, docs, _ = answer_with(retriever, spec["question"])
        messages = main.RAG_PROMPT.format_messages(context=main.format_docs(docs), question=spec["question"])
        prompt_tokens = sum(len(enc.encode(m.content)) + 4 for m in messages)
        rows.append({"question": spec["question"], "input_tokens": prompt_tokens, "output_tokens": len(enc.encode(answer))})
    chunks = main.split_documents(DOCS)
    index_tokens = sum(len(enc.encode(c.page_content)) for c in chunks)
    corpus_tokens = sum(len(enc.encode(d.page_content)) for d in DOCS)
    inp = statistics.mean(r["input_tokens"] for r in rows)
    out = statistics.mean(r["output_tokens"] for r in rows)
    print(f"Par question : {inp:.0f} tokens en entrée, {out:.0f} en sortie")
    print(f"Indexation : {index_tokens} tokens à vectoriser ({corpus_tokens} sans le chevauchement)")
    save("bonus34", {"rows": rows, "mean_input": round(inp), "mean_output": round(out),
                     "index_tokens": index_tokens, "corpus_tokens": corpus_tokens, "n_chunks": len(chunks)})


# --- 36 : modèles locaux --------------------------------------------------------------
def bonus36():
    print("\n=== 36 : modèles locaux (chat et embeddings)")
    retriever = main.get_retriever()
    chat = {}
    for model in ["mistral-small:24b", "qwen2.5:7b", "mistral:7b", "llama3.1:8b-instruct-q8_0"]:
        llm = main.get_llm(model)
        llm.invoke("Bonjour")
        chat[model] = run_reference(retriever, llm=llm, label=model)
    emb = {}
    for model in ["bge-m3", "all-minilm"]:
        store = main.get_vectorstore(embedding_model=model, documents=DOCS)
        r = store.as_retriever(search_kwargs={"k": 4})
        hits = [evaluate(spec, "", r.invoke(spec["question"])) for spec in REFERENCE]
        emb[model] = {"context_ok": sum(h["context_ok"] for h in hits), "page_ok": sum(h["page_ok"] for h in hits)}
        print(f"embeddings {model:<12} page attendue retrouvée {emb[model]['page_ok']}/5   "
              f"faits attendus dans le contexte {emb[model]['context_ok']}/5")
    save("bonus36", {"chat": chat, "embeddings": emb})


# --- 37 : évaluation automatique ------------------------------------------------------
JUDGE = ChatPromptTemplate.from_messages([
    ("system", "Tu évalues un assistant. Voici le contexte qu'il a reçu, puis sa réponse. Toutes les informations de la "
               "réponse sont-elles justifiées par le contexte ? Une réponse « je ne sais pas » est considérée comme "
               "justifiée. Réponds uniquement par OUI ou NON.\n\nContexte :\n{context}"),
    ("human", "Réponse à évaluer :\n{answer}"),
])


def bonus37():
    print("\n=== 37 : évaluation automatique (rappel du contexte, exactitude, fidélité)")
    judge = JUDGE | LLM | StrOutputParser()
    out = {}
    for label, prompt in [("avec la consigne", main.RAG_PROMPT), ("sans la consigne", main.OPEN_PROMPT)]:
        retriever = main.get_retriever(k=2, chunk_size=300, chunk_overlap=60, documents=DOCS)  # réglage pauvre
        rows = []
        for spec in REFERENCE + [{"question": "Qui a fondé l'entreprise Anthropic ?", "page": "-", "keywords": [["Amodei"]]}]:
            answer, docs, _ = answer_with(retriever, spec["question"], prompt=prompt)
            verdict = judge.invoke({"context": main.format_docs(docs), "answer": answer}).strip().upper()
            rows.append({"question": spec["question"], "answer": answer, "faithful": verdict.startswith("OUI"),
                         **evaluate(spec, answer, docs)})
        out[label] = rows
        print(f"{label:<18} contexte {sum(r['context_ok'] for r in rows)}/6   réponse exacte "
              f"{sum(r['answer_ok'] for r in rows)}/6   fidèle au contexte {sum(r['faithful'] for r in rows)}/6")
        for r in rows:
            print(f"   ctx={'o' if r['context_ok'] else '-'} rep={'o' if r['answer_ok'] else '-'} "
                  f"fid={'o' if r['faithful'] else '-'}  {r['question']} → {r['answer'][:110]!r}")
    save("bonus37", out)


if __name__ == "__main__":
    for name in sys.argv[1:] or ["29", "30", "31", "32", "33", "34", "36", "37"]:
        globals()[f"bonus{name}"]()
