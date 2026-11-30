"""Bonus 35 (et questions 4, 9, 16 avec l'API) : mêmes questions avec deux fournisseurs.
Usage : python q35_providers.py mistral   puis   python q35_providers.py ollama   puis   python q35_providers.py compare
Chaque fournisseur tourne dans son propre processus, car main.py lit la configuration à l'import."""
import json
import os
import sys

provider = sys.argv[1]
if provider != "compare":
    os.environ["LLM_PROVIDER"] = provider

from common import OUT, REFERENCE, Timer, evaluate, load_corpus, save, titles  # noqa: E402

if provider == "compare":
    runs = {p: json.loads((OUT / f"q35_{p}.json").read_text(encoding="utf-8")) for p in ("ollama", "mistral")}
    for p, r in runs.items():
        print(f"{p:<8} {r['chat_model']} / {r['embedding_model']} (dim {r['dim']})   indexation {r['index_seconds']} s   "
              f"contexte {sum(x['context_ok'] for x in r['rows'])}/5   réponse {sum(x['answer_ok'] for x in r['rows'])}/5   "
              f"{sum(x['seconds'] for x in r['rows']) / 5:.1f} s/question")
    for i, spec in enumerate(REFERENCE):
        print(f"\n{spec['question']}")
        for p, r in runs.items():
            print(f"  {p:<8} {r['rows'][i]['titles']}\n           {r['rows'][i]['answer'][:200]!r}")
    sys.exit()

import main  # noqa: E402

print(f"Fournisseur : {main.PROVIDER} (chat : {main.CHAT_MODEL}, embeddings : {main.EMBEDDING_MODEL})")  # question 4
dim = len(main.get_embeddings().embed_query("Qu'est-ce qu'un GAN ?"))                                   # question 9
print("Dimension des embeddings :", dim)
with Timer() as t_index:
    retriever = main.get_vectorstore(documents=load_corpus()).as_retriever(search_kwargs={"k": 4})
llm = main.get_llm()
llm.invoke("Bonjour")

questions = [{"question": q, "page": "-", "keywords": []} for q in [
    "Qui a développé Stable Diffusion ?", "Quelle est la différence entre un GAN et un modèle de diffusion ?",
    "En quelle année ChatGPT a-t-il été lancé ?", "Quelle est la capitale de l'Australie ?"]]          # question 16
rows, q16 = [], []
for spec in REFERENCE + questions:
    with Timer() as t:
        answer, docs = main.rag_answer(spec["question"], retriever, stream=False, llm=llm)
    row = {"question": spec["question"], "answer": answer, "titles": titles(docs), "seconds": round(t.seconds, 1),
           **evaluate(spec, answer, docs)}
    (rows if spec in REFERENCE else q16).append(row)
    print(f"\n{spec['question']}  ({t.seconds:.1f} s)  {titles(docs)}\n  {answer}")

save(f"q35_{provider}", {"provider": main.PROVIDER, "chat_model": main.CHAT_MODEL, "embedding_model": main.EMBEDDING_MODEL,
                         "dim": dim, "index_seconds": round(t_index.seconds, 1), "rows": rows, "q16": q16})
