"""Questions 9 à 12 : embeddings, construction et rechargement de la base, premier test du retriever."""
import math
import shutil

from common import ROOT, Timer, load_corpus, main, save, titles

# Question 9 : dimension des embeddings, et pourquoi on ne mélange pas deux modèles
emb = main.get_embeddings()
v = emb.embed_query("Qu'est-ce qu'un GAN ?")
print(f"{main.EMBEDDING_MODEL} : vecteur de dimension {len(v)}, norme {math.sqrt(sum(x * x for x in v)):.3f}")
other = main.get_embeddings("all-minilm")
w = other.embed_query("Qu'est-ce qu'un GAN ?")
print(f"all-minilm : vecteur de dimension {len(w)}")


def cos(a, b):
    return sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


pairs = [("Qu'est-ce qu'un GAN ?", "Les réseaux antagonistes génératifs opposent un générateur et un discriminateur."),
         ("Qu'est-ce qu'un GAN ?", "Midjourney est une société basée à San Francisco.")]
sims = {}
for name, model in [(main.EMBEDDING_MODEL, emb), ("all-minilm", other)]:
    sims[name] = [round(cos(model.embed_query(a), model.embed_query(b)), 3) for a, b in pairs]
    print(f"{name:<10} similarité cosinus : pertinent {sims[name][0]}   hors sujet {sims[name][1]}")

# Questions 11 et 12 : construction de la base, puis rechargement
db = ROOT / main.PERSIST_DIR
shutil.rmtree(db, ignore_errors=True)
docs = load_corpus()
with Timer() as t_build:
    store = main.get_vectorstore(documents=docs)
with Timer() as t_reload:
    store2 = main.get_vectorstore()
print(f"Construction : {t_build.seconds:.1f} s   rechargement : {t_reload.seconds:.2f} s   "
      f"({store2._collection.count()} chunks)")

retriever = store2.as_retriever(search_kwargs={"k": 4})
res = retriever.invoke("Qui a créé LLaMA ?")
print("\nQui a créé LLaMA ? →", titles(res))
for d in res:
    print("   ", d.page_content[:150].replace("\n", " "), "…")

save("q09_q12", {
    "dim": len(v), "dim_minilm": len(w), "similarities": sims, "pairs": pairs,
    "build_seconds": round(t_build.seconds, 1), "reload_seconds": round(t_reload.seconds, 2),
    "n_chunks": store2._collection.count(),
    "llama": [{"title": d.metadata["title"], "text": d.page_content[:300]} for d in res],
})
