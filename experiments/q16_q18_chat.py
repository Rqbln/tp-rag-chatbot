"""Questions 16 à 18 : tests du chatbot, consigne « uniquement le contexte », questions difficiles."""
from common import Timer, main, save, titles

retriever = main.get_retriever()
llm = main.get_llm()
llm.invoke("Bonjour")  # chargement du modèle en mémoire, pour que les temps mesurés soient comparables


def run(question, prompt=main.RAG_PROMPT, k_print=True):
    with Timer() as t:
        answer, docs = main.rag_answer(question, retriever, stream=False, prompt=prompt, llm=llm)
    row = {"question": question, "answer": answer, "sources": main.sources_of(docs), "titles": titles(docs),
           "seconds": round(t.seconds, 1),
           "chunks": [{"title": d.metadata["title"], "text": d.page_content} for d in docs]}
    if k_print:
        print(f"\n### {question}   ({t.seconds:.1f} s)\n{answer}\nSources : {row['titles']}")
    return row


# Question 16
q16 = [run(q) for q in ["Qui a développé Stable Diffusion ?",
                        "Quelle est la différence entre un GAN et un modèle de diffusion ?",
                        "En quelle année ChatGPT a-t-il été lancé ?",
                        "Quelle est la capitale de l'Australie ?"]]
save("q16", q16)

# Question 17 : sans la consigne « uniquement à partir du contexte »
print("\n======== Question 17 : prompt sans la consigne")
q17 = [run(q, prompt=main.OPEN_PROMPT) for q in ["Quelle est la capitale de l'Australie ?",
                                                 "Qui a fondé l'entreprise Anthropic ?"]]
q17.append(run("Qui a fondé l'entreprise Anthropic ?"))  # même question avec la consigne, pour comparer
save("q17", q17)

# Question 18 : questions candidates
print("\n======== Question 18 : questions difficiles")
q18 = [run(q) for q in [
    "Quelle est la différence entre Midjourney et DALL-E ?",
    "Combien de paramètres compte le plus gros modèle LLaMA ?",
    "Quel est le premier modèle GPT, et quand est-il sorti ?",
    "Quelles entreprises ont été poursuivies en justice par des artistes, et pourquoi ?",
    "Cite tous les modèles de la famille Gemini.",
    "Quel modèle a été publié en premier : DALL-E ou Stable Diffusion ?",
]]
save("q18", q18)
