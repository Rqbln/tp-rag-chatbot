"""Interface web Streamlit du chatbot RAG (parties 6 et 8). Lancement : streamlit run app.py"""

import os

import streamlit as st

# Question 25 : en ligne, il n'y a pas de .env. Les secrets Streamlit sont recopiés dans os.environ
# AVANT l'import de main.py, qui lit la configuration au moment de son import.
for key in ("MISTRAL_API_KEY", "OPENAI_API_KEY", "LLM_PROVIDER"):
    try:
        if key in st.secrets and not os.getenv(key):
            os.environ[key] = str(st.secrets[key])
    except Exception:  # en local, sans .streamlit/secrets.toml, st.secrets lève une exception
        pass

from main import (CHAT_MODEL, CITATION_PROMPT, EMBEDDING_MODEL, PROVIDER,  # noqa: E402
                  condense_question, get_bm25_retriever, get_retriever, provider_available, rag_answer, sources_of)

st.set_page_config(page_title="Chatbot RAG : IA générative", page_icon=":books:")
st.title("Chatbot RAG : l'IA générative d'après Wikipedia")


@st.cache_resource(show_spinner="Vérification du modèle de langage...")
def llm_ready():
    return provider_available()


@st.cache_resource(show_spinner="Construction de l'index (une seule fois)...")
def load_retriever(full_rag):
    """Construit (ou recharge) l'index une seule fois pour toutes les sessions."""
    return get_retriever() if full_rag else get_bm25_retriever()


FULL_RAG = llm_ready()
if FULL_RAG:
    st.caption(f"Corpus : 12 pages Wikipedia en français · fournisseur : {PROVIDER} · "
               f"chat : {CHAT_MODEL} · embeddings : {EMBEDDING_MODEL}")
else:
    st.caption("Corpus : 12 pages Wikipedia en français · mode recherche seule (BM25)")
    st.info("**Mode démonstration : recherche seule.** Aucun modèle de langage n'est configuré sur ce serveur "
            "(pas de clé API, pas de serveur Ollama). Le chatbot affiche les passages les plus pertinents et leurs "
            "sources, sans rédiger de réponse. Pour la version complète, lancez l'application en local "
            "avec Ollama ou une clé Mistral / OpenAI (voir le README).")
retriever = load_retriever(FULL_RAG)

with st.sidebar:
    st.header("Réglages")
    use_memory = st.toggle("Mémoire de la conversation", value=FULL_RAG, disabled=not FULL_RAG,
                           help="Reformule les questions de suivi (« Et qui l'a créé ? ») avant la recherche.")
    use_citations = st.toggle("Citer les passages [n]", value=FULL_RAG, disabled=not FULL_RAG)
    if st.button("Nouvelle conversation"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []


def show_answer(message):
    """Affiche une réponse, ses sources cliquables et les passages récupérés."""
    st.markdown(message["content"])
    if message.get("sources"):
        st.markdown("**Sources :** " + " · ".join(
            f"[{url.rsplit('/', 1)[-1].replace('_', ' ')}]({url})" for url in message["sources"]))
    if message.get("passages"):
        with st.expander(f"Passages récupérés ({len(message['passages'])})"):
            if message.get("search_query") and message["search_query"] != message.get("question"):
                st.caption(f"Question reformulée pour la recherche : {message['search_query']}")
            for i, (title, text) in enumerate(message["passages"], start=1):
                st.markdown(f"**[{i}] {title}**")
                st.text(text)


# Historique de la conversation
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            show_answer(message)
        else:
            st.markdown(message["content"])

if question := st.chat_input("Posez une question sur l'IA générative"):
    history = [(m["role"], m["content"]) for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if FULL_RAG:
            with st.spinner("Recherche des passages et génération de la réponse..."):
                search_query = condense_question(question, history) if use_memory else question
                answer, docs = rag_answer(search_query, retriever, stream=False,
                                          **({"prompt": CITATION_PROMPT} if use_citations else {}))
        else:  # mode dégradé : pas de génération, seulement la recherche
            search_query = question
            docs = retriever.invoke(question)
            excerpt = lambda t: t[:350].replace("\n", " ") + ("…" if len(t) > 350 else "")
            answer = ("*Recherche seule (BM25), sans génération : les passages les plus pertinents.*\n\n"
                      + "\n\n".join(f"**[{i}] {d.metadata['title']}** : {excerpt(d.page_content)}"
                                      for i, d in enumerate(docs, start=1)))
        message = {
            "role": "assistant",
            "content": answer,
            "question": question,
            "search_query": search_query,
            "sources": sources_of(docs),
            "passages": [(d.metadata.get("title", "?"), d.page_content) for d in docs],
        }
        show_answer(message)
    st.session_state.messages.append(message)
