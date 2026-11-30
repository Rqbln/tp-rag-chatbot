"""
TP : Chatbot basé sur un RAG (Retrieval-Augmented Generation)
Code de départ complété (parties 1 à 4), plus les fonctions utilisées par app.py et les bonus.
"""

import os
import time

import requests
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# --- Configuration (fournie, avec un troisième fournisseur local) ----------------
# Fournisseur : "openai", "mistral" ou "ollama" (modèles locaux, bonus 36).
# Par défaut : openai si OPENAI_API_KEY est renseignée, sinon mistral si MISTRAL_API_KEY l'est, sinon ollama.
PROVIDER = os.getenv("LLM_PROVIDER") or (
    "openai" if os.getenv("OPENAI_API_KEY") else "mistral" if os.getenv("MISTRAL_API_KEY") else "ollama")
PROVIDER = PROVIDER.strip().lower()
DEFAULT_MODELS = {
    "openai": ("gpt-6-luna", "text-embedding-3-small"),
    "mistral": ("mistral-small-latest", "mistral-embed"),
    "ollama": ("mistral-small:24b", "bge-m3"),
}
if PROVIDER not in DEFAULT_MODELS:
    raise ValueError(f"LLM_PROVIDER inconnu : '{PROVIDER}' (attendu : openai, mistral ou ollama)")
CHAT_MODEL = os.getenv("CHAT_MODEL", DEFAULT_MODELS[PROVIDER][0])
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", DEFAULT_MODELS[PROVIDER][1])
# Une base par fournisseur (et par modèle d'embeddings) : des embeddings de modèles différents
# ne sont pas compatibles
# (chemin relatif au dossier de main.py, quel que soit le dossier depuis lequel on lance le programme)
PERSIST_DIR = os.getenv("CHROMA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), f"chroma_db_{PROVIDER}"))
OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 4

PAGES = [
    "Intelligence_artificielle_générative",
    "Transformeur_génératif_préentraîné",
    "Google_Gemini",
    "Grand_modèle_de_langage",
    "ChatGPT",
    "LLaMA",
    "Réseaux_antagonistes_génératifs",
    "Apprentissage_auto-supervisé",
    "Apprentissage_par_renforcement",
    "DALL-E",
    "Midjourney",
    "Stable_Diffusion"
]


# --- Modèles (fournis) : utilisez get_embeddings() et get_llm() dans votre code ---

def get_embeddings(model=None):
    """Renvoie le modèle d'embeddings du fournisseur choisi."""
    model = model or EMBEDDING_MODEL
    if PROVIDER == "ollama":
        from langchain_ollama import OllamaEmbeddings
        return OllamaEmbeddings(model=model, base_url=OLLAMA_URL)
    if PROVIDER == "mistral":
        from langchain_mistralai import MistralAIEmbeddings
        from tokenizers import Regex, Tokenizer, models, pre_tokenizers
        # Sans tokenizer fourni, langchain-mistralai tente d'en télécharger un sur Hugging Face
        # (dépôt protégé, échoue derrière un proxy). Il ne sert qu'à grouper les textes par lots :
        # on utilise un tokenizer local « 1 caractère = 1 token », qui surestime volontairement.
        tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), behavior="isolated")
        # max_retries / wait_time : l'offre gratuite limite le débit, on réessaie en cas d'erreur 429
        return MistralAIEmbeddings(model=model, tokenizer=tokenizer,
                                   max_retries=10, wait_time=5)
    from langchain_openai import OpenAIEmbeddings
    return OpenAIEmbeddings(model=model)


def get_llm(model=None):
    """Renvoie le modèle de chat du fournisseur choisi."""
    model = model or CHAT_MODEL
    if PROVIDER == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model, temperature=0, seed=0, base_url=OLLAMA_URL)
    if PROVIDER == "mistral":
        from langchain_mistralai import ChatMistralAI
        return ChatMistralAI(model=model, temperature=0, max_retries=5)
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=model)


def get_wikipedia_page(title: str):
    """
    Retrieve the full text content of a Wikipedia page.

    :param title: str - Title of the Wikipedia page.
    :return: str - Full text content of the page as raw string.
    """
    URL = "https://fr.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "format": "json",
        "titles": title,
        "prop": "extracts",
        "explaintext": True,
        "redirects": 1,  # suit les redirections (sinon une page redirigée revient vide)
    }
    headers = {"User-Agent": "RAG_project/0.0.1"}

    # Ajout : Wikipedia limite le débit (erreur 429). On réessaie quelques fois en attendant de plus en plus.
    for attempt in range(5):
        response = requests.get(URL, params=params, headers=headers, timeout=30)
        if response.status_code not in (429, 503):
            break
        time.sleep(float(response.headers.get("Retry-After", 1)) + 2 ** attempt)
    response.raise_for_status()
    data = response.json()

    page = next(iter(data["query"]["pages"].values()))
    return page["extract"] if "extract" in page else None


def load_documents(pages=PAGES):
    """
    Partie 1 — Télécharge toutes les pages de PAGES et renvoie une liste de Document
    (texte + métadonnées "title" et "source").
    """
    documents = []
    for title in pages:
        try:
            text = get_wikipedia_page(title)
        except requests.RequestException as error:
            print(f"  [ignorée] {title} : échec du téléchargement ({error})")
            continue
        if not text or not text.strip():
            print(f"  [ignorée] {title} : page vide ou introuvable")
            continue
        documents.append(Document(
            page_content=text,
            metadata={"title": title.replace("_", " "),
                      "source": f"https://fr.wikipedia.org/wiki/{title}"},
        ))
    print(f"{len(documents)} pages chargées sur {len(pages)}")
    return documents


def split_documents(documents, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    """Partie 2 — Découpe les documents en chunks (les métadonnées sont recopiées dans chaque chunk)."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(documents)


def get_vectorstore(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, embedding_model=None,
                    persist_dir=PERSIST_DIR, documents=None):
    """
    Parties 2 et 3 — Base Chroma persistée sur le disque. Si elle existe déjà, elle est rechargée
    (question 12) ; sinon, les documents sont chargés, découpés, vectorisés puis stockés.
    """
    embedding_model = embedding_model or EMBEDDING_MODEL
    # Une collection par réglage de découpage et par modèle d'embeddings (bonus 30 et 36)
    name = f"wikipedia_ia_{embedding_model}_{chunk_size}_{chunk_overlap}".replace(":", "-").replace("/", "-")
    vectorstore = Chroma(collection_name=name, embedding_function=get_embeddings(embedding_model),
                         persist_directory=persist_dir, collection_metadata={"hnsw:space": "cosine"})
    count = vectorstore._collection.count()
    if count > 0:
        print(f"Base existante rechargée : {count} chunks ({name})")
        return vectorstore

    chunks = split_documents(documents or load_documents(), chunk_size, chunk_overlap)
    print(f"Indexation de {len(chunks)} chunks avec {embedding_model}...")
    # Identifiants déterministes : relancer une indexation interrompue n'ajoute pas de doublons
    ids = [f"{c.metadata['title']}-{i}" for i, c in enumerate(chunks)]
    for start in range(0, len(chunks), 100):
        vectorstore.add_documents(chunks[start:start + 100], ids=ids[start:start + 100])
    return vectorstore


def get_retriever(k=TOP_K, search_type="similarity", **kwargs):
    """
    Parties 2 et 3 — Découpe les documents, calcule les embeddings, les stocke dans
    Chroma (persisté dans PERSIST_DIR) et renvoie un retriever.
    """
    search_kwargs = {"k": k}
    if search_type == "mmr":  # bonus 31
        search_kwargs.update(fetch_k=kwargs.pop("fetch_k", 20), lambda_mult=kwargs.pop("lambda_mult", 0.5))
    return get_vectorstore(**kwargs).as_retriever(search_type=search_type, search_kwargs=search_kwargs)


def format_docs(docs):
    """Partie 4 — Concatène les chunks récupérés en un seul texte de contexte."""
    return "\n\n---\n\n".join(
        f"[{i}] Source : {doc.metadata.get('title', '?')}\n{doc.page_content}"
        for i, doc in enumerate(docs, start=1)
    )


SYSTEM_PROMPT = (
    "Tu es un assistant qui répond à des questions sur l'intelligence artificielle générative.\n"
    "Réponds en français, uniquement à partir du contexte fourni ci-dessous. "
    "Si la réponse ne figure pas dans le contexte, dis simplement que tu ne sais pas.\n\n"
    "Contexte :\n{context}"
)
RAG_PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", "{question}")])

# Question 17 : même prompt, sans la consigne « uniquement à partir du contexte »
OPEN_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Tu es un assistant qui répond à des questions sur l'intelligence artificielle générative.\n"
               "Réponds en français.\n\nContexte :\n{context}"),
    ("human", "{question}"),
])

# Bonus 33 : citations des passages numérotés
CITATION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT + "\n\nLes passages du contexte sont numérotés [1], [2], etc. Après chaque "
               "affirmation, indique entre crochets le numéro du ou des passages qui la justifient, par "
               "exemple [1] ou [2][3]. N'invente pas de numéro."),
    ("human", "{question}"),
])

_retriever = None


def rag_answer(query, retriever=None, stream=True, prompt=RAG_PROMPT, llm=None):
    """
    Partie 4 — Récupère les chunks pertinents, interroge le LLM et affiche
    la réponse puis ses sources. Renvoie (réponse, documents utilisés).
    stream=False : aucun affichage dans le terminal (utilisé par app.py).
    """
    global _retriever
    if retriever is None:
        if _retriever is None:
            _retriever = get_retriever()
        retriever = _retriever

    docs = retriever.invoke(query)
    chain = prompt | (llm or get_llm()) | StrOutputParser()
    inputs = {"context": format_docs(docs), "question": query}

    if stream:
        parts = []
        for token in chain.stream(inputs):
            print(token, end="", flush=True)
            parts.append(token)
        answer = "".join(parts)
        print("\n\nSources :")
        for source in sources_of(docs):
            print(f"  - {source}")
    else:
        answer = chain.invoke(inputs)
    return answer, docs


def sources_of(docs):
    """URL des sources, sans doublons, dans l'ordre."""
    return list(dict.fromkeys(doc.metadata["source"] for doc in docs))


# --- Mode dégradé : aucun modèle joignable (par exemple Streamlit Cloud sans clé API) -----------

def provider_available():
    """Vrai si le fournisseur choisi peut répondre : une clé pour les API, un serveur joignable pour Ollama."""
    if PROVIDER == "openai":
        return bool(os.getenv("OPENAI_API_KEY"))
    if PROVIDER == "mistral":
        return bool(os.getenv("MISTRAL_API_KEY"))
    try:
        return requests.get(f"{OLLAMA_URL}/api/tags", timeout=2).ok
    except requests.RequestException:
        return False


def _words(text):
    """Découpage pour BM25 : minuscules, sans accents, mots de 2 caractères ou plus."""
    import re
    import unicodedata
    text = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return [w for w in re.findall(r"[a-z0-9]{2,}", text) if w not in _STOPWORDS]


# Mots vides français : sans eux, « qui », « est », « les »… pèsent dans le score BM25
_STOPWORDS = set("""au aux avec ce ces cet cette dans de des du elle en et est etait il ils la le les leur lui mais me
meme mes moi mon ne nos notre nous on ou par pas pour qu que quel quelle quelles quels qui sa se ses son sont sur ta
te tes toi ton tu un une vos votre vous ete etre avoir ont fait comme plus tres aussi entre dont lors apres avant
sans sous ainsi alors donc cela ceci celui celle ceux celles quand comment pourquoi combien""".split())


def get_bm25_retriever(documents=None, k=TOP_K):
    """Recherche par mots-clés (BM25), sans aucun modèle : utilisée quand aucun LLM n'est disponible.
    Le corpus est lu dans outputs/corpus.json s'il existe (aucun appel réseau), sinon téléchargé."""
    import json
    from langchain_community.retrievers import BM25Retriever
    if documents is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "corpus.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                documents = [Document(page_content=d["page_content"], metadata=d["metadata"]) for d in json.load(f)]
        else:
            documents = load_documents()
    return BM25Retriever.from_documents(split_documents(documents), preprocess_func=_words, k=k)


# --- Bonus 32 : mémoire conversationnelle -----------------------------------------

CONDENSE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Voici l'historique d'une conversation, puis une nouvelle question de l'utilisateur. "
               "Réécris la nouvelle question pour qu'elle soit compréhensible seule, sans l'historique "
               "(remplace les pronoms par ce qu'ils désignent). Si elle l'est déjà, recopie-la telle quelle. "
               "Réponds uniquement par la question réécrite.\n\nHistorique :\n{history}"),
    ("human", "{question}"),
])


def condense_question(question, history, llm=None):
    """Reformule une question de suivi en question autonome, à l'aide de l'historique [(rôle, texte), ...]."""
    if not history:
        return question
    text = "\n".join(f"{'Utilisateur' if role == 'user' else 'Assistant'} : {content}"
                     for role, content in history[-6:])
    chain = CONDENSE_PROMPT | (llm or get_llm()) | StrOutputParser()
    return chain.invoke({"history": text, "question": question}).strip()


if __name__ == "__main__":
    print(f'Fournisseur : {PROVIDER} (chat : {CHAT_MODEL}, embeddings : {EMBEDDING_MODEL})')
    print('Building retriever...')
    retriever = get_retriever()

    try:
        while True:
            print('-' * 50)
            print('Posez une question :')
            question = input('> ')
            print()
            rag_answer(question, retriever)
            print('\n')

    except (KeyboardInterrupt, EOFError):
        print("\nExiting...")
