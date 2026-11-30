# Chatbot RAG sur l'IA générative

Un chatbot qui répond à des questions sur l'IA générative à partir de 12 pages Wikipedia en français
(ChatGPT, LLaMA, Stable Diffusion, GAN, etc.), avec la technique RAG (*Retrieval-Augmented Generation*) :

1. **indexation** : les pages sont téléchargées, découpées en passages de 1 000 caractères, vectorisées et stockées dans Chroma ;
2. **recherche** : la question est vectorisée, et les 4 passages les plus proches sont récupérés ;
3. **génération** : un LLM répond à partir de ces passages uniquement, et le chatbot affiche ses sources.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cp .env.template .env            # puis choisir un fournisseur (voir ci-dessous)
```

## Choisir les modèles

Le fichier `.env` sélectionne le fournisseur (variable `LLM_PROVIDER`, sinon détection automatique) :

| Fournisseur | À renseigner dans `.env` | Chat | Embeddings |
| --- | --- | --- | --- |
| OpenAI | `OPENAI_API_KEY` | gpt-6-luna | text-embedding-3-small |
| Mistral AI | `MISTRAL_API_KEY` (clé gratuite sur https://console.mistral.ai) | mistral-small-latest | mistral-embed |
| Ollama (local, sans clé) | `LLM_PROVIDER=ollama` | mistral-small:24b | bge-m3 |

Pour Ollama, installez-le (https://ollama.com), puis téléchargez les modèles :

```bash
ollama pull mistral-small:24b
ollama pull bge-m3
```

Les variables `CHAT_MODEL` et `EMBEDDING_MODEL` permettent de changer de modèle. Chaque fournisseur a sa propre base
(`chroma_db_<fournisseur>/`), car des vecteurs de modèles différents ne sont pas comparables.

## Utilisation

```bash
python main.py            # chatbot dans le terminal (réponse en streaming, puis les sources)
streamlit run app.py      # interface web sur http://localhost:8501
```

Le premier lancement télécharge les pages et construit la base (quelques secondes en local, quelques minutes avec
l'offre gratuite de Mistral). Les lancements suivants rechargent la base depuis le disque.

L'interface web affiche l'historique, les sources cliquables et, dans une zone repliable, les passages récupérés.
Deux options dans la barre latérale : la **mémoire** (les questions de suivi comme « Et qui l'a créé ? » sont
reformulées avant la recherche) et les **citations** `[n]` des passages.

### Sans modèle de langage

Si aucune clé n'est renseignée et qu'aucun serveur Ollama ne répond (c'est le cas de la démo en ligne :
https://tp-rag-chatbot-je2ekbhk8eg9jjd4cxwbxd.streamlit.app/), l'application passe en **mode recherche seule** :
recherche BM25 sur `outputs/corpus.json`, affichage des passages et de leurs sources, sans réponse rédigée.

## Docker

```bash
docker build -t tp-rag .
docker run -p 8501:8501 -e MISTRAL_API_KEY=... tp-rag
# avec Ollama sur la machine hôte :
docker run -p 8501:8501 -e LLM_PROVIDER=ollama -e OLLAMA_BASE_URL=http://host.docker.internal:11434 tp-rag
```

## Déploiement sur Streamlit Community Cloud

Sur https://share.streamlit.io : *Create app*, ce dépôt, branche `main`, fichier `app.py`, Python 3.12. Dans
*Advanced settings > Secrets*, renseignez `MISTRAL_API_KEY = "..."`. `app.py` recopie ce secret dans les variables
d'environnement avant d'importer `main.py`. Utilisez votre propre clé Mistral : l'application déployée est publique.

## Structure

| Fichier | Rôle |
| --- | --- |
| `main.py` | chargement, découpage, base vectorielle, chaîne RAG, mémoire conversationnelle |
| `app.py` | interface Streamlit |
| `experiments/` | scripts des questions du TP et des bonus ; résultats dans `outputs/` |
| `requirements.txt` | dépendances |
| `.env.template` | modèle du fichier de configuration (le vrai `.env` n'est jamais versionné) |
| `Dockerfile`, `.dockerignore` | image Docker de l'application |
