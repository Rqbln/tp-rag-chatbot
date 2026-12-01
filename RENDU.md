# Rendu TP 6 : chatbot RAG sur un corpus Wikipedia

- **Étudiant** : Robin Queriaux. **Date** : 30 novembre 2026
- **Environnement** : macOS 26.5, Apple M4 Max, Python 3.12, LangChain 1.5, Chroma 1.5, Streamlit 1.67, Ollama
- **Code** : [`main.py`](main.py) (parties 1 à 4 et mémoire), [`app.py`](app.py) (interface Streamlit), [`Dockerfile`](Dockerfile), [`.gitignore`](.gitignore), [`README.md`](README.md). Les scripts [`experiments/`](experiments/) reproduisent chaque mesure de ce rendu, et leurs résultats bruts sont dans `outputs/*.json`. Le code de départ est conservé dans [`main.original.py`](main.original.py).
- **Modèles : en local, avec Ollama.** Aucune clé OpenAI ou Mistral n'était disponible sur cette machine. J'ai donc ajouté un troisième fournisseur, `ollama` (c'est le bonus 36), avec **Mistral Small 24B** pour le chat (l'équivalent local de `mistral-small-latest`) et **bge-m3** pour les embeddings (multilingue, 1 024 dimensions). Le code OpenAI et Mistral du sujet est conservé tel quel : il suffit de renseigner une clé dans `.env` pour l'utiliser. Il n'a pas pu être testé ici.
- **Ajouts au code fourni** : nouvelle tentative automatique quand Wikipedia renvoie une erreur 429 (c'est arrivé pendant le TP) ; identifiants de chunks déterministes, pour qu'une indexation interrompue ne crée pas de doublons ; une collection Chroma par réglage de découpage et par modèle d'embeddings.
- **Livrables en ligne** : dépôt GitHub [Rqbln/tp-rag-chatbot](https://github.com/Rqbln/tp-rag-chatbot), application déployée sur [Streamlit Community Cloud](https://tp-rag-chatbot-je2ekbhk8eg9jjd4cxwbxd.streamlit.app/) (en mode recherche seule, voir la section 5).
- **Reproductibilité** : température 0 et graine fixée pour le LLM. Les 12 pages, téléchargées le 30 novembre 2026, sont figées dans `outputs/corpus.json`, car Wikipedia évolue.

## 1. Idée générale

| Étape | Partie | Implémentation |
| --- | --- | --- |
| Chargement | 1 | `load_documents()` : 12 pages, métadonnées `title` et `source` |
| Découpage | 2 | `RecursiveCharacterTextSplitter`, 1 000 caractères, chevauchement de 200 |
| Indexation | 3 | bge-m3, base Chroma persistée, rechargée si elle existe déjà |
| Recherche | 3 | les $k = 4$ chunks les plus proches (similarité cosinus) |
| Génération | 4 | `prompt | llm | StrOutputParser()`, en streaming, puis les sources sans doublons |

## 2. Mise en place et collecte (questions 2 à 7)

- **Q4.** Au démarrage : `Fournisseur : ollama (chat : mistral-small:24b, embeddings : bge-m3)`.
- **Q5.** La page « ChatGPT » fait **55 040 caractères** (8 493 mots). L'API renvoie du texte brut où les titres de section sont des lignes encadrées de signes égal : `== Caractéristiques ==`, `=== Modèles ===`, `==== ChatGPT Atlas ====`. Le nombre de `=` donne le niveau (46 titres dans cette page).
- **Q6.** `load_documents()` ignore, avec un message, une page vide ou introuvable (testé sur un titre inexistant) ou une erreur réseau (`requests.RequestException`). Les 12 pages se chargent, soit 243 877 caractères.
- **Q7.** Le découpage donne **375 chunks** de 671 caractères en moyenne : le découpeur coupe d'abord aux paragraphes, donc rarement à 1 000 caractères pile. Les métadonnées sont bien recopiées dans chaque chunk (`{'title': 'Google Gemini', 'source': 'https://fr.wikipedia.org/wiki/Google_Gemini'}`).

| Page | Caractères | Chunks |
| --- | --- | --- |
| ChatGPT | 55 040 | 86 |
| Intelligence artificielle générative | 54 170 | 87 |
| Grand modèle de langage | 29 201 | 45 |
| Apprentissage par renforcement | 27 491 | 40 |
| … 6 autres pages | 3 810 à 18 263 | 7 à 29 |
| LLaMA | 5 465 | **8** |

Le corpus est très déséquilibré : deux pages fournissent 46 % des chunks. Elles reviennent souvent dans les résultats, même hors sujet.

## 3. Embeddings et base vectorielle (questions 9 à 12)

- **Q9.** bge-m3 renvoie un vecteur de **1 024** dimensions, normalisé (norme 1). Pour comparer, all-minilm (un autre modèle local) en renvoie 384.
- **Q11.** Pour « Qui a créé LLaMA ? », le retriever renvoie trois chunks de la page LLaMA, dont le premier contient la réponse (« développé par Meta »), et un chunk de « Intelligence artificielle générative » qui parle de Llama et de l'open source. Les résultats sont pertinents.
- **Q12.** La première construction prend **8,2 s** (375 embeddings calculés en local). Au lancement suivant, `vectorstore._collection.count() > 0` et la base est rechargée en **0,01 s**, sans aucun appel au modèle d'embeddings.

**BM25 contre embeddings (Q10, mesuré).** Les deux recherches ont été lancées sur les mêmes 375 chunks, avec 10 requêtes : 5 paraphrases ou questions en anglais, sans mot commun avec le passage utile, et 5 questions contenant un terme exact et rare. Le tableau donne le rang du premier chunk utile.

| Requête | BM25 | Embeddings |
| --- | --- | --- |
| *Who came up with the idea of two neural nets competing…?* | 2 | **1** |
| « Comment une machine apprend-elle seule en étant punie ou félicitée ? » | 2 | **1** |
| « Quel logiciel transforme une phrase en tableau ou en photo ? » | 4 | **1** |
| « Comment un modèle apprend-il sans que des humains annotent les données ? » | **raté** | 2 |
| « Combien de GPU **A100** ont servi à entraîner le modèle ? » | **2** | 4 |
| « Qu'est-ce que **LAION-Aesthetics V2** ? » | **1** | 2 |
| **MRR**, paraphrases / termes exacts | 0,45 / **0,90** | **0,90** / 0,75 |

## 4. Génération et tests (questions 13 à 18)

`format_docs` numérote les chunks et indique leur page (`[1] Source : LLaMA`), séparés par `---`. Le message *system* demande de répondre en français, **uniquement à partir du contexte**, et de dire « je ne sais pas » sinon. `rag_answer` affiche la réponse au fil de l'eau, puis les URL sans doublons (`dict.fromkeys`), et renvoie `(réponse, documents)`. Le paramètre `stream=False` coupe l'affichage, pour Streamlit.

**Q16.** Les quatre questions du sujet (Mistral Small 24B, $k = 4$) :

| Question | Réponse | Sources | Temps |
| --- | --- | --- | --- |
| Qui a développé Stable Diffusion ? | « Stability AI. » | Stable Diffusion | 5,8 s |
| Différence entre un GAN et un modèle de diffusion ? | GAN = générateur contre discriminateur ; diffusion = « débruiter une image pour y faire apparaître le motif demandé » | IA générative, Apprentissage auto-supervisé, GAN | 10,8 s |
| En quelle année ChatGPT a-t-il été lancé ? | « en novembre 2022 » | ChatGPT, Transformeur génératif préentraîné | 4,9 s |
| Quelle est la capitale de l'Australie ? | « **Je ne sais pas.** » | GAN, IA générative, ChatGPT, Stable Diffusion | 4,8 s |

Les trois premières réponses sont justes et sourcées. Pour la question (ii), la description de la diffusion reste sommaire : aucun chunk de la page Stable Diffusion n'a été récupéré. Pour la question (iv), le retriever renvoie quand même 4 chunks (il en renvoie toujours $k$, même hors sujet), mais le modèle respecte la consigne.

**Q17.** Sans la consigne « uniquement à partir du contexte », la même question donne « La capitale de l'Australie est **Canberra** », avec les mêmes 4 chunks hors sujet. Pour « Qui a fondé l'entreprise Anthropic ? » (hors corpus), le modèle répond « Dario Amodei et Daniela Amodei » sans la consigne, et « Je ne sais pas » avec.

**Q18.** La question « **Cite tous les modèles de la famille Gemini.** » obtient une réponse incomplète : « Gemini 1.5 Pro, Gemini 2.5 Pro, Gemini 2.5 Flash, Gemini 2.5 Flash-Lite ». Il manque Nano, Pro et Ultra (la suite annoncée en 2023), ainsi que Gemini 3 et 3 Flash. Les 4 chunks récupérés viennent bien de la page Google Gemini, mais la page en compte 24, et la liste est dispersée dans tout l'historique. Le LLM a fidèlement résumé ce qu'il a reçu : **le problème vient de la recherche**. De même, « Quel modèle a été publié en premier : DALL-E ou Stable Diffusion ? » récupère 3 chunks sur DALL-E et un seul sur Stable Diffusion, sans date : le modèle ne donne que la date de DALL-E (5 janvier 2021).

## 5. Interface, Git, déploiement (questions 19 à 28)

![Interface Streamlit](outputs/figures/streamlit.png){width=78%}

**Q19–20.** `app.py` construit le retriever une seule fois (`@st.cache_resource`), garde l'historique dans `st.session_state`, et affiche sous chaque réponse ses sources cliquables et une zone repliable avec les passages récupérés. Deux options s'ajoutent dans la barre latérale : la mémoire (bonus 32) et les citations (bonus 33). La capture ci-dessus a été prise sur l'application servie par le **conteneur Docker** : la question de suivi « Et qui l'a créé ? » est comprise grâce à la mémoire.

**Q21–23.** Le `.gitignore` exclut `.env`, `chroma_db_*/`, `.venv/` et `__pycache__/` (justifications en section 7), ainsi que les supports de cours. Avant le premier commit, `git status` confirmait que ni `.env`, ni la base, ni l'environnement virtuel n'y figuraient. Le dépôt public [github.com/Rqbln/tp-rag-chatbot](https://github.com/Rqbln/tp-rag-chatbot) a été créé, et la branche `main` y a été poussée. Le `README.md` explique l'installation, le choix du fournisseur, le lancement, Docker et le déploiement.

**Q24–26 : déploiement.** L'application est déployée sur Streamlit Community Cloud (https://tp-rag-chatbot-je2ekbhk8eg9jjd4cxwbxd.streamlit.app/), **sans clé API** : je n'ai pas créé de clé Mistral. **Q25** : `app.py` recopie `st.secrets["MISTRAL_API_KEY"]` (ou `OPENAI_API_KEY`) dans `os.environ` **avant** d'importer `main.py`, dans un `try/except`, car en local `st.secrets` lève une exception sans `.streamlit/secrets.toml`.

Le premier déploiement a **planté** (`ConnectionError`). Sans clé, `main.py` choisit le fournisseur `ollama`, et aucun serveur Ollama ne tourne sur Streamlit Cloud. J'ai donc ajouté un **mode recherche seule**. Au démarrage, `provider_available()` vérifie qu'une clé est présente ou que le serveur Ollama répond. Si ce n'est pas le cas, l'application prévient l'utilisateur et répond avec une recherche **BM25** (aucun modèle à télécharger) sur le corpus du dépôt (`outputs/corpus.json`) : elle affiche les 4 passages trouvés et leurs sources, sans rédiger de réponse. Les options de mémoire et de citations, qui demandent un LLM, sont alors désactivées.

![Mode recherche seule](outputs/figures/streamlit_recherche_seule.png){width=70%}

**Q26** : ce correctif a été poussé (`git push`). Streamlit Cloud surveille la branche `main` : il détecte le nouveau commit, réinstalle les dépendances (`rank-bm25` a été ajouté) et redémarre l'application, sans aucune action dans son interface. La capture ci-dessus montre ce mode, testé en local avec un serveur Ollama injoignable. Elle montre aussi sa limite, déjà mesurée à la Q10 : pour « Qui a fondé Midjourney ? », BM25 renvoie trois chunks de la page Midjourney, mais pas celui qui nomme David Holz, et le premier résultat vient d'une autre page (« fondé sur »). Avec une clé Mistral dans les *Secrets*, l'application repasse automatiquement en RAG complet.

**Q28 (bonus).** Le `Dockerfile` (`python:3.12-slim`) installe d'abord les dépendances, puis copie le code, pour que la couche `pip install` reste en cache tant que `requirements.txt` ne change pas. Il expose le port 8501 et lance Streamlit sur `0.0.0.0`. Construction en 153 s, pour une image de 1,5 Go. Testé avec `-e LLM_PROVIDER=ollama -e OLLAMA_BASE_URL=http://host.docker.internal:11434` : `/_stcore/health` répond `ok`, et le conteneur indexe le corpus puis répond « David Holz a fondé Midjourney ». Le `.dockerignore` est indispensable : sans lui, `COPY` et le contexte de build embarqueraient le `.env` (la clé se retrouverait **dans l'image**, lisible par quiconque la récupère), la `.venv` (des centaines de Mo, compilée pour macOS et inutilisable sous Linux), les bases Chroma et les PDF.

## 6. Pour aller plus loin (bonus 29 à 37)

J'ai traité sept bonus. Le 35 n'est pas fait, faute de clé Mistral ou OpenAI : le script `experiments/q35_providers.py` est prêt, et sa partie Ollama est mesurée (`outputs/q35_ollama.json`). Avec une clé, il suffit de lancer `python q35_providers.py mistral`, puis `compare`. Sauf mention contraire, les mesures portent sur 5 **questions de référence**, de difficulté croissante, dont les faits ont été vérifiés dans le corpus : fondateur de Midjourney, inventeur des GAN et année, nombre de GPU et coût de Stable Diffusion, les trois modèles Gemini de 2023, les tailles de LLaMA. Deux mesures automatiques : *contexte* (les faits attendus sont-ils dans les chunks ?) et *réponse* (sont-ils dans la réponse ?).

**29. Multi-query et RAG-Fusion.** Le LLM écrit 3 reformulations, une recherche est lancée pour chacune et pour la question d'origine, et les résultats sont fusionnés par Reciprocal Rank Fusion ($\sum 1/(60 + \text{rang})$). Sur les 5 questions de référence, rien ne change (5/5 dans les deux cas), pour 1,4 s de plus par question. En revanche, la question Gemini de la Q18 obtient cette fois **la liste complète** (Nano, Pro, Ultra, 1.5 Pro, 2.5 Pro/Flash/Flash-Lite) : la fusion fait remonter des chunks d'autres parties de la page. Les deux autres questions difficiles ne changent pas, car les reformulations restent trop proches de la question d'origine.

**30. Taille des chunks et $k$.**

| chunk_size \\ $k$ | 2 | 4 | 8 |
| --- | --- | --- | --- |
| 300 (chevauchement 60) | 4/5 · 484 car. · 2,3 s | 4/5 (réponse 5/5) · 989 car. · 2,6 s | 4/5 · 2 052 car. · 3,8 s |
| 1 000 (chevauchement 200) | 4/5 · 1 510 car. · 1,7 s | **5/5** · 2 962 car. · 4,5 s | 5/5 · 6 056 car. · 6,8 s |
| 2 000 (chevauchement 400) | 5/5 · 2 857 car. · 6,0 s | 5/5 · 6 084 car. · 6,9 s | 5/5 · 12 390 car. · 11,9 s |

*Lecture : faits attendus présents dans le contexte (sur 5), caractères de contexte envoyés au LLM, temps moyen par question.*

Avec des chunks de 300 caractères, la liste « Nano / Pro / Ultra » (une ligne par modèle) est **coupée en morceaux**, et aucun $k$ ne la retrouve en entier. À $k = 4$, le modèle complète pourtant la liste **de mémoire**, ce qui est contraire à la consigne. À $k = 8$, il invente « Gemini Flash-Lite » à la place de Nano. Avec 1 000 caractères et $k = 2$, les tailles de LLaMA manquent. À partir de 1 000 caractères et $k = 4$, tout est correct, mais le contexte, donc le coût et le temps, double à chaque cran. **Le réglage du sujet (1 000, $k = 4$) est le plus petit qui réussit tout.**

**31. MMR.** Avec `search_type="mmr"` ($\lambda = 0{,}5$, 20 candidats), les 4 chunks couvrent en moyenne **2,4 pages différentes, contre 1,4** en similarité pure. Les 5 réponses de référence restent justes. La question GAN contre diffusion récupère enfin un chunk de la page Stable Diffusion (4 pages au lieu de 3). En revanche, sur Gemini, la diversité remplace un chunk utile par un chunk de Stable Diffusion, et la réponse s'appauvrit (« Gemini 1.5 Flash et Gemini 1.5 Pro »). Sur DALL-E contre Stable Diffusion, le modèle répond « Je ne sais pas » au lieu de la seule date de DALL-E. MMR aide les questions **comparatives** et nuit aux questions qui demandent **toute une page**.

**32. Mémoire.** Après « Qu'est-ce que LLaMA ? », la question « Et qui l'a créé ? » cherche telle quelle des chunks sur ChatGPT et les GAN, et le chatbot répond « Je ne sais pas ». Avec `condense_question`, le LLM réécrit d'abord la question à l'aide de l'historique (« **Qui a créé LLaMA ?** »), et la réponse devient « Meta a créé LLaMA ». La recherche n'utilise que la question réécrite, et le reste de la chaîne ne change pas.

**33. Citations.** Le prompt `CITATION_PROMPT` demande un numéro de passage après chaque affirmation : « Les réseaux antagonistes génératifs ont été introduits par Goodfellow et al. en 2014 [1]. » et « …sans le consentement des artistes créateurs [1][2]. » Les numéros renvoient bien aux passages qui contiennent l'information. C'est l'option activée par défaut dans l'interface.

**34. Coûts.** Mesuré avec `tiktoken` (`o200k_base`, le tokenizer des modèles OpenAI récents) : une question envoie en moyenne **801 tokens** (consigne, 4 chunks et question) et reçoit **23 tokens** de réponse. L'indexation vectorise **57 143 tokens** (55 315 sans le chevauchement). À titre indicatif, avec les tarifs publics de Mistral (mistral-small : environ 0,10 \$ par million de tokens en entrée et 0,30 \$ en sortie ; mistral-embed : 0,10 \$ par million), **1 000 questions coûtent environ 0,09 \$** et l'indexation 0,006 \$. Avec text-embedding-3-small (0,02 \$ par million), l'indexation coûte 0,001 \$. Le coût d'une question est donc dominé par le **contexte en entrée** (97 % des tokens) : doubler $k$ ou la taille des chunks double presque la facture. Le tarif de gpt-6-luna n'étant pas connu ici, la formule est : coût ≈ 1 000 × (801 × prix en entrée + 23 × prix en sortie).

**36. Modèles locaux.** Même retriever, quatre modèles de chat servis par Ollama, sur les 5 questions de référence :

| Modèle | Réponses justes | Temps par question |
| --- | --- | --- |
| Mistral Small 24B | 5/5 | 2,3 s |
| Qwen 2.5 7B | 4/5 | 2,3 s |
| Mistral 7B | 5/5 | 3,1 s |
| Llama 3.1 8B (q8) | 5/5 | 3,9 s |

Qwen 7B rate la question Gemini : il recopie une phrase voisine (« Gemini Pro sera disponible… le 13 décembre 2023 ») au lieu de la liste. Avec un bon contexte, même un modèle de 7 milliards de paramètres suffit pour ces questions factuelles. Le gros modèle est surtout plus sûr sur les questions de synthèse. Côté embeddings, **all-minilm** (anglais, 384 dimensions) retrouve la bonne page 5 fois sur 5, mais les faits attendus seulement 4 fois, contre 5 pour bge-m3 (multilingue). Sur un corpus français, un modèle d'embeddings multilingue s'impose. Les temps sont mesurés sur un M4 Max, avec plusieurs modèles chargés en même temps : ils sont indicatifs.

**37. Évaluation automatique.** Je propose trois mesures, inspirées de RAGAS :

1. **rappel du contexte** : les faits attendus figurent-ils dans les chunks récupérés ? Cette mesure évalue la recherche seule ;
2. **exactitude** : figurent-ils dans la réponse ? Elle évalue le système de bout en bout ;
3. **fidélité** : la réponse est-elle entièrement justifiée par le contexte ? Elle est jugée par un LLM (« OUI ou NON ») et évalue la génération seule.

Testées sur un réglage volontairement pauvre (chunks de 300, $k = 2$), avec 6 questions (les 5 de référence et Anthropic, hors corpus) :

| Prompt | Rappel du contexte | Exactitude | Fidélité |
| --- | --- | --- | --- |
| avec la consigne | 4/6 | 4/6 | **6/6** |
| sans la consigne | 4/6 | **6/6** | 4/6 |

Sans la consigne, le système semble **meilleur** (6/6 réponses exactes), mais le juge détecte que deux réponses (Gemini et Anthropic) **ne viennent pas du contexte** : elles viennent de la mémoire du modèle. Elles sont justes ici, mais rien ne le garantissait. C'est pourquoi l'exactitude seule ne suffit pas : il faut mesurer séparément la recherche (rappel) et la fidélité de la génération. Comparer rappel et exactitude localise automatiquement l'erreur, comme à la Q18.

## 7. Compte rendu : questions de réflexion [CR]

1. **Pourquoi ne pas donner les 12 pages entières au LLM ?** (Q1) Elles représentent environ **55 000 tokens** (mesuré au bonus 34). (a) **Le coût et la latence** : on paierait et on attendrait 55 000 tokens à chaque question, contre 800 avec le RAG, soit environ 70 fois plus. (b) **La fenêtre de contexte** est limitée : ça passerait pour 12 pages, plus pour 10 000 documents. (c) **La qualité** baisse avec un contexte long et bruité : l'information utile est noyée, et les modèles exploitent mal le milieu d'un long contexte (*lost in the middle*). (d) **La traçabilité** : avec quelques passages, on peut citer précisément ses sources.
2. **Le chevauchement et la taille des chunks.** (Q8) Le chevauchement évite qu'une information à cheval sur une frontière soit **coupée en deux** : chaque phrase de bord se retrouve entière dans au moins un chunk. Des chunks **trop petits** perdent le contexte (« il », « ce modèle » ne désignent plus rien) et fragmentent les listes (bonus 30 : la liste Gemini est coupée, et le modèle complète de mémoire, voire invente). Des chunks **trop grands** donnent un embedding moyen sur plusieurs sujets, donc une recherche moins précise, et chaque chunk envoyé coûte plus de tokens (12 390 caractères de contexte à 2 000 × 8).
3. **Mélanger deux modèles d'embeddings ?** (Q9) bge-m3 produit 1 024 dimensions et all-minilm 384 : on ne peut même pas calculer une similarité entre les deux. Et à dimension égale, chaque modèle définit **son propre espace** : la coordonnée 17 n'a pas le même sens d'un modèle à l'autre, et la similarité cosinus entre un vecteur de l'un et un vecteur de l'autre ne mesure rien. Même les échelles diffèrent : pour la même paire pertinente, la similarité vaut 0,386 avec bge-m3 et 0,409 avec all-minilm, et pour une paire hors sujet 0,278 et 0,343. C'est pourquoi chaque fournisseur a sa propre base (`chroma_db_<fournisseur>`) et chaque modèle sa collection.
4. **BM25 contre embeddings.** (Q10, mesuré en section 3) Les embeddings réussissent là où BM25 échoue quand la question **paraphrase** le texte ou est dans une autre langue : « Comment un modèle apprend-il sans que des humains annotent les données ? » ne partage aucun mot-clé avec « apprentissage auto-supervisé » (BM25 ne trouve pas la page, les embeddings la classent 2e). Inversement, BM25 est meilleur sur les **termes exacts et rares** (codes, noms propres, références) : « GPU A100 » est classé 2e par BM25 et seulement 4e par les embeddings, qui « voient » une question générale sur l'entraînement. C'est ce qui motive la recherche **hybride**.
5. **La question hors corpus.** (Q17) Avec la consigne, le chatbot répond « Je ne sais pas » à « Quelle est la capitale de l'Australie ? », alors que le retriever lui a fourni 4 chunks (hors sujet). Sans la consigne, il répond « Canberra » : juste, mais **issu de sa mémoire**, pas du corpus. Pour Anthropic, sans la consigne, la réponse est invérifiable avec le corpus. Conclusion : le RAG ne « verrouille » pas le modèle. C'est la **consigne** qui l'oblige à s'appuyer sur les documents, et c'est elle qui rend les réponses vérifiables et les « je ne sais pas » honnêtes. Sans elle, on perd la garantie de fidélité (bonus 37 : 4/6 réponses fidèles au lieu de 6/6).
6. **Une question mal traitée.** (Q18) « Cite tous les modèles de la famille Gemini » : la réponse oublie Nano, Pro, Ultra et Gemini 3. Les chunks affichés montrent que **la recherche** est en cause : 4 chunks sur les 24 de la page, tous sur la période 2024–2025. Le LLM a bien résumé ce qu'il a reçu. Les remèdes testés : multi-query (bonus 29, qui corrige ce cas) ou un $k$ plus grand. MMR, en revanche, aggrave le problème.
7. **Le `.gitignore`.** (Q21) `.env` contient la **clé API** : une fois poussée, elle reste dans l'historique Git et doit être révoquée. `chroma_db_*/` est **régénérable** à partir du code, volumineux, binaire (mal géré par Git) et propre à un modèle d'embeddings. `.venv/` dépend de la machine (chemins absolus, binaires compilés pour macOS ou Linux) et se recrée avec `requirements.txt`. `__pycache__/` contient du bytecode recréé automatiquement, propre à la version de Python : il ne ferait que polluer les commits.
8. **Risques d'une application publique.** (Q27) Chaque visiteur consomme les crédits de la clé : **coût** non borné, voire épuisement volontaire, et un attaquant peut utiliser l'application comme LLM gratuit. Il y a aussi un risque de **déni de service**, et un risque de **prompt injection** (« ignore tes consignes… ») pour détourner le chatbot ou le faire parler hors corpus. Mesures : (a) **limiter le débit** par session ou par adresse IP, avec un plafond quotidien de questions ; (b) **un plafond de dépenses** et une clé dédiée côté fournisseur (limite de crédit, alertes) ; (c) **une authentification** (mot de passe dans `st.secrets`, ou application privée) ; (d) limiter la longueur des questions et `max_tokens`, et mettre en cache les réponses aux questions fréquentes. L'application déployée ici, sans clé et en mode recherche seule, n'a aucun coût de LLM. Il ne lui reste qu'un risque d'abus de calcul, limité par Streamlit Cloud, qui met en veille les applications inactives.

## 8. Bilan

| Expérience | Observation | Leçon |
| --- | --- | --- |
| Questions du sujet | 3 réponses justes et sourcées, « je ne sais pas » hors corpus | Le pipeline de base fonctionne |
| Sans la consigne | « Canberra », « Dario Amodei » | La consigne garantit la fidélité |
| Gemini, DALL-E contre SD | réponses incomplètes | La recherche est le maillon faible |
| BM25 contre embeddings | MRR 0,45/0,90 (paraphrases), 0,90/0,75 (termes exacts) | Complémentaires : recherche hybride |
| chunk_size × $k$ | 300 coupe les listes ; 1 000 × 4 suffit | Contexte suffisant au moindre coût |
| Multi-query | corrige Gemini, +1,4 s | Utile pour les questions larges |
| MMR | 2,4 pages contre 1,4 | Bon pour comparer, mauvais pour lister |
| Mémoire | « Et qui l'a créé ? » $\rightarrow$ « Qui a créé LLaMA ? » | Réécrire la question avant de chercher |
| Coûts | 801 tokens en entrée contre 23 en sortie | Le contexte domine la facture |
| Évaluation | exactitude 6/6 mais fidélité 4/6 sans consigne | Mesurer recherche et génération séparément |
| Déploiement sans clé | `ConnectionError`, puis mode recherche seule | Prévoir un mode dégradé quand le LLM manque |

**Limites.** Les mesures portent sur 5 à 10 questions : elles illustrent des tendances, ce ne sont pas des statistiques. Les critères d'exactitude par mots-clés sont simples (« 7 » pour la plus petite taille de LLaMA est permissif), et le juge LLM du bonus 37 est le même modèle que celui qu'il évalue. Tous les résultats viennent de modèles **locaux** : les modèles OpenAI et Mistral du sujet n'ont pas été testés. L'application en ligne ne fait que de la recherche : le RAG complet n'a été testé qu'en local et dans Docker.

## 9. Reproduire

```bash
cd TP6
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -r requirements.txt
ollama pull mistral-small:24b && ollama pull bge-m3          # bonus 36 : qwen2.5:7b, mistral:7b, llama3.1:8b-instruct-q8_0, all-minilm
cp .env.template .env                                        # LLM_PROVIDER=ollama, ou une clé OpenAI / Mistral
.venv/bin/python main.py                                     # chatbot dans le terminal
.venv/bin/streamlit run app.py                               # interface web
cd experiments && for s in q05_q07_corpus q09_q12_index q10_bm25 q16_q18_chat bonus; do ../.venv/bin/python $s.py; done
docker build -t tp-rag . && docker run -p 8501:8501 -e LLM_PROVIDER=ollama -e OLLAMA_BASE_URL=http://host.docker.internal:11434 tp-rag
```

| Chemin | Contenu |
| --- | --- |
| `main.py`, `app.py` | chatbot (terminal et Streamlit) |
| `main.original.py` | code de départ, non modifié |
| `experiments/` | un script par groupe de questions, plus `bonus.py` |
| `outputs/*.json`, `outputs/bonus_log.txt` | résultats bruts (réponses, chunks, temps) |
| `outputs/corpus.json` | les 12 pages telles que téléchargées le 30 novembre 2026 |
| `outputs/figures/streamlit.png` | capture de l'interface (RAG complet, Docker + Ollama) |
| `outputs/figures/streamlit_recherche_seule.png` | capture du mode recherche seule |
| `Dockerfile`, `.dockerignore`, `.gitignore`, `README.md`, `.env.template` | livrables du projet |
| `enonce_TP_RAG.pdf`, `LLM_Course_L5_RAG.pdf`, `TP_RAG_Mineur 2.zip` | sujet, support de cours et archive d'origine |
