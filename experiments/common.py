"""Outils partagés par les scripts d'expériences (questions 5 à 18 et bonus 29 à 37)."""

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import main  # noqa: E402
from langchain_core.documents import Document  # noqa: E402

OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
CORPUS = OUT / "corpus.json"


def load_corpus():
    """Les 12 pages, téléchargées une seule fois puis relues depuis outputs/corpus.json (résultats reproductibles)."""
    if CORPUS.exists():
        data = json.loads(CORPUS.read_text(encoding="utf-8"))
    else:
        docs = main.load_documents()
        data = [{"page_content": d.page_content, "metadata": d.metadata} for d in docs]
        CORPUS.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return [Document(page_content=d["page_content"], metadata=d["metadata"]) for d in data]


def save(name, obj):
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {path.relative_to(ROOT)}")


def titles(docs):
    return [d.metadata["title"] for d in docs]


class Timer:
    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *exc):
        self.seconds = time.time() - self.start


# Questions de référence (bonus 30, 31, 36, 37) : page attendue et mots qui doivent figurer dans la réponse.
# Difficulté croissante ; tous les faits ont été vérifiés dans le texte du corpus (outputs/corpus.json).
REFERENCE = [
    {"question": "Qui a fondé Midjourney ?",
     "page": "Midjourney", "keywords": [["Holz"]]},
    {"question": "Qui a inventé les réseaux antagonistes génératifs, et en quelle année ?",
     "page": "Réseaux antagonistes génératifs", "keywords": [["Goodfellow"], ["2014"]]},
    {"question": "Combien de GPU ont servi à entraîner Stable Diffusion, et pour quel coût ?",
     "page": "Stable Diffusion", "keywords": [["256"], ["600 000"]]},
    {"question": "Quels sont les trois modèles de la suite Gemini annoncée en décembre 2023 ?",
     "page": "Google Gemini", "keywords": [["Nano"], ["Pro"], ["Ultra"]]},
    {"question": "En quelles tailles la version initiale de LLaMA a-t-elle été publiée ?",
     "page": "LLaMA", "keywords": [["7"], ["13"], ["33"], ["65"]]},
]


def is_correct(text, keywords):
    """Vrai si, pour chaque groupe, au moins un des mots attendus figure dans le texte
    (sans tenir compte de la casse ni des espaces, pour que « 600 000 » et « 600000 » coïncident)."""
    squash = lambda t: re.sub(r"\s+", "", t.lower())
    low = squash(text)
    return all(any(squash(k) in low for k in group) for group in keywords)


def evaluate(spec, answer, docs):
    """Rappel du contexte (les faits attendus sont-ils dans les chunks ?) et exactitude de la réponse."""
    context = "\n".join(d.page_content for d in docs)
    return {"context_ok": is_correct(context, spec["keywords"]), "answer_ok": is_correct(answer, spec["keywords"]),
            "page_ok": any(d.metadata["title"] == spec["page"] for d in docs)}
