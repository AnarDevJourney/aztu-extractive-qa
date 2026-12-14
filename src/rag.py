"""Sual-cavab pipeline (LLM-siz): axtarış + cavab cümləsini seçən classifier.

  sual -> hybrid retrieval (top-5 parça) -> parçalar cümlələrə/bəndlərə bölünür
       -> classifier hər cümləyə "cavabdır" ehtimalı verir
       -> ən yüksək ehtimal >= threshold ? həmin cümlə + mənbə : "tapılmadı"

Cavab sənəddən hərfi götürülür - yeni mətn yaradılmır, ona görə uydurma (hallucination) olmur.
Model data/models/answer_clf.joblib-dədir; yoxdursa, ilk işə salmada avtomatik öyrədilir.

İnteraktiv istifadə:
    python src/rag.py
    python src/rag.py -q "Akademik məzuniyyət neçə dəfə verilə bilər?"
"""
import argparse

import numpy as np

from answer_classifier import MODEL_PATH, Extractor, load_model, train_final

NO_ANSWER = "Təqdim olunan sənədlərdə bu suala cavab tapılmadı."


class QA:
    def __init__(self, chunking="structural", retriever="hybrid", k=5):
        self.ext = Extractor(chunking, retriever, k)
        if not MODEL_PATH.exists():
            print("Model tapılmadı - test dəsti üzərində öyrədilir...")
            train_final(ext=self.ext)
        m = load_model()
        self.model, self.threshold = m["model"], m["threshold"]

    def answer(self, question, n_alt=2):
        original = question
        question = self.ext.restore(question)  # "tecrubenin" -> "təcrübənin"
        qvec = self.ext.encode([question])[0]
        idx, F = self.ext.features(question, qvec)
        if not idx:
            return {"answer": NO_ANSWER, "abstained": True, "prob": 0.0, "source": None, "alternatives": [],
                    "normalized": question if question != original else None}
        probs = self.model.predict_proba(F)[:, 1]
        order = np.argsort(-probs)
        best = self.ext.units[idx[order[0]]]
        abstained = probs[order[0]] < self.threshold
        alts = [(self.ext.units[idx[j]], float(probs[j])) for j in order[1:1 + n_alt]]
        return {"answer": NO_ANSWER if abstained else best.text, "abstained": bool(abstained),
                "prob": float(probs[order[0]]), "source": best, "alternatives": alts,
                "normalized": question if question != original else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunking", default="structural")
    ap.add_argument("--retriever", default="hybrid")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("-q", "--question")
    a = ap.parse_args()
    qa = QA(a.chunking, a.retriever, a.k)
    questions = [a.question] if a.question else iter(lambda: input("\nSual (çıxış: boş sətir): ").strip(), "")
    for q in questions:
        r = qa.answer(q)
        if r["normalized"]:
            print(f"\n(Sual belə başa düşüldü: {r['normalized']})")
        print(f"\nCavab: {r['answer']}")
        if r["source"] is not None:
            if r["abstained"]:
                print(f"Ən yaxın cümlə (inamsız): {r['source'].text[:200]}")
            print(f"Mənbə: {r['source'].title[:90]}  ({r['source'].url})")
            print(f"Ehtimal: {r['prob']:.2f}  (threshold {qa.threshold:.2f})")
            for u, p in r["alternatives"]:
                print(f"  - alternativ ({p:.2f}): {u.text[:150]}")


if __name__ == "__main__":
    main()
