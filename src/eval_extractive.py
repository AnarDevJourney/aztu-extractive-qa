"""4-cü addım: cavab cümləsi seçən classifier-in qiymətləndirilməsi (LLM-siz).

Müqayisə olunan üsullar:
  baseline_cos      - öyrətmə yoxdur: e5 oxşarlığı ən yüksək olan cümlə seçilir
  baseline_overlap  - öyrətmə yoxdur: sualdakı sözlərin ən çoxu olan cümlə seçilir
  logreg            - Logistic Regression (öz modelimiz)
  random_forest     - Random Forest (öz modelimiz)

Ədalətli yoxlama: suallar SƏNƏDLƏRƏ görə 5 hissəyə bölünür (GroupKFold). Model hər dəfə
4 hissədə öyrənir, 5-ci hissədə yoxlanılır - test sualları və onların sənədi öyrətmədə görünmür.
"Tapılmadı" threshold-u da yalnız öyrətmə hissəsində seçilir.

Metrikalar:
  cüt səviyyəsində (classifier):  ROC-AUC, Precision, Recall, F1
  sual səviyyəsində:  düzgün cavab, top-3, səhv cümlə, yersiz imtina, düzgün sənədə istinad,
                      token F1 (gözlənilən cavabla), cavabsız suallarda düzgün imtina, ümumi doğruluq
Hallucination: cavab həmişə sənəddən hərfi götürülür, ona görə uydurulmuş mətn yoxdur.
Cavabsız suala cavab verilməsi ayrıca ölçülür ("cavabsızda imtina").

Nəticə: results/extractive_results.csv, extractive_details.csv, feature_importance.csv,
        extractive_bars.png; ən yaxşı model data/models/answer_clf.joblib-ə yazılır.

İstifadə:  python src/eval_extractive.py
"""
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from answer_classifier import (FEATURES, Extractor, best_per_question, build_dataset, choose_threshold,
                               load_testset, make_model, oof_scores, question_groups, train_final)
from retrievers import tokenize

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
METHODS = ["baseline_cos", "baseline_overlap", "logreg", "random_forest"]
TRAINED = ["logreg", "random_forest"]
N_SPLITS = 5


def token_f1(pred, gold):
    p, g = Counter(tokenize(pred)), Counter(tokenize(gold))
    common = sum((p & g).values())
    if not common:
        return 0.0
    prec, rec = common / sum(p.values()), common / sum(g.values())
    return 2 * prec * rec / (prec + rec)


def remap(qi, q_subset):
    """Qlobal sual nömrələrini alt çoxluq daxilində 0..n-1 nömrələrinə çevirir."""
    pos = {q: i for i, q in enumerate(q_subset)}
    return np.array([pos[q] for q in qi])


def cross_validate(method, X, y, qi, groups_q, answerable):
    """Hər cüt üçün out-of-fold bal və hər sual üçün öz fold-unun threshold-u."""
    from sklearn.model_selection import GroupKFold
    n_q = len(answerable)
    scores, thr = np.zeros(len(y)), np.zeros(n_q)
    for tr_q, te_q in GroupKFold(n_splits=N_SPLITS).split(np.zeros(n_q), groups=groups_q):
        tr, te = np.isin(qi, tr_q), np.isin(qi, te_q)
        if method in TRAINED:
            # threshold öyrətmə hissəsinin öz daxili cross-validation balları ilə seçilir
            tr_scores = oof_scores(method, X[tr], y[tr], groups_q[qi[tr]], n_splits=4)
            scores[te] = make_model(method).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        else:
            col = FEATURES.index("cos" if method == "baseline_cos" else "word_overlap")
            tr_scores, scores[te] = X[tr, col], X[te, col]
        thr[te_q] = choose_threshold(tr_scores, y[tr], remap(qi[tr], tr_q), answerable[tr_q])
    return scores, thr


def evaluate(method, scores, thr, X, y, qi, ui, ext, questions):
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
    n_q = len(questions)
    best_row, best_score = best_per_question(scores, qi, n_q)
    details = []
    for n, q in enumerate(questions):
        rows = np.where(qi == n)[0]
        r = best_row[n]
        answered = r >= 0 and best_score[n] >= thr[n]
        unit = ext.units[ui[r]] if r >= 0 else None
        top3 = rows[np.argsort(-scores[rows])][:3]
        if q["answerable"]:
            outcome = "yersiz imtina" if not answered else ("düzgün" if y[r] else "səhv cümlə")
        else:
            outcome = "düzgün imtina" if not answered else "cavab verdi (cavabsız sual)"
        details.append({
            "method": method, "id": q["id"], "type": q["type"], "question": q["question"],
            "answerable": q["answerable"], "outcome": outcome,
            "score": round(float(best_score[n]), 4) if r >= 0 else None, "threshold": round(float(thr[n]), 4),
            "answer": unit.text if answered else "", "answer_doc": unit.doc_id if answered else "",
            "gold": q["answer"], "gold_doc": q["doc_id"] or "",
            "top3_ok": bool(len(top3) and y[top3].max() == 1),
            "retrieval_ok": bool(len(rows) and y[rows].max() == 1),
            "doc_ok": bool(answered and q["answerable"] and unit.doc_id == q["doc_id"]),
            "token_f1": token_f1(unit.text, q["answer"]) if answered and q["answerable"] else 0.0,
        })
    d = pd.DataFrame(details)
    a, na = d[d.answerable], d[~d.answerable]
    answered_a = a[a.outcome != "yersiz imtina"]
    row = {"metod": method, "ROC-AUC": roc_auc_score(y, scores)}
    if method in TRAINED:
        pred = scores >= 0.5
        row.update({"precision": precision_score(y, pred), "recall": recall_score(y, pred), "F1": f1_score(y, pred)})
    else:
        row.update({"precision": np.nan, "recall": np.nan, "F1": np.nan})
    ok_all = (a.outcome == "düzgün").sum() + (na.outcome == "düzgün imtina").sum()
    row.update({
        "düzgün cavab (%)": 100 * (a.outcome == "düzgün").mean(),
        "top-3 (%)": 100 * a.top3_ok.mean(),
        "səhv cümlə (%)": 100 * (a.outcome == "səhv cümlə").mean(),
        "yersiz imtina (%)": 100 * (a.outcome == "yersiz imtina").mean(),
        "düzgün sənəd (%)": 100 * answered_a.doc_ok.mean() if len(answered_a) else np.nan,
        "token F1": a.token_f1.mean(),
        "cavabsızda imtina (%)": 100 * (na.outcome == "düzgün imtina").mean(),
        "ümumi doğruluq (%)": 100 * ok_all / len(d),
    })
    return row, d


def feature_importance(X, y):
    lr = make_model("logreg").fit(X, y)
    rf = make_model("random_forest").fit(X, y)
    return pd.DataFrame({"əlamət": FEATURES,
                         "logreg əmsalı": lr[-1].coef_[0],
                         "random_forest vacibliyi": rf.feature_importances_}) \
        .sort_values("random_forest vacibliyi", ascending=False)


def plot(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = [("düzgün cavab (%)", "#2E86AB"), ("cavabsızda imtina (%)", "#27AE60"), ("ümumi doğruluq (%)", "#34495E")]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = np.arange(len(df))
    w = 0.27
    for k, (c, color) in enumerate(cols):
        ax.bar(x + (k - 1) * w, df[c], w, label=c.replace(" (%)", ""), color=color)
    ax.set_xticks(x, df["metod"])
    ax.set_ylabel("%"); ax.set_ylim(0, 100); ax.legend(); ax.grid(axis="y", alpha=.3)
    ax.set_title("Cavab cümləsinin seçilməsi (170 sual, 5-fold sənədə görə CV)")
    fig.tight_layout()
    fig.savefig(RES / "extractive_bars.png", dpi=150)


def main():
    RES.mkdir(exist_ok=True)
    questions = load_testset()
    ext = Extractor()
    print(f"Retrieval: {ext.name}, cavab vahidi sayı: {len(ext.units)}")
    qvecs = ext.encode([ext.restore(q["question"]) for q in questions])
    X, y, qi, ui = build_dataset(ext, questions, qvecs)
    answerable = np.array([q["answerable"] for q in questions])
    groups_q = question_groups(questions)
    print(f"Öyrətmə datası: {len(y)} (sual, cümlə) cütü, {y.sum()} müsbət, {len(y) - y.sum()} mənfi")

    rows, details = [], []
    for m in METHODS:
        scores, thr = cross_validate(m, X, y, qi, groups_q, answerable)
        row, d = evaluate(m, scores, thr, X, y, qi, ui, ext, questions)
        rows.append(row)
        details.append(d)
        print(f"{m:<17} düzgün={row['düzgün cavab (%)']:5.1f}%  cavabsızda imtina={row['cavabsızda imtina (%)']:5.1f}%  "
              f"ümumi={row['ümumi doğruluq (%)']:5.1f}%  AUC={row['ROC-AUC']:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(RES / "extractive_results.csv", index=False, float_format="%.4f")
    pd.concat(details).to_csv(RES / "extractive_details.csv", index=False)
    feature_importance(X, y).to_csv(RES / "feature_importance.csv", index=False, float_format="%.4f")
    ceiling = 100 * details[0][details[0].answerable].retrieval_ok.mean()
    pd.DataFrame([{"retrieval": ext.name, "namizədlərdə düzgün cümlə var (%)": ceiling,
                   "cütlər": len(y), "müsbət": int(y.sum())}]) \
        .to_csv(RES / "extractive_meta.csv", index=False, float_format="%.2f")
    plot(df)
    print(f"Retrieval tavanı: cavablı sualların {ceiling:.1f}%-də düzgün cümlə namizədlər arasındadır")

    best = df[df.metod.isin(TRAINED)].sort_values("ümumi doğruluq (%)", ascending=False).iloc[0].metod
    print(f"\nƏn yaxşı model: {best} - bütün data üzərində yenidən öyrədilir")
    train_final(best, ext, questions)


if __name__ == "__main__":
    main()
