"""Cavab cümləsini seçən classifier (LLM-siz, extractive QA).

İdeya:
  1. Retriever (default: structural + hybrid) suala ən uyğun 5 parçanı tapır.
  2. Parçalar "cavab vahidlərinə" (cümlə / bənd) bölünür - bunlar namizədlərdir.
  3. Hər (sual, namizəd) cütü üçün sadə əlamətlər (features) hesablanır.
  4. Öyrədilmiş classifier hər namizədə "bu cümlə cavabdır" ehtimalı verir.
  5. Ən yüksək ehtimal >= threshold -> həmin cümlə cavabdır, əks halda "tapılmadı".

Öyrətmə datası test dəstindən gəlir (supervised): hər cavablı sualın sənəddəki
sitatı (evidence) məlumdur, ona görə sitatla üst-üstə düşən namizəd = 1 (müsbət),
qalan namizədlər = 0 (mənfi). Cavabsız sualların bütün namizədləri mənfidir.

Yekun modeli öyrədib yadda saxlamaq:   python src/answer_classifier.py
"""
import json
import re
from pathlib import Path

import numpy as np

from chunking import ITEM_RE, Chunk, chunk_documents, group_spans, load_docs, sentence_spans
from retrievers import BM25Retriever, DenseRetriever, build_retriever, tokenize

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "data" / "models" / "answer_clf.joblib"

# ---------------------------------------------------------------- diakritiklərin bərpası

# İstifadəçilər çox vaxt "tecrubenin neticesi" yazır ("təcrübənin nəticəsi" əvəzinə).
# Belə sözlər sənədlərin lüğəti əsasında bərpa olunur:
#   1. hərflər sadələşdirilir (ə->e, ı->i, ö->o, ü->u, ş->s, ç->c, ğ->g);
#   2. eyni sadələşmiş formalı ən çox rast gəlinən korpus sözü götürülür ("tecrubenin" -> "təcrübənin");
#   3. söz korpusda yoxdursa, ən uzun tanınan kök götürülür, şəkilçi isə ahəng qanununa görə
#      (kökün son saitinə əsasən) korpusdan öyrənilmiş formaya çevrilir ("universitete" -> "universitetə",
#      "nedir" -> "nədir", "varmi" -> "varmı").
FOLD = str.maketrans({"ə": "e", "ı": "i", "ö": "o", "ü": "u", "ş": "s", "ç": "c", "ğ": "g"})
WORD_RE = re.compile(r"[A-Za-zƏəÖöÜüĞğIıİiŞşÇç]+")
AZ_CHARS = set("əıöüşçğƏÖÜŞÇĞİ")
VOWELS = set("aıoueəiöü")
MIN_PREFIX, MAX_SUFFIX = 4, 6


def az_lower(s):
    return s.replace("I", "ı").replace("İ", "i").lower()


def az_upper(s):
    return s.replace("i", "İ").replace("ı", "I").upper()


def last_vowel(s):
    return next((ch for ch in reversed(s) if ch in VOWELS), "")


class DiacriticRestorer:
    def __init__(self, docs):
        from collections import Counter
        counts = Counter(w for d in docs for w in WORD_RE.findall(az_lower(d["text"])) if len(w) >= 2)
        prefix, suffix = Counter(), Counter()
        for w, c in counts.items():
            for k in range(MIN_PREFIX, len(w) + 1):
                prefix[w[:k]] += c
            for k in range(max(2, len(w) - MAX_SUFFIX), len(w)):  # kök >= 2 hərf, şəkilçi 1..6 hərf
                suffix[(last_vowel(w[:k]), w[k:])] += c
        self.word = self._best(counts, lambda w: w.translate(FOLD))
        self.prefix = self._best(prefix, lambda p: p.translate(FOLD))
        self.suffix = self._best(suffix, lambda x: (x[0], x[1].translate(FOLD)))

    @staticmethod
    def _best(counter, key):
        """Sadələşmiş forma -> ən çox rast gəlinən orijinal forma."""
        out = {}
        for item, _ in counter.most_common():
            out.setdefault(key(item), item)
        return out

    def _restore_suffix(self, stem, rest):
        out = ""
        while rest:  # şəkilçini soldan ən uzun tanınan hissələrlə bərpa edir
            for k in range(len(rest), 0, -1):
                hit = self.suffix.get((last_vowel(stem + out), rest[:k]))
                if hit:
                    out, rest = out + hit[1], rest[k:]
                    break
            else:
                out, rest = out + rest, ""
        return out

    def _lookup(self, folded):
        if folded in self.word:
            return self.word[folded]
        for k in range(len(folded) - 1, 1, -1):  # ən uzun tanınan kök + şəkilçi
            stem = self.prefix.get(folded[:k]) if k >= MIN_PREFIX else self.word.get(folded[:k])
            if stem:
                return stem + self._restore_suffix(stem, folded[k:])
        return None

    def restore_word(self, w):
        if AZ_CHARS & set(w):  # azərbaycan hərfləri var - istifadəçi düzgün yazıb
            return w
        res = self._lookup(az_lower(w).translate(FOLD))
        if not res or res == az_lower(w):
            return w
        if w.isupper() and len(w) > 1:  # böyük/kiçik hərfləri saxla
            return az_upper(res)
        return az_upper(res[0]) + res[1:] if w[0].isupper() else res

    def __call__(self, text):
        text = WORD_RE.sub(lambda m: self.restore_word(m.group(0)), " ".join(text.split()))
        # e5 modeli böyük hərfə və durğu işarəsinə həssasdır: sual standart formaya salınır
        if text and text[0].islower():
            text = az_upper(text[0]) + text[1:]
        if text and text[-1] not in ".?!":
            text += "?"
        return text


# ---------------------------------------------------------------- cavab vahidləri

# Cümlə sonu (. ; ! ?) və ya siyahı elementinin (-, •, a), 1)) başlanğıcı. PDF-də sətir sonları
# cümlənin ortasında da ola bilər, ona görə hər "\n" sərhəd sayılmır. Rəqəmdən sonrakı nöqtə
# ("5.1.") bənd nömrəsidir, cümlə sonu deyil.
UNIT_RE = re.compile(r"(?<=[^\d\s][.;!?])\s+(?=[A-ZƏÖÜĞIİŞÇ0-9“\"(•–-])"
                     r"|\n(?=\s*(?:[•–-]|[a-zçğışöüə0-9]{1,2}\)))")
MIN_UNIT, MAX_UNIT = 40, 500


def unit_spans(text):
    cuts = sorted({0, len(text), *[m.end() for m in UNIT_RE.finditer(text)],
                   *[m.start() for m in ITEM_RE.finditer(text)]})
    spans = [(s, e) for s, e in zip(cuts, cuts[1:]) if text[s:e].strip()]
    out = []
    for s, e in spans:
        if e - s > MAX_UNIT:  # çox uzun bənd - sətirlər/cümlələr üzrə bölünür
            out.extend(group_spans(sentence_spans(text, s, e), 400))
        elif out and out[-1][1] - out[-1][0] < MIN_UNIT:  # çox qısa parça növbəti ilə birləşir
            out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return out


def build_units(docs):
    units = []
    for d in docs:
        for i, (s, e) in enumerate(unit_spans(d["text"])):
            body = " ".join(d["text"][s:e].split())
            if len(body) >= 15:
                units.append(Chunk(f"{d['doc_id']}#u{i}", d["doc_id"], d["title"], d["url"], s, e, body))
    return units


def is_answer_unit(unit, q):
    """Vahid sitatla (evidence) kifayət qədər üst-üstə düşürmü? (eval_retrieval.is_relevant ilə eyni qayda)"""
    if not q.get("answerable") or unit.doc_id != q["doc_id"]:
        return False
    ov = min(unit.end, q["ev_end"]) - max(unit.start, q["ev_start"])
    if ov <= 0:
        return False
    return ov >= 0.5 * (q["ev_end"] - q["ev_start"]) or ov >= 0.5 * (unit.end - unit.start)


# ---------------------------------------------------------------- əlamətlər (features)

NUM_Q_RE = re.compile(r"neçə|nə qədər|nə müddət|faiz|məbləğ|həcm|ən az|ən çox|minimum|maksimum|hədd", re.I)
DIGIT_RE = re.compile(r"\d")

FEATURES = [
    "cos",            # e5-base: sual ilə cümlənin məna oxşarlığı
    "cos_gap",        # cos - namizədlər arasında ən yüksək cos (0 = ən yaxşısı)
    "cos_rank",       # namizədlər arasında cos üzrə yeri (log)
    "bm25_rel",       # BM25 balı / namizədlər arasında ən yüksək BM25
    "bm25_rank",      # namizədlər arasında BM25 üzrə yeri (log)
    "word_overlap",   # sualdakı sözlərin (köklərin) neçə faizi cümlədə var
    "bigram_overlap", # sualdakı söz cütlərinin neçə faizi cümlədə var
    "num_match",      # sual rəqəm soruşur (neçə, nə qədər...) və cümlədə rəqəm var
    "has_digit",      # cümlədə rəqəm var
    "chunk_rank",     # cümlənin gəldiyi parçanın retrieval-dakı yeri (1..5)
    "log_len",        # cümlənin uzunluğu (log simvol)
    "title_overlap",  # cümlə sözlərinin neçə faizi sənəd başlığındadır (başlıq cümləsi cavab olmur)
    "doc_pos",        # cümlənin sənəddəki nisbi mövqeyi (0 = əvvəl, 1 = son)
]


def _bigrams(toks):
    return set(zip(toks, toks[1:]))


class Extractor:
    """Retrieval + namizəd cümlələrin yığılması + əlamətlərin hesablanması."""

    def __init__(self, chunking="structural", retriever="hybrid", k=5, docs=None):
        docs = docs or load_docs()
        self.k = k
        self.chunks = chunk_documents(chunking, docs)
        self.retriever = build_retriever(retriever, self.chunks)
        self.units = build_units(docs)
        self.restore = DiacriticRestorer(docs)
        self.doc_len = {d["doc_id"]: len(d["text"]) for d in docs}
        self.title_toks = {d["doc_id"]: set(tokenize(d["title"])) for d in docs}
        self.unit_bm25 = BM25Retriever(self.units)
        self.unit_dense = DenseRetriever(self.units, "e5_base")
        self.by_doc = {}
        for i, u in enumerate(self.units):
            self.by_doc.setdefault(u.doc_id, []).append(i)
        self.name = f"{chunking}+{retriever}"

    def encode(self, questions):
        return self.unit_dense.encode_queries(questions)

    def candidates(self, question, qvec):
        """Top-k parçanın içindəki cavab vahidləri: {unit_idx: parçanın yeri (1..k)}."""
        dense = getattr(self.retriever, "dense", self.retriever)
        # qvec e5-base vektorudur - yalnız retriever də e5-base istifadə edirsə ötürülür
        kw = {"qvec": qvec} if isinstance(dense, DenseRetriever) and dense.name == "e5_base" else {}
        cand = {}
        for rank, (ci, _) in enumerate(self.retriever.search(question, self.k, **kw), 1):
            c = self.chunks[ci]
            for ui in self.by_doc.get(c.doc_id, []):
                u = self.units[ui]
                ov = min(u.end, c.end) - max(u.start, c.start)
                if ov > 0 and (ov >= 0.5 * (u.end - u.start) or ov >= 0.5 * (c.end - c.start)):
                    cand.setdefault(ui, rank)
        return cand

    def features(self, question, qvec):
        """Namizədlərin siyahısı və onların əlamət matrisi (n_namizəd × len(FEATURES))."""
        cand = self.candidates(question, qvec)
        idx = list(cand)
        if not idx:
            return idx, np.zeros((0, len(FEATURES)))
        cos = self.unit_dense.emb[idx] @ qvec
        bm = self.unit_bm25.bm.get_scores(tokenize(question))[idx]
        qt = tokenize(question)
        qset, qbi = set(qt), _bigrams(qt)
        asks_num = bool(NUM_Q_RE.search(question))
        cos_rank = np.argsort(np.argsort(-cos))
        bm_rank = np.argsort(np.argsort(-bm))
        rows = []
        for j, ui in enumerate(idx):
            u = self.units[ui]
            text = u.text
            ut = tokenize(text)
            has_digit = bool(DIGIT_RE.search(text))
            rows.append([
                cos[j],
                cos[j] - cos.max(),
                np.log1p(cos_rank[j]),
                bm[j] / (bm.max() + 1e-9),
                np.log1p(bm_rank[j]),
                len(qset & set(ut)) / max(len(qset), 1),
                len(qbi & _bigrams(ut)) / max(len(qbi), 1),
                float(asks_num and has_digit),
                float(has_digit),
                float(cand[ui]),
                np.log(len(text)),
                len(set(ut) & self.title_toks[u.doc_id]) / max(len(set(ut)), 1),
                u.start / max(self.doc_len[u.doc_id], 1),
            ])
        return idx, np.asarray(rows, dtype=float)


def build_dataset(ext, questions, qvecs):
    """Bütün suallar üçün (sual, namizəd) cütləri: X, y, sual nömrəsi, vahid indeksi."""
    X, y, qi, ui = [], [], [], []
    for n, (q, v) in enumerate(zip(questions, qvecs)):
        idx, F = ext.features(ext.restore(q["question"]), v)
        X.append(F)
        y += [int(is_answer_unit(ext.units[i], q)) for i in idx]
        qi += [n] * len(idx)
        ui += idx
    return np.vstack(X), np.array(y), np.array(qi), np.array(ui)


# ---------------------------------------------------------------- modellər

def make_model(name):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample",
                                      random_state=0, n_jobs=-1)
    raise ValueError(name)


def best_per_question(scores, qi, n_questions):
    """Hər sual üçün ən yüksək ballı namizədin sətri (yoxdursa -1) və balı."""
    best_row = np.full(n_questions, -1)
    best_score = np.full(n_questions, -np.inf)
    for r, (s, q) in enumerate(zip(scores, qi)):
        if s > best_score[q]:
            best_score[q], best_row[q] = s, r
    return best_row, best_score


def choose_threshold(scores, y, qi, answerable):
    """Ümumi doğruluğu (cavablıda düzgün cümlə + cavabsızda imtina) maksimum edən threshold."""
    best_row, best_score = best_per_question(scores, qi, len(answerable))
    top_ok = np.array([r >= 0 and y[r] == 1 for r in best_row])
    cands = np.unique(best_score[np.isfinite(best_score)])
    best_t, best_acc = -np.inf, -1.0
    for t in np.concatenate([[-np.inf], cands]):
        answered = best_score >= t
        acc = np.mean(np.where(answerable, answered & top_ok, ~answered))
        if acc > best_acc:
            best_t, best_acc = t, acc
    if np.isfinite(best_t):  # qonşu ballar arasında ortaya çək
        lower = cands[cands < best_t]
        if len(lower):
            best_t = (best_t + lower.max()) / 2
    return float(best_t)


def oof_scores(name, X, y, groups, n_splits=5):
    """Cross-validation ilə hər cütün "görülməmiş" ehtimalı (out-of-fold)."""
    from sklearn.model_selection import GroupKFold
    out = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        out[te] = make_model(name).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return out


def load_testset():
    return [json.loads(l) for l in (ROOT / "eval" / "testset.jsonl").open(encoding="utf-8")]


def question_groups(questions):
    """Qruplar sənədə görədir: eyni sənədin sualları ya öyrətmədə, ya testdə olur."""
    return np.array([q["doc_id"] or f"none_{q['id']}" for q in questions])


def train_final(name="logreg", ext=None, questions=None):
    """Yekun modeli bütün test dəsti üzərində öyrədir və diskə yazır."""
    import joblib
    ext = ext or Extractor()
    questions = questions or load_testset()
    qvecs = ext.encode([ext.restore(q["question"]) for q in questions])
    X, y, qi, _ = build_dataset(ext, questions, qvecs)
    groups = question_groups(questions)[qi]
    answerable = np.array([q["answerable"] for q in questions])
    thr = choose_threshold(oof_scores(name, X, y, groups), y, qi, answerable)
    model = make_model(name).fit(X, y)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"name": name, "model": model, "threshold": thr, "features": FEATURES,
                 "retrieval": ext.name}, MODEL_PATH)
    print(f"Model: {name}, threshold={thr:.3f}, nümunə={len(y)} ({y.sum()} müsbət) -> {MODEL_PATH}")
    return MODEL_PATH


def load_model():
    import joblib
    obj = joblib.load(MODEL_PATH)
    if obj.get("features") != FEATURES:
        raise RuntimeError("Model köhnədir (əlamətlər dəyişib) - yenidən öyrədin: python src/answer_classifier.py")
    return obj


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="logreg", choices=["logreg", "random_forest"])
    train_final(ap.parse_args().model)
