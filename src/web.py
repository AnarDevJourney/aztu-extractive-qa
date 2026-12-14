"""Sual-cavab sistemi üçün veb interfeys (Flask).

İşə salmaq:   python src/web.py            -> http://127.0.0.1:5000
              python src/web.py --port 8080
"""
import argparse
import random
import time
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from answer_classifier import load_testset
from chunking import load_docs
from rag import NO_ANSWER, QA

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
CONTEXT_CHARS = 350

app = Flask(__name__, static_folder=None)
STATE = {}


def snap(text, pos, direction):
    """Konteksti söz ortasında kəsməmək üçün ən yaxın boşluğa çəkir."""
    if pos <= 0 or pos >= len(text):
        return max(0, min(pos, len(text)))
    j = text.rfind(" ", 0, pos) if direction < 0 else text.find(" ", pos)
    return pos if j == -1 else j


def context_of(unit):
    text = STATE["docs"][unit.doc_id]["text"]
    s = snap(text, unit.start - CONTEXT_CHARS, -1)
    e = snap(text, unit.end + CONTEXT_CHARS, +1)
    clean = lambda t: " ".join(t.split())
    return {"before": ("… " if s > 0 else "") + clean(text[s:unit.start]),
            "match": clean(text[unit.start:unit.end]),
            "after": clean(text[unit.end:e]) + (" …" if e < len(text) else "")}


def unit_json(unit, prob):
    return {"text": unit.text, "prob": round(prob, 4), "doc_id": unit.doc_id,
            "title": unit.title, "url": unit.url, "context": context_of(unit)}


@app.get("/")
def index():
    return send_from_directory(WEB, "index.html")


@app.get("/static/<path:name>")
def static_files(name):
    return send_from_directory(WEB, name)


@app.get("/api/info")
def info():
    qa = STATE["qa"]
    return jsonify({
        "model": STATE["model_name"], "threshold": qa.threshold, "retrieval": qa.ext.name,
        "n_units": len(qa.ext.units), "n_chunks": len(qa.ext.chunks),
        "docs": [{"doc_id": d["doc_id"], "title": d["title"], "url": d["url"], "chars": len(d["text"])}
                 for d in STATE["docs"].values()],
        "examples": random.sample(STATE["examples"], k=min(6, len(STATE["examples"]))),
    })


@app.post("/api/ask")
def ask():
    q = (request.get_json(silent=True) or {}).get("question", "").strip()
    if not q:
        return jsonify({"error": "Sual boşdur."}), 400
    if len(q) > 500:
        return jsonify({"error": "Sual çox uzundur (maksimum 500 simvol)."}), 400
    t0 = time.time()
    r = STATE["qa"].answer(q, n_alt=3)
    return jsonify({
        "question": q,
        "normalized": r["normalized"],
        "answer": r["answer"],
        "abstained": r["abstained"],
        "no_answer_text": NO_ANSWER,
        "threshold": STATE["qa"].threshold,
        "best": unit_json(r["source"], r["prob"]) if r["source"] is not None else None,
        "alternatives": [unit_json(u, p) for u, p in r["alternatives"]],
        "elapsed_ms": round((time.time() - t0) * 1000),
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    a = ap.parse_args()
    print("Model və indekslər yüklənir...")
    STATE["qa"] = QA()
    from answer_classifier import load_model
    STATE["model_name"] = load_model()["name"]
    STATE["docs"] = {d["doc_id"]: d for d in load_docs()}
    STATE["examples"] = [q["question"] for q in load_testset() if q["answerable"]]
    print(f"Hazırdır: http://{a.host}:{a.port}")
    app.run(host=a.host, port=a.port, debug=False)


if __name__ == "__main__":
    main()
