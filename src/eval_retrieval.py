"""3-cü addım: chunking × retrieval variantlarının müqayisəsi (LLM tələb etmir).

Hər cavablı sual üçün düzgün mənbə = sitatın (evidence) sənəddəki mövqeyi.
Chunk "uyğun" sayılır, əgər eyni sənəddəndirsə və sitatın ən azı 50%-ni əhatə edirsə
(və ya chunk-un özünün 50%-dən çoxu sitatın içindədirsə).

Metrikalar: Hit@1, Hit@3, Hit@5, MRR@10, orta axtarış vaxtı.
Nəticə: results/retrieval_results.csv, results/retrieval_heatmap.png

İstifadə:  python src/eval_retrieval.py
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from chunking import STRATEGIES, chunk_documents, load_docs
from retrievers import RETRIEVERS, DenseRetriever, HybridRetriever, build_retriever

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def load_testset():
    return [json.loads(l) for l in (ROOT / "eval" / "testset.jsonl").open(encoding="utf-8")]


def is_relevant(chunk, q):
    if not q.get("answerable") or chunk.doc_id != q["doc_id"]:
        return False
    ov = min(chunk.end, q["ev_end"]) - max(chunk.start, q["ev_start"])
    if ov <= 0:
        return False
    ev_len = q["ev_end"] - q["ev_start"]
    return ov >= 0.5 * ev_len or ov >= 0.5 * (chunk.end - chunk.start)


def first_relevant_rank(results, chunks, q):
    for rank, (i, _) in enumerate(results, 1):
        if is_relevant(chunks[i], q):
            return rank
    return None


def main():
    RES.mkdir(exist_ok=True)
    qs = [q for q in load_testset() if q["answerable"]]
    docs = load_docs()
    rows, per_q = [], []
    for st in STRATEGIES:
        chunks = chunk_documents(st, docs)
        for rname in RETRIEVERS:
            t0 = time.time()
            ret = build_retriever(rname, chunks)
            build_s = time.time() - t0
            dense = ret if isinstance(ret, DenseRetriever) else (ret.dense if isinstance(ret, HybridRetriever) else None)
            qvecs = dense.encode_queries([q["question"] for q in qs]) if dense else [None] * len(qs)
            ranks, t0 = [], time.time()
            for q, qv in zip(qs, qvecs):
                res = ret.search(q["question"], 10, qvec=qv) if qv is not None else ret.search(q["question"], 10)
                r = first_relevant_rank(res, chunks, q)
                ranks.append(r)
                per_q.append({"chunking": st, "retriever": rname, "id": q["id"], "rank": r})
            search_ms = (time.time() - t0) / len(qs) * 1000
            r = np.array([x if x else 999 for x in ranks])
            row = {
                "chunking": st, "retriever": rname, "chunks": len(chunks),
                "Hit@1": np.mean(r <= 1), "Hit@3": np.mean(r <= 3), "Hit@5": np.mean(r <= 5),
                "MRR@10": np.mean([1 / x if x <= 10 else 0 for x in r]),
                "index_s": round(build_s, 1), "search_ms": round(search_ms, 1),
            }
            rows.append(row)
            print(f"{st:<11} {rname:<9} Hit@1={row['Hit@1']:.3f} Hit@5={row['Hit@5']:.3f} MRR={row['MRR@10']:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(RES / "retrieval_results.csv", index=False, float_format="%.4f")
    pd.DataFrame(per_q).to_csv(RES / "retrieval_per_question.csv", index=False)
    plot(df)
    best = df.sort_values(["Hit@5", "MRR@10"], ascending=False).iloc[0]
    print(f"\nƏn yaxşı: {best.chunking} + {best.retriever}  Hit@5={best['Hit@5']:.3f}  MRR={best['MRR@10']:.3f}")


def plot(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, metric in zip(axes, ["Hit@5", "MRR@10"]):
        piv = df.pivot(index="chunking", columns="retriever", values=metric).loc[STRATEGIES, RETRIEVERS]
        im = ax.imshow(piv.values, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(RETRIEVERS)), RETRIEVERS, rotation=30)
        ax.set_yticks(range(len(STRATEGIES)), STRATEGIES)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.6 else "black")
        ax.set_title(metric)
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.suptitle("Chunking × Retrieval müqayisəsi (144 cavablı sual)")
    fig.savefig(RES / "retrieval_heatmap.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
