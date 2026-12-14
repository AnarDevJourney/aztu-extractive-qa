"""Əl ilə hazırlanmış test dəstinin yığılması və yoxlanması.

eval/questions/*.jsonl -> eval/testset.jsonl (+ eval/testset.csv)

Hər cavablı sual üçün "evidence" (sənəddən hərfi sitat) sənəd mətnində axtarılır və
onun mövqeyi (ev_start, ev_end) saxlanılır. Sitat tapılmazsa skript xəta verir - beləliklə
test dəstindəki hər cavabın mənbədə olduğu zəmanət altındadır.
"""
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QDIR = ROOT / "eval" / "questions"
OUT = ROOT / "eval" / "testset.jsonl"
DOCS = ROOT / "data" / "processed" / "docs.jsonl"


def squeeze(s):
    """Boşluqları ataraq müqayisə (PDF-dən çıxarılmış mətndə sözlərin içində boşluqlar olur)."""
    out, idx = [], []
    for i, ch in enumerate(s):
        if not ch.isspace():
            out.append(ch)
            idx.append(i)
    return "".join(out), idx


def locate(evidence, text):
    ev, _ = squeeze(evidence)
    tx, idx = squeeze(text)
    pos = tx.find(ev)
    if pos == -1:
        return None
    return idx[pos], idx[pos + len(ev) - 1] + 1


def main():
    docs = {d["doc_id"]: d["text"] for d in map(json.loads, DOCS.open(encoding="utf-8"))}
    items, errors = [], []
    for f in sorted(QDIR.glob("*.jsonl")):
        for ln, line in enumerate(f.open(encoding="utf-8"), 1):
            if not line.strip():
                continue
            q = json.loads(line)
            q["answerable"] = q["doc_id"] is not None
            if q["answerable"]:
                if q["doc_id"] not in docs:
                    errors.append(f"{f.name}:{ln} naməlum doc_id {q['doc_id']}")
                    continue
                span = locate(q["evidence"], docs[q["doc_id"]])
                if span is None:
                    errors.append(f"{f.name}:{ln} sitat tapılmadı: {q['evidence'][:70]}")
                    continue
                q["ev_start"], q["ev_end"] = span
            items.append(q)
    if errors:
        print("\n".join(errors))
        sys.exit(f"{len(errors)} xəta")

    for i, q in enumerate(items, 1):
        q["id"] = f"q{i:03d}"
    with OUT.open("w", encoding="utf-8") as f:
        for q in items:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    with OUT.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "sual", "gözlənilən cavab", "sənəd", "sübut (sitat)", "tip"])
        for q in items:
            w.writerow([q["id"], q["question"], q["answer"], q["doc_id"] or "-", q["evidence"] or "-", q["type"]])

    n_ans = sum(q["answerable"] for q in items)
    types = {}
    for q in items:
        types[q["type"]] = types.get(q["type"], 0) + 1
    print(f"{len(items)} sual ({n_ans} cavablı, {len(items) - n_ans} cavabsız) -> {OUT}")
    print("Tiplər:", ", ".join(f"{k}={v}" for k, v in sorted(types.items(), key=lambda x: -x[1])))
    per_doc = {}
    for q in items:
        per_doc[q["doc_id"] or "-"] = per_doc.get(q["doc_id"] or "-", 0) + 1
    print("Sənədlər:", ", ".join(f"{k}={v}" for k, v in sorted(per_doc.items(), key=lambda x: -x[1])))


if __name__ == "__main__":
    main()
