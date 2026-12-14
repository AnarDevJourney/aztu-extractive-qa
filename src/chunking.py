"""Sənədlərin parçalara bölünməsi (chunking) - 4 strategiya.

Hər chunk sənəd mətnindəki mövqeyini (start, end) saxlayır. Bu, qiymətləndirmədə
"chunk düzgün mənbəni əhatə edirmi?" sualını chunking üsulundan asılı olmadan
yoxlamağa imkan verir.

  fixed_500   - 500 simvolluq sabit pəncərə, 100 simvol üst-üstə düşmə
  fixed_1000  - 1000 simvolluq sabit pəncərə, 200 simvol üst-üstə düşmə
  sentence    - cümlələr ~700 simvola qədər qruplaşdırılır, 1 cümlə üst-üstə düşmə
  structural  - hüquqi sənədin bəndləri (1., 2.3., 4.1.2. ...) üzrə bölünür,
                kiçik bəndlər birləşdirilir, böyükləri cümlələrlə bölünür;
                hər chunk-a sənəd başlığı və aid olduğu bölmə başlığı əlavə olunur
"""
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "processed" / "docs.jsonl"

STRATEGIES = ["fixed_500", "fixed_1000", "sentence", "structural"]


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    url: str
    start: int
    end: int
    text: str          # embedding/axtarış üçün mətn (structural-da başlıq prefiksi ilə)


def load_docs():
    return [json.loads(line) for line in DOCS.open(encoding="utf-8")]


def _snap(text, pos, direction):
    """Mövqeyi ən yaxın boşluğa çəkir ki, sözlər yarıda kəsilməsin."""
    if pos <= 0 or pos >= len(text):
        return max(0, min(pos, len(text)))
    if direction < 0:
        j = text.rfind(" ", 0, pos)
        return j + 1 if j != -1 and pos - j < 60 else pos
    j = text.find(" ", pos)
    return j if j != -1 and j - pos < 60 else pos


def fixed_spans(text, size, overlap):
    spans, start = [], 0
    while start < len(text):
        end = _snap(text, start + size, +1)
        spans.append((start, end))
        if end >= len(text):
            break
        start = _snap(text, end - overlap, -1)
    return spans


SENT_RE = re.compile(r"(?<=[.;:!?])\s+(?=[A-ZƏÖÜĞIİŞÇ0-9“\"(])|\n")


def sentence_spans(text, start=0, end=None):
    end = len(text) if end is None else end
    spans, pos = [], start
    for m in SENT_RE.finditer(text, start, end):
        if m.start() > pos:
            spans.append((pos, m.start()))
        pos = m.end()
    if pos < end:
        spans.append((pos, end))
    return spans


def group_spans(spans, max_chars, overlap_units=0):
    """Ardıcıl kiçik span-ları max_chars-a qədər birləşdirir."""
    out, i = [], 0
    while i < len(spans):
        j, s = i, spans[i][0]
        while j + 1 < len(spans) and spans[j + 1][1] - s <= max_chars:
            j += 1
        out.append((s, spans[j][1]))
        i = j + 1 if overlap_units == 0 or j == i else j + 1 - overlap_units
    return out


ITEM_RE = re.compile(r"(?m)^(?:\d{1,2}\.){1,4}\s|^(?:Maddə|Madd[əe])\s+\d+")
HEADING_RE = re.compile(r"(?m)^(?:\d{1,2}\.\s+[A-ZƏÖÜĞIİŞÇ][^\n]{3,80}$|Maddə\s+\d+\.[^\n]{0,100})")


def structural_spans(text, max_chars=900, min_chars=200):
    starts = sorted({0, *[m.start() for m in ITEM_RE.finditer(text)]})
    items = [(s, e) for s, e in zip(starts, starts[1:] + [len(text)]) if text[s:e].strip()]
    pieces = []
    for s, e in items:
        if e - s > max_chars:  # çox uzun bənd - cümlələrlə böl
            pieces.extend(group_spans(sentence_spans(text, s, e), max_chars))
        else:
            pieces.append((s, e))
    # çox kiçik bəndləri qonşusu ilə birləşdir
    merged = []
    for s, e in pieces:
        if merged and (e - s < min_chars or merged[-1][1] - merged[-1][0] < min_chars) \
                and e - merged[-1][0] <= max_chars:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return merged


def section_heading(text, pos):
    """pos-dan əvvəlki ən yaxın bölmə başlığı ("3. Tələbələrin köçürülməsi" kimi)."""
    last = None
    for m in HEADING_RE.finditer(text, 0, pos):
        last = m.group(0).strip()
    return last


def chunk_documents(strategy, docs=None):
    docs = docs or load_docs()
    chunks = []
    for d in docs:
        text = d["text"]
        if strategy == "fixed_500":
            spans = fixed_spans(text, 500, 100)
        elif strategy == "fixed_1000":
            spans = fixed_spans(text, 1000, 200)
        elif strategy == "sentence":
            spans = group_spans(sentence_spans(text), 700, overlap_units=1)
        elif strategy == "structural":
            spans = structural_spans(text)
        else:
            raise ValueError(strategy)
        for i, (s, e) in enumerate(spans):
            body = text[s:e].strip()
            if len(body) < 30:
                continue
            if strategy == "structural":
                head = section_heading(text, s)
                prefix = f"[{d['title']}]" + (f" {head}" if head and not body.startswith(head) else "")
                body = f"{prefix}\n{body}"
            chunks.append(Chunk(f"{d['doc_id']}#{i}", d["doc_id"], d["title"], d["url"], s, e, body))
    return chunks


if __name__ == "__main__":
    docs = load_docs()
    for st in STRATEGIES:
        ch = chunk_documents(st, docs)
        lens = [c.end - c.start for c in ch]
        print(f"{st:<12} chunk sayı={len(ch):>5}  orta uzunluq={sum(lens) / len(lens):>6.0f} simvol")
    print("\nNümunə (structural):\n", asdict(chunk_documents("structural", docs)[40])["text"][:500])
