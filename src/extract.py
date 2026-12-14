"""2-ci addım: PDF/HTML fayllarından təmiz mətnin çıxarılması.

Nəticə: data/processed/docs.jsonl  (hər sətir: {doc_id, title, url, text})
Əl ilə əlavə edilmiş sənədlər (data/raw/manual/*.pdf|*.txt) də daxil edilir.

İstifadə:  python src/extract.py
"""
import json
import re
import unicodedata
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "docs.jsonl"
MIN_CHARS = 1500  # yalnız başlıqdan ibarət (mətni əlavədə olan) sənədləri atırıq


# Bəzi rəsmi mətnlərdə latın hərflərinin yerinə eyni görünən kiril hərfləri işlənib
# ("prоfessоr" kimi) - bu, açar söz axtarışını pozur.
HOMOGLYPHS = str.maketrans("аеорсхуіјһАВЕКМНОРСТХ", "aeopcxyijhABEKMHOPCTX")


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(HOMOGLYPHS)
    text = text.replace(" ", " ").replace("­", "")
    # Bəzi PDF-lərdə "ə" əvəzinə "ǝ" (U+01DD) olur
    text = text.replace("ǝ", "ə").replace("Ǝ", "Ə")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"-\n(?=[a-zəöüğışç])", "", text)  # sətir sonu defislə bölünmüş sözlər
    lines = [ln.strip() for ln in text.split("\n")]
    # Səhifə nömrəsi kimi tək rəqəmli sətirləri at
    lines = [ln for ln in lines if ln and not re.fullmatch(r"\d{1,3}", ln)]
    text = "\n".join(lines)
    # Cümlə ortasında qırılmış sətirləri birləşdir (növbəti sətir kiçik hərflə başlayırsa)
    text = re.sub(r"\n(?=[a-zəöüğışç(«“\"])", " ", text)
    return re.sub(r"\n{2,}", "\n", text).strip()


def from_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    return "\n".join((p.extract_text() or "") for p in reader.pages)


def from_html(path: Path) -> str:
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    for t in soup(["script", "style", "nav", "header", "footer", "form", "noscript"]):
        t.decompose()
    # Mətnin əsas hissəsi: ən çox <p> olan blok
    blocks = soup.find_all(["div", "article", "section", "td"])
    best = max(blocks, key=lambda d: len(d.find_all("p")) - 0.5 * len(d.find_all("a")), default=soup)
    return best.get_text("\n", strip=True)


def main():
    meta = json.loads((RAW / "meta.json").read_text(encoding="utf-8"))
    docs = []
    for sid, info in meta.items():
        path = RAW / info["file"]
        raw = from_pdf(path) if path.suffix == ".pdf" else from_html(path)
        text = clean(raw)
        if len(text) < MIN_CHARS or text.count("?") > len(text) / 50:  # boş və ya kodlaşdırması pozulmuş
            print(f"[atlandı] {sid}: {len(text)} simvol")
            continue
        docs.append({"doc_id": sid, "title": info.get("title", sid), "url": info.get("url", ""), "text": text})
    manual = RAW / "manual"
    if manual.exists():
        for path in sorted(manual.iterdir()):
            if path.suffix.lower() == ".pdf":
                text = clean(from_pdf(path))
            elif path.suffix.lower() == ".txt":
                text = clean(path.read_text(encoding="utf-8"))
            else:
                continue
            docs.append({"doc_id": path.stem, "title": path.stem, "url": f"manual/{path.name}", "text": text})

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    total = sum(len(d["text"]) for d in docs)
    for d in docs:
        print(f"{d['doc_id']:<32} {len(d['text']):>8} simvol")
    print(f"\n{len(docs)} sənəd, cəmi {total:,} simvol -> {OUT}")


if __name__ == "__main__":
    main()
