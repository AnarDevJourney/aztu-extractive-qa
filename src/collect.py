"""1-ci addım: açıq sənədlərin yığılması.

data/sources.json-dakı hər mənbə üçün:
  - edu.gov.az səhifəsindən e-qanun.az linki və ya PDF tapılır,
  - e-qanun.az-dan sənədin rəsmi HTML mətni (və statusu) yüklənir,
  - PDF-lər birbaşa yüklənir.
Nəticə: data/raw/<id>.(html|pdf) + data/raw/meta.json

İstifadə:  python src/collect.py
"""
import json
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
HEADERS = {"User-Agent": "Mozilla/5.0 (student RAG project)", "Accept-Language": "AZ"}
EQANUN_API = "https://api.e-qanun.az/framework/{}"


def get(url, **kw):
    r = requests.get(url, headers=HEADERS, timeout=60, **kw)
    r.raise_for_status()
    return r


def eqanun_meta(fid):
    data = get(EQANUN_API.format(fid)).json()["data"]
    req = data["requisite"]
    return {
        "eqanun_id": fid,
        "title": req["title"],
        "accept_date": req.get("acceptDate"),
        "issuer": req.get("typeName"),
        "status": req.get("statusName"),
        "html_url": data["htmlUrl"],
        "url": f"https://e-qanun.az/framework/{fid}",
    }


def resolve_edu_page(url):
    """edu.gov.az sənəd səhifəsindən e-qanun ID-si və ya PDF linkini tapır."""
    soup = BeautifulSoup(get(url).text, "html.parser")
    title = soup.title.get_text(" ", strip=True).split("|")[0].strip() if soup.title else ""
    links = [a.get("href", "") for a in soup.find_all("a")]
    for h in links:
        m = re.search(r"e-qanun\.az/framework/(\d+)", h)
        if m:
            return {"eqanun_id": int(m.group(1)), "edu_title": title}
    for h in links:
        if re.search(r"/uploads?/.+\.pdf$", h, re.I) and "logo" not in h:
            return {"pdf": requests.compat.urljoin(url, h), "edu_title": title}
    # Mətn səhifənin özündədirsə - onu saxlayırıq
    return {"inline_html": True, "edu_title": title}


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    sources = json.loads((ROOT / "data" / "sources.json").read_text(encoding="utf-8"))["sources"]
    meta = {}
    for s in sources:
        sid = s["id"]
        try:
            info = {"source_page": s.get("edu_page")}
            if "edu_page" in s:
                info.update(resolve_edu_page(s["edu_page"]))
            if "eqanun_id" in s:
                info["eqanun_id"] = s["eqanun_id"]
            if "pdf" in s:
                info["pdf"] = s["pdf"]

            if info.get("eqanun_id"):
                # e-qanun.az HTML-i avtomatik yükləməyə icazə verməyə bilər (403) - onda
                # mənbəni sources.json-da açıq PDF nüsxəsi ilə əvəz etmək lazımdır.
                info.update(eqanun_meta(info["eqanun_id"]))
                html = get(info["html_url"]).content
                (RAW / f"{sid}.html").write_bytes(html)
                info["file"] = f"{sid}.html"
            elif info.get("pdf"):
                (RAW / f"{sid}.pdf").write_bytes(get(info["pdf"]).content)
                info.update(file=f"{sid}.pdf", url=info["pdf"], title=info.get("edu_title") or sid)
            else:
                content = get(s["edu_page"]).content
                ext = "pdf" if content.startswith(b"%PDF") else "page.html"  # printpage birbaşa PDF qaytarır
                (RAW / f"{sid}.{ext}").write_bytes(content)
                info.update(file=f"{sid}.{ext}", url=s["edu_page"], title=info.get("edu_title") or sid)
            info["title"] = s.get("title") or info.get("title", sid)
            meta[sid] = info
            print(f"[OK] {sid}: {info.get('title', '')[:80]} ({info.get('status', '-')})")
        except Exception as e:  # bir sənədin xətası bütün prosesi dayandırmasın
            print(f"[XƏTA] {sid}: {e}")
        time.sleep(1)  # serverə hörmət
    (RAW / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{len(meta)}/{len(sources)} sənəd yükləndi -> {RAW}")


if __name__ == "__main__":
    main()
