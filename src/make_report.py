"""5-ci addım: nəticələrdən hesabatın (report/Hesabat.docx) avtomatik yaradılması.

results/ qovluğundakı fayllar oxunur; classifier nəticələri hələ yoxdursa, hesabatda
müvafiq bölmə "işə salınmayıb" kimi qeyd olunur. Hər təcrübədən sonra yenidən işə salın:
    python src/make_report.py
"""
import json
from datetime import date
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "report" / "Hesabat.docx"

CHUNK_DESC = {
    "fixed_500": "500 simvolluq sabit pəncərə, 100 simvol üst-üstə düşmə",
    "fixed_1000": "1000 simvolluq sabit pəncərə, 200 simvol üst-üstə düşmə",
    "sentence": "cümlələr ~700 simvola qədər qruplaşdırılır, 1 cümlə üst-üstə düşmə",
    "structural": "hüquqi sənədin bəndləri (1.1., 2.3.4. və s.) üzrə bölmə + sənəd və bölmə başlığı prefiksi",
}
RET_DESC = {
    "tfidf": "TF-IDF (söz uni/biqramları), kosinus oxşarlığı — baza xətti",
    "bm25": "BM25 (Okapi), Azərbaycan dili üçün sadə kök kəsmə (ilk 6 hərf)",
    "minilm": "paraphrase-multilingual-MiniLM-L12-v2 (118M parametr, 384 ölçü)",
    "e5_small": "multilingual-e5-small (118M parametr, 384 ölçü)",
    "e5_base": "multilingual-e5-base (278M parametr, 768 ölçü)",
    "hybrid": "BM25 + e5-base, Reciprocal Rank Fusion (k=60)",
}


def table(doc, df, fmt="{:.1f}", widths=None):
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = "Light Grid Accent 1"
    for i, c in enumerate(df.columns):
        cell = t.rows[0].cells[i]
        cell.text = str(c)
        cell.paragraphs[0].runs[0].font.bold = True
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = fmt.format(v) if isinstance(v, float) else str(v)
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    return t


def para(doc, text, bold=False, italic=False, size=None, color=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold, r.italic = bold, italic
    if size:
        r.font.size = Pt(size)
    if color:
        r.font.color.rgb = RGBColor(*color)
    return p


def bullet(doc, text):
    doc.add_paragraph(text, style="List Bullet")


def corpus_section(doc):
    meta = json.loads((ROOT / "data" / "raw" / "meta.json").read_text(encoding="utf-8"))
    docs = [json.loads(l) for l in (ROOT / "data" / "processed" / "docs.jsonl").open(encoding="utf-8")]
    doc.add_heading("2. Dataset: sənədlərin yığılması", 1)
    para(doc, "Hazır dataset olmadığı üçün korpus açıq rəsmi mənbələrdən yığılıb: Elm və Təhsil Nazirliyinin "
              "saytı (edu.gov.az, “Ali təhsil” normativ sənədlər bölməsi), Nazirlər Kabinetinin qərarları və "
              "universitetlərin saytlarında dərc olunmuş rəsmi sənəd nüsxələri. Yükləmə src/collect.py ilə "
              "avtomatlaşdırılıb (mənbələrin siyahısı: data/sources.json).")
    rows = [{"Sənəd": d["title"][:95], "Simvol": f"{len(d['text']):,}", "Mənbə": d["url"][:60]} for d in docs]
    table(doc, pd.DataFrame(rows), widths=[9, 1.8, 6])
    total = sum(len(d["text"]) for d in docs)
    para(doc, f"Cəmi: {len(docs)} sənəd, {total:,} simvol (~{total // 6500} səhifə). "
              f"Yüklənmiş {len(meta)} sənəddən {len(meta) - len(docs)}-i atılıb (mətni yalnız başlıqdan ibarət idi "
              "və ya PDF kodlaşdırması pozulmuşdu).", italic=True)
    doc.add_heading("Yığma və təmizləmə zamanı qarşılaşılan problemlər", 2)
    for t in [
        "e-qanun.az sənədlərin rəsmi HTML mətnini avtomatik yükləməyə icazə vermir (HTTP 403). Bloku keçməyə "
        "cəhd edilmədi; əvəzində eyni sənədlərin edu.gov.az və universitet saytlarındakı açıq PDF nüsxələri istifadə olundu.",
        "aztu.edu.az saytının robots.txt faylı süni intellekt botlarının saytı avtomatik oxumasını qadağan edir. Buna görə "
        "AzTU-nun öz daxili sənədləri avtomatik yüklənmədi. Onları data/raw/manual/ qovluğuna PDF/TXT kimi əl ilə "
        "əlavə etmək olar — src/extract.py onları avtomatik korpusa qatır.",
        "Bəzi PDF-lərdə sözlərin içində artıq boşluqlar var (“magistratu ra”, “tə sdiq”). Bu, açar söz axtarışına "
        "mənfi təsir edir; test dəstində sitatların yoxlanması boşluqlardan asılı olmayan müqayisə ilə aparılır.",
        "“Təhsil haqqında” Qanunun mətnində latın hərfləri əvəzinə eyni görünən kiril hərfləri var (“prоfessоr”). "
        "Təmizləmə mərhələsində bunlar latın hərflərinə çevrildi (src/extract.py, HOMOGLYPHS).",
        "Konsolidasiya edilmiş sənədlərin sonunda “dəyişikliklərin siyahısı” var və orada köhnə rəqəmlər (məs. təqaüdün "
        "əvvəlki məbləğləri) yer alır. Bu, real “səs-küy”dür: model köhnə rəqəmi götürüb səhv cavab verə bilər.",
    ]:
        bullet(doc, t)


def testset_section(doc):
    qs = [json.loads(l) for l in (ROOT / "eval" / "testset.jsonl").open(encoding="utf-8")]
    doc.add_heading("4. Test dəsti", 1)
    n_a = sum(q["answerable"] for q in qs)
    para(doc, f"Test dəsti əl ilə hazırlanıb: {len(qs)} sual — {n_a} cavabı sənədlərdə olan və {len(qs) - n_a} "
              "cavabı korpusda OLMAYAN sual (məs. “AzTU-da yataqxana neçəyədir?”). Cavabsız suallar uydurma cavab riskini "
              "ölçmək üçün vacibdir: düzgün sistem bu suallara “sənədlərdə tapılmadı” deməlidir.")
    para(doc, "Hər cavablı sual üçün: gözlənilən cavab, sənəd ID-si və sənəddən hərfi sitat (evidence) yazılıb. "
              "src/testset.py hər sitatı sənəd mətnində axtarır və mövqeyini qeyd edir — tapılmayan sitat olarsa "
              "skript xəta verir. Bu mövqe retrieval-ın düzgünlüyünü chunking üsulundan asılı olmadan yoxlamağa imkan verir.")
    types = pd.Series([q["type"] for q in qs]).value_counts().rename_axis("Sual tipi").reset_index(name="Say")
    by_doc = pd.Series([q["doc_id"] or "(cavabsız)" for q in qs]).value_counts().rename_axis("Sənəd").reset_index(name="Say")
    table(doc, types)
    doc.add_paragraph()
    table(doc, by_doc)
    para(doc, "Nümunələr:", bold=True)
    for q in [q for q in qs if q["answerable"]][::29][:5] + [q for q in qs if not q["answerable"]][:2]:
        bullet(doc, f"[{q['type']}] {q['question']} → {q['answer'] or '(cavab sənədlərdə yoxdur)'}")
    para(doc, "Tam siyahı: eval/testset.csv (Excel-də açılır).", italic=True)


def retrieval_section(doc):
    df = pd.read_csv(RES / "retrieval_results.csv")
    doc.add_heading("5. Nəticələr: chunking və embedding variantlarının müqayisəsi", 1)
    para(doc, "Metrikalar (144 cavablı sual üzrə): Hit@k — düzgün parça ilk k nəticə arasındadır; MRR@10 — "
              "düzgün parçanın ilk mövqeyinin tərsinin ortası. Parça “düzgün” sayılır, əgər etalon sitatın ən azı 50%-ni əhatə edirsə.")
    show = df[["chunking", "retriever", "chunks", "Hit@1", "Hit@3", "Hit@5", "MRR@10", "search_ms"]] \
        .sort_values("Hit@5", ascending=False).rename(columns={"search_ms": "axtarış (ms)", "chunks": "parça"})
    table(doc, show, fmt="{:.3f}")
    doc.add_picture(str(RES / "retrieval_heatmap.png"), width=Cm(16.5))

    best = df.sort_values(["Hit@5", "MRR@10"], ascending=False).iloc[0]
    worst = df.sort_values(["Hit@5", "MRR@10"]).iloc[0]
    by_chunk = df.groupby("chunking")[["Hit@5", "MRR@10"]].mean().sort_values("Hit@5", ascending=False)
    by_ret = df.groupby("retriever")[["Hit@5", "MRR@10"]].mean().sort_values("Hit@5", ascending=False)
    doc.add_heading("Təhlil", 2)
    bullet(doc, f"Ən yaxşı kombinasiya: {best.chunking} + {best.retriever} (Hit@5 = {best['Hit@5']:.3f}, "
                f"MRR@10 = {best['MRR@10']:.3f}). Ən zəif: {worst.chunking} + {worst.retriever} "
                f"(Hit@5 = {worst['Hit@5']:.3f}).")
    bullet(doc, "Chunking üsullarının orta göstəricisi (bütün retriever-lər üzrə): " +
           "; ".join(f"{k}: Hit@5={v['Hit@5']:.3f}, MRR={v['MRR@10']:.3f}" for k, v in by_chunk.iterrows()) + ".")
    bullet(doc, "Retriever-lərin orta göstəricisi (bütün chunking üsulları üzrə): " +
           "; ".join(f"{k}: Hit@5={v['Hit@5']:.3f}" for k, v in by_ret.iterrows()) + ".")
    lex = df[df.retriever.isin(["tfidf", "bm25"])]["Hit@5"].mean()
    dense = df[df.retriever.isin(["e5_small", "e5_base"])]["Hit@5"].mean()
    bullet(doc, f"Leksik üsulların (TF-IDF, BM25) orta Hit@5-i {lex:.3f}, e5 embedding modellərinin {dense:.3f}. "
                + ("Hüquqi mətnlərdə dəqiq terminlər (“akademik məzuniyyət”, “yay semestri”, rəqəmlər) çox olduğu üçün "
                   "açar söz axtarışı güclü qalır." if lex >= dense else
                   "Çoxdilli embedding modelləri sualın parafrazını (sənəddəki ifadədən fərqli sözlərlə soruşulanda) daha yaxşı tutur."))
    if by_ret.index[-1] == "minilm":
        bullet(doc, f"paraphrase-multilingual-MiniLM ən zəif nəticəni verdi (orta Hit@5 = {by_ret.loc['minilm', 'Hit@5']:.3f}). "
                    "Səbəblər: modelin maksimal giriş uzunluğu 128 tokendir (500–1000 simvolluq parçaların böyük hissəsi "
                    "kəsilir), Azərbaycan dili onun təlim məlumatlarında zəif təmsil olunub və model qısa cümlə oxşarlığı "
                    "üçün öyrədilib, sual→sənəd axtarışı üçün yox. e5 modelləri isə məhz axtarış üçün (query/passage) öyrədilib.")
    if "hybrid" in by_ret.index and by_ret.index[0] == "hybrid":
        bullet(doc, "Hibrid axtarış (BM25 + e5-base) bütün chunking üsullarında ən yaxşı nəticəni verdi: leksik üsul dəqiq "
                    "terminləri və rəqəmləri, dense model isə sinonim və parafrazları tutur — səhvləri bir-birini tamamlayır.")
    per_q = RES / "retrieval_per_question.csv"
    if per_q.exists():
        pq = pd.read_csv(per_q)
        qs = {q["id"]: q for q in map(json.loads, (ROOT / "eval" / "testset.jsonl").open(encoding="utf-8"))}
        sub = pq[(pq.chunking == best.chunking) & (pq.retriever == best.retriever)].copy()
        sub["type"] = sub.id.map(lambda i: qs[i]["type"])
        sub["hit5"] = sub["rank"].fillna(999) <= 5
        by_type = sub.groupby("type").hit5.agg(["mean", "count"]).sort_values("mean")
        bullet(doc, f"Ən yaxşı konfiqurasiyada sual tipinə görə Hit@5: " +
               "; ".join(f"{t}: {r['mean']:.2f} (n={int(r['count'])})" for t, r in by_type.iterrows()) + ".")
        missed = sub[~sub.hit5].id.tolist()
        if missed:
            para(doc, "Ən yaxşı konfiqurasiyanın ilk 5-də düzgün parçanı tapa bilmədiyi suallardan nümunələr:", bold=True)
            for i in missed[:6]:
                bullet(doc, f"{i}: {qs[i]['question']}  (sənəd: {qs[i]['doc_id']})")


def extractive_section(doc):
    doc.add_heading("6. Nəticələr: cavab cümləsinin seçilməsi (öz classifier-imiz, LLM-siz)", 1)
    para(doc, "Metodika: retriever (structural + hybrid) ilk 5 parçanı tapır, parçalar cümlə/bəndlərə bölünür və "
              "hər (sual, cümlə) cütü üçün sadə əlamətlər hesablanır: e5 məna oxşarlığı, BM25 balı, sual sözlərinin "
              "cümlədə olma payı, söz cütlərinin üst-üstə düşməsi, rəqəm uyğunluğu, parçanın retrieval yeri, "
              "cümlə uzunluğu. Supervised binary classifier (Logistic Regression, Random Forest) hər cümləyə "
              "“cavabdır” ehtimalı verir. Ən yüksək ehtimal threshold-dan aşağıdırsa, sistem “Təqdim olunan "
              "sənədlərdə bu suala cavab tapılmadı” deyir.")
    para(doc, "Etiketlər test dəstindən avtomatik alınır: sənəddəki sitatla (evidence) üst-üstə düşən cümlə = 1, "
              "qalanları = 0; cavabsız sualların bütün namizədləri = 0. Ədalətli yoxlama üçün suallar sənədlərə görə "
              "5 hissəyə bölünür (GroupKFold): model test sualının sənədini öyrətmədə görmür; threshold da yalnız "
              "öyrətmə hissəsində seçilir. Müqayisə üçün öyrətməsiz iki baza xətti: ən yüksək e5 oxşarlığı "
              "(baseline_cos) və ən çox ortaq söz (baseline_overlap).")
    for t in ["Düzgün cavab — cavablı suallarda seçilmiş cümlə sitatla üst-üstə düşür.",
              "Top-3 — düzgün cümlə ən yüksək ehtimallı 3 cümlə arasındadır (threshold-suz).",
              "Yersiz imtina — cavabı olan suala “tapılmadı” deyilib.",
              "Düzgün sənəd — cavab verilmiş hallarda cümlə düzgün sənəddəndir (mənbəyə istinad keyfiyyəti).",
              "Token F1 — seçilmiş cümlə ilə gözlənilən cavabın söz üst-üstə düşməsi.",
              "Cavabsızda imtina — cavabı korpusda olmayan suallara düzgün olaraq “tapılmadı” deyilib.",
              "Ümumi doğruluq — 170 sualın neçəsində sistem düzgün davranıb (düzgün cümlə və ya düzgün imtina).",
              "Hallucination — cavab həmişə sənəddən hərfi götürüldüyü üçün uydurulmuş mətn yaranmır; yeganə risk "
              "cavabsız suala uyğun olmayan cümlə qaytarmaqdır və bu “cavabsızda imtina” ilə ölçülür."]:
        bullet(doc, t)
    path = RES / "extractive_results.csv"
    if not path.exists():
        para(doc, "⚠ Bu bölmənin nəticələri hələ hesablanmayıb: “python src/eval_extractive.py”, sonra "
                  "“python src/make_report.py” əmrlərini işə salın.", bold=True, color=(0xC0, 0x39, 0x2B))
        return
    df = pd.read_csv(path)
    table(doc, df.set_index("metod").T.reset_index().rename(columns={"index": "metrika"}), fmt="{:.3f}")
    if (RES / "extractive_bars.png").exists():
        doc.add_picture(str(RES / "extractive_bars.png"), width=Cm(16))
    meta = pd.read_csv(RES / "extractive_meta.csv").iloc[0]
    trained = df[df.metod.isin(["logreg", "random_forest"])].sort_values("ümumi doğruluq (%)", ascending=False)
    best, base = trained.iloc[0], df[df.metod == "baseline_cos"].iloc[0]
    doc.add_heading("Təhlil", 2)
    bullet(doc, f"Öyrətmə datası: {int(meta['cütlər'])} (sual, cümlə) cütü, onlardan {int(meta['müsbət'])}-i müsbət. "
                f"Retrieval tavanı: cavablı sualların {meta['namizədlərdə düzgün cümlə var (%)']:.1f}%-də düzgün cümlə "
                "namizədlər arasındadır — classifier bundan yuxarı nəticə verə bilməz.")
    bullet(doc, f"Ən yaxşı model: {best.metod} — düzgün cavab {best['düzgün cavab (%)']:.1f}%, cavabsız suallarda imtina "
                f"{best['cavabsızda imtina (%)']:.1f}%, ümumi doğruluq {best['ümumi doğruluq (%)']:.1f}% "
                f"(öyrətməsiz baza xətti baseline_cos: {base['ümumi doğruluq (%)']:.1f}%).")
    fi_path = RES / "feature_importance.csv"
    if fi_path.exists():
        fi = pd.read_csv(fi_path)
        para(doc, "Əlamətlərin vacibliyi (bütün data üzərində öyrədilmiş modellər):", bold=True)
        table(doc, fi, fmt="{:.3f}")
    det_path = RES / "extractive_details.csv"
    if det_path.exists():
        det = pd.read_csv(det_path)
        sub = det[(det.method == best.metod) & (det.outcome.isin(["səhv cümlə", "cavab verdi (cavabsız sual)"]))].head(5)
        if len(sub):
            para(doc, f"Səhv nümunələri ({best.metod}):", bold=True)
            for _, r in sub.iterrows():
                bullet(doc, f"{r.question}\nSeçilən: {str(r.answer)[:250]}\nGözlənilən: "
                            f"{r.gold if isinstance(r.gold, str) and r.gold else '(sənədlərdə yoxdur)'}")


def main():
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(11)
    for s in doc.sections:
        s.left_margin = s.right_margin = Cm(2)
    h = doc.add_heading("Universitet sənədləri üzrə sual-cavab köməkçisi (RAG)", 0)
    h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = para(doc, f"Layihə hesabatı · {date.today():%d.%m.%Y}", italic=True)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("1. Məqsəd", 1)
    para(doc, "AzTU tələbələrinin universitet həyatı ilə bağlı suallarına (kreditlər, köçürülmə, akademik məzuniyyət, "
              "təqaüd, təcrübə və s.) rəsmi normativ sənədlərə əsaslanaraq, mənbəyə istinadla cavab verən sistem "
              "qurmaq. Tapşırığın tələbləri: sənədlərin yığılması, chunking, embedding ilə axtarış, LLM istifadə etmədən "
              "cavabın tapılması (öz classifier modelimiz), 100–200 suallıq əl ilə hazırlanmış test dəsti, chunking/embedding variantlarının müqayisəsi, "
              "cavabların doğruluğu, mənbəyə istinad keyfiyyəti və uydurma cavab riskinin ölçülməsi.")
    corpus_section(doc)

    doc.add_heading("3. Sistemin arxitekturası", 1)
    para(doc, "Sənədlər → mətnin çıxarılması və təmizlənməsi → chunking → indeksləmə (leksik və ya embedding) → "
              "sual üçün ən uyğun 5 parça → parçaların cümlə/bəndlərə bölünməsi → classifier hər cümləyə “cavabdır” ehtimalı verir → "
              "ən yaxşı cümlə + mənbə, və ya ehtimal aşağıdırsa “tapılmadı”. LLM istifadə olunmur.")
    para(doc, "Chunking strategiyaları:", bold=True)
    for k, v in CHUNK_DESC.items():
        bullet(doc, f"{k} — {v}")
    para(doc, "Axtarış (retrieval) üsulları:", bold=True)
    for k, v in RET_DESC.items():
        bullet(doc, f"{k} — {v}")
    para(doc, "Bütün modellər CPU-da lokal işləyir; embedding-lər keşlənir (data/cache). Cavab classifier-i scikit-learn "
              "ilə öyrədilir və data/models/answer_clf.joblib-də saxlanılır.")

    testset_section(doc)
    retrieval_section(doc)
    extractive_section(doc)

    doc.add_heading("7. Nəticə və məhdudiyyətlər", 1)
    for t in [
        "Korpus Nazirlik və Nazirlər Kabinetinin ümumi qaydalarından ibarətdir; AzTU-nun daxili əsasnamələri "
        "(robots.txt məhdudiyyəti səbəbindən) əl ilə əlavə edilməlidir.",
        "Test dəsti bir nəfər tərəfindən hazırlanıb; suallar sənədlərin dilinə yaxındır. Real tələbə sualları daha "
        "danışıq dilində olacaq — bu, dense embedding-lərin üstünlüyünü artıra bilər.",
        "Classifier kiçik data (170 sual) üzərində öyrədilib; yeni sənədlər üçün yeni etiketli suallar əlavə etmək "
        "keyfiyyəti artırar. Cavab sənəddən hərfi cümlə olduğu üçün bəzən lazım olandan uzun və ya PDF qüsurlu ola bilər.",
        "Konsolidasiya olunmuş sənədlərdəki köhnə redaksiyalar səhv cavab riskini artırır; gələcəkdə bu hissələri "
        "metadata ilə işarələmək və ya axtarışdan çıxarmaq olar.",
    ]:
        bullet(doc, t)

    doc.add_heading("8. Layihəni necə işə salmaq", 1)
    for t in ["python3 -m venv .venv && .venv/bin/pip install -r requirements.txt",
              "bash run_all.sh  (və ya addım-addım: src/collect.py → extract.py → testset.py → eval_retrieval.py → eval_extractive.py → make_report.py)",
              "İnteraktiv sual-cavab: .venv/bin/python src/rag.py"]:
        bullet(doc, t)
    OUT.parent.mkdir(exist_ok=True)
    doc.save(OUT)
    print(f"Hesabat yaradıldı: {OUT}")


if __name__ == "__main__":
    main()
