# Universitet sənədləri üzrə sual-cavab köməkçisi (LLM-siz)

AzTU tələbələrinin suallarına (kreditlər, köçürülmə, bərpa, akademik məzuniyyət, təqaüd, təcrübə,
xarici diplomun tanınması və s.) Elm və Təhsil Nazirliyi və Nazirlər Kabinetinin rəsmi sənədlərinə
əsaslanaraq **mənbəyə istinadla** cavab verən sistem. **LLM istifadə olunmur:** cavab sənəddən hərfi
cümlə kimi götürülür, cümləni isə öz öyrətdiyimiz classifier seçir.

```
sual → hybrid retrieval (BM25 + e5, top-5 parça) → parçalar cümlə/bəndlərə bölünür
     → classifier hər cümləyə "cavabdır" ehtimalı verir (Logistic Regression / Random Forest)
     → ən yüksək ehtimal ≥ threshold ? həmin cümlə + mənbə : "tapılmadı"
```

Ətraflı nəticələr və təhlil: **`report/Hesabat.docx`**

## Qovluq quruluşu

```
data/sources.json            korpusa daxil edilən mənbələrin siyahısı
data/raw/                    yüklənmiş PDF/HTML fayllar + meta.json
data/raw/manual/             (istəyə bağlı) AzTU-nun öz sənədlərini bura PDF/TXT kimi atın
data/processed/docs.jsonl    təmizlənmiş mətnlər
eval/questions/*.jsonl       əl ilə yazılmış suallar (sənədlərə görə)
eval/testset.jsonl / .csv    yoxlanmış test dəsti (170 sual: 144 cavablı + 26 cavabsız)
src/collect.py               1. sənədlərin yüklənməsi
src/extract.py               2. mətnin çıxarılması və təmizlənməsi
src/chunking.py              4 chunking strategiyası
src/retrievers.py            TF-IDF, BM25, 3 embedding modeli, hibrid (RRF)
src/answer_classifier.py     cavab cümləsi classifier-i: namizədlər, əlamətlər, öyrətmə, threshold
src/rag.py                   sual-cavab pipeline + interaktiv rejim
src/web.py                   veb interfeys (Flask API) — frontend: web/index.html, style.css, app.js
src/testset.py               test dəstinin yığılması, sitatların sənəddə yoxlanması
src/eval_retrieval.py        chunking × retrieval müqayisəsi (LLM-siz)
src/eval_extractive.py       classifier-in qiymətləndirilməsi (sənədə görə 5-fold CV) + yekun model
data/models/answer_clf.joblib  öyrədilmiş yekun model
src/make_report.py           report/Hesabat.docx-in avtomatik yaradılması
results/                     bütün nəticə cədvəlləri və qrafiklər
```

## Quraşdırma

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

API açarı lazım deyil, bütün modellər CPU-da lokal işləyir.

## İşə salma

```bash
bash run_all.sh                          # hamısı ardıcıl
# və ya addım-addım:
.venv/bin/python src/eval_retrieval.py   # chunking/embedding müqayisəsi (~10-15 dəq. CPU-da)
.venv/bin/python src/eval_extractive.py  # classifier: öyrətmə + qiymətləndirmə + yekun model
.venv/bin/python src/make_report.py      # hesabatı yenilə
.venv/bin/python src/rag.py              # interaktiv: sual yaz, mənbəli cavab al
```

## Veb interfeys

```bash
.venv/bin/python src/web.py              # http://127.0.0.1:5000  (port: --port 8080)
```

Sual yazılır, cavab cümləsi mənbə linki, ehtimal (threshold ilə müqayisədə) və sənəddəki konteksti ilə
göstərilir. Digər ehtimal olunan cümlələr, nümunə suallar, son suallar və sənəd siyahısı da var.
Birbaşa link: `http://127.0.0.1:5000/?q=Yay semestrinin müddəti nə qədərdir?`

## Classifier necə öyrədilir və yoxlanılır

* **Data:** hər (sual, namizəd cümlə) cütü bir nümunədir. Sənəddəki sitatla (evidence) üst-üstə düşən
  cümlə = 1, qalanları = 0. Cavabsız sualların (26) bütün namizədləri = 0.
* **Əlamətlər:** e5 oxşarlığı, BM25, sual sözlərinin cümlədə olma payı, söz cütləri, rəqəm uyğunluğu,
  parçanın retrieval yeri, uzunluq, başlığa bənzərlik, sənəddəki mövqe.
* **Yoxlama:** suallar sənədlərə görə 5 hissəyə bölünür (GroupKFold). Model test sualının sənədini
  öyrətmədə görmür. "Tapılmadı" threshold-u da yalnız öyrətmə hissəsində seçilir.
* **Müqayisə:** öyrətməsiz baza xətləri (ən yüksək e5 oxşarlığı, ən çox ortaq söz) və öz modellərimiz.
* **Diakritiksiz yazılış:** "tecrubenin neticesini kim qiymetlendirir" kimi suallar sənədlərin lüğəti əsasında
  "təcrübənin nəticəsini kim qiymətləndirir?" formasına bərpa olunur (şəkilçilər ahəng qanununa görə).
  Test dəstinin diakritiksiz, kiçik hərfli versiyasında doğruluq bunsuz 32%, bununla 78% olur (normal yazılışda 81%).
* **Hallucination:** cavab sənəddən hərfi götürülür, uydurulmuş mətn yaranmır. Cavabsız suala cavab
  verilməsi ayrıca ölçülür ("cavabsızda imtina").

## Qeydlər

* e-qanun.az HTML mətnlərin avtomatik yüklənməsini bloklayır (403) — eyni sənədlərin edu.gov.az və universitet
  saytlarındakı açıq PDF nüsxələri istifadə olunub.
* aztu.edu.az robots.txt-də AI botlarını qadağan edir — AzTU-nun öz sənədləri avtomatik yüklənməyib;
  `data/raw/manual/` qovluğuna əl ilə əlavə edib `src/extract.py`-ni yenidən işə salmaq kifayətdir
  (yeni sənədlər üzrə sualları `eval/questions/` qovluğuna əlavə edin).
