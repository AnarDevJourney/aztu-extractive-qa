#!/usr/bin/env bash
# Bütün pipeline-ı ardıcıl işə salır (LLM istifadə olunmur). İstifadə: bash run_all.sh
set -e
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
[ -x "$PY" ] || PY=python3

$PY src/collect.py          # 1. sənədlərin yüklənməsi (data/raw artıq varsa, bu addımı keçmək olar)
$PY src/extract.py          # 2. mətnin çıxarılması və təmizlənməsi
$PY src/testset.py          # 3. test dəstinin yoxlanması
$PY src/eval_retrieval.py   # 4. chunking × retrieval müqayisəsi
$PY src/eval_extractive.py  # 5. cavab cümləsi classifier-i: öyrətmə + qiymətləndirmə + yekun model
$PY src/make_report.py      # 6. hesabatın yaradılması (report/Hesabat.docx)
