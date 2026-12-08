"""Audit title and summary languages in the 12-cluster training candidate CSV."""
import json
from collections import Counter
from pathlib import Path

import pandas as pd
from langdetect import DetectorFactory, LangDetectException, detect_langs


DetectorFactory.seed = 42
ROOT = Path(__file__).resolve().parents[3] / 'Cluster_Data/labeling_runs/runs/a6470c0d2d800ccd9e9c'
SOURCE = ROOT / 'cluster_data_pseudolabelled_without_cluster_6.csv'
OUTPUT = ROOT / 'language_audit_12_clusters.csv'
SUMMARY = ROOT / 'language_audit_12_clusters_summary.json'


def language(text, min_letters):
    text = str(text).strip()
    letters = sum(c.isalpha() for c in text)
    if letters < min_letters:
        return '', 0.0
    try:
        candidates = detect_langs(text[:700])
        return candidates[0].lang, round(candidates[0].prob, 4)
    except LangDetectException:
        return '', 0.0


def main():
    fields = ['article_id', 'cluster_id', 'cluster_label', 'title_clean', 'summary_clean']
    totals = Counter()
    title_languages = Counter()
    summary_languages = Counter()
    with OUTPUT.open('w', encoding='utf-8', newline='') as handle:
        for part, chunk in enumerate(pd.read_csv(SOURCE, usecols=fields, dtype=str,
                                                  keep_default_na=False, chunksize=2000)):
            rows = []
            for row in chunk.itertuples(index=False):
                title_lang, title_prob = language(row.title_clean, 30)
                summary_lang, summary_prob = language(row.summary_clean, 60)
                title_non_en = bool(title_lang and title_lang != 'en' and title_prob >= .90)
                summary_non_en = bool(summary_lang and summary_lang != 'en' and summary_prob >= .90)
                title_languages[title_lang or 'unknown'] += 1
                summary_languages[summary_lang or 'unknown'] += 1
                totals['articles'] += 1
                totals['high_confidence_non_english_either'] += title_non_en or summary_non_en
                totals['high_confidence_non_english_title'] += title_non_en
                totals['high_confidence_non_english_summary'] += summary_non_en
                totals['high_confidence_non_english_both'] += title_non_en and summary_non_en
                totals['unclassified_title'] += not title_lang
                totals['unclassified_summary'] += not summary_lang
                rows.append({'article_id': row.article_id, 'cluster_id': row.cluster_id,
                             'cluster_label': row.cluster_label, 'title_language': title_lang,
                             'title_probability': title_prob, 'summary_language': summary_lang,
                             'summary_probability': summary_prob,
                             'non_english_title_high_confidence': title_non_en,
                             'non_english_summary_high_confidence': summary_non_en,
                             'non_english_either_high_confidence': title_non_en or summary_non_en})
            pd.DataFrame(rows).to_csv(handle, index=False, header=(part == 0))
            if part % 5 == 0:
                print(f'Processed {totals["articles"]:,} rows', flush=True)
    report = {'source': str(SOURCE), 'method': 'langdetect 1.0.9; title >=30 letters, summary >=60 letters; non-English if detected language != en with probability >=0.90',
              'counts': dict(totals), 'title_languages_top20': title_languages.most_common(20),
              'summary_languages_top20': summary_languages.most_common(20),
              'note': 'Automated estimates, not verified language ground truth. Article may have English title and non-English summary or vice versa.'}
    SUMMARY.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
