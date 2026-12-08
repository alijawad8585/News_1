"""Copy original 13-cluster labeled CSV, excluding high-confidence non-English flags."""
import csv
import json
import os
from collections import Counter
from pathlib import Path

from count_non_english import language


ROOT = Path(__file__).resolve().parents[3] / 'Cluster_Data/labeling_runs/runs/a6470c0d2d800ccd9e9c'
SOURCE = ROOT / 'cluster_data_pseudolabelled.csv'
AUDIT_12 = ROOT / 'language_audit_12_clusters.csv'
OUTPUT = ROOT / 'cluster_data_pseudolabelled_english_only_13_clusters.csv'
EXCLUDED = ROOT / 'excluded_non_english_13_clusters.csv'
REPORT = ROOT / 'english_only_13_clusters_report.json'


def main():
    if OUTPUT.exists() or EXCLUDED.exists():
        raise FileExistsError('Output already exists; will not overwrite it')
    with AUDIT_12.open(encoding='utf-8', newline='') as f:
        prior = {row['article_id']: row for row in csv.DictReader(f)}
    assert len(prior) == 60817
    prior_flags = sum(row['non_english_either_high_confidence'] == 'True' for row in prior.values())
    assert prior_flags == 1612

    output_tmp = OUTPUT.with_suffix('.csv.tmp')
    excluded_tmp = EXCLUDED.with_suffix('.csv.tmp')
    counts = Counter()
    excluded_ids = set()
    output_ids = set()
    try:
        with SOURCE.open(encoding='utf-8', newline='') as source, \
             output_tmp.open('w', encoding='utf-8', newline='') as clean, \
             excluded_tmp.open('w', encoding='utf-8', newline='') as audit_file:
            reader = csv.DictReader(source)
            writer = csv.DictWriter(clean, fieldnames=reader.fieldnames)
            writer.writeheader()
            audit_fields = ['article_id', 'cluster_id', 'cluster_label', 'title_language',
                            'title_probability', 'summary_language', 'summary_probability',
                            'title_clean', 'summary_clean']
            audit_writer = csv.DictWriter(audit_file, fieldnames=audit_fields)
            audit_writer.writeheader()
            for row in reader:
                article_id = row['article_id']
                counts['source_rows'] += 1
                if row['cluster_id'] == '6':
                    tl, tp = language(row['title_clean'], 30)
                    sl, sp = language(row['summary_clean'], 60)
                    flagged = (tl not in ('', 'en') and tp >= .90) or \
                              (sl not in ('', 'en') and sp >= .90)
                    counts['cluster_6_rows'] += 1
                    counts['cluster_6_flagged'] += flagged
                    info = {'title_language': tl, 'title_probability': tp,
                            'summary_language': sl, 'summary_probability': sp}
                else:
                    info = prior[article_id]
                    flagged = info['non_english_either_high_confidence'] == 'True'
                    counts['prior_12_rows'] += 1
                if flagged:
                    excluded_ids.add(article_id)
                    counts['excluded_rows'] += 1
                    audit_writer.writerow({**{k: row[k] for k in ['article_id','cluster_id','cluster_label','title_clean','summary_clean']},
                                           **{k: info[k] for k in ['title_language','title_probability','summary_language','summary_probability']}})
                else:
                    output_ids.add(article_id)
                    counts['retained_rows'] += 1
                    writer.writerow(row)
                if counts['source_rows'] % 10000 == 0:
                    print(f"Processed {counts['source_rows']:,}", flush=True)
        assert counts['source_rows'] == 64359
        assert counts['prior_12_rows'] == 60817 and counts['cluster_6_rows'] == 3542
        assert counts['cluster_6_flagged'] == 35
        assert counts['excluded_rows'] == 1647 and counts['retained_rows'] == 62712
        assert len(output_ids) == counts['retained_rows'] and len(excluded_ids) == counts['excluded_rows']
        assert output_ids.isdisjoint(excluded_ids)
        os.replace(output_tmp, OUTPUT)
        os.replace(excluded_tmp, EXCLUDED)
    except BaseException:
        output_tmp.unlink(missing_ok=True)
        excluded_tmp.unlink(missing_ok=True)
        raise

    # Verify every retained row against the original, including all original columns and order.
    with SOURCE.open(encoding='utf-8', newline='') as original, OUTPUT.open(encoding='utf-8', newline='') as clean:
        source_reader = csv.DictReader(original)
        result_reader = csv.DictReader(clean)
        assert source_reader.fieldnames == result_reader.fieldnames
        verified = 0
        clusters = set()
        for row in source_reader:
            if row['article_id'] in excluded_ids:
                continue
            actual = next(result_reader)
            assert row == actual, f"Changed retained row: {row['article_id']}"
            clusters.add(actual['cluster_id'])
            verified += 1
        assert next(result_reader, None) is None
        assert verified == 62712 and len(clusters) == 13

    report = {'source': str(SOURCE), 'output': str(OUTPUT), 'source_rows': 64359,
              'excluded_non_english_flags': 1647, 'retained_rows': 62712,
              'remaining_clusters': 13, 'all_retained_rows_verified_identical': True,
              'rule': 'Exclude if title has >=30 letters and langdetect non-en probability >=0.90, or summary has >=60 letters and non-en probability >=0.90.',
              'caution': 'Automated language detection can flag some English text incorrectly; excluded rows are preserved separately for review.'}
    REPORT.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
