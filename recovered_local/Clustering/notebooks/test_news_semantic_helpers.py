import unittest
import numpy as np
import pandas as pd
from news_semantic_helpers import clean_text,prepare_articles,distance_outliers,select_training_articles


class SemanticPipelineTests(unittest.TestCase):
    def test_clean_preserves_meaning_and_removes_markup(self):
        self.assertEqual(clean_text('<b>Not</b> down 25% &amp; rising\u200b https://example.org'), 'Not down 25% & rising')

    def test_bad_rows_do_not_hide_later_valid_duplicate(self):
        summary = 'Scientists report a new discovery with important evidence from their laboratory experiments today.'
        df = pd.DataFrame({'source_row':[0,1,2,3], 'title':['A valid science discovery today']*4,
                           'summary':[summary]*3+['none'], 'summary_quality_status':['failed','passed','passed','passed']})
        kept,rejected = prepare_articles(df,{})
        self.assertEqual(kept.source_row.tolist(),[1])
        self.assertEqual(set(rejected.source_row),{0,2,3})

    def test_no_forced_outlier_quota_and_extreme_detection(self):
        X = np.ones((100,2),dtype=np.float32)
        labels = np.zeros(100,dtype=int)
        self.assertFalse(distance_outliers(X,labels,np.zeros((1,2)))[2].any())
        X[-1] = 100
        mask = distance_outliers(X,labels,np.zeros((1,2)))[2]
        self.assertEqual(np.flatnonzero(mask).tolist(),[99])

    def fixture(self):
        return pd.DataFrame({'source_row':range(20),'feature_row':range(20),
         'title':[f'Title {i}' for i in range(20)],'title_clean':[f'Title {i}' for i in range(20)],
         'summary':['Useful summary text with enough words to represent a real news article.']*20,
         'summary_clean':['Useful summary text with enough words to represent a real news article.']*20,
         'cluster_id':[0]*10+[1]*9+[-1],'raw_cluster_id':[0]*10+[1]*10,
         'review_outlier':[False]*19+[True],'centroid_distance':np.arange(20)/20})

    def test_exact_selection_preserves_clusters_and_excludes_outliers(self):
        df = self.fixture()
        selected,rejected,report = select_training_articles(df,15)
        self.assertEqual(len(selected),15)
        self.assertEqual(len(selected)+len(rejected),len(df))
        self.assertFalse(selected.review_outlier.any())
        self.assertEqual(selected.cluster_id.nunique(),2)
        self.assertEqual(selected.training_row.tolist(),list(range(15)))

    def test_insufficient_quality_rows_fail_instead_of_padding(self):
        with self.assertRaisesRegex(ValueError,'fewer than target'):
            select_training_articles(self.fixture(),20)


if __name__=='__main__': unittest.main(verbosity=2)
