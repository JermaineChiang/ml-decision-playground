import unittest
from ml_core import evaluate,DATASETS,MODEL_NAMES
class TestPlayground(unittest.TestCase):
    def test_all_datasets(self):
        for ds in DATASETS:
            x=evaluate(ds,'knn');self.assertTrue(0<=x['accuracy']<=1)
            self.assertEqual(len(x['plot_points']),x['test_count'])
    def test_all_models(self):
        for model in MODEL_NAMES:
            x=evaluate('iris',model);self.assertEqual(len(x['matrix']),3)
    def test_invalid(self):
        with self.assertRaises(ValueError):evaluate('not-a-dataset','knn')
if __name__=='__main__':unittest.main()
