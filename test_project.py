import unittest
import numpy as np
import pandas as pd
import json
from pathlib import Path
from app import predict, pipeline
from demo import sample,fields
from train import read_books, scores
from features import prepare

class Checks(unittest.TestCase):
    def setUp(self):
        self.row=dict(zip([k for k,_ in fields],sample))
    def test_example(self):
        self.assertEqual(predict(self.row),3.94)
    def test_unknown(self):
        self.assertTrue(1<=predict(dict(self.row,authors='Unknown Contributor XYZ',num_pages=0))<=5)
    def test_invalid(self):
        for bad in [dict(year=1899),dict(num_pages=-1),dict(title=' '),dict(year='xx')]:
            with self.assertRaises(ValueError):
                predict(dict(self.row,**bad))
    def test_holdout(self):
        data=read_books().set_index('bookID')
        records=pd.read_csv('test_predictions.csv',dtype={'bookID':str}).set_index('bookID')
        self.assertEqual((len(data),len(records)),(11101,2210))
        groups=prepare(data).title.str.replace(r'[\W_]+','',regex=True)
        self.assertFalse(set(groups.loc[records.index]) & set(groups.drop(records.index)))
        x=data.loc[records.index]
        predictions=pipeline.predict(x[['title','authors','publisher','language_code','year','num_pages']]).clip(1,5)
        np.testing.assert_allclose(predictions,records.prediction)
        np.testing.assert_allclose(scores(x.average_rating,predictions),json.loads(Path('metrics.json').read_text())['test'])
if __name__=='__main__':
    unittest.main()
