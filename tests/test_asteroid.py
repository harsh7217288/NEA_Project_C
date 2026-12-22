import json
import unittest
import numpy as np
import pandas as pd
from src.asteroid import features, predict, ROOT
from src.example import example


class PipelineTests(unittest.TestCase):
    def test_physics(self):
        row=features(pd.DataFrame([example])).iloc[0]
        self.assertAlmostEqual(row.km_s,example['relative_velocity']/3600)
        self.assertAlmostEqual(row.volume,np.pi*row.mean_km**3/6)
        self.assertAlmostEqual(row.energy_proxy,row.volume*row.km_s**2/2)
        self.assertAlmostEqual(np.exp(row.log_distance),example['miss_distance'])

    def test_invalid(self):
        for key,value in [('relative_velocity',0),('miss_distance',-1),
                          ('absolute_magnitude',np.nan),('est_diameter_min',1)]:
            with self.assertRaises(ValueError):
                features(pd.DataFrame([{**example,key:value}]))

    def test_groups(self):
        split=pd.read_csv(ROOT/'data/processed/groups.csv')
        self.assertEqual(split.groupby('id').split.nunique().max(),1)

    def test_reload(self):
        meta=json.loads((ROOT/'reports/ml/metadata.json').read_text())
        scores=pd.read_csv(ROOT/'data/processed/scores.csv',index_col=0)[meta['selected']]
        data=pd.read_csv(ROOT/'data/raw/neo_data.csv')
        for i in [scores.idxmin(),scores.idxmax()]:
            output=predict(data.loc[i].to_dict())
            self.assertAlmostEqual(output['score'],scores[i],places=6)
            self.assertEqual(output['hazardous'],scores[i]>=meta['threshold'])
