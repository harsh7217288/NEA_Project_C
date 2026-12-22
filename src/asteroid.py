"""Raw input contract shared by training and inference."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ROOT = Path(__file__).resolve().parents[1]
RAW = ['est_diameter_min','est_diameter_max','relative_velocity','miss_distance','absolute_magnitude']


def features(frame):
    x = frame[RAW].copy()
    if not all(t.kind in 'iuf' for t in x.dtypes):
        raise ValueError('Expected numeric measurements')
    x = x.astype(float)
    lo, hi, speed, distance, h = (x[k] for k in RAW)
    if not np.isfinite(x).all().all() or (x.iloc[:,:4] <= 0).any().any() or (lo > hi).any():
        raise ValueError('Check finite measurements, positive sizes, speed and distance, ordered bounds')
    d = (lo + hi)/2
    v = speed/3600
    volume = np.pi*d**3/6
    result = x.assign(mean_km=d, span_km=hi-lo, ratio=hi/lo, km_s=v,
                      au=distance/149597870.7, log_size=np.log(d),
                      log_distance=np.log(distance), log_speed=np.log(v),
                      volume=volume, energy_proxy=volume*v**2/2,
                      size_distance=d/distance, speed_distance=v/distance)
    if not np.isfinite(result).all().all():
        raise ValueError('Derived value outside numeric range')
    return result


class SelectFeatures(TransformerMixin, BaseEstimator):
    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return features(X)[self.columns]


def predict(record, path=ROOT/'models/asteroid.joblib'):
    bundle = joblib.load(path)
    score = float(bundle['pipeline'].predict_proba(pd.DataFrame([record]))[0,1])
    return dict(score=score, hazardous=score >= bundle['threshold'])
