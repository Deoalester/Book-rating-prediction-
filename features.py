"""One transformation for both model fitting and web requests."""
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline

def prepare(frame):
    d = frame.copy()
    for col in ['title', 'authors', 'publisher', 'language_code']:
        d[col] = d[col].str.lower().str.strip().str.replace(r'\s+', ' ', regex=True)
    d['lead'] = d.authors.str.split('/').str[0].str.strip()
    d['contributors'] = d.authors.str.count('/') + 1
    d['language_code'] = d.language_code.replace({'en-us':'eng','en-gb':'eng','en-ca':'eng'})
    d['series'] = d.title.str.extract(r'\(([^()#]+?)\s*#')[0].str.strip().fillna('no series')
    d['numbered'] = d.title.str.contains('#').astype(int)
    d['length'] = d.title.str.split().str.len()
    d['year'] = d.year.clip(1900, 2030)
    d['missing_pages'] = (d.num_pages == 0).astype(int)
    d['pages'] = np.log1p(d.num_pages)
    return d

def model(regressor, mode='full'):
    parts = [('numeric',StandardScaler(),['year','pages','missing_pages','contributors','length','numbered']),
             ('language',OneHotEncoder(handle_unknown='ignore'),['language_code'])]
    if mode != 'basic':
        parts.append(('credits',OneHotEncoder(handle_unknown='ignore'),['lead','publisher','series']))
    if mode == 'full':
        parts.append(('words',TfidfVectorizer(min_df=2,ngram_range=(1,2),sublinear_tf=True),'title'))
    return make_pipeline(FunctionTransformer(prepare), ColumnTransformer(parts, sparse_threshold=1.0), regressor)
