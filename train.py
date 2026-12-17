"""Run from this directory with python train.py."""
import csv, json, joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.svm import LinearSVR
from sklearn.base import clone
from features import model, prepare

def read_books():
    rows, repairs = [], []
    with open('books.csv',encoding='utf-8-sig',newline='') as stream:
        reader = csv.reader(stream)
        header = [s.strip() for s in next(reader)]
        for row in reader:
            if len(row)==13 and row[0] in {'12224','16914','22128','34889'}:
                repairs.append(row[0])
                row[2:4] = [','.join(row[2:4])]
            if len(row)!=12:
                raise ValueError(f'Unexpected record at line {reader.line_num}')
            rows.append(row)
    d = pd.DataFrame(rows,columns=header)
    for col in ['average_rating','num_pages','ratings_count','text_reviews_count']:
        d[col] = pd.to_numeric(d[col],errors='raise')
    dates = pd.to_datetime(d.publication_date,format='%m/%d/%Y',errors='coerce')
    d['year'] = d.publication_date.str.split('/').str[-1].astype(int)
    print('Records, fields:',len(rows),len(header),'Repairs:',repairs)
    print('Invalid dates:',d.loc[dates.isna(),'publication_date'].tolist())
    print('Blank cells:',d.eq('').sum().sum(),'Repeated IDs:',d.bookID.duplicated().sum())
    print('Zero counts by zero rating:',pd.crosstab(d.ratings_count.eq(0),d.average_rating.eq(0)))
    print('Zero pages:',d.num_pages.eq(0).sum())
    assert d.bookID.is_unique and d.average_rating.between(0,5).all()
    return d[d.average_rating.gt(0)].reset_index(drop=True)

def explore(d):
    print(d.describe().round(3).to_string())
    print(prepare(d).groupby('numbered').average_rating.agg(['size','mean']))
    print(d.language_code.value_counts().head())
    fig,axes = plt.subplots(1,2,figsize=(10,3.3),layout='constrained')
    for ax,values,label in zip(axes,[d.average_rating,np.log10(1+d.ratings_count)],
                               ['Average rating (stars)','Ratings received (log10 of count + 1)']):
        ax.hist(values,bins=32,color='#146a64',edgecolor='white')
        ax.set(xlabel=label,ylabel='Training records')
        ax.spines[['right','top']].set_visible(False)
    fig.savefig('distributions.png',dpi=180)
    plt.close(fig)

def scores(y,p):
    return [float(mean_absolute_error(y,p)),float(mean_squared_error(y,p)**.5),float(r2_score(y,p))]

def main():
    d = read_books()
    X = d[['title','authors','publisher','language_code','year','num_pages']]
    y = d.average_rating
    groups = prepare(X).title.str.replace(r'[\W_]+','',regex=True)
    tr,te = next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(X,y,groups))
    assert not set(groups[tr]).intersection(groups[te])
    print('Train/test rows and groups:',len(tr),len(te),groups[tr].nunique(),groups[te].nunique())
    explore(d.iloc[tr])
    candidates = {'Median':DummyRegressor(strategy='median'),
                  'Basic ridge':model(Ridge(alpha=1,solver='lsqr'),'basic'),
                  'Credits ridge':model(Ridge(alpha=1,solver='lsqr'),'credits'),
                  'Full ridge':model(Ridge(alpha=1,solver='lsqr')),
                  'Full ridge 3':model(Ridge(alpha=3,solver='lsqr')),
                  'Linear SVR':model(LinearSVR(C=.12,epsilon=.03,random_state=42,max_iter=5000))}
    folds = [(tr[a],tr[b]) for a,b in GroupKFold(5).split(X.iloc[tr],y.iloc[tr],groups.iloc[tr])]
    results = {}
    for name,est in candidates.items():
        stats = []
        for a,b in folds:
            p = clone(est).fit(X.iloc[a],y.iloc[a]).predict(X.iloc[b]).clip(1,5)
            stats.append(scores(y.iloc[b],p))
        results[name] = np.mean(stats,axis=0).tolist()+[float(np.std(np.array(stats)[:,0]))]
        print(name, np.round(results[name],5))
    winner = min(results,key=lambda k: results[k][0])
    fitted = candidates[winner].fit(X.iloc[tr],y.iloc[tr])
    pred = fitted.predict(X.iloc[te]).clip(1,5)
    test = scores(y.iloc[te],pred)
    baseline = scores(y.iloc[te],np.full(len(te),y.iloc[tr].median()))
    print(winner,test,baseline)
    audit = d.iloc[te][['bookID','title','authors','average_rating','ratings_count']].copy()
    audit['prediction'] = pred
    audit['error_abs'] = abs(pred-audit.average_rating)
    lead = prepare(X).lead
    audit['known_author'] = lead.iloc[te].isin(lead.iloc[tr])
    print(audit.groupby('known_author').error_abs.agg(['size','mean']))
    print(audit.groupby(audit.ratings_count.lt(10)).error_abs.agg(['size','mean']))
    print(audit.error_abs.le(.25).mean(),audit.error_abs.quantile(.9),pred.min(),pred.max())
    print(audit.head(3).to_string())
    audit.to_csv('test_predictions.csv',index=False)
    joblib.dump(fitted,'rating.joblib',compress=3)
    with open('metrics.json','w') as f:
        json.dump(dict(columns=['MAE','RMSE','R2','MAE fold SD'],cv=results,winner=winner,
                       test=test,baseline=baseline),f,indent=2)

if __name__=='__main__':
    main()
