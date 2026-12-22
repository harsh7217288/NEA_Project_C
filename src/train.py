"""Run with python -m src.train."""
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from sklearn import metrics as m
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, ParameterSampler, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from .asteroid import ROOT, RAW, SelectFeatures, features

OUT = ROOT/'reports/ml'
SEED = 42


def folds(x,y,g,n):
    return list(StratifiedGroupKFold(n,shuffle=True,random_state=SEED).split(x,y,g))


def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    (ROOT/'models').mkdir(exist_ok=True)
    (ROOT/'data/processed').mkdir(exist_ok=True,parents=True)
    path = ROOT/'data/raw/neo_data.csv'
    d = pd.read_csv(path)
    if (d.isna().any().any() or d.duplicated().any() or d.id.dtype.kind not in 'iu'
        or not d.orbiting_body.eq('Earth').all() or d.sentry_object.nunique()!=1
        or d.hazardous.dtype != bool or d.groupby('id').hazardous.nunique().max()>1):
        raise ValueError('Unexpected snapshot, review missing, duplicate or inconsistent data')
    x,y,g = d[RAW],d.hazardous.astype(int),d.id
    features(x)
    dev,test = folds(x,y,g,5)[0]
    a,b = folds(x.iloc[dev],y.iloc[dev],g.iloc[dev],4)[0]
    train,val = dev[a],dev[b]
    split = pd.DataFrame(dict(id=g,split='train'))
    split.loc[val,'split']='validation'
    split.loc[test,'split']='test'
    assert split.groupby('id').split.nunique().max()==1
    split.to_csv(ROOT/'data/processed/groups.csv',index=False)
    x.assign(hazardous=y).to_csv(ROOT/'data/processed/model.csv',index=False)
    meta = dict(source='sameepvani/nasa-nearest-earth-objects/neo_v2.csv',
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),shape=d.shape,
                types=d.dtypes.astype(str).to_dict(),seed=SEED,inputs=RAW)
    split.assign(positive=y).groupby('split').agg(rows=('id','size'),objects=('id','nunique'),
        positives=('positive','sum')).to_csv(OUT/'splits.csv')
    return x,y,g,train,val,test,meta


def metrics(y,p,t):
    z=p>=t
    tn,fp,fn,tp=m.confusion_matrix(y,z).ravel()
    return dict(threshold=t,accuracy=m.accuracy_score(y,z),balanced=m.balanced_accuracy_score(y,z),
        precision=m.precision_score(y,z,zero_division=0),recall=m.recall_score(y,z),
        f1=m.f1_score(y,z),f2=m.fbeta_score(y,z,beta=2),roc_auc=m.roc_auc_score(y,p),
        AP=m.average_precision_score(y,p),brier=m.brier_score_loss(y,p),tn=tn,fp=fp,fn=fn,tp=tp)


def train():
    X,Y,G,i,j,k,meta=prepare()
    x,y,g=X.iloc[i],Y.iloc[i],G.iloc[i]
    v,w=X.iloc[j],Y.iloc[j]
    cv=folds(x,y,g,3)
    weight=float((1-y.mean())/y.mean())
    base=XGBClassifier(random_state=SEED,n_jobs=3,tree_method='hist',scale_pos_weight=weight)
    def pipe(cols,model):
        steps=[SelectFeatures(cols)]
        if isinstance(model,LogisticRegression):
            steps.append(StandardScaler())
        return make_pipeline(*steps,clone(model))

    compact=RAW[2:]
    sets={'original':RAW,'compact':compact,'no_size_or_H':RAW[2:4]}
    for c in features(x).columns[5:]:
        sets[c]=RAW+[c]
    sets['logs']=['log_size','log_speed','log_distance']
    ablation={}
    for name,cols in sets.items():
        model=pipe(cols,base).fit(x,y)
        ablation[name]=m.average_precision_score(w,model.predict_proba(v)[:,1])
    ap=pd.Series(ablation)
    ap.to_frame('validation_AP').assign(delta=ap-ap.original).to_csv(OUT/'ablation.csv')
    best=sets[ap.idxmax()]
    print(ap,flush=True)
    space=dict(n_estimators=[60,140,240],max_depth=[2,3,5],learning_rate=[.04,.1,.2],
        subsample=[.7,1],colsample_bytree=[.8,1],min_child_weight=[1,8,20],gamma=[0,1],
        reg_alpha=[0,.5],reg_lambda=[1,5],scale_pos_weight=[1,weight**.5,weight])
    trials=[]
    for params in ParameterSampler(space,n_iter=12,random_state=SEED):
        candidate=pipe(best,clone(base).set_params(**params))
        scores=cross_val_score(candidate,x,y,cv=cv,scoring='average_precision')
        trials.append(dict(**params,AP=scores.mean(),sd=scores.std()))
    search=pd.DataFrame(trials)
    search.to_csv(OUT/'search.csv',index=False)
    params={key:trials[search.AP.idxmax()][key] for key in space}
    common=dict(random_state=SEED,class_weight='balanced')
    models={'Dummy':DummyClassifier(strategy='prior'),'Logistic':LogisticRegression(**common),
            'Tree':DecisionTreeClassifier(**common,min_samples_leaf=20),
            'Forest':RandomForestClassifier(**common,n_jobs=3,min_samples_leaf=5),
            'XGB':base,'Tuned':clone(base).set_params(**params)}
    fitted={}
    rows=[]
    curves=[]
    for name,est in models.items():
        model=pipe(best if name=='Tuned' else RAW,est).fit(x,y)
        fitted[name]=model
        scores=cross_val_score(model,x,y,cv=cv,scoring='average_precision')
        p=model.predict_proba(v)[:,1]
        pr,re,t=m.precision_recall_curve(w,p)
        f=5*pr[:-1]*re[:-1]/np.maximum(4*pr[:-1]+re[:-1],1e-15)
        curves.append(pd.DataFrame(dict(model=name,threshold=t,precision=pr[:-1],recall=re[:-1],f2=f)))
        rows.append(dict(model=name,cv_AP=scores.mean(),sd=scores.std(),
            train_AP=m.average_precision_score(y,model.predict_proba(x)[:,1]),**metrics(w,p,t[f.argmax()])))
    validation=pd.DataFrame(rows).set_index('model')
    validation.to_csv(OUT/'validation.csv')
    pd.concat(curves).to_csv(OUT/'thresholds.csv',index=False)
    winner=validation.f2.idxmax()
    meta.update(selected=winner,threshold=float(validation.loc[winner,'threshold']),
                features=fitted[winner][0].columns,tuned_features=best,parameters=params)
    (OUT/'metadata.json').write_text(json.dumps(meta,indent=2))
    joblib.dump(dict(pipeline=fitted[winner],threshold=meta['threshold']),ROOT/'models/asteroid.joblib')
    joblib.dump(fitted,ROOT/'models/comparison.joblib')
    results={}
    predictions={}
    for name,model in fitted.items():
        predictions[name]=model.predict_proba(X.iloc[k])[:,1]
        results[name]=metrics(Y.iloc[k],predictions[name],validation.loc[name,'threshold'])
    table=pd.DataFrame(results).T
    table.to_csv(OUT/'metrics.csv')
    table.to_json(OUT/'metrics.json',orient='index',indent=2)
    pd.DataFrame(predictions,index=k).to_csv(ROOT/'data/processed/scores.csv')
    print(winner,table.to_string())


if __name__=='__main__':
    train()
