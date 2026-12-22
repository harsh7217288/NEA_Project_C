"""Generate static figures, interactive exploration and diagnostics."""
import json
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
import xgboost as xgb
from sklearn import metrics as m
from sklearn.calibration import calibration_curve

from .train import OUT
from .asteroid import ROOT, RAW, features

F=OUT/'figures'
F.mkdir(exist_ok=True)
sns.set_theme(style='whitegrid',palette='colorblind')
d=pd.read_csv(ROOT/'data/raw/neo_data.csv')
s=pd.read_csv(ROOT/'data/processed/groups.csv')
train=d[s.split=='train']
names=['Minimum diameter (km)','Maximum diameter (km)','Relative speed (km/h)',
       'Miss distance (km)','Absolute magnitude H (mag)']
x=train[RAW].set_axis(names,axis=1)
y=train.hazardous.map({True:'Hazardous',False:'Other'})
stats=x.describe(percentiles=[.01,.25,.5,.75,.99]).T.assign(skew=x.skew())
stats.to_csv(OUT/'statistics.csv')
x.groupby(y).median().to_csv(OUT/'medians.csv')
features(train).corr().to_csv(OUT/'correlations.csv')
print(stats[['min','max','skew']],x.groupby(y).median().to_string())
print('H exceptions',sum(d.hazardous & (d.absolute_magnitude>22)),
      'ratio range',features(d).ratio.agg(['min','max']).tolist(),
      'H spread', (np.log10(d.est_diameter_min)+d.absolute_magnitude/5).std())


def save(name,title):
    plt.gcf().suptitle(title,fontsize=16)
    plt.tight_layout()
    plt.savefig(F/(name+'.png'),dpi=125,bbox_inches='tight')
    plt.close()


fig,ax=plt.subplots(1,2,figsize=(11,4))
d.hazardous.value_counts().plot.bar(ax=ax[0],rot=0,xlabel='Hazardous',ylabel='Rows')
d.isna().sum().plot.barh(ax=ax[1],xlabel='Missing rows',xlim=(0,1))
save('overview','Full snapshot • labels and completeness')
fig,axes=plt.subplots(5,2,figsize=(12,16))
for (a,b),c in zip(axes,x):
    sns.histplot(x=x[c],bins=60,kde=True,ax=a,log_scale=c in names[:2])
    sns.boxplot(x=x[c],y=y,ax=b,log_scale=c in names[:2],fliersize=1)
save('distributions','Training encounters • density shape and class differences')
plt.figure(figsize=(9,6))
sns.heatmap(x.assign(Hazardous=train.hazardous.astype(int)).corr(),annot=True,cmap='vlag',center=0)
save('correlation','Training encounters • Pearson correlation')
sample=x.assign(Label=y).sample(2500,random_state=42)
fig,axes=plt.subplots(1,3,figsize=(15,5))
for a,(u,v) in zip(axes,[(0,2),(0,3),(2,3)]):
    sns.scatterplot(data=sample,x=names[u],y=names[v],hue='Label',alpha=.5,s=12,ax=a)
    if u==0:
        a.set_xscale('log')
save('scatter','Training sample • size, speed and separation')
px.scatter(sample,x=names[2],y=names[3],color='Label',hover_data=names[:2],
           title='Training sample • hover for diameter bounds').write_html(F/'encounters.html')

def evaluate():
    scores=pd.read_csv(ROOT/'data/processed/scores.csv',index_col=0)
    test=d.loc[scores.index]
    truth=test.hazardous.astype(int)
    table=pd.read_csv(OUT/'metrics.csv',index_col=0)
    val=pd.read_csv(OUT/'validation.csv',index_col=0)
    winner=json.loads((OUT/'metadata.json').read_text())['selected']
    models=joblib.load(ROOT/'models/comparison.joblib')
    table[['accuracy','precision','recall','f1']].plot.bar(figsize=(10,5),rot=0,ylabel='Score',xlabel='Classifier')
    save('metrics','Held-out encounters • validation thresholds')
    fig,axes=plt.subplots(2,3,figsize=(12,8))
    fig2,curves=plt.subplots(1,3,figsize=(16,5))
    for a,(name,p) in zip(axes.flat,scores.items()):
        z=p>=table.loc[name,'threshold']
        m.ConfusionMatrixDisplay.from_predictions(truth,z,ax=a,colorbar=False,cmap='Blues')
        a.set_title(name)
        for ax,fun in zip(curves,[m.roc_curve,m.precision_recall_curve]):
            u,v,_=fun(truth,p)
            ax.plot(*( (u,v) if ax==curves[0] else (v,u) ),label=name)
        obs,pred=calibration_curve(truth,p,n_bins=10,strategy='quantile')
        curves[2].plot(pred,obs,'o-',label=name)
        if name==winner:
            errors=test[RAW].assign(outcome=np.select([z & ~test.hazardous,~z & test.hazardous,z],
                                                       ['FP','FN','TP'],default='TN'))
            errors.groupby('outcome').median().to_csv(OUT/'errors.csv')
    curves[2].plot([0,1],[0,1],'k--')
    for a,(u,v) in zip(curves,[('False positive rate','True positive rate'),('Recall','Precision'),
                              ('Mean score','Observed fraction')]):
        a.set(xlabel=u,ylabel=v)
        a.legend(fontsize=8)
    save('curves','Held-out ROC, precision–recall and calibration')
    plt.figure(fig.number)
    save('confusion','Held-out counts • 1 = hazardous')
    thresholds=pd.read_csv(OUT/'thresholds.csv')
    thresholds[thresholds.model==winner].plot(x='threshold',y=['precision','recall','f2'],ylabel='Score')
    plt.axvline(val.loc[winner,'threshold'],color='black',ls='--')
    save('threshold',winner+' • validation operating point')
    val[['train_AP','cv_AP','AP']].plot.bar(rot=0,ylabel='Average precision',figsize=(9,5))
    save('fit','Training, grouped CV and validation AP')
    pd.read_csv(OUT/'ablation.csv',index_col=0).delta.plot.barh(xlabel='Change in validation AP')
    save('ablation','Feature experiments vs original XGBoost')
    tuned=models['Tuned']
    inputs=test[RAW].sample(1500,random_state=42)
    def ap(frame):
        return m.average_precision_score(truth.loc[inputs.index],models[winner].predict_proba(frame)[:,1])
    reference=ap(inputs)
    drops={}
    for cols in [RAW[:2]+RAW[4:], RAW[2:3], RAW[3:4]]:
        values=[]
        for seed in range(5):
            shuffled=inputs.copy()
            shuffled[cols]=inputs[cols].sample(frac=1,random_state=seed).to_numpy()
            values.append(reference-ap(shuffled))
        drops['size + H' if len(cols)>1 else cols[0]]=[np.mean(values),np.std(values)]
    imp=pd.DataFrame.from_dict(drops,orient='index',columns=['AP_drop','sd'])
    imp.to_csv(OUT/'permutation.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    pd.Series(tuned[-1].feature_importances_,index=tuned[0].columns).plot.barh(ax=axes[0],xlabel='Normalized gain')
    imp.AP_drop.plot.barh(ax=axes[1],xerr=imp.sd,xlabel='AP decrease')
    save('importance','Tuned XGBoost gain and '+winner+' raw permutation importance')
    data=tuned[0].transform(inputs)
    shap=tuned[-1].get_booster().predict(xgb.DMatrix(data),pred_contribs=True)
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    pd.Series(abs(shap[:,:-1]).mean(0),index=data.columns).plot.barh(ax=axes[0],xlabel='Mean absolute SHAP (log odds)')
    pd.Series(shap[0,:-1],index=data.columns).plot.barh(ax=axes[1],xlabel='Signed SHAP (log odds)')
    save('shap',f'Tuned TreeSHAP • sample summary and source index {inputs.index[0]}')


if __name__=='__main__':
    evaluate()
