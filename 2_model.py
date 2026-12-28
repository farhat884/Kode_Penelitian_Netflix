import pandas as pd, numpy as np, re, json, time, hashlib, secrets, emoji, warnings
warnings.filterwarnings('ignore')
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from textblob import TextBlob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix)
from statsmodels.stats.contingency_tables import mcnemar
SEED=42; L=['negative','neutral','positive']; R={}
ps=PorterStemmer(); SW=set(stopwords.words('english'))
NEG={'not','no','nor','never','cannot'}
def base(t):
    t=re.sub(r'http\S+|www\S+|https\S+','',t); t=re.sub(r'@\S+','',t); t=re.sub(r'#\S+','',t)
    return emoji.replace_emoji(t,replace='')
def clean_keepneg(t):
    t=base(str(t)).replace('\u2019',"'").lower()
    t=re.sub(r"\bcan't\b|\bcannot\b",'can not',t); t=re.sub(r"\bwon't\b",'will not',t); t=re.sub(r"n't\b",' not',t)
    t=re.sub(r'\b(dont|doesnt|didnt|isnt|arent|wasnt|cant|wont)\b',lambda m:{'cant':'can not','wont':'will not'}.get(m[1],m[1][:-2]+' not'),t)
    t=' '.join(re.sub(r'[^a-z0-9\s]',' ',t).split())
    return ' '.join(ps.stem(w) for w in word_tokenize(t) if w in NEG or w not in SW)
df=pd.read_pickle('clean.pkl')
R['n_rows']=150306; R['n_period']=100056; R['n_after_clean']=len(df)
df=df.drop_duplicates(subset='reviewId',keep='first').reset_index(drop=True)
R['n_dup_reviewid_removed']=R['n_after_clean']-len(df); R['n_final']=len(df)
# pseudonymise user names before any analysis; salt is random and not stored
salt=secrets.token_hex(16)
generic=df.userName.fillna('').str.strip().eq('A Google user').values
single=df.userName.fillna('').str.strip().str.split().str.len().le(1).values
df['uid']=[hashlib.sha256((salt+str(u)).encode()).hexdigest()[:16] for u in df.userName]
df=df.drop(columns='userName')
df['clean_neg']=df.content.map(clean_keepneg)
# ablation: identical to clean_neg except that the negation words are removed
df['clean_noneg']=df.clean_neg.map(lambda s:' '.join(w for w in s.split() if w not in NEG))
y=df.sentiment.values; groups=df.clean_neg.values
R['n_dup_text']=int(df.clean_neg.duplicated().sum())
R['dist']={k:int((y==k).sum()) for k in L}
print(R,flush=True)
outer=list(StratifiedGroupKFold(5,shuffle=True,random_state=SEED).split(df,y,groups))
def vec(kind):
    if kind=='noneg': return TfidfVectorizer(max_features=5000),'clean_noneg'
    if kind=='neg':  return TfidfVectorizer(max_features=5000),'clean_neg'
    return TfidfVectorizer(max_features=20000,ngram_range=(1,2),min_df=2),'clean_neg'
MODELS={
 'NB':  (lambda p,cw:MultinomialNB(alpha=p), [0.01,0.05,0.1,0.5,1.0,2.0,5.0]),
 'LR':  (lambda p,cw:LogisticRegression(C=p,class_weight=cw,max_iter=3000), [0.01,0.03,0.1,1,10,30]),
 'SVM': (lambda p,cw:LinearSVC(C=p,class_weight=cw,max_iter=20000), [0.01,0.03,0.1,0.3,1,3]),
 'RF':  (lambda p,cw:RandomForestClassifier(100,max_depth=p,class_weight=cw,random_state=SEED,n_jobs=2), [20,60,None]),
}
def fit(m,X,yy,p,cw):
    clf=MODELS[m][0](p,cw)
    if m=='NB' and cw: clf.fit(X,yy,sample_weight=compute_sample_weight('balanced',yy))
    else: clf.fit(X,yy)
    return clf
def run(kind,m,cw,tune=True,fixed=None):
    pred=np.empty(len(df),dtype=object); folds=[]; chosen=[]
    for tr,te in outer:
        v,col=vec(kind)
        if tune:
            itr,iva=next(StratifiedGroupKFold(4,shuffle=True,random_state=SEED).split(tr,y[tr],groups[tr]))
            v2,_=vec(kind); A=v2.fit_transform(df[col].values[tr[itr]]); B=v2.transform(df[col].values[tr[iva]])
            sc=[f1_score(y[tr[iva]],fit(m,A,y[tr[itr]],p,cw).predict(B),average='macro') for p in MODELS[m][1]]
            best=MODELS[m][1][int(np.argmax(sc))]
        else: best=fixed
        Xtr=v.fit_transform(df[col].values[tr]); Xte=v.transform(df[col].values[te])
        pred[te]=fit(m,Xtr,y[tr],best,cw).predict(Xte); chosen.append(best)
        folds.append(met(y[te],pred[te]))
    out=met(y,pred); out['sd']={k:float(np.std([f[k] for f in folds],ddof=1)) for k in ['acc','bacc','macro','weighted']}
    out['mean']={k:float(np.mean([f[k] for f in folds])) for k in ['acc','bacc','macro','weighted']}
    out['params']=chosen
    return out,pred
def met(t,p):
    pr,rc,f,s=precision_recall_fscore_support(t,p,labels=L,zero_division=0)
    return dict(acc=accuracy_score(t,p),bacc=balanced_accuracy_score(t,p),macro=f1_score(t,p,average='macro'),
      weighted=f1_score(t,p,average='weighted'),P=pr.tolist(),R=rc.tolist(),F=f.tolist(),S=s.tolist(),cm=confusion_matrix(t,p,labels=L).tolist())
res={}; preds={}
def go(key,*a,**k):
    t=time.time(); res[key],preds[key]=run(*a,**k)
    print(key,{x:round(res[key]['mean'][x],4) for x in res[key]['mean']},res[key]['params'],round(time.time()-t),'s',flush=True)
    json.dump(dict(R=R,res=res),open('res.json','w'),indent=1)
# baselines
maj=np.full(len(df),'negative',dtype=object); res['Majority']=met(y,maj); preds['Majority']=maj
pol=df.content.map(lambda t:TextBlob(str(t)).sentiment.polarity).values
for th in (0.05,0.0):
    p=np.where(pol>th,'positive',np.where(pol<-th,'negative','neutral')).astype(object)
    res[f'TextBlob_{th}']=met(y,p); preds[f'TextBlob_{th}']=p
    print('TextBlob',th,round(res[f'TextBlob_{th}']['acc'],4),round(res[f'TextBlob_{th}']['macro'],4),flush=True)
# main comparison
for m in ['NB','LR','SVM','RF']:
    for cw in (None,'balanced'): go(f'{m}|{cw}','neg',m,cw)
# feature ablation
for kind in ['noneg','bi']:
    for cw in (None,'balanced'): go(f'SVM|{cw}|{kind}',kind,'SVM',cw)
# tests
def mc(a,b):
    A=preds[a]==y; B=preds[b]==y
    tab=[[int((A&B).sum()),int((A&~B).sum())],[int((~A&B).sum()),int((~A&~B).sum())]]
    r=mcnemar(tab,exact=False,correction=True)
    rng=np.random.default_rng(SEED); idx={k:i for i,k in enumerate(L)}
    yi=np.array([idx[v] for v in y]); ai=np.array([idx[v] for v in preds[a]]); bi=np.array([idx[v] for v in preds[b]])
    def mf(c):
        c=c.reshape(3,3); tp=np.diag(c); return np.mean(2*tp/np.maximum(c.sum(0)+c.sum(1),1))
    da=[]
    for _ in range(2000):
        s=rng.integers(0,len(y),len(y))
        da.append(mf(np.bincount(3*yi[s]+ai[s],minlength=9))-mf(np.bincount(3*yi[s]+bi[s],minlength=9)))
    return dict(table=tab,chi2=float(r.statistic),p=float(r.pvalue),macro_diff=res[a]['macro']-res[b]['macro'],ci=np.percentile(da,[2.5,97.5]).tolist())
R['tests']={k:mc(*k.split(' vs ')) for k in ['SVM|balanced vs RF|balanced','SVM|None vs RF|None']}
json.dump(dict(R=R,res=res),open('res.json','w'),indent=1)
df.assign(**{('p_'+k):v for k,v in preds.items()},tb=pol,generic=generic[:len(df)],single=single[:len(df)]).to_pickle('pred.pkl')
print('DONE',flush=True)
