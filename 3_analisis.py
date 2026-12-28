import pandas as pd, numpy as np, re, json, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
df=pd.read_pickle('clean.pkl').drop_duplicates(subset='reviewId',keep='first').copy()
df['t']=pd.to_datetime(df['at'])
import hashlib, secrets
g=df.userName.fillna('').astype(str)
generic=g.str.strip().eq('A Google user'); single=g.str.strip().str.split().str.len().le(1)
# names are replaced by salted SHA-256 identifiers before any grouping; the salt is not stored
salt=secrets.token_hex(16)
df['userName']=[hashlib.sha256((salt+u).encode()).hexdigest()[:16] if u else None for u in g]  # empty names stay missing
def stats(d):
    d=d.sort_values(['userName','t','reviewId'])
    prev=d.groupby('userName').sentiment.shift(1); ps=d.groupby('userName').score.shift(1); pt=d.groupby('userName').t.shift(1)
    pn=(prev=='positive')&(d.sentiment=='negative'); nn=(prev=='neutral')&(d.sentiment=='negative')
    strict=(ps>=4)&(d.score<=2)
    c=d.groupby('userName').size()
    gap=((d.t-pt).dt.total_seconds()/86400)[pn|nn]
    return dict(reviews=len(d),users=int(len(c)),users2=int((c>=2).sum()),reviews_in_users2=int(c[c>=2].sum()),pos_neg=int(pn.sum()),neu_neg=int(nn.sum()),events=int((pn|nn).sum()),strict=int(strict.sum()),
      value=int(pn.sum()*11*120000+nn.sum()*5*120000),gap_median=float(gap.median()),gap_q=[float(gap.quantile(.25)),float(gap.quantile(.75))])
R={'all':stats(df),'no_generic':stats(df[~generic]),'multiword':stats(df[~single&~generic]),
   'generic_rows':int(generic.sum()),'single_rows':int(single.sum()),'n':len(df)}
c={k:int((df.sentiment==k).sum()) for k in ['positive','neutral','negative']}
R['dist']=c
R['scen']=[]
for a,b,cc in [(6,3,1),(12,6,1),(24,12,1)]:
    tot=(c['positive']*a+c['neutral']*b+c['negative']*cc)*120000; R['scen'].append(dict(L=[a,b,cc],total=tot,mean=tot/len(df)))
# keyword coding of negative reviews (score<=2)
T={'Crash, galat, atau aplikasi tidak berjalan':r"crash|not (?:working|work|open|opening|loading)|(?:doesn'?t|won'?t|can'?t|isn'?t) (?:work|open|load)|stopped working|error|bug|glitch|freez|force clos",
'Pemutaran, buffering, atau koneksi':r"buffer|lag(?:s|ging|gy)?\b|loading|network|connection|internet|wifi|stream(?:ing)? (?:issue|problem|quality)|video quality|resolution|blurr|black screen|no (?:sound|audio)",
'Harga, pembayaran, atau langganan':r"price|expensive|cost|money|pay(?:ment|ing)?\b|paid|charg|subscri|refund|billing|fee\b|plan\b",
'Akun, masuk, atau berbagi kata sandi':r"log ?in|sign ?in|sign ?up|account|password|household|sharing|verification|otp\b",
'Ketersediaan atau mutu konten':r"movie|series|tv ?shows?|\bshows\b|content|episode|season|anime|drama|removed",
'Antarmuka, tampilan, atau pembaruan':r"updat|interface|\bui\b|layout|design|screen rotat|rotat|landscape|portrait|button|scroll|profile",
'Unduhan':r"download|offline",
'Iklan':r"\bads?\b|advert|commercial"}
neg=df[df.sentiment=='negative']; txt=neg.content.str.lower().str.replace('\u2019',"'")
anyhit=np.zeros(len(neg),bool); R['topics']=[]
for k,rx in T.items():
    m=txt.str.contains(rx,regex=True,na=False).values; anyhit|=m; R['topics'].append((k,int(m.sum()),float(m.mean())))
R['topics'].sort(key=lambda x:-x[1]); R['n_neg']=len(neg); R['topic_none']=float((~anyhit).mean()); R['rx']=T
m=df.groupby(df.t.dt.to_period('M')).sentiment.agg(n='size',neg=lambda s:(s=='negative').mean(),pos=lambda s:(s=='positive').mean(),neu=lambda s:(s=='neutral').mean())
y=df.groupby(df.t.dt.year).sentiment.agg(n='size',neg=lambda s:(s=='negative').mean(),pos=lambda s:(s=='positive').mean())
R['year']={int(k):[int(v.n),float(v.neg),float(v.pos)] for k,v in y.iterrows()}
R['month_min']=(str(m.neg.idxmin()),float(m.neg.min())); R['month_max']=(str(m.neg.idxmax()),float(m.neg.max()))
plt.rcParams['font.family']='DejaVu Sans'
fig,ax=plt.subplots(figsize=(6.4,3.2),dpi=200); x=m.index.to_timestamp()
for k,lab,col,ls in [('neg','Negatif','#2b4a77','-'),('pos','Positif','#7f9fc9','-'),('neu','Netral','#999999','--')]:
    ax.plot(x,m[k]*100,label=lab,color=col,ls=ls,lw=1.6)
ax.set_ylabel('Proporsi ulasan (%)'); ax.set_ylim(0,100); ax.legend(frameon=False,ncol=3); ax.spines[['top','right']].set_visible(False); ax.grid(axis='y',alpha=.3)
fig.tight_layout(); fig.savefig('tren.png')
json.dump(R,open('biz.json','w'),indent=1,ensure_ascii=False)
for k,v in R.items():
    if k!='rx': print(k,v)

import os
if os.path.exists('pred.pkl'):
    p=pd.read_pickle('pred.pkl'); assert list(p.reviewId)==list(df.reviewId)
    d=df.assign(pm=p['p_SVM|balanced'].values).sort_values(['userName','t','reviewId'])
    ev=lambda c: d.groupby('userName')[c].shift(1).isin(['positive','neutral'])&(d[c]=='negative')
    a,b=ev('pm'),ev('sentiment'); mb=dict(total=int(a.sum()),overlap=int((a&b).sum())); json.dump(mb,open('mb.json','w')); print('model based',mb)
if os.path.exists('res.json'):
    r=json.load(open('res.json'))['res']
    fig,axs=plt.subplots(1,2,figsize=(6.6,3.0),dpi=200); lab=['Negatif','Netral','Positif']
    for ax,k,t in zip(axs,['SVM|balanced','RF|balanced'],['SVM','Random Forest']):
        mm=np.array(r[k]['cm']); nn=mm/mm.sum(1,keepdims=True); ax.imshow(nn,cmap='Blues',vmin=0,vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j,i,f"{mm[i,j]:,}".replace(',','.')+"\n"+f"{nn[i,j]*100:.1f}%".replace('.',','),ha='center',va='center',fontsize=7,color='white' if nn[i,j]>.5 else 'black')
        ax.set_xticks(range(3),lab,fontsize=7); ax.set_yticks(range(3),lab,fontsize=7); ax.set_title(t,fontsize=9); ax.set_xlabel('Prediksi',fontsize=8)
    axs[0].set_ylabel('Label dari skor',fontsize=8); fig.tight_layout(); fig.savefig('cm.png')
