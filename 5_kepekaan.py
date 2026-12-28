"""Analisis kepekaan tambahan. Jalankan setelah 2_model.py (memakai pred.pkl)."""
import pandas as pd, numpy as np, json, warnings
warnings.filterwarnings('ignore')
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

df = pd.read_pickle('pred.pkl')
y = df.sentiment.values; groups = df.clean_neg.values
met = lambda t, p: dict(macro=f1_score(t, p, average='macro'), bacc=balanced_accuracy_score(t, p), acc=accuracy_score(t, p))
out = {}

# 1) ulasan sangat pendek: evaluasi ulang prediksi lipatan uji (tanpa melatih ulang)
long = (df.content.astype(str).str.split().str.len() > 3).values
out['short'] = dict(n_long=int(long.sum()), n_short=int((~long).sum()),
                    **{m: met(y[long], df['p_' + m].values[long]) for m in ['SVM|balanced', 'RF|balanced', 'SVM|None', 'RF|None']})
print(out['short'], flush=True)

# 2) batas atas grid C untuk SVM tanpa bobot (pembagian validasi di dalam data latih lipatan pertama)
tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(df, y, groups))
itr, iva = next(StratifiedGroupKFold(4, shuffle=True, random_state=42).split(tr, y[tr], groups[tr]))
v = TfidfVectorizer(max_features=5000); A = v.fit_transform(groups[tr[itr]]); B = v.transform(groups[tr[iva]])
out['grid_c'] = {c: f1_score(y[tr[iva]], LinearSVC(C=c, max_iter=50000).fit(A, y[tr[itr]]).predict(B), average='macro') for c in [1, 3, 10, 30]}
print('grid C', out['grid_c'], flush=True)

# 3) variasi benih pembagian lipatan dan Random Forest, parameter yang paling sering terpilih
res = json.load(open('res.json'))['res']
mode = lambda k: max(res[k]['params'], key=res[k]['params'].count)
C, depth = mode('SVM|balanced'), mode('RF|balanced')
out['seeds'] = {}
for seed in [1, 2, 3]:
    ps = np.empty(len(df), dtype=object); pr = np.empty(len(df), dtype=object)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(df, y, groups):
        v = TfidfVectorizer(max_features=5000); A = v.fit_transform(groups[tr]); B = v.transform(groups[te])
        ps[te] = LinearSVC(C=C, class_weight='balanced', max_iter=20000).fit(A, y[tr]).predict(B)
        pr[te] = RandomForestClassifier(100, max_depth=depth, class_weight='balanced', random_state=seed, n_jobs=2).fit(A, y[tr]).predict(B)
    out['seeds'][seed] = dict(svm=met(y, ps), rf=met(y, pr))
    print(seed, C, depth, out['seeds'][seed], flush=True)
    json.dump(out, open('kepekaan.json', 'w'), indent=1)
print('DONE')
