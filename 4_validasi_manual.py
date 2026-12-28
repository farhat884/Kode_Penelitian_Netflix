import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

L = ['negative', 'neutral', 'positive']
m = pd.read_csv('label_manual_penilai1.csv').merge(pd.read_csv('prediksi.csv.gz'), on='reviewId', validate='one_to_one')
assert len(m) == 500
for penilai in (1, 2):
    lab = pd.read_csv(f'label_manual_penilai{penilai}.csv').set_index('reviewId').label_manual
    h = lab.loc[m.reviewId].values
    rng = np.random.default_rng(42)
    idx = [rng.integers(0, len(m), len(m)) for _ in range(2000)]
    print(f'\nAcuan: penilai {penilai}')
    for c in ['label_skor', 'TextBlob_0.05', 'SVM_None', 'SVM_balanced', 'RF_None', 'RF_balanced']:
        y = m[c].values
        k = [cohen_kappa_score(h[i], y[i]) for i in idx]
        print(f'{c:15s} kesesuaian {accuracy_score(h, y):.3f}  kappa {cohen_kappa_score(h, y):.3f} '
              f'({np.quantile(k, .025):.3f}-{np.quantile(k, .975):.3f})  F1 makro {f1_score(h, y, labels=L, average="macro"):.3f}')

# kesepakatan antarpenilai
p2 = pd.read_csv('label_manual_penilai2.csv').rename(columns={'label_manual': 'label_penilai2'})
a = m.merge(p2, on='reviewId', validate='one_to_one')
assert len(a) == 500
h1, h2 = a.label_manual.values, a.label_penilai2.values
rng = np.random.default_rng(42)
idx = [rng.integers(0, len(a), len(a)) for _ in range(2000)]
k = [cohen_kappa_score(h1[i], h2[i]) for i in idx]
print(f'\nAntarpenilai     kesesuaian {accuracy_score(h1, h2):.3f}  kappa {cohen_kappa_score(h1, h2):.3f} '
      f'({np.quantile(k, .025):.3f}-{np.quantile(k, .975):.3f})')
for label, f in zip(L, f1_score(h1, h2, labels=L, average=None)):
    print(f'  F1 {label:9s}{f:.3f}')

# tabel silang label skor (baris) lawan TextBlob (kolom), seluruh data
t = pd.read_csv('prediksi.csv.gz')
print()
print(pd.crosstab(t.label_skor, t['TextBlob_0.05'], margins=True).reindex(index=L + ['All'], columns=L + ['All']))
