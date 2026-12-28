import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

L = ['negative', 'neutral', 'positive']
m = pd.read_csv('label_manual.csv').merge(pd.read_csv('prediksi.csv/prediksi.csv'), on='reviewId', validate='one_to_one')
assert len(m) == 500
h = m.label_manual.values
rng = np.random.default_rng(42)
idx = [rng.integers(0, len(m), len(m)) for _ in range(2000)]
for c in ['label_skor', 'TextBlob_0.05', 'SVM_None', 'SVM_balanced', 'RF_None', 'RF_balanced']:
    y = m[c].values
    k = [cohen_kappa_score(h[i], y[i]) for i in idx]
    print(f'{c:15s} kesesuaian {accuracy_score(h, y):.3f}  kappa {cohen_kappa_score(h, y):.3f} '
          f'({np.quantile(k, .025):.3f}-{np.quantile(k, .975):.3f})  F1 makro {f1_score(h, y, labels=L, average="macro"):.3f}')