import pandas as pd, re, emoji, time
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
stemmer=PorterStemmer(); SW=set(stopwords.words('english'))
# identical to main_pipeline.py clean_text
def clean_text(text):
    if not isinstance(text,str): return ""
    text=re.sub(r'http\S+|www\S+|https\S+','',text); text=re.sub(r'@\S+','',text); text=re.sub(r'#\S+','',text)
    text=emoji.replace_emoji(text,replace='')
    text=re.sub(r'[^a-zA-Z0-9\s]',' ',text); text=" ".join(text.split()).lower()
    return " ".join(stemmer.stem(w) for w in word_tokenize(text) if w not in SW)
df=pd.read_csv('data/netflix_reviews.csv')
d=pd.to_datetime(df['at'],errors='coerce'); df=df[d.dt.year>=2021].copy(); n_period=len(df)
df=df.dropna(subset=['content']).copy(); n_na=len(df)
df['cleaned_content']=df['content'].apply(clean_text)
df=df[df.cleaned_content.str.strip()!=""].copy()
df['sentiment']=df.score.map(lambda s:'positive' if s>=4 else ('negative' if s<=2 else 'neutral'))
print('rows',150306,'period',n_period,'nonnull',n_na,'clean',len(df))
print(df.sentiment.value_counts(), df.sentiment.value_counts(normalize=True).round(4))
df.to_pickle('clean.pkl')
