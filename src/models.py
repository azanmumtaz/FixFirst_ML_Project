from __future__ import annotations
import argparse,json,re,joblib,numpy as np,pandas as pd
from pathlib import Path
from scipy import sparse
from sklearn.base import BaseEstimator,TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,precision_recall_fscore_support
from sklearn.model_selection import GroupKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion,Pipeline
from sklearn.svm import LinearSVC
from src.data import CATEGORIES,CATEGORY_COLUMNS
class Stats(BaseEstimator,TransformerMixin):
 def fit(self,X,y=None): return self
 def transform(self,X):
  return sparse.csr_matrix([[len(t.split()),len(t),len(re.findall(r'\b(not|no|never|without)\b',t.lower())),t.count('!'),t.count('?')] for t in X],dtype=float)
def feat(): return FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True)),('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2,max_features=25000)),('stats',Stats())])
def est(n): return MultinomialNB(alpha=.5) if n=='naive_bayes' else LogisticRegression(C=2,max_iter=1500,class_weight='balanced') if n=='logistic_regression' else LinearSVC(C=1,class_weight='balanced')
def aspect(n): return Pipeline([('features',feat()),('model',OneVsRestClassifier(est(n)))])
def sentiment(n): return Pipeline([('features',feat()),('model',est(n))])
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('artifacts'));a=p.parse_args();a.output.mkdir(exist_ok=True)
 A=pd.read_csv('data/processed/aspect_records.csv');S=pd.read_csv('data/processed/sentiment_records.csv');tr=A[A.split=='train'].copy();te=A[A.split=='test'];overlap=set(tr.text)&set(te.text);tr=tr[~tr.text.isin(overlap)];ST=S[(S.split=='train')&S.sentence_id.isin(tr.sentence_id)];SE=S[S.split=='test'];cols=list(CATEGORY_COLUMNS.values()); names=['naive_bayes','logistic_regression','linear_svm']; folds=GroupKFold(3);scores={}
 for n in names:
  asp=[];sen=[]
  for ix,jx in folds.split(tr,groups=tr.text):
   x,y=tr.iloc[ix],tr.iloc[jx];m=aspect(n).fit(x.text,x[cols]);asp.append(f1_score(y[cols],m.predict(y.text),average='macro',zero_division=0)); ids=set(x.sentence_id); vids=set(y.sentence_id)
   for c in CATEGORIES:
    x1=ST[(ST.category==c)&ST.sentence_id.isin(ids)];y1=ST[(ST.category==c)&ST.sentence_id.isin(vids)];sm=sentiment(n).fit(x1.text,x1.polarity);sen.append(f1_score(y1.polarity,sm.predict(y1.text),average='macro',zero_division=0))
  scores[n]={'aspect_macro_f1':round(float(np.mean(asp)),4),'sentiment_macro_f1':round(float(np.mean(sen)),4),'mean':round(float((np.mean(asp)+np.mean(sen))/2),4)}
 best=max(names,key=lambda n:scores[n]['mean']);am=aspect(best).fit(tr.text,tr[cols]);ap=am.predict(te.text);pr,rc,f,_=precision_recall_fscore_support(te[cols],ap,average=None,zero_division=0);sms={};sr={}
 for c in CATEGORIES:
  x=ST[ST.category==c];y=SE[SE.category==c];sm=sentiment(best).fit(x.text,x.polarity);sms[c]=sm;sr[c]=round(float(f1_score(y.polarity,sm.predict(y.text),average='macro',zero_division=0)),4)
 result={'overlap_training_records_removed':int(len(A[A.split=='train'])-len(tr)),'cross_validation':scores,'selected_model':best,'test_aspect_micro_f1':round(float(f1_score(te[cols],ap,average='micro',zero_division=0)),4),'test_aspect_macro_f1':round(float(f1_score(te[cols],ap,average='macro',zero_division=0)),4),'test_aspect_per_category_f1':{c:round(float(f[i]),4) for i,c in enumerate(CATEGORIES)},'test_sentiment_macro_f1_by_category':sr}
 joblib.dump({'aspect_model':am,'sentiment_models':sms,'categories':CATEGORIES,'selected_model':best},a.output/'fixfirst_model.joblib');(a.output/'final_metrics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
