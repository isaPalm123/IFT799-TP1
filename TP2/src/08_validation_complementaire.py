from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from itertools import combinations
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score, classification_report, confusion_matrix
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits


root=Path(__file__).resolve().parent.parent
p=argparse.ArgumentParser()
p.add_argument('--data',type=Path,default=root/'data'/'dataTp2.csv')
p.add_argument('--output',type=Path,default=root/'output')
a=p.parse_args(); df=pd.read_csv(a.data)
tables=a.output/'tables'; figures=a.output/'figures'
tables.mkdir(parents=True,exist_ok=True); figures.mkdir(parents=True,exist_ok=True)
features=['valence_intensity','fear_intensity','anger_intensity','happiness_intensity','sadness_intensity']
names=dict(zip(features,['Valence','Peur','Colère','Joie','Tristesse']))
bins=np.linspace(0,1,36)
for i,(x,y) in enumerate(combinations(features,2),1):
    fig,axs=plt.subplots(1,4,figsize=(16,4.2),layout='constrained')
    axs[0].hist(df[x],bins=bins,alpha=.55,label=names[x],color='#386995')
    axs[0].hist(df[y],bins=bins,alpha=.55,label=names[y],color='#d48b45')
    axs[0].set(title='Distributions marginales',xlabel='Intensité',ylabel='Effectif',xlim=(0,1)); axs[0].legend(fontsize=9)
    hs=[np.histogram2d(df.loc[df.sentiment==s,x],df.loc[df.sentiment==s,y],bins=[bins,bins])[0] for s in [-1,0,1]]
    for ax,h,l in zip(axs[1:],hs,['Négatif','Neutre','Positif']):
        im=ax.pcolormesh(bins,bins,h.T,cmap='viridis',vmin=0,vmax=max(hh.max() for hh in hs),shading='flat')
        ax.set(title=l,xlabel=names[x],ylabel=names[y],xlim=(0,1),ylim=(0,1))
    fig.colorbar(im,ax=axs[1:],label='Effectif par case',shrink=.85)
    fig.suptitle(f'{names[x]} et {names[y]} — distributions par sentiment',fontsize=15)
    fig.savefig(figures/f'comparative_pair_{i:02d}.png',dpi=200); plt.close(fig)
X=StandardScaler().fit_transform(df[['valence_intensity','anger_intensity','happiness_intensity']])
y=df.sentiment.to_numpy(); rows=[]; assignments={}
with threadpool_limits(limits=2):
    for k in range(3,11):
        m=KMeans(n_clusters=k,n_init=20,random_state=42); c=m.fit_predict(X); assignments[k]=c
        rows.append({'K':k,'Silhouette':silhouette_score(X,c,sample_size=10000,random_state=42),'Calinski_Harabasz':calinski_harabasz_score(X,c),'Inertia':m.inertia_})
        print(rows[-1],flush=True)
    pd.DataFrame(rows).to_csv(tables/'reduced_kmeans_model_selection.csv',index=False)
    ks={3,int(max(rows,key=lambda r:r['Silhouette'])['K']),int(max(rows,key=lambda r:r['Calinski_Harabasz'])['K'])}
    for k in sorted(ks):
        c=assignments[k]; ct=pd.crosstab(y,c).reindex(index=[-1,0,1],fill_value=0)
        if k==3:
            ri,ci=linear_sum_assignment(-ct.to_numpy()); mp={ct.columns[j]:ct.index[i] for i,j in zip(ri,ci)}
        else:
            mp=ct.idxmax(axis=0).to_dict()
        pred=pd.Series(c).map(mp).to_numpy()
        rep=pd.DataFrame(classification_report(y,pred,labels=[-1,0,1],target_names=['Négatif','Neutre','Positif'],output_dict=True,zero_division=0)).T
        rep.to_csv(tables/f'reduced_kmeans_k{k}_classification_report.csv')
        pd.DataFrame(confusion_matrix(y,pred,labels=[-1,0,1]),index=[-1,0,1],columns=[-1,0,1]).to_csv(tables/f'reduced_kmeans_k{k}_confusion_matrix.csv')
        print(k,rep,flush=True)
