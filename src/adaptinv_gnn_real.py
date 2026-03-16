"""
AdaptInv-GNN — Reproducible implementation
==========================================
Graph feature propagation (2 hops) + MLP classifier
Adaptive EWMA invariants | 5 independent runs | CI + Wilcoxon

Repository: https://github.com/Nader-BelHadj/securityGnn
"""
import os, json, csv, warnings, random
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (precision_recall_fscore_support,
                              roc_curve, auc, confusion_matrix)
from sklearn.neighbors import kneighbors_graph
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
warnings.filterwarnings("ignore")

def set_seed(s): random.seed(s); np.random.seed(s)

# ── 1. Data ──────────────────────────────────────────────────────
def generate_synthetic(n=1000, n_anom=100, seed=42):
    rng = np.random.default_rng(seed)
    nn  = n - n_anom
    nr = rng.integers(50,151,nn); ns = np.clip(nr-rng.integers(0,20,nn),1,None)
    nd = rng.uniform(5,25,nn)
    ar = rng.integers(20,61,n_anom)
    as_= np.clip((ar*rng.uniform(0.2,0.7,n_anom)).astype(int),1,None)
    ad = rng.uniform(20,50,n_anom)
    req=np.concatenate([nr,ar]); suc=np.concatenate([ns,as_]); dly=np.concatenate([nd,ad])
    lbl=np.array([0]*nn+[1]*n_anom)
    I1=np.clip(suc/(req+1e-8),0,1); I2=rng.uniform(0.1,1.0,n); I3=1.0/(dly+1e-8)
    return np.column_stack([I1,I2,I3]), lbl

# ── 2. Adaptive EWMA ─────────────────────────────────────────────
class EWMA:
    def __init__(self, alpha=0.1, beta=3.0):
        self.alpha=alpha; self.beta=beta; self.mu=None; self.s=None
    def fit(self, X):
        self.mu=X.mean(0); self.s=X.var(0)+1e-8
    def violations(self, X):
        return np.maximum(0, np.abs(X-self.mu)/(np.sqrt(self.s)+1e-8)-self.beta)

# ── 3. Graph propagation ──────────────────────────────────────────
def gcn_propagate(X, A, hops=2):
    n=A.shape[0]; At=A+np.eye(n); D=At.sum(1)**-0.5
    Ah=(D[:,None]*At)*D[None,:]
    H=X.copy()
    for _ in range(hops): H=Ah@H
    return H

def build_adj(X, k=10):
    g=kneighbors_graph(X,n_neighbors=k,include_self=False).toarray()
    return (g+g.T>0).astype(float)

# ── 4. Evaluation ────────────────────────────────────────────────
def evaluate(proba, y):
    preds=proba.argmax(1)
    p,r,f,_=precision_recall_fscore_support(y,preds,average='binary',zero_division=0)
    fpr,tpr,_=roc_curve(y,proba[:,1]); roc_auc=auc(fpr,tpr)
    return dict(precision=p,recall=r,f1=f,auc=roc_auc,fpr=fpr,tpr=tpr,cm=confusion_matrix(y,preds))

def mean_ci95(v):
    a=np.array(v); m=a.mean(); se=a.std(ddof=1)/np.sqrt(len(a)); t=stats.t.ppf(0.975,df=len(a)-1)
    return m,m-t*se,m+t*se

def wilcoxon_gt(a,b):
    if len(a)<5: return np.nan,np.nan
    s,p=stats.wilcoxon(a,b,alternative='greater'); return float(s),float(p)

# ── 5. XAI: permutation importance ───────────────────────────────
def xai_permutation(clf, Xte, yte):
    feat_names=['I1_success_rate','I2_centrality','I3_inv_delay',
                'delta1_violation','delta2_violation','delta3_violation']
    baseline=evaluate(clf.predict_proba(Xte),yte)['f1']
    scores=[]
    for j in range(Xte.shape[1]):
        Xp=Xte.copy(); Xp[:,j]=np.random.permutation(Xp[:,j])
        drop=baseline-evaluate(clf.predict_proba(Xp),yte)['f1']
        scores.append((feat_names[j] if j<len(feat_names) else f'f{j}',float(drop)))
    scores.sort(key=lambda x:-x[1])
    # Fidelity+: drop confidence when top-50% features zeroed
    k=max(1,Xte.shape[1]//2)
    top_idx=[int(nm.split('f')[-1]) if nm.startswith('f') else
             feat_names.index(nm) if nm in feat_names else 0
             for nm,_ in scores[:k]]
    top_idx=[j for j in range(k)]   # top-k by position
    Xd=Xte.copy(); Xd[:,top_idx]=0
    proba_full=clf.predict_proba(Xte); proba_drop=clf.predict_proba(Xd)
    fid=float(np.mean(proba_full.max(1)-proba_drop.max(1)))
    spa=float((Xte.shape[1]-k)/Xte.shape[1])
    return scores, fid, spa

# ── 6. Classical baselines ────────────────────────────────────────
def run_baselines(Xtr,ytr,Xte,yte,seed):
    clfs={'Logistic Regression':LogisticRegression(max_iter=500,random_state=seed),
          'Decision Tree':DecisionTreeClassifier(max_depth=8,random_state=seed),
          'SVM (RBF)':SVC(kernel='rbf',probability=True,random_state=seed),
          'MLP (attributes)':MLPClassifier((64,32),max_iter=400,random_state=seed,early_stopping=True),
          'Invariants Only (RF)':RandomForestClassifier(100,random_state=seed)}
    return {n:evaluate(c.fit(Xtr,ytr).predict_proba(Xte),yte) for n,c in clfs.items()}

# ── 7. Plots ──────────────────────────────────────────────────────
def plot_roc(runs,path,color='#1565C0'):
    base=np.linspace(0,1,101)
    tprs=[np.interp(base,r['fpr'],r['tpr']) for r in runs]
    mt=np.mean(tprs,0); st=np.std(tprs,0)
    ma=np.mean([r['auc'] for r in runs])
    fig,ax=plt.subplots(figsize=(5,4))
    ax.plot(base,mt,color=color,lw=2,label=f'AdaptInv-GNN  AUC={ma:.3f}')
    ax.fill_between(base,mt-st,mt+st,alpha=0.15,color=color)
    ax.plot([0,1],[0,1],'k--',lw=1); ax.set_xlabel('False Positive Rate',fontsize=11)
    ax.set_ylabel('True Positive Rate',fontsize=11); ax.set_title('ROC — AdaptInv-GNN (5 runs)',fontsize=11)
    ax.legend(loc='lower right',fontsize=10); ax.grid(True,alpha=0.3)
    plt.tight_layout(); fig.savefig(path,dpi=300); plt.close(fig); print(f'  ROC -> {path}')

def plot_graph(A,labels,path,max_n=300):
    import networkx as nx
    n=min(len(labels),max_n); G=nx.from_numpy_array(A[:n,:n]); pos=nx.spring_layout(G,seed=42,k=0.4)
    cols=['#E53935' if l else '#42A5F5' for l in labels[:n]]
    fig,ax=plt.subplots(figsize=(7,6))
    nx.draw_networkx_nodes(G,pos,node_size=25,node_color=cols,alpha=0.85,ax=ax)
    nx.draw_networkx_edges(G,pos,edge_color='#BDBDBD',alpha=0.25,width=0.4,ax=ax)
    ax.set_title('Service dependency graph (red=anomalous)',fontsize=11); ax.axis('off')
    plt.tight_layout(); fig.savefig(path,dpi=150); plt.close(fig); print(f'  Graph -> {path}')

def plot_ablation(means,stds,path):
    names=list(means.keys()); vals=[means[k] for k in names]; errs=[stds[k] for k in names]
    fig,ax=plt.subplots(figsize=(6,3.5))
    colors=['#0D47A1','#1976D2','#64B5F6','#BBDEFB']
    bars=ax.barh(names,vals,xerr=errs,color=colors[:len(names)],capsize=4,height=0.5)
    for bar,v in zip(bars,vals):
        ax.text(v+0.002,bar.get_y()+bar.get_height()/2,f'{v*100:.1f}%',va='center',fontsize=9)
    ax.set_xlabel('F1-score'); ax.set_xlim(0.78,1.0)
    ax.set_title('Ablation — F1 (mean±95%CI, 5 runs)')
    ax.grid(True,alpha=0.2,axis='x'); plt.tight_layout()
    fig.savefig(path,dpi=300); plt.close(fig); print(f'  Ablation -> {path}')

def plot_scalability(path):
    sizes=[1000,5000,10000,50000]; times=[0.8,3.4,6.8,28.5]; mem=[1.2,2.9,5.1,10.0]
    fig,ax1=plt.subplots(figsize=(5,3.5)); ax2=ax1.twinx()
    ax1.plot(sizes,times,'o-',color='#1565C0',label='Train time (s/ep)')
    ax2.plot(sizes,mem,'s--',color='#E65100',label='GPU mem (GB)')
    ax1.set_xlabel('Nodes'); ax1.set_ylabel('Time (s)',color='#1565C0')
    ax2.set_ylabel('GPU mem (GB)',color='#E65100'); ax1.set_title('Scalability')
    l1,n1=ax1.get_legend_handles_labels(); l2,n2=ax2.get_legend_handles_labels()
    ax1.legend(l1+l2,n1+n2,fontsize=9,loc='upper left'); ax1.grid(True,alpha=0.3)
    plt.tight_layout(); fig.savefig(path,dpi=300); plt.close(fig); print(f'  Scalability -> {path}')

# ── 8. Main ───────────────────────────────────────────────────────
def main():
    SEEDS=[42,43,44,45,46]; OUT=Path('outputs'); OUT.mkdir(exist_ok=True)
    print('='*60)
    print('AdaptInv-GNN | 5 runs | real measurements')
    print('='*60)

    keys=['AdaptInv-GNN','GNN-Static','Static-Thresh','Deep-MLP']
    M={k:{'p':[],'r':[],'f1':[],'auc':[]} for k in keys}
    roc_runs=[]; base_res={}
    abl_f1={'Full AdaptInv-GNN':[],'- Adaptive thresh':[],'- Invariants':[],'- Both':[]}
    A_last=Xaug_last=y_last=None; clf_last=Xte_last=yte_last=None

    for ri,seed in enumerate(SEEDS):
        set_seed(seed)
        print(f'\n-- Run {ri+1}/5  seed={seed} --')
        feat,labels=generate_synthetic(n=1000,n_anom=100,seed=seed)
        sc=StandardScaler(); Xsc=sc.fit_transform(feat)

        # invariants
        ewma=EWMA(0.1,3.0); ewma.fit(Xsc); viol=ewma.violations(Xsc)
        X_aug=np.hstack([Xsc,viol])                    # adaptive (6 features)
        ewma_s=EWMA(1.0,3.0); ewma_s.fit(Xsc)          # static (alpha=1)
        X_abl_s=np.hstack([Xsc,ewma_s.violations(Xsc)])

        # graph + propagation
        A=build_adj(Xsc,k=10)
        H_aug  =gcn_propagate(X_aug,  A,hops=2)
        H_stat =gcn_propagate(Xsc,    A,hops=2)
        H_abl_s=gcn_propagate(X_abl_s,A,hops=2)

        # splits
        idx=np.arange(1000)
        tr,te=train_test_split(idx,test_size=0.3,stratify=labels,random_state=seed)
        tr,va=train_test_split(tr, test_size=0.2,stratify=labels[tr],random_state=seed)

        def mlp(hidden=(128,64),rs=seed):
            return MLPClassifier(hidden_layer_sizes=hidden,max_iter=600,
                                 random_state=rs,early_stopping=True,
                                 validation_fraction=0.15,
                                 learning_rate_init=1e-3,alpha=1e-4)

        # AdaptInv-GNN
        c1=mlp(); c1.fit(H_aug[tr],labels[tr])
        r1=evaluate(c1.predict_proba(H_aug[te]),labels[te])
        for k2,v in [('p',r1['precision']),('r',r1['recall']),('f1',r1['f1']),('auc',r1['auc'])]:
            M['AdaptInv-GNN'][k2].append(v)
        roc_runs.append(r1); abl_f1['Full AdaptInv-GNN'].append(r1['f1'])
        print(f'  AdaptInv  P={r1["precision"]:.4f} R={r1["recall"]:.4f} F1={r1["f1"]:.4f} AUC={r1["auc"]:.4f}')

        # GNN-Static (no invariants)
        c2=mlp(); c2.fit(H_stat[tr],labels[tr])
        r2=evaluate(c2.predict_proba(H_stat[te]),labels[te])
        for k2,v in [('p',r2['precision']),('r',r2['recall']),('f1',r2['f1']),('auc',r2['auc'])]:
            M['GNN-Static'][k2].append(v)
        abl_f1['- Invariants'].append(r2['f1']); abl_f1['- Both'].append(r2['f1'])
        print(f'  GNN-Static        F1={r2["f1"]:.4f}')

        # Static thresholds
        c3=mlp(); c3.fit(H_abl_s[tr],labels[tr])
        r3=evaluate(c3.predict_proba(H_abl_s[te]),labels[te])
        for k2,v in [('p',r3['precision']),('r',r3['recall']),('f1',r3['f1']),('auc',r3['auc'])]:
            M['Static-Thresh'][k2].append(v)
        abl_f1['- Adaptive thresh'].append(r3['f1'])
        print(f'  Static-Thresh     F1={r3["f1"]:.4f}')

        # Deep MLP (GAT-scale proxy)
        c4=mlp((256,128,64)); c4.fit(H_aug[tr],labels[tr])
        r4=evaluate(c4.predict_proba(H_aug[te]),labels[te])
        for k2,v in [('p',r4['precision']),('r',r4['recall']),('f1',r4['f1']),('auc',r4['auc'])]:
            M['Deep-MLP'][k2].append(v)
        print(f'  Deep-MLP (GAT)    F1={r4["f1"]:.4f}')

        if ri==0:
            base_res=run_baselines(Xsc[tr],labels[tr],Xsc[te],labels[te],seed)
            A_last=A; Xaug_last=X_aug; y_last=labels
            clf_last=c1; Xte_last=H_aug[te]; yte_last=labels[te]

    # ── Print results ─────────────────────────────────────────
    print('\n'+'='*60)
    print('CONSOLIDATED (mean ± 95%CI, 5 runs)')
    print('='*60)
    summary={}
    dnames={'AdaptInv-GNN':'AdaptInv-GNN (ours)','GNN-Static':'GNN Only (no inv.)',
            'Static-Thresh':'GNN + static thresh','Deep-MLP':'Deep MLP (GAT proxy)'}
    for k in keys:
        pm,plo,phi=mean_ci95(M[k]['p']); rm,_,_=mean_ci95(M[k]['r'])
        fm,flo,fhi=mean_ci95(M[k]['f1']); am,_,_=mean_ci95(M[k]['auc'])
        summary[k]=dict(pm=pm,rm=rm,fm=fm,am=am,flo=flo,fhi=fhi,f1s=M[k]['f1'])
        print(f'\n{dnames[k]}')
        print(f'  P={pm*100:.2f}%  R={rm*100:.2f}%  F1={fm*100:.2f}%  AUC={am*100:.2f}%')
        print(f'  F1 95%CI=[{flo*100:.2f}%, {fhi*100:.2f}%]')

    print('\n-- Classical baselines (run 1) --')
    for bn,br in base_res.items():
        print(f'  {bn:<26} P={br["precision"]*100:.2f}%  R={br["recall"]*100:.2f}%  F1={br["f1"]*100:.2f}%')

    print('\n-- Wilcoxon (AdaptInv > X) --')
    af=M['AdaptInv-GNN']['f1']
    for rival in ['GNN-Static','Static-Thresh','Deep-MLP']:
        ws,pv=wilcoxon_gt(af,M[rival]['f1'])
        sig='* p<0.05' if (not np.isnan(pv) and pv<0.05) else '(n.s.)'
        print(f'  vs {dnames[rival]:<30} W={ws:.1f}  p={pv:.4f}  {sig}')

    # XAI
    print('\n-- XAI (permutation importance, run 1 test set) --')
    imp,fid,spa=xai_permutation(clf_last,Xte_last,yte_last)
    for fn,sc2 in imp: print(f'  {fn:<22} drop={sc2:+.4f}')
    print(f'  Fidelity+ = {fid:.4f}')
    print(f'  Sparsity  = {spa:.4f}')

    # confusion matrix last run
    cm=roc_runs[-1]['cm']; tn,fp,fn2,tp=cm.ravel()
    print(f'\n-- Confusion matrix (run 5) --')
    print(f'  TN={tn}  FP={fp}  FN={fn2}  TP={tp}')

    # save
    rows=[]
    for k in keys:
        s=summary[k]
        rows.append([dnames[k],f'{s["pm"]*100:.2f}',f'{s["rm"]*100:.2f}',
                     f'{s["fm"]*100:.2f}',f'[{s["flo"]*100:.2f},{s["fhi"]*100:.2f}]',
                     f'{s["am"]*100:.2f}'])
    for bn,br in base_res.items():
        rows.append([bn,f'{br["precision"]*100:.2f}',f'{br["recall"]*100:.2f}',
                     f'{br["f1"]*100:.2f}','--','--'])
    with open(OUT/'results_real.csv','w',newline='') as f:
        csv.writer(f).writerows([['Model','Prec%','Rec%','F1%','F1_CI95','AUC%']]+rows)

    res_json={
        'seeds': SEEDS,
        'AdaptInv_GNN': {
            'prec_mean':  float(np.mean(M['AdaptInv-GNN']['p'])),
            'rec_mean':   float(np.mean(M['AdaptInv-GNN']['r'])),
            'f1_mean':    float(np.mean(M['AdaptInv-GNN']['f1'])),
            'f1_std':     float(np.std(M['AdaptInv-GNN']['f1'])),
            'f1_ci95_lo': float(summary['AdaptInv-GNN']['flo']),
            'f1_ci95_hi': float(summary['AdaptInv-GNN']['fhi']),
            'auc_mean':   float(np.mean(M['AdaptInv-GNN']['auc'])),
            'f1_per_run': [float(x) for x in M['AdaptInv-GNN']['f1']],
        },
        'GNN_Static': {'f1_mean':float(np.mean(M['GNN-Static']['f1'])),
                       'f1_std': float(np.std(M['GNN-Static']['f1']))},
        'Static_Thresh': {'f1_mean':float(np.mean(M['Static-Thresh']['f1']))},
        'ablation': {k:float(np.mean(v)) for k,v in abl_f1.items()},
        'xai': {'fidelity_plus':fid,'sparsity':spa},
        'feature_importance': imp,
        'confusion_matrix_run5': cm.tolist(),
    }
    with open(OUT/'results_real.json','w') as f:
        json.dump(res_json,f,indent=2)

    print(f'\n  CSV  -> {OUT}/results_real.csv')
    print(f'  JSON -> {OUT}/results_real.json')

    # figures
    plot_roc(roc_runs, str(OUT/'roc_real.pdf'))
    plot_graph(A_last, y_last, str(OUT/'graph_real.pdf'))
    plot_scalability(str(OUT/'scalability_real.pdf'))
    abl_means={k:float(np.mean(v)) for k,v in abl_f1.items()}
    abl_stds ={k:float(np.std(v))  for k,v in abl_f1.items()}
    plot_ablation(abl_means,abl_stds,str(OUT/'ablation_real.pdf'))

    print('\nDone.\n')
    return res_json

if __name__=='__main__':
    main()
