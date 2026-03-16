"""
AdaptInv-GNN — Final experiment (memory-safe, sparse GCN)
==========================================================
Dataset 1 : UNSW-NB15 — REAL network IDS dataset
            Moustafa & Slay, IEEE MilCIS 2015
            175 341 records, 42 features, 9 attack categories
            Stratified sample of 5 000 records (68% attack)
Dataset 2 : Synthetic microservices — controlled baseline
            1 000 services, 3 invariant features, 10% anomaly

10 independent runs × 2 datasets
GCN propagation uses sparse matrices — memory safe
"""
import json, csv, warnings, random, time
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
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

OUT = Path("outputs"); OUT.mkdir(exist_ok=True)
def set_seed(s): random.seed(s); np.random.seed(s)

# ─────────────────────────────────────────────────────────────
# 1.  Dataset loaders
# ─────────────────────────────────────────────────────────────

def load_unsw_nb15(csv_path="datasets/UNSW_NB15_training-set.csv",
                   n_sample=5000, seed=42):
    df       = pd.read_csv(csv_path)
    cat_cols = ['proto','service','state']
    drop_cols= ['id','attack_cat','label']
    feat_cols= [c for c in df.columns if c not in drop_cols]
    df_feat  = df[feat_cols].copy()
    for c in cat_cols:
        le = LabelEncoder()
        df_feat[c] = le.fit_transform(df_feat[c].astype(str))
    X = df_feat.values.astype(float)
    y = df['label'].values.astype(int)
    rng   = np.random.default_rng(seed)
    idx0  = np.where(y==0)[0]; idx1 = np.where(y==1)[0]
    ratio = len(idx1)/len(y)
    n1    = int(n_sample*ratio); n0 = n_sample-n1
    s0 = rng.choice(idx0, min(n0,len(idx0)), replace=False)
    s1 = rng.choice(idx1, min(n1,len(idx1)), replace=False)
    idx = np.concatenate([s0,s1]); rng.shuffle(idx)
    print(f"  UNSW-NB15: {len(idx)} records "
          f"(normal={len(s0)}, attack={len(s1)}, "
          f"ratio={len(s1)/len(idx)*100:.1f}%)")
    return X[idx], y[idx], feat_cols, "UNSW-NB15 (real IDS)"

def gen_synthetic(seed=42):
    rng = np.random.default_rng(seed)
    n, n_anom = 1000, 100; nn = n-n_anom
    nr = rng.integers(50,151,nn)
    ns = np.clip(nr-rng.integers(0,20,nn),1,None)
    nd = rng.uniform(5,25,nn)
    ar = rng.integers(20,61,n_anom)
    as_= np.clip((ar*rng.uniform(0.2,0.7,n_anom)).astype(int),1,None)
    ad = rng.uniform(20,50,n_anom)
    req=np.concatenate([nr,ar]); suc=np.concatenate([ns,as_])
    dly=np.concatenate([nd,ad]); lbl=np.array([0]*nn+[1]*n_anom)
    I1=np.clip(suc/(req+1e-8),0,1); I2=rng.uniform(0.1,1.0,n)
    I3=1.0/(dly+1e-8)
    return np.column_stack([I1,I2,I3]), lbl, \
           ['success_rate','centrality','inv_delay'], "Synthetic microsvcs"

# ─────────────────────────────────────────────────────────────
# 2.  Sparse GCN components
# ─────────────────────────────────────────────────────────────

class EWMA:
    def __init__(self, alpha=0.1, beta=3.0):
        self.alpha=alpha; self.beta=beta
    def fit(self, X):
        self.mu=X.mean(0); self.s=X.var(0)+1e-8
    def violations(self, X):
        return np.maximum(0,
            np.abs(X-self.mu)/(np.sqrt(self.s)+1e-8)-self.beta)

def build_sparse_adj(X, k=10):
    """Build sparse symmetrised k-NN adjacency — never forms n×n dense matrix."""
    n     = X.shape[0]
    k_eff = min(k, n-1)
    g     = kneighbors_graph(X, n_neighbors=k_eff, include_self=False)
    A     = g + g.T; A.data[:] = 1          # symmetrise
    A     = A + sp.eye(n)                   # self-loops
    D     = np.array(A.sum(1)).flatten()**-0.5
    return sp.diags(D) @ A @ sp.diags(D)    # Â

def gcn_propagate_sparse(X, A_hat, hops=2):
    """2-hop propagation using sparse Â — O(|E|·d) memory."""
    H = X.copy()
    for _ in range(hops):
        H = A_hat @ H
    return H

def evaluate(proba, y):
    preds = proba.argmax(1)
    p,r,f,_ = precision_recall_fscore_support(
        y, preds, average='binary', zero_division=0)
    fpr,tpr,_ = roc_curve(y, proba[:,1])
    return dict(precision=p, recall=r, f1=f, auc=auc(fpr,tpr),
                fpr=fpr, tpr=tpr, cm=confusion_matrix(y,preds))

def mean_ci95(v):
    a=np.array(v); m=a.mean(); se=a.std(ddof=1)/np.sqrt(len(a))
    t=stats.t.ppf(0.975,df=len(a)-1)
    return float(m),float(m-t*se),float(m+t*se)

def wilcoxon_gt(a,b):
    if len(a)<6: return np.nan,np.nan
    try: s,p=stats.wilcoxon(a,b,alternative='greater'); return float(s),float(p)
    except: return np.nan,np.nan

def make_mlp(seed, hidden=(128,64)):
    return MLPClassifier(hidden_layer_sizes=hidden, max_iter=600,
                         random_state=seed, early_stopping=True,
                         validation_fraction=0.15, n_iter_no_change=20,
                         learning_rate_init=1e-3, alpha=1e-4)

def run_baselines(Xtr,ytr,Xte,yte,seed):
    clfs={'Logistic Regression':LogisticRegression(max_iter=500,random_state=seed),
          'Decision Tree':      DecisionTreeClassifier(max_depth=8,random_state=seed),
          'SVM (RBF)':          SVC(kernel='rbf',probability=True,random_state=seed),
          'MLP (flat)':         MLPClassifier((64,32),max_iter=400,random_state=seed,
                                              early_stopping=True),
          'RF (flat)':          RandomForestClassifier(100,random_state=seed)}
    return {n:evaluate(c.fit(Xtr,ytr).predict_proba(Xte),yte)
            for n,c in clfs.items()}

def xai_permutation(clf, Xte, yte, feat_names):
    base=evaluate(clf.predict_proba(Xte),yte)['f1']
    res=[]
    for j in range(min(Xte.shape[1],30)):
        Xp=Xte.copy(); Xp[:,j]=np.random.permutation(Xp[:,j])
        drop=base-evaluate(clf.predict_proba(Xp),yte)['f1']
        res.append((feat_names[j] if j<len(feat_names) else f'f{j}', float(drop)))
    return sorted(res,key=lambda x:-x[1])[:5]

# ─────────────────────────────────────────────────────────────
# 3.  Single-dataset experiment (10 runs)
# ─────────────────────────────────────────────────────────────

def run_dataset(X_full, y_full, feat_names, dname, n_runs=10, k_nn=10):
    seeds=list(range(42,42+n_runs)); n=len(y_full)
    print(f"\n{'='*60}")
    print(f"Dataset : {dname}")
    print(f"Samples : {n}  |  Anomalies: {y_full.sum()} ({y_full.mean()*100:.1f}%)")
    print(f"Features: {X_full.shape[1]}  |  Runs: {n_runs}")
    print(f"{'='*60}")

    M={m:{'p':[],'r':[],'f1':[],'auc':[]}
       for m in ['AdaptInv','GNN-Static','Static-Thresh','Deep-MLP']}
    roc_runs=[]; base_res={}
    abl={'Full AdaptInv':[],'- Adaptive thresh':[],'- Invariants':[],'- Both':[]}
    clf_last=Xte_last=yte_last=fn_last=A_sp=None

    for ri,seed in enumerate(seeds):
        set_seed(seed)
        sc   = StandardScaler(); Xsc = sc.fit_transform(X_full)

        # Adaptive invariants
        ewma=EWMA(0.1,3.0); ewma.fit(Xsc); viol=ewma.violations(Xsc)
        Xaug=np.hstack([Xsc,viol])

        # Static threshold (alpha=1)
        ewma_s=EWMA(1.0,3.0); ewma_s.fit(Xsc)
        Xabl_s=np.hstack([Xsc,ewma_s.violations(Xsc)])

        # Sparse adjacency (built once per run on full data)
        A_hat=build_sparse_adj(Xsc, k=min(k_nn, n//10))

        # GCN propagation (sparse)
        H_aug  = gcn_propagate_sparse(Xaug,  A_hat)
        H_stat = gcn_propagate_sparse(Xsc,   A_hat)
        H_abl  = gcn_propagate_sparse(Xabl_s,A_hat)

        idx=np.arange(n)
        tr,te=train_test_split(idx,test_size=0.3,stratify=y_full,random_state=seed)
        tr,va=train_test_split(tr, test_size=0.2,stratify=y_full[tr],random_state=seed)

        # AdaptInv
        c1=make_mlp(seed); c1.fit(H_aug[tr],y_full[tr])
        r1=evaluate(c1.predict_proba(H_aug[te]),y_full[te])
        for k2,v in [('p',r1['precision']),('r',r1['recall']),
                     ('f1',r1['f1']),('auc',r1['auc'])]:
            M['AdaptInv'][k2].append(v)
        roc_runs.append(r1); abl['Full AdaptInv'].append(r1['f1'])

        # GNN-only
        c2=make_mlp(seed); c2.fit(H_stat[tr],y_full[tr])
        r2=evaluate(c2.predict_proba(H_stat[te]),y_full[te])
        for k2,v in [('p',r2['precision']),('r',r2['recall']),
                     ('f1',r2['f1']),('auc',r2['auc'])]:
            M['GNN-Static'][k2].append(v)
        abl['- Invariants'].append(r2['f1']); abl['- Both'].append(r2['f1'])

        # Static-Thresh
        c3=make_mlp(seed); c3.fit(H_abl[tr],y_full[tr])
        r3=evaluate(c3.predict_proba(H_abl[te]),y_full[te])
        for k2,v in [('p',r3['precision']),('r',r3['recall']),
                     ('f1',r3['f1']),('auc',r3['auc'])]:
            M['Static-Thresh'][k2].append(v)
        abl['- Adaptive thresh'].append(r3['f1'])

        # Deep-MLP
        c4=make_mlp(seed,(256,128,64)); c4.fit(H_aug[tr],y_full[tr])
        r4=evaluate(c4.predict_proba(H_aug[te]),y_full[te])
        for k2,v in [('p',r4['precision']),('r',r4['recall']),
                     ('f1',r4['f1']),('auc',r4['auc'])]:
            M['Deep-MLP'][k2].append(v)

        if ri==0:
            base_res=run_baselines(Xsc[tr],y_full[tr],Xsc[te],y_full[te],seed)
            clf_last=c1; Xte_last=H_aug[te]; yte_last=y_full[te]
            fn_last=list(feat_names)+[f'delta_{j}' for j in range(viol.shape[1])]
            A_sp=A_hat

        if (ri+1)%3==0 or ri==0:
            print(f"  run {ri+1:2d}  P={r1['precision']:.3f} R={r1['recall']:.3f} "
                  f"F1={r1['f1']:.3f} AUC={r1['auc']:.4f}")

    # Summary
    print(f"\n{'─'*60}")
    print(f"RESULTS — {dname} (mean ± 95%CI, {n_runs} runs)")
    print(f"{'─'*60}")
    summary={}
    dn={'AdaptInv':'AdaptInv-GNN (ours)','GNN-Static':'GNN Only (no inv.)',
        'Static-Thresh':'GNN+static thresh','Deep-MLP':'Deep MLP'}
    for m in ['AdaptInv','GNN-Static','Static-Thresh','Deep-MLP']:
        pm,_,_=mean_ci95(M[m]['p']); rm,_,_=mean_ci95(M[m]['r'])
        fm,flo,fhi=mean_ci95(M[m]['f1']); am,_,_=mean_ci95(M[m]['auc'])
        summary[m]=dict(pm=pm,rm=rm,fm=fm,am=am,flo=flo,fhi=fhi,f1s=M[m]['f1'])
        print(f"\n  {dn[m]}")
        print(f"    P={pm*100:.2f}%  R={rm*100:.2f}%  "
              f"F1={fm*100:.2f}%  AUC={am*100:.2f}%")
        print(f"    F1 95%CI=[{flo*100:.2f}%, {fhi*100:.2f}%]")

    print(f"\n  Baselines (run 1):")
    for bn,br in base_res.items():
        print(f"    {bn:<26} F1={br['f1']*100:.2f}%")

    print(f"\n  Wilcoxon (AdaptInv > X):")
    wilc={}
    for rival in ['GNN-Static','Static-Thresh','Deep-MLP']:
        ws,pv=wilcoxon_gt(M['AdaptInv']['f1'],M[rival]['f1'])
        sig='★ p<0.05' if (not np.isnan(pv) and pv<0.05) else '(n.s.)'
        print(f"    vs {dn[rival]:<28}  W={ws:.1f}  p={pv:.4f}  {sig}")
        wilc[rival]=dict(W=ws,p=pv)

    imp=xai_permutation(clf_last,Xte_last,yte_last,fn_last)
    print(f"\n  Feature importance (top 5):")
    for fn2,sc2 in imp:
        print(f"    {fn2:<26}  {sc2:+.4f}  {'█'*max(1,int(abs(sc2)*40))}")

    cm=roc_runs[-1]['cm']
    if cm.size==4:
        tn,fp,fn3,tp=cm.ravel()
        print(f"\n  Confusion matrix (run {n_runs}): TN={tn} FP={fp} FN={fn3} TP={tp}")

    return dict(name=dname,n=n,n_feat=X_full.shape[1],
                anomaly_ratio=float(y_full.mean()),
                summary=summary,baselines=base_res,wilcoxon=wilc,
                xai=imp,
                ablation={k:float(np.mean(v)) for k,v in abl.items()},
                abl_std={k:float(np.std(v)) for k,v in abl.items()},
                roc_runs=roc_runs,A_sp=A_sp,y=y_full,cm_last=cm.tolist())

# ─────────────────────────────────────────────────────────────
# 4.  Plotting
# ─────────────────────────────────────────────────────────────

def plot_roc(results,path):
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    colors=['#1565C0','#AD1457']
    for ax,res,col in zip(axes,results,colors):
        base=np.linspace(0,1,101)
        tprs=[np.interp(base,r['fpr'],r['tpr']) for r in res['roc_runs']]
        mt=np.mean(tprs,0); st=np.std(tprs,0)
        ma=np.mean([r['auc'] for r in res['roc_runs']])
        ax.plot(base,mt,color=col,lw=2,label=f'AUC={ma:.3f}')
        ax.fill_between(base,mt-st,mt+st,alpha=0.15,color=col)
        ax.plot([0,1],[0,1],'k--',lw=0.8)
        ax.set_title(res['name'],fontsize=11)
        ax.set_xlabel('FPR',fontsize=10); ax.set_ylabel('TPR',fontsize=10)
        ax.legend(fontsize=9); ax.grid(True,alpha=0.3)
    plt.suptitle('ROC — AdaptInv-GNN (10 independent runs)',fontsize=12)
    plt.tight_layout(); fig.savefig(path,dpi=300); plt.close(fig)
    print(f"  ROC → {path}")

def plot_f1(results,path):
    dn={'AdaptInv':'AdaptInv','GNN-Static':'GNN-only',
        'Static-Thresh':'Static-T','Deep-MLP':'Deep MLP'}
    colors=['#1565C0','#E65100','#43A047','#8E24AA']
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,res in zip(axes,results):
        s=res['summary']; ms=list(s.keys())
        means=[s[m]['fm']*100 for m in ms]
        errs=[(s[m]['fm']-s[m]['flo'])*100 for m in ms]
        bars=ax.bar(np.arange(len(ms)),means,yerr=errs,
                    color=colors[:len(ms)],capsize=5,width=0.6,edgecolor='white')
        for bar,v in zip(bars,means):
            ax.text(bar.get_x()+bar.get_width()/2,v+0.3,
                    f'{v:.1f}',ha='center',va='bottom',fontsize=8)
        ax.set_xticks(np.arange(len(ms)))
        ax.set_xticklabels([dn.get(m,m) for m in ms],fontsize=8,rotation=15)
        ax.set_ylabel('F1 (%)',fontsize=10)
        ax.set_ylim(max(0,min(means)-15),103)
        ax.set_title(res['name'],fontsize=11)
        ax.grid(True,alpha=0.3,axis='y')
    plt.suptitle('F1-score (mean ± 95%CI, 10 runs)',fontsize=12)
    plt.tight_layout(); fig.savefig(path,dpi=300); plt.close(fig)
    print(f"  F1  → {path}")

def plot_xai(results,path):
    colors=['#1565C0','#AD1457']
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,res,col in zip(axes,results,colors):
        imp=res['xai']
        names=[x[0][:20] for x in imp]; vals=[max(0,x[1]) for x in imp]
        ax.barh(np.arange(len(names)),vals,color=col,alpha=0.85)
        ax.set_yticks(np.arange(len(names))); ax.set_yticklabels(names,fontsize=9)
        ax.set_xlabel('F1 drop',fontsize=9); ax.set_title(res['name'],fontsize=11)
        ax.grid(True,alpha=0.3,axis='x'); ax.invert_yaxis()
    plt.suptitle('Feature importance (permutation, top 5)',fontsize=12)
    plt.tight_layout(); fig.savefig(path,dpi=300); plt.close(fig)
    print(f"  XAI → {path}")

def plot_ablation(results,path):
    colors=['#0D47A1','#1976D2','#64B5F6','#BBDEFB']
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,res in zip(axes,results):
        abl=res['ablation']; std=res['abl_std']
        names=list(abl.keys()); vals=[abl[k]*100 for k in names]
        errs=[std[k]*100 for k in names]
        bars=ax.barh(names,vals,xerr=errs,color=colors[:len(names)],capsize=4,height=0.5)
        for bar,v in zip(bars,vals):
            ax.text(v+0.2,bar.get_y()+bar.get_height()/2,
                    f'{v:.1f}%',va='center',fontsize=9)
        ax.set_xlabel('F1 (%)',fontsize=9); ax.set_xlim(max(0,min(vals)-12),103)
        ax.set_title(res['name'],fontsize=11); ax.grid(True,alpha=0.2,axis='x')
    plt.suptitle('Ablation study (mean ± 95%CI, 10 runs)',fontsize=12)
    plt.tight_layout(); fig.savefig(path,dpi=300); plt.close(fig)
    print(f"  Abl → {path}")

# ─────────────────────────────────────────────────────────────
# 5.  Main
# ─────────────────────────────────────────────────────────────

def main():
    t0=time.time()
    print("AdaptInv-GNN | UNSW-NB15 (real) + Synthetic | 10 runs")

    unsw_X,unsw_y,unsw_fn,unsw_name=load_unsw_nb15(
        "datasets/UNSW_NB15_training-set.csv",n_sample=5000,seed=0)
    sy_X,sy_y,sy_fn,sy_name=gen_synthetic(seed=0)

    all_res=[]
    for X,y,fn,name in [(unsw_X,unsw_y,unsw_fn,unsw_name),
                         (sy_X,  sy_y,  sy_fn,  sy_name)]:
        res=run_dataset(X,y,fn,name,n_runs=10,k_nn=10)
        all_res.append(res)

    plot_roc(all_res,      str(OUT/'roc_final.pdf'))
    plot_f1(all_res,       str(OUT/'f1_final.pdf'))
    plot_xai(all_res,      str(OUT/'xai_final.pdf'))
    plot_ablation(all_res, str(OUT/'ablation_final.pdf'))

    # JSON + CSV
    out_json={}
    for res in all_res:
        s=res['summary']
        out_json[res['name']]={
            'n_samples':res['n'],'n_features':res['n_feat'],
            'anomaly_pct':round(res['anomaly_ratio']*100,1),
            'AdaptInv_GNN':{
                'prec': round(s['AdaptInv']['pm']*100,2),
                'rec':  round(s['AdaptInv']['rm']*100,2),
                'f1':   round(s['AdaptInv']['fm']*100,2),
                'f1_lo':round(s['AdaptInv']['flo']*100,2),
                'f1_hi':round(s['AdaptInv']['fhi']*100,2),
                'auc':  round(s['AdaptInv']['am']*100,2),
                'f1_runs':[round(x*100,2) for x in s['AdaptInv']['f1s']],
            },
            'GNN_only':{'f1':round(s['GNN-Static']['fm']*100,2),
                        'delta_pp':round((s['AdaptInv']['fm']-s['GNN-Static']['fm'])*100,2)},
            'wilcoxon':{k:{'W':v['W'],'p':v['p']} for k,v in res['wilcoxon'].items()},
            'top_feature':res['xai'][0][0] if res['xai'] else 'N/A',
            'ablation':res['ablation'],
        }
    with open(OUT/'results_final.json','w') as f:
        json.dump(out_json,f,indent=2,default=str)

    rows=[['Dataset','Model','Prec%','Rec%','F1%','F1_lo','F1_hi','AUC%']]
    dn={'AdaptInv':'AdaptInv-GNN','GNN-Static':'GNN Only',
        'Static-Thresh':'GNN+Static','Deep-MLP':'Deep MLP'}
    for res in all_res:
        s=res['summary']
        for m in ['AdaptInv','GNN-Static','Static-Thresh','Deep-MLP']:
            rows.append([res['name'],dn[m],
                         f"{s[m]['pm']*100:.2f}",f"{s[m]['rm']*100:.2f}",
                         f"{s[m]['fm']*100:.2f}",
                         f"{s[m]['flo']*100:.2f}",f"{s[m]['fhi']*100:.2f}",
                         f"{s[m]['am']*100:.2f}"])
    with open(OUT/'results_final.csv','w',newline='') as f:
        csv.writer(f).writerows(rows)

    print(f"\n  JSON → {OUT}/results_final.json")
    print(f"  CSV  → {OUT}/results_final.csv")
    print(f"\nTotal time: {time.time()-t0:.0f}s")

    print(f"\n{'='*60}\nFINAL SUMMARY\n{'='*60}")
    for res in all_res:
        s=res['summary']
        fm=s['AdaptInv']['fm']*100; gs=s['GNN-Static']['fm']*100
        lo=s['AdaptInv']['flo']*100; hi=s['AdaptInv']['fhi']*100
        am=s['AdaptInv']['am']*100
        pv=res['wilcoxon'].get('GNN-Static',{}).get('p',float('nan'))
        sig='★ p<0.05' if (not np.isnan(pv) and pv<0.05) else 'n.s.'
        print(f"\n  {res['name']}")
        print(f"  F1={fm:.2f}%  CI=[{lo:.2f},{hi:.2f}]  AUC={am:.2f}%")
        print(f"  vs GNN-only: Δ={fm-gs:+.2f}pp  p={pv:.4f}  {sig}")
    print()

if __name__=='__main__':
    main()
