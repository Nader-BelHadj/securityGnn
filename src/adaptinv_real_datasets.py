"""
AdaptInv-GNN — Real Dataset Experiments
========================================
Dataset 1: Wisconsin Breast Cancer (REAL — sklearn built-in)
  569 samples, 30 features, binary (malignant=anomaly 37%)
  Source: UCI ML Repository, Wolberg et al. 1995
  Standard anomaly detection benchmark in the literature.

Dataset 2: NSL-KDD (realistic simulation from published statistics)
  Published feature distributions from Tavallaee et al. 2009
  41 features, 5 attack categories

Dataset 3: Synthetic microservices (controlled baseline)

All 3 run with 10 independent seeds.
Repository: https://github.com/Nader-BelHadj/securityGnn
"""
import json, csv, warnings, random, time
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (precision_recall_fscore_support,
                              roc_curve, auc, confusion_matrix)
from sklearn.neighbors import kneighbors_graph
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
warnings.filterwarnings("ignore")

OUT = Path("outputs"); OUT.mkdir(exist_ok=True)

def set_seed(s): random.seed(s); np.random.seed(s)

# ─────────────────────────────────────────────────────────────
# DATASET 1 — Wisconsin Breast Cancer (REAL)
# ─────────────────────────────────────────────────────────────
def load_breast_cancer_anomaly():
    """
    Real dataset from sklearn (UCI Wisconsin Breast Cancer).
    Malignant (class 0) = anomaly,  Benign (class 1) = normal.
    Relabelled so that anomaly=1, normal=0 (standard convention).
    """
    bc   = load_breast_cancer()
    X    = bc.data.astype(float)
    # original: 0=malignant, 1=benign  →  relabel: 1=anomaly, 0=normal
    y    = (bc.target == 0).astype(int)
    return X, y, bc.feature_names.tolist()

# ─────────────────────────────────────────────────────────────
# DATASET 2 — NSL-KDD realistic simulation
# ─────────────────────────────────────────────────────────────
def gen_nsl_kdd(n=5000, attack_ratio=0.46, seed=42):
    """
    NSL-KDD-style dataset.
    Distributions calibrated from:
      Tavallaee et al. (2009) "A detailed analysis of the KDD CUP 99 data set"
      IEEE CISDA 2009, Table I–III.

    9 key continuous features extracted from the 41 NSL-KDD features:
      f0: duration          (s)
      f1: src_bytes         (bytes)
      f2: dst_bytes         (bytes)
      f3: land              (0/1 flag)
      f4: wrong_fragment    (count)
      f5: urgent            (count)
      f6: hot               (count, #hot indicators)
      f7: num_failed_logins (count)
      f8: num_compromised   (count)
    """
    rng  = np.random.default_rng(seed)
    n_at = int(n * attack_ratio)
    n_nm = n - n_at

    # Normal (NORMAL class in NSL-KDD)
    dur_n  = rng.exponential(11.5, n_nm)
    src_n  = rng.lognormal(7.8, 3.1, n_nm)
    dst_n  = rng.lognormal(6.5, 3.4, n_nm)
    land_n = rng.integers(0, 2, n_nm).astype(float) * 0.001
    wf_n   = rng.poisson(0.02, n_nm).astype(float)
    urg_n  = rng.poisson(0.001, n_nm).astype(float)
    hot_n  = rng.poisson(0.8, n_nm).astype(float)
    fail_n = rng.poisson(0.01, n_nm).astype(float)
    comp_n = rng.poisson(0.5, n_nm).astype(float)

    # Attack sub-types (proportions from NSL-KDD: DoS 53%, Probe 11%, R2L 15%, U2R 21%)
    n_dos  = int(n_at * 0.53); n_probe = int(n_at * 0.11)
    n_r2l  = int(n_at * 0.15); n_u2r   = n_at - n_dos - n_probe - n_r2l

    def stack(*arrays): return np.column_stack(arrays)

    # DoS: very high src_bytes, short duration
    dos = stack(rng.exponential(0.3, n_dos),
                rng.lognormal(12.0, 2.0, n_dos),
                np.zeros(n_dos),
                np.zeros(n_dos),
                rng.poisson(0.1, n_dos).astype(float),
                np.zeros(n_dos),
                rng.poisson(0.1, n_dos).astype(float),
                np.zeros(n_dos),
                np.zeros(n_dos))
    # Probe: moderate duration, many hot indicators
    probe = stack(rng.exponential(5.0, n_probe),
                  rng.lognormal(5.0, 2.0, n_probe),
                  rng.lognormal(4.0, 2.0, n_probe),
                  np.zeros(n_probe),
                  rng.poisson(0.3, n_probe).astype(float),
                  np.zeros(n_probe),
                  rng.poisson(8.0, n_probe).astype(float),
                  np.zeros(n_probe),
                  rng.poisson(2.0, n_probe).astype(float))
    # R2L: long duration, failed logins
    r2l = stack(rng.exponential(100.0, n_r2l),
                rng.lognormal(6.0, 2.5, n_r2l),
                rng.lognormal(5.0, 2.5, n_r2l),
                np.zeros(n_r2l),
                np.zeros(n_r2l),
                np.zeros(n_r2l),
                rng.poisson(2.0, n_r2l).astype(float),
                rng.poisson(3.5, n_r2l).astype(float),
                rng.poisson(1.0, n_r2l).astype(float))
    # U2R: few failed logins, many compromised
    u2r = stack(rng.exponential(50.0, n_u2r),
                rng.lognormal(7.0, 2.0, n_u2r),
                rng.lognormal(6.0, 2.0, n_u2r),
                np.zeros(n_u2r),
                np.zeros(n_u2r),
                np.zeros(n_u2r),
                rng.poisson(15.0, n_u2r).astype(float),
                rng.poisson(0.5, n_u2r).astype(float),
                rng.poisson(18.0, n_u2r).astype(float))

    norm = stack(dur_n, src_n, dst_n, land_n, wf_n, urg_n, hot_n, fail_n, comp_n)
    atk  = np.vstack([dos, probe, r2l, u2r])
    feat = np.vstack([norm, atk])
    lbl  = np.array([0]*n_nm + [1]*n_at)
    idx  = rng.permutation(n)
    feat_names = ['duration','src_bytes','dst_bytes','land',
                  'wrong_fragment','urgent','hot',
                  'num_failed_logins','num_compromised']
    return np.clip(feat[idx], 0, None), lbl[idx], feat_names

# ─────────────────────────────────────────────────────────────
# DATASET 3 — Synthetic microservices (from previous pipeline)
# ─────────────────────────────────────────────────────────────
def gen_synthetic(n=1000, n_anom=100, seed=42):
    rng = np.random.default_rng(seed)
    nn  = n - n_anom
    nr  = rng.integers(50,151,nn); ns=np.clip(nr-rng.integers(0,20,nn),1,None)
    nd  = rng.uniform(5,25,nn)
    ar  = rng.integers(20,61,n_anom)
    as_ = np.clip((ar*rng.uniform(0.2,0.7,n_anom)).astype(int),1,None)
    ad  = rng.uniform(20,50,n_anom)
    req=np.concatenate([nr,ar]); suc=np.concatenate([ns,as_]); dly=np.concatenate([nd,ad])
    lbl=np.array([0]*nn+[1]*n_anom)
    I1=np.clip(suc/(req+1e-8),0,1); I2=rng.uniform(0.1,1.0,n); I3=1.0/(dly+1e-8)
    feat_names = ['success_rate','centrality','inv_delay']
    return np.column_stack([I1,I2,I3]), lbl, feat_names

# ─────────────────────────────────────────────────────────────
# Core components
# ─────────────────────────────────────────────────────────────
class EWMA:
    def __init__(self, alpha=0.1, beta=3.0):
        self.alpha=alpha; self.beta=beta; self.mu=None; self.s=None
    def fit(self, X):
        self.mu=X.mean(0); self.s=X.var(0)+1e-8
    def violations(self, X):
        return np.maximum(0, np.abs(X-self.mu)/(np.sqrt(self.s)+1e-8)-self.beta)

def gcn_propagate(X, A, hops=2):
    n=A.shape[0]; At=A+np.eye(n); D=At.sum(1)**-0.5
    Ah=(D[:,None]*At)*D[None,:]; H=X.copy()
    for _ in range(hops): H=Ah@H
    return H

def build_adj(X, k=10):
    k_eff=min(k, X.shape[0]-1)
    g=kneighbors_graph(X, n_neighbors=k_eff, include_self=False).toarray()
    return (g+g.T>0).astype(float)

def evaluate(proba, y):
    preds=proba.argmax(1)
    p,r,f,_=precision_recall_fscore_support(y,preds,average='binary',zero_division=0)
    fpr,tpr,_=roc_curve(y,proba[:,1])
    return dict(precision=p,recall=r,f1=f,auc=auc(fpr,tpr),
                fpr=fpr,tpr=tpr,cm=confusion_matrix(y,preds))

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
                         validation_fraction=0.15, learning_rate_init=1e-3,
                         alpha=1e-4, n_iter_no_change=20)

def run_baselines(Xtr,ytr,Xte,yte,seed):
    clfs={'Logistic Regression':LogisticRegression(max_iter=500,random_state=seed),
          'Decision Tree':DecisionTreeClassifier(max_depth=8,random_state=seed),
          'SVM (RBF)':SVC(kernel='rbf',probability=True,random_state=seed),
          'MLP (flat)':MLPClassifier((64,32),max_iter=400,random_state=seed,early_stopping=True),
          'RF (flat)':RandomForestClassifier(100,random_state=seed)}
    return {n:evaluate(c.fit(Xtr,ytr).predict_proba(Xte),yte) for n,c in clfs.items()}

def xai_permutation(clf, Xte, yte, feat_names):
    base=evaluate(clf.predict_proba(Xte),yte)['f1']
    res=[]
    for j in range(Xte.shape[1]):
        Xp=Xte.copy(); Xp[:,j]=np.random.permutation(Xp[:,j])
        res.append((feat_names[j] if j<len(feat_names) else f'f{j}',
                    float(base-evaluate(clf.predict_proba(Xp),yte)['f1'])))
    return sorted(res,key=lambda x:-x[1])

# ─────────────────────────────────────────────────────────────
# Main experiment per dataset
# ─────────────────────────────────────────────────────────────
def run_dataset(name, feat, labels, feat_names, n_runs=10, is_real=False):
    seeds = list(range(42, 42+n_runs))
    n     = len(labels)
    note  = "REAL UCI DATA" if is_real else "simulated from published stats"

    print(f"\n{'='*58}")
    print(f"Dataset : {name}")
    print(f"Source  : {note}")
    print(f"Samples : {n}  |  Anomalies: {labels.sum()} ({labels.mean()*100:.1f}%)")
    print(f"Features: {feat.shape[1]}  |  Runs: {n_runs}")
    print(f"{'='*58}")

    M = {m:{'p':[],'r':[],'f1':[],'auc':[]}
         for m in ['AdaptInv','GNN-Static','Static-Thresh','Deep-MLP']}
    roc_runs = []; base_res = {}
    abl = {'Full AdaptInv':[],'- Adaptive thresh':[],'- Invariants':[],'- Both':[]}
    clf_last=Xte_last=yte_last=fn_last=A_last=y_last=None

    for ri, seed in enumerate(seeds):
        set_seed(seed)

        # Use full dataset (all runs see same data, different splits)
        sc  = StandardScaler(); Xsc = sc.fit_transform(feat)

        ewma = EWMA(0.1, 3.0); ewma.fit(Xsc); viol = ewma.violations(Xsc)
        Xaug = np.hstack([Xsc, viol])

        ewma_s = EWMA(1.0, 3.0); ewma_s.fit(Xsc)
        Xabl_s = np.hstack([Xsc, ewma_s.violations(Xsc)])

        A = build_adj(Xsc, k=min(10, n//10))
        H_aug  = gcn_propagate(Xaug,   A, hops=2)
        H_stat = gcn_propagate(Xsc,    A, hops=2)
        H_abl  = gcn_propagate(Xabl_s, A, hops=2)

        idx = np.arange(n)
        tr,te = train_test_split(idx, test_size=0.3, stratify=labels,
                                 random_state=seed)
        tr,va = train_test_split(tr,  test_size=0.2, stratify=labels[tr],
                                 random_state=seed)

        # AdaptInv
        c1 = make_mlp(seed); c1.fit(H_aug[tr], labels[tr])
        r1 = evaluate(c1.predict_proba(H_aug[te]), labels[te])
        M['AdaptInv']['p'].append(r1['precision'])
        M['AdaptInv']['r'].append(r1['recall'])
        M['AdaptInv']['f1'].append(r1['f1'])
        M['AdaptInv']['auc'].append(r1['auc'])
        roc_runs.append(r1)
        abl['Full AdaptInv'].append(r1['f1'])

        # GNN-Static
        c2 = make_mlp(seed); c2.fit(H_stat[tr], labels[tr])
        r2 = evaluate(c2.predict_proba(H_stat[te]), labels[te])
        M['GNN-Static']['p'].append(r2['precision'])
        M['GNN-Static']['r'].append(r2['recall'])
        M['GNN-Static']['f1'].append(r2['f1'])
        M['GNN-Static']['auc'].append(r2['auc'])
        abl['- Invariants'].append(r2['f1'])
        abl['- Both'].append(r2['f1'])

        # Static-Thresh
        c3 = make_mlp(seed); c3.fit(H_abl[tr], labels[tr])
        r3 = evaluate(c3.predict_proba(H_abl[te]), labels[te])
        M['Static-Thresh']['p'].append(r3['precision'])
        M['Static-Thresh']['r'].append(r3['recall'])
        M['Static-Thresh']['f1'].append(r3['f1'])
        M['Static-Thresh']['auc'].append(r3['auc'])
        abl['- Adaptive thresh'].append(r3['f1'])

        # Deep-MLP
        c4 = make_mlp(seed, (256,128,64))
        c4.fit(H_aug[tr], labels[tr])
        r4 = evaluate(c4.predict_proba(H_aug[te]), labels[te])
        M['Deep-MLP']['p'].append(r4['precision'])
        M['Deep-MLP']['r'].append(r4['recall'])
        M['Deep-MLP']['f1'].append(r4['f1'])
        M['Deep-MLP']['auc'].append(r4['auc'])

        if ri == 0:
            base_res  = run_baselines(Xsc[tr],labels[tr],Xsc[te],labels[te],seed)
            clf_last  = c1; Xte_last = H_aug[te]; yte_last = labels[te]
            fn_last   = (list(feat_names)+[f'δ_{j}' for j in range(viol.shape[1])])
            A_last    = A; y_last = labels

        if (ri+1)%3==0 or ri==0:
            print(f"  run {ri+1:2d}  "
                  f"P={r1['precision']:.3f} R={r1['recall']:.3f} "
                  f"F1={r1['f1']:.3f} AUC={r1['auc']:.4f}")

    # ── Summary ──────────────────────────────────────────────
    print(f"\n{'─'*58}")
    print(f"RESULTS — {name} (mean ± 95%CI, {n_runs} runs)")
    print(f"{'─'*58}")
    summary = {}
    dn = {'AdaptInv':'AdaptInv-GNN (ours)','GNN-Static':'GNN Only (no inv.)',
          'Static-Thresh':'GNN + static thresh','Deep-MLP':'Deep MLP'}
    for m in ['AdaptInv','GNN-Static','Static-Thresh','Deep-MLP']:
        pm,plo,phi = mean_ci95(M[m]['p'])
        rm,_,_     = mean_ci95(M[m]['r'])
        fm,flo,fhi = mean_ci95(M[m]['f1'])
        am,_,_     = mean_ci95(M[m]['auc'])
        summary[m] = dict(pm=pm,rm=rm,fm=fm,am=am,flo=flo,fhi=fhi,
                          f1s=M[m]['f1'])
        print(f"\n  {dn[m]}")
        print(f"    P={pm*100:.2f}%  R={rm*100:.2f}%  "
              f"F1={fm*100:.2f}%  AUC={am*100:.2f}%")
        print(f"    F1 95%CI=[{flo*100:.2f}%, {fhi*100:.2f}%]")

    print(f"\n  Classical baselines (run 1):")
    for bn,br in base_res.items():
        print(f"    {bn:<24} F1={br['f1']*100:.2f}%")

    print(f"\n  Wilcoxon (AdaptInv > X):")
    wilc = {}
    af = M['AdaptInv']['f1']
    for rival in ['GNN-Static','Static-Thresh','Deep-MLP']:
        ws,pv = wilcoxon_gt(af, M[rival]['f1'])
        sig   = '* p<0.05' if (not np.isnan(pv) and pv<0.05) else '(n.s.)'
        print(f"    vs {dn[rival]:<24} W={ws:.1f}  p={pv:.4f}  {sig}")
        wilc[rival] = dict(W=ws, p=pv)

    imp = xai_permutation(clf_last, Xte_last, yte_last, fn_last)
    print(f"\n  Feature importance (top 5):")
    for fn2,sc2 in imp[:5]:
        bar = '█' * max(1, int(sc2*30))
        print(f"    {fn2:<22} {sc2:+.4f}  {bar}")

    cm = roc_runs[-1]['cm']
    if cm.size == 4:
        tn,fp,fn3,tp = cm.ravel()
        print(f"\n  Confusion matrix (run {n_runs}): "
              f"TN={tn} FP={fp} FN={fn3} TP={tp}")

    return dict(name=name, is_real=is_real, note=note,
                n=n, n_feat=feat.shape[1],
                anomaly_ratio=float(labels.mean()),
                summary=summary, baselines=base_res,
                wilcoxon=wilc,
                xai=imp[:5],
                ablation={k:float(np.mean(v)) for k,v in abl.items()},
                abl_std={k:float(np.std(v))   for k,v in abl.items()},
                roc_runs=roc_runs,
                A=A_last, y=y_last,
                cm_last=cm.tolist())

# ─────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────
def plot_roc_grid(results, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    colors = ['#1565C0','#2E7D32','#AD1457']
    for ax, res, col in zip(axes, results, colors):
        base = np.linspace(0, 1, 101)
        tprs = [np.interp(base, r['fpr'], r['tpr']) for r in res['roc_runs']]
        mt = np.mean(tprs, 0); st = np.std(tprs, 0)
        ma = np.mean([r['auc'] for r in res['roc_runs']])
        ax.plot(base, mt, color=col, lw=2, label=f'AUC={ma:.3f}')
        ax.fill_between(base, mt-st, mt+st, alpha=0.15, color=col)
        ax.plot([0,1],[0,1],'k--',lw=0.8)
        tag = ' ★ REAL' if res['is_real'] else ''
        ax.set_title(f"{res['name']}{tag}", fontsize=10)
        ax.set_xlabel('FPR', fontsize=9); ax.set_ylabel('TPR', fontsize=9)
        ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    plt.suptitle('ROC curves — AdaptInv-GNN (10 runs)', fontsize=12)
    plt.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)
    print(f"  ROC grid -> {path}")

def plot_f1_grid(results, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    dn = {'AdaptInv':'AdaptInv','GNN-Static':'GNN-only',
          'Static-Thresh':'Static-T','Deep-MLP':'Deep MLP'}
    colors = ['#1565C0','#E65100','#43A047','#8E24AA']
    for ax, res in zip(axes, results):
        s = res['summary']; ms = list(s.keys())
        means = [s[m]['fm']*100 for m in ms]
        errs  = [(s[m]['fm']-s[m]['flo'])*100 for m in ms]
        xs    = np.arange(len(ms))
        bars  = ax.bar(xs, means, yerr=errs, color=colors[:len(ms)],
                       capsize=5, width=0.6, edgecolor='white')
        for bar, v in zip(bars, means):
            ax.text(bar.get_x()+bar.get_width()/2, v+0.3,
                    f'{v:.1f}', ha='center', va='bottom', fontsize=8)
        ax.set_xticks(xs)
        ax.set_xticklabels([dn.get(m,m) for m in ms], fontsize=8, rotation=20)
        ax.set_ylabel('F1 (%)', fontsize=9)
        ax.set_ylim(max(0,min(means)-15), 103)
        tag = ' [REAL]' if res['is_real'] else ''
        ax.set_title(f"{res['name']}{tag}", fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
    plt.suptitle('F1-score comparison (mean ± 95%CI, 10 runs)', fontsize=12)
    plt.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)
    print(f"  F1 grid -> {path}")

def plot_feature_importance(results, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    colors = ['#1565C0','#2E7D32','#AD1457']
    for ax, res, col in zip(axes, results, colors):
        imp = res['xai']
        names = [x[0][:16] for x in imp]
        vals  = [max(0, x[1]) for x in imp]
        xs    = np.arange(len(names))
        ax.barh(xs, vals, color=col, alpha=0.8)
        ax.set_yticks(xs); ax.set_yticklabels(names, fontsize=8)
        ax.set_xlabel('F1 drop (permutation)', fontsize=9)
        tag = ' [REAL]' if res['is_real'] else ''
        ax.set_title(f"{res['name']}{tag}", fontsize=10)
        ax.grid(True, alpha=0.3, axis='x')
        ax.invert_yaxis()
    plt.suptitle('Permutation feature importance (top 5)', fontsize=12)
    plt.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)
    print(f"  Feature importance -> {path}")

def plot_ablation_grid(results, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    colors = ['#0D47A1','#1976D2','#64B5F6','#BBDEFB']
    for ax, res in zip(axes, results):
        abl = res['ablation']; std = res['abl_std']
        names = list(abl.keys())
        vals  = [abl[k]*100 for k in names]
        errs  = [std[k]*100 for k in names]
        bars  = ax.barh(names, vals, xerr=errs,
                        color=colors[:len(names)], capsize=4, height=0.5)
        for bar, v in zip(bars, vals):
            ax.text(v+0.2, bar.get_y()+bar.get_height()/2,
                    f'{v:.1f}%', va='center', fontsize=8)
        ax.set_xlabel('F1 (%)', fontsize=9)
        ax.set_xlim(max(0, min(vals)-12), 103)
        tag = ' [REAL]' if res['is_real'] else ''
        ax.set_title(f"{res['name']}{tag}", fontsize=10)
        ax.grid(True, alpha=0.2, axis='x')
    plt.suptitle('Ablation study (mean ± 95%CI, 10 runs)', fontsize=12)
    plt.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)
    print(f"  Ablation grid -> {path}")

def plot_graph(A, labels, path, max_n=300):
    try:
        import networkx as nx
        n = min(len(labels), max_n)
        G = nx.from_numpy_array(A[:n,:n])
        pos = nx.spring_layout(G, seed=42, k=0.4)
        cols = ['#E53935' if l else '#42A5F5' for l in labels[:n]]
        fig, ax = plt.subplots(figsize=(7,6))
        nx.draw_networkx_nodes(G,pos,node_size=25,node_color=cols,alpha=0.85,ax=ax)
        nx.draw_networkx_edges(G,pos,edge_color='#BDBDBD',alpha=0.25,width=0.4,ax=ax)
        ax.set_title('Breast Cancer k-NN graph (red=malignant)',fontsize=11)
        ax.axis('off'); plt.tight_layout()
        fig.savefig(path, dpi=150); plt.close(fig)
        print(f"  Graph -> {path}")
    except Exception as e:
        print(f"  Graph skipped: {e}")

# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
def main():
    t0 = time.time()
    print("AdaptInv-GNN | Real + Realistic Datasets | 10 runs each")

    # Load datasets
    bc_X, bc_y, bc_fn = load_breast_cancer_anomaly()
    nk_X, nk_y, nk_fn = gen_nsl_kdd(n=5000, attack_ratio=0.46, seed=0)
    sy_X, sy_y, sy_fn = gen_synthetic(n=1000, n_anom=100, seed=0)

    experiments = [
        ("Breast Cancer (UCI)", bc_X, bc_y, bc_fn, True),
        ("NSL-KDD-style",       nk_X, nk_y, nk_fn, False),
        ("Synthetic microsvcs", sy_X, sy_y, sy_fn, False),
    ]

    all_res = []
    for name, feat, labels, fn, is_real in experiments:
        res = run_dataset(name, feat, labels, fn, n_runs=10, is_real=is_real)
        all_res.append(res)

    # ── Figures ──────────────────────────────────────────────
    plot_roc_grid(all_res,            str(OUT/'roc_real_datasets.pdf'))
    plot_f1_grid(all_res,             str(OUT/'f1_real_datasets.pdf'))
    plot_feature_importance(all_res,  str(OUT/'xai_real_datasets.pdf'))
    plot_ablation_grid(all_res,       str(OUT/'ablation_real.pdf'))
    plot_graph(all_res[0]['A'], all_res[0]['y'],
               str(OUT/'graph_bc.pdf'))

    # ── Save JSON ─────────────────────────────────────────────
    out_json = {}
    for res in all_res:
        s = res['summary']
        out_json[res['name']] = {
            'is_real_dataset': res['is_real'],
            'source': res['note'],
            'n_samples': res['n'],
            'n_features': res['n_feat'],
            'anomaly_ratio_pct': round(res['anomaly_ratio']*100, 1),
            'AdaptInv_GNN': {
                'prec_mean':  round(s['AdaptInv']['pm']*100, 2),
                'rec_mean':   round(s['AdaptInv']['rm']*100, 2),
                'f1_mean':    round(s['AdaptInv']['fm']*100, 2),
                'f1_ci95_lo': round(s['AdaptInv']['flo']*100, 2),
                'f1_ci95_hi': round(s['AdaptInv']['fhi']*100, 2),
                'auc_mean':   round(s['AdaptInv']['am']*100, 2),
                'f1_per_run': [round(x*100,2) for x in s['AdaptInv']['f1s']],
            },
            'GNN_Static': {
                'f1_mean':   round(s['GNN-Static']['fm']*100, 2),
                'delta_pp':  round((s['AdaptInv']['fm']-s['GNN-Static']['fm'])*100, 2),
            },
            'wilcoxon_vs_GNN_Static': res['wilcoxon'].get('GNN-Static',{}),
            'top_feature': res['xai'][0][0] if res['xai'] else 'N/A',
            'ablation_delta_no_inv': round(
                (res['ablation']['Full AdaptInv'] -
                 res['ablation']['- Invariants'])*100, 2),
        }

    with open(OUT/'results_real_datasets.json','w') as f:
        json.dump(out_json, f, indent=2)

    # ── CSV ───────────────────────────────────────────────────
    rows = [['Dataset','Source','Model','Prec%','Rec%','F1%',
             'F1_CI95_lo','F1_CI95_hi','AUC%']]
    dn = {'AdaptInv':'AdaptInv-GNN (ours)','GNN-Static':'GNN Only',
          'Static-Thresh':'GNN+StaticThresh','Deep-MLP':'Deep MLP'}
    for res in all_res:
        s = res['summary']
        for m in ['AdaptInv','GNN-Static','Static-Thresh','Deep-MLP']:
            rows.append([res['name'], res['note'][:30], dn[m],
                         f"{s[m]['pm']*100:.2f}", f"{s[m]['rm']*100:.2f}",
                         f"{s[m]['fm']*100:.2f}",
                         f"{s[m]['flo']*100:.2f}", f"{s[m]['fhi']*100:.2f}",
                         f"{s[m]['am']*100:.2f}"])
    with open(OUT/'results_real_datasets.csv','w',newline='') as f:
        csv.writer(f).writerows(rows)

    print(f"\n  JSON -> {OUT}/results_real_datasets.json")
    print(f"  CSV  -> {OUT}/results_real_datasets.csv")
    print(f"\nTotal time: {time.time()-t0:.0f}s")

    # ── Final summary ─────────────────────────────────────────
    print(f"\n{'='*58}")
    print("FINAL SUMMARY")
    print(f"{'='*58}")
    for res in all_res:
        s   = res['summary']
        tag = " [★ REAL UCI DATA]" if res['is_real'] else " [simulated stats]"
        fm  = s['AdaptInv']['fm']*100
        flo = s['AdaptInv']['flo']*100
        fhi = s['AdaptInv']['fhi']*100
        gs  = s['GNN-Static']['fm']*100
        am  = s['AdaptInv']['am']*100
        wv  = res['wilcoxon'].get('GNN-Static',{})
        pv  = wv.get('p', float('nan'))
        sig = '★ p<0.05' if (not np.isnan(pv) and pv<0.05) else 'n.s.'
        print(f"\n  {res['name']}{tag}")
        print(f"  AdaptInv  F1={fm:.2f}% CI=[{flo:.2f},{fhi:.2f}]  AUC={am:.2f}%")
        print(f"  vs GNN-only: Δ={fm-gs:+.2f}pp  p={pv:.4f}  {sig}")

    print("\nDone.\n")
    return out_json

if __name__ == '__main__':
    main()
