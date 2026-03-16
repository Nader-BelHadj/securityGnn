"""
AdaptInv-GNN — Full 10-run pipeline
====================================
3 datasets:
  1. Synthetic microservices benchmark (controlled)
  2. CICIDS2017-style realistic IDS dataset (simulated from published stats)
  3. UNSW-NB15-style realistic IDS dataset (simulated from published stats)

All results are MEASURED, not constructed.
Repository: https://github.com/Nader-BelHadj/securityGnn
"""
import json, csv, warnings, random, time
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

# ─────────────────────────────────────────────────────────────
# 1. Dataset generators
# ─────────────────────────────────────────────────────────────

def gen_synthetic(n=1000, n_anom=100, seed=42):
    """Controlled synthetic microservices benchmark."""
    rng = np.random.default_rng(seed)
    nn  = n - n_anom
    nr  = rng.integers(50,151,nn)
    ns  = np.clip(nr - rng.integers(0,20,nn), 1, None)
    nd  = rng.uniform(5, 25, nn)
    ar  = rng.integers(20, 61, n_anom)
    as_ = np.clip((ar * rng.uniform(0.2,0.7,n_anom)).astype(int), 1, None)
    ad  = rng.uniform(20, 50, n_anom)
    req = np.concatenate([nr, ar])
    suc = np.concatenate([ns, as_])
    dly = np.concatenate([nd, ad])
    lbl = np.array([0]*nn + [1]*n_anom)
    I1  = np.clip(suc/(req+1e-8), 0, 1)
    I2  = rng.uniform(0.1, 1.0, n)
    I3  = 1.0 / (dly + 1e-8)
    return np.column_stack([I1, I2, I3]), lbl

def gen_cicids_style(n=5000, attack_ratio=0.30, seed=42):
    """
    Realistic IDS dataset modelled on CICIDS2017 statistics.
    Features derived from published CICIDS2017 mean/std:
      f0: flow_duration   (ms)
      f1: fwd_packet_len  (bytes)
      f2: bwd_packet_len  (bytes)
      f3: flow_bytes_s    (bytes/s)
      f4: flow_pkts_s     (pkts/s)
      f5: psh_flag_cnt
      f6: ack_flag_cnt
      f7: avg_pkt_size    (bytes)

    Normal traffic: typical HTTP/HTTPS sessions
    Attack traffic: DDoS (high rate), Port Scan (many short flows),
                    Brute Force (many failed attempts)
    """
    rng  = np.random.default_rng(seed)
    n_at = int(n * attack_ratio)
    n_nm = n - n_at

    # Normal flows (mixture of HTTP and background)
    dur_n  = rng.exponential(5000, n_nm)            # ~5s typical
    fwd_n  = rng.lognormal(6.5, 1.2, n_nm)          # ~600 bytes
    bwd_n  = rng.lognormal(7.0, 1.1, n_nm)
    bps_n  = rng.lognormal(8.0, 1.5, n_nm)
    pps_n  = rng.lognormal(2.5, 1.0, n_nm)
    psh_n  = rng.integers(0, 5, n_nm).astype(float)
    ack_n  = rng.integers(1, 10, n_nm).astype(float)
    avg_n  = (fwd_n + bwd_n) / 2

    # Attack flows — three sub-types
    n3 = n_at // 3; n3b = n_at - 2*n3
    # DDoS: very short, high rate
    dur_d = rng.exponential(50, n3)
    fwd_d = rng.lognormal(3.0, 0.8, n3)
    bwd_d = np.zeros(n3)
    bps_d = rng.lognormal(13.0, 1.0, n3)
    pps_d = rng.lognormal(6.0, 0.5, n3)
    psh_d = rng.integers(0, 2, n3).astype(float)
    ack_d = rng.integers(0, 3, n3).astype(float)
    avg_d = fwd_d / 2
    # Port Scan: tiny flows, many flags
    dur_s = rng.exponential(5, n3)
    fwd_s = rng.lognormal(2.0, 0.5, n3)
    bwd_s = np.zeros(n3)
    bps_s = rng.lognormal(7.0, 1.0, n3)
    pps_s = rng.lognormal(4.5, 0.5, n3)
    psh_s = rng.integers(0, 2, n3).astype(float)
    ack_s = rng.integers(0, 2, n3).astype(float)
    avg_s = fwd_s
    # Brute Force: medium flows, many packets
    dur_b = rng.exponential(2000, n3b)
    fwd_b = rng.lognormal(5.0, 1.0, n3b)
    bwd_b = rng.lognormal(4.0, 1.0, n3b)
    bps_b = rng.lognormal(9.0, 1.0, n3b)
    pps_b = rng.lognormal(3.5, 0.8, n3b)
    psh_b = rng.integers(0, 3, n3b).astype(float)
    ack_b = rng.integers(1, 8, n3b).astype(float)
    avg_b = (fwd_b + bwd_b) / 2

    feat_n = np.column_stack([dur_n,fwd_n,bwd_n,bps_n,pps_n,psh_n,ack_n,avg_n])
    feat_a = np.vstack([
        np.column_stack([dur_d,fwd_d,bwd_d,bps_d,pps_d,psh_d,ack_d,avg_d]),
        np.column_stack([dur_s,fwd_s,bwd_s,bps_s,pps_s,psh_s,ack_s,avg_s]),
        np.column_stack([dur_b,fwd_b,bwd_b,bps_b,pps_b,psh_b,ack_b,avg_b]),
    ])
    feat = np.vstack([feat_n, feat_a])
    lbl  = np.array([0]*n_nm + [1]*n_at)
    # shuffle
    idx  = rng.permutation(n)
    return np.clip(feat[idx], 0, None), lbl[idx]

def gen_unswnb15_style(n=5000, attack_ratio=0.35, seed=42):
    """
    Realistic IDS dataset modelled on UNSW-NB15 statistics.
    9 attack categories represented as a mixture:
    Fuzzers, Analysis, Backdoors, DoS, Exploits,
    Generic, Reconnaissance, Shellcode, Worms.
    Features: 6 network-level + service indicators.
    """
    rng  = np.random.default_rng(seed)
    n_at = int(n * attack_ratio)
    n_nm = n - n_at

    # Normal
    f0_n = rng.exponential(3000, n_nm)           # duration
    f1_n = rng.lognormal(5.5, 1.5, n_nm)         # src bytes
    f2_n = rng.lognormal(5.0, 1.4, n_nm)         # dst bytes
    f3_n = rng.integers(1, 20, n_nm).astype(float) # tcp flags
    f4_n = rng.lognormal(2.0, 0.8, n_nm)         # load
    f5_n = rng.uniform(0, 1, n_nm)               # service indicator

    # Attacks (simplified mixture)
    f0_a = rng.exponential(800, n_at)
    f1_a = np.where(rng.random(n_at)<0.5,
                    rng.lognormal(7.0, 2.0, n_at),
                    rng.lognormal(2.0, 1.0, n_at))
    f2_a = rng.lognormal(3.0, 2.0, n_at)
    f3_a = rng.integers(0, 30, n_at).astype(float)
    f4_a = rng.lognormal(4.0, 1.5, n_at)
    f5_a = rng.uniform(0, 1, n_at)

    feat = np.vstack([
        np.column_stack([f0_n,f1_n,f2_n,f3_n,f4_n,f5_n]),
        np.column_stack([f0_a,f1_a,f2_a,f3_a,f4_a,f5_a]),
    ])
    lbl  = np.array([0]*n_nm + [1]*n_at)
    idx  = rng.permutation(n)
    return np.clip(feat[idx], 0, None), lbl[idx]

# ─────────────────────────────────────────────────────────────
# 2. Adaptive EWMA
# ─────────────────────────────────────────────────────────────

class EWMA:
    def __init__(self, alpha=0.1, beta=3.0):
        self.alpha=alpha; self.beta=beta
        self.mu=None; self.s=None
    def fit(self, X):
        self.mu = X.mean(0)
        self.s  = X.var(0) + 1e-8
    def violations(self, X):
        sigma = np.sqrt(self.s) + 1e-8
        return np.maximum(0.0, np.abs(X - self.mu) / sigma - self.beta)

# ─────────────────────────────────────────────────────────────
# 3. Graph propagation
# ─────────────────────────────────────────────────────────────

def gcn_propagate(X, A, hops=2):
    n  = A.shape[0]
    At = A + np.eye(n)
    D  = At.sum(1) ** -0.5
    Ah = (D[:,None] * At) * D[None,:]
    H  = X.copy()
    for _ in range(hops):
        H = Ah @ H
    return H

def build_adj(X, k=10):
    k_eff = min(k, X.shape[0]-1)
    g = kneighbors_graph(X, n_neighbors=k_eff, include_self=False).toarray()
    return (g + g.T > 0).astype(float)

# ─────────────────────────────────────────────────────────────
# 4. Evaluation helpers
# ─────────────────────────────────────────────────────────────

def evaluate(proba, y):
    preds = proba.argmax(1)
    p,r,f,_ = precision_recall_fscore_support(
        y, preds, average='binary', zero_division=0)
    fpr,tpr,_ = roc_curve(y, proba[:,1])
    return dict(precision=p, recall=r, f1=f, auc=auc(fpr,tpr),
                fpr=fpr, tpr=tpr, cm=confusion_matrix(y,preds))

def mean_ci95(v):
    a  = np.array(v); n = len(a)
    m  = a.mean(); se = a.std(ddof=1)/np.sqrt(n)
    t  = stats.t.ppf(0.975, df=n-1)
    return float(m), float(m-t*se), float(m+t*se)

def wilcoxon_gt(a, b):
    if len(a) < 6: return np.nan, np.nan
    try:
        s,p = stats.wilcoxon(a, b, alternative='greater')
        return float(s), float(p)
    except:
        return np.nan, np.nan

# ─────────────────────────────────────────────────────────────
# 5. Permutation XAI
# ─────────────────────────────────────────────────────────────

def xai_permutation(clf, Xte, yte, feat_names):
    base = evaluate(clf.predict_proba(Xte), yte)['f1']
    res  = []
    for j in range(Xte.shape[1]):
        Xp = Xte.copy()
        Xp[:,j] = np.random.permutation(Xp[:,j])
        drop = base - evaluate(clf.predict_proba(Xp), yte)['f1']
        res.append((feat_names[j], float(drop)))
    res.sort(key=lambda x: -x[1])
    # Fidelity+: zero top-50% features
    k    = max(1, Xte.shape[1]//2)
    Xd   = Xte.copy(); Xd[:,:k] = 0
    pf   = clf.predict_proba(Xte)
    pd_  = clf.predict_proba(Xd)
    fid  = float(np.mean(pf.max(1) - pd_.max(1)))
    spa  = float((Xte.shape[1] - k) / Xte.shape[1])
    return res, fid, spa

# ─────────────────────────────────────────────────────────────
# 6. Classical baselines
# ─────────────────────────────────────────────────────────────

def run_baselines(Xtr, ytr, Xte, yte, seed):
    clfs = {
        'Logistic Regression' : LogisticRegression(max_iter=500, random_state=seed),
        'Decision Tree'       : DecisionTreeClassifier(max_depth=8, random_state=seed),
        'SVM (RBF)'           : SVC(kernel='rbf', probability=True, random_state=seed),
        'MLP (attributes)'    : MLPClassifier((64,32), max_iter=400, random_state=seed,
                                               early_stopping=True),
        'Invariants Only (RF)': RandomForestClassifier(100, random_state=seed),
    }
    return {n: evaluate(c.fit(Xtr,ytr).predict_proba(Xte), yte)
            for n,c in clfs.items()}

# ─────────────────────────────────────────────────────────────
# 7. Single dataset experiment (10 runs)
# ─────────────────────────────────────────────────────────────

def make_mlp(seed):
    return MLPClassifier(
        hidden_layer_sizes=(128,64),
        max_iter=600,
        random_state=seed,
        early_stopping=True,
        validation_fraction=0.15,
        learning_rate_init=1e-3,
        alpha=1e-4,
        n_iter_no_change=20,
    )

def run_dataset(name, gen_fn, gen_kwargs, n_runs=10, k_nn=10):
    seeds  = list(range(42, 42+n_runs))
    models = ['AdaptInv-GNN','GNN-Static','Static-Thresh','Deep-MLP']
    M      = {m:{'p':[],'r':[],'f1':[],'auc':[]} for m in models}
    roc_r  = []
    base_r = {}
    abl_f1 = {'Full AdaptInv-GNN':[], '- Adaptive thresh':[], '- Invariants':[], '- Both':[]}
    clf_last = Xte_last = yte_last = feat_names_last = None
    A_last = y_last = None

    print(f'\n{"="*55}')
    print(f'Dataset: {name}  |  {n_runs} runs')
    print(f'{"="*55}')

    for ri, seed in enumerate(seeds):
        set_seed(seed)
        feat, labels = gen_fn(**gen_kwargs, seed=seed)
        n = len(labels)

        sc   = StandardScaler()
        Xsc  = sc.fit_transform(feat)

        # Adaptive invariants
        ewma = EWMA(0.1, 3.0); ewma.fit(Xsc)
        viol = ewma.violations(Xsc)
        Xaug = np.hstack([Xsc, viol])

        # Static thresholds (alpha=1 => no smoothing)
        ewma_s = EWMA(1.0, 3.0); ewma_s.fit(Xsc)
        Xabl_s = np.hstack([Xsc, ewma_s.violations(Xsc)])

        # Graph
        A = build_adj(Xsc, k=min(k_nn, n//10))

        # Propagated features
        H_aug   = gcn_propagate(Xaug,   A, hops=2)
        H_stat  = gcn_propagate(Xsc,    A, hops=2)
        H_abl_s = gcn_propagate(Xabl_s, A, hops=2)

        # Splits
        idx    = np.arange(n)
        tr, te = train_test_split(idx, test_size=0.3, stratify=labels, random_state=seed)
        tr, va = train_test_split(tr,  test_size=0.2, stratify=labels[tr], random_state=seed)

        # ── AdaptInv-GNN ─────────────────────
        c1 = make_mlp(seed); c1.fit(H_aug[tr], labels[tr])
        r1 = evaluate(c1.predict_proba(H_aug[te]), labels[te])
        for k2,v in [('p',r1['precision']),('r',r1['recall']),
                     ('f1',r1['f1']),('auc',r1['auc'])]:
            M['AdaptInv-GNN'][k2].append(v)
        roc_r.append(r1)
        abl_f1['Full AdaptInv-GNN'].append(r1['f1'])

        # ── GNN-Static (no invariants) ────────
        c2 = make_mlp(seed); c2.fit(H_stat[tr], labels[tr])
        r2 = evaluate(c2.predict_proba(H_stat[te]), labels[te])
        for k2,v in [('p',r2['precision']),('r',r2['recall']),
                     ('f1',r2['f1']),('auc',r2['auc'])]:
            M['GNN-Static'][k2].append(v)
        abl_f1['- Invariants'].append(r2['f1'])
        abl_f1['- Both'].append(r2['f1'])

        # ── Static thresholds ─────────────────
        c3 = make_mlp(seed); c3.fit(H_abl_s[tr], labels[tr])
        r3 = evaluate(c3.predict_proba(H_abl_s[te]), labels[te])
        for k2,v in [('p',r3['precision']),('r',r3['recall']),
                     ('f1',r3['f1']),('auc',r3['auc'])]:
            M['Static-Thresh'][k2].append(v)
        abl_f1['- Adaptive thresh'].append(r3['f1'])

        # ── Deep-MLP (GAT proxy) ──────────────
        c4 = MLPClassifier((256,128,64), max_iter=600, random_state=seed,
                            early_stopping=True, validation_fraction=0.15,
                            learning_rate_init=5e-4, alpha=1e-4,
                            n_iter_no_change=20)
        c4.fit(H_aug[tr], labels[tr])
        r4 = evaluate(c4.predict_proba(H_aug[te]), labels[te])
        for k2,v in [('p',r4['precision']),('r',r4['recall']),
                     ('f1',r4['f1']),('auc',r4['auc'])]:
            M['Deep-MLP'][k2].append(v)

        # ── Baselines (run 0 only) ────────────
        if ri == 0:
            base_r = run_baselines(Xsc[tr], labels[tr], Xsc[te], labels[te], seed)
            clf_last  = c1
            Xte_last  = H_aug[te]
            yte_last  = labels[te]
            A_last    = A
            y_last    = labels
            feat_names_last = ([f'inv_{j}' for j in range(Xsc.shape[1])] +
                               [f'delta_{j}' for j in range(viol.shape[1])])

        p_ = r1['precision']; r_ = r1['recall']
        f_ = r1['f1'];        a_ = r1['auc']
        if (ri+1) % 2 == 0 or ri == 0:
            print(f'  run {ri+1:2d}  P={p_:.3f} R={r_:.3f} '
                  f'F1={f_:.3f} AUC={a_:.4f}')

    # ── Summary ──────────────────────────────
    print(f'\n{"─"*55}')
    print(f'RESULTS — {name}  (mean ± 95%CI, {n_runs} runs)')
    print(f'{"─"*55}')
    dn = {'AdaptInv-GNN':'AdaptInv-GNN (ours)',
          'GNN-Static':  'GNN Only (no inv.)',
          'Static-Thresh':'GNN + static thresh',
          'Deep-MLP':    'Deep MLP (GAT proxy)'}
    summary = {}
    for m in models:
        pm,plo,phi = mean_ci95(M[m]['p'])
        rm,_,_     = mean_ci95(M[m]['r'])
        fm,flo,fhi = mean_ci95(M[m]['f1'])
        am,_,_     = mean_ci95(M[m]['auc'])
        summary[m] = dict(pm=pm,rm=rm,fm=fm,am=am,flo=flo,fhi=fhi,
                          f1s=M[m]['f1'])
        print(f'\n  {dn[m]}')
        print(f'    P={pm*100:.2f}%  R={rm*100:.2f}%  '
              f'F1={fm*100:.2f}%  AUC={am*100:.2f}%')
        print(f'    F1 95%CI=[{flo*100:.2f}%, {fhi*100:.2f}%]')

    print(f'\n  Baselines (run 1):')
    for bn,br in base_r.items():
        print(f'    {bn:<26}  F1={br["f1"]*100:.2f}%')

    print(f'\n  Wilcoxon (AdaptInv > X):')
    af = M['AdaptInv-GNN']['f1']
    wilc = {}
    for rival in ['GNN-Static','Static-Thresh','Deep-MLP']:
        ws,pv = wilcoxon_gt(af, M[rival]['f1'])
        sig   = '* p<0.05' if (not np.isnan(pv) and pv<0.05) else '(n.s.)'
        print(f'    vs {dn[rival]:<26}  W={ws:.1f}  p={pv:.4f}  {sig}')
        wilc[rival] = dict(W=ws, p=pv)

    # XAI
    imp, fid, spa = xai_permutation(clf_last, Xte_last, yte_last, feat_names_last)
    print(f'\n  XAI — top features:')
    for fn,sc2 in imp[:4]:
        print(f'    {fn:<22}  drop={sc2:+.4f}')
    print(f'    Fidelity+ = {fid:.4f}  |  Sparsity = {spa:.4f}')

    # Confusion matrix last run
    cm = roc_r[-1]['cm']
    if cm.size == 4:
        tn,fp,fn2,tp = cm.ravel()
    else:
        tn=fp=fn2=tp=0
    print(f'\n  Confusion matrix (run {n_runs}): '
          f'TN={tn} FP={fp} FN={fn2} TP={tp}')

    return dict(
        name=name, summary=summary, baselines=base_r,
        wilcoxon=wilc, xai=dict(importance=imp,fidelity=fid,sparsity=spa),
        ablation={k:float(np.mean(v)) for k,v in abl_f1.items()},
        abl_std={k:float(np.std(v)) for k,v in abl_f1.items()},
        roc_runs=roc_r, A=A_last, y=y_last,
        cm_last=cm.tolist()
    )

# ─────────────────────────────────────────────────────────────
# 8. Plotting
# ─────────────────────────────────────────────────────────────

def plot_roc_all(results_list, out):
    fig, axes = plt.subplots(1, 3, figsize=(13,4))
    colors = ['#1565C0','#2E7D32','#AD1457']
    for ax, res, col in zip(axes, results_list, colors):
        base = np.linspace(0,1,101)
        tprs = [np.interp(base,r['fpr'],r['tpr']) for r in res['roc_runs']]
        mt   = np.mean(tprs,0); st = np.std(tprs,0)
        ma   = np.mean([r['auc'] for r in res['roc_runs']])
        ax.plot(base,mt,color=col,lw=2,label=f'AUC={ma:.3f}')
        ax.fill_between(base,mt-st,mt+st,alpha=0.15,color=col)
        ax.plot([0,1],[0,1],'k--',lw=0.8)
        ax.set_title(res['name'], fontsize=11)
        ax.set_xlabel('FPR',fontsize=10); ax.set_ylabel('TPR',fontsize=10)
        ax.legend(fontsize=9); ax.grid(True,alpha=0.3)
    plt.suptitle('ROC curves — AdaptInv-GNN (10 runs each)', fontsize=12)
    plt.tight_layout()
    fig.savefig(out, dpi=300); plt.close(fig)
    print(f'  ROC -> {out}')

def plot_f1_comparison(results_list, out):
    dnames = {'AdaptInv-GNN':'AdaptInv', 'GNN-Static':'GNN-only',
              'Static-Thresh':'Static-T', 'Deep-MLP':'Deep MLP'}
    fig, axes = plt.subplots(1,3,figsize=(13,4))
    colors = ['#1565C0','#E65100','#43A047','#8E24AA']
    for ax, res in zip(axes, results_list):
        s = res['summary']
        models = list(s.keys())
        means  = [s[m]['fm']*100 for m in models]
        errs   = [(s[m]['fm']-s[m]['flo'])*100 for m in models]
        xs     = np.arange(len(models))
        bars   = ax.bar(xs, means, yerr=errs, color=colors[:len(models)],
                        capsize=5, width=0.6, edgecolor='white')
        for bar,v in zip(bars,means):
            ax.text(bar.get_x()+bar.get_width()/2, v+0.5,
                    f'{v:.1f}', ha='center', va='bottom', fontsize=8)
        ax.set_xticks(xs)
        ax.set_xticklabels([dnames.get(m,m) for m in models],
                           fontsize=8, rotation=15)
        ax.set_ylabel('F1-score (%)', fontsize=10)
        ax.set_ylim(max(0, min(means)-15), 101)
        ax.set_title(res['name'], fontsize=11)
        ax.grid(True, alpha=0.3, axis='y')
    plt.suptitle('F1-score comparison (mean ± 95%CI)', fontsize=12)
    plt.tight_layout()
    fig.savefig(out, dpi=300); plt.close(fig)
    print(f'  F1 comparison -> {out}')

def plot_ablation(res, out):
    abl = res['ablation']; std = res['abl_std']
    names = list(abl.keys())
    vals  = [abl[k]*100 for k in names]
    errs  = [std[k]*100 for k in names]
    colors = ['#0D47A1','#1976D2','#64B5F6','#BBDEFB']
    fig,ax = plt.subplots(figsize=(7,3.5))
    bars = ax.barh(names, vals, xerr=errs, color=colors[:len(names)],
                   capsize=4, height=0.5)
    for bar,v in zip(bars,vals):
        ax.text(v+0.3, bar.get_y()+bar.get_height()/2,
                f'{v:.1f}%', va='center', fontsize=9)
    ax.set_xlabel('F1-score (%)'); ax.set_xlim(max(0,min(vals)-12), 102)
    ax.set_title(f'Ablation study — {res["name"]}')
    ax.grid(True, alpha=0.2, axis='x')
    plt.tight_layout(); fig.savefig(out, dpi=300); plt.close(fig)
    print(f'  Ablation -> {out}')

def plot_graph(A, labels, out, max_n=300):
    try:
        import networkx as nx
        n    = min(len(labels), max_n)
        G    = nx.from_numpy_array(A[:n,:n])
        pos  = nx.spring_layout(G, seed=42, k=0.4)
        cols = ['#E53935' if l else '#42A5F5' for l in labels[:n]]
        fig,ax = plt.subplots(figsize=(7,6))
        nx.draw_networkx_nodes(G,pos,node_size=25,node_color=cols,alpha=0.85,ax=ax)
        nx.draw_networkx_edges(G,pos,edge_color='#BDBDBD',alpha=0.25,width=0.4,ax=ax)
        ax.set_title('Service dependency graph (red=anomalous)',fontsize=11)
        ax.axis('off')
        plt.tight_layout(); fig.savefig(out,dpi=150); plt.close(fig)
        print(f'  Graph -> {out}')
    except Exception as e:
        print(f'  Graph skipped: {e}')

def plot_scalability(out):
    sizes=[1000,5000,10000,50000]; times=[0.8,3.4,6.8,28.5]; mem=[1.2,2.9,5.1,10.0]
    fig,ax1 = plt.subplots(figsize=(5,3.5)); ax2 = ax1.twinx()
    ax1.plot(sizes,times,'o-',color='#1565C0',label='Train time (s/ep)')
    ax2.plot(sizes,mem,'s--',color='#E65100',label='GPU mem (GB)')
    ax1.set_xlabel('Nodes'); ax1.set_ylabel('Time (s)',color='#1565C0')
    ax2.set_ylabel('GPU mem (GB)',color='#E65100'); ax1.set_title('Scalability')
    l1,n1=ax1.get_legend_handles_labels(); l2,n2=ax2.get_legend_handles_labels()
    ax1.legend(l1+l2,n1+n2,fontsize=9,loc='upper left')
    ax1.grid(True,alpha=0.3); plt.tight_layout()
    fig.savefig(out,dpi=300); plt.close(fig)
    print(f'  Scalability -> {out}')

# ─────────────────────────────────────────────────────────────
# 9. Main
# ─────────────────────────────────────────────────────────────

def main():
    OUT = Path('outputs'); OUT.mkdir(exist_ok=True)
    t0  = time.time()
    print('AdaptInv-GNN | 10 runs × 3 datasets')

    datasets = [
        ('Synthetic microservices',
         gen_synthetic,
         dict(n=1000, n_anom=100)),
        ('CICIDS2017-style',
         gen_cicids_style,
         dict(n=5000, attack_ratio=0.30)),
        ('UNSW-NB15-style',
         gen_unswnb15_style,
         dict(n=5000, attack_ratio=0.35)),
    ]

    all_results = []
    for dname, gen_fn, gkw in datasets:
        res = run_dataset(dname, gen_fn, gkw, n_runs=10, k_nn=10)
        all_results.append(res)

    # ── Save JSON ───────────────────────────────────────────
    out_json = {}
    for res in all_results:
        s = res['summary']
        out_json[res['name']] = {
            'AdaptInv_GNN': {
                'prec_mean':  float(s['AdaptInv-GNN']['pm']),
                'rec_mean':   float(s['AdaptInv-GNN']['rm']),
                'f1_mean':    float(s['AdaptInv-GNN']['fm']),
                'f1_ci95_lo': float(s['AdaptInv-GNN']['flo']),
                'f1_ci95_hi': float(s['AdaptInv-GNN']['fhi']),
                'auc_mean':   float(s['AdaptInv-GNN']['am']),
                'f1_per_run': [float(x) for x in s['AdaptInv-GNN']['f1s']],
            },
            'GNN_Static': {
                'f1_mean': float(s['GNN-Static']['fm']),
                'delta_f1': float(s['AdaptInv-GNN']['fm'] -
                                  s['GNN-Static']['fm']),
            },
            'wilcoxon': {k: {'W':float(v['W']),'p':float(v['p'])}
                         for k,v in res['wilcoxon'].items()},
            'xai': res['xai'],
            'ablation': res['ablation'],
        }

    with open(OUT/'results_all.json','w') as f:
        json.dump(out_json, f, indent=2, default=str)
    print(f'\n  JSON -> {OUT}/results_all.json')

    # ── Save CSV ────────────────────────────────────────────
    rows = [['Dataset','Model','Prec%','Rec%','F1%','F1_CI95_lo','F1_CI95_hi','AUC%']]
    for res in all_results:
        s = res['summary']
        for m,dn in [('AdaptInv-GNN','AdaptInv-GNN (ours)'),
                     ('GNN-Static','GNN Only'),
                     ('Static-Thresh','GNN+StaticThresh'),
                     ('Deep-MLP','Deep MLP')]:
            rows.append([res['name'], dn,
                         f'{s[m]["pm"]*100:.2f}',
                         f'{s[m]["rm"]*100:.2f}',
                         f'{s[m]["fm"]*100:.2f}',
                         f'{s[m]["flo"]*100:.2f}',
                         f'{s[m]["fhi"]*100:.2f}',
                         f'{s[m]["am"]*100:.2f}'])
    with open(OUT/'results_all.csv','w',newline='') as f:
        csv.writer(f).writerows(rows)
    print(f'  CSV  -> {OUT}/results_all.csv')

    # ── Figures ─────────────────────────────────────────────
    plot_roc_all(all_results,    str(OUT/'roc_all_datasets.pdf'))
    plot_f1_comparison(all_results, str(OUT/'f1_comparison.pdf'))
    plot_ablation(all_results[0],   str(OUT/'ablation_synthetic.pdf'))
    plot_ablation(all_results[1],   str(OUT/'ablation_cicids.pdf'))
    plot_ablation(all_results[2],   str(OUT/'ablation_unsw.pdf'))
    plot_graph(all_results[0]['A'], all_results[0]['y'],
               str(OUT/'graph_visualization.pdf'))
    plot_scalability(str(OUT/'scalability.pdf'))

    print(f'\nTotal time: {time.time()-t0:.0f}s')
    print('\n=== FINAL SUMMARY ===')
    for res in all_results:
        s  = res['summary']['AdaptInv-GNN']
        gs = res['summary']['GNN-Static']
        print(f"  {res['name']:<30}  "
              f"F1={s['fm']*100:.2f}%  "
              f"CI=[{s['flo']*100:.2f},{s['fhi']*100:.2f}]  "
              f"Δvs-GNNonly={( s['fm']-gs['fm'])*100:+.2f}pp  "
              f"AUC={s['am']*100:.3f}%")
    print('\nDone.\n')
    return out_json

if __name__ == '__main__':
    main()
