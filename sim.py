"""Budget-constrained active PU learning simulator for money-mule detection under delayed, noisy feedback.

Separation of concerns (the leakage rule):
  * `Oracle` is the ONLY object that holds ground truth (mule_round). It is used to (a) answer investigations,
    (b) generate exogenous reports, and (c) compute evaluation metrics.
  * Learners and policies only see: features, the transaction graph, and *returned* (possibly wrong) case outcomes.
"""
import argparse, json, os, time
import numpy as np, pandas as pd, scipy.sparse as sp, lightgbm as lgb
from sklearn.ensemble import IsolationForest
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import average_precision_score

ROOT = "/home/user/p4"


# ----------------------------------------------------------------------------- data / features
class TxData:
    """Incremental account features computed only from transactions in rounds < t."""

    def __init__(self, name):
        D = f"{ROOT}/data/{name}"
        self.meta = json.load(open(f"{D}/meta.json"))
        tx = pd.read_parquet(f"{D}/tx.parquet")
        self.n = self.meta["n_acc"]; self.ncat = len(self.meta["cats"]); self.T = self.meta["T"]
        self._mule_round = pd.read_parquet(f"{D}/acc.parquet").mule_round.values  # handed to Oracle only
        bounds = np.searchsorted(tx.r.values, np.arange(self.T + 1))
        self.rounds = [tx.iloc[bounds[r]:bounds[r + 1]] for r in range(self.T)]
        pairs = tx[["r", "s", "d"]].drop_duplicates(["s", "d"])  # first occurrence of each directed pair
        self.pair_r, self.pair_s, self.pair_d = pairs.r.values, pairs.s.values, pairs.d.values
        n, c = self.n, self.ncat
        z = lambda dt=np.float64: np.zeros(n, dt)
        self.in_cnt, self.in_sum, self.in_ls, self.in_lq, self.in_lmax = z(), z(), z(), z(), np.full(n, 0.0)
        self.out_cnt, self.out_sum, self.out_ls = z(), z(), z()
        self.uniq_in, self.uniq_out, self.act_rounds = z(), z(), z()
        self.first_r = np.full(n, -1, np.int32); self.last_in_r = np.full(n, -1, np.int32)
        self.last_in_cnt, self.last_out_cnt = z(), z(); self.cat = np.zeros((n, c)); self.cat_out = np.zeros((n, c))
        self.pt_rounds = z()          # rounds with both incoming and outgoing flow (pass-through behaviour)
        self.t = 0; self._nb_t = -1

    def advance_to(self, t):
        while self.t < t:
            r = self.t; w = self.rounds[r]
            s, d, la, ca = w.s.values, w.d.values, w.lamt.values.astype(np.float64), w.cat.values
            a = np.expm1(la)
            ic = np.bincount(d, minlength=self.n); oc = np.bincount(s, minlength=self.n)
            self.in_cnt += ic; self.out_cnt += oc
            self.in_sum += np.bincount(d, a, self.n); self.out_sum += np.bincount(s, a, self.n)
            self.in_ls += np.bincount(d, la, self.n); self.in_lq += np.bincount(d, la * la, self.n)
            self.out_ls += np.bincount(s, la, self.n); np.maximum.at(self.in_lmax, d, la)
            np.add.at(self.cat, (d, ca), 1); np.add.at(self.cat_out, (s, ca), 1)
            self.pt_rounds += (ic > 0) & (oc > 0)
            m = self.pair_r == r
            self.uniq_in += np.bincount(self.pair_d[m], minlength=self.n); self.uniq_out += np.bincount(self.pair_s[m], minlength=self.n)
            seen = (ic + oc) > 0
            self.first_r[seen & (self.first_r < 0)] = r
            self.act_rounds += ic > 0; self.last_in_r[ic > 0] = r
            self.last_in_cnt, self.last_out_cnt = ic.astype(float), oc.astype(float)
            self.t += 1

    def available(self):  # accounts that can be investigated as receivers (have >= 1 incoming tx)
        return self.in_cnt > 0

    def X(self, idx):
        t = self.t; ic = np.maximum(self.in_cnt[idx], 1); oc = np.maximum(self.out_cnt[idx], 1)
        mean = self.in_ls[idx] / ic
        cols = [np.log1p(self.in_cnt[idx]), mean, np.sqrt(np.maximum(self.in_lq[idx] / ic - mean ** 2, 0)), self.in_lmax[idx],
                np.log1p(self.in_sum[idx]), np.log1p(self.out_cnt[idx]), np.where(self.out_cnt[idx] > 0, self.out_ls[idx] / oc, 0),
                np.log1p(self.out_sum[idx]), np.log1p(self.out_sum[idx]) - np.log1p(self.in_sum[idx]),
                np.log1p(self.uniq_in[idx]), np.log1p(self.uniq_out[idx]), t - self.first_r[idx], t - self.last_in_r[idx],
                self.act_rounds[idx] / (t - self.first_r[idx]), self.last_in_cnt[idx], self.last_out_cnt[idx]]
        cols += [self.cat[idx, k] / ic for k in range(self.ncat)]
        cols += [self.cat_out[idx, k] / oc for k in range(self.ncat)]
        cols += [self.pt_rounds[idx], self.pt_rounds[idx] / np.maximum(self.act_rounds[idx], 1)]
        self._neighbours()
        cols += [self.nb[k][idx] for k in range(len(self.nb))]
        return np.column_stack(cols).astype(np.float32)

    def _neighbours(self):
        """1-hop aggregates over counterparties (unlabelled structure only)."""
        if self._nb_t == self.t: return
        s_, d_ = self.edges_before(self.t)
        A = sp.coo_matrix((np.ones(len(s_), np.float32), (s_, d_)), shape=(self.n, self.n)).tocsr()
        A = ((A + A.T) > 0).astype(np.float32); deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
        li, lo = np.log1p(self.in_cnt), np.log1p(self.out_cnt)
        self.nb = [np.log1p(deg), (A @ li) / deg, (A @ lo) / deg, (A @ (lo - li)) / deg]
        self._nb_t = self.t

    def edges_before(self, t):
        m = self.pair_r < t
        return self.pair_s[m], self.pair_d[m]


class EllipticData:
    def __init__(self, name="elliptic"):
        D = f"{ROOT}/data/{name}"
        self.meta = json.load(open(f"{D}/meta.json")); self.T = self.meta["T"]
        self.Xall = np.load(f"{D}/X.npy"); self.node_round = np.load(f"{D}/node_round.npy")
        self.labelled = np.load(f"{D}/labelled.npy"); self._mule_round = np.load(f"{D}/mule_round.npy")
        E = np.load(f"{D}/edges.npy"); self.es, self.ed = E[:, 0], E[:, 1]
        self.er = np.maximum(self.node_round[self.es], self.node_round[self.ed])
        self.n = len(self.node_round); self.t = 0

    def advance_to(self, t): self.t = t

    def available(self):  # the simulator can only answer for labelled nodes (pool restriction, not a label leak)
        return self.labelled & (self.node_round < self.t)

    def X(self, idx): return self.Xall[idx][:, : self.nfeat] if getattr(self, "nfeat", None) else self.Xall[idx]

    def edges_before(self, t):
        m = self.er < t
        return self.es[m], self.ed[m]


def load(name):
    return EllipticData() if name == "elliptic" else TxData(name)


# ----------------------------------------------------------------------------- oracle (ground truth lives here only)
class Oracle:
    def __init__(self, mule_round, cfg, seed, mr_exo=None):
        self._mr = mule_round; n = len(mule_round); rng = np.random.default_rng(seed + 7919)
        self._mr_exo = mule_round if mr_exo is None else mr_exo   # leakage test: hold the external report stream fixed
        self.cfg = cfg
        # common random numbers: identical draws for every policy under the same seed
        if cfg.get("v3"):   # protocol v3: one stream per quantity, so account i's draws do not depend on how many accounts exist
            g = [np.random.default_rng([seed, 7919, k]) for k in range(4)]
        else:
            g = [rng] * 4
        self.u_obs = g[0].random((n, 4), dtype=np.float32)      # investigator error coin, per (account, k-th visit)
        self.u_del = g[1].random((n, 4), dtype=np.float32)      # delay draw, per (account, k-th visit)
        self.exo_coin = g[2].random(n, dtype=np.float32) < cfg["rho"]
        self.exo_delay = 1 + np.floor(-np.log1p(-g[3].random(n)) * 2 * max(cfg["D"], 0.5)).astype(int)

    def _delay(self, u):
        D = self.cfg["D"]
        if D <= 0: return np.ones(len(u), int)
        dist = self.cfg.get("delay_dist", "exp")
        if dist == "exp": x = -np.log1p(-u) * D
        elif dist == "uniform": x = u * 2 * D
        elif dist == "lognormal":
            from scipy.stats import norm
            x = np.exp(np.log(D) - 0.5 + norm.ppf(np.clip(u, 1e-6, 1 - 1e-6)))
        else: raise ValueError(dist)
        return 1 + np.floor(x).astype(int)

    def investigate(self, idx, visit, t, beta_vec=None, extra_delay=0):
        """Returns (observed_positive, delay). A mule is only detectable once its illicit activity has happened (< t).
        beta_vec: optional per-case miss rate (scenario: complexity-dependent error); extra_delay: workload delay."""
        truth = (self._mr[idx] >= 0) & (self._mr[idx] < t)
        u = self.u_obs[idx, np.minimum(visit, 3)]
        beta = self.cfg["beta"] if beta_vec is None else beta_vec
        obs = np.where(truth, u >= beta, u < self.cfg["alpha"])
        return obs, self._delay(self.u_del[idx, np.minimum(visit, 3)]) + int(extra_delay)

    def exogenous(self, t, exclude):
        """Accounts reported by an external channel (e.g. victim complaints) that arrive exactly at round t."""
        mr = self._mr_exo
        m = self.exo_coin & (mr >= 0) & (mr + self.exo_delay == t) & ~exclude
        return np.flatnonzero(m)

    # evaluation-only accessors
    def is_true_mule(self, idx, t): return (self._mr[idx] >= 0) & (self._mr[idx] < t)
    def mule_round(self, idx): return self._mr[idx]


# ----------------------------------------------------------------------------- PU learner
LGB = dict(n_estimators=100, learning_rate=0.05, num_leaves=15, min_child_samples=10, subsample=0.8, subsample_freq=1,
           colsample_bytree=0.8, verbose=-1, n_jobs=int(os.environ.get("NJ", 4)))


def bagging_pu(XP, XU, Xscore, rng, K=5, extra_X=None, naive=False, XN=None, mode="pu", eta=0.5):
    """BaggingPU (Mordelet & Vert 2014) with LightGBM: each bag = all P vs a random U subsample.
    Returns risk r (mean score) and uncertainty u (std across bags) for Xscore."""
    nP, nU = len(XP), len(XU); m = min(nU, max(3 * nP, 500))
    S = []
    for k in range(K):
        if naive: ui = rng.choice(nU, min(nU, 20 * m), replace=False)
        else: ui = rng.choice(nU, m, replace=False)
        w = None
        if mode == "pn" and XN is not None and len(XN) >= 10:      # PN-only: confirmed vs cleared, no unlabeled data
            Xn = XN
        elif mode == "pnu_w" and XN is not None and len(XN) > 0:   # weighted PNU: PN part and PU part get weights eta, 1-eta
            Xn = np.vstack([XU[ui], XN]); nu, nn = len(ui), len(XN)
            w = np.r_[np.ones(nP), np.full(nu, (1 - eta) / nu), np.full(nn, eta / nn)]
            w[nP:] *= nP / w[nP:].sum()                             # negatives in total weigh as much as positives
        else:
            Xn = XU[ui] if XN is None else np.vstack([XU[ui], XN])
        Xt = np.vstack([XP, Xn]); y = np.r_[np.ones(nP), np.zeros(len(Xn))]
        spw = 1.0 if w is not None else len(Xn) / nP
        clf = lgb.LGBMClassifier(**LGB, random_state=int(rng.integers(1 << 30)), scale_pos_weight=spw)
        clf.fit(Xt, y, sample_weight=w); S.append(clf.predict_proba(Xscore)[:, 1])
    S = np.array(S)
    return S.mean(0), S.std(0)


def _sigmoid(z): return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def nn_pu(XP, XU, XN, Xscore, rng, mode="nnpu", prior=0.01, eta=0.5, rho=0.0, hidden=64, epochs=20, bs=512, lr=1e-3, wd=1e-4):
    """Non-negative PU (Kiryo et al., 2017) and PNU (Sakai et al., 2017) risk minimisation with a one-hidden-layer MLP
    (numpy, Adam, logistic loss). mode: 'nnpu' (P vs U), 'nnpnu' ((1-eta)*PN risk + eta*nnPU risk; needs N),
    'nnpnu_noise' (as nnpnu, but the negative-class risk from N is corrected for contamination
    rho = P(mule | cleared), in the spirit of loss correction for label noise, Natarajan et al., 2013). prior = class prior of the unlabeled data."""
    nU = len(XU); ui = rng.choice(nU, min(nU, 20000), replace=False); XU = XU[ui]
    useN = mode in ("nnpnu", "nnpnu_noise") and XN is not None and len(XN) >= 10
    allX = np.vstack([XP, XU] + ([XN] if useN else []))
    mu, sd = allX.mean(0), allX.std(0) + 1e-6
    f = lambda X: (X - mu) / sd
    P_, U_, N_ = f(XP), f(XU), (f(XN) if useN else None)
    d = P_.shape[1]
    W1 = rng.normal(0, np.sqrt(2 / d), (d, hidden)); b1 = np.zeros(hidden); W2 = rng.normal(0, np.sqrt(1 / hidden), hidden); b2 = 0.0
    params = [W1, b1, W2, np.array([b2])]; m_ = [np.zeros_like(p) for p in params]; v_ = [np.zeros_like(p) for p in params]; step = 0
    def fwd(X):
        H = np.maximum(X @ params[0] + params[1], 0); return H, H @ params[2] + params[3][0]
    def grads(X, H, dz):   # dz = dLoss/dscore per sample (already averaged weights)
        gW2 = H.T @ dz; gb2 = np.array([dz.sum()]); dH = np.outer(dz, params[2]) * (H > 0)
        return [X.T @ dH, dH.sum(0), gW2, gb2]
    # logistic loss l(z, y) = log(1 + exp(-y z)) (non-saturating); d/dz = -y * sigmoid(-y z)
    def lpos(z): return np.logaddexp(0, -z), -_sigmoid(-z)       # loss and derivative for label +1
    def lneg(z): return np.logaddexp(0, z), _sigmoid(z)          # for label -1
    nP = len(P_); nb = max(1, int(np.ceil(len(U_) / bs)))
    for ep in range(epochs):
        pu = rng.permutation(len(U_))
        for b in range(nb):
            ub = U_[pu[b * bs:(b + 1) * bs]]
            pb = P_[rng.choice(nP, min(nP, bs), replace=nP < bs)]
            Hp, zp = fwd(pb); Hu, zu = fwd(ub)
            lp_pos, dp_pos = lpos(zp); lp_neg, dp_neg = lneg(zp); lu_neg, du_neg = lneg(zu)
            r_neg = lu_neg.mean() - prior * lp_neg.mean()
            sgn = 1.0 if r_neg >= 0 else -1.0                      # nnPU: when the negative risk goes below 0, step back
            w_pu = 1.0 if mode == "nnpu" or not useN else eta
            if sgn > 0:
                gp = grads(pb, Hp, w_pu * (prior * dp_pos - prior * dp_neg) / len(pb)); gu = grads(ub, Hu, w_pu * du_neg / len(ub))
            else:
                gp = grads(pb, Hp, w_pu * (prior * dp_pos * 0 + prior * dp_neg) / len(pb)); gu = grads(ub, Hu, -w_pu * du_neg / len(ub))
            G = [a + c for a, c in zip(gp, gu)]
            if useN:
                nbt = N_[rng.choice(len(N_), min(len(N_), bs), replace=len(N_) < bs)]
                Hn, zn = fwd(nbt); ln_neg, dn_neg = lneg(zn)
                r_ = rho if mode == "nnpnu_noise" else 0.0
                # negative-class risk from N with contamination r_ = P(mule | cleared):
                # E_neg[l(f,-)] = (E_N[l(f,-)] - r_ * E_P[l(f,-)]) / (1 - r_)
                gpn = grads(pb, Hp, (1 - eta) * (prior * dp_pos - (1 - prior) * r_ / (1 - r_) * dp_neg) / len(pb))
                gn = grads(nbt, Hn, (1 - eta) * (1 - prior) * dn_neg / (1 - r_) / len(nbt))
                G = [a + c + e for a, c, e in zip(G, gpn, gn)]
            step += 1
            for i, (p, g) in enumerate(zip(params, G)):
                g = g + wd * p
                m_[i] = 0.9 * m_[i] + 0.1 * g; v_[i] = 0.999 * v_[i] + 0.001 * g * g
                p -= lr * (m_[i] / (1 - 0.9 ** step)) / (np.sqrt(v_[i] / (1 - 0.999 ** step)) + 1e-8)
    _, z = fwd(f(Xscore))
    return _sigmoid(z), np.zeros(len(Xscore))


def rank01(x):
    return (np.argsort(np.argsort(x, kind="stable"), kind="stable") + 1) / len(x)


# ----------------------------------------------------------------------------- policies
def pol_random(c): return c["rng"].choice(len(c["r"]), c["B"], replace=False)
def pol_risk(c): return np.argsort(-c["r"])[: c["B"]]
def pol_unc(c): return np.argsort(-c["u"])[: c["B"]]


def pol_randrisk(c):
    p = c["r"] + 1e-9; return c["rng"].choice(len(p), c["B"], replace=False, p=p / p.sum())


def _std(X):
    mu, sd = X.mean(0), X.std(0) + 1e-6; return mu, sd


def pol_div(c):
    """k-center greedy on standardized features, starting from the known positives."""
    X = c["Xc"]; mu, sd = _std(X); Z = (X - mu) / sd
    P = (c["XP"] - mu) / sd; P = P[c["rng"].choice(len(P), min(len(P), 300), replace=False)]
    dmin = np.full(len(Z), np.inf, np.float32)
    for i in range(0, len(P), 50):
        dmin = np.minimum(dmin, ((Z[:, None, :] - P[None, i:i + 50, :]) ** 2).sum(-1).min(1)) if len(Z) * 50 * Z.shape[1] < 2e8 \
            else np.minimum(dmin, np.min([((Z - p) ** 2).sum(1) for p in P[i:i + 50]], 0))
    out = []
    for _ in range(c["B"]):
        j = int(np.argmax(dmin)); out.append(j); dmin = np.minimum(dmin, ((Z - Z[j]) ** 2).sum(1)); dmin[j] = -1
    return np.array(out)


def pol_c2al(c):
    """Disagreement between a content-only PU model and a collective PU model (C2AL-style, adapted to PU)."""
    return np.argsort(-np.abs(rank01(c["r"]) - rank01(c["r_coll"])))[: c["B"]]


def pol_pax(c):
    """PAX: exploit (risk + graph proximity) and explore (uncertainty x plausibility, one per cluster), pending-aware."""
    B, prm, rng = c["B"], c["prm"], c["rng"]
    nE = int(round(prm["eps"] * B)); nX = B - nE
    s = rank01(c["r"]) + prm["lam"] * rank01(c["g"]) if prm["lam"] > 0 else c["r"]
    order = np.argsort(-s); chosen = list(order[:nX])
    if nE == 0: return np.array(chosen)
    mask = np.ones(len(s), bool); mask[chosen] = False
    e = c["u"] * np.sqrt(c["r"])
    if prm["gamma"] > 0: e = e / (1 + prm["gamma"] * c["pend_nb"])
    if prm.get("xpool", 0) > 0:      # local exploration: only among the top xpool*B accounts by risk
        top = np.zeros(len(s), bool); top[np.argsort(-c["r"])[: int(prm["xpool"] * B)]] = True; mask &= top
    e = np.where(mask, e, -np.inf)
    if prm.get("diverse", True):
        X = c["Xc"]; mu, sd = _std(X); Z = (X - mu) / sd
        sub = rng.choice(len(Z), min(len(Z), 20000), replace=False)
        km = MiniBatchKMeans(nE, random_state=int(rng.integers(1 << 30)), n_init=1, batch_size=4096).fit(Z[sub])
        lab = km.predict(Z)
        best = pd.DataFrame({"lab": lab, "e": e}).query("e > -inf").sort_values("e", ascending=False).drop_duplicates("lab")
        pick = list(best.index.values[:nE])
        if len(pick) < nE:
            rest = np.argsort(-e); pick += [i for i in rest if i not in set(pick)][: nE - len(pick)]
    else:
        pick = list(np.argsort(-e)[:nE])
    return np.array(chosen + pick)


POLICIES = dict(random=pol_random, risk=pol_risk, unc=pol_unc, div=pol_div, c2al=pol_c2al, randrisk=pol_randrisk, pax=pol_pax)
PAX_DEFAULT = dict(eps=0.2, lam=0.5, gamma=1.0, diverse=True)


# ----------------------------------------------------------------------------- simulation
def simulate(name, policy, seed, cfg, prm=None, t_start=1, t_end=None, data=None, verbose=False, record_selections=False,
             oracle_override=None, exo_override=None):
    data = data or load(name)
    if cfg.get("local_only") and isinstance(data, EllipticData): data.nfeat = 93   # 93 local features (time step excluded)
    T = data.T if t_end is None else t_end
    n = data.n
    mr_true = data._mule_round if oracle_override is None else oracle_override
    oracle = Oracle(mr_true, cfg, seed, mr_exo=exo_override)
    rng = np.random.default_rng(seed)
    hold = np.random.default_rng(12345).random(n) < cfg["holdout"]       # fixed per dataset, never in the pool
    # budget: kappa x (#non-holdout mules that appear during the selection window) / (#selection rounds)
    mr_eval = oracle.mule_round(np.arange(n))
    M = int(((mr_eval >= t_start - 1) & (mr_eval < T - 1) & ~hold).sum()) if t_start > 1 else int(((mr_eval >= 0) & (mr_eval < T - 1) & ~hold).sum())
    B = cfg.get("B") or max(1, int(round(cfg["kappa"] * M / (T - t_start))))  # experimental constant
    P = np.zeros(n, bool)          # observed positives (may include false alarms)
    pend = np.zeros(n, bool); cool = np.full(n, -10 ** 6); visits = np.zeros(n, np.int16)
    clearedN = np.zeros(n, bool)
    RM = np.zeros(n, bool); new_clear = 0     # risk-matched control set; cleared outcomes that arrived this round
    queue = []                     # (arrival_round, idx, obs)
    strict = cfg.get("v3", False)  # protocol v3: hold-out never in training; re-investigated (pending) accounts leave N
    rp = None
    if policy == "replay":         # frozen investigation log: selections (and risk-matched candidates) from a logged run
        L0 = json.load(open(cfg["replay_file"])); rp = {int(k): np.array(v, int) for k, v in L0["sels_by_t"].items()}
        rp_rm = {int(k): np.array(v, int) for k, v in L0.get("rm_by_t", {}).items()}
    sels_by_t, rm_by_t = {}, {}
    tr = dict(clear_after_P=0, report_pending=0, report_cleared=0, reinvestigated=0, expired_N=0, dup_credit=0)  # state-transition counters (A04)
    Pprev = np.zeros(n, bool)
    n_conf_own = n_out_own = 0     # observable: own outcomes that arrived, and how many were confirmations
    log, det_rows, ckpt, sels = [], [], [], []
    v4 = cfg.get("v4", False)      # protocol v4: event ledger; credit = active at selection; primary = first discovery
    if v4: strict = True
    inv_led, rep_led = [], []      # ledger: investigations (i, t_sel, t_arr, obs, active_at_sel, credit) and reports (i, t)
    reported_at = np.full(n, -1)   # round of external report (observable), -1 = none
    det_op = np.zeros(n, bool)     # secondary endpoint: own confirmations of accounts active at selection, after a report too
    deg_clear = np.zeros(n, np.int64)   # clearance-aware policy: observable degree when the account was last cleared
    clr_aware = cfg.get("clr_aware")
    detected = np.zeros(n, bool); n_inv = 0; n_fa = 0
    prm = {**PAX_DEFAULT, **(prm or {})}
    for t in range(1, T):
        data.advance_to(t); arr_clear = arr_active = arr_future = 0
        # 1) results that have matured by round t
        keep = []
        for qe in queue:
            ta, idx, obs = qe[:3]; tsel = qe[3] if len(qe) > 3 else None
            if ta <= t:
                pend[idx] = False
                tr["clear_after_P"] += int((P[idx] & ~obs).sum())          # clearance ignored: P is absorbing
                P[idx[obs]] = True
                cool[idx[~obs]] = t; clearedN[idx[~obs]] = True; new_clear += int((~obs).sum())
                n_conf_own += int(obs.sum()); n_out_own += len(obs)
                ca = idx[~obs]; arr_clear += len(ca)                    # evaluation-only contamination at clearance time
                arr_active += int(((mr_eval[ca] >= 0) & (mr_eval[ca] < ta)).sum()); arr_future += int((mr_eval[ca] >= ta).sum())
                if v4:   # evaluation only: credit requires the account to be an active mule when it was selected
                    tm = oracle.is_true_mule(idx, tsel)
                    first = reported_at[idx] < 0                       # outcomes of round t are processed before reports of round t
                    hit = idx[obs & tm & first & ~detected[idx]]
                    tr["dup_credit"] += int((obs & tm & detected[idx]).sum())
                    tr["own_after_report"] = tr.get("own_after_report", 0) + int((obs & tm & ~first & ~det_op[idx]).sum())
                    tr["false_conf_preonset"] = tr.get("false_conf_preonset", 0) + int((obs & ~tm & oracle.is_true_mule(idx, ta)).sum())
                    det_op[idx[obs & tm]] = True
                    for i, o_, a_ in zip(idx.tolist(), obs.tolist(), tm.tolist()):
                        inv_led.append((i, tsel, ta, int(o_), int(a_), int(o_ and a_ and reported_at[i] < 0 and not detected[i])))
                    detected[hit] = True
                    det_rows += [(int(i), int(oracle.mule_round([i])[0]), ta) for i in hit]
                    n_fa += int((obs & ~tm).sum())
                else:
                    tm = oracle.is_true_mule(idx, ta)  # evaluation only
                    hit = idx[obs & tm & ~detected[idx]]; tr["dup_credit"] += int((obs & tm & detected[idx]).sum())  # no double credit
                    detected[hit] = True
                    det_rows += [(int(i), int(oracle.mule_round([i])[0]), ta) for i in hit]
                    n_fa += int((obs & ~tm).sum())
                if clr_aware and (~obs).any():   # observable: degree at clearance time
                    s_, d_ = data.edges_before(t); dg = np.bincount(np.r_[s_, d_], minlength=n); deg_clear[idx[~obs]] = dg[idx[~obs]]
            else:
                keep.append(qe)
        queue = keep
        exo = oracle.exogenous(t, P | hold)
        ex_ = np.zeros(n, bool); ex_[exo] = True
        tr["report_pending"] += int((ex_ & pend).sum()); tr["report_cleared"] += int((ex_ & clearedN & ~P).sum())
        P[exo] = True
        if v4:
            reported_at[exo] = t; rep_led += [(int(i), t) for i in exo]
        if strict:
            assert not (Pprev & ~P).any(), "P must be absorbing"
            assert not (P & hold).any(), "hold-out must never receive an observed label"
            Pprev = P.copy()
        if t < t_start:
            continue
        # 2) candidate pool and features
        avail = data.available() & ~hold
        cand = np.flatnonzero(avail & ~P & ~pend & (t - cool > cfg["cooldown"]))
        if clr_aware:   # policy rule (observable only): a cleared account re-enters only after k new transactions since clearance
            cc = cand[clearedN[cand]]
            if len(cc):
                s_, d_ = data.edges_before(t); dg = np.bincount(np.r_[s_, d_], minlength=n)
                drop = cc[(dg[cc] - deg_clear[cc]) < clr_aware["k"]]
                cand = np.setdiff1d(cand, drop, assume_unique=True)
        Uidx = np.flatnonzero(avail & ~P)        # note: data.available() & ~hold already applied to `avail`
        Pidx = np.flatnonzero(P & ~hold & data.available())
        Xc = data.X(cand)
        ctx = dict(B=min(B, len(cand)), rng=rng, prm=prm, Xc=Xc)
        ck = (t % 5 == 0) or t == T - 1
        if strict:
            assert not hold[cand].any() and not P[cand].any() and not pend[cand].any()
        if policy == "replay" and (len(Pidx) < 10 or not ck):   # frozen log: logged selection, no learner fit needed
            sel = np.searchsorted(cand, rp.get(t, np.array([], int))); r = None
            assert np.array_equal(cand[sel], rp.get(t, np.array([], int))), "replay: logged account not in candidate pool"
        elif len(Pidx) < 10 and policy != "oracle":   # cold start: same unsupervised rule for every policy
            sub = rng.choice(len(Xc), min(len(Xc), 20000), replace=False)
            iso = IsolationForest(n_estimators=100, random_state=int(rng.integers(1 << 30)), n_jobs=int(os.environ.get("NJ", 4))).fit(Xc[sub])
            sel = np.argsort(iso.score_samples(Xc))[: ctx["B"]]
            r = None
        else:
            Nmask = clearedN & avail & ~P
            if strict: Nmask &= ~pend                                                 # N -> Q on re-investigation
            if strict:   # protocol v3 invariants on the training sets
                assert not hold[Pidx].any() and not hold[Uidx].any() and not (Nmask & (hold | P | pend)).any()
            if cfg.get("n_expiry"): tr["expired_N"] += int((Nmask & ((t - cool) > cfg["n_expiry"])).sum()); Nmask &= (t - cool) <= cfg["n_expiry"]          # cleared outcomes expire after E rounds
            if cfg.get("dedup") and cfg.get("use_cleared"): Uidx = np.flatnonzero(avail & ~P & ~Nmask)
            XP = data.X(Pidx); XU = data.X(Uidx)
            XN = data.X(np.flatnonzero(Nmask)) if cfg.get("use_cleared") else None
            if cfg.get("rand_neg"):   # control: as many random unlabeled accounts as there are cleared ones
                nC = int(Nmask.sum()); pool_u = np.flatnonzero(avail & ~P & ~clearedN)
                if cfg.get("verified"):   # DIAGNOSTIC ONLY: oracle removes true mules from the control negatives
                    pool_u = pool_u[~(oracle.mule_round(pool_u) >= 0)]
                XN = data.X(rng.choice(pool_u, min(nC, len(pool_u)), replace=False)) if nC > 0 else None
            if cfg.get("risk_match"):  # control: never-investigated accounts ranked just below the selected ones
                Rm = RM & avail & ~P & ~clearedN
                XN = data.X(np.flatnonzero(Rm)) if Rm.any() else None
            hidx = np.flatnonzero(hold & data.available()) if ck else np.array([], int)
            Xs = np.vstack([Xc, data.X(hidx)]) if ck else Xc
            lrn = cfg.get("learner", "pu")
            if lrn in ("nnpu", "nnpnu", "nnpnu_noise"):
                rho = 0.0
                if lrn == "nnpnu_noise":   # P(mule | cleared) from observable confirm rate and the bank's assumed error rates
                    a0, b0 = cfg.get("alpha_assumed", 0.005), cfg.get("beta_assumed", 0.1)
                    rr = n_conf_own / max(n_out_own, 1); q = float(np.clip((rr - a0) / (1 - b0 - a0), 1e-4, 0.9999))
                    rho = b0 * q / (b0 * q + (1 - a0) * (1 - q))
                r_all, u_all = nn_pu(XP, XU, XN, Xs, rng, mode=lrn, prior=cfg.get("prior", 0.01), eta=cfg.get("eta", 0.5), rho=rho,
                                     hidden=cfg.get("hidden", 64), epochs=cfg.get("epochs", 20), lr=cfg.get("lr", 1e-3))
            else:
                r_all, u_all = bagging_pu(XP, XU, Xs, rng, K=cfg["K"], naive=cfg.get("naive", False), XN=XN,
                                          mode=lrn, eta=cfg.get("eta", 0.5))
            r, u = r_all[: len(cand)], u_all[: len(cand)]
            if ck and len(hidx):
                yh = oracle.is_true_mule(hidx, t)
                if yh.sum() > 0:
                    sh = r_all[len(cand):]; kB = min(B, len(sh)); top = np.argsort(-sh)[:kB]
                    ckpt.append((t, n_inv, float(average_precision_score(yh, sh)), float(yh.mean()), float(yh[top].mean())))
            ctx.update(r=r, u=u, XP=XP)
            if policy in ("pax", "c2al"):
                s_, d_ = data.edges_before(t)
                A = sp.coo_matrix((np.ones(len(s_), np.float32), (s_, d_)), shape=(n, n)).tocsr()
                A = ((A + A.T) > 0).astype(np.float32)
                p = P.astype(np.float32); Ap = A @ p
                if policy == "pax":
                    g = np.log1p(Ap + 0.5 * (A @ Ap))
                    ctx.update(g=g[cand], pend_nb=(A @ pend.astype(np.float32))[cand])
                if policy == "c2al":
                    deg = np.asarray(A.sum(1)).ravel()
                    coll = lambda idx: np.column_stack([data.X(idx), Ap[idx], Ap[idx] / np.maximum(deg[idx], 1)])
                    ctx["r_coll"], _ = bagging_pu(coll(Pidx), coll(Uidx), coll(cand), rng, K=cfg["K"])
            if policy == "replay":
                sel = np.searchsorted(cand, rp.get(t, np.array([], int)))
                assert np.array_equal(cand[sel], rp.get(t, np.array([], int)))
            elif policy == "oracle":   # DIAGNOSTIC reference: ground truth ranks the candidates (never a real policy)
                tm = oracle.is_true_mule(cand, t).astype(float)
                sel = np.argsort(-(tm + 0.5 * rng.random(len(cand))))[: ctx["B"]]
            else:
                sel = POLICIES[policy](ctx)
            if record_selections and policy != "replay":   # log the next 3B ranked candidates for risk-matched replay controls
                rm_by_t[t] = cand[np.argsort(-r)[ctx["B"]: 4 * ctx["B"]]].tolist()
            if cfg.get("risk_match") and new_clear > 0 and policy != "replay":
                ranked = np.argsort(-r); nxt = ranked[ctx["B"]: ctx["B"] + 3 * new_clear]
                nxt = cand[nxt]; nxt = nxt[~RM[nxt]]
                if cfg.get("verified"): nxt = nxt[~(oracle.mule_round(nxt) >= 0)]   # DIAGNOSTIC ONLY
                RM[nxt[:new_clear]] = True
        if policy == "replay" and cfg.get("risk_match") and new_clear > 0 and t in rp_rm:   # logged ranking (log learner)
            nxt = rp_rm[t]; nxt = nxt[~RM[nxt]]
            if cfg.get("verified"): nxt = nxt[~(oracle.mule_round(nxt) >= 0)]   # DIAGNOSTIC ONLY
            RM[nxt[:new_clear]] = True
        new_clear = 0
        idx = cand[np.asarray(sel, int)]
        sel_pct = float(rank01(r)[np.asarray(sel, int)].mean()) if r is not None else np.nan   # pre-query risk percentile of the selected set
        bvec, xdel = None, 0
        if cfg.get("beta_het"):   # scenario: miss rate depends on observable case complexity (degree in the graph so far)
            s_, d_ = data.edges_before(t); deg = np.bincount(np.r_[s_, d_], minlength=n)
            med = np.median(deg[avail]); bl, bh = cfg["beta_het"]; bvec = np.where(deg[idx] <= med, bl, bh)
        if cfg.get("workload"):   # scenario: each B pending cases beyond 2B add one round of delay
            xdel = max(0, int(pend.sum()) - cfg.get("workload_k", 2) * B) // max(B, 1)
        tr["reinvestigated"] += int(clearedN[idx].sum())
        obs, delay = oracle.investigate(idx, visits[idx], t, beta_vec=bvec, extra_delay=xdel)
        visits[idx] += 1; pend[idx] = True; n_inv += len(idx)
        for dd in np.unique(delay):
            m = delay == dd; queue.append((t + int(dd), idx[m], obs[m], t))
        if record_selections: sels.append(np.sort(idx)); sels_by_t[t] = np.sort(idx).tolist()
        appeared = int(((mr_eval >= 0) & (mr_eval < t) & ~hold).sum())
        Nm = clearedN & ~P & ~hold; tmN = int((Nm & (mr_eval >= 0) & (mr_eval < t)).sum())   # evaluation only
        log.append(dict(t=t, n_inv=n_inv, n_det=int(detected.sum()), n_det_op=int(det_op.sum()), n_unique=int((visits > 0).sum()), n_fa=n_fa, appeared=appeared, nP=int(P.sum()),
                        pending=int(pend.sum()), cold=r is None, nN=int(Nm.sum()), nN_mule=tmN,
                        nN_future=int((Nm & (mr_eval >= t)).sum()), clr_arr=arr_clear, clr_active=arr_active, clr_future=arr_future,
                        sel_true=int(oracle.is_true_mule(idx, t).sum()), n_sel=int(len(idx)), xdel=int(xdel),
                        sel_beta=float(np.mean(bvec)) if bvec is not None else float(cfg["beta"]),
                        nP_false=int((P & ~((mr_eval >= 0) & (mr_eval < t))).sum()), n_cand=int(len(cand)), sel_pct=sel_pct))
        if verbose:
            print(f"t={t} cand={len(cand)} |P|={len(Pidx)} det={int(detected.sum())} inv={n_inv} fa={n_fa} appeared={appeared}", flush=True)
    if strict: assert len({d[0] for d in det_rows}) == len(det_rows), "duplicate detection credit"
    out = dict(log=log, det=det_rows, ckpt=ckpt, B=B, M=M, sels=sels, sels_by_t=sels_by_t, rm_by_t=rm_by_t, transitions=tr)
    if v4:
        assert not (P & hold).any() and len(set(i for i, *_ in inv_led if hold[i])) == 0, "hold-out investigated"
        assert sum(c for *_, c in inv_led) == int(detected.sum()), "ledger credit mismatch"
        out.update(ledger=dict(inv=inv_led, rep=rep_led))
    return out


BASE_CFG = dict(kappa=0.5, D=3, beta=0.1, alpha=0.005, rho=0.1, cooldown=5, holdout=0.2, K=5, delay_dist="exp")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--policy"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cfg", default="{}"); ap.add_argument("--prm", default="{}"); ap.add_argument("--tag", default="main"); ap.add_argument("--name", default=None)
    ap.add_argument("--t_start", type=int, default=None); ap.add_argument("--t_end", type=int, default=None)
    ap.add_argument("--log_sels", action="store_true")
    a = ap.parse_args()
    cfg = {**BASE_CFG, **json.loads(a.cfg)}
    data = load(a.data)
    t_start = a.t_start if a.t_start is not None else max(1, data.meta.get("eval_start", 1))
    t0 = time.time()
    res = simulate(a.data, a.policy, a.seed, cfg, json.loads(a.prm), t_start=t_start, t_end=a.t_end, data=data, verbose=True, record_selections=a.log_sels)
    res.pop("sels", None)
    res.update(cfg=cfg, prm=json.loads(a.prm), data=a.data, policy=a.policy, seed=a.seed, t_start=t_start, secs=time.time() - t0)
    os.makedirs(f"{ROOT}/results/{a.tag}", exist_ok=True)
    json.dump(res, open(f"{ROOT}/results/{a.tag}/{a.name or a.data + '_' + a.policy}_s{a.seed}.json", "w"))
    print("done", round(time.time() - t0, 1), "s")
