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

ROOT = os.environ.get("P4_ROOT", os.path.dirname(os.path.abspath(__file__)))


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
        self.u_obs = rng.random((n, 4), dtype=np.float32)       # investigator error coin, per (account, k-th visit)
        self.u_del = rng.random((n, 4), dtype=np.float32)       # delay draw, per (account, k-th visit)
        self.exo_coin = rng.random(n, dtype=np.float32) < cfg["rho"]
        self.exo_delay = 1 + np.floor(-np.log1p(-rng.random(n)) * 2 * max(cfg["D"], 0.5)).astype(int)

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

    def investigate(self, idx, visit, t):
        """Returns (observed_positive, delay). A mule is only detectable once its illicit activity has happened (< t)."""
        truth = (self._mr[idx] >= 0) & (self._mr[idx] < t)
        u = self.u_obs[idx, np.minimum(visit, 3)]
        obs = np.where(truth, u >= self.cfg["beta"], u < self.cfg["alpha"])
        return obs, self._delay(self.u_del[idx, np.minimum(visit, 3)])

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
    log, det_rows, ckpt, sels = [], [], [], []
    detected = np.zeros(n, bool); n_inv = 0; n_fa = 0
    prm = {**PAX_DEFAULT, **(prm or {})}
    for t in range(1, T):
        data.advance_to(t)
        # 1) results that have matured by round t
        keep = []
        for (ta, idx, obs) in queue:
            if ta <= t:
                pend[idx] = False
                P[idx[obs]] = True
                cool[idx[~obs]] = t; clearedN[idx[~obs]] = True; new_clear += int((~obs).sum())
                tm = oracle.is_true_mule(idx, ta)  # evaluation only
                hit = idx[obs & tm & ~detected[idx]]
                detected[hit] = True
                det_rows += [(int(i), int(oracle.mule_round([i])[0]), ta) for i in hit]
                n_fa += int((obs & ~tm).sum())
            else:
                keep.append((ta, idx, obs))
        queue = keep
        exo = oracle.exogenous(t, P | hold)
        P[exo] = True
        if t < t_start:
            continue
        # 2) candidate pool and features
        avail = data.available() & ~hold
        cand = np.flatnonzero(avail & ~P & ~pend & (t - cool > cfg["cooldown"]))
        Uidx = np.flatnonzero(avail & ~P)
        Pidx = np.flatnonzero(P & ~hold & data.available())
        Xc = data.X(cand)
        ctx = dict(B=min(B, len(cand)), rng=rng, prm=prm, Xc=Xc)
        if len(Pidx) < 10 and policy != "oracle":   # cold start: same unsupervised rule for every policy
            sub = rng.choice(len(Xc), min(len(Xc), 20000), replace=False)
            iso = IsolationForest(n_estimators=100, random_state=int(rng.integers(1 << 30)), n_jobs=int(os.environ.get("NJ", 4))).fit(Xc[sub])
            sel = np.argsort(iso.score_samples(Xc))[: ctx["B"]]
            r = None
        else:
            Nmask = clearedN & avail & ~P
            if cfg.get("n_expiry"): Nmask &= (t - cool) <= cfg["n_expiry"]          # cleared outcomes expire after E rounds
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
            ck = (t % 5 == 0) or t == T - 1
            hidx = np.flatnonzero(hold & data.available()) if ck else np.array([], int)
            Xs = np.vstack([Xc, data.X(hidx)]) if ck else Xc
            r_all, u_all = bagging_pu(XP, XU, Xs, rng, K=cfg["K"], naive=cfg.get("naive", False), XN=XN,
                                      mode=cfg.get("learner", "pu"), eta=cfg.get("eta", 0.5))
            r, u = r_all[: len(cand)], u_all[: len(cand)]
            if ck and len(hidx):
                yh = oracle.is_true_mule(hidx, t)
                if yh.sum() > 0:
                    ckpt.append((t, n_inv, float(average_precision_score(yh, r_all[len(cand):])), float(yh.mean())))
            ctx.update(r=r, u=u, XP=XP)
            if policy in ("pax", "c2al") or record_selections:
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
            if policy == "oracle":   # DIAGNOSTIC upper bound: ground truth ranks the candidates (never a real policy)
                tm = oracle.is_true_mule(cand, t).astype(float)
                sel = np.argsort(-(tm + 0.5 * rng.random(len(cand))))[: ctx["B"]]
            else:
                sel = POLICIES[policy](ctx)
            if cfg.get("risk_match") and new_clear > 0:
                ranked = np.argsort(-r); nxt = ranked[ctx["B"]: ctx["B"] + 3 * new_clear]
                nxt = cand[nxt]; nxt = nxt[~RM[nxt]]
                if cfg.get("verified"): nxt = nxt[~(oracle.mule_round(nxt) >= 0)]   # DIAGNOSTIC ONLY
                RM[nxt[:new_clear]] = True
        new_clear = 0
        idx = cand[np.asarray(sel, int)]
        sel_pct = float(rank01(r)[np.asarray(sel, int)].mean()) if r is not None else np.nan   # pre-query risk percentile of the selected set
        obs, delay = oracle.investigate(idx, visits[idx], t)
        visits[idx] += 1; pend[idx] = True; n_inv += len(idx)
        for dd in np.unique(delay):
            m = delay == dd; queue.append((t + int(dd), idx[m], obs[m]))
        if record_selections: sels.append(np.sort(idx))
        appeared = int(((mr_eval >= 0) & (mr_eval < t) & ~hold).sum())
        Nm = clearedN & ~P & ~hold; tmN = int((Nm & (mr_eval >= 0) & (mr_eval < t)).sum())   # evaluation only
        log.append(dict(t=t, n_inv=n_inv, n_det=int(detected.sum()), n_fa=n_fa, appeared=appeared, nP=int(P.sum()),
                        pending=int(pend.sum()), cold=r is None, nN=int(Nm.sum()), nN_mule=tmN,
                        nP_false=int((P & ~((mr_eval >= 0) & (mr_eval < t))).sum()), n_cand=int(len(cand)), sel_pct=sel_pct))
        if verbose:
            print(f"t={t} cand={len(cand)} |P|={len(Pidx)} det={int(detected.sum())} inv={n_inv} fa={n_fa} appeared={appeared}", flush=True)
    return dict(log=log, det=det_rows, ckpt=ckpt, B=B, M=M, sels=sels)


BASE_CFG = dict(kappa=0.5, D=3, beta=0.1, alpha=0.005, rho=0.1, cooldown=5, holdout=0.2, K=5, delay_dist="exp")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--policy"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cfg", default="{}"); ap.add_argument("--prm", default="{}"); ap.add_argument("--tag", default="main"); ap.add_argument("--name", default=None)
    ap.add_argument("--t_start", type=int, default=None); ap.add_argument("--t_end", type=int, default=None)
    a = ap.parse_args()
    cfg = {**BASE_CFG, **json.loads(a.cfg)}
    data = load(a.data)
    t_start = a.t_start if a.t_start is not None else max(1, data.meta.get("eval_start", 1))
    t0 = time.time()
    res = simulate(a.data, a.policy, a.seed, cfg, json.loads(a.prm), t_start=t_start, t_end=a.t_end, data=data, verbose=True)
    res.update(cfg=cfg, prm=json.loads(a.prm), data=a.data, policy=a.policy, seed=a.seed, t_start=t_start, secs=time.time() - t0)
    os.makedirs(f"{ROOT}/results/{a.tag}", exist_ok=True)
    json.dump(res, open(f"{ROOT}/results/{a.tag}/{a.name or a.data + '_' + a.policy}_s{a.seed}.json", "w"))
    print("done", round(time.time() - t0, 1), "s")
