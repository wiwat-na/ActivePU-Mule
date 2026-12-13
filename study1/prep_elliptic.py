"""Elliptic: nodes = transactions. Pool = labelled nodes only (simulator can only answer for them).
Output data/elliptic/{X.npy (all nodes, 165 feats excl. time step), node_round.npy, mule_round.npy, edges.npy, meta.json}"""
import os, json, numpy as np, pandas as pd
import sys; D = sys.argv[1]; out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "elliptic"); os.makedirs(out, exist_ok=True)
f = pd.read_csv(f"{D}/elliptic_txs_features.csv", header=None)
ids = f[0].values; rnd = f[1].values.astype(np.int16) - 1          # time steps 1..49 -> rounds 0..48
X = f.iloc[:, 2:].values.astype(np.float32)
c = pd.read_csv(f"{D}/elliptic_txs_classes.csv").set_index("txId")["class"].reindex(ids).values
lab = np.where(c == "1", 1, np.where(c == "2", 0, -1)).astype(np.int8)
mule_round = np.where(lab == 1, rnd, -1).astype(np.int16)
idx = pd.Index(ids); e = pd.read_csv(f"{D}/elliptic_txs_edgelist.csv")
E = np.stack([idx.get_indexer(e.txId1), idx.get_indexer(e.txId2)], 1).astype(np.int32)
np.save(f"{out}/X.npy", X); np.save(f"{out}/node_round.npy", rnd); np.save(f"{out}/mule_round.npy", mule_round)
np.save(f"{out}/labelled.npy", lab >= 0); np.save(f"{out}/edges.npy", E)
meta = dict(round_hours=24 * 14, T=49, eval_start=17, dev_rounds=[0, 16], n_acc=len(ids), n_pool=int((lab >= 0).sum()), n_mule=int((lab == 1).sum()),
            mules_per_round=np.bincount(rnd[lab == 1], minlength=49).tolist())
json.dump(meta, open(f"{out}/meta.json", "w"), indent=1); print(meta)
