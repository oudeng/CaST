#!/usr/bin/env python
"""T2.5.1b -- the feasible stratum discriminator (query-time only).

What it decides
---------------
Given a Q-H query, predict whether it is L-zero, i.e. whether the query shares
no content token with any gold parent -- the stratum on which Phase 2 found the
structural branch to help. The prediction gates the structural branch.

INTEGRITY CONTRACT (the crux of this task)
------------------------------------------
The discriminator may see, per query:
  * the query text itself (it is the input);
  * the top-k candidates the TEXT index returns for it, i.e. their node ids,
    canonical labels, synonyms and cosine scores. The text index is a shipped
    component of every system compared here (`euclid_text` IS that index), the
    node labels are the ontology's own public content, and the cosines are the
    index's own output. All of it exists before any answer is known.
  * frozen corpus statistics: the adaptive stopword list (from the ontology's
    node labels, D12) and the query-frame token list (from TRAIN query texts).

The discriminator NEVER sees: the gold parents of the query, its ancestors, the
correct stratum at inference time, the relevance judgements, any test-split
label, or any statistic estimated on val/test outcomes other than the two
frozen scalars (k, tau) selected on the val split.

Supervision uses the TRAIN split's own gold parents to produce y, which is the
ordinary meaning of "training on the train split"; k, the regularisation
strength and the routing threshold are chosen on val and then frozen.

One inherited assumption is stated explicitly: candidates equal to the query's
focus node are removed, exactly as `retrieve_euclidean_text` does for every
system in this paper (a Q-H query must not be answered by its own subject). It
is a property of the retrieval contract, not extra information about the answer,
but because it materially affects `max_containment` the script also fits a
variant WITHOUT the exclusion and reports both AUCs.

Outputs (data_R1/routing/disc/)
  feat_<ds>_<proto>_s<seed>.npz          per-split features, y, qids
  disc_<ds>_<proto>_s<seed>.json         frozen model + selection trace
  p_<ds>_<proto>_s<seed>.csv             per-query router probability, all splits
  disc_metrics.csv                       accuracy / P / R / F1 / AUC on test
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t251_common import (ADAPTIVE_THRESHOLD, DATASETS, GEOMETRY, PROTOCOLS, REPO,
                         ROUT, SEEDS, answerable_qids, cell_name, frame_stopwords,
                         layer_maps, load_split, node_meta, run_dir, stopword_sets)

from hyem.eval.stratify import normalize, tokens
from hyem.indexing.hnsw import load_hnsw

K_GRID = [5, 10, 20, 50]
K_MAX = 50
C_GRID = [0.01, 0.1, 1.0, 10.0]
FEATURE_DIM_CELL = 256          # the text index is dim-independent; read it from
GEOM_CELL = GEOMETRY            # one representative cell of the (ds, proto, seed)

FEATURES = [
    # -- lexical: query text vs the candidate labels the text index returned ---
    "max_containment",          # some candidate's label is a substring of the query
    "containment_rank_inv",     # 1/(1+rank) of the first such candidate, else 0
    "max_containment_syn",      # same, allowing candidate synonyms
    "max_jaccard",              # best token Jaccard, adaptive stopwords (D12)
    "mean_jaccard5",            # mean Jaccard over the top 5
    "max_cover_cand",           # best |q & c| / |c|  (how much of a label the query covers)
    "frac_share_token",         # share of candidates with >=1 content token in common
    "max_jaccard_raw",          # Jaccard without stripping the query frame
    # -- shape of the text index's own score profile --------------------------
    "max_cos", "mean_cos", "cos_gap12", "cos_decay", "std_cos",
    # -- the query on its own -------------------------------------------------
    "n_content_tokens", "n_raw_tokens",
]


# --------------------------------------------------------------------------- #
# stage 1: dump the text index's top-K_MAX for every Q-H query of every split
# --------------------------------------------------------------------------- #
def dump_retrieval(ds: str, proto: str, seed: int, exclude_focus: bool = True,
                   run=None, idx_E=None) -> dict:
    """Top-K_MAX text-index candidates for every Q-H query of every split.

    `run` / `idx_E` let a caller point this at another run tree and supply an
    already-open (or rebuilt) index; both default to the T2.5.1 full-scale tree
    so the 3-seed behaviour is unchanged.
    """
    run = run_dir(ds, GEOM_CELL, proto, FEATURE_DIM_CELL, seed) if run is None else Path(run)
    nm = node_meta(run)
    node_ids = nm["node_ids"]
    e_nodes = np.load(run / "emb_nodes.npy").astype(np.float32)
    if idx_E is None:
        idx_E = load_hnsw(run / "indexes" / "index_text.bin", dim=e_nodes.shape[1],
                          space="cosine", ef_search=100)

    out = {}
    for split in ("train", "val", "test"):
        items = [q for q in load_split(run, split) if q["type"] == "QH"]
        n = len(items)
        cand = np.zeros((n, K_MAX), dtype=np.int32)
        cos = np.zeros((n, K_MAX), dtype=np.float32)
        for i, q in enumerate(items):
            lab, dist = idx_E.knn_query(q["e_q"].reshape(1, -1), k=K_MAX + 1)
            lab, dist = lab[0], dist[0]
            keep = np.ones(lab.size, dtype=bool)
            if exclude_focus and q.get("focus_id") is not None:
                keep = np.array([node_ids[int(j)] != q["focus_id"] for j in lab])
            lab, dist = lab[keep][:K_MAX], dist[keep][:K_MAX]
            m = lab.size
            cand[i, :m] = lab
            cos[i, :m] = 1.0 - dist          # hnswlib cosine space: d = 1 - cos
            if m < K_MAX:                    # pad with the worst seen score
                cand[i, m:] = lab[-1] if m else 0
                cos[i, m:] = cos[i, m - 1] if m else 0.0
        out[split] = {"qids": [q["qid"] for q in items],
                      "texts": [q.get("text", "") for q in items],
                      "cand": cand, "cos": cos, "items": items}
    out["_run"] = run
    out["_nm"] = nm
    return out


# --------------------------------------------------------------------------- #
# stage 2: features
# --------------------------------------------------------------------------- #
def per_candidate(dump: dict, sw_adaptive: set, sw_frame: set) -> dict:
    """Per-(query, candidate) lexical quantities at K_MAX, computed once.

    Features for any k <= K_MAX are prefix reductions of these arrays, so the
    k sweep costs no extra string work.
    """
    nm = dump["_nm"]
    node_ids = nm["node_ids"]
    id2name, id2syn = nm["id2name"], nm["id2syn"]
    sw_full = sw_adaptive | sw_frame

    norm_lab = [normalize(id2name.get(nid, "")) for nid in node_ids]
    tok_lab = [tokens(id2name.get(nid, ""), stopwords=sw_full) for nid in node_ids]
    tok_lab_raw = [tokens(id2name.get(nid, ""), stopwords=sw_adaptive) for nid in node_ids]
    norm_syn = [[normalize(s) for s in id2syn.get(nid, [])] for nid in node_ids]

    out = {}
    for split in ("train", "val", "test"):
        d = dump[split]
        n = len(d["qids"])
        C = {name: np.zeros((n, K_MAX), dtype=np.float32)
             for name in ("contain", "contain_syn", "jac", "jac_raw", "cover", "share")}
        qmeta = np.zeros((n, 2), dtype=np.float32)
        for i in range(n):
            text = d["texts"][i]
            qn = normalize(text)
            qt = tokens(text, stopwords=sw_full)
            qt_raw = tokens(text, stopwords=sw_adaptive)
            qmeta[i] = (len(qt), len(tokens(text, drop_stopwords=False)))
            for r, cj in enumerate(d["cand"][i]):
                cj = int(cj)
                lab = norm_lab[cj]
                C["contain"][i, r] = 1.0 if (lab and lab in qn) else 0.0
                C["contain_syn"][i, r] = 1.0 if any(s and s in qn for s in norm_syn[cj]) else 0.0
                tl = tok_lab[cj]
                inter = len(qt & tl)
                u = len(qt | tl)
                C["jac"][i, r] = inter / u if u else 0.0
                C["share"][i, r] = 1.0 if inter else 0.0
                C["cover"][i, r] = inter / len(tl) if tl else 0.0
                tlr = tok_lab_raw[cj]
                ur = len(qt_raw | tlr)
                C["jac_raw"][i, r] = (len(qt_raw & tlr) / ur) if ur else 0.0
        out[split] = {"C": C, "qmeta": qmeta, "cos": d["cos"]}
    return out


def build_features(pc: dict, k: int) -> dict:
    """Feature matrix per split for a given top-k. Pure query-time inputs."""
    out = {}
    for split, D in pc.items():
        C, qmeta, cos = D["C"], D["qmeta"], D["cos"][:, :k].astype(np.float64)
        contain = C["contain"][:, :k]
        first = np.argmax(contain > 0, axis=1)
        has = contain.max(axis=1)
        X = np.column_stack([
            has,
            np.where(has > 0, 1.0 / (1.0 + first), 0.0),
            C["contain_syn"][:, :k].max(axis=1),
            C["jac"][:, :k].max(axis=1),
            C["jac"][:, :min(k, 5)].mean(axis=1),
            C["cover"][:, :k].max(axis=1),
            C["share"][:, :k].mean(axis=1),
            C["jac_raw"][:, :k].max(axis=1),
            cos.max(axis=1), cos.mean(axis=1),
            cos[:, 0] - (cos[:, 1] if k > 1 else cos[:, 0]),
            cos[:, 0] - cos[:, -1], cos.std(axis=1),
            qmeta[:, 0], qmeta[:, 1],
        ]).astype(np.float32)
        out[split] = X
    return out


# --------------------------------------------------------------------------- #
# stage 3: fit / select / freeze
# --------------------------------------------------------------------------- #
def fit_eval(Xtr, ytr, Xva, yva, Xte, yte, model: str, C: float, seed: int = 0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(Xtr)
    A, B, Cc = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
    if model == "logreg":
        clf = LogisticRegression(C=C, max_iter=2000, random_state=seed)
    elif model == "mlp":
        clf = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1.0 / max(C, 1e-9),
                            max_iter=600, random_state=seed, early_stopping=True,
                            n_iter_no_change=20)
    else:
        raise ValueError(model)
    clf.fit(A, ytr)
    p = {"train": clf.predict_proba(A)[:, 1],
         "val": clf.predict_proba(B)[:, 1],
         "test": clf.predict_proba(Cc)[:, 1]}
    auc = {s: float(roc_auc_score(y, p[s])) if len(set(y)) > 1 else float("nan")
           for s, y in (("train", ytr), ("val", yva), ("test", yte))}
    return clf, sc, p, auc


def cls_metrics(y, p, thr):
    from sklearn.metrics import roc_auc_score
    yhat = (p >= thr).astype(int)
    tp = int(((yhat == 1) & (y == 1)).sum()); fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum()); tn = int(((yhat == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"n": int(len(y)), "base_rate": float(y.mean()), "threshold": float(thr),
            "accuracy": (tp + tn) / max(1, len(y)), "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "specificity": tn / (tn + fp) if tn + fp else 0.0,
            "auc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan"),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "routed_share": float((p >= thr).mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--protocols", nargs="*", default=PROTOCOLS)
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    ap.add_argument("--no_focus_exclusion", action="store_true",
                    help="robustness variant: keep the query's own node as a candidate")
    args = ap.parse_args()

    (ROUT / "disc").mkdir(parents=True, exist_ok=True)
    tag = "_nofx" if args.no_focus_exclusion else ""
    rows = []
    for ds in args.datasets:
        for proto in args.protocols:
            for seed in args.seeds:
                key = f"{ds}_{proto}_s{seed}{tag}"
                run = run_dir(ds, GEOM_CELL, proto, FEATURE_DIM_CELL, seed)
                if not (run / "emb_nodes.npy").exists():
                    print(f"[skip] {key}: no run")
                    continue
                nm = node_meta(run)
                sws = stopword_sets(nm["id2name"], ADAPTIVE_THRESHOLD)

                dump = dump_retrieval(ds, proto, seed,
                                      exclude_focus=not args.no_focus_exclusion)
                sw_frame = frame_stopwords([t for t in dump["train"]["texts"]])

                # labels: the true stratum under D12 (adaptive @2%) and, for the
                # SM, under the historical `default` rule.
                lab = {}
                for split in ("train", "val", "test"):
                    lm = layer_maps(run, dump[split]["items"], nm["id2name"], sws)
                    lab[split] = lm
                y = {s: np.array([1 if lab[s]["adaptive"].get(q) == "L-zero" else 0
                                  for q in dump[s]["qids"]], dtype=int)
                     for s in ("train", "val", "test")}

                # --- select k and C on val AUC (no test involvement) ----------
                pc = per_candidate(dump, sws["adaptive"], sw_frame)
                best = None
                trace = []
                feat_cache = {}
                for k in K_GRID:
                    F = build_features(pc, k)
                    feat_cache[k] = F
                    for C in C_GRID:
                        _, _, p, auc = fit_eval(F["train"], y["train"], F["val"], y["val"],
                                                F["test"], y["test"], "logreg", C, seed)
                        trace.append({"k": k, "C": C, "model": "logreg",
                                      "auc_train": auc["train"], "auc_val": auc["val"]})
                        if best is None or auc["val"] > best[0]:
                            best = (auc["val"], k, C)
                _, k_star, C_star = best
                F = feat_cache[k_star]

                out_p, out_auc, models = {}, {}, {}
                for model in ("logreg", "mlp"):
                    clf, sc, p, auc = fit_eval(F["train"], y["train"], F["val"], y["val"],
                                               F["test"], y["test"], model, C_star, seed)
                    out_p[model], out_auc[model], models[model] = p, auc, (clf, sc)

                # --- per-query probabilities, all splits ----------------------
                recs = []
                for split in ("train", "val", "test"):
                    for i, q in enumerate(dump[split]["qids"]):
                        recs.append({
                            "qid": q, "split": split,
                            "layer_adaptive": lab[split]["adaptive"].get(q),
                            "layer_default": lab[split]["default"].get(q),
                            "y_lzero": int(y[split][i]),
                            "p_logreg": float(out_p["logreg"][split][i]),
                            "p_mlp": float(out_p["mlp"][split][i]),
                            **{f: float(F[split][i, j]) for j, f in enumerate(FEATURES)},
                        })
                pd.DataFrame(recs).to_csv(ROUT / "disc" / f"p_{key}.csv", index=False)

                # --- frozen artifact ------------------------------------------
                lr, sc = models["logreg"]
                art = {
                    "dataset": ds, "protocol": proto, "seed": seed,
                    "k_star": k_star, "C_star": C_star,
                    "features": FEATURES,
                    "logreg_coef": lr.coef_.ravel().tolist(),
                    "logreg_intercept": float(lr.intercept_[0]),
                    "scaler_mean": sc.mean_.tolist(), "scaler_scale": sc.scale_.tolist(),
                    "auc": {m: out_auc[m] for m in out_auc},
                    "selection_trace": trace,
                    "n_adaptive_stopwords": len(sws["_adaptive_tokens"]),
                    "adaptive_stopwords": sws["_adaptive_tokens"],
                    "frame_stopwords": sorted(sw_frame),
                    "focus_excluded": not args.no_focus_exclusion,
                    "base_rate": {s: float(y[s].mean()) for s in y},
                    "n": {s: int(len(y[s])) for s in y},
                }
                (ROUT / "disc" / f"disc_{key}.json").write_text(json.dumps(art, indent=2))

                for model in ("logreg", "mlp"):
                    for split in ("val", "test"):
                        m = cls_metrics(y[split], out_p[model][split], 0.5)
                        rows.append({"dataset": ds, "protocol": proto, "seed": seed,
                                     "model": model, "split": split, "k_star": k_star,
                                     "C_star": C_star, "focus_excluded": not args.no_focus_exclusion,
                                     **m})
                print(f"[ok  ] {key}: k*={k_star} C*={C_star} "
                      f"AUC val={out_auc['logreg']['val']:.3f} test={out_auc['logreg']['test']:.3f} "
                      f"(mlp test={out_auc['mlp']['test']:.3f}) base={y['test'].mean():.3f}")

    df = pd.DataFrame(rows)
    f = ROUT / "disc" / f"disc_metrics{tag}.csv"
    df.to_csv(f, index=False)
    print(f"[write] {f}  {len(df)} rows")


if __name__ == "__main__":
    main()
