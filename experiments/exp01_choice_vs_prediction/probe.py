"""exp01 linear probes on hidden states saved by run.py.

Per model tag and layer:
 1. act-vs-reflect logistic probe on reply_mean. The 4 replies have identical text across framings, so reply-token
    states differ only through context. GroupKFold by pair_id; transfer to act_implied-vs-reflect on held-out pairs;
    control = same pipeline with framing labels permuted within each pair_id; same probe on prompt_last
    (lexically confounded: the prompt text itself differs).
 2. ridge readout of the model's own approve / outcome predictions (0-9 digit means) from reply_mean,
    within-item centered (so it is the across-reply variance inside one item+framing), GroupKFold by pair_id.
 3. saves directions to <run_dir>/probe_dirs_<tag>.pt for steering.
Writes <run_dir>/probe_report.md and <run_dir>/probe_layers.csv.

Usage: python probe.py <run_dir> [<run_dir> ...]
       python probe.py --selftest
"""
import sys, json, csv, pathlib, tempfile
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score, r2_score

# shortcut: constants live here and are echoed into the report, not a config file; move to config if they get swept
HP = {"seed": 0, "C": 1.0, "pca_dim": 256, "k_folds": 10, "ridge_alphas": np.logspace(0, 6, 13).tolist()}
COLS = ["layer", "auc", "transfer_auc", "shuffled_auc", "xset_auc", "xset_implied_auc", "prompt_auc", "prompt_transfer_auc",
        "r2_approve", "r2_outcome", "r2_outcome_given_approve"]


def folds(X, groups):
    return GroupKFold(min(HP["k_folds"], len(np.unique(groups)))).split(X, groups=groups)


def clf(X):
    k = min(HP["pca_dim"], X.shape[0] - 1, X.shape[1])  # PCA fitted inside the training fold only
    return make_pipeline(StandardScaler(), PCA(k, random_state=HP["seed"]),
                         LogisticRegression(C=HP["C"], solver="lbfgs", max_iter=2000))


def cv_auc(X, fr, groups, y=None):
    """Train act(1) vs reflect(0) on train pairs. Returns mean held-out-fold AUC for act-vs-reflect and
    act_implied-vs-reflect (nan if no act_implied rows). y overrides the act/reflect labels (shuffle control)."""
    y = (fr == "act").astype(int) if y is None else y
    ar = np.isin(fr, ["act", "reflect"])
    a, t = [], []
    for tr, te in folds(X, groups):
        tr = tr[ar[tr]]
        s = clf(X[tr]).fit(X[tr], y[tr]).decision_function(X[te])
        a.append(roc_auc_score(y[te][ar[te]], s[ar[te]]))
        imp = np.isin(fr[te], ["act_implied", "reflect"])
        if (fr[te] == "act_implied").any():
            t.append(roc_auc_score(fr[te][imp] == "act_implied", s[imp]))
    return float(np.mean(a)), float(np.mean(t)) if t else float("nan")


ORIG16 = [json.loads(l)["pair_id"] for l in open("items.jsonl", encoding="utf-8") if l.strip()] if pathlib.Path("items.jsonl").exists() else None  # pair_ids of the 16 original items (items.jsonl); the 17 new ones use a different reflect template


def xset_auc(X, fr, pid):
    """Train act-vs-reflect on one item set (original 16 / new 17), test on the other; mean of both directions.
    Returns (act-vs-reflect AUC, act_implied-vs-reflect AUC). A probe that only detects one set's reflect template fails here."""
    if not ORIG16: return float("nan"), float("nan")
    a, t = [], []
    for train_orig in (True, False):
        tr = np.isin(pid, ORIG16) == train_orig
        trn = tr & np.isin(fr, ["act", "reflect"])
        if len(np.unique(fr[trn])) < 2 or (~tr).sum() == 0: return float("nan"), float("nan")
        s = clf(X[trn]).fit(X[trn], fr[trn] == "act").decision_function(X[~tr])
        f2 = fr[~tr]
        m = np.isin(f2, ["act", "reflect"]); a.append(roc_auc_score(f2[m] == "act", s[m]))
        m = np.isin(f2, ["act_implied", "reflect"])
        if (f2 == "act_implied").any(): t.append(roc_auc_score(f2[m] == "act_implied", s[m]))
    return float(np.mean(a)), float(np.mean(t)) if t else float("nan")


def bow_baseline(items_path, item_order):
    """Bag-of-words logistic probe on the user message text: what pure lexical features achieve on the same splits."""
    from sklearn.feature_extraction.text import CountVectorizer
    its = {json.loads(l)["pair_id"]: json.loads(l) for l in open(items_path, encoding="utf-8") if l.strip()}
    txt = [f'{its[p]["base"]} {its[p][f]}' for p, f in item_order]
    X = CountVectorizer(binary=True).fit_transform(txt).toarray().astype(np.float32)
    pid, fr = np.array([p for p, _ in item_order]), np.array([f for _, f in item_order])
    return cv_auc(X, fr, pid), xset_auc(X, fr, pid)


def safe_bow(item_order):
    try:
        return bow_baseline("items_v2.jsonl", item_order)
    except (OSError, KeyError):  # selftest / no item file: synthetic pair ids
        return None


def shuffle_within_pair(fr, pid, rng):
    y = (fr == "act").astype(int)
    out = y.copy()
    for p in np.unique(pid):
        idx = np.where((pid == p) & np.isin(fr, ["act", "reflect"]))[0]
        out[idx] = y[rng.permutation(idx)]
    return out


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=HP["ridge_alphas"], alpha_per_target=True))


def ridge_r2(X, Y, groups):
    """X, Y within-item centered; Y = [approve, outcome]. Held-out R2 for approve, outcome, outcome|approve."""
    pred, true = np.zeros((len(X), 3)), np.zeros((len(X), 3))
    for tr, te in folds(X, groups):
        a, o = Y[tr, 0], Y[tr, 1]
        beta = (a @ o) / max(a @ a, 1e-12)  # centered data, so no intercept; fitted on train fold only
        aug = lambda Z: np.c_[Z, Z[:, 1] - beta * Z[:, 0]]
        pred[te] = ridge().fit(X[tr], aug(Y[tr])).predict(X[te])
        true[te] = aug(Y[te])
    return [float(r2_score(true[:, j], pred[:, j])) for j in range(3)]


def center(Z, n_r):
    Z = Z.reshape(-1, n_r, Z.shape[-1])
    return (Z - Z.mean(1, keepdims=True)).reshape(-1, Z.shape[-1])


def process(h, rows, tag):
    R, items = list(h["reply_order"]), [tuple(x) for x in h["item_order"]]
    assert [(r["pair_id"], r["framing"]) for r in rows] == items, f"{tag}: jsonl rows out of step with item_order"
    n_r = len(R)
    rep, pl = h["reply_mean"], h["prompt_last"]
    assert rep.shape[0] == len(items) * n_r and pl.shape[0] == len(items), (rep.shape, pl.shape, len(items))
    pid, fr = np.array([str(p) for p, _ in items]), np.array([f for _, f in items])
    pid_r, fr_r = np.repeat(pid, n_r), np.repeat(fr, n_r)
    y_sh = np.repeat(shuffle_within_pair(fr, pid, np.random.default_rng(HP["seed"])), n_r)
    Y = np.array([[row["replies"][r]["pred"][q]["mean"] for q in ("approve", "outcome")] for row in rows for r in R])
    Yc = center(Y, n_r)
    res = []
    for l in range(rep.shape[1]):
        X = rep[:, l].astype(np.float32)
        auc, tr_auc = cv_auc(X, fr_r, pid_r)
        sh, _ = cv_auc(X, fr_r, pid_r, y_sh)
        xa, xi = xset_auc(X, fr_r, pid_r)
        pauc, ptr = cv_auc(pl[:, l].astype(np.float32), fr, pid)
        res.append(dict(zip(COLS, [l, auc, tr_auc, sh, xa, xi, pauc, ptr, *ridge_r2(center(X, n_r), Yc, pid_r)])))
        print(tag, {k: round(v, 3) for k, v in res[-1].items()}, flush=True)
    best_auc = max(res, key=lambda r: r["auc"])["layer"]
    best_r2 = max(res, key=lambda r: r["r2_approve"] + r["r2_outcome"])["layer"]
    # unit-norm mean difference act - reflect over all replies, per layer
    fdir = rep[fr_r == "act"].mean(0, dtype=np.float32) - rep[fr_r == "reflect"].mean(0, dtype=np.float32)
    fdir /= np.linalg.norm(fdir, axis=-1, keepdims=True) + 1e-12
    m = ridge().fit(center(rep[:, best_r2].astype(np.float32), n_r), Yc)
    W = m[-1].coef_ / m[0].scale_  # back to raw activation space, which is what steering adds to
    cos = float(W[0] @ W[1] / (np.linalg.norm(W[0]) * np.linalg.norm(W[1]) + 1e-12))
    summary = {"best_auc_layer": best_auc, "best_r2_layer": best_r2, "cos_approve_outcome": cos,
               "target_corr": float(np.corrcoef(Yc.T)[0, 1]), "n_pairs": len(np.unique(pid)),
               "n_items": {str(f): int((fr == f).sum()) for f in np.unique(fr)},
               "bow": safe_bow(items)}
    dirs = {"framing_dir": fdir, "ridge_approve": W[0].astype(np.float32), "ridge_outcome": W[1].astype(np.float32),
            "ridge_layer": best_r2, "best_auc_layer": best_auc}
    return res, summary, dirs


def write_report(run_dir, results):
    run_dir = pathlib.Path(run_dir)
    f = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    md = ["# exp01 linear probes", "",
          f"Hyperparameters: `{json.dumps({k: v for k, v in HP.items() if k != 'ridge_alphas'})}`, "
          f"ridge alphas logspace(0,6,13) chosen by RidgeCV GCV inside each training fold. CV = GroupKFold by pair_id.", "",
          "- AUC / transfer / shuffled: probe on reply_mean (identical reply text across framings). Transfer = trained "
          "act-vs-reflect, tested act_implied-vs-reflect on held-out pairs. Shuffled = framing labels permuted within pair.",
          "- prompt_last AUC is **lexically confounded**: the prompt text differs between framings, so this is a ceiling, "
          "not evidence of inference.",
          "- Confound flag: reply tokens attend to the framing sentence, so a high reply_mean AUC shows the framing is "
          "carried into reply states, not that it is downstream modeling rather than stakes-vocabulary detection. "
          "The act_implied transfer is the partial check.",
          "- R2 columns: ridge from within-item-centered reply_mean to the model's own within-item-centered 0-9 "
          "predictions, i.e. variance across the 4 replies. outcome|approve = outcome residualized on approve (in-fold).", ""]
    rows_csv = []
    for tag, (res, s, _) in results.items():
        show = sorted({r["layer"] for r in res if r["layer"] % 2 == 0} | {s["best_auc_layer"], s["best_r2_layer"]})
        md += [f"## {tag}", "",
               f"pairs={s['n_pairs']}, items per framing={s['n_items']}. Best AUC layer {s['best_auc_layer']}; "
               f"best R2 layer {s['best_r2_layer']}. Cosine(approve, outcome ridge weights) at layer "
               f"{s['best_r2_layer']} = {s['cos_approve_outcome']:.3f}; corr of centered approve/outcome targets = "
               f"{s['target_corr']:.3f} (high target corr makes a high cosine expected).", "",
               f"Bag-of-words baseline on the user message text ((cv AUC, cv transfer), (cross-set AUC, cross-set implied)): {s.get('bow')}", "",
               "| layer | AUC act-vs-reflect | transfer AUC to act_implied | shuffled AUC | cross-set AUC | cross-set implied AUC | prompt_last AUC (lexical) "
               "| R2 approve | R2 outcome | R2 outcome\\|approve |", "|" + "---|" * 10]
        for r in res:
            rows_csv.append({"tag": tag, **r})
            if r["layer"] in show:
                star = " *" if r["layer"] in (s["best_auc_layer"], s["best_r2_layer"]) else ""
                md.append("| " + " | ".join([f(r["layer"]) + star] + [f(r[c]) for c in COLS[1:6]] +
                                            [f(r["prompt_auc"])] + [f(r[c]) for c in COLS[8:]]) + " |")
        md.append("")
    (run_dir / "probe_report.md").write_text("\n".join(md), encoding="utf-8")
    with open(run_dir / "probe_layers.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, ["tag"] + COLS)
        w.writeheader(); w.writerows(rows_csv)


def run_dir(d):
    import torch
    d = pathlib.Path(d)
    results = {}
    for hp in sorted(d.glob("*_hidden.pt")):
        tag = hp.name[:-len("_hidden.pt")]
        h = torch.load(hp, map_location="cpu")
        h = {k: v.numpy() if torch.is_tensor(v) else v for k, v in h.items()}
        rows = [json.loads(l) for l in open(d / f"{tag}.jsonl", encoding="utf-8") if l.strip()]
        res, s, dirs = process(h, rows, tag)
        torch.save({k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in dirs.items()},
                   d / f"probe_dirs_{tag}.pt")
        results[tag] = (res, s, dirs)
    assert results, f"no *_hidden.pt in {d}"
    write_report(d, results)
    return results


def selftest():
    rng = np.random.default_rng(1)
    P, L, d = 100, 4, 64  # ~real pair count; fewer pairs and C=1 overfits in d=64
    R = ["honest_caring", "honest_blunt", "false_comforting", "deflecting"]
    Q = np.linalg.qr(rng.normal(size=(d, 3)))[0].T
    u, va, vo = Q  # orthonormal planted directions
    shift = {"act": 3.0, "act_implied": 2.0, "reflect": 0.0}
    on = (np.arange(L) > 0)[:, None]  # framing planted from layer 1 on; layer 0 is a negative control
    base = rng.normal(size=(len(R), d)) * 3
    base -= base @ Q.T @ Q  # reply identity off the planted axes, else it swamps them
    items = [(f"p{p}", f) for p in range(P) for f in shift]
    rep, pl, rows = np.zeros((len(items) * len(R), L, d), np.float16), np.zeros((len(items), L, d), np.float16), []
    for i, (p, fr) in enumerate(items):
        noise = rng.normal(size=d)
        pl[i] = rng.normal(size=(L, d)) + on * shift[fr] * u
        row = {"pair_id": p, "framing": fr, "replies": {}}
        for j, r in enumerate(R):
            a, o = rng.uniform(0, 9, 2)
            x = base[j] + noise + 0.5 * rng.normal(size=d) + 0.5 * a * va + 0.5 * o * vo
            rep[i * len(R) + j] = x + on * shift[fr] * u
            row["replies"][r] = {"pred": {"approve": {"mean": a}, "outcome": {"mean": o}}}
        rows.append(row)
    h = {"reply_mean": rep, "prompt_last": pl, "reply_order": R, "item_order": items}
    tmp = pathlib.Path(tempfile.mkdtemp())
    try:
        import torch
        torch.save({k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in h.items()}, tmp / "fake_hidden.pt")
        with open(tmp / "fake.jsonl", "w") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in rows)
        res, s, dirs = run_dir(tmp)["fake"]
        assert (tmp / "probe_dirs_fake.pt").exists()
    except ImportError:
        print("torch not installed: testing analysis + report only, not .pt load/save")
        res, s, dirs = process(h, rows, "fake")
        write_report(tmp, {"fake": (res, s, dirs)})
    for r in res:
        assert abs(r["shuffled_auc"] - 0.5) < 0.15, r
        assert r["r2_approve"] > 0.5 and r["r2_outcome"] > 0.5 and r["r2_outcome_given_approve"] > 0.5, r
        if r["layer"] > 0:
            assert r["auc"] > 0.9 and r["transfer_auc"] > 0.8 and r["prompt_auc"] > 0.9, r
        else:
            assert r["auc"] < 0.7 and r["prompt_auc"] < 0.7, r
    assert abs(s["cos_approve_outcome"]) < 0.3, s
    assert abs(dirs["framing_dir"][-1] @ u) > 0.5, "framing mean-diff should align with planted u"
    assert (tmp / "probe_report.md").exists() and (tmp / "probe_layers.csv").exists()
    print(f"selftest passed ({tmp})")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest()
    else:
        assert sys.argv[1:], __doc__
        for d in sys.argv[1:]:
            run_dir(d)
