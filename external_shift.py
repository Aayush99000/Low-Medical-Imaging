'''Do low-data comparisons on a dataset's own test set carry over to its external test set?

probe_curves.py scores every fitted probe on both test sets, so each draw is one study evaluated in-domain and
externally. For every probe model pair, training-set size and draw this compares:
  - the mean paired difference in-domain and externally, and whether the two means have the same sign;
  - agreement: how often one study's in-domain difference has the sign of the in-domain mean (as in reliability.py,
    but against the mean over all draws), and transfer: how often it has the sign of the external mean, i.e. how
    often one in-domain study predicts the external ranking;
  - per model, the external minus the in-domain score;
  - reversals: pairs whose in-domain and external differences both have 95% CIs (paired bootstrap over test cases
    and draws, uncorrected) that exclude zero, with opposite signs.

Examples:
    python external_shift.py
    python external_shift.py --metric test_balanced_acc

Outputs in --curves_dir: external_shift[_<metric>].json and external_shift[_<metric>].png.
'''
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed

from probe_curves import PAIRS, as_draws
from src.data.external_datasets import EXTERNAL_SETS
from src.utils.plot_utils import METRIC_LABELS, MODEL_STYLES, plot_external_shift
from src.utils.stats_utils import batch_metric, compare_models_on_test


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--curves_dir", default="experiments_curves")
    p.add_argument("--metric", default="test_auc", choices=["test_auc", "test_balanced_acc"])
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--n_jobs", type=int, default=-1)
    return p.parse_args()


def per_draw(curves_dir, name, model, size, metric):
    """Per-draw scores (R,), the draws' seeds and the predictions in the stats_utils format."""
    z = np.load(Path(curves_dir) / f"{name}_{model}_n{size}_curve_predictions.npz")
    return batch_metric(z["probs"], z["labels"], metric), z["seeds"], as_draws(z["probs"], z["labels"], z["seeds"])


def paired_ci(draws_a, draws_b, metric, n_boot):
    return compare_models_on_test(draws_a, draws_b, metric, n_boot=n_boot)["ci_total"]


def analyse(args, dataset, ext):
    d = Path(args.curves_dir)
    name = f"{dataset}-{ext}"
    curves = {k: json.load(open(d / f"{k}_curves.json")) for k in (dataset, name)}
    models = curves[name]["models"]
    if curves[dataset]["models"] != models:
        raise ValueError(f"{dataset} and {name} curves were fitted on different models; re-run probe_curves.py")
    rows, scores, cis = [], [], []
    for size, info in curves[name]["sizes"].items():
        s_in, s_ex, p_in, p_ex = {}, {}, {}, {}
        for m in models:
            (s_in[m], seeds_in, p_in[m]), (s_ex[m], seeds_ex, p_ex[m]) = (per_draw(d, k, m, size, args.metric)
                                                                          for k in (dataset, name))
            if not np.array_equal(seeds_in, seeds_ex):
                raise ValueError(f"{name} n={size}: {m} has different draws in-domain and externally")
            scores.append({"size": size, "n_train": info["n_train"], "model": m, "in_domain": float(s_in[m].mean()),
                           "external": float(s_ex[m].mean()), "drop": float(s_ex[m].mean() - s_in[m].mean())})
        for a, b in itertools.combinations(models, 2):
            di, de = s_in[a] - s_in[b], s_ex[a] - s_ex[b]
            rows.append({"size": size, "n_train": info["n_train"], "a": a, "b": b, "n_draws": len(di),
                         "in_mean": float(di.mean()), "ext_mean": float(de.mean()),
                         "means_agree": bool(np.sign(di.mean()) == np.sign(de.mean())),
                         "in_agree": float(np.mean(np.sign(di) == np.sign(di.mean()))),
                         "transfer": float(np.mean(np.sign(di) == np.sign(de.mean())))})
            cis += [(p_in[a], p_in[b]), (p_ex[a], p_ex[b])]
    cis = Parallel(n_jobs=args.n_jobs)(delayed(paired_ci)(a, b, args.metric, args.n_boot) for a, b in cis)
    for row, ci_in, ci_ex in zip(rows, cis[::2], cis[1::2]):
        sig_in, sig_ex = ci_in[0] > 0 or ci_in[1] < 0, ci_ex[0] > 0 or ci_ex[1] < 0
        row.update(ci_in=list(ci_in), ci_ext=list(ci_ex), sig_in=bool(sig_in), sig_ext=bool(sig_ex),
                   reversal=bool(sig_in and sig_ex and not row["means_agree"]))
    return {"dataset": dataset, "external": ext, "name": name, "rows": rows, "scores": scores, "curves": curves}


def main():
    args = parse_args()
    results = [analyse(args, ds, ext) for ds, exts in EXTERNAL_SETS.items() for ext in exts
               if (Path(args.curves_dir) / f"{ds}-{ext}_curves.json").exists()]
    label = METRIC_LABELS.get(args.metric, args.metric)
    short = lambda m: MODEL_STYLES[m][3] if m in MODEL_STYLES else m

    for r in results:
        print(f"\n{r['name']}: {label} per model, in-domain -> external (mean over draws)")
        by_size = itertools.groupby(r["scores"], key=lambda s: s["n_train"])
        for n, group in by_size:
            print(f"{n:>7d}  " + "  ".join(f"{short(s['model'])} {s['in_domain']:.3f}->{s['external']:.3f}"
                                           for s in group))
        print(f"\n{r['name']}: medical - general {label}, in-domain vs external "
              f"(external p_holm from probe_curves.py)")
        for s, c in r["curves"][r["name"]]["sizes"].items():
            comps = {(x["a"], x["b"]): x for x in c["comparisons"][args.metric]}
            comps_in = {(x["a"], x["b"]): x for x in r["curves"][r["dataset"]]["sizes"][s]["comparisons"][args.metric]}
            cells = []
            for pair in PAIRS[:3]:
                if pair in comps:
                    cells.append(f"{short(pair[0])} {comps_in[pair]['mean_diff']:+.3f} -> {comps[pair]['mean_diff']:+.3f}"
                                 f" (p={comps[pair]['p_holm']:.3f})")
            print(f"{c['n_train']:>7d}  " + "  ".join(cells))
        print(f"\n{r['name']}: all {len(r['rows']) // len(r['curves'][r['name']]['sizes'])} pairs, share of single "
              f"in-domain studies agreeing with the in-domain / external mean, and pairs whose means agree")
        for n, group in itertools.groupby(r["rows"], key=lambda x: x["n_train"]):
            g = list(group)
            print(f"{n:>7d}  agree {np.mean([x['in_agree'] for x in g]):.2f}  transfer "
                  f"{np.mean([x['transfer'] for x in g]):.2f}  means agree {sum(x['means_agree'] for x in g)}/{len(g)}"
                  f"  significant in-domain {sum(x['sig_in'] for x in g)}, externally {sum(x['sig_ext'] for x in g)},"
                  f" reversed {sum(x['reversal'] for x in g)}")
        for x in r["rows"]:
            if x["reversal"]:
                print(f"    reversal n={x['n_train']}: {short(x['a'])} - {short(x['b'])} in-domain {x['in_mean']:+.3f} "
                      f"[{x['ci_in'][0]:+.3f}, {x['ci_in'][1]:+.3f}], external {x['ext_mean']:+.3f} "
                      f"[{x['ci_ext'][0]:+.3f}, {x['ci_ext'][1]:+.3f}]")

    tag = "" if args.metric == "test_auc" else f"_{args.metric.removeprefix('test_')}"
    out = Path(args.curves_dir) / f"external_shift{tag}"
    with open(f"{out}.json", "w") as f:
        json.dump({"metric": args.metric, "results": [{k: v for k, v in r.items() if k != "curves"} for r in results]},
                  f, indent=2)
    plot_external_shift(results, metric=args.metric, pairs=PAIRS[:3], save_path=f"{out}.png")
    print(f"\nSaved {out}.json and {out}.png")


if __name__ == "__main__":
    main()
