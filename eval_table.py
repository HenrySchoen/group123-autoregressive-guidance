"""Results table. pLDDT and identity come from eval/eval.py --fold, p(AcyP) from eval_membership.py."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from protgen.metrics.composition import family_means, family_metrics
from protgen.metrics.sequences import set_metrics
from train import CONFIG

SEQ_DIR = Path("results/sequences")
EVAL_DIR = Path("results/eval")
MEMBERSHIP = Path("results/classifier/membership.csv")

FAMILY = CONFIG["cfg"]["target_family"]
LENGTH_LIMIT = 128 # sample.py stops at BOS + 128 residues
D3_SIZE = 100 # D3 shrinks with the set size, so every row uses the same number

LAMBDAS = ["0", "0.5", "1", "2", "5"]
CFG_SETTINGS = ["null_label", "w=0", "w=1", "w=2", "w=4", "w=8"]
LAMBDA_LABELS = [f"lambda = {x}" for x in LAMBDAS]
CFG_LABELS = ["null label"] + [s.replace("=", " = ") for s in CFG_SETTINGS[1:]]


def welch(a, b):
    # not Student, the sets differ in size and in spread
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


def read_sequences(path, setting=None):
    table = pd.read_csv(path)
    if setting is not None:
        table = table[table["setting"] == setting]
    sequences = table["sequence"].fillna("").astype(str)
    # an empty sequence has no composition
    kept = sequences[sequences.str.len() > 0]
    if len(kept) < len(sequences):
        print(f"dropped {len(sequences) - len(kept)} empty sequences from {path}")
    return kept.tolist()


def read_summary(directory, column):
    if directory is None:
        return np.nan
    path = EVAL_DIR / directory / "summary.csv"
    if not path.exists():
        return np.nan
    table = pd.read_csv(path)
    if column not in table:
        return np.nan
    rows = table[table["setting"] == directory]
    return float(rows[column].iloc[0]) if len(rows) else np.nan


def read_plddt(directory):
    # the summary only has the mean, the tests need every value
    path = EVAL_DIR / directory / "eval.csv"
    if not path.exists():
        return None
    table = pd.read_csv(path)
    return table["mean_plddt"].dropna().to_numpy() if "mean_plddt" in table else None


def read_membership(table, name, setting=None):
    if table is None or name is None or "p_AcyP" not in table:
        return np.nan
    rows = table[table["set"] == name]
    if setting is not None:  # guided_cfg has all six strengths under one name
        rows = rows[rows["setting"] == setting]
    return float(rows["p_AcyP"].mean()) if len(rows) else np.nan


def floor(lengths, probabilities):
    """Mean L1 that a memoryless sampler reaches at these lengths."""
    total = 0.0
    for n in lengths:
        counts = np.arange(n + 1)
        for p in probabilities:
            total += (stats.binom.pmf(counts, n, p) * np.abs(counts / n - p)).sum()
    return 100 * total / len(lengths)


def get_specs(train, seed):
    """One entry per row: (label, sequences, eval directory, membership name, membership setting)."""
    specs = []
    for lmbda, label in zip(LAMBDAS, LAMBDA_LABELS):
        name = f"guided_{FAMILY}_lmbda{lmbda}"
        specs.append((label, read_sequences(SEQ_DIR / f"{name}.csv"), name, name, None))

    for setting, label in zip(CFG_SETTINGS, CFG_LABELS):
        sequences = read_sequences(SEQ_DIR / "guided_cfg.csv", setting)
        specs.append((label, sequences, f"cfg_{setting.replace('=', '')}", "guided_cfg", setting))

    # subsampled, so the spread is comparable to a sample set and not to the whole family
    family = train[train.family == FAMILY]["sequence"]
    specs.append((f"{FAMILY}, training split", family.sample(300, random_state=seed).tolist(),
                  None, None, None))
    specs.append((f"{FAMILY}, validation split", read_sequences(SEQ_DIR / f"real_{FAMILY}.csv"),
                  f"real_{FAMILY}", f"real_{FAMILY}", None))

    for name, label in [("control_real", "real proteins, test split"),
                        ("control_shuffled", "the same, shuffled")]:
        specs.append((label, read_sequences(SEQ_DIR / f"{name}.csv"), name, name, None))
    return specs


def collect(args):
    train = pd.read_csv(args.reference)
    means = family_means(args.reference)
    reference = train[train.family == FAMILY]["sequence"].tolist()
    membership = pd.read_csv(MEMBERSHIP) if MEMBERSHIP.exists() else None

    rows, l1, lengths = [], {}, {}
    for label, sequences, directory, member_name, member_setting in get_specs(train, args.seed):
        if not sequences:
            raise SystemExit(f"{label}: no valid sequences")
        lengths[label] = pd.Series(sequences).str.len().to_numpy()
        l1[label] = family_metrics(pd.Series(sequences), means)[f"l1_{FAMILY}"].to_numpy()

        rows.append({
            "setting": label,
            "n": len(sequences),
            "length": lengths[label].mean(),
            "composition": l1[label].mean(),
            "se": l1[label].std(ddof=1) / np.sqrt(len(l1[label])),
            "D3": set_metrics(sequences[:D3_SIZE], reference)["js_divergence_3mer"],
            "pLDDT": read_summary(directory, "mean_plddt"),
            "p_AcyP": read_membership(membership, member_name, member_setting),
            "identity": read_summary(directory, "nearest_identity_median"),
            "at_limit": int((lengths[label] >= LENGTH_LIMIT).sum()),
        })
    return pd.DataFrame(rows), l1, lengths, means


def report_floor(rows, lengths, means):
    guided = rows[rows["setting"].isin(LAMBDA_LABELS + CFG_LABELS)]
    probabilities = means.loc[FAMILY].to_numpy()

    print("\ncomposition floor, memoryless sampler at the same lengths")
    # the floor only depends on the length, so the shortest and longest set are enough
    for index in [guided["length"].idxmin(), guided["length"].idxmax()]:
        row = rows.loc[index]
        value = floor(lengths[row.setting], probabilities)
        print(f"  at the lengths of {row.setting} (mean {row.length:.1f}): {value:.2f}")


def report_tests(rows, l1):
    """The significance numbers quoted in 4.3."""
    table = rows.set_index("setting")

    print("\nclassifier guidance, composition")
    first, last = LAMBDA_LABELS[0], LAMBDA_LABELS[2]
    print(f"  {first} against {last}: p = {welch(l1[first], l1[last]):.3f}")
    # no single step is significant on its own, so the smallest p shows the resolution at 100 samples
    pairs = zip(LAMBDA_LABELS, LAMBDA_LABELS[1:])
    print(f"  smallest p over the single steps: p = {min(welch(l1[a], l1[b]) for a, b in pairs):.3f}")

    print("\nclassifier-free guidance, composition")
    null, w0 = CFG_LABELS[0], CFG_LABELS[1]
    step = table.loc[null, "composition"] - table.loc[w0, "composition"]
    se = np.hypot(table.loc[null, "se"], table.loc[w0, "se"])  # independent runs, so add in quadrature
    print(f"  {null} against {w0}: {step:.2f} points, standard error {se:.2f}")
    for a, b in zip(CFG_LABELS[1:], CFG_LABELS[2:]):
        print(f"  {a} against {b}: p = {welch(l1[a], l1[b]):.3f}")

    print("\nclassifier-free guidance, pLDDT")
    cfg = list(zip(CFG_SETTINGS, CFG_LABELS))
    for (a, label_a), (b, label_b) in zip(cfg[1:], cfg[2:]):
        before = read_plddt(f"cfg_{a.replace('=', '')}")
        after = read_plddt(f"cfg_{b.replace('=', '')}")
        if before is None or after is None:
            print(f"  {label_a} against {label_b}: needs results/eval/")
            continue
        print(f"  {label_a} against {label_b}: {after.mean() - before.mean():+.1f} "
              f"points, p = {welch(before, after):.3f}")

    print("\ncontrols")
    real, shuffled = "real proteins, test split", "the same, shuffled"
    print(f"  composition is permutation invariant, so both score "
          f"{table.loc[real, 'composition']:.2f}")
    print(f"  D3 separates them by {abs(table.loc[real, 'D3'] - table.loc[shuffled, 'D3']):.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", default="data/train.csv")
    parser.add_argument("--seed", type=int, default=0, help="seed for the training subsample")
    parser.add_argument("--out", default="results/guidance/table.csv")
    args = parser.parse_args()

    rows, l1, lengths, means = collect(args)

    shown = rows.copy()
    shown["composition"] = [f"{m:.2f} ({s:.2f})" for m, s in zip(rows.composition, rows.se)]
    shown = shown.drop(columns="se").round(
        {"length": 1, "D3": 3, "pLDDT": 1, "p_AcyP": 3, "identity": 3})
    print(shown.to_string(index=False, na_rep="--"))

    report_floor(rows, lengths, means)
    report_tests(rows, l1)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
