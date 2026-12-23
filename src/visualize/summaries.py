"""Plain-text summaries of what a notebook just plotted.

REPO-WIDE RULE: every notebook ends with a text summary and nothing else. The point is
that you can select the output, paste it into a chat or an email, and the whole picture
survives — figures do not. So these functions must state the **numbers**, not describe
the pictures: "boundary mass spans 0.018 to 0.730 across 7 datasets" is useful pasted
into a message; "the histogram is bimodal" is not.

Everything returns a `str`, and the notebook does `print(...)`. Returning rather than
printing keeps it testable, and lets a caller write it to `results/` if they want.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.utils.target_stats import target_stats
from src.visualize.draw import minority_share


def _rule(title: str, width: int = 78) -> str:
    return f"\n{'=' * width}\n{title}\n{'=' * width}"


def _fmt_range(values: list[float], pct: bool = False) -> str:
    if not values:
        return "n/a"
    lo, hi = min(values), max(values)
    med = float(np.median(values))
    if pct:
        return f"{lo:.1%} to {hi:.1%} (median {med:.1%})"
    return f"{lo:.4g} to {hi:.4g} (median {med:.4g})"


# ---------------------------------------------------------------------------
# Prior notebooks
# ---------------------------------------------------------------------------


def _credit_target(config: str | None) -> dict[str, Any]:
    """The credit prior's target block of the config's first arm, `{}` without a config."""
    if not config:
        return {}
    try:
        from src.utils.config import expand_with_seeds, load

        return dict(expand_with_seeds(load(config))[0]["prior"]["credit"]["target"])
    except Exception:  # noqa: BLE001 — a summary never fails on a config it cannot read
        return {}


def prior_summary(
    loaded: dict[str, list[Any]],
    task: str,
    *,
    source: str = "unknown",
    reference: dict[str, Any] | None = None,
    config: str | None = None,
) -> str:
    """Text summary of a prior-visualisation notebook.

    Reports, per variant, the quantities the research question turns on, and then says
    explicitly whether our prior covers the real datasets — which is the one
    conclusion a reader should walk away with. Pass `config` so the closing paragraph describes the
    target construction that config actually uses (the LGD `quantile` mode sets the boundary atoms
    directly; only `mechanism` mode derives them from collateral, workout and segment stories).
    """
    from src.visualize.pool_plots import informative_columns

    lines: list[str] = []
    lines.append(_rule(f"PRIOR SUMMARY — {task.upper()}"))
    lines.append(f"data source      : {source}  ('pool' = the files training reads; "
                 f"'live' = generated on the fly now)")
    lines.append(f"variants compared: {', '.join(loaded)}")
    lines.append(f"datasets sampled : {', '.join(f'{k}={len(v)}' for k, v in loaded.items())}")

    lines.append("\n--- PER VARIANT " + "-" * 62)
    for variant, tasks in loaded.items():
        if not tasks:
            continue
        rows = [t.n_rows for t in tasks]
        # Columns that VARY: every generated table is zero-padded to 100 columns.
        feats = [len(informative_columns(t.X)) for t in tasks]
        lines.append(f"\n{variant}:")
        lines.append(f"  shape          rows {_fmt_range(rows)} | varying features {_fmt_range(feats)}"
                     f" (padded to {tasks[0].n_features})")

        if task == "lgd":
            stats = [target_stats(t.y) for t in tasks]
            boundary = [s["frac_at_min"] + s["frac_at_max"] for s in stats]
            at0 = [s["frac_at_min"] for s in stats]
            at1 = [s["frac_at_max"] for s in stats]
            in_unit = [
                1.0 if (float(t.y.min()) >= -1e-6 and float(t.y.max()) <= 1 + 1e-6) else 0.0
                for t in tasks
            ]
            share_in_unit = float(np.mean(in_unit))
            lines.append(f"  in [0,1]       {share_in_unit:.1%} of datasets")
            lines.append(f"  boundary mass  {_fmt_range(boundary, pct=True)}")
            # "at 0" and "at 1" only MEAN full recovery and total loss when the target is
            # actually on [0,1]. The original prior standard-scales its target, so labelling
            # its min/max ties that way reads as an economic finding when it is nothing of the
            # sort — the ties there are `outlier_removing`'s clamp at +-4 SD piling rows onto
            # exactly two values. Same numbers, honest names.
            if share_in_unit > 0.5:
                lines.append(f"    at 0 (full recovery) mean {np.mean(at0):.1%}")
                lines.append(f"    at 1 (total loss)    mean {np.mean(at1):.1%}")
            else:
                lines.append(f"    at its own min       mean {np.mean(at0):.1%}  (NOT 0)")
                lines.append(f"    at its own max       mean {np.mean(at1):.1%}  (NOT 1)")
                lines.append(
                    "    target is not on [0,1], so these are scale-free ties at the "
                    "extremes,\n      largely the +-4 SD outlier clamp — not recovery or loss."
                )
            lines.append(f"  any atoms      {np.mean([b > 0.01 for b in boundary]):.1%} of datasets")
        else:
            # The minority share: label identity is random in both priors (`draw.minority_share`).
            rates = [minority_share(t.y) for t in tasks]
            lines.append(f"  default rate   {_fmt_range(rates, pct=True)}  (minority-class share)")
            lines.append(f"  below 5%       {np.mean([r < 0.05 for r in rates]):.1%} of datasets")
            lines.append(f"  below 10%      {np.mean([r < 0.10 for r in rates]):.1%} of datasets")

    # The comparison that matters: does our prior cover the real data?
    if reference:
        lines.append("\n--- AGAINST THE REAL DATASETS " + "-" * 48)
        if task == "lgd":
            real = {k: (v[0] + v[1]) for k, v in reference.items()}
            label = "boundary mass"
        else:
            real = dict(reference)
            label = "base rate"
        lines.append(f"real {label}: " + ", ".join(f"{k}={v:.1%}" for k, v in sorted(real.items())))

        for variant, tasks in loaded.items():
            if not tasks:
                continue
            if task == "lgd":
                vals = [
                    (lambda s: s["frac_at_min"] + s["frac_at_max"])(target_stats(t.y))
                    for t in tasks
                ]
            else:
                vals = [minority_share(t.y) for t in tasks]
            lo, hi = min(vals), max(vals)
            covered = [k for k, v in real.items() if lo <= v <= hi]
            # Range coverage on its own is a WEAK claim: a range can span a real value
            # while putting almost no mass near it. The original prior's range covers
            # most datasets purely on the strength of a few outlier draws, while its
            # median sits at ~0.3%. So report where the mass actually is.
            near = [
                k for k, v in real.items()
                if np.mean([abs(x - v) <= 0.05 for x in vals]) >= 0.10
            ]
            lines.append(
                f"  {variant}: range [{lo:.3f}, {hi:.3f}] spans "
                f"{len(covered)}/{len(real)} | median {np.median(vals):.3f} | "
                f"{len(near)}/{len(real)} datasets have >=10% of draws within 5pp"
            )
        lines.append(
            "\n  Read the LAST column, not the first. A range can span a real value on\n"
            "  the strength of a few outlier draws while placing almost no mass near it,\n"
            "  so 'spans 7/7' is a much weaker statement than it looks."
        )

    lines.append("\n--- WHAT THIS MEANS " + "-" * 58)
    target = _credit_target(config)
    if task == "lgd" and target.get("mode") == "zoib":
        z = target.get("zoib", {}) or {}
        a0 = z.get("alpha0_mean_sd", [-0.54, 1.0])
        b0 = z.get("beta0_mean_sd", [-1.46, 1.0])
        phi = z.get("phi_range", [1.0, 20.0])
        lines.append(
            "The original TabICL prior standard-scales its target, so it puts almost\n"
            "nothing inside [0,1] and produces boundary atoms only by chance ties at the\n"
            "+-4 SD outlier clamp. Our prior draws LGD from the zero-and-one inflated beta\n"
            "regression the LGD literature simulates from (Li, Zhang & Zhao 2020):\n"
            "the chance of a full recovery (0) and of a total loss (1) and the mean of\n"
            "the interior beta each depend on the features and on a macro factor shared\n"
            "by a period's defaults. Each table is its own portfolio: intercepts\n"
            f"normal({float(a0[0]):g}, {float(a0[1]):g}) and normal({float(b0[0]):g}, {float(b0[1]):g}) "
            "around the published\n-0.54 and -1.46, precision log-uniform on "
            f"[{float(phi[0]):g}, {float(phi[1]):g}] around the published 5.\n"
            "Nothing is set from the datasets above; they are shown only for comparison.\n"
            "Training sees the target standardised on the context rows (an affine map:\n"
            "the atoms stay atoms)."
        )
    elif task == "lgd" and target.get("mode", "quantile") in ("quantile", "censor"):
        shared = target.get("boundary_mass_range", [0.02, 0.25])
        atoms = []
        for end, name in ((0, "0"), (1, "1")):
            lo, hi = target.get(f"boundary_mass_{end}_range", shared)
            prob = float(target.get(f"atom_prob_{end}", target.get("atom_prob", 0.75)))
            power = float(target.get(f"boundary_mass_{end}_power", target.get("boundary_mass_power", 1.0)))
            shape = "uniformly" if power == 1.0 else f"skewed towards small shares (U^{power:g})"
            atoms.append(f"at {name}: in {prob:.0%} of tables, a share drawn {shape} from [{float(lo):g}, {float(hi):g}]")
        lines.append(
            "The original TabICL prior standard-scales its target, so it puts almost\n"
            "nothing inside [0,1] and produces boundary atoms only by chance ties at the\n"
            f"+-4 SD outlier clamp. Our prior, in this config's '{target.get('mode', 'quantile')}' mode, "
            "sets the\natoms DIRECTLY:\n  "
            + "\n  ".join(atoms) + "\n"
            "and the interior follows a Kumaraswamy curve. Training sees the same target\n"
            "standardised on the context rows (an affine map: the atoms stay atoms). The\n"
            "collateral / workout / segment loss stories exist in the code ('mechanism'\n"
            "mode) but are not used by this experiment."
        )
    elif task == "lgd":
        lines.append(
            "The original TabICL prior standard-scales its target, so it puts almost\n"
            "nothing inside [0,1] and produces boundary atoms only by chance ties. Our\n"
            "prior derives LGD from credit economics (collateral coverage, workout\n"
            "cashflows, portfolio segments), so the atoms at 0 and 1 EMERGE from\n"
            "over-collateralisation and total loss rather than being dialled in."
        )
    else:
        mech = target.get("mechanism", {}) or {}
        br = mech.get("base_rate_range", [0.01, 0.5])
        rho = mech.get("rho_range", [0.03, 0.24])
        lines.append(
            "Our prior assigns defaults with the Merton/Vasicek one-factor model — the\n"
            "basis of the Basel IRB formula — so defaults are CORRELATED through a\n"
            "systematic factor and the realised rate varies between periods. Asset\n"
            f"correlation from the Basel IRB range [{float(rho[0]):g}, {float(rho[1]):g}]; base rate "
            f"{'log-uniform' if mech.get('base_rate_log') else 'uniform'} on\n"
            f"[{float(br[0]):g}, {float(br[1]):g}], from Brown & Mues (2012)'s most imbalanced 1 % up to balanced.\n"
            "Nothing is set from the datasets above; they are shown only for comparison."
        )
    lines.append(
        "\nCaveat: this describes the PRIOR, not downstream performance. Whether a\n"
        "closer-looking prior actually transfers is what the training and evaluation\n"
        "pipelines measure."
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Data exploration notebook
# ---------------------------------------------------------------------------


def data_summary(
    datasets_by_task: dict[str, dict[str, Any]],
    tables: dict[str, pd.DataFrame] | None = None,
    leakage: pd.DataFrame | None = None,
) -> str:
    """Text summary of the evaluation datasets.

    These are the datasets the models are SCORED on, so the summary leads with what
    makes each task hard, then flags anything that would undermine a published number.
    """
    from src.data.dataset_registry import display_name, is_proprietary

    lines: list[str] = []
    lines.append(_rule("EVALUATION DATASET SUMMARY"))
    total = sum(len(v) for v in datasets_by_task.values())
    lines.append(f"{total} datasets loaded: " +
                 ", ".join(f"{k.upper()}={len(v)}" for k, v in datasets_by_task.items()))

    for task, datasets in datasets_by_task.items():
        if not datasets:
            continue
        lines.append(f"\n--- {task.upper()} " + "-" * (74 - len(task)))
        public = [ds for slug, ds in datasets.items() if not is_proprietary(slug)]
        if public:
            lines.append(f"public rows      {_fmt_range([d.n_rows for d in public])}")
            lines.append(f"public features  {_fmt_range([d.n_features for d in public])}")
            cat_share = [len(d.cat_indices) / max(1, d.n_features) for d in public]
            lines.append(f"public categorical share  {_fmt_range(cat_share, pct=True)}")
            miss = [float(np.isnan(d.X).mean()) for d in public]
            n_zero = sum(1 for m in miss if m == 0)
            lines.append(f"public missing cells      {_fmt_range(miss, pct=True)}"
                         f"  —  {n_zero}/{len(miss)} have NONE left (pre-imputed upstream)")

        if task == "lgd":
            per = {}
            for slug, d in datasets.items():
                st = target_stats(np.asarray(d.y, dtype=float))
                per[display_name(slug)] = st["frac_at_min"] + st["frac_at_max"]
            lines.append(f"\nboundary mass      {_fmt_range(list(per.values()), pct=True)}")
            for name, v in sorted(per.items(), key=lambda kv: -kv[1]):
                lines.append(f"  {name:24} {v:6.1%}")
            in_unit = all(
                float(np.asarray(d.y).min()) >= 0 and float(np.asarray(d.y).max()) <= 1
                for d in datasets.values()
            )
            lines.append(f"all targets inside [0,1]: {in_unit}")
            lines.append(
                "\nThis spread is the reason the prior samples a FAMILY of boundary\n"
                "masses rather than one value: matching any single dataset would be\n"
                "overfitting to it."
            )
        else:
            per = {display_name(s): float(np.asarray(d.y).mean()) for s, d in datasets.items()}
            lines.append(f"\npositive-label rate {_fmt_range(list(per.values()), pct=True)}")
            for name, v in sorted(per.items(), key=lambda kv: kv[1]):
                odds = (1 - v) / max(v, 1e-9)
                # One decimal below ten, trailing zero dropped: 40% is "1 per 1.5", not "1 per 1".
                shown = f"{odds:.1f}".rstrip("0").rstrip(".") if odds < 10 else f"{odds:.0f}"
                lines.append(f"  {name:24} {v:6.1%}   (1 positive label per {shown} negative labels)")
            lines.append(
                "\nThese are source-defined label frequencies, not uniformly certified default\n"
                "rates. Minority frequency is min(p, 1-p); label orientation and maturity\n"
                "limitations are disclosed in EXPERIMENTAL_DESIGN. Compare the actual control\n"
                "class-frequency distribution in notebook 0.2 rather than assuming balance."
            )

    if leakage is not None and len(leakage):
        leakage = leakage[~leakage["dataset"].map(is_proprietary)]
    if leakage is not None and len(leakage):
        lines.append("\n--- LEAKAGE SCREEN " + "-" * 59)
        # Sorted over BOTH tasks before the top five are taken: the caller concatenates one frame
        # per task, and the head of that listed PD features only, missing lgd_lendingclub's 0.75.
        leakage = leakage.sort_values("|corr with target|", ascending=False)
        flagged = leakage[leakage["suspicious"]] if "suspicious" in leakage else leakage.iloc[:0]
        lines.append(f"single-feature |correlation| with the target, top {min(5, len(leakage))}:")
        for _, r in leakage.head(5).iterrows():
            lines.append(f"  {r['dataset']:24} {r['feature']:28} {r['|corr with target|']:.3f}")
        if len(flagged):
            lines.append(f"\n{len(flagged)} feature(s) above 0.9 — INSPECT before using these "
                         f"datasets to support a claim:")
            for _, r in flagged.iterrows():
                lines.append(f"  {r['dataset']} :: {r['feature']} = {r['|corr with target|']:.3f}")
        else:
            lines.append("\nNothing above 0.9. No single-feature smoking gun.")
        lines.append(
            "A high correlation is a POINTER, not proof: a single strong predictor can\n"
            "be legitimate. Conversely this screen only looks at one feature at a time,\n"
            "so it cannot see leakage spread across several columns."
        )

    # Feature dependence per dataset, measured the way the correlation figures measure it — the
    # mean absolute off-diagonal correlation — so the implication below states numbers, not a
    # hope. Some books have strong blocks and some are close to independent columns.
    dependence: dict[str, float] = {}
    try:
        from src.visualize.data_plots import _correlation_matrix, _mean_abs_offdiag

        for datasets in datasets_by_task.values():
            for slug, d in datasets.items():
                dependence[slug.split(".", 1)[-1]] = _mean_abs_offdiag(_correlation_matrix(d))
    except Exception:  # noqa: BLE001 — a summary never fails on one unreadable table
        dependence = {}
    if dependence:
        ranked = sorted(dependence.items(), key=lambda kv: -kv[1])
        lines.append("\n--- FEATURE DEPENDENCE (mean |r| between features) " + "-" * 26)
        lines.append("  " + ", ".join(f"{k} {v:.2f}" for k, v in ranked))

    lines.append("\n--- IMPLICATIONS FOR THE PRIOR " + "-" * 47)
    dep_line = ("4. Feature dependence differs by book (mean |r| from "
                f"{min(dependence.values()):.2f} to {max(dependence.values()):.2f}), so the prior\n"
                "   should produce both strongly blocked and nearly independent tables —\n"
                "   which random causal graphs of varying size do.\n") if dependence else (
                "4. Feature dependence could not be measured on this machine.\n")
    lines.append(
        "1. LGD boundary mass varies by a factor of ~40 across datasets, so the prior\n"
        "   must span a range, not hit one value.\n"
        "2. LGD targets are genuinely bounded — clipping to [0,1] encodes a real\n"
        "   constraint that the original prior does not have.\n"
        "3. PD base rates sit far below balance, so imbalance is sampled, not fixed.\n"
        + dep_line +
        "5. Missingness is mostly pre-imputed away here, so do NOT tune the prior's\n"
        "   missingness rate to these numbers — they measure the upstream pipeline."
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Real-data helpers for the Exp1 prior notebooks
#
# Every figure in those notebooks compares a prior AGAINST the real datasets. Loading them was
# previously done inline per notebook, which is how the two notebooks drifted apart; these are
# the shared version.
# ---------------------------------------------------------------------------


def data_story_summary(datasets, policy, exclusions, leakage):
    """Section-ordered source-table inventory, without a feature-timing certificate."""
    from src.data.dataset_registry import display_name, is_proprietary

    def public_only(frame):
        if frame.empty:
            return frame
        return frame.loc[~frame["dataset"].map(is_proprietary)]

    policy, exclusions, leakage = map(public_only, (policy, exclusions, leakage))
    lines = ["A · BENCHMARK TARGETS"]
    for task, books in datasets.items():
        public_rows = sum(ds.n_rows for slug, ds in books.items() if not is_proprietary(slug))
        lines.append(f"{task.upper()}: {len(books)} datasets, {public_rows:,} rows in public tables.")
        for slug, ds in books.items():
            y = np.asarray(ds.y)
            measure = (f"source positive-label rate {np.mean(y):.2%}" if task == "pd" else
                       f"mass within 1e-4 of 0 {np.mean(np.abs(y) <= 1e-4):.2%}; "
                       f"mass within 1e-4 of 1 {np.mean(np.abs(y-1) <= 1e-4):.2%}")
            lines.append(f"  {display_name(slug)}: {measure}.")
    lines += ["\nB · TABLE SIZE AND OBSERVATION", policy.to_string(index=False),
              "Source dimensions and column diagnostics cover public tables. Full-table benchmarking uses all eligible rows and features.",
              "\nC · FEATURE POLICY AND DIAGNOSTIC SCREEN",
              f"Named policy exclusions: {len(exclusions)} source columns in public tables.",
              "Application-time PD and default-onset LGD are the declared prediction times.",
              "Retained anonymised/ambiguous fields are not independently timing-certified.",
              "Dataset semantics are benchmark metadata; a correlation screen cannot certify deployment validity."]
    if not leakage.empty:
        top = leakage.sort_values("|corr with target|", ascending=False).drop_duplicates("dataset").head(5)
        lines.append(top[["dataset", "feature", "|corr with target|"]].to_string(index=False))
    return "\n".join(lines)


def prior_story_summary(loaded, task, *, source, scores, exposure_frame=None):
    """The notebook's illustrative, accepted-stream and mechanism views stay distinct."""
    lines = [f"A · ILLUSTRATIVE PRIOR EXPOSURE — {task.upper()}",
             f"Source: {source}; seed 0; draws per generator: "
             + ", ".join(f"{k}={len(v)}" for k, v in loaded.items()),
             "These are diagnostic generator draws, not recovered production training samples."]
    for name, tasks in loaded.items():
        if task == "pd":
            rates = [minority_share(t.y) for t in tasks]
            lines.append(f"{name}: binary minority-share median {np.median(rates):.2%}; "
                         f"share below 10% {np.mean(np.array(rates)<.1):.2%}.")
        elif name.startswith("credit"):
            lower = [float(np.mean(np.abs(np.asarray(t.y)) <= 1e-4)) for t in tasks]
            upper = [float(np.mean(np.abs(np.asarray(t.y)-1) <= 1e-4)) for t in tasks]
            lines.append(f"{name}: raw economic boundary-mass median "
                         f"{np.median(np.array(lower)+upper):.2%}; "
                         f"range {min(np.array(lower)+upper):.2%}–{max(np.array(lower)+upper):.2%}.")
        else:
            lines.append(f"{name}: endpoint ties are on a generic target scale; "
                         "they are not economic mass at loss 0 or 1.")
    if task == "pd":
        lines.append("Binary illustration forces two classes; production generic tasks draw 2–10 classes.")
        lines.append("\nB · ACCEPTED PRODUCTION-ROUTE AUDIT")
        if exposure_frame is not None:
            from src.visualize.exposure import summary
            lines.append(summary(exposure_frame))
        lines += ["\nC · CONTROLLED MECHANISMS AND DIFFICULTY",
                  "The applicant outcome is generated before underwriting selection.",
                  "Missingness uses covariates and a shared borrower draw, never realised outcomes."]
    else:
        lines += ["Common standardized view: context-fitted affine transformation; "
                  "1e-4 tolerance at each table's standardized minimum/maximum.",
                  "Affine scaling preserves atoms; the raw credit family need not cover every real portfolio.",
                  "\nB · CONDITIONAL LOSS MECHANISM",
                  "The active target is zero-and-one-inflated beta (ZOIB); dormant loss modes are not the current treatment.",
                  "\nC · DIFFICULTY AND MARGINAL COMPARISON",
                  "Marginal histogram distance compares raw credit draws with real targets only; it is not transfer efficacy."]
    for name, rows in scores.groupby("source", sort=False):
        lines.append(f"{name}: n={len(rows)}, median ExtraTrees OOB pseudo-R² {rows.pseudo_r2.median():.3f}.")
    lines.append("Difficulty scores above use unfiltered draws; accepted-stream diagnostics are separately labelled. "
                 "The figures are generator diagnostics, not downstream performance.")
    return "\n".join(lines)


def load_real_datasets(task: str, max_rows: int = 20_000, *, matrix_only: bool = False) -> dict[str, Any]:
    """The real credit datasets for a task, as loaded objects. `{}` if none are on this machine.

    Capped rows because these feed histograms and a quick ExtraTrees, not a training run — a
    300k-row table would make the notebook slow for no change in any figure.

    Absent caches allow a prior-only view. A failed read must not silently change the panel.
    """
    from src.data.loaders import list_datasets
    from src.visualize.plot_data import load_plot_data, load_plot_matrix

    out: dict[str, Any] = {}
    for name in list_datasets(task):
        try:
            if matrix_only:
                out[name] = load_plot_matrix(task, name, max_rows=max_rows)
                continue
            ds = load_plot_data(task, name)
        except FileNotFoundError:
            continue
        out[name] = _cap_rows(ds, max_rows) if max_rows else ds
    return out


class _RowCapped:
    """A row-limited VIEW of a dataset that keeps every other attribute.

    The first version copied only `X`, `y`, `n_rows` and `n_features`, so `cat_indices` and
    `feature_names` disappeared and any plot that used them raised `AttributeError` — but only
    for datasets big enough to be capped, which is why it survived a full notebook run.
    Delegating unknown attributes to the original means adding a field to `ProcessedDataset`
    cannot break this again.
    """

    def __init__(self, source: Any, max_rows: int, seed: int = 0) -> None:
        import numpy as np

        self._source = source
        X = np.asarray(source.X)
        y = np.asarray(source.y)
        # A RANDOM subsample, not the head. Taking `[:max_rows]` reported
        # `algorithmwatch`'s default rate as 49.5% against a true 37.8% — the rows are not
        # shuffled on disk, so the first 20,000 are not representative, and every statistic
        # drawn from them was quietly wrong by whatever the ordering happened to encode.
        # Fixed seed, so the figure is identical between runs.
        if len(y) > max_rows:
            idx = np.random.default_rng(seed).choice(len(y), size=max_rows, replace=False)
            idx.sort()   # keep the original row order, so cohort-style plots still make sense
            X, y = X[idx], y[idx]
        self.X, self.y = X, y
        self.n_rows = int(self.X.shape[0])
        self.n_features = int(getattr(source, "n_features", self.X.shape[1]))

    def __getattr__(self, item: str) -> Any:
        # Only reached for attributes not set above, so `cat_indices`, `feature_names` and
        # anything added later come through unchanged.
        return getattr(self._source, item)


def _cap_rows(ds: Any, max_rows: int) -> Any:
    return _RowCapped(ds, max_rows) if getattr(ds, "n_rows", 0) > max_rows else ds


def real_difficulty(task: str, real: dict[str, Any]) -> dict[str, float]:
    """How predictable each real dataset is, on the same measurement as the synthetic ones.

    This is the yardstick for `plot_difficulty_calibration`. It has to be the SAME estimator and
    split as the synthetic side or the comparison is meaningless, so both call
    `exp1_plots._quick_score`.
    """
    from src.visualize.exp1_plots import _quick_score

    scores: dict[str, float] = {}
    for name, ds in real.items():
        from types import SimpleNamespace

        from src.eval.feature_policy import prediction_features
        X, cats, _ = prediction_features(task, name, np.asarray(ds.X),
                                         getattr(ds, "cat_indices", []), getattr(ds, "feature_names", None))
        score = _quick_score(SimpleNamespace(X=X, y=ds.y, cat_indices=cats), task)
        if score is not None:
            scores[name.split(".", 1)[-1]] = score
    return scores


def realism_summary(loaded: dict[str, Any], real: dict[str, Any], task: str) -> str:
    """The realism ranking as text, so `All_Results.md` carries the conclusion, not just a figure.

    Ordered best to worst, because the one thing a reader wants from this notebook is which
    prior to take forward.
    """
    import numpy as np

    from src.visualize.exp1_plots import _real_targets, _unit_target, distribution_distance

    lines = [_rule(f"PRIOR REALISM RANKING — {task.upper()}")]
    reals = _real_targets(task, real)
    if not reals:
        lines.append("No real datasets on this machine, so no comparison was possible.")
        return "\n".join(lines)

    lines.append(f"Distance from {len(reals)} real datasets (total variation, 0 = identical).")
    lines.append("Only loss-fraction targets on [0, 1] are comparable; standardized controls are omitted.")
    lines.append("Lower is better. This is a descriptive comparison, not a selection criterion.")
    lines.append("")
    rows = []
    for name, tasks in loaded.items():
        if task == "lgd" and any(getattr(t, "source", None) == "base" for t in tasks):
            continue
        try:
            pooled = np.concatenate([_unit_target(t.y) for t in tasks])
        except ValueError:
            continue
        per = {r: distribution_distance(pooled, y) for r, y in reals.items()}
        best_name = min(per, key=per.get)
        worst_name = max(per, key=per.get)
        rows.append((name, float(np.mean(list(per.values()))), per[best_name], best_name,
                     per[worst_name], worst_name))
    rows.sort(key=lambda r: r[1])
    lines.append(f"  {'variant':<16} {'mean':>6}   closest real dataset       farthest real dataset")
    for name, mean_d, best, bname, worst, wname in rows:
        lines.append(f"  {name:<16} {mean_d:6.3f}   {bname:<16} {best:6.3f}   {wname:<16} {worst:6.3f}")
    lines.append("")
    if not rows:
        return "\n".join(lines + ["No comparable loss-fraction targets."])
    winner, best_mean = rows[0][0], rows[0][1]
    lines.append(f"Closest to real data: {winner} (mean {best_mean:.3f}).")
    lines.append(
        "This is a raw credit-versus-real marginal comparison, not a two-prior efficacy ranking.\n"
        "Marginal resemblance does not establish conditional prediction quality; only the\n"
        "matched final benchmark measures transfer."
    )
    return "\n".join(lines)
