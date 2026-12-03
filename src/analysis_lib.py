"""Helpers for analysis.ipynb: model specifications, bootstrap routines and LaTeX tables.

Model fitting uses apatools (``apatools.lm.lm`` / ``lm_report`` / ``base_metrics``) on top of statsmodels.
"""

import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from concurrent.futures import ProcessPoolExecutor
from apatools.lm import lm, lm_report, base_metrics, mlm_icc

# --------------------------------------------------------------------------------------
# Samples and model specifications
# --------------------------------------------------------------------------------------
Y = "log_mean_shared_capacity"
LIFE = "log_lifetime"
DEG = "log_mean_degree"
GDP = "log_gdp_cap"


def get_sample(df, sample):
    if sample == "nogeo":
        return df[df["country"].isna()].copy()
    if sample == "geo":
        return df[df["country"].notna()].copy()
    return df.copy()


# column layout of the main regression tables (comments: explicit model labels)
SPECS = [
    ("OLS", "nogeo", "none"),
    ("OLS", "geo", "none"),
    ("OLS", "geo", "country"),
    ("OLS", "geo", "region"),
    ("RLM", "nogeo", "none"),
    ("RLM", "geo", "none"),
    ("RLM", "geo", "country"),
    ("RLM", "geo", "region"),
    ("MLM", "geo", "country"),
    ("MLM", "geo", "region"),
]

FE_TERM = {"none": "", "country": " + C(country)", "region": " + C(region_id)"}


def fit_spec(df, y, xs, est, sample, struct, dropna_cols=()):
    """Fit one cell of a regression table.

    est: OLS | RLM | MLM. struct: none | country | region
    (OLS/RLM: fixed effects as dummies; MLM: random intercepts, 'region' = country + region nested).
    The 'region' fixed effects are region dummies; regions are unique within countries so
    they absorb the country effects as well.
    OLS standard errors: HC1 (no geodata) or clustered by country (geodata).
    """
    d = get_sample(df, sample)
    if dropna_cols:
        d = d.dropna(subset=list(dropna_cols))
    rhs = " + ".join(xs)
    f = f"{y} ~ {rhs}"
    if est in ("OLS", "RLM"):
        kw = {}
        if est == "OLS":
            if sample == "geo":
                kw = dict(
                    ols_fit_cov_type="cluster",
                    ols_fit_cov_kwds={"groups": pd.factorize(d["country"])[0]},
                )
            else:
                kw = dict(ols_fit_cov_type="HC1")
        else:
            kw = dict(rlm_model_M=sm.robust.norms.Hampel())
        m, i = lm(
            d, formula=f + FE_TERM[struct], model=est.lower(), verbose=False, **kw
        )
        m, i = m[0], i[0]
        r = lm_report([m], [i])[0]
        return dict(model=m, info=i, report=r, n=len(d), est=est, sample=sample, struct=struct)
    # mixed model
    vc = {} if struct == "country" else {"region": "0 + C(region_id)"}
    m = smf.mixedlm(f, d, groups=d["country"], re_formula="1", vc_formula=vc).fit(reml=False)
    i = base_metrics(m)
    r = lm_report([m], [i])[0]
    return dict(model=m, info=i, report=r, n=len(d), est=est, sample=sample, struct=struct)


# --------------------------------------------------------------------------------------
# Bootstrap of the indirect effect (mediation)
# --------------------------------------------------------------------------------------
def _solve(X, y):
    return np.linalg.solve(X.T @ X, X.T @ y)


def _demean(v, codes, ng):
    cnt = np.bincount(codes, minlength=ng).astype(float)
    cnt[cnt == 0] = 1.0
    if v.ndim == 1:
        return v - (np.bincount(codes, weights=v, minlength=ng) / cnt)[codes]
    return np.column_stack([_demean(v[:, j], codes, ng) for j in range(v.shape[1])])


def _med_stats(x, M, y, codes, ng):
    if codes is not None:  # within transformation = fixed effects
        x, M, y = _demean(x, codes, ng), _demean(M, codes, ng), _demean(y, codes, ng)
        one = np.zeros((len(x), 0))
    else:
        one = np.ones((len(x), 1))
    off = one.shape[1]
    k = M.shape[1]
    Xa = np.column_stack([one, x])
    a = np.array([_solve(Xa, M[:, j])[off] for j in range(k)])
    coef = _solve(np.column_stack([one, x, M]), y)
    cprime, b = coef[off], coef[off + 1 :]
    c = _solve(Xa, y)[off]
    return np.concatenate([a, b, [cprime, c], a * b, [np.sum(a * b)]])


def _med_chunk(args):
    x, M, y, codes, ng, clusters, B, seed = args
    rng = np.random.default_rng(seed)
    n = len(x)
    out = []
    for _ in range(B):
        if clusters is None:
            idx = rng.integers(0, n, n)
        else:
            sel = rng.integers(0, len(clusters), len(clusters))
            idx = np.concatenate([clusters[s] for s in sel])
        out.append(
            _med_stats(x[idx], M[idx], y[idx], None if codes is None else codes[idx], ng)
        )
    return np.array(out)


def mediation(d, x, mediators, y, fe=None, cluster=None, B=5000, seed=13, workers=10, conf=0.95):
    """Bootstrap (percentile) mediation analysis x -> mediators -> y.

    Several mediators are estimated in parallel (a_k from M_k ~ x, b_k and c' from y ~ x + all M).
    fe: column with fixed-effect groups (within transformation); cluster: column for a cluster bootstrap.
    Returns a tidy DataFrame (estimate, percentile CI, share of replicates with the opposite sign).
    """
    d = d.dropna(subset=[x, y] + list(mediators) + ([fe] if fe else []) + ([cluster] if cluster else []))
    xv, Mv, yv = d[x].to_numpy(float), d[list(mediators)].to_numpy(float), d[y].to_numpy(float)
    codes, ng = (None, 0)
    if fe:
        codes, uniq = pd.factorize(d[fe])
        ng = len(uniq)
    clusters = None
    if cluster:
        cc = pd.factorize(d[cluster])[0]
        order = np.argsort(cc, kind="stable")
        bounds = np.cumsum(np.bincount(cc))[:-1]
        clusters = np.split(order, bounds)
    est = _med_stats(xv, Mv, yv, codes, ng)
    chunks = np.array_split(np.arange(B), workers)
    seeds = np.random.SeedSequence(seed).spawn(len(chunks))
    jobs = [(xv, Mv, yv, codes, ng, clusters, len(c), s) for c, s in zip(chunks, seeds) if len(c)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        boot = np.vstack(list(ex.map(_med_chunk, jobs)))
    k = Mv.shape[1]
    names = (
        [f"a ({m})" for m in mediators]
        + [f"b ({m})" for m in mediators]
        + ["c' (direct)", "c (total)"]
        + [f"a*b ({m})" for m in mediators]
        + ["a*b (total indirect)"]
    )
    lo, hi = (1 - conf) / 2, 1 - (1 - conf) / 2
    rows = []
    for j, nm in enumerate(names):
        rows.append(
            dict(
                effect=nm,
                est=est[j],
                cil=np.quantile(boot[:, j], lo),
                cir=np.quantile(boot[:, j], hi),
                se=boot[:, j].std(ddof=1),
            )
        )
    out = pd.DataFrame(rows).set_index("effect")
    out.attrs["n"] = len(d)
    out.attrs["B"] = len(boot)
    return out


# --------------------------------------------------------------------------------------
# Quantile regression with a real bootstrap
# --------------------------------------------------------------------------------------
def _qlm_chunk(args):
    X, y, qs, B, seed = args
    rng = np.random.default_rng(seed)
    n = len(y)
    out = np.empty((B, len(qs), X.shape[1]))
    for b in range(B):
        idx = rng.integers(0, n, n)
        for j, q in enumerate(qs):
            out[b, j] = sm.QuantReg(y[idx], X[idx]).fit(q=q, max_iter=2000).params
    return out


def qlm_bootstrap(d, y, xs, qs, B=200, seed=13, workers=10):
    """Quantile regressions at ``qs`` with i.i.d. node bootstrap. Returns (point, boot) arrays."""
    X = sm.add_constant(d[xs]).to_numpy(float)
    yv = d[y].to_numpy(float)
    point = np.array([sm.QuantReg(yv, X).fit(q=q, max_iter=2000).params for q in qs])
    chunks = np.array_split(np.arange(B), workers)
    seeds = np.random.SeedSequence(seed).spawn(len(chunks))
    jobs = [(X, yv, qs, len(c), s) for c, s in zip(chunks, seeds) if len(c)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        boot = np.concatenate(list(ex.map(_qlm_chunk, jobs)), axis=0)
    return point, boot


# --------------------------------------------------------------------------------------
# Small statistics helpers
# --------------------------------------------------------------------------------------
def auc(y, score):
    """Area under the ROC curve (Mann-Whitney U / (n1*n0))."""
    r = stats.rankdata(score)
    n1 = int(np.sum(y))
    n0 = len(y) - n1
    return (r[np.asarray(y) == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def cliffs_delta(a, b):
    """Cliff's delta = 2*AUC - 1 (probability a > b minus probability a < b)."""
    u = stats.mannwhitneyu(a, b).statistic
    return 2 * u / (len(a) * len(b)) - 1


# --------------------------------------------------------------------------------------
# LaTeX helpers
# --------------------------------------------------------------------------------------
NA, NE, NO = "n/a", "n/e", "no"  # not applicable / not estimated / not included


def _stars(s):
    if not isinstance(s, str):
        return ""
    return s.replace("⁺", "$^{+}$")


def _num(x, nd=3):
    return f"{x:.{nd}f}"


def coef_cell(rec, term, nd=3):
    r = rec["report"]
    if term not in r.index:
        return NO
    row = r.loc[term]
    if pd.isna(row["cil"]):  # confidence interval not estimable
        return f"\\makecell{{{_num(row['coef'], nd)}{_stars(row['sig'])} \\\\ {{[n/e]}}}}"
    return (
        f"\\makecell{{{_num(row['coef'], nd)}{_stars(row['sig'])} \\\\ "
        f"{{[{_num(row['cil'], nd)}, {_num(row['cir'], nd)}]}}}}"
    )


def vc_cell(rec, key):
    """Variance component of a mixed model: value (SE); n/a for non-mixed models."""
    if rec["est"] != "MLM":
        return NA
    r = rec["report"]
    if key not in r.index:
        return NO
    se = r.loc[key, "se"]
    se = NE if pd.isna(se) else _num(se)  # SE not estimable when the variance is on the boundary
    return f"\\makecell{{{_num(r.loc[key, 'coef'])} \\\\ ({se})}}"


def metric_cells(rec):
    i = rec["info"]
    est = rec["est"]

    def g(k, nd):
        v = i.get(k, np.nan)
        return NE if v is None or (isinstance(v, float) and np.isnan(v)) else _num(v, nd)

    r2 = i.get("r_sq_c", i.get("r_sq", np.nan)) if est == "MLM" else i.get("r_sq", np.nan)
    r2 = NE if r2 is None or np.isnan(r2) else _num(r2, 3 if r2 < 0.01 else 2)
    ic = (lambda k: NE) if est == "RLM" else (lambda k: g(k, 1))
    return {
        "N": str(rec["n"]),
        "G": str(int(i["n_groups"])) if est == "MLM" else NA,
        "MAE": g("mae", 3),
        "MAD": g("mad", 3),
        "AIC": ic("aic"),
        "BIC": ic("bic"),
        "R2": r2,
    }


COLHEAD = [
    "(1) Baseline",
    "(2) Baseline",
    "(3) Country FE",
    "(4) Country + region FE",
    "(5) Baseline",
    "(6) Baseline",
    "(7) Country FE",
    "(8) Country + region FE",
    "(9) Country RE",
    "(10) Country + region RE",
]
SAMPLEHEAD = ["No geodata", "Geodata", "Geodata", "Geodata"] * 2 + ["Geodata", "Geodata"]


def main_table(recs, terms, labels, caption, label, note_extra=""):
    """Regression table with the ten columns of SPECS."""
    assert len(recs) == 10
    L = []
    L.append("\\begin{table}[htbp]\n\\centering")
    L.append(f"\\caption{{{caption}}}\n\\label{{{label}}}")
    L.append("\\begin{adjustbox}{width=1\\textwidth}\n\\begin{threeparttable}")
    L.append("\\begin{tabular}{lcccccccccc}\n\\toprule")
    L.append(
        "& \\multicolumn{4}{c}{OLS} & \\multicolumn{4}{c}{RLM} & \\multicolumn{2}{c}{MLM} \\\\"
    )
    L.append(
        "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-11}"
    )
    L.append("Specification & " + " & ".join(f"\\makecell{{{h}}}" for h in COLHEAD) + " \\\\")
    L.append("Sample & " + " & ".join(SAMPLEHEAD) + " \\\\")
    L.append("\\midrule")
    for t, lab in zip(terms, labels):
        L.append(lab + " & " + " & ".join(coef_cell(r, t) for r in recs) + " \\\\")
    L.append("\\midrule")
    # fixed / random effect indicators: yes / no / n/a
    def fe(r, kind):
        if r["est"] == "MLM":
            return NA
        if kind == "country":
            return "yes" if r["struct"] in ("country", "region") else "no"
        return "yes" if r["struct"] == "region" else "no"

    L.append("Country fixed effects & " + " & ".join(fe(r, "country") for r in recs) + " \\\\")
    L.append("Region fixed effects & " + " & ".join(fe(r, "region") for r in recs) + " \\\\")
    L.append(
        "Country RE variance (SE) & " + " & ".join(vc_cell(r, "Group Var") for r in recs) + " \\\\"
    )
    L.append(
        "Region RE variance (SE) & "
        + " & ".join(
            (vc_cell(r, "region Var") if r["est"] == "MLM" and r["struct"] == "region"
             else (NO if r["est"] == "MLM" else NA))
            for r in recs
        )
        + " \\\\"
    )
    L.append("\\midrule")
    mc = [metric_cells(r) for r in recs]
    for k, lab in [("N", "$N_{obs.}$"), ("G", "$N_{groups}$ (countries)"), ("MAE", "$MAE$"),
                   ("MAD", "$MAD$"), ("AIC", "$AIC$"), ("BIC", "$BIC$"), ("R2", "$R^2$")]:
        L.append(lab + " & " + " & ".join(m[k] for m in mc) + " \\\\")
    L.append("\\bottomrule\n\\end{tabular}")
    L.append(
        "\\begin{tablenotes}\\small\n\\item Note. All variables are log-transformed. Only the variables of interest are shown. "
        "Cells: coefficient with significance stars and 95\\% confidence interval. "
        "Labels: \\emph{n/a} = not applicable to this estimator, "
        "\\emph{no} = not included in this specification, \\emph{n/e} = not estimated "
        "(AIC/BIC are undefined for M-estimators). "
        "FE = fixed effects (dummies; region dummies are nested in countries and absorb country effects), "
        "RE = random intercepts (variances with standard errors in parentheses). "
        "Standard errors: OLS clustered by country (geodata) or HC1 (no geodata); RLM with Hampel M-estimator. "
        "$R^2$ is the conditional $R^2$ for MLM. "
        "Significance levels: *** $<$ 0.001, ** $<$ 0.01, * $<$ 0.05, $^{+}$ $<$ 0.1."
        + note_extra
        + "\n\\end{tablenotes}"
    )
    L.append("\\end{threeparttable}\n\\end{adjustbox}\n\\end{table}")
    return "\n".join(L) + "\n"


COMPACT_COLS = [0, 1, 3, 7, 9]  # OLS no geodata, OLS geodata, OLS country+region FE, RLM and MLM with country+region


def compact_table(blocks, caption, label, note_extra="", cols=COMPACT_COLS):
    """One compact regression table per hypothesis: a subset of the ten SPECS columns.

    blocks: list of (panel_title or None, recs, terms, labels) sharing the same columns.
    """
    sel = lambda recs: [recs[i] for i in cols]
    first = sel(blocks[0][1])
    ncol = len(first)
    # estimator group header from consecutive estimators
    groups = []
    for r in first:
        if groups and groups[-1][0] == r["est"]:
            groups[-1][1] += 1
        else:
            groups.append([r["est"], 1])
    spec_name = {"none": "Baseline", "country": "Country FE", "region": "Country + region FE"}

    def spec_head(r):
        if r["est"] == "MLM":
            return "Country + region RE"
        return spec_name[r["struct"]]

    L = ["\\begin{table}[htbp]\n\\centering", f"\\caption{{{caption}}}\n\\label{{{label}}}"]
    L.append("\\begin{adjustbox}{max width=\\textwidth}\n\\begin{threeparttable}")
    L.append("\\begin{tabular}{l" + "c" * ncol + "}\n\\toprule")
    c0, parts, rules = 2, [], []
    for est, n in groups:
        parts.append(f"\\multicolumn{{{n}}}{{c}}{{{est}}}")
        rules.append(f"\\cmidrule(lr){{{c0}-{c0 + n - 1}}}")
        c0 += n
    L.append("& " + " & ".join(parts) + " \\\\")
    L.append("".join(rules))
    L.append("Specification & " + " & ".join(f"\\makecell{{{spec_head(r)}}}" for r in first) + " \\\\")
    L.append("Sample & " + " & ".join(SAMPLEHEAD[i] for i in cols) + " \\\\")
    L.append("\\midrule")
    for k, (title, recs, terms, labels) in enumerate(blocks):
        rs = sel(recs)
        if title:
            L.append(f"\\multicolumn{{{ncol + 1}}}{{l}}{{\\emph{{{title}}}}} \\\\")
        for t, lab in zip(terms, labels):
            L.append(lab + " & " + " & ".join(coef_cell(r, t) for r in rs) + " \\\\")
        mc = [metric_cells(r) for r in rs]
        L.append("$N_{obs.}$ & " + " & ".join(m["N"] for m in mc) + " \\\\")
        L.append("$R^2$ & " + " & ".join(m["R2"] for m in mc) + " \\\\")
        L.append("\\midrule" if k < len(blocks) - 1 else "\\bottomrule")
    L.append("\\end{tabular}")
    L.append(
        "\\begin{tablenotes}\\small\n\\item Note. All variables are log-transformed. "
        "Cells: coefficient with significance stars and 95\\% confidence interval. "
        "Five of the ten specifications are shown; the complete set (country fixed effects, country random intercepts, "
        "variance components and information criteria) is reported in the Supplementary Files (Tables S1--S4). "
        "FE = fixed effects (dummies), RE = random intercepts. "
        "Standard errors: OLS clustered by country (geodata) or HC1 (no geodata); RLM with Hampel M-estimator. "
        "$R^2$ is the conditional $R^2$ for MLM. "
        "Significance levels: *** $<$ 0.001, ** $<$ 0.01, * $<$ 0.05, $^{+}$ $<$ 0.1."
        + note_extra
        + "\n\\end{tablenotes}"
    )
    L.append("\\end{threeparttable}\n\\end{adjustbox}\n\\end{table}")
    return "\n".join(L) + "\n"


def gdp_table(blocks, caption, label):
    """Table with GDP per capita; blocks = [(title, terms, labels, [4 recs])]."""
    heads = ["(1) OLS", "(2) RLM", "(3) MLM, country RE", "(4) MLM, country + region RE"]
    L = ["\\begin{table}[htbp]\n\\centering", f"\\caption{{{caption}}}\n\\label{{{label}}}"]
    L.append("\\begin{adjustbox}{width=0.9\\textwidth}\n\\begin{threeparttable}")
    L.append("\\begin{tabular}{lcccc}\n\\toprule")
    L.append("Specification & " + " & ".join(f"\\makecell{{{h}}}" for h in heads) + " \\\\")
    for title, terms, labels, recs in blocks:
        L.append("\\midrule")
        L.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for t, lab in zip(terms, labels):
            L.append(lab + " & " + " & ".join(coef_cell(r, t) for r in recs) + " \\\\")
        L.append(
            "Country RE variance (SE) & "
            + " & ".join(vc_cell(r, "Group Var") for r in recs)
            + " \\\\"
        )
        L.append(
            "Region RE variance (SE) & "
            + " & ".join(
                (vc_cell(r, "region Var") if r["est"] == "MLM" and r["struct"] == "region"
                 else (NO if r["est"] == "MLM" else NA))
                for r in recs
            )
            + " \\\\"
        )
    L.append("\\midrule")
    L.append("$N_{obs.}$ & " + " & ".join(str(r["n"]) for r in blocks[0][3]) + " \\\\")
    L.append(
        "$N_{groups}$ (countries) & "
        + " & ".join(
            (str(int(r["info"]["n_groups"])) if r["est"] == "MLM" else NA) for r in blocks[0][3]
        )
        + " \\\\"
    )
    L.append("\\bottomrule\n\\end{tabular}")
    L.append(
        "\\begin{tablenotes}\\small\n\\item Note. Geolocated sample with GDP per capita available. All variables are log-transformed. "
        "GDP per capita is a country-level variable and is therefore not combined with country or region fixed effects (it would be collinear with them). "
        "\\emph{n/a} = not applicable to this estimator, \\emph{no} = not included in this specification. "
        "OLS standard errors are clustered by country. "
        "Significance levels: *** $<$ 0.001, ** $<$ 0.01, * $<$ 0.05, $^{+}$ $<$ 0.1.\n\\end{tablenotes}"
    )
    L.append("\\end{threeparttable}\n\\end{adjustbox}\n\\end{table}")
    return "\n".join(L) + "\n"
