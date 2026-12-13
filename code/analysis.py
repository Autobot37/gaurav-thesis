"""All experiments (E1-E6) from the one cached model run. CPU only.

    python -I code/analysis.py data results/outputs.jsonl results

Writes results/summary.json, results/tables/*.tex and results/figures/*.pdf.
Every reported number is computed on the TEST half; the CALIB half is used only to fit
temperature scaling, isotonic regression and the conformal threshold.
"""
import json, sys, os, math, collections
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA, OUTPUTS, RES = sys.argv[1], sys.argv[2], sys.argv[3]
SEED, B, BINS = 42, 1000, 15
EXAMS = ["JEE Advanced", "JEE Main", "UPSC GS-I"]
SHORT = {"JEE Advanced": "JEE Adv.", "JEE Main": "JEE Main", "UPSC GS-I": "UPSC GS-I"}
# validated categorical palette (dataviz skill reference instance, slots 1-4), fixed order
C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600"}
EXAM_COLOR = dict(zip(EXAMS, [C["blue"], C["orange"], C["aqua"]]))
EXAM_MARK = dict(zip(EXAMS, ["o", "s", "^"]))
METHODS = ["shipped", "raw", "temp", "isotonic"]
METHOD_LABEL = {"shipped": "Shipped (T = 2.465)", "raw": "Raw logits (T = 1)", "temp": "Temperature-scaled",
                "isotonic": "Isotonic"}
METHOD_COLOR = dict(zip(METHODS, C.values()))
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})

os.makedirs(f"{RES}/tables", exist_ok=True); os.makedirs(f"{RES}/figures", exist_ok=True)


# ---------------------------------------------------------------- load
items = {x["id"]: x for x in map(json.loads, open(f"{DATA}/questions.jsonl", encoding="utf-8"))}
split = json.load(open(f"{DATA}/split.json"))
rows = [json.loads(l) for l in open(OUTPUTS)]
meta_path = OUTPUTS.replace(".jsonl", "_meta.json")
meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
ids = [r["id"] for r in rows]
P1 = np.array([r["probs_T1"] for r in rows], dtype=float)         # raw softmax (T = 1)
PS = np.array([r["probs_shipped"] for r in rows], dtype=float)    # model's shipped temperature
Y = np.array([items[i]["answer"] for i in ids])
EX = np.array([items[i]["exam"] for i in ids])
SUBJ = np.array([items[i]["subject"] for i in ids])
YEAR = np.array([items[i]["year"] for i in ids])
FRESH = np.array([items[i]["fresh"] for i in ids])
A = np.array([items[i]["marks_right"] for i in ids]); Bn = np.array([items[i]["marks_wrong"] for i in ids])
TEST = np.array([split[i] == "test" for i in ids]); CAL = ~TEST
LOGP = np.log(np.clip(P1, 1e-12, 1))                               # = logits up to a per-row constant
N = len(ids)
rng = np.random.default_rng(SEED)


def softmax_T(logp, T):
    z = logp / T; z -= z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def nll(P, y): return float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1))))


# ---------------------------------------------------------------- recalibration (fit on CALIB only)
res_T = minimize_scalar(lambda t: nll(softmax_T(LOGP[CAL], t), Y[CAL]), bounds=(0.05, 20), method="bounded")
T_FIT = float(res_T.x)
PT = softmax_T(LOGP, T_FIT)
# isotonic: map top-label confidence -> P(correct); fitted on calib, applied to the top label
conf_raw = P1.max(1); pred = P1.argmax(1); correct = (pred == Y).astype(float)
iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(conf_raw[CAL], correct[CAL])
conf_iso = iso.predict(conf_raw)

PROBS = {"shipped": PS, "raw": P1, "temp": PT}
CONF = {"shipped": PS.max(1), "raw": conf_raw, "temp": PT.max(1), "isotonic": conf_iso}
# argmax (and therefore accuracy) is identical for all four: temperature and isotonic are monotone
assert (PS.argmax(1) == pred).all() and (PT.argmax(1) == pred).all()


# ---------------------------------------------------------------- metrics
def ece(conf, corr, bins=BINS):
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    for b in range(bins):
        m = idx == b
        if m.any(): e += m.mean() * abs(corr[m].mean() - conf[m].mean())
    return float(e)


def brier(P, y):
    oh = np.zeros_like(P); oh[np.arange(len(y)), y] = 1; return float(np.mean(((P - oh) ** 2).sum(1)))


def brier_top(conf, corr): return float(np.mean((conf - corr) ** 2))


def boot_ci(f, n, b=B):
    """percentile bootstrap over questions"""
    vals = [f(rng.integers(0, n, n)) for _ in range(b)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def mask(exam=None, test=True):
    m = TEST.copy() if test else np.ones(N, bool)
    if exam: m &= EX == exam
    return m


summary = {"n_total": N, "n_test": int(TEST.sum()), "n_calib": int(CAL.sum()), "T_fit": T_FIT,
           "T_shipped": 2.465, "model_meta": {k: meta.get(k) for k in ["model", "revision", "gpu", "torch", "transformers",
                                                                       "decider_ai", "dtype", "batch_size", "run_date_utc",
                                                                       "inference_seconds", "prompt_question"]}}

# ---------------------------------------------------------------- E1 accuracy
E1 = {}
for ex in EXAMS + [None]:
    m = mask(ex); c = correct[m]
    lo, hi = boot_ci(lambda ix: c[ix].mean(), len(c))
    E1[ex or "All"] = {"n": int(m.sum()), "acc": float(c.mean()), "ci": [lo, hi]}
by_subj = {}
for ex in EXAMS:
    for s in sorted(set(SUBJ[EX == ex])):
        m = mask(ex) & (SUBJ == s); c = correct[m]
        if m.sum() < 5: continue
        lo, hi = boot_ci(lambda ix: c[ix].mean(), len(c))
        by_subj[f"{ex}|{s}"] = {"n": int(m.sum()), "acc": float(c.mean()), "ci": [lo, hi]}
# position bias: predicted letter vs gold letter (test)
letters = {"pred": collections.Counter("ABCD"[k] for k in pred[TEST]), "gold": collections.Counter("ABCD"[k] for k in Y[TEST])}
# contamination: UPSC old vs fresh (all UPSC questions, both halves, since no fitting is involved)
fr = {}
for name, m in [("UPSC 2017--2024", (EX == "UPSC GS-I") & ~FRESH), ("UPSC 2025--2026 (fresh)", (EX == "UPSC GS-I") & FRESH)]:
    c = correct[m]; lo, hi = boot_ci(lambda ix: c[ix].mean(), len(c))
    fr[name] = {"n": int(m.sum()), "acc": float(c.mean()), "ci": [lo, hi], "ece_shipped": ece(PS.max(1)[m], c),
                "mean_conf_shipped": float(PS.max(1)[m].mean())}
summary["E1"] = {"by_exam": E1, "by_subject": by_subj, "letters": {k: dict(v) for k, v in letters.items()}, "fresh": fr}

# ---------------------------------------------------------------- E2 + E4 calibration
E2 = {}
for meth in METHODS:
    E2[meth] = {}
    for ex in EXAMS + [None]:
        m = mask(ex); cf = CONF[meth][m]; c = correct[m]
        d = {"ece": ece(cf, c), "brier_top": brier_top(cf, c), "mean_conf": float(cf.mean()), "acc": float(c.mean()),
             "mean_conf_wrong": float(cf[c == 0].mean()) if (c == 0).any() else None,
             "mean_conf_right": float(cf[c == 1].mean()) if (c == 1).any() else None}
        if meth in PROBS:
            d["brier"] = brier(PROBS[meth][m], Y[m]); d["nll"] = nll(PROBS[meth][m], Y[m])
        lo, hi = boot_ci(lambda ix: ece(cf[ix], c[ix]), len(c), b=300)
        d["ece_ci"] = [lo, hi]
        E2[meth][ex or "All"] = d
summary["E2"] = E2


# ---------------------------------------------------------------- E3 + E5 exam scoring
def marks(conf, m, t):
    """total marks on questions m when attempting iff conf > t"""
    att = conf[m] > t; c = correct[m]
    return float(np.sum(np.where(att, np.where(c == 1, A[m], -Bn[m]), 0.0))), int(att.sum())


def tau_of(ex):
    i = np.where(EX == ex)[0][0]; return float(Bn[i] / (A[i] + Bn[i]))


E3 = {}
for meth in METHODS:
    E3[meth] = {}
    for ex in EXAMS:
        m = mask(ex); tau = tau_of(ex); c = correct[m]
        all_m, _ = marks(CONF[meth], m, -1)
        thr_m, n_att = marks(CONF[meth], m, tau)
        ora = float(np.sum(np.where(c == 1, A[m], 0)))
        maxm = float(A[m].sum())
        rand = float(np.sum(0.25 * A[m] - 0.75 * Bn[m]))          # expected marks of blind guessing on every question
        cf = CONF[meth][m]; a, bn = A[m], Bn[m]

        def gain(ix):
            att = cf[ix] > tau
            s_thr = np.sum(np.where(att, np.where(c[ix] == 1, a[ix], -bn[ix]), 0))
            s_all = np.sum(np.where(c[ix] == 1, a[ix], -bn[ix]))
            return s_thr - s_all
        lo, hi = boot_ci(gain, int(m.sum()))
        mc = CAL & (EX == ex)                                     # threshold learned on the calibration half
        cal_curve = [marks(CONF[meth], mc, t)[0] for t in np.linspace(0, 1, 201)]
        t_star = float(np.linspace(0, 1, 201)[int(np.argmax(cal_curve))])
        fit_m, fit_att = marks(CONF[meth], m, t_star)

        def gain_fit(ix, t_star=t_star):
            att = cf[ix] > t_star
            return np.sum(np.where(att, np.where(c[ix] == 1, a[ix], -bn[ix]), 0)) - np.sum(np.where(c[ix] == 1, a[ix], -bn[ix]))
        flo, fhi = boot_ci(gain_fit, int(m.sum()))
        E3[meth][ex] = {"t_star_calib": t_star, "fitted": fit_m, "fitted_attempted": fit_att, "fitted_gain": fit_m - all_m, "fitted_gain_ci": [flo, fhi],
                        "min_top_prob": float(CONF[meth][m].min()),"tau": tau, "n": int(m.sum()), "max_marks": maxm, "attempt_all": all_m, "threshold": thr_m,
                        "attempted": n_att, "oracle": ora, "random_guess_expected": rand,
                        "gain": thr_m - all_m, "gain_ci": [lo, hi],
                        "captured_of_oracle_gain": (thr_m - all_m) / (ora - all_m) if ora != all_m else None}
summary["E3"] = E3

# E7 penalty sweep: hypothetical wrong-answer penalty r = b/a (reward a = 1), tau(r) = r / (1 + r)
R = np.linspace(0, 1.5, 61)
E7 = {}
for ex in EXAMS:
    m = mask(ex); c = correct[m]
    E7[ex] = {"r": R.tolist(), "attempt_all": [float(np.mean(np.where(c == 1, 1, -r))) for r in R],
              "oracle": [float(c.mean())] * len(R)}
    for meth in METHODS:
        cf = CONF[meth][m]
        E7[ex][meth] = [float(np.mean(np.where(cf > r / (1 + r), np.where(c == 1, 1, -r), 0))) for r in R]
E7_ci = {}
for ex in EXAMS:
    m = mask(ex); c = correct[m]
    for r in [0.5, 1.0, 1.5]:
        sa = np.where(c == 1, 1, -r)
        for meth in ["shipped", "temp"]:
            cf = CONF[meth][m]; sr = np.where(cf > r / (1 + r), sa, 0)
            lo, hi = boot_ci(lambda ix: sr[ix].mean() - sa[ix].mean(), len(c))
            E7_ci[f"{ex}|{r}|{meth}"] = {"all": float(sa.mean()), "rule": float(sr.mean()), "att": int((cf > r / (1 + r)).sum()),
                                         "n": int(m.sum()), "diff": float(sr.mean() - sa.mean()), "ci": [lo, hi]}
summary["E7_ci"] = E7_ci
summary["E7"] = {ex: {k: (v if k == "r" else [round(x, 4) for x in v]) for k, v in d.items()} for ex, d in E7.items()}

# per-paper headline: UPSC year papers on the test half, shipped probabilities
papers = {}
for yr in sorted(set(YEAR[EX == "UPSC GS-I"])):
    m = mask("UPSC GS-I") & (YEAR == yr)
    papers[int(yr)] = {"n": int(m.sum()), "attempt_all": marks(CONF["shipped"], m, -1)[0],
                       "threshold": marks(CONF["shipped"], m, tau_of("UPSC GS-I"))[0],
                       "threshold_temp": marks(CONF["temp"], m, tau_of("UPSC GS-I"))[0],
                       "oracle": float(np.sum(np.where(correct[m] == 1, A[m], 0))), "max": float(A[m].sum())}
summary["E3_upsc_by_year"] = papers

grid = np.linspace(0, 1, 201)
E5 = {}
for meth in METHODS:
    E5[meth] = {}
    for ex in EXAMS:
        m = mask(ex); curve = [marks(CONF[meth], m, t)[0] for t in grid]
        k = int(np.argmax(curve))
        E5[meth][ex] = {"best_t": float(grid[k]), "best_marks": curve[k], "tau": tau_of(ex),
                        "marks_at_tau": marks(CONF[meth], m, tau_of(ex))[0], "curve": curve}
summary["E5"] = {meth: {ex: {k: v for k, v in d.items() if k != "curve"} for ex, d in dd.items()} for meth, dd in E5.items()}


# ---------------------------------------------------------------- E6 conformal (split conformal, LAC score)
def conformal(P, alpha, per_exam=True):
    out = {}
    groups = EXAMS if per_exam else [None]
    sizes_all = np.zeros(N, int); cover_all = np.zeros(N, bool)
    for ex in groups:
        cm = CAL & ((EX == ex) if ex else True); tm = TEST & ((EX == ex) if ex else True)
        s = 1 - P[cm, :][np.arange(cm.sum()), Y[cm]]
        n = len(s); lvl = min(1.0, math.ceil((n + 1) * (1 - alpha)) / n)
        qhat = float(np.quantile(s, lvl, method="higher"))
        sets = P[tm] >= 1 - qhat
        sizes = sets.sum(1); cov = sets[np.arange(tm.sum()), Y[tm]]
        sizes_all[tm] = sizes; cover_all[tm] = cov
        out[ex or "pooled"] = {"qhat": qhat, "coverage": float(cov.mean()), "avg_size": float(sizes.mean()),
                               "size_hist": {int(k): int(v) for k, v in zip(*np.unique(sizes, return_counts=True))},
                               "n_cal": int(n), "n_test": int(tm.sum())}
    return out, sizes_all, cover_all


E6, SETSIZES = {}, {}
for meth in ["shipped", "temp"]:
    E6[meth] = {}
    for alpha in [0.1, 0.05]:
        r, sz, _ = conformal(PROBS[meth], alpha)
        E6[meth][str(alpha)] = r
        SETSIZES[(meth, alpha)] = sz
summary["E6"] = E6

json.dump(summary, open(f"{RES}/summary.json", "w"), indent=1)


# ================================================================ TABLES (LaTeX, booktabs)
def pct(x): return f"{100 * x:.1f}"


def tex(name, body):
    open(f"{RES}/tables/{name}.tex", "w", encoding="utf-8").write(body)


t = ["\\begin{tabular}{lrcc}", "\\toprule", "Exam & $n_{\\text{test}}$ & Accuracy (\\%) & 95\\% CI \\\\", "\\midrule"]
for ex in EXAMS + ["All"]:
    d = E1[ex]
    if ex == "All": t.append("\\midrule")
    t.append(f"{ex} & {d['n']} & {pct(d['acc'])} & [{pct(d['ci'][0])}, {pct(d['ci'][1])}] \\\\")
t.append("\\midrule"); t.append("Uniform guess & -- & 25.0 & -- \\\\")
t += ["\\bottomrule", "\\end{tabular}"]; tex("T1_accuracy", "\n".join(t))

t = ["\\begin{tabular}{llrrr}", "\\toprule", "Exam & Subject & $n$ & Acc. (\\%) & 95\\% CI \\\\", "\\midrule"]
last = None
for k, d in by_subj.items():
    ex, s = k.split("|")
    if last and ex != last: t.append("\\midrule")
    t.append(f"{SHORT[ex] if ex != last else ''} & {s} & {d['n']} & {pct(d['acc'])} & [{pct(d['ci'][0])}, {pct(d['ci'][1])}] \\\\")
    last = ex
t += ["\\bottomrule", "\\end{tabular}"]; tex("T1b_subjects", "\n".join(t))

t = ["\\begin{tabular}{lcccccc}", "\\toprule",
     "Method & ECE (\\%) & 95\\% CI & Brier & NLL & Mean conf. & Conf.\\ when wrong \\\\", "\\midrule"]
for meth in METHODS:
    d = E2[meth]["All"]
    br = f"{d['brier']:.3f}" if "brier" in d else f"{d['brier_top']:.3f}$^\\dagger$"
    nl = f"{d['nll']:.3f}" if "nll" in d else "--"
    t.append(f"{METHOD_LABEL[meth]} & {pct(d['ece'])} & [{pct(d['ece_ci'][0])}, {pct(d['ece_ci'][1])}] & {br} & {nl} & "
             f"{pct(d['mean_conf'])} & {pct(d['mean_conf_wrong'])} \\\\")
t += ["\\bottomrule", "\\end{tabular}"]; tex("T2_calibration", "\n".join(t))

t = ["\\begin{tabular}{l" + "c" * len(EXAMS) + "}", "\\toprule", "Method & " + " & ".join(SHORT[e] for e in EXAMS) + " \\\\", "\\midrule"]
for meth in METHODS:
    t.append(METHOD_LABEL[meth] + " & " + " & ".join(pct(E2[meth][e]["ece"]) for e in EXAMS) + " \\\\")
t.append("\\midrule"); t.append("Accuracy (\\%) & " + " & ".join(pct(E1[e]["acc"]) for e in EXAMS) + " \\\\")
t.append("Mean shipped conf.\\ (\\%) & " + " & ".join(pct(E2["shipped"][e]["mean_conf"]) for e in EXAMS) + " \\\\")
t += ["\\bottomrule", "\\end{tabular}"]; tex("T2b_ece_by_exam", "\n".join(t))

t = ["\\begin{tabular}{llrrrcrr}", "\\toprule",
     "Exam & Probabilities & Max & Attempt all & Rule $p>\\tau$ & Fitted $t^\\ast$ & Marks at $t^\\ast$ (att.) & Oracle \\\\", "\\midrule"]
for ex in EXAMS:
    for j, meth in enumerate(METHODS):
        d = E3[meth][ex]
        t.append(f"{SHORT[ex] + f' ($\\tau$={d['tau']:.2f})' if j == 0 else ''} & {METHOD_LABEL[meth]} & {d['max_marks']:.0f} & "
                 f"{d['attempt_all']:.1f} & {d['threshold']:.1f} & {d['t_star_calib']:.3f} & {d['fitted']:.1f} ({d['fitted_attempted']}/{d['n']}) & {d['oracle']:.0f} \\\\")
    t.append("\\midrule" if ex != EXAMS[-1] else "")
t += ["\\bottomrule", "\\end{tabular}"]; tex("T3_marks", "\n".join(x for x in t if x))

t = ["\\begin{tabular}{llrrcr}", "\\toprule", "Exam & Probabilities & $t^\\ast$ (calib.) & Gain vs.\\ attempt all & 95\\% CI & Best $t$ on test \\\\", "\\midrule"]
for ex in EXAMS:
    for j, meth in enumerate(["shipped", "temp"]):
        d = E3[meth][ex]; sw = E5[meth][ex]
        t.append(f"{ex if j == 0 else ''} & {METHOD_LABEL[meth]} & {d['t_star_calib']:.3f} & {d['fitted_gain']:+.1f} & [{d['fitted_gain_ci'][0]:+.1f}, {d['fitted_gain_ci'][1]:+.1f}] & {sw['best_t']:.3f} \\\\")
t += ["\\bottomrule", "\\end{tabular}"]; tex("T3b_gain", "\n".join(t))

t = ["\\begin{tabular}{lcrrrcr}", "\\toprule", "Exam & $r$ & Attempt all & Rule (shipped) & Rule (temp.) & Gain (shipped), 95\\% CI & Attempted \\\\", "\\midrule"]
for ex in EXAMS:
    for j, r in enumerate([0.5, 1.0, 1.5]):
        a_ = E7_ci[f"{ex}|{r}|shipped"]; b_ = E7_ci[f"{ex}|{r}|temp"]
        t.append(f"{ex if j == 0 else ''} & {r:.1f} & {a_['all']:+.3f} & {a_['rule']:+.3f} & {b_['rule']:+.3f} & {a_['diff']:+.3f} [{a_['ci'][0]:+.3f}, {a_['ci'][1]:+.3f}] & {a_['att']}/{a_['n']} \\\\")
    if ex != EXAMS[-1]: t.append("\\midrule")
t += ["\\bottomrule", "\\end{tabular}"]; tex("T7_penalty", "\n".join(t))

t = ["\\begin{tabular}{rrrrrr}", "\\toprule", "Year & $n$ & Max & Attempt all & Threshold & Oracle \\\\", "\\midrule"]
for yr, d in papers.items():
    t.append(f"{yr}{'$^\\ast$' if yr >= 2025 else ''} & {d['n']} & {d['max']:.0f} & {d['attempt_all']:.1f} & {d['threshold']:.1f} & {d['oracle']:.0f} \\\\")
t += ["\\bottomrule", "\\end{tabular}"]; tex("T3c_upsc_years", "\n".join(t))

t = ["\\begin{tabular}{llcccc}", "\\toprule",
     "& & \\multicolumn{2}{c}{$\\alpha = 0.10$} & \\multicolumn{2}{c}{$\\alpha = 0.05$} \\\\",
     "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}", "Probabilities & Exam & Coverage & Avg.\\ size & Coverage & Avg.\\ size \\\\", "\\midrule"]
for meth in ["shipped", "temp"]:
    for j, ex in enumerate(EXAMS):
        a, b = E6[meth]["0.1"][ex], E6[meth]["0.05"][ex]
        t.append(f"{METHOD_LABEL[meth] if j == 0 else ''} & {SHORT[ex]} & {pct(a['coverage'])} & {a['avg_size']:.2f} & {pct(b['coverage'])} & {b['avg_size']:.2f} \\\\")
    if meth == "shipped": t.append("\\midrule")
t += ["\\bottomrule", "\\end{tabular}"]; tex("T4_conformal", "\n".join(t))

t = ["\\begin{tabular}{lrccc}", "\\toprule", "UPSC subset & $n$ & Accuracy (\\%) & 95\\% CI & ECE shipped (\\%) \\\\", "\\midrule"]
for k, d in fr.items():
    t.append(f"{k} & {d['n']} & {pct(d['acc'])} & [{pct(d['ci'][0])}, {pct(d['ci'][1])}] & {pct(d['ece_shipped'])} \\\\")
t += ["\\bottomrule", "\\end{tabular}"]; tex("T5_fresh", "\n".join(t))

t = ["\\begin{tabular}{lcccc}", "\\toprule", "Letter & A & B & C & D \\\\", "\\midrule",
     "Gold answer (test) & " + " & ".join(str(letters["gold"].get(L, 0)) for L in "ABCD") + " \\\\",
     "Model prediction (test) & " + " & ".join(str(letters["pred"].get(L, 0)) for L in "ABCD") + " \\\\",
     "\\bottomrule", "\\end{tabular}"]
tex("T6_letters", "\n".join(t))


# ================================================================ FIGURES
def save(fig, name):
    fig.savefig(f"{RES}/figures/{name}.pdf"); fig.savefig(f"{RES}/figures/{name}.png", dpi=200); plt.close(fig)


# F1 reliability diagrams, one panel per probability source
fig, axs = plt.subplots(1, 4, figsize=(11, 3.1), sharey=True)
edges = np.linspace(0, 1, BINS + 1); mids = (edges[:-1] + edges[1:]) / 2
for ax, meth in zip(axs, METHODS):
    m = TEST; cf = CONF[meth][m]; c = correct[m]
    idx = np.clip(np.digitize(cf, edges[1:-1]), 0, BINS - 1)
    accs, confs, cnts = [], [], []
    for b in range(BINS):
        k = idx == b
        accs.append(c[k].mean() if k.any() else np.nan); confs.append(cf[k].mean() if k.any() else np.nan); cnts.append(k.sum())
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--", zorder=1)
    ok = np.array(cnts) >= 5                                   # bins with < 5 questions are not drawn (still in ECE)
    ax.bar(mids[ok], np.array(accs)[ok], width=1 / BINS - 0.012, color=METHOD_COLOR[meth], alpha=0.9, zorder=2)
    ax.plot(np.array(confs)[ok], np.array(accs)[ok], "o", ms=3.5, color=INK, zorder=3)
    ax.set_title(f"{METHOD_LABEL[meth]}\nECE = {pct(E2[meth]['All']['ece'])}%", fontsize=9.5, color=INK)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("Confidence (top option)")
axs[0].set_ylabel("Accuracy in bin")
save(fig, "F1_reliability")

# F1b confidence histograms right vs wrong (shipped)
fig, axs = plt.subplots(1, 2, figsize=(8, 2.8), sharey=True)
for ax, meth in zip(axs, ["shipped", "temp"]):
    cf = CONF[meth][TEST]; c = correct[TEST]
    bins = np.linspace(0.25, 1, 31)
    ax.hist(cf[c == 1], bins=bins, color=C["blue"], alpha=0.85, label="correct", rwidth=0.9)
    ax.hist(cf[c == 0], bins=bins, color=C["orange"], alpha=0.65, label="wrong", rwidth=0.9)
    ax.set_title(METHOD_LABEL[meth], fontsize=9.5); ax.set_xlabel("Top-option probability")
axs[0].set_ylabel("Questions"); axs[0].legend()
save(fig, "F1b_conf_hist")

# F2 accuracy by subject with CIs (horizontal dot + interval)
keys = list(by_subj.keys())
fig, ax = plt.subplots(figsize=(6.2, 0.28 * len(keys) + 0.8))
for i, k in enumerate(keys):
    ex, s = k.split("|"); d = by_subj[k]; y = len(keys) - i
    ax.plot(d["ci"], [y, y], color=EXAM_COLOR[ex], lw=2, solid_capstyle="round")
    ax.plot(d["acc"], y, EXAM_MARK[ex], color=EXAM_COLOR[ex], ms=6, mec="white", mew=1)
ax.axvline(0.25, color=INK2, lw=1, ls="--"); ax.text(0.255, len(keys) + 0.6, "chance (0.25)", color=INK2, fontsize=8)
ax.set_yticks([len(keys) - i for i in range(len(keys))]); ax.set_yticklabels([f"{SHORT[k.split('|')[0]]}: {k.split('|')[1]} (n={by_subj[k]['n']})" for k in keys], fontsize=8)
ax.set_xlabel("Accuracy on test questions (95% bootstrap CI)"); ax.set_xlim(0, 1); ax.grid(axis="y", visible=False)
for ex in EXAMS: ax.plot([], [], EXAM_MARK[ex], color=EXAM_COLOR[ex], label=ex)
ax.legend(loc="upper right", fontsize=8, bbox_to_anchor=(1.0, 1.0))
save(fig, "F2_subject_accuracy")

# F3 marks vs threshold per exam (shipped and temp), tau marked
fig, axs = plt.subplots(1, 3, figsize=(11, 3.1))
for ax, ex in zip(axs, EXAMS):
    for meth, ls in [("shipped", "-"), ("temp", "--"), ("raw", ":")]:
        ax.plot(grid, E5[meth][ex]["curve"], ls, color=METHOD_COLOR[meth], lw=2, label=METHOD_LABEL[meth])
    tau = tau_of(ex); ax.axvline(tau, color=INK2, lw=1)
    ax.axhline(0, color=INK2, lw=0.8)
    lo_, hi_ = ax.get_ylim(); ax.text(tau - 0.02, lo_ + 0.04 * (hi_ - lo_), f"τ = {tau:.2f}", color=INK, fontsize=8.5, ha="right")
    ax.set_title(f"{ex} (n = {E3['shipped'][ex]['n']})", fontsize=10); ax.set_xlabel("Attempt if top probability > t")
axs[0].set_ylabel("Total marks on test questions")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
save(fig, "F3_threshold_sweep")

# F4 risk-coverage curves per exam (shipped confidence ranking)
fig, ax = plt.subplots(figsize=(5.2, 3.4))
for ex in EXAMS:
    m = mask(ex); cf = CONF["shipped"][m]; c = correct[m]
    o = np.argsort(-cf); cs = np.cumsum(1 - c[o]); k = np.arange(1, len(o) + 1)
    ax.plot(k / len(o), cs / k, color=EXAM_COLOR[ex], lw=2, label=ex)
    ax.plot(1, 1 - c.mean(), EXAM_MARK[ex], color=EXAM_COLOR[ex], ms=7, mec="white")
ax.set_xlabel("Coverage (fraction attempted, most confident first)"); ax.set_ylabel("Error rate among attempted")
ax.set_ylim(0, 1); ax.set_xlim(0, 1.02); ax.legend(fontsize=8)
save(fig, "F4_risk_coverage")

# F5 conformal set-size distribution per exam (alpha = 0.1, shipped vs temp)
fig, axs = plt.subplots(1, 3, figsize=(10, 2.8), sharey=True)
for ax, ex in zip(axs, EXAMS):
    w = 0.38
    for j, meth in enumerate(["shipped", "temp"]):
        h = E6[meth]["0.1"][ex]["size_hist"]; tot = sum(h.values())
        xs = np.arange(0, 5)
        ax.bar(xs + (j - 0.5) * w, [h.get(int(x), 0) / tot for x in xs], width=w - 0.04, color=METHOD_COLOR[meth],
               label=f"{METHOD_LABEL[meth]} (avg {E6[meth]['0.1'][ex]['avg_size']:.2f})")
    ax.set_xticks(range(0, 5)); ax.set_xlabel("Prediction-set size"); ax.set_title(f"{ex}", fontsize=10)
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=7, loc="upper left")
axs[0].set_ylabel("Share of test questions")
save(fig, "F5_set_sizes")

# F6 UPSC per-year marks (shipped): attempt all vs threshold vs oracle
yrs = list(papers.keys())
fig, ax = plt.subplots(figsize=(7, 3))
x = np.arange(len(yrs)); w = 0.27
for j, (key, col, lab) in enumerate([("attempt_all", C["orange"], "Attempt all"), ("threshold", C["blue"], "Threshold rule (τ)"),
                                     ("oracle", C["aqua"], "Oracle")]):
    ax.bar(x + (j - 1) * w, [papers[y][key] for y in yrs], width=w - 0.03, color=col, label=lab)
ax.axhline(0, color=INK2, lw=0.8); ax.set_xticks(x); ax.set_xticklabels([f"{y}{'*' if y >= 2025 else ''}" for y in yrs])
ax.set_ylabel("Marks (test questions)"); ax.legend(fontsize=8, ncol=3, loc="upper left"); ax.grid(axis="x", visible=False)
save(fig, "F6_upsc_years")

# F7 penalty sweep
fig, axs = plt.subplots(1, 3, figsize=(11, 3.1), sharey=True)
for ax, ex in zip(axs, EXAMS):
    d = E7[ex]; r = np.array(d["r"])
    ax.plot(r, d["attempt_all"], color=INK2, lw=1.6, ls="--", label="Attempt all")
    for meth, ls in [("shipped", "-"), ("temp", "-"), ("isotonic", ":")]:
        ax.plot(r, d[meth], ls, color=METHOD_COLOR[meth], lw=2, label=f"Skip if p < τ(r): {METHOD_LABEL[meth]}")
    i = np.where(EX == ex)[0][0]; r0 = Bn[i] / A[i]
    ax.axvline(r0, color=INK, lw=1); ax.text(r0 + 0.02, 0.9, f"real exam\nr = {r0:.2f}", fontsize=8, color=INK, va="top")
    ax.axvline(1 / 3, color=INK2, lw=0.8, ls=":"); ax.axhline(0, color=INK2, lw=0.8)
    if abs(r0 - 1 / 3) > 1e-6:
        ax.text(1 / 3 + 0.02, -0.75, "r = 1/3:\nblind guess\nworth 0", fontsize=7.5, color=INK2)
    ax.set_title(ex, fontsize=10); ax.set_xlabel("Penalty ratio r = b / a"); ax.set_ylim(-1.0, 1.0)
axs[0].set_ylabel("Expected marks per question (a = 1)")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.02))
save(fig, "F7_penalty_sweep")

print(json.dumps({"T_fit": T_FIT, "E1": {k: (round(v["acc"], 3), v["n"]) for k, v in E1.items()},
                  "ECE": {m: round(E2[m]["All"]["ece"], 3) for m in METHODS},
                  "E3_shipped": {e: (E3["shipped"][e]["attempt_all"], E3["shipped"][e]["threshold"], E3["shipped"][e]["t_star_calib"], E3["shipped"][e]["fitted"], E3["shipped"][e]["oracle"], round(E3["shipped"][e]["min_top_prob"], 3)) for e in EXAMS},
                  "E6_shipped_0.1": {e: (round(E6["shipped"]["0.1"][e]["coverage"], 3), round(E6["shipped"]["0.1"][e]["avg_size"], 2)) for e in EXAMS}},
                 indent=1))
