"""Credit risk pipeline on Home Credit data: feature selection, XGBoost PD model,
WOE points scorecard, validation and backtesting, IFRS 9 style ECL, cut-off economics,
fairness audit, stress testing and monitoring outputs.

Parts marked ASSUMPTION or PROXY exist because the data has no application date,
recoveries, repayment history of the new loan, or outcomes for rejected applicants."""
import sys
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")                      # save plots to files, never block
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import binomtest, chi2
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (brier_score_loss, confusion_matrix,
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# ───────────────────────── CONFIG ─────────────────────────
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" if (ROOT / "data").exists() else ROOT
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

SEED = 42
SAMPLE_SIZE = 200_000
MAX_FEATURES = 60
FEATURE_GRID = [10, 15, 20, 25, 30, 40, 50, 60]
AUC_TOLERANCE = 0.002          # smallest model within this of the best CV AUC
MAX_MISSING, MAX_DOMINANT, MIN_IV, MAX_CORR = 0.85, 0.99, 0.01, 0.80
EXCLUDE = ["CODE_GENDER"]      # protected attribute: not used for lending decisions
DATE_COL = None                # set to an application-date column for true OOT validation
# ── ASSUMPTIONS: replace with your lender's figures ──
LGD = {"Cash loans": 0.45, "Revolving loans": 0.65}
CCF = 0.75                     # share of a revolving limit drawn at default
EIR = 0.18                     # annual effective interest rate (discounting)
NET_MARGIN = 0.08              # lifetime net margin on a good loan, share of EAD
SCENARIOS = {                  # name: (odds-of-default multiplier, LGD add-on, weight)
    "upturn": (0.8, -0.05, 0.2), "base": (1.0, 0.0, 0.5),
    "downturn": (1.6, 0.10, 0.3), "severe stress": (2.5, 0.15, 0.0)}
RUN_OPTUNA = False             # True = re-tune on the selected features (slow)
N_TRIALS = 50
PARAMS = dict(n_estimators=373, max_depth=3, learning_rate=0.085, subsample=0.81,
              colsample_bytree=0.81, reg_alpha=0.53, reg_lambda=7.9)


def make_xgb(params):
    return xgb.XGBClassifier(**params, random_state=SEED, eval_metric="auc",
                             n_jobs=-1, verbosity=0)


def read(name, **kwargs):
    return pd.read_csv(DATA / f"HC_{name}.csv", **kwargs)


def aggregate(table, spec, prefix, key="SK_ID_CURR"):
    out = table.groupby(key).agg(spec)
    out.columns = [f"{prefix}_{col}_{stat}" for col, stat in out.columns]
    return out.reset_index()


# ───────────────────────── 1. DATA ─────────────────────────
def load_data():
    df = read("application_train")
    df = df.sample(n=min(SAMPLE_SIZE, len(df)), random_state=SEED)
    ids = set(df["SK_ID_CURR"])

    bureau = read("bureau")
    bureau = bureau[bureau["SK_ID_CURR"].isin(ids)].copy()
    bb = read("bureau_balance")
    bb = bb[bb["SK_ID_BUREAU"].isin(set(bureau["SK_ID_BUREAU"]))].copy()
    bb["LATE"] = bb["STATUS"].astype(str).isin(list("12345")).astype(int)
    bb_agg = aggregate(bb, {"MONTHS_BALANCE": ["min"], "LATE": ["mean"]},
                       "BB", key="SK_ID_BUREAU")
    bureau = bureau.merge(bb_agg, on="SK_ID_BUREAU", how="left")
    bureau["ACTIVE"] = (bureau["CREDIT_ACTIVE"] == "Active").astype(int)
    df = df.merge(aggregate(bureau, {
        "DAYS_CREDIT": ["mean", "max"], "AMT_CREDIT_SUM": ["mean", "sum"],
        "AMT_CREDIT_SUM_DEBT": ["mean", "sum"], "ACTIVE": ["sum", "mean"],
        "BB_MONTHS_BALANCE_min": ["min"], "BB_LATE_mean": ["mean", "max"],
    }, "BUREAU"), on="SK_ID_CURR", how="left")

    prev = read("previous_application")
    prev = prev[prev["SK_ID_CURR"].isin(ids)].copy()
    prev["REFUSED"] = (prev["NAME_CONTRACT_STATUS"] == "Refused").astype(int)
    df = df.merge(aggregate(prev, {
        "AMT_APPLICATION": ["mean", "max"], "AMT_CREDIT": ["mean", "max"],
        "REFUSED": ["sum", "mean"],
    }, "PREV"), on="SK_ID_CURR", how="left")

    inst = read("installments_payments")
    inst = inst[inst["SK_ID_CURR"].isin(ids)].copy()
    inst["DELAY"] = inst["DAYS_ENTRY_PAYMENT"] - inst["DAYS_INSTALMENT"]
    inst["RATIO"] = inst["AMT_PAYMENT"] / inst["AMT_INSTALMENT"].replace(0, np.nan)
    inst["LATE"] = (inst["DELAY"] > 0).astype(int)
    df = df.merge(aggregate(inst, {
        "DELAY": ["mean", "max"], "RATIO": ["mean"], "LATE": ["mean", "sum"],
    }, "INST"), on="SK_ID_CURR", how="left")

    cc = read("credit_card_balance")
    cc = cc[cc["SK_ID_CURR"].isin(ids)].copy()
    cc["UTIL"] = cc["AMT_BALANCE"] / cc["AMT_CREDIT_LIMIT_ACTUAL"].replace(0, np.nan)
    df = df.merge(aggregate(cc, {
        "AMT_BALANCE": ["mean", "max"], "UTIL": ["mean", "max"],
        "AMT_DRAWINGS_CURRENT": ["mean"], "SK_DPD": ["mean", "max"],
    }, "CC"), on="SK_ID_CURR", how="left")

    pos = read("POS_CASH_balance")
    pos = pos[pos["SK_ID_CURR"].isin(ids)]
    df = df.merge(aggregate(pos, {
        "SK_DPD": ["mean", "max"], "SK_DPD_DEF": ["mean"], "CNT_INSTALMENT": ["mean"],
    }, "POS"), on="SK_ID_CURR", how="left")
    return df.reset_index(drop=True)


def add_features(df):
    """Row-wise features only, so nothing leaks between train and test."""
    new = {}
    for c in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "AMT_ANNUITY", "AMT_GOODS_PRICE"]:
        new[f"{c}_MISSING"] = df[c].isna().astype(int)
    new["DAYS_EMPLOYED_PLACEHOLDER"] = (df["DAYS_EMPLOYED"] == 365243).astype(int)
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)

    ext = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    new["EXT_SOURCE_MEAN"] = ext.mean(axis=1)
    new["EXT_SOURCE_MIN"] = ext.min(axis=1)
    income = df["AMT_INCOME_TOTAL"].replace(0, np.nan)
    credit = df["AMT_CREDIT"].replace(0, np.nan)
    new["CREDIT_INCOME_RATIO"] = df["AMT_CREDIT"] / income
    new["ANNUITY_INCOME_RATIO"] = df["AMT_ANNUITY"] / income
    new["CREDIT_TERM"] = df["AMT_ANNUITY"] / credit
    new["CREDIT_GOODS_RATIO"] = df["AMT_CREDIT"] / df["AMT_GOODS_PRICE"].replace(0, np.nan)
    new["INCOME_PER_PERSON"] = income / df["CNT_FAM_MEMBERS"].replace(0, np.nan)
    new["EMPLOYED_TO_AGE"] = df["DAYS_EMPLOYED"] / df["DAYS_BIRTH"].replace(0, np.nan)
    new["BUREAU_DEBT_RATIO"] = (df["BUREAU_AMT_CREDIT_SUM_DEBT_sum"]
                                / df["BUREAU_AMT_CREDIT_SUM_sum"].replace(0, np.nan))
    df = pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)
    return df.replace([np.inf, -np.inf], np.nan)


# ───────────────────── 2. FEATURE SELECTION ─────────────────────
def information_value(x, y):
    if x.nunique() > 10:
        x = pd.qcut(x, 10, duplicates="drop")
    groups = x.astype(str)                       # missing becomes its own bin
    tab = pd.crosstab(groups, y) + 0.5           # smoothing avoids log(0)
    good, bad = tab[0] / tab[0].sum(), tab[1] / tab[1].sum()
    return float(((good - bad) * np.log(good / bad)).sum())


def shap_importance(model, X):
    contrib = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    return pd.Series(np.abs(contrib[:, :-1]).mean(axis=0), index=X.columns)


def select_features(X, y):
    """Uses TRAINING data only."""
    report = pd.DataFrame(index=X.columns)
    report["missing"] = X.isna().mean()
    report["dominant"] = [X[c].value_counts(normalize=True, dropna=False).iloc[0] for c in X]
    report["IV"] = [information_value(X[c], y) for c in X]
    report["status"] = "kept"
    report.loc[report["IV"] < MIN_IV, "status"] = "low IV"
    report.loc[report["dominant"] > MAX_DOMINANT, "status"] = "near constant"
    report.loc[report["missing"] > MAX_MISSING, "status"] = "mostly missing"

    cand = report[report["status"] == "kept"].sort_values("IV", ascending=False).index
    corr = X[cand].corr().abs()
    kept = []
    for c in cand:                               # strongest first
        if any(corr.loc[c, k] > MAX_CORR for k in kept):
            report.loc[c, "status"] = "correlated with a stronger feature"
        else:
            kept.append(c)
    print(f"Features: {X.shape[1]} raw -> {len(kept)} after quality, IV and correlation filters")

    imp = shap_importance(make_xgb(PARAMS).fit(X[kept], y), X[kept]).sort_values(ascending=False)
    report["shap"] = imp
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    sizes = sorted({min(n, len(imp), MAX_FEATURES) for n in FEATURE_GRID})
    rows = []
    for n in sizes:
        scores = cross_val_score(make_xgb(PARAMS), X[imp.index[:n]], y, cv=cv, scoring="roc_auc")
        rows.append((n, scores.mean(), scores.std()))
        print(f"  {n:>3} features: CV AUC = {scores.mean():.4f} +/- {scores.std():.4f}")
    curve = pd.DataFrame(rows, columns=["n_features", "cv_auc", "std"])
    best_n = int(curve.loc[curve["cv_auc"] >= curve["cv_auc"].max() - AUC_TOLERANCE,
                           "n_features"].min())
    selected = list(imp.index[:best_n])
    print(f"Chosen number of features: {best_n}")

    report["selected"] = report.index.isin(selected)
    report.sort_values(["selected", "shap", "IV"], ascending=False).to_csv(
        OUT / "feature_selection_report.csv")
    curve.to_csv(OUT / "auc_by_feature_count.csv", index=False)
    plt.figure(figsize=(7, 4))
    plt.errorbar(curve["n_features"], curve["cv_auc"], yerr=curve["std"], marker="o")
    plt.axvline(best_n, ls="--", color="green", label=f"chosen = {best_n}")
    plt.xlabel("Number of features"); plt.ylabel("5-fold CV AUC"); plt.legend()
    save("feature_count.png")
    return selected


def tune(X, y):
    import optuna

    def objective(t):
        p = dict(n_estimators=t.suggest_int("n_estimators", 100, 500),
                 max_depth=t.suggest_int("max_depth", 3, 6),
                 learning_rate=t.suggest_float("learning_rate", 0.01, 0.2, log=True),
                 subsample=t.suggest_float("subsample", 0.6, 1.0),
                 colsample_bytree=t.suggest_float("colsample_bytree", 0.6, 1.0),
                 reg_alpha=t.suggest_float("reg_alpha", 0, 10),
                 reg_lambda=t.suggest_float("reg_lambda", 0, 10))
        cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
        return cross_val_score(make_xgb(p), X, y, cv=cv, scoring="roc_auc").mean()

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=N_TRIALS)
    print("Best parameters:", study.best_params)
    return study.best_params


# ───────────────────────── 3. EVALUATION ─────────────────────────
def save(name):
    plt.tight_layout(); plt.savefig(OUT / name, dpi=150, bbox_inches="tight"); plt.close()


def ks(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def psi(expected, actual, bins=10):
    edges = np.unique(expected.quantile(np.linspace(0, 1, bins + 1)).values)
    edges = np.concatenate([[-np.inf], edges[1:-1], [np.inf]])

    def shares(s):
        counts = np.histogram(s.dropna(), bins=edges)[0]
        return np.append(counts, s.isna().sum()) / len(s) + 1e-6

    e, a = shares(expected), shares(actual)
    return float(np.sum((a - e) * np.log(a / e)))


def at_threshold(y, p, t):
    tn, fp, fn, tp = confusion_matrix(y, (p >= t).astype(int), labels=[0, 1]).ravel()
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(threshold=t, TP=tp, FP=fp, FN=fn, TN=tn, precision=precision,
                recall=recall, FPR=fp / max(fp + tn, 1),
                F1=2 * precision * recall / max(precision + recall, 1e-9))


# ───────────────────────── SPLITTING ─────────────────────────
def split_data(X, y, dates):
    """60/20/20 train, calibration, test. By time if dates exist, else random."""
    if dates is not None:
        order = dates.sort_values(kind="stable").index
        a, b = int(.6 * len(order)), int(.8 * len(order))
        return [(X.loc[i], y.loc[i]) for i in (order[:a], order[a:b], order[b:])]
    tr, rest, ytr, yrest = train_test_split(X, y, test_size=0.4, stratify=y, random_state=SEED)
    cal, te, ycal, yte = train_test_split(rest, yrest, test_size=0.5, stratify=yrest,
                                          random_state=SEED)
    return [(tr, ytr), (cal, ycal), (te, yte)]


# ───────────────────────── WOE SCORECARD ─────────────────────────
def fit_binning(x, y, categorical):
    if categorical:
        share = x.value_counts(normalize=True)
        return ("cat", set(share[share >= 0.02].index))
    edges = list(np.unique(x.dropna().quantile(np.linspace(0, 1, 7)).values))[1:-1]
    while edges:                       # merge bins until the bad rate is monotonic
        rate = y[x.notna()].groupby(np.digitize(x.dropna(), edges, right=True)).mean()
        step = np.diff(rate.values)
        sign = np.sign(rate.values[-1] - rate.values[0]) or 1
        wrong = np.where(step * sign < 0)[0]
        if len(wrong) == 0:
            break
        edges.pop(min(wrong[0], len(edges) - 1))
    return ("num", edges)


def apply_binning(x, rule, names=None):
    kind, info = rule
    if kind == "cat":
        def label(v):
            if v not in info:
                return "Other"
            if names is not None and v >= 0:
                return str(names[int(v)])
            return "Missing" if v < 0 else str(v)
        return x.map(label)
    cuts = [-np.inf] + list(info) + [np.inf]
    labels = [f"({lo:.4g}, {hi:.4g}]" for lo, hi in zip(cuts[:-1], cuts[1:])]
    pos = np.digitize(x.fillna(0), info, right=True)
    return pd.Series(np.where(x.isna(), "Missing", np.array(labels)[pos]), index=x.index)


def build_scorecard(X_train, y_train, X_test, cat_names):
    rules, woes, stats = {}, {}, []
    W_train, B_test = {}, {}
    for c in X_train:
        rules[c] = fit_binning(X_train[c], y_train, c in cat_names)
        bins = apply_binning(X_train[c], rules[c], cat_names.get(c))
        tab = pd.crosstab(bins, y_train).reindex(columns=[0, 1], fill_value=0)
        good = (tab[0] + .5) / (tab[0] + .5).sum()
        bad = (tab[1] + .5) / (tab[1] + .5).sum()
        woes[c] = np.log(good / bad)
        W_train[c] = bins.map(woes[c])
        B_test[c] = apply_binning(X_test[c], rules[c], cat_names.get(c))
        for b in tab.index:
            n = tab.loc[b].sum()
            stats.append(dict(feature=c, bin=b, clients=n, bad_rate=tab.loc[b, 1] / n,
                              WOE=woes[c][b], IV_part=(good[b] - bad[b]) * woes[c][b]))
    W_train = pd.DataFrame(W_train)
    cols = list(W_train)
    while True:                        # every coefficient must have the expected sign
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(W_train[cols], y_train)
        coef = pd.Series(lr.coef_[0], index=cols)
        if coef.max() <= 0 or len(cols) == 1:
            break
        cols.remove(coef.idxmax())
    factor = 20 / np.log(2)
    offset = 600 - factor * np.log(50)
    base = (offset - factor * lr.intercept_[0]) / len(cols)
    table = pd.DataFrame(stats)
    table = table[table["feature"].isin(cols)].copy()
    table["points"] = base - factor * table["feature"].map(coef) * table["WOE"]
    lookup = table.set_index(["feature", "bin"])["points"]
    points = pd.DataFrame({c: B_test[c].map(lookup[c]).fillna(base) for c in cols})
    score = points.sum(axis=1)
    shortfall = lookup.groupby(level=0).max()[cols] - points
    top3 = np.argsort(-shortfall.values, axis=1)[:, :3]
    reasons = pd.DataFrame(np.array(cols)[top3],
                           columns=[f"reason_{i+1}" for i in range(top3.shape[1])],
                           index=X_test.index)
    reasons.insert(0, "scorecard_score", score.round())
    p = 1 / (1 + np.exp((score - offset) / factor))
    table.to_csv(OUT / "scorecard_points.csv", index=False)
    reasons.head(1000).to_csv(OUT / "scorecard_reason_codes_sample.csv")
    return p.values, dict(rules=rules, woes=woes, model=lr, features=cols, points=table)


# ───────────────────────── BACKTESTING ─────────────────────────
def hosmer_lemeshow(y, p, groups=10):
    d = pd.DataFrame({"y": y, "p": p})
    d["g"] = pd.qcut(d["p"].rank(method="first"), groups, labels=False)
    a = d.groupby("g").agg(n=("y", "size"), obs=("y", "sum"), exp=("p", "sum"))
    stat = (((a["obs"] - a["exp"]) ** 2) / (a["exp"] * (1 - a["exp"] / a["n"]))).sum()
    return float(stat), float(chi2.sf(stat, groups))     # out-of-sample: df = groups


def grade_of(p):
    return pd.cut(p, [0, .02, .05, .10, .20, 1], labels=list("ABCDE"),
                  include_lowest=True).astype(str)


def binomial_by_grade(y, p):
    rows = []
    for g, d in pd.DataFrame({"y": y, "p": p, "g": grade_of(p)}).groupby("g"):
        test = binomtest(int(d["y"].sum()), len(d), float(d["p"].mean()))
        light = "green" if test.pvalue >= .05 else "amber" if test.pvalue >= .01 else "red"
        rows.append(dict(grade=g, clients=len(d), mean_PD=d["p"].mean(),
                         observed=d["y"].mean(), p_value=test.pvalue, status=light))
    return pd.DataFrame(rows).set_index("grade")


# ───────────────────── EAD, STAGING AND LIFETIME ECL ─────────────────────
def exposure_schedule(raw):
    """Monthly exposure matrix. ASSUMPTION: straight-line amortisation for cash loans,
    CCF x limit over 36 months for revolving loans."""
    credit = raw["AMT_CREDIT"].to_numpy(float)
    revolving = (raw["NAME_CONTRACT_TYPE"] == "Revolving loans").to_numpy()
    ratio = (raw["AMT_CREDIT"] / raw["AMT_ANNUITY"]).replace([np.inf, -np.inf], np.nan)
    term = np.clip(ratio.fillna(ratio.median()).round().to_numpy(), 6, 72)
    term = np.where(revolving, 36, term)
    t = np.arange(72)[None, :]
    remaining = np.clip(1 - t / term[:, None], 0, None)
    flat = (t < term[:, None]) * CCF
    ead = credit[:, None] * np.where(revolving[:, None], flat, remaining)
    lgd = np.where(revolving, LGD["Revolving loans"], LGD["Cash loans"])
    return ead, lgd


def assign_stage(raw, p, base_rate):
    """PROXY staging: the data has no repayment history for the new loan, so past
    delinquency and relative PD stand in for a significant increase in credit risk."""
    dpd = raw[["POS_SK_DPD_DEF_mean", "CC_SK_DPD_mean", "INST_DELAY_mean"]].fillna(0).max(axis=1)
    stage = np.ones(len(raw), dtype=int)
    stage[(p >= 2.5 * base_rate) | (dpd.to_numpy() > 30)] = 2
    stage[dpd.to_numpy() > 90] = 3
    return stage


def ecl_for(p, ead, lgd, stage, odds_mult=1.0, lgd_add=0.0):
    odds = odds_mult * p / np.clip(1 - p, 1e-9, None)
    annual = odds / (1 + odds)
    hazard = 1 - (1 - annual) ** (1 / 12)
    t = np.arange(72)
    marginal = hazard[:, None] * (1 - hazard[:, None]) ** t[None, :]   # PD term structure
    discount = (1 + EIR / 12) ** -(t + 1)
    lgd_s = np.clip(lgd + lgd_add, 0, 1)
    losses = marginal * ead * discount * lgd_s[:, None]
    ecl12, life = losses[:, :12].sum(axis=1), losses.sum(axis=1)
    final = np.where(stage == 1, ecl12, np.where(stage == 2, life, ead[:, 0] * lgd_s))
    return ecl12, life, final


# ───────────────────── CUT-OFF ECONOMICS AND SWAP SET ─────────────────────
def profit(y, approve, ead, lgd):
    good = (y == 0) * NET_MARGIN * ead
    loss = (y == 1) * lgd * ead
    return float(((good - loss) * approve).sum())


def best_cutoff(p, y, ead, lgd):
    order = np.argsort(p)
    value = np.where(y[order] == 0, NET_MARGIN * ead[order], -lgd[order] * ead[order])
    return float(p[order][np.argmax(np.cumsum(value))])


def swap_set(y, p_score, p_xgb, approval):
    a = p_score <= np.quantile(p_score, approval)
    b = p_xgb <= np.quantile(p_xgb, approval)
    groups = {"approved by both": a & b, "swap in (XGBoost only)": ~a & b,
              "swap out (scorecard only)": a & ~b, "declined by both": ~a & ~b}
    return pd.DataFrame({k: dict(clients=int(m.sum()),
                                 bad_rate=float(y[m].mean()) if m.any() else np.nan)
                         for k, m in groups.items()}).T


# ───────────────────────── FAIRNESS ─────────────────────────
def fairness_audit(groups, y, p, cutoff):
    rows = []
    for attribute, g in groups.items():
        first = len(rows)
        for value in g.value_counts()[lambda s: s >= 100].index:
            m = (g == value).to_numpy()
            ok = p[m] <= cutoff
            good, bad = y[m] == 0, y[m] == 1
            rows.append(dict(
                attribute=attribute, group=value, clients=int(m.sum()),
                approval_rate=ok.mean(), mean_PD=p[m].mean(), observed_rate=y[m].mean(),
                good_declined=(~ok[good]).mean() if good.any() else np.nan,
                bad_approved=ok[bad].mean() if bad.any() else np.nan))
        best = max((r["approval_rate"] for r in rows[first:]), default=1)
        for r in rows[first:]:
            r["adverse_impact_ratio"] = r["approval_rate"] / max(best, 1e-9)
    return pd.DataFrame(rows)


def proxy_analysis(X_train, X_test, g_train, g_test):
    """How well can the model's inputs predict the excluded attribute?"""
    keep_tr, keep_te = g_train.isin(["F", "M"]), g_test.isin(["F", "M"])
    t_tr, t_te = (g_train[keep_tr] == "M").astype(int), (g_test[keep_te] == "M").astype(int)
    probe = make_xgb(PARAMS).fit(X_train[keep_tr], t_tr)
    auc = roc_auc_score(t_te, probe.predict_proba(X_test[keep_te])[:, 1])
    imp = shap_importance(probe, X_test[keep_te]).sort_values(ascending=False)
    imp.head(15).rename("mean_abs_shap_for_gender").to_csv(OUT / "proxy_features.csv")
    return auc, list(imp.index[:5])


# ───────────────────────── MAIN ─────────────────────────
def main():
    df = add_features(load_data())
    y = df.pop("TARGET")
    dates = pd.to_datetime(df.pop(DATE_COL)) if DATE_COL else None
    gender = df["CODE_GENDER"].astype(str)
    age = pd.cut(-df["DAYS_BIRTH"] / 365.25, [0, 30, 45, 60, 120],
                 labels=["<=30", "31-45", "46-60", "60+"]).astype(str)
    ids = df["SK_ID_CURR"]
    doc_cols = [c for c in df if c.startswith("FLAG_DOCUMENT")]
    X = df.drop(columns=["SK_ID_CURR"] + doc_cols + [c for c in EXCLUDE if c in df])

    (X_train, y_train), (X_cal, y_cal), (X_test, y_test) = split_data(X, y, dates)
    raw_train, raw_test = X_train.copy(), X_test.copy()
    cat = [c for c in X if not pd.api.types.is_numeric_dtype(X[c])]
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                         encoded_missing_value=-2)
    X_train, X_cal, X_test = X_train.copy(), X_cal.copy(), X_test.copy()
    X_train[cat] = enc.fit_transform(X_train[cat])
    X_cal[cat], X_test[cat] = enc.transform(X_cal[cat]), enc.transform(X_test[cat])
    X_train, X_cal, X_test = (d.astype(float) for d in (X_train, X_cal, X_test))
    cat_names = dict(zip(cat, enc.categories_))

    features = select_features(X_train, y_train)
    (OUT / "selected_features.txt").write_text("\n".join(features))
    X_train, X_cal, X_test = X_train[features], X_cal[features], X_test[features]
    params = tune(X_train, y_train) if RUN_OPTUNA else PARAMS

    # ── PD models ──
    model = make_xgb(params).fit(X_train, y_train)
    platt = LogisticRegression(C=1e6).fit(
        model.predict(X_cal, output_margin=True).reshape(-1, 1), y_cal)

    def pd_hat(data):
        return platt.predict_proba(
            model.predict(data, output_margin=True).reshape(-1, 1))[:, 1]

    p_train, p_cal, p_test = pd_hat(X_train), pd_hat(X_cal), pd_hat(X_test)
    p_card, card = build_scorecard(X_train, y_train, X_test,
                                   {c: v for c, v in cat_names.items() if c in features})
    light = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=31,
                               random_state=SEED, verbose=-1).fit(X_train, y_train)
    preds = {"WOE scorecard": p_card, "LightGBM": light.predict_proba(X_test)[:, 1],
             "XGBoost": p_test}
    yt = y_test.to_numpy()
    comparison = pd.DataFrame({n: {"AUC": roc_auc_score(yt, p),
                                   "Gini": 2 * roc_auc_score(yt, p) - 1, "KS": ks(yt, p),
                                   "Brier": brier_score_loss(yt, p)}
                               for n, p in preds.items()}).T

    def show(title, table, name):
        print(f"\n=== {title} ===\n{table.round(4).to_string()}")
        table.to_csv(OUT / name)

    show("1. Model comparison (test)", comparison, "model_comparison.csv")

    # ── Validation and backtesting ──
    hl_stat, hl_p = hosmer_lemeshow(yt, p_test)
    print(f"\nHosmer-Lemeshow: chi2 = {hl_stat:.2f}, p = {hl_p:.4f}")
    backtest = binomial_by_grade(yt, p_test)
    show("2. Binomial backtest by grade", backtest, "backtest_grades.csv")
    if dates is None:
        print("Out-of-time / vintage analysis: NOT RUN (no application date in this data).")
    else:
        vintage = pd.DataFrame({"month": dates.loc[y_test.index].dt.to_period("M").astype(str),
                                "y": yt, "p": p_test})
        show("Vintage analysis", vintage.groupby("month").agg(
            clients=("y", "size"), observed=("y", "mean"), predicted=("p", "mean")),
            "vintage.csv")

    # ── Cut-off chosen on calibration, reported on test ──
    ead_cal, lgd_cal = exposure_schedule(X.loc[X_cal.index])
    ead, lgd = exposure_schedule(raw_test)
    cutoff = best_cutoff(p_cal, y_cal.to_numpy(), ead_cal[:, 0], lgd_cal)
    rows = []
    for rate in (.5, .6, .7, .8, .9, .95, 1.0):
        ok = p_test <= np.quantile(p_test, rate)
        rows.append(dict(approval_rate=ok.mean(), PD_cutoff=np.quantile(p_test, rate),
                         bad_rate=yt[ok].mean(), expected_loss=(p_test * lgd * ead[:, 0])[ok].sum(),
                         realised_profit=profit(yt, ok, ead[:, 0], lgd)))
    show("3. Approval rate trade-off", pd.DataFrame(rows).set_index("approval_rate"),
         "cutoff_economics.csv")
    approve = p_test <= cutoff
    print(f"Profit-maximising PD cut-off {cutoff:.4f}: approves {approve.mean():.1%}, "
          f"bad rate {yt[approve].mean():.2%} (margin and LGD are assumptions)")
    show("4. Swap set: scorecard vs XGBoost",
         swap_set(yt, p_card, p_test, float(np.clip(approve.mean(), .01, .99))), "swap_set.csv")
    print("Reject inference: NOT RUN (no outcomes for rejected applicants).")

    # ── IFRS 9 style ECL and stress testing ──
    stage = assign_stage(raw_test, p_test, y_train.mean())
    ecl12, life, final = ecl_for(p_test, ead, lgd, stage)
    show("5. Stages (PROXY)", pd.DataFrame(
        {"stage": stage, "EAD": ead[:, 0], "ECL_12m": ecl12, "ECL_lifetime": life,
         "ECL_booked": final}).groupby("stage").agg(
        clients=("EAD", "size"), EAD=("EAD", "sum"), ECL_12m=("ECL_12m", "sum"),
        ECL_lifetime=("ECL_lifetime", "sum"), ECL_booked=("ECL_booked", "sum")), "ecl_stages.csv")
    stress, weighted = {}, 0.0
    for name, (mult, add, weight) in SCENARIOS.items():
        total = ecl_for(p_test, ead, lgd, stage, mult, add)[2].sum()
        weighted += weight * total
        stress[name] = dict(weight=weight, ECL=total, ECL_to_EAD=total / ead[:, 0].sum(),
                            EAD_up_10pct=total * 1.10)
    show("6. Scenarios and stress test", pd.DataFrame(stress).T, "stress_test.csv")
    print(f"Probability-weighted ECL: {weighted:,.0f} ({weighted / ead[:, 0].sum():.2%} of EAD)")

    # ── Fairness and proxies ──
    audit = fairness_audit({"gender": gender.loc[X_test.index], "age_band": age.loc[X_test.index]},
                           yt, p_test, cutoff)
    show("7. Fairness audit", audit.set_index(["attribute", "group"]), "fairness.csv")
    flagged = audit[audit["adverse_impact_ratio"] < 0.8]
    print(f"Groups below the four-fifths screening ratio: {len(flagged)}")
    proxy_auc, proxies = proxy_analysis(X_train, X_test, gender.loc[X_train.index],
                                        gender.loc[X_test.index])
    print(f"Proxy test: inputs predict gender with AUC {proxy_auc:.3f}; main proxies: {proxies}")

    # ── Monitoring ──
    csi = pd.Series({c: psi(X_train[c], X_test[c]) for c in features}, name="CSI")
    csi.to_csv(OUT / "csi.csv")
    score_psi = psi(pd.Series(p_train), pd.Series(p_test))
    print(f"\n=== 8. Monitoring ===\nPD PSI = {score_psi:.4f}, largest CSI = {csi.max():.4f}")
    if dates is not None:
        month = dates.loc[X_test.index].dt.to_period("M").astype(str)
        monthly = pd.DataFrame({m: {"PD_PSI": psi(pd.Series(p_train), pd.Series(p_test[month == m])),
                                    **{c: psi(X_train[c], X_test.loc[month == m, c]) for c in features}}
                                for m in sorted(month.unique())}).T
        monthly.to_csv(OUT / "monthly_psi_csi.csv")

    # ── SHAP, reason codes, plots ──
    shap_importance(model, X_test).sort_values().tail(15).plot(kind="barh", figsize=(8, 6))
    save("shap_importance.png")
    contrib = model.get_booster().predict(xgb.DMatrix(X_test.head(1000)), pred_contribs=True)[:, :-1]
    order = np.argsort(-contrib, axis=1)[:, :3]
    pd.DataFrame(np.array(features)[order], index=ids.loc[X_test.index[:1000]],
                 columns=["reason_1", "reason_2", "reason_3"]).to_csv(OUT / "xgb_reason_codes_sample.csv")
    frac, mean = calibration_curve(yt, p_test, n_bins=10, strategy="quantile")
    plt.plot(mean, frac, marker="o"); plt.plot([0, mean.max()], [0, mean.max()], "k--")
    plt.xlabel("Predicted PD"); plt.ylabel("Observed default rate")
    save("calibration.png")
    for name, p in preds.items():
        fpr, tpr, _ = roc_curve(yt, p)
        plt.plot(fpr, tpr, label=name)
    plt.plot([0, 1], [0, 1], "k--"); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.legend()
    save("roc.png")

    # ── Model card, saved model, audit trail ──
    version = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    joblib.dump(dict(version=version, model=model, calibrator=platt, encoder=enc, categorical=cat,
                     features=features, scorecard=card, pd_cutoff=cutoff),
                OUT / f"model_{version}.joblib")
    record = dict(version=version, python=sys.version.split()[0], xgboost=xgb.__version__,
                  rows=len(X), data_hash=int(pd.util.hash_pandas_object(ids, index=False).sum()),
                  features=len(features), auc=float(comparison.loc["XGBoost", "AUC"]),
                  hl_p=hl_p, psi=score_psi, cutoff=cutoff, params=params)
    with open(OUT / "audit_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    (OUT / "model_card.md").write_text(f"""# Model card (version {version})
**Use:** portfolio project on application-time default risk. Not for real lending decisions.
**Target:** Home Credit payment-difficulty flag, treated as a 12-month PD (assumption).
**Primary model:** XGBoost with Platt calibration, {len(features)} features.
**Comparison model:** WOE points scorecard, {len(card['features'])} features.
**Test AUC:** {comparison.loc['XGBoost', 'AUC']:.4f} (scorecard {comparison.loc['WOE scorecard', 'AUC']:.4f}).
**Validation:** {'out-of-time' if DATE_COL else 'random hold-out only; no out-of-time test'}.
**Fairness:** gender excluded; inputs still predict it with AUC {proxy_auc:.3f}.
**Proposed monitoring policy:** check PSI/CSI monthly (review above 0.10, escalate above 0.25).
Backtest quarterly; recalibrate if a grade is red or Hosmer-Lemeshow worsens materially;
rebuild if AUC falls by more than 0.03. Replace the primary model only if a challenger wins
out of time.
**Limitations:** LGD, CCF, EIR, margin and scenarios are assumptions; staging is a proxy;
no reject inference.
""", encoding="utf-8")
    print(f"\nDone (version {version}). Outputs are in: {OUT}")


if __name__ == "__main__":
    main()
