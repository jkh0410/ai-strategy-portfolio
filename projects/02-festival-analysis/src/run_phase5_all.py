"""Festival curation / Phase 5. Run with --input extracted_handoff --output result.
The optional --zip path packages the exact return files. See the ingest note.
"""

import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
import argparse
import gzip
import hashlib
import json
import math
import re
import shutil
import sys
import zipfile
from datetime import datetime, timezone, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.metrics.pairwise import cosine_similarity, manhattan_distances
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

SEED = 42
COMMON, FULL = "COMMON_445", "COMPLETE_505"  # Historical schema keys. n comes from measured rows.
M1 = [
    "x1_log_pre_t0_comments",
    "x1_pre2026_dom_fest_hits",
    "x1_pre2026_overseas_hits",
    "x1_stage_prime_tier",
]
M2 = M1 + ["x2_velocity_c_per_vid_day", "x2_audio_clean_len_median"]
GAPS = ["x3_len_ratio_live_over_audio", "x3_immersion_gap_pp"]
M3 = M2 + GAPS
MORE = [
    "x1_channel_career_years",
    "x1_prior_2026_fests_before_t0",
    "x2_momentum_60v120",
    "x2_avg_likes",
    "x2_reply_rate",
    "x2_audio_ko_ratio",
    "x2_audio_neg_rate",
    "x3_ko_ratio_gap_pp",
    "x3_live_avg_likes",
]
GAP_TF = "x3_tfidf_immersion_gap_pp"
FLAG = "x3_has_live_text"
STAGES = ["M1", "M2", "M3", "M3_TFIDF", "M3_PLUS"]
GRIDS = {
    "LogisticRegression": [0.1, 1, 10],
    "KNN": [3, 5, 7, 9, 11, 13, 15],
    "DecisionTree": list(range(1, 11)),
    "RandomForest": [3, 6],
}
SHORT = {"LogisticRegression": "logreg", "KNN": "knn", "DecisionTree": "dt", "RandomForest": "rf"}
MODES = ["default_0.5", "balanced", "high_recall", "high_prec"]
QNAME = ["Q1_PRIORITY_GEM", "Q2_WILDCARD_CROSSOVER", "Q3_IDENTITY_STABLE", "Q4_LOW_PRIORITY"]
BASE = "라이브 현장 사운드 연주 무대 음향 직관 소름 미쳤 떼창 관객 밴드 기타 드럼 베이스 보컬 퍼포먼스 에너지 성량 음색 카리스마 합주 몰입 전율 live stage sound performance band guitar drums bass vocals crowd energy goosebumps unreal insane amazing ライブ 最高 現場 演奏 音 生 鳥肌 かっこよ".split()
NEG = "논란 표절 실망 최악 취소 환불 병크 학폭 음주 혐오 scandal worst disappointed refund cancel fake lipsync 립싱크".split()
THEME = (
    BASE
    + "합창 떼창 화음 기타리프 드러머 관람 앵콜 앙코르 객석 콘서트 concert harmony solo setlist encore vocalist drummer gig acoustic jam tour 공연 공연장 페스티벌 festival".split()
)
WORD = re.compile(r"(?u)\b[^\W\d_]{2,}\b")


def identifiers(frame):
    return list(zip(frame.festival_id, frame.artist_id))


def table(path):
    return pd.read_csv(path, encoding="utf-8-sig")


def output_csv(frame, out, name):
    frame.to_csv(out / name, index=False, encoding="utf-8-sig", float_format="%.10g")


def label(frame, u=3, r=1.5, eff="u_eff_max", pre="u_pre_28d"):
    return (
        ((frame[eff] - frame[pre] >= u) & ((frame[eff] + 1) / (frame[pre] + 1) >= r))
        .astype(int)
        .to_numpy()
    )


def stage_model(alg, param):
    if alg == "LogisticRegression":
        return LogisticRegression(C=param, solver="lbfgs", max_iter=1000, random_state=SEED)
    if alg == "KNN":
        return KNeighborsClassifier(n_neighbors=param, algorithm="brute")
    if alg == "DecisionTree":
        return DecisionTreeClassifier(max_depth=param, min_samples_leaf=4, random_state=SEED)
    return RandomForestClassifier(
        n_estimators=64,
        max_depth=param,
        min_samples_leaf=4,
        max_features="sqrt",
        random_state=SEED,
        n_jobs=1,
    )


def folds(d, rows, target, n, seed):
    split = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    for a, b in split.split(rows, target[rows], d.artist_id.to_numpy()[rows]):
        assert set(d.artist_id.iloc[rows[a]]).isdisjoint(d.artist_id.iloc[rows[b]])
        yield rows[a], rows[b]


def cutoff(d, tr):
    # Maximize worst positive count across the nonempty half-year and axis strata;
    # then total positive count; ties favor the more conservative absolute cutoff.
    records = []
    for u in [3, 4, 5]:
        z = d.iloc[tr].assign(target=label(d.iloc[tr], u))
        groups = [("all", "all", len(z), int(z.target.sum()))]
        for name in ["half_year", "objective_axis"]:
            for value, sub in z.groupby(name):
                groups.append((name, value, len(sub), int(sub.target.sum())))
        quality = (min(x[3] for x in groups[1:]), groups[0][3], u)
        records.append((quality, groups))
    choice = max(records)[0][2]
    return choice, [(u[2], *g) for u, groups in records for g in groups]


class Data:
    def __init__(self, folder):
        self.folder = Path(folder)
        for prefix in ("00_READ_FIRST", "02_DATA", "03_PROPOSAL"):
            next(self.folder.glob(prefix + "*.md")).read_text(encoding="utf-8-sig")
        base = self.folder / "data"
        self.d = d = table(base / "04_modeling_dataset_2026.csv")
        assert len(d) == len(set(identifiers(d))) and d.shape[1] == 78
        self.all = np.arange(len(d))
        self.full = self.all[d.audio_obs_complete_for_28d]
        self.gaps = self.all[d[GAPS].notna().all(axis=1)]
        self.common = np.intersect1d(self.full, self.gaps)
        self.scopes = {COMMON: self.common, FULL: self.full}
        self.provisional = label(d)
        self.fold = np.full(len(d), -1)
        for j, (_, v) in enumerate(folds(d, self.full, self.provisional, 5, SEED)):
            self.fold[v] = j
        # Include catalog-only artists in one deterministic evaluation group.
        artist_folds = (
            d.iloc[self.full]
            .assign(fold=self.fold[self.full])
            .groupby("artist_id")
            .fold.first()
            .to_dict()
        )
        self.catalog_fold = {
            a: artist_folds.get(a, int(hashlib.sha256(a.encode()).hexdigest()[:8], 16) % 5)
            for a in d.artist_id.unique()
        }
        assert all(
            self.catalog_fold[a] == f for a, f in zip(d.artist_id.iloc[self.full], self.fold[self.full])
        )
        ref = self.common[self.fold[self.common] >= 2]
        self.u, self.cut_audit = cutoff(d, ref)
        self.y = label(d, self.u)
        with gzip.open(base / "04_pre_t0_text_corpus.jsonl.gz", "rt", encoding="utf-8-sig") as f:
            items = [json.loads(s) for s in f]
        mapping = {(b["festival_id"], b["artist_id"]): b for b in items}
        assert len(mapping) == len(items) == len(d) and set(mapping) == set(identifiers(d))
        self.comments = []
        self.docs = []
        for i, key in enumerate(identifiers(d)):
            record = mapping[key]
            assert record["t0_date"] == d.t0_date.iat[i]
            for col in ["audio_x180_texts", "live_pre_t0_texts"]:
                texts = [str(s).casefold() for s in record[col]]
                self.comments.append(texts)
                # Binary term presence per appearance and medium. No vocabulary is fitted here.
                self.docs.append(" ".join(sorted({w for s in texts for w in WORD.findall(s)})))
        self.text_cache = {}
        self.gap_cache = {}
        self.num = d[M3 + MORE + [FLAG]].copy()
        self.edges = table(base / "04_pre_t0_user_artist_multi.csv")
        self.source_summary = json.loads(
            (base / "04_pre_t0_user_artist_summary.json").read_text(encoding="utf-8-sig")
        )
        assert not self.edges.duplicated(["user_id", "artist_id"]).any()
        assert self.edges.last_comment_date_kst.max() < d.t0_date.min()
        assert ((d.u_ann_28d_prorated.combine(d.u_post_28d, max) - d.u_eff_max).abs() < 0.001).all()

    def textfit(self, tr, latent=False):
        key = (tuple(tr), latent)
        if key in self.text_cache:
            return self.text_cache[key]
        d = self.d
        doc_ids = np.column_stack((tr * 2, tr * 2 + 1)).ravel()
        vec = TfidfVectorizer(
            tokenizer=str.split,
            token_pattern=None,
            lowercase=False,
            binary=True,
            min_df=2,
            max_features=6000,
            sublinear_tf=False,
        )
        vec.fit([self.docs[i] for i in doc_ids])
        mat = vec.transform(self.docs)
        if latent:
            decomp = TruncatedSVD(n_components=6, random_state=SEED)
            decomp.fit(mat[doc_ids])
            z = decomp.transform(mat)
            result = (z[0::2] + z[1::2]) / 2
        else:
            terms = vec.get_feature_names_out()
            audit = []
            extra = set()
            y = self.y[tr]
            for name, left, right in [
                ("live_vs_audio", tr * 2 + 1, tr * 2),
                ("y1_vs_y0_live", tr[y == 1] * 2 + 1, tr[y == 0] * 2 + 1),
            ]:
                a = np.asarray(mat[left].mean(axis=0)).ravel()
                b = np.asarray(mat[right].mean(axis=0)).ravel()
                for group, sign in [("A", 1), ("B", -1)]:
                    order = np.argsort(-sign * (a - b), kind="stable")[:20]
                    for rank, i in enumerate(order, 1):
                        t = terms[i]
                        # Outcome-labeled audit never selects new words. Only medium contrast can extend the dictionary.
                        admit = (
                            name == "live_vs_audio"
                            and group == "A"
                            and t not in BASE
                            and any(s in t for s in THEME)
                        )
                        if admit:
                            extra.add(t)
                        audit.append(
                            dict(
                                audit_type=name,
                                direction=group,
                                rank=rank,
                                term=t,
                                score_group_a=a[i],
                                score_group_b=b[i],
                                diff_or_log_odds=a[i] - b[i],
                                in_base_immersion_tokens=t in BASE,
                            )
                        )
            for q in audit:
                q["added_to_tfidf_lexicon"] = q["term"] in extra
            lexkey = tuple(sorted(extra))
            if lexkey not in self.gap_cache:
                hits = re.compile("|".join(map(re.escape, BASE + list(lexkey))))
                negative = re.compile("|".join(map(re.escape, NEG)))
                fractions = np.array(
                    [
                        (
                            100
                            * sum(bool(hits.search(s)) and not negative.search(s) for s in texts)
                            / len(texts)
                            if texts
                            else np.nan
                        )
                        for texts in self.comments
                    ]
                )
                self.gap_cache[lexkey] = fractions[1::2] - fractions[0::2]
            result = self.gap_cache[lexkey], audit
        self.text_cache[key] = result
        return result


def compute_vif(x):
    if x.shape[1] == 1:
        return np.array([1.0])
    vals = []
    for j in range(x.shape[1]):
        if np.ptp(x[:, j]) < 1e-12:
            vals.append(np.inf)
            continue
        others = np.delete(x, j, axis=1)
        r = LinearRegression().fit(others, x[:, j]).score(others, x[:, j])
        vals.append(1 / max(1e-12, 1 - r))
    return np.array(vals)


class Design:
    def __init__(self, data, tr, scope, keep_audit=False):
        self.tr = tr
        self.data = data
        numeric = data.num.copy()
        numeric[GAP_TF], self.audit = data.textfit(tr)
        self.items = {}
        self.vif_steps = []
        candidates = {
            "M1": M1,
            "M2": M2,
            "M3": M3,
            "M3_TFIDF": M2 + [GAPS[0], GAP_TF],
            "M3_PLUS": M3 + MORE,
        }
        for stage, base in candidates.items():
            names = list(base)
            if scope == FULL and stage in ["M3", "M3_TFIDF", "M3_PLUS"]:
                names.append(FLAG)
            raw = numeric[names]
            arr = (
                SimpleImputer(strategy="median", keep_empty_features=True)
                .fit(raw.iloc[tr])
                .transform(raw)
            )
            if stage == "M3_PLUS":
                while True:
                    vs = compute_vif(arr[tr])
                    bad = [i for i, v in enumerate(vs) if v >= 5 and names[i] in MORE]
                    if not bad and max(vs) >= 5 and any(n in MORE for n in names):
                        # Remove the extension whose removal most reduces the maximum VIF.
                        bad = [
                            min(
                                [i for i, n in enumerate(names) if n in MORE],
                                key=lambda i: max(compute_vif(np.delete(arr[tr], i, axis=1))),
                            )
                        ]
                    if not bad:
                        break
                    j = max(bad, key=lambda i: vs[i])
                    self.vif_steps.append((names[j], vs[j]))
                    names.pop(j)
                    arr = np.delete(arr, j, axis=1)
                assert max(vs) < 5, "Core predictors alone exceed VIF rule"
            scaler = StandardScaler().fit(arr[tr])
            self.items[stage] = (
                names,
                scaler.transform(arr),
                compute_vif(arr[tr]) if keep_audit else None,
            )


def threshold_rules(y, p):
    levels = np.unique(p)
    pred = p[:, None] >= levels
    tp = (pred * y[:, None]).sum(axis=0)
    fp = pred.sum(axis=0) - tp
    recall = tp / max(1, y.sum())
    spec = 1 - fp / max(1, (1 - y).sum())
    prec = tp / np.maximum(1, tp + fp)
    bal = (recall + spec) / 2

    def pick(valid, first, second):
        ids = np.flatnonzero(valid)
        return float(levels[max(ids, key=lambda i: (first[i], second[i], levels[i]))])

    return {
        "default_0.5": 0.5,
        "balanced": pick(np.ones_like(tp, bool), bal, prec),
        "high_recall": pick(recall >= 0.70, prec, recall),
        "high_prec": pick(tp + fp >= max(3, math.ceil(0.05 * len(y))), prec, recall),
    }


def slice_flags(d, idx, q75):
    z = d.iloc[idx]
    dom = z[M1[1]].to_numpy()
    small = z[M1[0]].to_numpy() <= q75
    nonprime = z[M1[3]].to_numpy() == 0
    pure = (
        (z.x1_is_headliner.to_numpy() == 0)
        & ((dom + z.x1_prior_2026_fests_before_t0.to_numpy()) <= 1)
        & small
    )
    return (dom <= 2) & nonprime, nonprime & small, pure


def fit_unit(data, scope, protocol, tag, tr, te, val=None):
    d = data.d
    y = data.y
    assert cutoff(d, tr)[0] == data.u
    design = Design(data, tr, scope, True)
    if val is None:
        splits = list(folds(d, tr, y, 3, SEED + 17))
        pieces = [(Design(data, a, scope), a, b) for a, b in splits]
        validation = np.concatenate([b for _, _, b in pieces])
    else:
        pieces = [(design, tr, val)]
        validation = val
    q75 = d.iloc[tr][M1[0]].quantile(0.75)
    rec = []
    eff = []
    curves = []
    tunes = {}
    for stage in STAGES:
        names, x, vif = design.items[stage]
        for i, n in enumerate(names):
            eff.append(dict(stage=stage, algorithm="VIF", feature=n, vif=vif[i], vif_action="kept"))
        if stage == "M3_PLUS":
            for n, v in design.vif_steps:
                eff.append(dict(stage=stage, algorithm="VIF", feature=n, vif=v, vif_action="removed"))
        for alg, grid in GRIDS.items():
            candidates = []
            for param in grid:
                preds = []
                for dx, a, b in pieces:
                    arr = dx.items[stage][1]
                    clf = stage_model(alg, param).fit(arr[a], y[a])
                    preds.append(clf.predict_proba(arr[b])[:, 1])
                prob = np.concatenate(preds)
                ap = average_precision_score(y[validation], prob)
                candidates.append((ap, param, prob))
                if alg == "DecisionTree" and stage == "M3":
                    curves.append(dict(param=param, inner_ap=ap))
            ap, param, valid_prob = max(candidates, key=lambda c: c[0])
            cuts = threshold_rules(y[validation], valid_prob)
            final = stage_model(alg, param).fit(x[tr], y[tr])
            p = final.predict_proba(x[te])[:, 1]
            rec.append((stage, alg, param, cuts, p))
            if stage == "M3" and alg == "LogisticRegression":
                tunes["m3"] = (final, design.items[stage], cuts)
            if alg == "LogisticRegression":
                for n, v in zip(names, final.coef_[0]):
                    eff.append(
                        dict(stage=stage, algorithm=alg, feature=n, coef_std=v, odds_ratio=np.exp(v))
                    )
            if alg == "RandomForest":
                imp = permutation_importance(
                    final, x[te], y[te], n_repeats=7, scoring="average_precision", random_state=SEED
                )
                ranks = np.argsort(np.argsort(-imp.importances_mean)) + 1
                for i, n in enumerate(names):
                    eff.append(
                        dict(
                            stage=stage,
                            algorithm=alg,
                            feature=n,
                            rf_impurity_importance=final.feature_importances_[i],
                            perm_importance_mean=imp.importances_mean[i],
                            perm_importance_std=imp.importances_std[i],
                            perm_rank=ranks[i],
                        )
                    )
    return dict(
        scope=scope,
        protocol=protocol,
        tag=tag,
        tr=tr,
        te=te,
        q75=q75,
        rec=rec,
        eff=eff,
        curves=curves,
        audit=design.audit,
        reg_x=design.items["M3"][1],
        tf_gap=data.textfit(tr)[0],
        main=tunes["m3"],
        q90=d.iloc[tr][M1[0]].quantile(0.90),
    )


def train(data):
    units = []
    for scope, idx in data.scopes.items():
        f = data.fold[idx]
        plans = [("HOLDOUT_TEST", "A", idx[f >= 2], idx[f == 0], idx[f == 1])]
        for j in range(5):
            plans.append(("OOF_5FOLD", str(j), idx[f != j], idx[f == j], None))
        half = data.d.half_year.to_numpy()[idx]
        plans.append(("CHRONO_2H_ALL", "C", idx[half == "1H"], idx[half == "2H"], None))
        for protocol, tag, tr, te, val in plans:
            print(scope, protocol, tag, len(tr), len(te), flush=True)
            units.append(fit_unit(data, scope, protocol, tag, tr, te, val))
    return units


def row_predictions(data, units):
    d = data.d
    groups = []
    effects = []
    lex = []
    curves = []
    for unit in units:
        scope, protocol, tag = [unit[k] for k in ("scope", "protocol", "tag")]
        keys = dict(sample_scope=scope, protocol=protocol, fold_id=tag)
        te = unit["te"]
        df = d.iloc[te][
            [
                "festival_id",
                "festival_name",
                "objective_axis",
                "half_year",
                "artist_id",
                "canonical_ko",
                "canonical_en",
                "delta_u",
                "ratio_u",
                "dominant_window",
                "origin_country",
                "t0_date",
                "stage_tier",
            ]
        ].copy()
        df["row_id"] = te
        df["y_true"] = data.y[te]
        df["obs_complete_28d"] = True
        df["has_live_text"] = d.iloc[te][FLAG]
        df["oof_fold"] = data.fold[te]
        df["holdout_split"] = np.select(
            [data.fold[te] == 0, data.fold[te] == 1], ["test", "val"], default="train"
        )
        for k, v in keys.items():
            df[k] = v
        for name, arr in zip(
            ["proposal_nonprime", "nonmega_subslot", "pure_indie_gem"], slice_flags(d, te, unit["q75"])
        ):
            df["in_slice_" + name] = arr
        df["train_q75"] = unit["q75"]
        df[GAP_TF] = unit["tf_gap"][te]
        df["seen_any_1h"] = df.artist_id.isin(d.loc[d.half_year.eq("1H"), "artist_id"])
        additions = {}
        for stage, alg, param, cuts, p in unit["rec"]:
            key = SHORT[alg] + "_" + stage.lower().replace("_plus", "plus")
            additions["prob_" + key] = p
            additions["param_" + key] = param
            for mode in MODES:
                additions["cut_" + key + "_" + mode] = cuts[mode]
        groups.append(pd.concat([df, pd.DataFrame(additions, index=df.index)], axis=1))
        effects.extend([{**keys, **e} for e in unit["eff"]])
        lex.extend([{**keys, **e} for e in unit["audit"]])
        curves.extend([{**keys, **e} for e in unit["curves"]])
    z = pd.concat(groups, ignore_index=True)
    unseen = z[z.protocol.eq("CHRONO_2H_ALL") & ~z.seen_any_1h].copy()
    unseen["protocol"] = "CHRONO_2H_UNSEEN"
    return (
        pd.concat([z, unseen], ignore_index=True),
        pd.DataFrame(effects),
        pd.DataFrame(lex),
        pd.DataFrame(curves),
    )


def bootstrap_weights(artists):
    names, groups = np.unique(artists, return_inverse=True)
    rng = np.random.default_rng(SEED)
    g = len(names)
    return rng.multinomial(g, np.full(g, 1 / g), size=1000)[:, groups].astype(np.float64)


def bootstrap_metrics(y, p, weights):
    order = np.argsort(-p, kind="stable")
    s = p[order]
    starts = np.r_[0, np.flatnonzero(np.diff(s) != 0) + 1]
    a = np.add.reduceat(weights[:, order] * y[order], starts, axis=1)
    b = np.add.reduceat(weights[:, order] * (1 - y[order]), starts, axis=1)
    ac = np.cumsum(a, axis=1)
    bc = np.cumsum(b, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        roc = np.sum(b * (ac - a / 2), axis=1) / (ac[:, -1] * bc[:, -1])
        precision = np.divide(ac, ac + bc, out=np.zeros_like(ac), where=ac + bc > 0)
        ap = np.sum(a * precision, axis=1) / ac[:, -1]
    return roc, ap


def interval(values):
    x = np.asarray(values)
    x = x[np.isfinite(x)]
    return np.quantile(x, [0.025, 0.975]) if len(x) else (np.nan, np.nan)


def safe_ratio(a, b):
    return a / b if b else np.nan


def slice_rows(z, scope):
    yield ("ALL_" + scope, z)
    for name in ["proposal_nonprime", "nonmega_subslot", "pure_indie_gem"]:
        yield ("SLICE_" + name.upper(), z[z["in_slice_" + name]])
    for name, mask in [
        ("ORIGIN_DOMESTIC", z.origin_country.eq("KR")),
        ("ORIGIN_OVERSEAS", ~z.origin_country.eq("KR")),
    ]:
        yield (name, z[mask])
    for a, tag in enumerate(["MEGA_ROCK", "CURATED_GEM", "DOMESTIC_BAND"], 1):
        yield (f"AXIS_{a}_{tag}", z[z.objective_axis.str.startswith("axis" + str(a) + "_")])


def score_models(pred):
    results = []
    comparable = []
    for (scope, protocol), frame in pred.groupby(["sample_scope", "protocol"], sort=False):
        for sn, z in slice_rows(frame, scope):
            n = len(z)
            y = z.y_true.to_numpy()
            weights = bootstrap_weights(z.artist_id) if n and protocol == "OOF_5FOLD" else None
            cache = {}
            for stage in STAGES:
                for alg in GRIDS:
                    key = SHORT[alg] + "_" + stage.lower().replace("_plus", "plus")
                    p = z["prob_" + key].to_numpy()
                    order = np.lexsort((z.artist_id, z.festival_id, -p))
                    both = len(np.unique(y)) == 2
                    auc = roc_auc_score(y, p) if both else np.nan
                    ap = average_precision_score(y, p) if y.sum() else np.nan
                    ci_ap = ci_roc = (np.nan, np.nan)
                    if weights is not None and both:
                        br, ba = bootstrap_metrics(y, p, weights)
                        ci_roc = interval(br)
                        ci_ap = interval(ba)
                        cache[(stage, alg)] = (br, ba, ap, auc)
                    top3 = []
                    for _, g in z.iloc[order].groupby("festival_id"):
                        top3.append(g.y_true.iloc[:3].mean())
                    rank_metrics = dict(
                        roc_auc=auc,
                        roc_auc_ci_low=ci_roc[0],
                        roc_auc_ci_high=ci_roc[1],
                        pr_auc=ap,
                        pr_auc_ci_low=ci_ap[0],
                        pr_auc_ci_high=ci_ap[1],
                        prec_at_10=y[order[:10]].mean() if n else np.nan,
                        prec_at_20=y[order[:20]].mean() if n else np.nan,
                        mean_prec_at_3_fest=np.mean(top3) if top3 else np.nan,
                        returned_at_10=min(n, 10),
                        returned_at_20=min(n, 20),
                    )
                    for mode in MODES:
                        cuts = z["cut_" + key + "_" + mode].to_numpy()
                        yh = p >= cuts
                        tp = int(sum(y * yh))
                        fp = int(sum((1 - y) * yh))
                        fn = int(y.sum() - tp)
                        tn = int(n - y.sum() - fp)
                        results.append(
                            dict(
                                protocol=protocol,
                                sample_scope=scope,
                                slice_name=sn,
                                stage=stage,
                                algorithm=alg,
                                threshold_mode=mode,
                                n_eval=n,
                                n_pos=int(y.sum()),
                                pos_rate=safe_ratio(y.sum(), n),
                                tn=tn,
                                fp=fp,
                                fn=fn,
                                tp=tp,
                                accuracy=safe_ratio(tp + tn, n),
                                precision=safe_ratio(tp, tp + fp),
                                recall=safe_ratio(tp, tp + fn),
                                specificity=safe_ratio(tn, tn + fp),
                                f1=safe_ratio(2 * tp, 2 * tp + fp + fn),
                                **rank_metrics,
                            )
                        )
            if cache:
                for alg in GRIDS:
                    for newer, older in [("M2", "M1"), ("M3", "M2"), ("M3", "M1")]:
                        a, b = cache[(newer, alg)], cache[(older, alg)]
                        lo, hi = interval(a[1] - b[1])
                        lroc, hroc = interval(a[0] - b[0])
                        comparable.append(
                            dict(
                                check_group="paired_bootstrap",
                                variant=newer + "-" + older,
                                stage=newer,
                                algorithm=alg,
                                sample_scope=scope,
                                slice_name=sn,
                                protocol=protocol,
                                n_eval=n,
                                n_pos=int(y.sum()),
                                metric_1_name="delta_average_precision",
                                metric_1_val=a[2] - b[2],
                                metric_2_name="ci_low",
                                metric_2_val=lo,
                                metric_3_name="ci_high",
                                metric_3_val=hi,
                                delta_roc_auc=a[3] - b[3],
                                delta_roc_ci_low=lroc,
                                delta_roc_ci_high=hroc,
                                notes="Paired artist bootstrap of fixed OOF predictions, 1000 draws",
                            )
                        )
    return pd.DataFrame(results), comparable


def eda(data):
    d = data.d
    idx = data.gaps
    tr = data.common[data.fold[data.common] >= 2]
    imp = SimpleImputer(strategy="median").fit(d.iloc[tr][M3])
    x = StandardScaler().fit(imp.transform(d.iloc[tr][M3])).transform(imp.transform(d.iloc[idx][M3]))
    diagnostics = []
    for k in range(2, 7):
        model = KMeans(n_clusters=k, n_init=30, random_state=SEED).fit(x)
        diagnostics.append((k, model.inertia_, silhouette_score(x, model.labels_), model.labels_))
    k, _, sil, cl = max(diagnostics, key=lambda a: a[2])
    pca = PCA(n_components=2).fit(x)
    z = pca.transform(x)
    frame = d.iloc[idx][["festival_id", "artist_id", "canonical_ko", "objective_axis"] + M3].copy()
    frame["y_true"] = np.where(d.iloc[idx].audio_obs_complete_for_28d, data.y[idx], np.nan)
    frame["kmeans_k_best"] = k
    frame["cluster_id"] = cl
    frame["cluster_label"] = ["C" + str(i) for i in cl]
    frame["pca_1"] = z[:, 0]
    frame["pca_2"] = z[:, 1]
    frame["pca_var_ratio_1"], frame["pca_var_ratio_2"] = pca.explained_variance_ratio_
    long = frame[GAPS[0]].ge(1)
    for name, small in [
        ("matrix_quadrant", frame[M1[1]].le(2)),
        ("matrix_composite_quadrant", (frame[M1[1]] + d.iloc[idx].x1_prior_2026_fests_before_t0).le(1)),
    ]:
        frame[name] = np.select(
            [small & long, small & ~long, ~small & long],
            ["low_exp_long", "low_exp_short", "high_exp_long"],
            default="high_exp_short",
        )
    frame["silhouette_at_k"] = sil
    ds = [dict(k=k, wcss=w, silhouette=s) for k, w, s, _ in diagnostics]
    frame["elbow_wcss_summary"] = json.dumps(ds)
    return frame, ds


def reg_and_sensitivity(data, units):
    d = data.d
    res = []
    errors = []
    yreg = [
        ("delta_u", d.delta_u.to_numpy()),
        ("log_difference", (np.log1p(d.u_eff_max) - np.log1p(d.u_pre_28d)).to_numpy()),
    ]
    reg_parts = []
    for unit in units:
        tr, te, x = unit["tr"], unit["te"], unit["reg_x"]
        for target, y in yreg:
            for alg, m in [("LinearRegression", LinearRegression()), ("Ridge", Ridge(alpha=1))]:
                yp = m.fit(x[tr], y[tr]).predict(x[te])
                reg_parts.append(
                    pd.DataFrame(
                        dict(
                            scope=unit["scope"],
                            protocol=unit["protocol"],
                            row_id=te,
                            target=target,
                            algorithm=alg,
                            y=y[te],
                            yp=yp,
                            large=d.iloc[te][M1[0]].to_numpy() >= unit["q90"],
                        )
                    )
                )
    regs = pd.concat(reg_parts)
    new = regs[
        (regs.protocol == "CHRONO_2H_ALL")
        & ~d.iloc[regs.row_id.to_numpy()].artist_id.isin(d[d.half_year == "1H"].artist_id).to_numpy()
    ].copy()
    new["protocol"] = "CHRONO_2H_UNSEEN"
    regs = pd.concat([regs, new])
    for (scope, pr, tar, alg), z in regs.groupby(["scope", "protocol", "target", "algorithm"]):
        sq = (z.y - z.yp) ** 2
        res.append(
            dict(
                check_group="regression_baseline",
                variant=tar,
                stage="M3",
                algorithm=alg,
                n_eval=len(z),
                n_pos=np.nan,
                sample_scope=scope,
                protocol=pr,
                metric_1_name="MAE",
                metric_1_val=mean_absolute_error(z.y, z.yp),
                metric_2_name="RMSE",
                metric_2_val=np.sqrt(mean_squared_error(z.y, z.yp)),
                metric_3_name="R2",
                metric_3_val=r2_score(z.y, z.yp),
                big10_n=int(z.large.sum()),
                big10_mse_share_pct=100 * sq[z.large].sum() / sq.sum(),
                notes="Size from Train Q90 of pre-event log comments, ties included. Ridge alpha=1.",
            )
        )
    variants = [
        ("cutoff_sensitivity", f"u{u}_r{r}", label(d, u, r))
        for u, r in [(3, 1.4), (3, 1.5), (4, 1.5), (5, 1.5)]
    ]
    for name in ["u_ann_28d_prorated", "u_post_28d", "u_new_eff_max"]:
        variants.append(("window_separation", name, label(d, data.u, 1.5, name)))
    variants.extend(
        [
            ("baseline_pre56", "u_pre_56d_avg", label(d, data.u, 1.5, pre="u_pre_56d_avg")),
            ("x180_complete_only", "complete_x180", data.y),
        ]
    )
    for scope, idx in data.scopes.items():
        for family, name, y in variants:
            keep = (
                idx[d.audio_obs_complete_for_x180.to_numpy()[idx]]
                if family == "x180_complete_only"
                else idx
            )
            cols = M3 + ([FLAG] if scope == FULL else [])
            apreds = []
            for j in range(5):
                tr = keep[data.fold[keep] != j]
                te = keep[data.fold[keep] == j]
                imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(d.iloc[tr][cols])
                xt = imp.transform(d.iloc[tr][cols])
                scaler = StandardScaler().fit(xt)
                clf = stage_model("LogisticRegression", 1).fit(scaler.transform(xt), y[tr])
                apreds.append(
                    pd.DataFrame(
                        dict(
                            y=y[te],
                            p=clf.predict_proba(scaler.transform(imp.transform(d.iloc[te][cols])))[:, 1],
                        )
                    )
                )
            z = pd.concat(apreds)
            res.append(
                dict(
                    check_group=family,
                    variant=name,
                    stage="M3",
                    algorithm="LogisticRegression",
                    sample_scope=scope,
                    protocol="OOF_5FOLD",
                    n_eval=len(z),
                    n_pos=int(z.y.sum()),
                    metric_1_name="positive_rate",
                    metric_1_val=z.y.mean(),
                    metric_2_name="ROC_AUC",
                    metric_2_val=roc_auc_score(z.y, z.p),
                    metric_3_name="average_precision",
                    metric_3_val=average_precision_score(z.y, z.p),
                    notes="Refit for each target on same artist masks, fixed C=1.",
                )
            )
    for u, kind, group, n, positives in data.cut_audit:
        res.append(
            dict(
                check_group="cutoff_train_balance",
                variant=f"u{u}_r1.5",
                stage="label",
                algorithm="none",
                protocol="HOLDOUT_TRAIN",
                sample_scope=COMMON,
                slice_name=kind + "/" + group,
                n_eval=n,
                n_pos=positives,
                metric_1_name="positive_rate",
                metric_1_val=positives / n,
                notes="Selection on folds 2-4 only",
            )
        )
    # A prospective check: only mature first-half outcomes, disjoint artists, for each second-half t0.
    dates = pd.to_datetime(d.perf_date) + pd.Timedelta(days=27)
    for fest, part in d.iloc[data.common][d.iloc[data.common].half_year == "2H"].groupby("festival_id"):
        day = part.t0_date.iloc[0]
        ids = set(part.artist_id)
        tr = data.common[
            (
                d.iloc[data.common].half_year.eq("1H")
                & (dates.iloc[data.common] < pd.Timestamp(day))
                & ~d.iloc[data.common].artist_id.isin(ids)
            ).to_numpy()
        ]
        te = part.index.to_numpy()
        perf = np.nan
        au = np.nan
        if len(np.unique(data.y[tr])) == 2:
            imp = SimpleImputer(strategy="median").fit(d.iloc[tr][M3])
            xt = imp.transform(d.iloc[tr][M3])
            scaler = StandardScaler().fit(xt)
            clf = stage_model("LogisticRegression", 1).fit(scaler.transform(xt), data.y[tr])
            p = clf.predict_proba(scaler.transform(imp.transform(d.iloc[te][M3])))[:, 1]
            if len(np.unique(data.y[te])) == 2:
                perf = average_precision_score(data.y[te], p)
                au = roc_auc_score(data.y[te], p)
        res.append(
            dict(
                check_group="chronological_maturity",
                variant=fest,
                protocol="STRICT_T0",
                sample_scope=COMMON,
                stage="M3",
                algorithm="LogisticRegression",
                n_eval=len(te),
                n_pos=int(data.y[te].sum()),
                metric_1_name="mature_train_rows",
                metric_1_val=len(tr),
                metric_2_name="ROC_AUC",
                metric_2_val=au,
                metric_3_name="average_precision",
                metric_3_val=perf,
                notes="First-half label end < target t0; excludes all target festival artists. " + day,
            )
        )
    return res, regs


def cases(data, pred):
    z = pred[(pred.sample_scope == COMMON) & (pred.protocol == "OOF_5FOLD")].copy()
    z["decision"] = z.prob_logreg_m3 >= z.cut_logreg_m3_balanced
    z["case_type"] = np.select(
        [
            z.decision & z.y_true.eq(1) & z.in_slice_nonmega_subslot,
            z.decision & z.y_true.eq(1) & ~z.in_slice_nonmega_subslot,
            z.decision & z.y_true.eq(0),
            ~z.decision & z.y_true.eq(1),
        ],
        ["TP_INDIE_GEM", "TP_MEGA_HIT", "FP_HIGH_SCORE", "FN_MISSED_SURGE"],
        default="TN",
    )
    z = z[z.case_type.ne("TN")].sort_values(
        ["case_type", "prob_logreg_m3", "artist_id"], ascending=[True, False, True]
    )
    keep = []
    for kind, g in z.groupby("case_type"):
        if kind == "FN_MISSED_SURGE":
            g = g.sort_values("prob_logreg_m3")
        keep.append(g.drop_duplicates("artist_id").head(8))
    g = pd.concat(keep).copy()
    for c in ["u_pre_28d", "u_ann_28d_prorated", "u_post_28d"] + GAPS:
        g[c] = data.d.iloc[g.row_id][c].to_numpy()
    g["prob_m1"] = g.prob_logreg_m1
    g["prob_m3"] = g.prob_logreg_m3
    g["interpretation"] = g.case_type.map(
        {
            "TP_INDIE_GEM": "비주요 슬롯·소규모 후보에서 급증을 적중",
            "TP_MEGA_HIT": "비주요 슬롯·소규모 필터 밖에서 급증을 적중",
            "FP_HIGH_SCORE": "급증으로 분류했으나 관측 정답은 0",
            "FN_MISSED_SURGE": "관측 급증을 점수 임계값에서 놓침",
        }
    )
    return g[
        [
            "case_type",
            "festival_id",
            "artist_id",
            "canonical_ko",
            "objective_axis",
            "stage_tier",
            "u_pre_28d",
            "u_ann_28d_prorated",
            "u_post_28d",
            "delta_u",
            "ratio_u",
            "dominant_window",
            *GAPS,
            "prob_m1",
            "prob_m3",
            "cut_logreg_m3_balanced",
            "y_true",
            "interpretation",
        ]
    ]


def unit_rows(z):
    z = np.asarray(z, float)
    return np.divide(
        z,
        np.linalg.norm(z, axis=1, keepdims=True),
        out=np.zeros_like(z),
        where=np.linalg.norm(z, axis=1, keepdims=True) > 1e-12,
    )


def content_vectors(data, tr):
    cols = [
        c for c in M3 if c != "x1_stage_prime_tier"
    ]  # Unknown booking slots do not define a taste profile.
    x = np.column_stack((data.d[cols].to_numpy(), data.textfit(tr, latent=True)))
    imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(x[tr])
    raw = imp.transform(x)
    standard = StandardScaler().fit(raw[tr]).transform(raw)
    return raw, standard


def collaborative(data):
    d = data.d
    e = data.edges
    artists = sorted(e.artist_id.unique())
    index = {a: i for i, a in enumerate(artists)}
    degree = e.groupby("artist_id").size().reindex(artists).to_numpy()
    source_cold = {b["artist_id"] for b in data.source_summary["cold_start_artists"]}
    assert set(d.artist_id) - set(artists) == source_cold
    hist = []
    diag = []
    primary = None
    for weight in ["implicit_binary", "implicit_log1p"]:
        mat = (
            e.pivot(index="user_id", columns="artist_id", values=weight)
            .reindex(columns=artists)
            .fillna(0)
            .T
        )
        for k in [6, 12, 24]:
            svd = TruncatedSVD(n_components=k, random_state=SEED)
            vec = svd.fit_transform(csr_matrix(mat.to_numpy(float)))
            if k == 12 and weight == "implicit_log1p":
                primary = vec
            for method, X in [("Pearson", vec - vec.mean(axis=1, keepdims=True)), ("Cosine", vec)]:
                sim = cosine_similarity(X)
                np.fill_diagonal(sim, -np.inf)
                best = np.argsort(-sim, axis=1, kind="stable")[:, :5]
                freq = np.bincount(best.ravel(), minlength=len(artists))
                hubs = np.argsort(-degree, kind="stable")[:20]
                diag.append(
                    dict(
                        weight=weight,
                        method=method,
                        k=k,
                        variance=svd.explained_variance_ratio_.sum(),
                        popularity_rho=spearmanr(degree, freq).statistic,
                        top20_neighbor_share=freq[hubs].sum() / freq.sum(),
                        top20_edge_share=degree[hubs].sum() / degree.sum(),
                        unique_neighbors=int((freq > 0).sum()),
                        top_hub=artists[int(np.argmax(degree))],
                        top_hub_degree=int(degree.max()),
                    )
                )
                for i, a in enumerate(artists):
                    for rank, j in enumerate(best[i], 1):
                        hist.append(
                            dict(
                                record_type="neighbor",
                                anchor_artist_id=a,
                                method=f"SVD_{method}_{k}",
                                rank=rank,
                                neighbor_artist_id=artists[j],
                                similarity_or_dist=sim[i, j],
                                svd_n_components=k,
                                implicit_weight=weight,
                                neighbor_users=degree[j],
                            )
                        )
    return index, primary, hist, pd.DataFrame(diag)


def reference_neighbors(data, index, neighbors):
    d = data.d
    tr = data.common[data.fold[data.common] >= 2]
    raw, z = content_vectors(data, tr)
    catalog = (
        d.sort_values(["t0_date", "festival_id"], kind="stable")
        .drop_duplicates("artist_id")
        .sort_values("artist_id")
    )
    rows = catalog.index.to_numpy()
    ids = catalog.artist_id.to_numpy()
    distances = [
        ("Content_Cosine", -cosine_similarity(z[rows])),
        ("Content_Manhattan_Scaled", manhattan_distances(z[rows])),
        ("Content_Manhattan_Unscaled", manhattan_distances(raw[rows])),
    ]
    lists = {}
    for method, dist in distances:
        np.fill_diagonal(dist, np.inf)
        order = np.argsort(dist, axis=1, kind="stable")[:, :5]
        lists[method] = order
        for i, a in enumerate(ids):
            for rank, j in enumerate(order[i], 1):
                neighbors.append(
                    dict(
                        record_type="neighbor",
                        anchor_artist_id=a,
                        method=method,
                        rank=rank,
                        neighbor_artist_id=ids[j],
                        similarity_or_dist=(-1 if method == "Content_Cosine" else 1) * dist[i, j],
                        svd_n_components=np.nan,
                        implicit_weight="",
                    )
                )
    changed = [
        set(a) != set(b)
        for a, b in zip(lists["Content_Manhattan_Scaled"], lists["Content_Manhattan_Unscaled"])
    ]
    for n, i in enumerate(rows):
        neighbors.append(
            dict(
                record_type="catalog_vector",
                anchor_artist_id=ids[n],
                method="Content_Vector",
                rank=np.nan,
                feature_date=d.t0_date.iat[i],
                content_vector_json=json.dumps(z[i].round(8).tolist()),
                scaled_top5_members_changed=bool(changed[n]),
            )
        )
    nb = pd.DataFrame(neighbors)
    names = catalog.set_index("artist_id").canonical_ko
    sub = dict(zip(ids, slice_flags(d, rows, d.iloc[tr][M1[0]].quantile(0.75))[1]))
    nb["anchor_artist"] = nb.anchor_artist_id.map(names)
    nb["neighbor_ko"] = nb.neighbor_artist_id.map(names)
    nb["is_cold_start_in_svd"] = nb.neighbor_artist_id.map(
        lambda a: (a not in index) if pd.notna(a) else None
    )
    nb["in_indie_subslot"] = nb.neighbor_artist_id.map(sub)
    return nb, int(sum(changed)), len(changed)


def choose_profile(ref, fest, axis, artist, day, chrono):
    pool = ref[(ref.artist_id != artist) & (ref.t0_date <= day)]
    if chrono:
        pool = pool[pool.artist_ann_date < day]
    for name, z in [
        ("festival_train", pool[pool.festival_id == fest]),
        ("axis_train", pool[pool.objective_axis == axis]),
        ("global_train", pool),
    ]:
        if len(z):
            # One vote per source artist. Use its most recent eligible profile.
            return (
                name,
                z.sort_values(["t0_date", "festival_id"])
                .drop_duplicates("artist_id", keep="last")
                .index.to_numpy(),
            )
    return "empty", np.array([], dtype=int)


def evaluated_candidates(data, units, index, sv):
    d = data.d
    out = []
    sv = unit_rows(sv)
    names = d.artist_id.to_numpy()
    past = set(d[d.half_year == "1H"].artist_id)
    all_fests = d.drop_duplicates("festival_id").set_index("festival_id")
    master_lineup = {f: set(z.artist_id) for f, z in d.groupby("festival_id")}
    for u in units:
        scope = u["scope"]
        chrono = u["protocol"] == "CHRONO_2H_ALL"
        if not chrono and u["protocol"] != "OOF_5FOLD":
            continue
        catalog = scope == FULL
        tr, te = u["tr"], u["te"]
        ref = d.iloc[tr]
        base_content = content_vectors(data, tr) if not chrono else None
        train_artists = set(ref.artist_id)
        model, design, cuts = u["main"]
        cols = design[0]
        defaults = d[cols].copy()
        defaults[M1[3]] = 0
        imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(d.iloc[tr][cols])
        scaler = StandardScaler().fit(imp.transform(d.iloc[tr][cols]))
        virtual_prob = model.predict_proba(scaler.transform(imp.transform(defaults)))[:, 1]
        observed = model.predict_proba(design[1])[:, 1]
        for fest in (all_fests[all_fests.half_year.eq("2H")].index if chrono else all_fests.index):
            f = all_fests.loc[fest]
            day = f.t0_date
            axis = f.objective_axis
            representation_rows = (
                tr[(ref.t0_date <= day).to_numpy() & (ref.artist_ann_date < day).to_numpy()]
                if chrono
                else tr
            )
            raw, z = content_vectors(data, representation_rows) if chrono else base_content
            normalized = unit_rows(z)
            asof_heads = set(d.loc[(d.artist_ann_date < day) & d.x1_is_headliner.eq(1), "artist_id"])
            if catalog:
                available = d[d.t0_date <= day]
                if not chrono:
                    available = available[available.artist_id.map(data.catalog_fold) == int(u["tag"])]
                already = set(ref.loc[ref.festival_id == fest, "artist_id"])
                available = available[~available.artist_id.isin(already)]
                # Keep target-festival membership out of tie-breaking for input vectors.
                candidates = (
                    available.sort_values(["t0_date", "festival_id"])
                    .drop_duplicates("artist_id", keep="last")
                    .index
                )
            else:
                candidates = te[d.festival_id.to_numpy()[te] == fest]
            # Most candidates are absent from the training set; share the same centroid.
            profile_cache = {}
            for i in candidates:
                a = names[i]
                key = a if a in train_artists else ""
                if key not in profile_cache:
                    level, rr = choose_profile(ref, fest, axis, a, day, chrono)
                    centroid = z[rr].mean(axis=0) if len(rr) else np.zeros(z.shape[1])
                    center = unit_rows(centroid[None, :])[0]
                    svrows = [index[names[j]] for j in rr if names[j] in index]
                    svcenter = unit_rows(sv[svrows].mean(axis=0)[None, :])[0] if svrows else None
                    profile_cache[key] = (
                        level,
                        rr,
                        center,
                        svcenter,
                        centroid,
                        raw[rr].mean(axis=0) if len(rr) else np.zeros(z.shape[1]),
                    )
                level, rr, center, svcenter, centroid, rawcenter = profile_cache[key]
                content = float(np.clip((1 + normalized[i] @ center) / 2, 0, 1))
                cf = (
                    float(np.clip((1 + sv[index[a]] @ svcenter) / 2, 0, 1))
                    if a in index and svcenter is not None
                    else np.nan
                )
                hybrid = (content + cf) / 2 if np.isfinite(cf) else content
                p = virtual_prob[i] if catalog else observed[i]
                high = p >= cuts["balanced"]
                suitable = hybrid >= 0.5
                quad = QNAME[(0 if high else 2) + (0 if suitable else 1)]
                s = d.iloc[i]
                out.append(
                    dict(
                        evaluation_task="lineup_recovery" if catalog else "observed_surge",
                        eval_scope=(
                            "CHRONO_2H_ALL"
                            if chrono
                            else "OOF_COMMON_445" if not catalog else "OOF_CATALOG"
                        ),
                        fold_id=u["tag"],
                        festival_id=fest,
                        objective_axis=axis,
                        artist_id=a,
                        canonical_ko=s.canonical_ko,
                        row_id=i,
                        source_festival_id=s.festival_id,
                        feature_t0=s.t0_date,
                        target_t0=day,
                        y_true=np.nan if catalog else data.y[i],
                        heldout_lineup=int(a in master_lineup[fest]) if catalog else np.nan,
                        prob_m3_oof=p if not chrono else np.nan,
                        prob_m3_chrono=p if chrono else np.nan,
                        model3_score=p,
                        prob_threshold=cuts["balanced"],
                        content_suitability=content,
                        svd_suitability=cf,
                        track2_hybrid_suitability=hybrid,
                        is_svd_cold_start=a not in index,
                        fusion_priority_score=p * hybrid,
                        curator_quadrant=quad,
                        profile_source=level,
                        profile_n=len(rr),
                        seed_artist_in_profile=bool(a in names[rr]),
                        representation_fit_max_t0=d.t0_date.iloc[representation_rows].max(),
                        manhattan_scaled=np.abs(z[i] - centroid).sum(),
                        manhattan_unscaled=np.abs(raw[i] - rawcenter).sum(),
                        popularity=s[M1[0]],
                        in_indie_subslot=bool((catalog or s[M1[3]] == 0) and s[M1[0]] <= u["q75"]),
                        non_repeated_indie=bool(
                            s[M1[1]] <= 2
                            and (a not in asof_heads if catalog else s.x1_is_headliner == 0)
                        ),
                        seen_1h=a in past,
                    )
                )
    frame = pd.DataFrame(out)
    assert not frame.seed_artist_in_profile.any()
    assert not frame.duplicated(["evaluation_task", "eval_scope", "festival_id", "artist_id"]).any()
    assert (frame.feature_t0 <= frame.target_t0).all()
    time_eval = frame[frame.eval_scope == "CHRONO_2H_ALL"]
    assert (time_eval.representation_fit_max_t0 <= time_eval.target_t0).all()
    assert np.allclose(
        frame.loc[frame.is_svd_cold_start, "track2_hybrid_suitability"],
        frame.loc[frame.is_svd_cold_start, "content_suitability"],
    )
    return frame


STRATEGIES = {
    "Popularity_Baseline": "popularity",
    "RecSys_Content_Only": "content_suitability",
    "RecSys_SVD_Only": "svd_suitability",
    "RecSys_Hybrid_Track2": "track2_hybrid_suitability",
    "Classifier_Only_Track1": "model3_score",
    "Fusion_Track1_x_Track2": "fusion_priority_score",
}


def rank_eval(matrix):
    results = []
    scale = []
    for (task, initial), base in matrix.groupby(["evaluation_task", "eval_scope"]):
        plans = [(initial, base)]
        if initial == "CHRONO_2H_ALL":
            plans.append(("CHRONO_2H_UNSEEN", base[~base.seen_1h]))
        if initial == "OOF_COMMON_445":
            plans.append(("OOF_INDIE_SUBSLOT", base[base.in_indie_subslot]))
        truth = "y_true" if task == "observed_surge" else "heldout_lineup"
        for scope, z in plans:
            if task == "observed_surge":
                for q in QNAME:
                    g = z[z.curator_quadrant == q]
                    top = g.sort_values(
                        ["fusion_priority_score", "artist_id"], ascending=[False, True]
                    ).head(3)
                    results.append(
                        dict(
                            record_type="quadrant",
                            evaluation_task=task,
                            eval_scope=scope,
                            strategy="Fusion_Track1_x_Track2",
                            quadrant_name=q,
                            quadrant_n=len(g),
                            quadrant_positive_n=int(g.y_true.sum()),
                            quadrant_y1_rate=g.y_true.mean(),
                            representative_artists=" | ".join(top.canonical_ko),
                            representative_festivals=" | ".join(top.festival_id),
                        )
                    )
            for f, g in z.groupby("festival_id"):
                if len(g) >= 5:
                    before = g.nsmallest(5, "manhattan_unscaled").artist_id
                    after = g.nsmallest(5, "manhattan_scaled").artist_id
                    scale.append(
                        dict(
                            task=task,
                            scope=scope,
                            festival_id=f,
                            changed=set(before) != set(after),
                            overlap=len(set(before) & set(after)),
                        )
                    )
            for strategy, score in STRATEGIES.items():
                for k in [10, 20]:
                    grouped = []
                    for fest, g in z.groupby("festival_id"):
                        selected = (
                            g.dropna(subset=[score])
                            .sort_values([score, "artist_id"], ascending=[False, True])
                            .head(k)
                        )
                        hits = int(selected[truth].sum())
                        nr = int(selected.non_repeated_indie.sum())
                        row = dict(
                            record_type="festival",
                            evaluation_task=task,
                            eval_scope=scope,
                            strategy=strategy,
                            k=k,
                            festival_id=fest,
                            n_candidates=len(g),
                            n_eligible=g[score].notna().sum(),
                            n_relevant=int(g[truth].sum()),
                            n_returned=len(selected),
                            hits=hits,
                            precision_at_k=safe_ratio(hits, len(selected)),
                            recall_at_k=safe_ratio(hits, g[truth].sum()),
                            non_repeated_n=nr,
                            non_repeated_indie_share=safe_ratio(nr, len(selected)),
                            cold_start_count_in_topk=int(selected.is_svd_cold_start.sum()),
                        )
                        grouped.append(row)
                        results.append(row)
                    if not grouped:
                        continue
                    agg = pd.DataFrame(grouped)
                    total = (
                        agg[
                            [
                                "n_candidates",
                                "n_eligible",
                                "n_relevant",
                                "n_returned",
                                "hits",
                                "non_repeated_n",
                                "cold_start_count_in_topk",
                            ]
                        ]
                        .sum()
                        .to_dict()
                    )
                    results.append(
                        dict(
                            record_type="macro",
                            evaluation_task=task,
                            eval_scope=scope,
                            strategy=strategy,
                            k=k,
                            festival_id="ALL",
                            **total,
                            n_festivals=len(agg),
                            n_recall_festivals=int(agg.recall_at_k.notna().sum()),
                            precision_at_k=agg.precision_at_k.mean(),
                            recall_at_k=agg.recall_at_k.mean(),
                            non_repeated_indie_share=agg.non_repeated_indie_share.mean(),
                            micro_precision=safe_ratio(total["hits"], total["n_returned"]),
                            micro_recall=safe_ratio(total["hits"], total["n_relevant"]),
                        )
                    )
    return pd.DataFrame(results), pd.DataFrame(scale)


def recsys(data, units):
    index, sv, nb, diag = collaborative(data)
    neighbors, changed, n = reference_neighbors(data, index, nb)
    matrix = evaluated_candidates(data, units, index, sv)
    rank, scale = rank_eval(matrix)
    return neighbors, diag, matrix, rank, scale, changed, n


def taste_profile_neighbors(data, neighbors):
    # Explicit 11 festival and 3 axis profiles, built only with the fixed holdout Train.
    d = data.d
    tr = data.common[data.fold[data.common] >= 2]
    ref = d.iloc[tr]
    raw, z = content_vectors(data, tr)
    params = []
    for gkey in ["festival_id", "objective_axis"]:
        for group, src in ref.groupby(gkey):
            date = src.t0_date.max()
            src = src.sort_values(["t0_date", "festival_id"]).drop_duplicates("artist_id", keep="last")
            pool = d[
                (d.artist_id.map(data.catalog_fold) == 0)
                & (d.t0_date <= date)
                & ~d.artist_id.isin(src.artist_id)
            ]
            pool = (
                pool.sort_values(["t0_date", "festival_id"])
                .drop_duplicates("artist_id", keep="last")
                .sort_values("artist_id")
            )
            ids = pool.index.to_numpy()
            rr = src.index.to_numpy()
            standard_center = z[rr].mean(axis=0)
            raw_center = raw[rr].mean(axis=0)
            params.append(
                dict(
                    record_type="taste_profile",
                    method="Content_Profile",
                    anchor_artist=group,
                    profile_kind=gkey,
                    profile_n=len(rr),
                    feature_date=date,
                    content_vector_json=json.dumps(standard_center.round(8).tolist()),
                )
            )
            tests = [
                ("Content_Cosine", cosine_similarity(z[ids], [standard_center])[:, 0], -1),
                ("Content_Manhattan_Scaled", np.abs(z[ids] - standard_center).sum(axis=1), 1),
                ("Content_Manhattan_Unscaled", np.abs(raw[ids] - raw_center).sum(axis=1), 1),
            ]
            for method, score, sign in tests:
                for rank, k in enumerate(np.argsort(score * sign, kind="stable")[:5], 1):
                    a = pool.iloc[k]
                    params.append(
                        dict(
                            record_type="taste_profile_neighbor",
                            anchor_artist=group,
                            profile_kind=gkey,
                            method=method,
                            rank=rank,
                            neighbor_artist_id=a.artist_id,
                            neighbor_ko=a.canonical_ko,
                            similarity_or_dist=score[k],
                            profile_n=len(rr),
                            feature_date=date,
                            is_cold_start_in_svd=a.artist_id not in set(data.edges.artist_id),
                            in_indie_subslot=bool(
                                a[M1[3]] == 0 and a[M1[0]] <= ref[M1[0]].quantile(0.75)
                            ),
                        )
                    )
    return pd.concat([neighbors, pd.DataFrame(params)], ignore_index=True)


FIGS = [
    "fig01_target_and_window_eda",
    "fig02_kmeans_elbow_pca_2x2",
    "fig03_tfidf_train_lexicon",
    "fig04_decision_tree_depth_and_roc",
    "fig05_model1_2_3_comparison_slices",
    "fig06_confusion_matrices_and_topk",
    "fig07_feature_importance_coefs",
    "fig08_regression_residuals_vs_classification",
    "fig09_recsys_svd_vs_content_and_coldstart",
    "fig10_fusion_2x2_curator_matrix_and_topk",
]
FILES = [
    "01_metrics_all_models_and_slices",
    "02_predictions_row_level",
    "03_feature_effects_and_vif",
    "04_tfidf_train_lexicon_audit",
    "05_kmeans_pca_typology",
    "06_sensitivity_and_regression",
    "07_top_curating_cases",
    "08_recsys_svd_and_content_neighbors",
    "09_fusion_2x2_and_ranking_eval",
    "10_fusion_curator_matrix_rows",
]
LABELS = ["Prior activity", "Audio", "Live gap", "TF-IDF gap", "Extended"]
COLORS = ["#27476D", "#008877", "#D16C32", "#896096", "#687887"]


def pick_font():
    from matplotlib.ft2font import FT2Font

    for name in ["Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "AppleGothic"]:
        try:
            path = font_manager.findfont(name, fallback_to_default=False)
            if all(ord(s) in FT2Font(path).get_charmap() for s in "공연축제이름라이브"):
                return name, path
        except (ValueError, OSError, RuntimeError):
            pass
    return "DejaVu Sans", font_manager.findfont("DejaVu Sans")


def charts(data, out, parts, recs):
    pred, eff, lex, curves, metrics, paired, typ, kdiag, sens, regs, cases_df = parts
    nb, cfdiag, matrix, rank, scale, chg, total = recs
    d = data.d
    font, fontpath = pick_font()
    from matplotlib.ft2font import FT2Font

    cmap = FT2Font(fontpath).get_charmap()
    plt.rcParams.update(
        {
            "font.family": font,
            "axes.unicode_minus": False,
            "figure.dpi": 120,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlelocation": "left",
            "font.size": 10,
            "figure.facecolor": "white",
            "axes.axisbelow": True,
            "savefig.facecolor": "white",
        }
    )
    figs = out / "figures"
    figs.mkdir(exist_ok=True)

    def panels(title, cols=2, width=11, height=4.6):
        f, ax = plt.subplots(1, cols, figsize=(width, height), layout="constrained")
        f.suptitle(title, fontsize=16, fontweight="bold", color="#203951")
        return f, ax

    def save(f, i):
        f.savefig(figs / (FIGS[i - 1] + ".png"), dpi=145)
        plt.close(f)

    def bars(ax, labels, values, fmt=".2f", color=None):
        bars = ax.bar(labels, values, color=color or COLORS[0], width=0.65)
        ax.bar_label(bars, labels=[format(v, fmt) for v in values], padding=3, fontsize=9)
        ax.margins(y=0.18)

    co = d.iloc[data.full]
    f, ax = panels("Observed reaction windows and training cutoffs")
    names = ["ann", "post", "tie"]
    bars(
        ax[0],
        ["Announcement", "Performance", "Tie"],
        [int((co.dominant_window == n).sum()) for n in names],
        "d",
    )
    ax[0].set(title=f"Larger window among {len(co)} complete appearances", ylabel="Appearances")
    cuts = [q for q in data.cut_audit if q[1] == "all"]
    bars(ax[1], [str(v[0]) + " authors" for v in cuts], [k[4] / k[3] for k in cuts], ".3f", COLORS[1])
    ax[1].set(
        title=f"Training positive rate at a fixed ratio of 1.5 (n={cuts[0][3]})",
        ylabel="Fraction meeting both conditions",
    )
    save(f, 1)
    f, ax = panels("Pre-event artist appearances in feature space", 3, 14, 4.8)
    ks = [v["k"] for v in kdiag]
    ws = [v["wcss"] for v in kdiag]
    si = [v["silhouette"] for v in kdiag]
    ax[0].plot(ks, ws, "o-", color=COLORS[0])
    ax[0].set(
        title="Within-cluster sum of squares", xlabel="Number of clusters", ylabel="WCSS", xticks=ks
    )
    axr = ax[0].twinx()
    axr.plot(ks, si, "s--", color=COLORS[2])
    axr.set_ylabel("Silhouette", color=COLORS[2])
    for c, g in typ.groupby("cluster_id"):
        ax[1].scatter(g.pca_1, g.pca_2, s=17, alpha=0.65, label=f"C{c} (n={len(g)})")
    ax[1].set(
        title=f"PCA projection (n={len(typ)})",
        xlabel=f"PC1 ({typ.pca_var_ratio_1.iloc[0]:.1%})",
        ylabel=f"PC2 ({typ.pca_var_ratio_2.iloc[0]:.1%})",
    )
    ax[1].legend()
    grid = typ.groupby("matrix_quadrant").y_true.agg(["mean", "count", "sum"])
    keys = [a + "_" + b for b in ["long", "short"] for a in ["low_exp", "high_exp"]]
    vals = grid.reindex(keys)["mean"].to_numpy().reshape(2, 2)
    ax[2].imshow(vals, vmin=0, vmax=max(0.40, np.nanmax(vals)), cmap="Blues")
    for j, key in enumerate(keys):
        if key in grid.index:
            g = grid.loc[key]
            ax[2].text(
                j % 2,
                j // 2,
                f"{int(g['sum'])}/{int(g['count'])}\n{g['mean']:.0%}",
                ha="center",
                va="center",
            )
        else:
            ax[2].text(j % 2, j // 2, "0 eligible", ha="center", va="center", color="#526171")
    ax[2].set(
        xticks=[0, 1],
        xticklabels=["0-2 hits", "3+ hits"],
        yticks=[0, 1],
        yticklabels=["Ratio >= 1", "Ratio < 1"],
        title="Observed positives / eligible rows",
    )
    save(f, 2)
    f, ax = panels("Train-only vocabulary contrasts", width=12, height=5)
    subset = lex[
        (lex.sample_scope == COMMON) & (lex.protocol == "HOLDOUT_TEST") & (lex.direction == "A")
    ]
    for axis, (audit, title) in zip(
        ax,
        [
            ("live_vs_audio", "Live versus official audio"),
            ("y1_vs_y0_live", "Live text, surge versus other"),
        ],
    ):
        g = subset[subset.audit_type == audit].sort_values("rank").head(8).iloc[::-1]
        labels = [
            s if font != "DejaVu Sans" and all(ord(c) in cmap for c in s) or s.isascii() else f"Term {n}"
            for s, n in zip(g.term, g["rank"])
        ]
        axis.barh(
            np.arange(len(g)), g.diff_or_log_odds, color=COLORS[0 if audit == "live_vs_audio" else 1]
        )
        axis.set(
            yticks=np.arange(len(g)),
            yticklabels=labels,
            title=title,
            xlabel="Difference in mean TF-IDF weight",
        )
    save(f, 3)
    z = pred[(pred.sample_scope == COMMON) & (pred.protocol == "OOF_5FOLD")]
    f, ax = panels("Tree depth selection and held-out discrimination")
    g = (
        curves[(curves.sample_scope == COMMON) & (curves.protocol == "OOF_5FOLD")]
        .groupby("param")
        .inner_ap.agg(["mean", "min", "max"])
    )
    ax[0].plot(g.index, g["mean"], "o-", color=COLORS[0])
    ax[0].fill_between(g.index, g["min"], g["max"], alpha=0.17)
    ax[0].set(
        title="Inner validation, Model 3 tree",
        xlabel="Maximum depth",
        ylabel="Average precision (fold mean and range)",
        xticks=g.index,
    )
    for (alg, abbr), color in zip(SHORT.items(), COLORS):
        p = z["prob_" + abbr + "_m3"]
        a, b, _ = roc_curve(z.y_true, p)
        ax[1].plot(a, b, label=f"{alg} ({roc_auc_score(z.y_true,p):.2f})", color=color)
    ax[1].plot([0, 1], [0, 1], "--", color="grey")
    ax[1].legend(fontsize=8)
    ax[1].set(
        title="Model 3, pooled out-of-fold scores",
        xlabel="False positive rate",
        ylabel="True positive rate",
    )
    save(f, 4)
    f, ax = panels("Do additional predictors improve ranking?", width=12)
    met = metrics[
        (metrics.sample_scope == COMMON)
        & (metrics.protocol == "OOF_5FOLD")
        & (metrics.threshold_mode == "balanced")
    ]
    ga = (
        met[met.slice_name == "ALL_" + COMMON]
        .pivot(index="algorithm", columns="stage", values="pr_auc")
        .loc[list(GRIDS)]
    )
    ga[["M1", "M2", "M3"]].plot.bar(ax=ax[0], color=COLORS[:3], rot=12)
    ax[0].set(title="All complete common appearances", ylabel="Average precision", xlabel="")
    ss = ["ALL_" + COMMON, "SLICE_PROPOSAL_NONPRIME", "SLICE_NONMEGA_SUBSLOT", "SLICE_PURE_INDIE_GEM"]
    gb = (
        met[(met.algorithm == "LogisticRegression") & (met.slice_name.isin(ss))]
        .pivot(index="slice_name", columns="stage", values="pr_auc")
        .loc[ss]
    )
    gb.index = ["All", "Nonprime", "Subslot", "Pure indie"]
    gb[["M1", "M2", "M3"]].plot.bar(ax=ax[1], color=COLORS[:3], rot=12)
    ax[1].set(title="Logistic regression by candidate definition", ylabel="Average precision", xlabel="")
    save(f, 5)
    f, ax = panels("Model 3 decisions and top-ranked appearances", 3, 14)
    main = met[
        (met.stage == "M3")
        & (met.algorithm == "LogisticRegression")
        & (met.slice_name == "ALL_" + COMMON)
    ].iloc[0]
    mm = np.array([[main.tn, main.fp], [main.fn, main.tp]], int)
    ax[0].imshow(mm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax[0].text(
                j,
                i,
                str(mm[i, j]),
                ha="center",
                va="center",
                color="white" if mm[i, j] > mm.max() * 0.63 else "#142133",
                fontsize=14,
            )
    ax[0].set(
        title="Balanced validation cutoff",
        xticks=[0, 1],
        yticks=[0, 1],
        xlabel="Predicted label",
        ylabel="Observed label",
    )
    g = (
        metrics[
            (metrics.sample_scope == COMMON)
            & (metrics.protocol == "OOF_5FOLD")
            & (metrics.slice_name == "ALL_" + COMMON)
            & (metrics.algorithm == "LogisticRegression")
            & (metrics.stage == "M3")
        ]
        .set_index("threshold_mode")
        .loc[MODES]
    )
    g.index = ["0.5", "Balanced", "Recall", "Precision"]
    g[["recall", "specificity"]].plot.bar(ax=ax[1], rot=15, color=COLORS[:2])
    ax[1].set(title="Operating tradeoff", xlabel="", ylabel="Rate", ylim=(0, 1.08))
    t = (
        met[(met.slice_name == "ALL_" + COMMON) & (met.algorithm == "LogisticRegression")]
        .set_index("stage")
        .loc[["M1", "M2", "M3"]]
    )
    t[["prec_at_10", "prec_at_20", "mean_prec_at_3_fest"]].rename(
        columns={"prec_at_10": "P@10", "prec_at_20": "P@20", "mean_prec_at_3_fest": "Fest. P@3"}
    ).plot.bar(ax=ax[2], rot=0, color=COLORS[:3])
    ax[2].set(title="Global and festival rankings", ylabel="Precision", xlabel="")
    save(f, 6)
    f, ax = panels("Feature effects in the fixed holdout experiment", width=12)
    v = eff[(eff.sample_scope == COMMON) & (eff.protocol == "HOLDOUT_TEST") & (eff.stage == "M3")]
    short = [
        "Pre comments (log)",
        "Domestic hits",
        "Overseas hits",
        "Prime slot",
        "Audio velocity",
        "Audio length",
        "Live/audio length",
        "Immersion gap",
    ]
    for axis, alg, field, title in [
        (ax[0], "LogisticRegression", "coef_std", "Logistic regression, standardized coefficients"),
        (ax[1], "RandomForest", "perm_importance_mean", "Random forest, held-out permutation"),
    ]:
        g = v[v.algorithm == alg].set_index("feature").loc[M3]
        axis.barh(short, g[field], color=[COLORS[1] if a >= 0 else COLORS[2] for a in g[field]])
        axis.axvline(0, color="grey", lw=0.8)
        axis.set(
            title=title,
            xlabel=(
                "Log odds per training SD"
                if alg == "LogisticRegression"
                else "Decrease in test average precision"
            ),
        )
    save(f, 7)
    f, ax = panels("Regression residuals and classification scores", width=12)
    g = regs[
        (regs.scope == COMMON)
        & (regs.protocol == "OOF_5FOLD")
        & (regs.algorithm == "Ridge")
        & (regs.target == "delta_u")
    ]
    xx = d.iloc[g.row_id][M1[0]].to_numpy()
    ax[0].scatter(xx, g.y - g.yp, c=np.where(g.large, COLORS[2], COLORS[0]), s=15, alpha=0.65)
    ax[0].axhline(0, color="grey")
    ax[0].set(
        title="Ridge residuals (bright points exceed train Q90)",
        xlabel="Pre-event comments, log(1 + count)",
        ylabel="Observed - predicted authors",
    )
    for target, color in [(0, COLORS[0]), (1, COLORS[2])]:
        ax[1].hist(
            z.loc[z.y_true == target, "prob_logreg_m3"],
            bins=np.linspace(0, max(z.prob_logreg_m3) * 1.01, 17),
            alpha=0.6,
            label=f"Observed {target}",
            color=color,
        )
    ax[1].set(
        title="Model 3 score by recorded response",
        xlabel="Out-of-fold model score",
        ylabel="Appearances",
    )
    ax[1].legend()
    save(f, 8)
    f, ax = panels("Collaborative coverage and sensitivity", 3, 14)
    for wt, g in cfdiag[cfdiag.method == "Cosine"].groupby("weight"):
        ax[0].plot(g.k, g.variance, "o-", label=wt)
    ax[0].set(title="Explained variance", xlabel="SVD components", ylabel="Fraction", xticks=[6, 12, 24])
    ax[0].legend(fontsize=8)
    linked = data.edges.artist_id.nunique()
    bars(ax[1], ["Linked", "Cold start"], [linked, d.artist_id.nunique() - linked], "d", COLORS[1])
    ax[1].set(title="Artist coverage", ylabel="Unique artists")
    h = cfdiag[
        (cfdiag.weight == "implicit_log1p") & (cfdiag.k == 12) & (cfdiag.method == "Cosine")
    ].iloc[0]
    bars(
        ax[2],
        ["Interactions", "Neighbor slots"],
        [h.top20_edge_share, h.top20_neighbor_share],
        ".1%",
        COLORS[2],
    )
    ax[2].set(
        title="Share held by the 20 most connected artists",
        ylabel="Fraction of all records in each measure",
    )
    save(f, 9)
    f, ax = panels("Festival fit, reaction score and curation outcomes", width=13)
    g = matrix[(matrix.evaluation_task == "observed_surge") & (matrix.eval_scope == "OOF_COMMON_445")]
    for obs, color in [(0, "#90A5BC"), (1, "#B44623")]:
        zz = g[g.y_true == obs]
        ax[0].scatter(
            zz.track2_hybrid_suitability,
            zz.model3_score,
            s=15,
            alpha=0.65,
            c=color,
            label=f"Observed {obs}",
        )
    ax[0].axvline(0.5, color="grey", linestyle="--")
    ax[0].axhspan(
        g.prob_threshold.min(),
        g.prob_threshold.max(),
        color=COLORS[1],
        alpha=0.13,
        label="Fold cutoff range",
    )
    ax[0].set(
        title="Each dot is one held-out appearance",
        xlabel="Hybrid festival suitability",
        ylabel="Model 3 score",
    )
    ax[0].legend(fontsize=8)
    r = (
        rank[
            (rank.record_type == "macro")
            & (rank.k == 20)
            & (rank.evaluation_task == "observed_surge")
            & (rank.eval_scope == "OOF_COMMON_445")
        ]
        .set_index("strategy")
        .loc[list(STRATEGIES)]
    )
    ax[1].barh(
        ["Popularity", "Content", "SVD", "Hybrid", "Classifier", "Fusion"],
        r.precision_at_k,
        color=COLORS[0],
    )
    ax[1].set(
        title="Top 20 per festival, 11-festival average",
        xlabel="Precision among returned appearances",
        xlim=(0, max(r.precision_at_k) * 1.25),
    )
    save(f, 10)
    return font


def paired_festival_ci(rank):
    for (task, scope, k), g in rank[rank.record_type == "festival"].groupby(
        ["evaluation_task", "eval_scope", "k"]
    ):
        pivot = g.pivot(index="festival_id", columns="strategy", values="precision_at_k")
        diff = (pivot["Fusion_Track1_x_Track2"] - pivot["Popularity_Baseline"]).dropna().to_numpy()
        if not len(diff):
            continue
        rng = np.random.default_rng(SEED)
        ci = interval(rng.choice(diff, (1000, len(diff)), replace=True).mean(axis=1))
        ix = (
            (rank.record_type == "macro")
            & (rank.evaluation_task == task)
            & (rank.eval_scope == scope)
            & (rank.k == k)
            & (rank.strategy == "Fusion_Track1_x_Track2")
        )
        rank.loc[ix, ["delta_vs_popularity", "delta_vs_pop_ci_low", "delta_vs_pop_ci_high"]] = [
            diff.mean(),
            *ci,
        ]
    return rank


def ktable(headers, rows):
    def cell(x):
        if pd.isna(x):
            return "—"
        return str(x).replace("|", "／").replace("\n", " ")

    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    return "\n".join(lines + ["| " + " | ".join(cell(x) for x in row) + " |" for row in rows])


def ff(x, digits=3):
    return "—" if pd.isna(x) else f"{x:.{digits}f}"


def pc(x):
    return "—" if pd.isna(x) else f"{x:.1%}"


def json_default(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(str(type(x)))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(data, parts, recs, font):
    pred, eff, lex, curves, metrics, paired, typ, kdiag, sens, regs, cases_df = parts
    nb, cfdiag, matrix, rank, scale, chg, total = recs
    d = data.d
    n = len(data.common)
    pos = int(data.y[data.common].sum())
    alln = "ALL_" + COMMON
    pairs = pd.DataFrame(paired)
    pm = metrics[
        (metrics.sample_scope == COMMON)
        & (metrics.protocol == "OOF_5FOLD")
        & (metrics.threshold_mode == "balanced")
    ]
    lr = pm[(pm.algorithm == "LogisticRegression") & (pm.slice_name == alln)].set_index("stage")
    mr = rank[(rank.record_type == "macro") & (rank.k == 20)]

    def rwhich(task, scope, strategy):
        return mr[
            (mr.evaluation_task == task) & (mr.eval_scope == scope) & (mr.strategy == strategy)
        ].iloc[0]

    popular = rwhich("observed_surge", "OOF_COMMON_445", "Popularity_Baseline")
    fusion = rwhich("observed_surge", "OOF_COMMON_445", "Fusion_Track1_x_Track2")
    recover = rwhich("lineup_recovery", "OOF_CATALOG", "Fusion_Track1_x_Track2")
    pop_rec = rwhich("lineup_recovery", "OOF_CATALOG", "Popularity_Baseline")
    h = {}
    for key, s, v in [
        ("H1_m2_over_m1", alln, "M2-M1"),
        ("H2_m3_over_m2", alln, "M3-M2"),
        ("H3_indie_slice_gain", "SLICE_PROPOSAL_NONPRIME", "M3-M1"),
    ]:
        q = pairs[
            (pairs.sample_scope == COMMON)
            & (pairs.slice_name == s)
            & (pairs.algorithm == "LogisticRegression")
            & (pairs.variant == v)
        ].iloc[0]
        decision = (
            "SUPPORTED" if q.metric_2_val > 0 else "PARTIAL" if q.metric_1_val > 0 else "NOT_SUPPORTED"
        )
        h[key] = dict(
            verdict=decision,
            reason=f"로지스틱 회귀 {v} 평균정밀도 차이 {q.metric_1_val:+.3f}, 아티스트 재표집 95% 구간 [{q.metric_2_val:+.3f}, {q.metric_3_val:+.3f}], 급증 {int(q.n_pos)}/{int(q.n_eval)}건.",
        )
    primary_gain = fusion.precision_at_k > popular.precision_at_k and fusion.delta_vs_pop_ci_low > 0
    side_gain = (
        fusion.non_repeated_indie_share > popular.non_repeated_indie_share
        or recover.precision_at_k > pop_rec.precision_at_k
    )
    h["H4_fusion_curating_gain"] = dict(
        verdict="SUPPORTED" if primary_gain else "PARTIAL" if side_gain else "NOT_SUPPORTED",
        reason=f"급증의 축제 평균 P@20은 인기순 {pc(popular.precision_at_k)}, 융합 {pc(fusion.precision_at_k)}였다. 비반복 후보 비율은 {pc(popular.non_repeated_indie_share)}에서 {pc(fusion.non_repeated_indie_share)}로 달라졌다.",
    )

    def best(sn):
        rr = pm[pm.slice_name == sn].sort_values(["pr_auc", "roc_auc"], ascending=False).iloc[0]
        return dict(
            stage=rr.stage,
            algorithm=rr.algorithm,
            pr_auc=rr.pr_auc,
            n_eval=int(rr.n_eval),
            criterion="descriptive OOF AP",
        )

    cf = cfdiag[
        (cfdiag.weight == "implicit_log1p") & (cfdiag.k == 12) & (cfdiag.method == "Cosine")
    ].iloc[0]
    cat = d.artist_id.nunique()
    nlinked = data.edges.artist_id.nunique()
    recsum = dict(
        svd_linked_artists=nlinked,
        cold_start_artists=cat - nlinked,
        eligible_artists=cat,
        users=data.edges.user_id.nunique(),
        edges=len(data.edges),
        matrix_sparsity=1 - len(data.edges) / (nlinked * data.edges.user_id.nunique()),
        svd_explained_var_12=cf.variance,
        scaling_changed_top5_rate=chg / total,
        scaling_changed_top5_n=chg,
        scaling_top5_n_anchors=total,
        fusion_vs_popularity_prec20=float(fusion.precision_at_k - popular.precision_at_k),
        fusion_prec20=fusion.precision_at_k,
        popularity_prec20=popular.precision_at_k,
        fusion_non_repeated_share=fusion.non_repeated_indie_share,
        scope="OOF_COMMON_445, observed_surge, festival macro",
        svd_weight="implicit_log1p",
        svd_components=12,
        neighbor_degree_spearman=cf.popularity_rho,
    )
    finding = [
        f"28일 관측 {len(data.full)}/{len(d)}건, 격차 보유 {len(data.gaps)}/{len(d)}건, 교집합 {n}건.",
        f"공통 표본 급증 {pos}/{n}건. 음원과 라이브 지표를 더한 주 분석의 평균정밀도는 {lr.loc['M3','pr_auc']:.3f}.",
        h["H3_indie_slice_gain"]["reason"],
        f"연결된 {nlinked}팀에 협업 점수를 계산하고 미연결 {cat-nlinked}팀은 콘텐츠로 평가했다.",
        h["H4_fusion_curating_gain"]["reason"],
        f"출연 명단 복원에서 인기순 {int(pop_rec.hits)}/{int(pop_rec.n_returned)}건, 융합 {int(recover.hits)}/{int(recover.n_returned)}건 적중.",
    ]
    limits = [
        "출연한 아티스트에게만 해당 축제 이후의 급증 정답이 있다. 미출연 조합의 반응은 미관측이다.",
        "335팀은 2026년 11개 축제에 적어도 한 번 출연한 카탈로그다. 한 번도 출연하지 않은 밴드로의 일반화는 미검증이다.",
        "공연일 기준 반기 분할에서는 상반기 정답이 일부 하반기 예측일보다 늦게 확정된다. 시점 보정 실험을 별도로 기록했다.",
        "그룹 OOF의 같은 축제 취향은 가린 출연진을 찾는 회고 실험이다. 전체 라인업 발표 전에는 이 프로필을 그대로 쓸 수 없다.",
        "무대 조건은 사전 계약으로 가정했다. ZIP에는 개별 댓글 시각과 좋아요 누적 이력이 없어 원시 시점까지 독립 검증하기 어렵다.",
        "실제 관객, 티켓 판매, 섭외 비용, 인과 효과는 미측정이다. 반환된 적중률은 관측한 공식 영상에 해당한다.",
        "검증 임계값과 확률 출력은 폴드마다 달라진다. 확률 보정과 미래 축제에 대한 외부 검증은 별도 과제다.",
    ]
    counts = {}
    for scope, idx in data.scopes.items():
        f = data.fold[idx]
        counts[scope] = dict(train=int(sum(f >= 2)), val=int(sum(f == 1)), test=int(sum(f == 0)))
    return dict(
        generated_at=datetime.now(timezone(timedelta(hours=9))).isoformat(timespec="seconds"),
        primary_cutoff=dict(u0=data.u, r0=1.5),
        sample_counts=dict(
            total_521=len(d),
            complete_505=len(data.full),
            common_445=n,
            raw_gap_rows=len(data.gaps),
            actual_common_n=n,
            distinct_artists=cat,
            multi_festival_artists=int((d.artist_id.value_counts() > 1).sum()),
            holdout_train_val_test=counts,
        ),
        best_model_overall=best(alln),
        best_model_indie_slice=best("SLICE_NONMEGA_SUBSLOT"),
        hypothesis_verdicts=h,
        key_findings=finding,
        limitations=limits,
        font_used_in_figures=font,
        recsys_summary=recsum,
        seed=SEED,
        bootstrap_draws=1000,
        primary_classifier="LogisticRegression",
        primary_metric="average precision",
        versions={
            n: v
            for n, v in [
                ("python", sys.version.split()[0]),
                ("numpy", np.__version__),
                ("pandas", pd.__version__),
                ("scipy", scipy.__version__),
                ("scikit-learn", sklearn.__version__),
                ("matplotlib", matplotlib.__version__),
            ]
        },
    )


def make_report(data, parts, recs, manifest):
    pred, eff, lex, curves, metrics, paired, typ, kdiag, sens, regs, cs = parts
    nb, cfdiag, matrix, rank, scale, chg, nanchor = recs
    d = data.d
    full = d.iloc[data.full]
    comm = d.iloc[data.common]
    se = pd.DataFrame(sens)
    alln = "ALL_" + COMMON
    h = manifest["hypothesis_verdicts"]
    rs = manifest["recsys_summary"]
    main = metrics[
        (metrics.protocol == "OOF_5FOLD")
        & (metrics.sample_scope == COMMON)
        & (metrics.threshold_mode == "balanced")
    ]
    log = main[main.algorithm == "LogisticRegression"]
    m3 = log[(log.stage == "M3") & (log.slice_name == alln)].iloc[0]
    op = metrics[
        (metrics.sample_scope == COMMON)
        & (metrics.slice_name == alln)
        & (metrics.stage == "M3")
        & (metrics.algorithm == "LogisticRegression")
    ]
    report = []

    def add(s):
        report.append(s)

    def fig(i, title):
        add(f"![{title}](figures/{FIGS[i-1]}.png)")

    add(
        "# 축제 라인업 후보의 공식 영상 댓글 급증과 축제 적합도\n\n소속 대학 경영정보학과 머신러닝 개인 프로젝트 · 2026년 12월 7일 · Phase 5 실증 결과"
    )
    add(
        f"**라이브 댓글 격차의 추가 예측 가치는 확인되지 않았다.** 공통 {len(comm)}건 중 급증은 {int(m3.n_pos)}건이었다. 로지스틱 회귀에 라이브 격차를 추가한 모델의 평균정밀도는 {m3.pr_auc:.3f}였다. 결합 추천은 후보 구성을 바꾸었으나 급증 적중률을 개선하지 못했다."
    )
    add(
        ktable(
            ["질문", "판정", "같은 평가 자료에서 확인한 결과"],
            [
                (
                    k.split("_")[0],
                    {"NOT_SUPPORTED": "지지되지 않음", "PARTIAL": "부분 지지", "SUPPORTED": "지지"}[
                        v["verdict"]
                    ],
                    v["reason"],
                )
                for k, v in h.items()
            ],
        )
    )
    add("## 1. 무엇을 예측했는가")
    add(
        "분석 단위는 한 아티스트의 한 축제 출연 건이다. 입력 X는 첫 라인업 발표 28일 전인 예측일 t0 직전까지의 활동·영상 댓글 지표와 사전 계약 무대 조건이다. 정답 y는 해당 출연 건의 공식 음원·뮤직비디오 묶음에서 관측한 고유 댓글 작성자 수로 정했다. 하나의 계정은 같은 창 안에서 한 번 센다."
    )
    add(
        f"평시 작성자 수는 t0부터 첫 발표 전날까지 28일 동안 센다. 비교값은 해당 아티스트 발표 직후의 28일 환산값과 공연 직후 28일 값 중 큰 값이다. **y=1**은 비교값이 평시보다 {data.u}명 이상 증가하고, 양쪽에 1을 더한 비율이 1.5배 이상인 출연 건이다. **y=0**은 완전 관측된 건 중 두 조건을 함께 충족하지 않은 경우다. 모델 점수는 분류기의 양성 확률 출력이다. 예측 라벨은 점수가 검증 임계값 이상이면 1이다."
    )
    missing = d.loc[~d.audio_obs_complete_for_28d]
    cut = d.iloc[np.setdiff1d(data.gaps, data.common)].iloc[0]
    add(
        f"원본 {d.shape[0]}행 × {d.shape[1]}열에 서로 다른 {d.artist_id.nunique()}팀이 있고, {int((d.artist_id.value_counts()>1).sum())}팀이 반복 출연했다. 28일 관측에서 빠진 {len(missing)}건은 사전 음원 영상 0편 {missing.n_audio_vids_used.eq(0).sum()}건과 수집 페이지 상한 {missing.n_audio_vids_used.gt(0).sum()}건이다. 완전 관측 {len(full)}건 중 격차 결측 {len(full)-len(comm)}건을 제외했다. 전체 격차 보유 {len(data.gaps)}건에는 {cut.festival_name}의 {cut.canonical_ko}가 포함된다. 공통 비교의 분모는 {len(comm)}건이다."
    )
    wd = full.dominant_window.value_counts()
    add(
        f"완전 관측 {len(full)}건에서 발표 창 우세 {wd['ann']}건, 공연 창 우세 {wd['post']}건, 동률 {wd['tie']}건이었다. 두 창 모두 서로 다른 출연 건의 반응을 포착한다. 최댓값은 일시적 변동에도 민감해 창별 재학습 결과를 함께 제시했다. 발표 창 28일은 {full.ann_window_days.eq(28).sum()}/{len(full)}건이었다."
    )
    bal = se[se.check_group == "cutoff_train_balance"]
    order = ["all/all", "half_year/1H", "half_year/2H"] + [
        "objective_axis/" + a for a in sorted(d.objective_axis.unique())
    ]
    add(
        "고정 학습군에서 반기·축별 양성 수의 최솟값을 최대화했다. 동점이면 전체 양성 수와 더 높은 절대 컷오프를 차례로 적용했다. 표 안은 양성 건수/해당 학습 건수다."
    )
    add(
        ktable(
            ["절대 증가·배수", "전체", "상반기", "하반기", "대형 록", "큐레이션", "국내 밴드"],
            [
                (
                    v,
                    *[
                        f"{int(g.set_index('slice_name').loc[j,'n_pos'])}/{int(g.set_index('slice_name').loc[j,'n_eval'])}"
                        for j in order
                    ],
                )
                for v, g in bal.groupby("variant")
            ],
        )
    )
    fig(1, "두 관측 창과 학습 정답 기준")
    add("## 2. 재현 조건과 평가 단위")
    ct = manifest["sample_counts"]["holdout_train_val_test"]
    add(
        f"아티스트 그룹 층화 5분할에 시드 42를 사용했다. 미리 지정한 (3명, 1.5배) 기준으로 층을 정하고, 505건의 그룹 배정을 공통 표본에도 적용했다. 고정 분할의 학습·검증·시험은 공통 {ct[COMMON]['train']}·{ct[COMMON]['val']}·{ct[COMMON]['test']}건, 완전 관측 {ct[FULL]['train']}·{ct[FULL]['val']}·{ct[FULL]['test']}건이다. 모든 단계와 알고리즘이 동일한 평가 행을 공유한다."
    )
    add(
        "교차검증 예측(OOF)은 각 행에 대해 그 아티스트를 보지 않은 바깥쪽 5개 모델 중 하나가 낸 점수다. 각 바깥 학습군에서 다시 아티스트 단위 3분할로 하이퍼파라미터를 선택했다. 정답 컷오프 규칙은 각 바깥 학습에서 다시 확인했다. 임계값은 고정 분할의 검증 점수 또는 안쪽 검증 예측으로 정했다. 중앙값·척도·어휘·분산팽창계수(VIF)·규모 75백분위는 해당 학습군에서 계산했다. 군집과 사후 반응·수집일 스냅샷은 모델 입력에서 제외했다."
    )
    add(
        "주 비교는 제안서의 로지스틱 회귀에서 계산한 평균정밀도(AP) 차이다. AP는 실제 급증을 점수 순으로 얼마나 앞에 모았는지 요약한다. 표의 PR-AUC는 비보간 AP로 통일했다. ROC-AUC는 급증 건이 비급증 건보다 높은 점수를 받을 확률이며 동점은 절반으로 센다. 아티스트 단위 1,000회 복원추출로 고정 OOF 예측의 95% 백분위 구간과 짝지은 차이를 계산했다. 이 구간은 모델을 다시 학습할 때의 변동까지 포함하지 않는다."
    )
    add("## 3. 지도학습 결과")
    add(
        "M1은 과거 댓글 규모·국내외 축제 이력·무대 조건 4개, M2는 음원 댓글 속도와 중앙 길이를 더한 6개, M3는 라이브/음원 길이 비율과 몰입 어휘 비율 차이를 더한 8개다. M3_TFIDF는 몰입 격차를 학습 전용 어휘로 대체했다. M3_PLUS는 VIF 5 미만인 확장 조합을 사용했다. 505건에서는 라이브를 쓰는 단계에 라이브 텍스트 유무를 추가하고 결측값을 학습 중앙값으로 대치했다."
    )
    t = main[main.slice_name == alln].pivot(index="algorithm", columns="stage", values="pr_auc")
    add(
        ktable(
            [f"모형 · 공통 {len(comm)}건 AP", *STAGES],
            [(name, *[ff(t.loc[name, j]) for j in STAGES]) for name in GRIDS],
        )
    )
    detail = op[op.threshold_mode == "balanced"]
    add(
        ktable(
            [
                "M3 로지스틱 평가",
                "급증/출연",
                "AP",
                "ROC-AUC",
                "재현율",
                "특이도",
                "전체 상위 20 적중/반환",
            ],
            [
                (
                    r.protocol,
                    f"{int(r.n_pos)}/{int(r.n_eval)}",
                    ff(r.pr_auc),
                    ff(r.roc_auc),
                    pc(r.recall),
                    pc(r.specificity),
                    f"{round(r.prec_at_20*r.returned_at_20)}/{int(r.returned_at_20)}",
                )
                for r in detail.itertuples()
            ],
        )
    )
    sup = metrics[
        (metrics.sample_scope == FULL)
        & (metrics.protocol == "OOF_5FOLD")
        & (metrics.slice_name == "ALL_" + FULL)
        & (metrics.stage == "M3")
        & (metrics.algorithm == "LogisticRegression")
        & (metrics.threshold_mode == "balanced")
    ].iloc[0]
    add(
        f"공통 M3의 ROC-AUC 95% 구간은 [{m3.roc_auc_ci_low:.3f}, {m3.roc_auc_ci_high:.3f}], AP 구간은 [{m3.pr_auc_ci_low:.3f}, {m3.pr_auc_ci_high:.3f}]다. 완전 관측 보완 실험은 급증 {int(sup.n_pos)}/{int(sup.n_eval)}건, AP {sup.pr_auc:.3f}, ROC-AUC {sup.roc_auc:.3f}였다. 공통 표본에서 가장 높은 OOF AP를 사후에 찾은 조합은 {manifest['best_model_overall']['algorithm']} {manifest['best_model_overall']['stage']}다."
    )
    add(
        "제안서 질문 3은 원석 후보에서 M3과 M1을 비교한다. 국내 축제 이력은 지정 공연의 영상 제목에서 포착한 종류 수다. 같은 팀의 실제 과거 출연 횟수와 차이가 생길 수 있다."
    )
    add(
        "제안서 구간은 국내 이력 2종 이하이면서 비주요 무대인 경우다. 규모 제한 구간은 비주요 무대이면서 사전 댓글 규모가 해당 학습군 75백분위 이하인 경우다. 엄격한 원석 구간은 헤드라이너를 제외하고 국내 이력과 이미 공개된 당해 축제 수의 합이 1 이하이며 동일 규모 기준을 만족하는 경우다."
    )
    rows = []
    for s in [
        "SLICE_PROPOSAL_NONPRIME",
        "SLICE_NONMEGA_SUBSLOT",
        "SLICE_PURE_INDIE_GEM",
        "ORIGIN_DOMESTIC",
        "ORIGIN_OVERSEAS",
        "AXIS_1_MEGA_ROCK",
        "AXIS_2_CURATED_GEM",
        "AXIS_3_DOMESTIC_BAND",
    ]:
        g = log[log.slice_name == s].set_index("stage")
        r = g.loc["M3"]
        rows.append(
            (
                s,
                f"{int(r.n_pos)}/{int(r.n_eval)}",
                *[ff(g.loc[j, "pr_auc"]) for j in STAGES[:3]],
                ff(r.roc_auc),
            )
        )
    add(ktable(["후보 구간", "급증/출연", "M1 AP", "M2 AP", "M3 AP", "M3 ROC-AUC"], rows))
    fig(5, "모형과 후보 범위별 평균정밀도")
    add("## 4. 점수 임계값과 개별 사례")
    add(
        "기본 임계값은 0.5다. 균형 임계값은 검증 민감도와 특이도 평균을 최대화한다. 재현율 우선은 검증 재현율 70% 이상에서 정밀도를 최대화한다. 정밀도 우선은 검증 표본의 5% 이상이며 최소 3건을 추천하는 임계값 중 정밀도가 가장 높은 값이다. 양성 예측이 0건이면 정밀도는 미정으로 표시한다."
    )
    add(
        "표의 TN은 비급증을 맞힌 건, FP는 비급증을 급증으로 판정한 건, FN은 놓친 급증, TP는 적중한 급증이다."
    )
    add(
        ktable(
            ["운영 기준", "TN", "FP", "FN", "TP", "정확도", "정밀도", "재현율", "특이도", "F1"],
            [
                (
                    r.threshold_mode,
                    int(r.tn),
                    int(r.fp),
                    int(r.fn),
                    int(r.tp),
                    pc(r.accuracy),
                    pc(r.precision),
                    pc(r.recall),
                    pc(r.specificity),
                    ff(r.f1),
                )
                for r in op[op.protocol == "OOF_5FOLD"].itertuples()
            ],
        )
    )
    add(
        "사례는 균형 임계값을 사용했다. 실제 급증을 찾아낸 건(TP), 급증으로 예측했으나 기준 미달인 건(FP), 실제 급증을 놓친 건(FN)에서 각각 대표 사례를 골랐다."
    )
    add(
        ktable(
            ["사례", "축제", "아티스트", "평시 작성자", "발표 후", "공연 후", "M3 점수", "적용 임계값"],
            [
                (
                    r.case_type,
                    r.festival_id,
                    r.canonical_ko,
                    r.u_pre_28d,
                    ff(r.u_ann_28d_prorated, 0),
                    r.u_post_28d,
                    ff(r.prob_m3),
                    ff(r.cut_logreg_m3_balanced),
                )
                for r in cs.groupby("case_type").head(1).itertuples()
            ],
        )
    )
    fig(4, "나무 깊이 검증과 ROC 곡선")
    fig(6, "혼동행렬과 상위 K건 정밀도")
    add("## 5. 군집·텍스트·추가 변수")
    clusters = typ.groupby("cluster_id").size()
    pv = typ.iloc[0]
    add(
        f"학습군에서 정한 척도로 격차 보유 {len(typ)}건을 변환한 뒤 K=2~6의 K-Means와 주성분분석(PCA)을 수행했다. 실루엣 최대 K={pv.kmeans_k_best}의 군집 크기는 {'·'.join(str(i) for i in clusters)}건이고, PC1·PC2의 설명분산은 {pv.pca_var_ratio_1:.1%}·{pv.pca_var_ratio_2:.1%}다. 작은 극단 집단이 분리된 결과여서 일반적인 아티스트 유형으로 이름 붙이기 어렵다."
    )
    add(
        ktable(
            ["K", "군집 내 제곱합", "실루엣"],
            [(q["k"], ff(q["wcss"], 1), ff(q["silhouette"])) for q in kdiag],
        )
    )
    rows = []
    for name, short in [
        ("matrix_quadrant", "국내 이력 ≤2종"),
        ("matrix_composite_quadrant", "국내 이력+기공개 2026 축제 ≤1"),
    ]:
        for exp in ["low_exp", "high_exp"]:
            for length in ["long", "short"]:
                g = typ.loc[typ[name].eq(exp + "_" + length), "y_true"].dropna()
                rows.append(
                    (
                        short,
                        "조건 충족" if exp == "low_exp" else "조건 초과",
                        "≥1" if length == "long" else "<1",
                        f"{int(g.sum())}/{len(g)}",
                        pc(g.mean()),
                    )
                )
    add(ktable(["경험 기준", "경험 구간", "라이브/음원 길이", "급증/완전 관측", "급증률"], rows))
    add(
        "0/0은 관측된 출연 건이 없는 셀이다. 길이 비율이 높다는 사실만으로 원석 여부를 결정할 근거는 얻지 못했다."
    )
    fig(2, "군집과 경험·길이 요약표")
    lg = lex[(lex.sample_scope == COMMON) & (lex.protocol == "HOLDOUT_TEST")]
    ends = [
        ("live_vs_audio", "A", "라이브"),
        ("live_vs_audio", "B", "음원"),
        ("y1_vs_y0_live", "A", "급증 라이브"),
        ("y1_vs_y0_live", "B", "비급증 라이브"),
    ]
    add(
        "출연 건별 음원·라이브를 별도 문서로 만들고, 정제 댓글의 단어 존재 여부와 학습 문서 빈도로 TF-IDF 가중치를 계산했다. 표는 두 집단 평균 가중치 차이의 상위 5개 단어다. 어휘 감사표는 각 방향 상위 20개를 싣는다. 라이브 우세 특징어 중 공연·몰입 어근이 있는 단어만 사전에 추가했다. 정답별 특징어는 해석에 썼다."
    )
    add(
        ktable(
            ["방향", "학습 특징어 1~5위"],
            [
                (
                    z,
                    " · ".join(
                        lg[(lg.audit_type == a) & (lg.direction == b)].sort_values("rank").term.head(5)
                    ),
                )
                for a, b, z in ends
            ],
        )
    )
    ext = lg[lg.added_to_tfidf_lexicon].term.drop_duplicates().tolist()
    add(
        f"고정 학습군에서 선택한 추가 어휘는 {', '.join(ext) or '0개'}였다. 부정·논란 어휘가 있는 댓글은 몰입 일치 수에서 제외했다. 댓글별 일치율의 라이브−음원 차이를 %p로 계산했다. 추천용 텍스트는 별도로 학습한 6개 잠재 성분을 사용했다."
    )
    fig(3, "학습 댓글의 특징어 차이")
    eo = eff[(eff.sample_scope == COMMON) & (eff.protocol == "HOLDOUT_TEST")]
    ex = eo[(eo.stage == "M3_PLUS") & (eo.algorithm == "VIF") & (eo.vif_action == "removed")]
    add(
        "고정 학습군 M3_PLUS에서 제거한 변수와 당시 VIF는 "
        + ", ".join(f"{r.feature} {r.vif:.2f}" for r in ex.itertuples())
        + "였다. 효과표에는 학습군별 계수·오즈비·VIF와 랜덤포레스트의 시험 자료 7회 순열 중요도를 기록했다. 순열 중요도는 해당 변수를 섞었을 때 AP가 얼마나 감소했는지 나타낸다."
    )
    fig(7, "표준화 계수와 순열 중요도")
    add("## 6. 정답 민감도와 회귀 대조군")
    ss = se[
        (se.sample_scope == COMMON)
        & se.check_group.isin(
            ["cutoff_sensitivity", "window_separation", "baseline_pre56", "x180_complete_only"]
        )
    ]
    add(
        ktable(
            ["바꾼 조건", "급증/평가", "ROC-AUC", "AP"],
            [
                (r.variant, f"{int(r.n_pos)}/{int(r.n_eval)}", ff(r.metric_2_val), ff(r.metric_3_val))
                for r in ss.itertuples()
            ],
        )
    )
    add(
        "대안 정답마다 같은 바깥 그룹 분할에서 M3 로지스틱 회귀를 재학습하고 C=1로 고정했다. 신규 작성자 실험은 과거 반응 이력이 없는 작성자의 발표·공연 창 최댓값을 원래 평시 전체 작성자 수와 비교한 대리 기준이다. 56일 실험은 두 28일 평시 평균을 사용했다."
    )
    rg = se[
        (se.check_group == "regression_baseline")
        & (se.protocol == "OOF_5FOLD")
        & (se.sample_scope == COMMON)
    ]
    add(
        ktable(
            [
                "정답",
                "모형",
                "평균절대오차",
                "제곱근평균제곱오차",
                "R²",
                "대형 출연 건수",
                "제곱오차 점유율",
            ],
            [
                (
                    r.variant,
                    r.algorithm,
                    ff(r.metric_1_val),
                    ff(r.metric_2_val),
                    ff(r.metric_3_val),
                    int(r.big10_n),
                    pc(r.big10_mse_share_pct / 100),
                )
                for r in rg.itertuples()
            ],
        )
    )
    add(
        "원시 순증 오차의 단위는 작성자 수, 로그 변화량 오차의 단위는 자연로그 차이다. 대형 기준은 각 학습군 사전 댓글 규모 90백분위 이상이며 동점을 포함한다. 원시 순증의 제곱오차가 이 집단에 집중됐다. 로그 변환 후에도 OOF R²는 양수가 되지 않았다."
    )
    fig(8, "회귀 잔차와 분류 점수")

    add("## 7. 추천 프로필과 협업 필터링")
    add(
        "콘텐츠 추천은 아직 정해지지 않은 무대 슬롯을 빼고 수치 7개와 텍스트 잠재 성분 6개를 결합했다. 학습군에서 대치·표준화한 뒤 축제별 학습 출연진의 평균 벡터를 구했다. 프로필 하나에 아티스트 한 팀은 한 표만 갖는다. 08번 결과에는 고정 학습군에서 구성한 11개 축제·3개 축의 프로필, 시험 아티스트 추천 이웃, 335팀의 첫 관측일 콘텐츠 벡터가 있다."
    )
    sr = scale[(scale.task == "observed_surge") & (scale.scope == "OOF_COMMON_445")]
    add(
        f"표준화 전후 맨해튼 거리로 고른 이웃 상위 5팀의 구성이 바뀐 기준 아티스트는 {chg}/{nanchor}팀({chg/nanchor:.1%})이었다. 축제별 보관 후보의 상위 5팀도 {int(sr.changed.sum())}/{len(sr)}개 축제에서 달라졌다. 콘텐츠 적합도는 표준화 벡터와 축제 평균 간 코사인 유사도에 1을 더해 2로 나눈 값이다."
    )
    add(
        f"협업 행렬에는 {rs['users']:,}명의 익명 이용자와 {rs['svd_linked_artists']}팀 사이에 {rs['edges']:,}개 연결이 있다. 빈칸 비율은 {rs['matrix_sparsity']:.2%}다. 마지막 댓글 날짜의 최댓값은 {data.edges.last_comment_date_kst.max()}이고 가장 이른 예측일은 {d.t0_date.min()}이다. 미관측 연결을 0으로 채우고 아티스트가 행이 되도록 전치한 뒤 절단 특잇값분해(SVD)를 적용했다. 댓글 횟수는 선호의 방향을 직접 알려주지 않는다."
    )
    gd = cfdiag[cfdiag.method == "Cosine"]
    add(
        ktable(
            [
                "묵시적 반응값",
                "성분 수",
                "설명분산",
                "전체 이웃 자리 중 상위 연결 20팀 비율",
                "연결 이용자 수·추천 빈도 순위상관",
            ],
            [
                (r.weight, int(r.k), pc(r.variance), pc(r.top20_neighbor_share), ff(r.popularity_rho))
                for r in gd.itertuples()
            ],
        )
    )
    hc = gd[(gd.weight == "implicit_log1p") & (gd.k == 12)].iloc[0]
    add(
        f"주 설정은 log(1+댓글 수), 12성분, 시드 42다. 연결 이용자가 많은 상위 20팀이 전체 연결의 {hc.top20_edge_share:.1%}를 차지했다. 같은 20팀은 코사인 상위 5개 이웃 자리 {rs['svd_linked_artists']*5:,}개 중 {hc.top20_neighbor_share:.1%}를 차지했다. 연결 수와 추천 빈도의 순위상관은 {hc.popularity_rho:.3f}였다. 원자료에는 인기 집중이 있고, 이 이웃 목록에서 연결 수가 많은 순서가 그대로 반복되는 양상은 약했다."
    )
    anchors = ["실리카겔", "한로로", "잔나비", "진저 루트", "봉제인간"]
    nr = []
    for a in anchors:
        g = nb[
            (nb.record_type == "neighbor")
            & (nb.anchor_artist == a)
            & (nb.implicit_weight == "implicit_log1p")
        ]
        if len(g):
            neighbor = lambda meth: " · ".join(
                g[g.method == meth].sort_values("rank").neighbor_ko.head(5)
            )
            nr.append((a, neighbor("SVD_Pearson_12"), neighbor("SVD_Cosine_12")))
    add(ktable(["기준 아티스트", "피어슨 상위 5팀", "코사인 상위 5팀"], nr))
    add(
        f"아티스트 {rs['cold_start_artists']}/{rs['eligible_artists']}팀은 복수 팀에 댓글을 남긴 이용자와 연결되지 않아 협업 점수가 없다. 하이브리드 점수는 연결 팀의 콘텐츠·협업 적합도를 절반씩 반영한다. 미연결 팀에는 콘텐츠 적합도를 그대로 사용한다. 협업 전용 순위는 점수가 있는 팀만 반환한다."
    )
    fig(9, "추천 행렬의 희소성·설명분산·인기 집중")
    add("## 8. 축제 적합도와 급증 점수의 융합")
    add(
        "가로축은 축제 적합도, 세로축은 M3 로지스틱 점수다. 적합도 0.5와 해당 폴드 검증에서 고른 균형 임계값으로 사분면을 정했다. 순위용 융합 점수는 두 점수의 곱이다. 아래 대표팀은 사분면 안에서 융합 점수가 가장 높은 출연 건이다. 같은 팀도 축제별로 다른 사분면에 들어갈 수 있다."
    )
    q = rank[(rank.record_type == "quadrant") & (rank.eval_scope == "OOF_COMMON_445")]
    add(
        ktable(
            ["큐레이팅 사분면", "실제 급증/출연", "관측 급증률", "대표팀"],
            [
                (
                    r.quadrant_name,
                    f"{int(r.quadrant_positive_n)}/{int(r.quadrant_n)}",
                    pc(r.quadrant_y1_rate),
                    r.representative_artists,
                )
                for r in q.itertuples()
            ],
        )
    )
    add(
        "**오프라인 정답은 두 가지다.** ‘출연 건 급증’은 실제로 출연했지만 학습에서 보관한 행에 기록된 급증 정답이다. ‘명단 복원’은 당시 사용 가능한 벡터가 있는 후보 중 실제 보관 출연진을 찾아내는 실험이다. 이때 미출연은 출연 여부의 0이고 급증 정답은 결측이다. 모든 후보가 비주요 슬롯을 제안받는다고 가정해 분류기에 동일한 무대 조건 0을 적용했다."
    )
    add(
        "각 축제에서 K팀까지 뽑았다. 정밀도는 적중 수를 실제 반환 수로, 재현율은 적중 수를 후보군의 전체 양성 수로 나눈다. 축제 평균은 축제별 비율의 단순 평균이다. 합산 적중/반환과 평균 정밀도는 축제별 분모가 다르면 달라진다. 비반복 후보는 국내 지정 축제 영상 이력이 2종 이하이면서 헤드라이너가 아닌 팀으로 정의했다. 콜드스타트 수는 축제별 추천 자리를 합산하므로 여러 축제에서 같은 팀이 다시 집계될 수 있다."
    )
    add(
        "미출연 후보의 무대 등급은 미정이다. 명단 복원의 비반복 후보 비율은 당시까지 이미 공개된 헤드라이너 이력이 있는 팀을 제외해 계산했다. 가린 출연 건의 정답과 후보 축제의 사후 슬롯은 순위 점수에 들어가지 않는다."
    )
    macro = rank[(rank.record_type == "macro") & (rank.k == 20)]
    mainrank = macro[
        (macro.evaluation_task == "observed_surge") & (macro.eval_scope == "OOF_COMMON_445")
    ]
    add(
        ktable(
            [
                "11개 축제 · 상위 20 전략",
                "급증 적중/반환",
                "평균 정밀도",
                "평균 재현율",
                "비반복 후보 비율",
                "미연결 추천 건수",
            ],
            [
                (
                    r.strategy,
                    f"{int(r.hits)}/{int(r.n_returned)}",
                    pc(r.precision_at_k),
                    pc(r.recall_at_k),
                    pc(r.non_repeated_indie_share),
                    int(r.cold_start_count_in_topk),
                )
                for r in mainrank.itertuples()
            ],
        )
    )
    rows = []
    for (task, scope), g in macro.groupby(["evaluation_task", "eval_scope"]):
        g = g.set_index("strategy")
        a = g.loc["Popularity_Baseline"]
        b = g.loc["Fusion_Track1_x_Track2"]
        rows.append(
            (
                "출연 건 급증" if task == "observed_surge" else "명단 복원",
                scope,
                f"{int(a.hits)}/{int(a.n_returned)}",
                pc(a.precision_at_k),
                f"{int(b.hits)}/{int(b.n_returned)}",
                pc(b.precision_at_k),
                f"[{100*b.delta_vs_pop_ci_low:+.1f}, {100*b.delta_vs_pop_ci_high:+.1f}]",
            )
        )
    add(
        ktable(
            [
                "평가 정답",
                "후보군",
                "인기순 적중/반환",
                "평균 P@20",
                "융합 적중/반환",
                "평균 P@20",
                "차이 95% 구간(%p)",
            ],
            rows,
        )
    )
    add(
        "차이 구간은 같은 축제를 쌍으로 묶어 1,000번 재표집했다. 축제가 5개 또는 11개뿐이므로 추정 폭을 함께 읽어야 한다. 전체 OOF에서 명단 복원과 비반복 후보 구성은 개선됐지만 급증 예측과 하반기 처음 보는 팀의 명단 복원에서는 일관된 우위를 얻지 못했다. H4의 부분 지지는 후보 구성·명단 복원에 한정된다."
    )
    fig(10, "축제 적합도와 반응 점수의 사분면 및 전략별 순위")
    add("## 9. 어느 시점까지 활용할 수 있는가")
    add(
        "하반기 전체 평가는 요구된 공연 시점 기준 분할이다. 하반기 신규 팀은 28일 불완전 관측까지 포함해 상반기 전체 명단에 없던 팀만 남겼다. 축제 취향은 학습 출연진만 사용했다. 하반기에는 후보 축제의 예측일 전에 공개된 상반기 출연진에서 같은 축, 그다음 전체 취향으로 대체했다. 어느 단계에서도 평가 아티스트 자신을 프로필 평균에 넣지 않았다."
    )
    prof = matrix[
        (matrix.evaluation_task == "observed_surge") & (matrix.eval_scope == "CHRONO_2H_ALL")
    ].profile_source.value_counts()
    strict = se[se.check_group == "chronological_maturity"]
    add(
        f"하반기 공통 평가에서 같은 축 프로필을 사용한 건은 {int(prof.get('axis_train',0))}건, 전체 학습 프로필을 사용한 건은 {int(prof.get('global_train',0))}건이다. 대형 록 축제는 상반기 학습에 없다. 별도 시점 점검에서는 실제 예측일까지 공연 후 28일 정답이 확정된 상반기 자료만으로 C=1 로지스틱 회귀를 다시 학습했다. 같은 대상 축제의 아티스트는 학습에서 제외했다."
    )
    add(
        ktable(
            [
                "하반기 축제",
                "예측일 이전 사용 가능 학습 건수",
                "급증/대상 건수",
                "시점 보정 ROC-AUC",
                "시점 보정 AP",
            ],
            [
                (
                    r.variant,
                    int(r.metric_1_val),
                    f"{int(r.n_pos)}/{int(r.n_eval)}",
                    ff(r.metric_2_val),
                    ff(r.metric_3_val),
                )
                for r in strict.itertuples()
            ],
        )
    )
    add(
        "학습 건수가 0인 축제는 해당 시점의 성능을 비워 두었다. 상반기 전체로 만든 반기 성능은 새 라인업 발표 전에 그대로 재현할 수 있는 실시간 성능으로 해석하기 어렵다."
    )
    add("\n".join("- " + v for v in manifest["limitations"]))
    add("### 근거 파일")
    add(
        "입력은 제공된 ZIP의 2026년 출연·영상 피처표, 사전 댓글 코퍼스, 익명 사용자–아티스트 연결표다. 정답·피처는 78열 데이터 사전과 V1.5 제안서에서 정의했다. 추천 절차는 수업의 추천 알고리즘 강의와 26Fall_RecSys.ipynb의 행렬 전치, 절단 SVD, 피어슨·코사인 비교를 따랐다. 개인의 영화 평점 대신 사전 댓글 연결을 사용한 차이를 감안해야 한다."
    )
    return "\n\n".join(report) + "\n"


def ingest_note(data, man, outputs):
    # Use fence as characters so the instructions remain readable in a plain text editor.
    fence = chr(96) * 3
    versions = ", ".join(f"{k} {v}" for k, v in man["versions"].items())
    sections = [
        "# 안티그래비티 인계 메모",
        "이 반환물은 2026년 12월 7일 Phase 5 실행 결과다. 11번 한국어 보고서에 인용 가능한 결론과 각 수치의 분모가 있다.",
        "## 재현",
        "1. 원본 입력 ZIP과 반환 ZIP을 같은 작업 폴더에 둔다.\n2. 반환 ZIP을 작업 폴더에 푼다.\n3. 아래 명령을 실행한다.",
        fence
        + "powershell\npython src/run_phase5_all.py --input GPT_PHASE5_MODELING_HANDOFF_20261207.zip --output rerun --zip rerun/ANTIGRAVITY_PHASE5_RETURN_20261207.zip\n"
        + fence,
        f"검증 환경은 {versions}다. 시드는 42, BLAS 스레드는 1이다. 그림에 사용한 글꼴은 {man['font_used_in_figures']}다. 스크립트는 한글 글리프를 확인하고 사용할 수 없으면 그림에 영문·ASCII 표기를 사용한다. 원본 ZIP을 푼 폴더 경로도 입력으로 받을 수 있다.",
        "## 반입 순서",
        "1. 00의 입력 및 출력 SHA-256과 파일별 행 수를 확인한다.\n2. 02의 표본·프로토콜·출연 키로 예측표를 읽는다.\n3. 01에서 동일 표본·알고리즘·폴드 예측의 단계별 지표를 비교한다.\n4. 추천 결과를 읽을 때 09와 10의 evaluation_task를 먼저 고른다.",
        f"기존 키 COMMON_445, ALL_COMMON_445, OOF_COMMON_445는 가져오기 호환용이다. 실제 지도학습은 {len(data.common)}건이다. sample_counts.common_445에는 실제 교집합 수가 들어 있다. raw_gap_rows에는 정답 관측 여부를 묻지 않은 {len(data.gaps)}건이 들어 있다. 완전 관측 보완 표본은 {len(data.full)}건이다. 05의 불완전 행은 군집 좌표만 있고 정답은 비어 있다.",
        "## 파일별 읽는 법",
        ktable(
            ["파일", "단위와 재검산 기준"],
            [
                (
                    "01",
                    "프로토콜 × 표본 × 후보 구간 × 변수 단계 × 알고리즘 × 운영 기준. n_eval=0 또는 지표 분모 0은 결측이다. 공통·완전 두 범위는 겹친다.",
                ),
                (
                    "02",
                    "표본 × 프로토콜 × 축제·아티스트. prob 열은 점수, cut 열은 적용 임계값, pred_label_m3 열은 로지스틱 M3 결정이다. oof_fold로 같은 아티스트 중복을 검산한다. CHRONO_2H_UNSEEN은 ALL의 부분집합이다.",
                ),
                (
                    "03",
                    "폴드별 표준화 계수, 오즈비, VIF 제거 이력, 랜덤포레스트 불순도·순열 중요도. OOF의 순열은 해당 바깥 시험 자료에서 계산했다.",
                ),
                (
                    "04",
                    "비교 방향 A는 라이브 또는 급증 라이브, B는 음원 또는 비급증 라이브다. diff는 항상 A−B다. 보강 어휘의 플래그와 각 학습 폴드를 보존했다.",
                ),
                (
                    "05",
                    "격차 보유 출연 건당 한 행. PCA 좌표·군집·길이/경험 사분면을 담았다. 군집 번호는 명목형이다.",
                ),
                (
                    "06",
                    "check_group으로 컷오프·기간·회귀·짝지은 구간·훈련 균형·실제 예측일·나무 깊이 검사를 선택한다. 95% 구간은 고정된 OOF 예측에서 계산했다.",
                ),
                (
                    "07",
                    "균형 임계값의 실제 TP/FP/FN 사례. TP_MEGA_HIT는 비주요 슬롯·소규모 필터 밖 적중으로 해석한다.",
                ),
                (
                    "08",
                    "neighbor는 이웃 한 자리다. 묵시적 가중치와 성분 수를 함께 고른다. catalog_vector와 taste_profile은 표준화 13차원 벡터다. 순서는 M3 열에서 무대 조건을 뺀 7개와 텍스트 성분 1~6이다. taste_profile_neighbor는 고정 시험 후보 상위 5팀이다. svd_diagnostic은 설정별 설명분산·인기 집중이다.",
                ),
                (
                    "09",
                    "record_type=macro는 축제별 평균, festival은 축제별 분자·분모, quadrant는 사분면별 실제 급증률이다. 분모가 K보다 작으면 반환한 수를 사용한다. SVD 단독은 미연결 팀에 점수가 없다. 재현율 분모는 해당 평가 후보의 전체 양성 수다.",
                ),
                (
                    "10",
                    "observed_surge는 출연 건 급증의 행별 근거다. lineup_recovery는 전체 후보 명단 복원용이다. 여기서 y_true는 결측이고 heldout_lineup이 0/1이다. prob_m3_oof와 prob_m3_chrono는 평가 방식별로 별도 저장했다. 동일 팀은 축제가 다르면 다른 후보 건이다.",
                ),
            ],
        ),
        "## 실험에서 고정한 선택",
        "로지스틱 회귀는 표준화·L2와 C 0.1/1/10, KNN은 표준화·홀수 이웃 수 3~15, 결정나무는 깊이 1~10과 잎 최소 4건, 랜덤포레스트는 나무 64개·깊이 3/6·잎 최소 4건이다. 검증 AP가 가장 높은 설정을 사용했다. balanced는 검증에서 민감도·특이도 평균을 최대화한 임계값이다. 클래스 가중치는 기본값이다.",
        "정답별 상위 어휘는 해석에만 썼다. TF-IDF 적용 단계에서는 각 안쪽 학습군에서도 어휘 사전을 새로 맞췄다. 전역 댓글 토큰화는 행 단위 문자 처리이며 평가 어휘를 학습 사전에 더하지 않는다.",
        "협업 행렬은 전체 카탈로그의 가장 이른 t0보다 앞선 과거 연결만 사용했다. 연결 0은 관측된 선호가 없는 셀이다. 유사도에 1을 더해 2로 나눈 뒤, 연결 팀에는 콘텐츠·SVD를 동일 가중치로 결합했다. 하이브리드 점수와 분류 점수의 곱으로 우선순위를 정했다. 가중치는 시험 결과로 조정하지 않았다.",
        "명단 복원에서는 후보 축제 t0 이하에서 가장 최근에 사용 가능한 팀 벡터를 적용했다. 그 시점의 벡터를 갖지 못한 팀은 해당 질의에서 빠진다. 카탈로그가 2026년 출연팀으로 만들어졌고 최초 벡터 관측일도 그 팀의 출연 일정과 관련되므로 명단 복원 성능에는 후보 선택 편향이 있다. 실제 미출연 팀이 섭외됐다면 보였을 반응을 복원할 수 없다.",
        "같은 아티스트 분할은 무작위 검증과 하반기 신규 팀 평가에서 보장한다. 요청된 하반기 전체 평가에는 상반기 출연팀이 다시 등장할 수 있다. 06의 chronological_maturity를 실제 예측일 점검에 사용한다.",
        "수치 파일은 UTF-8-SIG, 문서는 UTF-8이다. ZIP 내부 00 파일은 자기 자신의 해시를 제외한다. 생성 시각은 실행 시점에 따라 달라진다.",
    ]
    return "\n\n".join(sections) + "\n"


def finalize(data, units, parts, recs, out, zip_target):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "src").mkdir(exist_ok=True)
    pred, eff, lex, curves, metrics, paired, typ, kdiag, sens, regs, selected = parts
    neighbors, cfdiag, matrix, rank, scale, chg, nt = recs
    rank = paired_festival_ci(rank.copy())
    neighbors = taste_profile_neighbors(data, neighbors)
    recs = (neighbors, cfdiag, matrix, rank, scale, chg, nt)
    nbs = pd.concat(
        [
            neighbors,
            cfdiag.rename(columns={"k": "svd_n_components", "weight": "implicit_weight"}).assign(
                record_type="svd_diagnostic"
            ),
            scale.assign(record_type="festival_scaling_diagnostic", method="Manhattan_Scaling"),
        ],
        ignore_index=True,
    )
    curve_rows = [
        dict(
            check_group="tree_depth_tuning",
            variant=f"depth_{a.param}",
            stage="M3",
            algorithm="DecisionTree",
            protocol=a.protocol,
            sample_scope=a.sample_scope,
            fold_id=a.fold_id,
            metric_1_name="validation_AP",
            metric_1_val=a.inner_ap,
            notes="Inner validation only",
        )
        for a in curves.itertuples()
    ]
    sensitivity = pd.DataFrame(sens + paired + curve_rows)
    pred = pred.copy()
    for mode in MODES:
        pred["pred_label_m3_" + mode] = (pred.prob_logreg_m3 >= pred["cut_logreg_m3_" + mode]).astype(
            int
        )
    for scope, idx in data.scopes.items():
        z = pred[(pred.sample_scope == scope) & (pred.protocol == "OOF_5FOLD")]
        assert set(z.row_id) == set(idx) and z.row_id.is_unique
        assert z.groupby("artist_id").oof_fold.nunique().max() == 1
        assert (z.y_true == data.y[z.row_id]).all()
    efkeys = ["sample_scope", "protocol", "fold_id", "stage", "feature"]
    kept = eff[(eff.algorithm == "VIF") & (eff.vif_action == "kept")][efkeys + ["vif"]].rename(
        columns={"vif": "kept_vif"}
    )
    eff = eff.merge(kept, on=efkeys, how="left", validate="many_to_one")
    eff["vif"] = eff.vif.fillna(eff.pop("kept_vif"))
    assert (
        not eff.loc[eff.algorithm.ne("VIF"), "feature"]
        .str.startswith(("u_", "c_", "delta_u", "ratio_u", "snapshot_", "likes_"))
        .any()
    )
    qq = rank[(rank.record_type == "quadrant") & (rank.eval_scope == "OOF_COMMON_445")]
    assert int(qq.quadrant_n.sum()) == len(data.common) and int(qq.quadrant_positive_n.sum()) == int(
        data.y[data.common].sum()
    )
    primary = matrix[
        (matrix.evaluation_task == "observed_surge") & (matrix.eval_scope == "OOF_COMMON_445")
    ]
    z = pred[(pred.sample_scope == COMMON) & (pred.protocol == "OOF_5FOLD")].set_index("row_id")
    assert np.allclose(primary.prob_m3_oof, z.loc[primary.row_id, "prob_logreg_m3"])
    tables = [metrics, pred, eff, lex, typ, sensitivity, selected, nbs, rank, matrix]
    for name, frame in zip(FILES, tables):
        output_csv(frame, out, name + ".csv")
    font = charts(data, out, parts, recs)
    manifest = summarize(data, parts, recs, font)
    (out / "11_GPT_PHASE5_REPORT_KO.md").write_text(
        make_report(data, parts, recs, manifest), encoding="utf-8"
    )
    (out / "12_ANTIGRAVITY_INGEST_NOTE.md").write_text(
        ingest_note(data, manifest, tables), encoding="utf-8"
    )
    script = out / "src" / "run_phase5_all.py"
    if Path(__file__).resolve() != script.resolve():
        shutil.copyfile(__file__, script)
    members = (
        [n + ".csv" for n in FILES]
        + ["11_GPT_PHASE5_REPORT_KO.md", "12_ANTIGRAVITY_INGEST_NOTE.md", "src/run_phase5_all.py"]
        + ["figures/" + f + ".png" for f in FIGS]
    )
    manifest["outputs"] = {
        r: dict(sha256=digest(out / r), bytes=(out / r).stat().st_size) for r in members
    }
    for n, f in zip(FILES, tables):
        manifest["outputs"][n + ".csv"]["rows"] = len(f)
    manifest["input_sha256"] = {
        p.relative_to(data.folder).as_posix(): digest(p)
        for p in sorted(data.folder.rglob("*"))
        if p.is_file()
    }
    manifest["sample_scope_note"] = (
        "COMMON_445 is the requested legacy key. Supervised intersection is actually 444. EDA-only raw gap count is 445."
    )
    (out / "00_RETURN_MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=json_default, allow_nan=False),
        encoding="utf-8",
    )
    if zip_target:
        zp = Path(zip_target)
        zp.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for r in ["00_RETURN_MANIFEST.json"] + members:
                archive.write(out / r, r)
        with zipfile.ZipFile(zp) as archive:
            assert archive.testzip() is None and len(archive.namelist()) == 24
    return manifest


def pipeline(input_dir, out, archive):
    data = Data(input_dir)
    with threadpool_limits(limits=1):
        units = train(data)
        pred, eff, lex, curves = row_predictions(data, units)
        metrics, paired = score_models(pred)
        typ, kdiag = eda(data)
        sens, regs = reg_and_sensitivity(data, units)
        parts = (pred, eff, lex, curves, metrics, paired, typ, kdiag, sens, regs, cases(data, pred))
        recs = recsys(data, units)
        finalize(data, units, parts, recs, out, archive)


def main():
    import tempfile

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("phase5_return"))
    parser.add_argument("--zip", type=Path, default=None)
    args = parser.parse_args()
    if args.input.is_file():
        with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(args.input) as archive:
            root = Path(tmp).resolve()
            for obj in archive.infolist():
                if not (root / obj.filename).resolve().is_relative_to(root):
                    raise ValueError("Unsafe archive path")
            archive.extractall(root)
            pipeline(root, args.output, args.zip)
    else:
        pipeline(args.input, args.output, args.zip)


if __name__ == "__main__":
    main()
