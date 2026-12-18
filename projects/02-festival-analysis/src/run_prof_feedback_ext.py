"""Reproduce the locked baseline, then run the prespecified professor-feedback extension."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import warnings
from collections import Counter, defaultdict, deque
from datetime import date, timedelta
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

BASE = Path(r"./data")
OUTPUT = Path(__file__).resolve().parents[1]
SEED, INNER, BOOTS = 42, 59, 1000
LR, RF = "LogisticRegression", "RandomForest"
GRIDS = {LR: (0.1, 1, 10), RF: (3, 6)}
M1 = ["x1_log_pre_t0_comments", "x1_pre2026_dom_fest_hits", "x1_pre2026_overseas_hits", "x1_stage_prime_tier"]
M2 = M1 + ["x2_velocity_c_per_vid_day", "x2_audio_clean_len_median"]
GAPS = ["x3_len_ratio_live_over_audio", "x3_immersion_gap_pp"]
STAGES = {"M1": M1, "M2": M2, "M3": M2 + GAPS}
LOCKED = {"M1": 0.21428, "M2": 0.21122, "M3": 0.20568}
KEY = ["festival_id", "artist_id"]
TARGET = "공식 음원·뮤직비디오 묶음의 고유 댓글 작성자 수 급증"
TIER = "주요 무대 등급(헤드라이너·메인 스테이지 편성 여부)"
FESTS = ("APF_2026", "BML_2026", "GMF_2026")
KS = (1, 2, 3, 5)
# Frozen before scoring. Each list is an independent substring rule, never a person-level diagnosis.
LEXICONS = {
    "praise": ["좋아", "좋다", "좋네", "멋지", "멋있", "최고", "감동", "소름", "전율", "사랑", "훌륭", "아름답",
               "amazing", "beautiful", "love", "incredible", "wonderful", "最高", "感動", "素敵", "大好き"],
    "discovery": ["입덕", "처음", "취향", "빠졌", "알게", "최애", "덕분에", "이제야", "발견", "first time", "just found",
                  "discovered", "new fan", "初めて", "初めて知", "ハマ", "出会"],
    "music_specificity": ["보컬", "기타", "드럼", "베이스", "건반", "편곡", "셋리스트", "음향", "라이브 실력", "목소리", "가사",
                         "vocal", "guitar", "drum", "bass", "keyboard", "arrangement", "setlist", "lyrics", "ギター", "ドラム", "ベース", "歌声", "歌詞"],
    "criticism": ["별로", "아쉽", "아쉬", "실망", "최악", "못하", "음정", "불안", "불호", "엉망", "disappoint",
                  "worst", "out of tune", "off key", "terrible", "残念", "音程", "不安", "最悪"],
}
FILES = ["01_nlp_expansion_metrics.csv", "02_nlp_top_terms_and_topics.csv",
         "03_video_k_sensitivity.csv", "04_stage_tier_subgroups.csv"]
MAN = "00_PROF_EXT_MANIFEST.json"
REPORT = "05_reviewer_feedback_ext_report.md"


def write_manifest(m):
    (OUTPUT / MAN).write_text(json.dumps(m, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(records, name):
    pd.DataFrame(records).to_csv(OUTPUT / name, index=False, encoding="utf-8-sig", float_format="%.12g", lineterminator="\n")


def table(name):
    return pd.read_csv(BASE / name, encoding="utf-8-sig")


def splits(rows, y, groups, n=3, seed=INNER):
    sg = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    result = []
    for t, v in sg.split(rows, y[rows], groups[rows]):
        a, b = rows[t], rows[v]
        assert not set(groups[a]).intersection(groups[b])
        result.append((a, b))
    return result


def label(d):
    diff = d.u_eff_max - d.u_pre_28d
    rat = (d.u_eff_max + 1) / (d.u_pre_28d + 1)
    return ((diff >= 3) & (rat >= 1.5)).to_numpy(dtype=int)


def classifier(alg, param):
    if alg == LR:
        return LogisticRegression(C=param, solver="lbfgs", max_iter=1000, random_state=SEED)
    return RandomForestClassifier(n_estimators=64, max_depth=param, min_samples_leaf=4,
                                  max_features="sqrt", n_jobs=1, random_state=SEED)


def scale_pair(x, z):
    imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(x)
    x = imp.transform(x)
    scaler = StandardScaler().fit(x)
    return scaler.transform(x), scaler.transform(imp.transform(z))


def choose_predict(pieces, final, alg):
    # Concatenate inner out-of-fold predictions before scoring exactly as run_phase5_all.py.
    scores = []
    for par in GRIDS[alg]:
        preds = [classifier(alg, par).fit(x, y).predict_proba(z)[:, 1] for x, y, z, _ in pieces]
        score = average_precision_score(np.concatenate([b for _, _, _, b in pieces]), np.concatenate(preds))
        scores.append(score)
    chosen = GRIDS[alg][int(np.argmax(scores))]
    x, y, z = final
    return classifier(alg, chosen).fit(x, y).predict_proba(z)[:, 1], chosen


def fold_plans(rows, tags):
    plans = [(rows[tags[rows] != f], rows[tags[rows] == f]) for f in range(5)]
    assert all(len(a) and len(b) for a, b in plans)
    return plans


def numeric_oof(x, y, groups, plans, alg=LR):
    out = np.full(len(y), np.nan)
    selections = []
    for tr, te in plans:
        pieces = []
        for a, b in splits(tr, y, groups):
            xa, xb = scale_pair(x[a], x[b])
            pieces.append((xa, y[a], xb, y[b]))
        xt, xv = scale_pair(x[tr], x[te])
        out[te], par = choose_predict(pieces, (xt, y[tr], xv), alg)
        selections.append(par)
    return out, selections


def gate(d, m):
    y = label(d)
    full = np.flatnonzero(d.audio_obs_complete_for_28d)
    common = np.flatnonzero(d.audio_obs_complete_for_28d & d[GAPS].notna().all(axis=1))
    assert len(d) == 521 and len(full) == 505 and len(common) == 444 and y[common].sum() == 82
    assert not d.duplicated(KEY).any()
    assert np.array_equal(y[common], ((d.delta_u >= 3) & (d.ratio_u >= 1.5)).to_numpy(int)[common])
    groups = d.artist_id.to_numpy()
    tags = np.full(len(d), -1, dtype=int)
    for f, (_, v) in enumerate(splits(full, y, groups, 5, SEED)):
        tags[v] = f
    by_artist = dict(zip(groups[full], tags[full]))
    for i in np.flatnonzero(tags < 0):
        tags[i] = by_artist.get(groups[i], int(hashlib.sha256(groups[i].encode()).hexdigest()[:8], 16) % 5)
    plans = fold_plans(common, tags)
    preds = {}
    m["gate"] = {"expected": LOCKED, "tolerance": 0.0001, "n_eval": len(common),
                 "n_pos": int(y[common].sum()), "base_ap": float(y[common].mean()),
                 "folds": [{"fold": j, "n_train": len(a), "n_test": len(b), "pos_train": int(y[a].sum()),
                            "pos_test": int(y[b].sum())} for j, (a,b) in enumerate(plans)],
                 "ap": {}, "chosen_C": {}}
    for model, cols in STAGES.items():
        p, choices = numeric_oof(d[cols].to_numpy(float), y, groups, plans)
        ap = float(average_precision_score(y[common], p[common]))
        m["gate"]["ap"][model] = round(ap, 9)
        m["gate"]["chosen_C"][model] = choices
        preds[model] = p
        if abs(ap - LOCKED[model]) > 0.0001:
            m["blockers"].append(f"Step 0 {model} AP {ap:.9f} vs {LOCKED[model]:.5f}")
    m["gate"]["ap_six_decimal"] = {key:f"{value:.6f}" for key,value in m["gate"]["ap"].items()}
    m["gate"]["passed"] = not m["blockers"]
    write_manifest(m)
    print("Step 0:", m["gate"]["ap"], "passed:", m["gate"]["passed"], flush=True)
    return common, tags, preds


def manifest():
    return {"title": "보완 ③ 검토 피드백 반영 확장 검증", "status": "gate", "blockers": [],
            "input_dir": str(BASE), "output_dir": str(OUTPUT),
            "seeds": {"outer": SEED, "inner": INNER, "bootstrap": SEED, "model": SEED},
            "outer_assignment": "Splits from the 505 complete appearances with artist grouping, then intersected with each analysis set; unseen-only artist hash as in Phase 5.",
            "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                         "scipy": scipy.__version__, "scikit_learn": sklearn.__version__},
            "lexicons": LEXICONS, "bootstrap_repetitions": BOOTS,
            "tokenization": "공백 기준 단어, 댓글 경계를 넘지 않는 단어 1·2그램. NLP-A에는 단어 내부 문자 2·3그램 다양성도 사용. 설치된 한국어 형태소 분석기 없음.",
            "inputs_read_only": True}


def bootstrap_weights(groups):
    names, inv = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(SEED)
    w = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=BOOTS)
    return w[:, inv].astype(float)


def estimates(y, p, w):
    order = np.argsort(-p, kind="stable")
    sorted_scores = p[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_scores) != 0) + 1]
    def both(weights):
        aligned = weights[:, order]
        pos = np.add.reduceat(aligned * y[order], starts, axis=1)
        neg = np.add.reduceat(aligned * (1 - y[order]), starts, axis=1)
        tp, fp = np.cumsum(pos, axis=1), np.cumsum(neg, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            precision = np.divide(tp, tp+fp, out=np.zeros_like(tp), where=(tp+fp)>0)
            return ((pos*precision).sum(axis=1)/tp[:, -1],
                    (neg*(tp-pos/2)).sum(axis=1)/(tp[:, -1]*fp[:, -1]))
    central = both(np.ones((1, len(y))))
    return (float(central[0][0]), float(central[1][0])), both(w)


def bounds(bootstrap):
    usable = bootstrap[np.isfinite(bootstrap)]
    if not usable.size:
        return np.nan, np.nan
    return tuple(np.quantile(usable, [0.025, 0.975]))


def add_metric(row, col, point, bootstrap):
    lo, hi = bounds(bootstrap)
    row.update({col: point, f"{col}_ci_low": lo, f"{col}_ci_high": hi,
                f"{col}_ci_width": hi-lo, f"{col}_valid_boot": int(np.isfinite(bootstrap).sum())})


def metric_row(y, groups, p, refs=None, weights=None):
    w = bootstrap_weights(groups) if weights is None else weights
    point, boot = estimates(y, p, w)
    pos = int(y.sum())
    row = {"n_eval": len(y), "n_pos": pos, "n_artists": len(np.unique(groups)),
           "base_ap": float(y.mean()), "low_power": pos < 10,
           "warning": "양성 10건 미만. 구간의 폭과 유효 재표집 횟수에 주의." if pos < 10 else ""}
    totals = w.sum(axis=1)
    prevalence = np.divide(w @ y.astype(float), totals, out=np.full(len(w),np.nan), where=totals>0)
    add_metric(row, "base_ap", float(y.mean()), prevalence)
    add_metric(row, "ap", point[0], boot[0])
    add_metric(row, "roc_auc", point[1], boot[1])
    for key, reference in (refs or {}).items():
        refpoint, refboot = estimates(y, reference, w)
        add_metric(row, "delta_ap_vs_"+key, point[0]-refpoint[0], boot[0]-refboot[0])
        add_metric(row, "delta_auc_vs_"+key, point[1]-refpoint[1], boot[1]-refboot[1])
    return row


def load_phase4():
    path = BASE / "build_phase4_dataset.py"
    spec = importlib.util.spec_from_file_location("prof_reference_phase4", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_lake(medium, phase4):
    lake = defaultdict(list)
    seen = set()
    duplicates = 0
    with (BASE / "comment_lake" / (medium+"_comments.jsonl")).open(encoding="utf-8") as fp:
        for line in fp:
            if not line.strip():
                continue
            c = json.loads(line)
            key = c["video_id"], c["comment_id"]
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            raw = c["text"]
            lake[key[0]].append((c["published_date_kst"], c["author_channel_id"], raw, phase4.clean_text(raw),
                                 int(c["like_count"]), int(c["reply_count"])))
    return lake, duplicates


def selected_videos(videos, progress, artist, role, t0):
    candidates = [v for v in videos[(artist, role)] if v["publish_date_kst"] < t0
                  and progress[role].get(v["video_id"], {}).get("status") == "ok"]
    def order(v):
        popularity = (int(v["comment_count"]), int(v["view_count"]))
        return (int(v["official_score"]) >= 2, *popularity) if role == "audio" else popularity
    return sorted(candidates, key=order, reverse=True)[:5 if role == "audio" else 3]


def raw_aligned(canonical, entries):
    # Restore punctuation only for original corpus entries which survived Phase 4 cleaning.
    lookup = defaultdict(deque)
    for raw, clean in entries:
        if len(clean) >= 2:
            lookup[clean].append(raw)
    return [lookup[t].popleft() if lookup[t] else None for t in canonical]


def video_and_corpus(d, common, m):
    phase4 = load_phase4()
    data = {}
    keys = set()
    with gzip.open(BASE/"04_pre_t0_text_corpus.jsonl.gz", "rt", encoding="utf-8-sig") as fp:
        for line in fp:
            obj = json.loads(line)
            key = obj["festival_id"], obj["artist_id"]
            assert key not in keys
            keys.add(key); data[key] = obj
    assert keys == set(zip(d.festival_id, d.artist_id)) and len(keys) == len(d)
    videos = defaultdict(list)
    with (BASE/"02_videos_curated.csv").open(encoding="utf-8-sig") as f:
        for v in csv.DictReader(f):
            videos[(v["artist_id"], v["role"])].append(v)
    progress = json.loads((BASE/"comment_lake"/"phase3_progress.json").read_text(encoding="utf-8-sig"))
    audio, da = read_lake("audio", phase4)
    live, dl = read_lake("live", phase4)
    m["deduplication"] = {"key": ["video_id", "comment_id"], "audio_removed": da, "live_removed": dl}
    common_set = set(common)
    text = {}
    rows = {k: [] for k in KS}
    alignment = Counter()
    for i, row in enumerate(d.itertuples(index=False)):
        t0 = date.fromisoformat(row.t0_date)
        start180 = (t0-timedelta(days=180)).isoformat()
        last60 = (t0-timedelta(days=60)).isoformat()
        ann = date.fromisoformat(row.artist_ann_date)
        perf = date.fromisoformat(row.perf_date)
        ann_days = min(28, max(0, (perf-ann).days))
        ann_end = (ann+timedelta(days=ann_days)).isoformat()
        post_end = (perf+timedelta(days=28)).isoformat()
        selected = selected_videos(videos, progress, row.artist_id, "audio", row.t0_date)
        assert len(selected) == row.n_audio_vids_used
        pre, announcement, post = set(), set(), set()
        day_count = comment_count = estimated_pre = 0
        counts_pre = []
        authors180 = set()
        likes180 = replies180 = recent60 = ko_count = neg_count = 0
        audio_text = []
        clean_lengths = []
        eligible_terms = 0
        complete = bool(selected)
        features_at = {}
        for nv, v in enumerate(selected, start=1):
            vid = v["video_id"]
            oldest = progress["audio"][vid]
            if oldest.get("hit_page_cap") and oldest.get("oldest_kst","9999-99-99") > row.t0_date:
                complete = False
            npre, n180, nafter = 0, 0, 0
            day_count += max(1, (t0-max(date.fromisoformat(v["publish_date_kst"]), date.fromisoformat(start180))).days)
            for day, author, raw, clean, liked, replied in audio.get(vid, []):
                if day < row.t0_date:
                    npre += 1
                else:
                    nafter += 1
                if start180 <= day < row.t0_date:
                    n180 += 1
                    authors180.add(author)
                    recent60 += day >= last60
                    likes180 += liked
                    replies180 += replied
                    if len(clean) >= 2:
                        audio_text.append((raw, clean))
                        clean_lengths.append(len(clean))
                        low = clean.lower()
                        negative = any(term in low for term in phase4.NEG_TOKENS)
                        neg_count += negative
                        ko_count += bool(phase4.HANGUL_RE.search(clean))
                        eligible_terms += not negative and any(term in low for term in phase4.IMMERSION_TOKENS)
                elif row.t0_date <= day < row.ann1_date:
                    pre.add(author)
                elif ann_days and row.artist_ann_date <= day < ann_end:
                    announcement.add(author)
                if row.perf_date <= day < post_end:
                    post.add(author)
            counts_pre.append(npre)
            comment_count += n180
            estimated_pre += max(n180, int(v["comment_count"] or 0)-nafter)
            if nv in KS or nv == len(selected):
                den = len(clean_lengths)
                ordered = sorted(clean_lengths)
                median = float(np.median(ordered)) if den else np.nan
                iqr = float(ordered[min(den-1, 3*(den-1)//4)]-ordered[(den-1)//4]) if den else np.nan
                rate = round(100.0*eligible_terms/den, 2) if den else np.nan
                scaled_ann = round(len(announcement)*28.0/ann_days, 3) if ann_days else 0.
                features_at[nv] = dict(
                    n_audio_actual=nv, complete=complete, u_pre_28d=len(pre), u_ann_28d_prorated=scaled_ann,
                    u_post_28d=len(post), u_eff_max=max(scaled_ann, len(post)),
                    x1_log_pre_t0_comments=round(math.log1p(estimated_pre), 4),
                    x2_velocity_c_per_vid_day=round(comment_count/day_count, 4),
                    x2_audio_clean_len_median=median, x2_c180=comment_count, x2_u180=len(authors180),
                    x2_velocity_u_per_vid_day=round(len(authors180)/day_count,4),
                    x2_momentum_60v120=round((recent60/60.0+0.05)/((comment_count-recent60)/120.0+0.05),3),
                    x2_avg_likes=round(likes180/comment_count,3) if comment_count else np.nan,
                    x2_reply_rate=round(replies180/comment_count,3) if comment_count else np.nan,
                    x2_audio_clean_n=den, x2_audio_clean_len_iqr=iqr,
                    x2_audio_ko_ratio=round(100.0*ko_count/den,2) if den else np.nan,
                    x2_audio_immersion_rate=rate, x2_audio_neg_rate=round(100.0*neg_count/den,2) if den else np.nan,
                    x3_len_ratio_live_over_audio=round(row.x3_live_clean_len_median/median, 3) if den else np.nan,
                    x3_immersion_gap_pp=round(row.x3_live_immersion_rate-rate, 2) if den else np.nan,
                    observed_pre_comments=sum(counts_pre), top1_video_comment_share=(
                        max(counts_pre)/sum(counts_pre) if sum(counts_pre) else np.nan))
        if not selected:
            features_at[0] = dict(n_audio_actual=0, complete=False, u_pre_28d=0, u_ann_28d_prorated=0.,
                u_post_28d=0, u_eff_max=0., x1_log_pre_t0_comments=0., x2_velocity_c_per_vid_day=0.,
                x2_audio_clean_len_median=np.nan, x2_c180=0, x2_u180=0, x2_velocity_u_per_vid_day=0.,
                x2_momentum_60v120=np.nan, x2_avg_likes=np.nan, x2_reply_rate=np.nan, x2_audio_clean_n=0,
                x2_audio_clean_len_iqr=np.nan, x2_audio_ko_ratio=np.nan, x2_audio_immersion_rate=np.nan,
                x2_audio_neg_rate=np.nan, x3_len_ratio_live_over_audio=np.nan,
                x3_immersion_gap_pp=np.nan, observed_pre_comments=0, top1_video_comment_share=np.nan)
        for k in KS:
            rows[k].append(features_at[min(k,len(selected))])
        if i in common_set:
            c = data[row.festival_id, row.artist_id]
            assert c["t0_date"] == row.t0_date
            live_vids = selected_videos(videos, progress, row.artist_id, "live", row.t0_date)
            live_text = [(raw, clean) for v in live_vids for day, _, raw, clean, _, _ in live.get(v["video_id"], [])
                         if day < row.t0_date and len(clean) >= 2]
            channels = []
            for role, col, entries in [("audio","audio_x180_texts",audio_text),("live","live_pre_t0_texts",live_text)]:
                clean = c[col]
                raw = raw_aligned(clean, entries)
                alignment[role+"_corpus"] += len(clean)
                alignment[role+"_matched"] += sum(x is not None for x in raw)
                channels.append((clean, raw))
            text[i] = channels
    m["raw_alignment"] = dict(alignment)
    reconstructed = {}
    for k, rec in rows.items():
        frame = d.copy()
        for col, values in pd.DataFrame(rec).items():
            frame[col] = values.to_numpy()
        reconstructed[k] = frame
    current = reconstructed[5]
    audits = {}
    audited_cols = ["u_pre_28d", "u_ann_28d_prorated", "u_post_28d", "y", "complete", *STAGES["M3"],
                    *[name for name in d if name.startswith("x2_")]]
    for col in dict.fromkeys(audited_cols):
        if col == "y":
            old, new = label(d), label(current)
        elif col == "complete":
            old, new = d.audio_obs_complete_for_28d, current.complete
        else:
            old, new = d[col], current[col]
        ok = np.isclose(np.asarray(old,dtype=float), np.asarray(new,dtype=float), atol=1e-10, rtol=0, equal_nan=True)
        bad = np.flatnonzero(~ok)
        audits[col] = {"all_matched": int(ok.sum()), "all_n": len(d), "all_rate": float(ok.mean()),
                       "common_matched": int(ok[common].sum()), "common_n": len(common),
                       "complete_matched": int(ok[d.audio_obs_complete_for_28d].sum()),
                       "complete_n": int(d.audio_obs_complete_for_28d.sum()),
                       "first_mismatch_keys": d.iloc[bad[:8]][KEY].to_dict("records")}
    m["k5_reproduction"] = audits
    m["k_protocol"] = {"selection": "K 미만이면 가용 영상 전부. 수집 성공, t0 이전 공개 음원 중 official_score≥2 우선, 수집일 댓글 수·조회 수 내림차순. 라이브 최대 3편 유지.",
        "outcome": "각 창의 묶음 내 계정 중복 제거. 음원 구성에 의존하는 사전 규모·음원 지표·두 매체 차이와 정답을 함께 재계산.",
        "concentration": "K편 이상 보유하고 관측된 t0 이전 댓글 합계가 양수인 공통 행. 실제 수집된 모든 사전 댓글을 영상별로 세어 최대/합계. 비교 규모는 같은 합계의 log1p.",
        "folds": "원 505건에서 정한 아티스트 바깥 분할을 K 간 고정. 주 비교는 K별 가용 표본, 정답 변경은 두 K에서 관측된 동일 출연끼리 비교."}
    for col, a in audits.items():
        if a["all_rate"] != 1.:
            m["warnings"].append(f"K=5 {col}: {a['all_matched']}/{a['all_n']} 행 일치. 불일치 키는 k5_reproduction에 기록.")
    return reconstructed, text



PUNCT_EXCL = re.compile(r"[!！]")
PUNCT_QUEST = re.compile(r"[?？]")
EMOTICON = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF]|[ㅋㅎㅠㅜ]{2,}|[:;=][-^]?[)DPp(]|[♥♡]")
REPEATED = re.compile(r"([^\s])\1{2,}", re.IGNORECASE)
HANGUL = re.compile(r"[가-힣ㄱ-ㅎㅏ-ㅣ]")
LATIN = re.compile(r"[A-Za-z]")
KANA = re.compile(r"[ぁ-ゟ゠-ヿ]")
LEX_RE = {key: re.compile("|".join(re.escape(w) for w in terms), re.IGNORECASE)
          for key, terms in LEXICONS.items()}
FEATURE_A = ["root_ttr","mean_tokens","exclamation_share","question_share","emoticon_share","repeated_share",
             "hangul_char_share","latin_char_share","kana_char_share","char_ngram_root_ttr"]
FEATURE_B = list(LEXICONS)
MODEL_SPECS = [(name, ()) for name in STAGES]
MODEL_SPECS += [(base+"+NLP-"+f, (f,)) for base in ("M1", "M3") for f in "ABCD"]
MODEL_SPECS.append(("M3+NLP-ALL", tuple("ABCD")))


def document_features(clean, raw):
    words = Counter()
    features = set()
    char_types = set()
    char_total = 0
    char_counts = np.zeros(4)
    lex = np.zeros(len(LEX_RE))
    for line in clean:
        tokens = line.casefold().split()
        words.update(tokens)
        features.update(tokens)
        features.update(a+" "+b for a, b in zip(tokens, tokens[1:]))
        for token in tokens:
            for j in (2, 3):
                count = max(0, len(token)-j+1)
                char_total += count
                char_types.update(token[i:i+j] for i in range(count))
        char_counts += (len("".join(tokens)), len(HANGUL.findall(line)), len(LATIN.findall(line)), len(KANA.findall(line)))
        lex += [bool(exp.search(line)) for exp in LEX_RE.values()]
    count = sum(words.values())
    supported = [r for r in raw if r is not None]
    marks = [np.mean([bool(exp.search(r)) for r in supported]) if supported else np.nan
             for exp in (PUNCT_EXCL, PUNCT_QUEST, EMOTICON, REPEATED)]
    shares = char_counts[1:] / char_counts[0] if char_counts[0] else [np.nan]*3
    a = [len(words)/math.sqrt(count) if count else np.nan, count/len(clean) if clean else np.nan,
         *marks, *shares, len(char_types)/math.sqrt(char_total) if char_total else np.nan]
    b = lex/len(clean) if clean else np.full(len(lex), np.nan)
    return np.asarray(a), b, tuple(sorted(features)), words


def identity(doc):
    return doc


def vectorizer():
    # Documents contain within-comment unigram/bigram presence, never across adjacent comments.
    return TfidfVectorizer(analyzer=identity, lowercase=False, binary=True, min_df=2,
                           max_features=3500, norm="l2", dtype=np.float64)


def merge_views(audio, live):
    return np.column_stack([audio, live, live-audio])


class TextDesigns:
    def __init__(self, d, common, text, y, m):
        self.d = d.iloc[common].reset_index(drop=True)
        self.y = y[common]
        self.groups = self.d.artist_id.to_numpy()
        self.m = m
        self.docs, self.words, fixed_a, fixed_b = [], [], [], []
        for i in common:
            ap, bp, fp, wp = [], [], [], []
            for clean, raw in text[i]:
                a, b, f, w = document_features(clean, raw)
                ap.append(a); bp.append(b); fp.append(f); wp.append(w)
            self.docs.append(fp); self.words.append(wp)
            fixed_a.append(np.r_[ap[0], ap[1], ap[1]-ap[0]])
            fixed_b.append(np.r_[bp[0], bp[1], bp[1]-bp[0]])
        self.fixed = {"A": np.asarray(fixed_a), "B": np.asarray(fixed_b)}
        self.numeric = {k: self.d[cols].to_numpy(float) for k,cols in STAGES.items()}
        self.base_cache = {}
        m["nlp_design"] = {
            "A": FEATURE_A, "B": FEATURE_B, "modalities": "음원, 라이브, 라이브에서 음원을 뺀 차이",
            "raw_marks": "동일 출연·매체에서 정제 문자열별 대기열로 원문을 일대일 연결. 정제 후 남은 댓글 중 연결 가능한 원문을 분모로 사용. 원문 구두점 자체는 벡터 학습에 투입하지 않음.",
            "char_scripts": "정제 비공백 문자 분모. 한글·영문·일본어 가나 비율. 한자만으로 언어를 판정하지 않음.",
            "expression_patterns": [r.pattern for r in (PUNCT_EXCL,PUNCT_QUEST,EMOTICON,REPEATED)],
            "C": "단어 1·2그램 문서 출현 여부, min_df=2, max_features=3500, L2 TF-IDF. 두 매체를 한 어휘 공간에서 적합. SVD 5축, NMF 5개 행별 합 1 비중, 음원·라이브 코사인 거리.",
            "D": "매체별로 별도 TF-IDF와 L2 로지스틱 C=1, 다항 나이브 베이즈 alpha=1. 각 분류기의 두 매체 점수와 차이 6개.",
            "validation": "바깥 학습·시험을 분리. 메타 설정 선택의 내부 검증에서도 변환을 다시 적합. 각 메타 학습 세트의 D점수는 그 안의 별도 아티스트 3분할 OOF, 검증·시험은 해당 학습 세트 전체 적합.",
            "description_only": "평가 종료 후 전체 444건의 정답을 사용하지 않고 별도 적합한 NMF 및 단어 빈도 대조. 평가 피처/어휘 선택에는 미사용.",
            "grids": {LR: list(GRIDS[LR]), RF: list(GRIDS[RF])}, "forest_trees":64, "min_samples_leaf":4}

    def documents(self, rows, medium=None):
        if medium is None:
            return [self.docs[i][j] for i in rows for j in (0,1)]
        return [self.docs[i][medium] for i in rows]

    @staticmethod
    def nmf():
        return NMF(n_components=5, init="nndsvda", max_iter=500, tol=0.001, random_state=SEED)

    def latent(self, train, test):
        vec = vectorizer()
        fit = vec.fit_transform(self.documents(train))
        val = vec.transform(self.documents(test))
        svd = TruncatedSVD(n_components=5, random_state=SEED).fit(fit)
        nmf = self.nmf().fit(fit)
        def transform(mat):
            scores = svd.transform(mat)
            weights = nmf.transform(mat)
            sums = weights.sum(axis=1, keepdims=True)
            weights = np.divide(weights, sums, out=np.zeros_like(weights), where=sums>0)
            a, b = mat[0::2], mat[1::2]
            similarity = np.asarray(a.multiply(b).sum(axis=1)).ravel()
            valid = (a.getnnz(axis=1)>0) & (b.getnnz(axis=1)>0)
            dist = np.where(valid, 1-np.clip(similarity, -1, 1), np.nan)
            paired = np.column_stack([scores, weights])
            return np.column_stack([merge_views(paired[0::2],paired[1::2]),dist])
        return transform(fit), transform(val)

    def base_scores(self, train, test):
        key = tuple(train), tuple(test)
        if key in self.base_cache:
            return self.base_cache[key]
        outputs = []
        for medium in (0,1):
            vec = vectorizer()
            x = vec.fit_transform(self.documents(train, medium))
            z = vec.transform(self.documents(test, medium))
            preds = []
            for learner in [classifier(LR, 1), MultinomialNB(alpha=1.)]:
                learner.fit(x, self.y[train])
                preds.append(learner.predict_proba(z)[:,1])
            outputs.append(np.column_stack(preds))
        result = merge_views(*outputs)
        self.base_cache[key] = result
        return result

    def blocks(self, train, test):
        tr_block = {k: v[train] for k,v in {**self.numeric,**self.fixed}.items()}
        te_block = {k: v[test] for k,v in {**self.numeric,**self.fixed}.items()}
        tr_block["C"], te_block["C"] = self.latent(train, test)
        cross = np.full((len(self.y),6), np.nan)
        for a,b in splits(train, self.y, self.groups):
            cross[b] = self.base_scores(a,b)
        assert np.isfinite(cross[train]).all()
        tr_block["D"] = cross[train]
        te_block["D"] = self.base_scores(train,test)
        return tr_block, te_block, self.y[train], self.y[test]

    def descriptive_terms(self):
        ids = np.arange(len(self.y))
        vec = vectorizer()
        x = vec.fit_transform(self.documents(ids))
        nmf = self.nmf().fit(x)
        terms = vec.get_feature_names_out()
        rows = []
        for topic, weights in enumerate(nmf.components_, start=1):
            for rank, j in enumerate(np.argsort(-weights, kind="stable")[:10], start=1):
                rows.append(dict(kind="nmf_topic", topic=topic, rank=rank, term=terms[j], score=weights[j],
                                 basis="full_444_description_only", measure="NMF component loading"))
        dfs = Counter()
        means = [Counter(),Counter()]
        for pair in self.words:
            for mode,w in enumerate(pair):
                total = sum(w.values())
                dfs.update(w.keys())
                if total:
                    means[mode].update({key:n/total for key,n in w.items()})
        ranks = [(float(means[1][t]-means[0][t])/len(ids),t) for t,df in dfs.items() if df>=2]
        for rank,(diff,word) in enumerate(sorted(ranks,key=lambda r:(-r[0],r[1]))[:20], start=1):
            rows.append(dict(kind="live_minus_audio_unigram", rank=rank, term=word, score=diff,
                             audio_mean_share=means[0][word]/len(ids), live_mean_share=means[1][word]/len(ids),
                             basis="full_444_description_only",measure="mean within-appearance relative token frequency difference"))
        write_csv(rows, FILES[1])


def nlp_experiment(d, common, tags, baseline, text, m):
    design = TextDesigns(d, common, text, label(d), m)
    y, groups = design.y, design.groups
    allrows = np.arange(len(y))
    plans = fold_plans(allrows, tags[common])
    results = {(model,alg):np.full(len(y),np.nan) for model,_ in MODEL_SPECS for alg in GRIDS}
    chosen = {key:[] for key in results}
    for j,(tr,te) in enumerate(plans):
        print(f"Text fold {j+1}/5: constructing nested group features",flush=True)
        outer = design.blocks(tr,te)
        inner = [design.blocks(a,b) for a,b in splits(tr,y,groups)]
        for model,features in MODEL_SPECS:
            names = (model.split("+")[0], *features)
            def build(block):
                t,v,yt,yv = block
                xt,xv = scale_pair(np.column_stack([t[n] for n in names]),np.column_stack([v[n] for n in names]))
                return xt,yt,xv,yv
            parts = [build(block) for block in inner]
            final = build(outer)[:3]
            for alg in GRIDS:
                pp,par = choose_predict(parts,final,alg)
                results[model,alg][te] = pp
                chosen[model,alg].append(par)
        design.base_cache.clear()
    weights = bootstrap_weights(groups)
    rows = []
    for (model,alg),p in results.items():
        assert np.isfinite(p).all()
        if model in STAGES and alg==LR:
            assert np.allclose(baseline[model][common],p,rtol=1e-8,atol=1e-9)
        ref = {name.lower():results[name,alg] for name in ("M1","M3")}
        metrics = metric_row(y,groups,p,ref,weights)
        rows.append(dict(model_id=model,algorithm=alg,**metrics,
                         selected_parameters=json.dumps(chosen[model,alg]),comparison="same_algorithm_same_444"))
    write_csv(rows, FILES[0])
    design.descriptive_terms()
    augmented = [r for r in rows if "+" in r["model_id"]]
    best = max(augmented,key=lambda r:r["ap"])
    best_lr = max((r for r in augmented if r["algorithm"]==LR),key=lambda r:r["ap"])
    m["stage_selection"] = {"best_augmented_all": [best["model_id"], best["algorithm"]],
                            "best_augmented_primary": [best_lr["model_id"], best_lr["algorithm"]],
                            "criterion": "사전 지정한 확장군 중 444건 OOF AP 최대. 같은 자료에서 고른 사후 탐색 모델로, 구간 CI는 선택을 보정하지 않음."}
    return results



def k_experiment(frames, d, common, tags, m):
    rows = []
    reference = frames[5]
    y5 = label(reference)
    mask5 = reference.complete & reference[GAPS].notna().all(axis=1)
    groups = d.artist_id.to_numpy()
    stage_share = None
    for k,frame in frames.items():
        print(f"Video bundle K={k}",flush=True)
        y = label(frame)
        mask = frame.complete & frame[GAPS].notna().all(axis=1)
        ids = np.flatnonzero(mask)
        common_pair = np.flatnonzero(mask & mask5)
        full_pair = np.flatnonzero(frame.complete & reference.complete)
        info = dict(k=k, n_complete=int(frame.complete.sum()), n_common=len(ids),
                    n_pos_complete=int(y[frame.complete].sum()), n_pos_common=int(y[ids].sum()),
                    n_paired_common=len(common_pair), changed_y_vs5_common=int((y[common_pair]!=y5[common_pair]).sum()),
                    n_paired_complete=len(full_pair), changed_y_vs5_complete=int((y[full_pair]!=y5[full_pair]).sum()),
                    n_common_with_fewer_k=int((frame.loc[mask,"n_audio_actual"]<k).sum()))
        plans = fold_plans(ids,tags)
        oof = {}
        for model,cols in STAGES.items():
            p, choices = numeric_oof(frame[cols].to_numpy(float),y,groups,plans)
            oof[model] = p[ids], choices
        w = bootstrap_weights(groups[ids])
        for model,(pr, choices) in oof.items():
            metrics = metric_row(y[ids],groups[ids],pr,{"m1":oof["M1"][0],"m3":oof["M3"][0]},w)
            rows.append(dict(record_type="bundle",model_id=model,algorithm=LR,**info,**metrics,
                             selected_parameters=json.dumps(choices)))
        if k==5:
            for model, expected in LOCKED.items():
                ap = average_precision_score(y[ids],oof[model][0])
                m["k5_reproduction"][model+"_reconstructed_ap"] = float(ap)
            xx = np.column_stack([frame[M1].to_numpy(float),frame.top1_video_comment_share])
            stage_share = numeric_oof(xx,y,groups,fold_plans(common,tags))[0][common]
        if k == 1:
            continue
        share = frame.top1_video_comment_share.to_numpy(float)
        subset = np.flatnonzero(mask & frame.n_audio_actual.ge(k) & frame.observed_pre_comments.gt(0))
        plan_share = fold_plans(subset,tags)
        bs = bootstrap_weights(groups[subset])
        sources = {"LogVolume":np.log1p(frame.observed_pre_comments.to_numpy(float))[:,None],
                   "M1":frame[M1].to_numpy(float)}
        for name,base in sources.items():
            p0,c0 = numeric_oof(base,y,groups,plan_share)
            p1,c1 = numeric_oof(np.column_stack([base,share]),y,groups,plan_share)
            for mid,pp,cp in [(name,p0,c0),(name+"+share",p1,c1)]:
                met = metric_row(y[subset],groups[subset],pp[subset],{"without_share":p0[subset]},bs)
                rows.append(dict(record_type="concentration",model_id=mid,algorithm=LR,**info,**met,
                                 reference_model=name,selected_parameters=json.dumps(cp),
                                 mean_top1_video_comment_share=float(share[subset].mean()),
                                 n_excluded_zero_comments=int((mask & frame.n_audio_actual.ge(k) & frame.observed_pre_comments.eq(0)).sum())))
    write_csv(rows, FILES[2])
    return stage_share


def standardized_stage_contrast(y, p, reference, groups, festival, stage):
    # Normalize every festival to the same mass within each tier, including in each cluster bootstrap draw.
    eligible = np.isin(festival,FESTS) & np.isin(stage,["main_prime","sub_general"])
    yy, pp, rr, gg, ff, ss = (v[eligible] for v in (y,p,reference,groups,festival,stage))
    w = np.vstack([np.ones(len(yy)),bootstrap_weights(gg)])
    by_stage, counts = {}, {}
    for tier in ("main_prime","sub_general"):
        mask = ss==tier
        wt = w[:,mask].copy()
        keep = np.ones(len(w),dtype=bool)
        for fest in FESTS:
            choose = ff[mask]==fest
            mass = wt[:,choose].sum(axis=1,keepdims=True)
            keep &= mass[:,0]>0
            wt[:,choose] = np.divide(wt[:,choose],mass,out=np.zeros_like(wt[:,choose]),where=mass>0)
        _, model = estimates(yy[mask],pp[mask],wt)
        _, base = estimates(yy[mask],rr[mask],wt)
        values = [model[0],model[1],model[0]-base[0]]
        for x in values:
            x[~keep] = np.nan
        by_stage[tier] = values
        counts[tier] = (int(mask.sum()),int(yy[mask].sum()))
    row = {"n_eval":len(yy),"n_pos":int(yy.sum()),"n_artists":len(set(gg)),
           "n_main":counts["main_prime"][0],"n_pos_main":counts["main_prime"][1],
           "n_sub":counts["sub_general"][0],"n_pos_sub":counts["sub_general"][1],
           "low_power":min(counts[t][1] for t in counts)<10,
           "warning":"한 등급의 양성 10건 미만. 축제별 동등 가중, 평가 지표 차이의 탐색적 구간."}
    for i,col in enumerate(("ap","auc","increment_vs_m1")):
        contrast = by_stage["main_prime"][i]-by_stage["sub_general"][i]
        add_metric(row,"delta_"+col+"_main_minus_sub",contrast[0],contrast[1:])
    return row


def stage_experiment(d, common, predictions, stage_share, m):
    sample = d.iloc[common]
    y, groups, stage, fest = label(sample), sample.artist_id.to_numpy(), sample.stage_tier.to_numpy(), sample.festival_id.to_numpy()
    check_lineup = table("01_lineups_2026_master.csv").set_index(KEY).loc[pd.MultiIndex.from_frame(sample[KEY]),"stage_tier"]
    assert np.array_equal(check_lineup.to_numpy(),stage)
    assert set(fest[stage=="main_prime"]) == set(FESTS)
    counts = sample.assign(_y=y).groupby("stage_tier")._y.agg(["size","sum"])
    m["stage_counts"] = {k:{"n":int(row["size"]),"pos":int(row["sum"])} for k,row in counts.iterrows()}
    m["stage_counts"]["non_headliner_all"] = {"n":int((stage!="headliner").sum()),"pos":int(y[stage!="headliner"].sum())}
    m["main_prime_festivals"] = list(FESTS)
    candidates = {(name,LR):predictions[name,LR] for name in STAGES}
    for label_key in ("best_augmented_all","best_augmented_primary"):
        key = tuple(m["stage_selection"][label_key])
        candidates[key] = predictions[key]
    candidates["M1+share",LR] = stage_share
    slices = [(t,"all",stage==t) for t in ("headliner","main_prime","sub_general")]
    slices.append(("non_headliner_all","all",stage!="headliner"))
    for f in ("three_festival_pool",*FESTS):
        in_fest = np.isin(fest,FESTS) if f=="three_festival_pool" else fest==f
        slices.extend([(t,f,in_fest&(stage==t)) for t in ("main_prime","sub_general")])
    rows = []
    for (name,alg),p in candidates.items():
        for tier,which,mask in slices:
            ref = {"m1":predictions["M1",LR][mask],"m1_same_algorithm":predictions["M1",alg][mask]}
            met = metric_row(y[mask],groups[mask],p[mask],ref)
            rows.append(dict(record_type="stage_metrics",stage_tier=tier,festival_scope=which,model_id=name,
                             algorithm=alg,**met,reference_model="M1 LogisticRegression",
                             exploratory_selection="+" in name and name!="M1+share"))
        contrast = standardized_stage_contrast(y,p,predictions["M1",LR],groups,fest,stage)
        rows.append(dict(record_type="three_fest_standardized_contrast",stage_tier="main_prime_minus_sub_general",
                         festival_scope="three_festival_equal_weight",model_id=name,algorithm=alg,**contrast,
                         reference_model="M1 LogisticRegression"))
    write_csv(rows,FILES[3])



def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as fp:
        for part in iter(lambda:fp.read(1024*1024),b""):
            sha.update(part)
    return sha.hexdigest()


def compute_all(d, common, tags, baseline, m):
    m["warnings"] = []
    m["status"] = "running"
    m["source_sha256"] = {name:digest(BASE/name) for name in (
        "04_modeling_dataset_2026.csv","04_pre_t0_text_corpus.jsonl.gz","01_lineups_2026_master.csv",
        "02_videos_curated.csv","comment_lake/audio_comments.jsonl","comment_lake/live_comments.jsonl",
        "comment_lake/phase3_progress.json","build_phase4_dataset.py","evidence_20261208/phase5/src/run_phase5_all.py")}
    m["report_source_sha256"] = digest(BASE.parents[1]/"outbox"/"ML"/"ML_FINAL_REPORT_60221030_20261208.md")
    write_manifest(m)
    print("Rebuilding audio windows and matching pre-decision original text",flush=True)
    frames,text = video_and_corpus(d,common,m)
    write_manifest(m)
    share = k_experiment(frames,d,common,tags,m)
    write_manifest(m)
    models = nlp_experiment(d,common,tags,baseline,text,m)
    stage_experiment(d,common,models,share,m)
    m["csv_sha256"] = {name:digest(OUTPUT/name) for name in FILES}
    m["status"] = "computed"
    write_manifest(m)
    print("Complete CSVs:",m["csv_sha256"],flush=True)



def cell(value, digits=3):
    return f"{value:.{digits}f}" if np.isfinite(value) else "산출 불가"


def ci(row, col, digits=3, signed=False):
    def one(value):
        if not np.isfinite(value):
            return "산출 불가"
        return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"
    val, lo, hi = (row[c] for c in (col,col+"_ci_low",col+"_ci_high"))
    if not np.isfinite(val):
        return "산출 불가"
    return f"{one(val)} [{one(lo)}, {one(hi)}]"


def md_table(headers, body):
    return "\n".join("| "+" | ".join(map(str,row))+" |" for row in [headers,["---"]*len(headers),*body])


def ci_statement(row, col):
    lo, hi = row[col+"_ci_low"], row[col+"_ci_high"]
    if not np.isfinite(lo) or not np.isfinite(hi):
        return "구간을 추정할 수 없다"
    if lo<=0<=hi:
        return "구간이 0을 포함한다"
    return "구간 전체가 0보다 "+("높다" if lo>0 else "낮다")


def report_from_tables(m):
    nlp, topics, video, stages = [pd.read_csv(OUTPUT/f,encoding="utf-8-sig") for f in FILES]
    gate_info = m["gate"]
    alg_name = {LR:"로지스틱 회귀",RF:"랜덤포리스트"}
    indexed = nlp.set_index(["model_id","algorithm"])
    bestname,bestalg = m["stage_selection"]["best_augmented_all"]
    lrname,_ = m["stage_selection"]["best_augmented_primary"]
    best = indexed.loc[(bestname,bestalg)]
    primary = indexed.loc[(lrname,LR)]
    bundles = video[video.record_type.eq("bundle")]
    by_k = bundles.set_index(["k","model_id"])
    conc = video[video.record_type.eq("concentration") & video.model_id.str.endswith("+share")].copy()
    sub = stages[stages.record_type.eq("stage_metrics")]
    stageall = sub[sub.festival_scope.eq("all")]
    main = stageall[stageall.stage_tier.eq("main_prime")].set_index(["model_id","algorithm"])
    head = stageall[stageall.stage_tier.eq("headliner")].iloc[0]
    ref3 = main.loc[("M3",LR)]
    res = []
    emit = res.append
    emit("# 보완 ③ 검토 피드백 반영 확장 검증")
    emit("## 기존 확정 결과(고정)")
    fixed = [indexed.loc[(mname,LR)] for mname in STAGES]
    emit(f"기존 연구의 질문은 {TARGET}을 미리 선별할 수 있는가였다. 같은 아티스트의 출연을 함께 가린 평가에서 얻은 세 모델의 평균정밀도는 "
         + " → ".join(f"{r.ap:.6f}" for r in fixed)
         +f"로 재현됐다. 공통 출연 {int(fixed[0].n_eval)}건 중 정답 1은 {int(fixed[0].n_pos)}건이며 기저 평균정밀도는 {fixed[0].base_ap:.5f}다. "
         +"H1~H3 미지지, H4는 인기순 대비 비반복 후보 자리 확대에 한정한 제한적 지지라는 본연구의 판정이다. "
         +"근거는 01_nlp_expansion_metrics.csv의 model_id, algorithm, n_eval, n_pos, base_ap, ap와 원보고서 요약의 가설 판정이다.")
    emit("## 이번 확장 검증 결과(신규)")
    emit(f"검토자님 총평①과 C9·C10에 따라 같은 원자료를 다른 텍스트 표현, 음원 영상 개수, 무대 편성 집단에서 확인했다. "
         f"주 분석의 텍스트 확장 중 {lrname}의 평균정밀도가 {primary.ap:.5f}로 가장 높았다. 활동·무대 정보만 쓴 모델 1과의 차이는 "
         f"{ci(primary,'delta_ap_vs_m1',4,True)}이며 {ci_statement(primary,'delta_ap_vs_m1')}. "
         f"이 값은 시도한 조합 중 관측 최대값이며, 최대값을 고른 과정까지 보정한 구간은 아니다. "
         +"근거는 01_nlp_expansion_metrics.csv의 model_id, algorithm, ap, delta_ap_vs_m1, delta_ap_vs_m1_ci_low, delta_ap_vs_m1_ci_high다.")
    emit("### 읽는 방법")
    emit(f"분석 단위는 한 팀의 한 축제 출연이다. 첫 라인업 발표 28일 전을 예측 기준일로 정하고 그날보다 전에 작성된 댓글과 활동·무대 정보를 입력으로 사용했다.\n\n정답은 {TARGET}의 관측 여부다. "
         "동일한 고정 영상에서 평시 창과 발표·공연 직후 창의 고유 작성자 수를 비교한다. 발표와 공연 중 더 큰 값이 평시보다 최소 3명 늘고, "
         "양쪽 인원에 1을 더한 비율이 1.5배 이상일 때 정답은 1이다. 완전 관측이면서 조건을 충족하지 않으면 0, 관측이 불완전하면 결측이다. "
         "정답 정의의 근거는 04_modeling_dataset_2026.csv의 u_pre_28d, u_ann_28d_prorated, u_post_28d, audio_obs_complete_for_28d와 원보고서 04절이다.")
    emit(f"평균정밀도(AP)는 점수가 높은 쪽에 정답 1이 얼마나 모이는지 평가한다. ROC-AUC는 정답 1인 출연의 점수가 정답 0인 출연보다 높을 가능성을 나타내며 동점은 절반으로 센다. "
         f"각 아티스트는 하나의 바깥 평가 분할에만 들어간다.\n\n표의 95% 구간은 아티스트를 {m['bootstrap_repetitions']:,}회 복원 재표집한 결과이며, 두 모델의 차이는 같은 표본끼리 짝지었다. "
         "한 집단에서 정답 1이 없으면 AP와 ROC-AUC를 산출 불가로 표시했다. 부트스트랩에서 계산 가능한 횟수와 구간 폭도 CSV에 남겼다. "
         "근거는 00_PROF_EXT_MANIFEST.json의 seeds, gate.folds, bootstrap_repetitions 및 각 결과표의 n_pos, ap_ci_width, ap_valid_boot, roc_auc_valid_boot다.")
    emit("## 실험 1 · 총평①에 대한 답")
    emit(f"모델 1(M1)은 과거 활동 규모·이력과 {TIER}을 사용한다. 모델 2(M2)는 음원 댓글 작성 빈도와 댓글 정보량(정제 글자 수 중앙값)을 추가한다. "
         "모델 3(M3)은 두 매체의 댓글 정보량 비율과 ‘음원 대비 공연 관련 어휘 언급률 차이’를 추가한다. 각 모델에 다음 텍스트 표현을 붙여 기존 지표에 없던 정보를 제공하는지 비교했다.")
    emit(md_table(["피처군","댓글에서 구한 값","검증하려는 설명"],[
        ["NLP-A","토큰 종류 수를 토큰 수의 제곱근으로 나눈 값, 댓글당 토큰 수, 문장부호·이모티콘·문자 반복 비율, 문자권 비율, 문자 조합 다양성","같은 분량의 댓글도 표현의 다양성과 방식이 다를 수 있다."],
        ["NLP-B","찬사·감동, 최초 발견을 시사하는 표현, 연주·음악의 구체성, 비판 표현을 각각 포함한 댓글 비율","주제를 언급한 이유가 다를 수 있다. 같은 댓글이 여러 축에 해당할 수 있다."],
        ["NLP-C","여러 문서에 흔한 어휘의 비중을 낮춘 TF-IDF, 잠재의미 5축, 음수가 없는 행렬분해로 얻은 토픽 5개의 상대 비중, 음원·라이브 문서의 코사인 거리","직접 정한 단어 밖에서도 어떤 이야기가 함께 등장하고 두 매체의 논의가 얼마나 다른지 확인한다."],
        ["NLP-D","음원과 라이브 텍스트를 별도로 읽은 로지스틱 회귀와 다항 나이브 베이즈의 점수 및 매체 간 차이","원문에서 직접 계산한 점수가 활동·무대 입력에 정보를 더하는지 확인한다."]]))
    match = m["raw_alignment"]
    emit(f"분석에는 원 코퍼스에서 정제 후 남은 댓글을 사용했다. 구두점과 그림문자는 정제 과정에서 사라지므로 같은 출연·매체의 사전 원문을 일대일로 연결했다. "
         f"음원은 {match['audio_matched']:,}/{match['audio_corpus']:,}개, 라이브는 {match['live_matched']:,}/{match['live_corpus']:,}개가 연결됐다. "
         "이 수치는 출연별 출현 횟수여서 동일 댓글이 다른 축제에서 다시 포함될 수 있다. 정제 단계에서 통째로 탈락한 그림문자 전용 댓글은 이 분모에서 빠진다. "
         "근거는 00_PROF_EXT_MANIFEST.json의 raw_alignment, tokenization, lexicons, nlp_design이다.")
    emit("한 아티스트의 댓글 문체를 학습한 뒤 같은 아티스트의 다른 출연으로 시험하면 성능을 과대평가할 수 있다. "
         "따라서 바깥 시험 아티스트를 가리고, 어휘·토픽·결측 대치·표준화와 모형 설정은 학습 쪽에서만 결정했다. "
         "직접 분류기 점수를 새 입력으로 쓸 때도, 학습 행의 점수는 그 아티스트를 보지 않은 안쪽 분류기가 산출했다. "
         "전체 자료에서 만든 대표 단어·토픽은 평가가 끝난 뒤 설명에만 사용했다. 근거는 00_PROF_EXT_MANIFEST.json의 nlp_design.validation, nlp_design.description_only다.")
    emit("**로지스틱 회귀 전체 비교.** 대괄호는 아티스트 재표집 95% 구간이다. 근거는 01_nlp_expansion_metrics.csv의 model_id, algorithm, n_eval, n_pos, ap, roc_auc, delta_ap_vs_m1, delta_ap_vs_m3와 각 지표의 _ci_low, _ci_high 열이다.")
    emit(md_table(["모델","정답 1/평가","AP [95% 구간]","ROC-AUC","AP 차이 대 M1 [95% 구간]","AP 차이 대 M3 [95% 구간]"],[
        [name,f"{int(r.n_pos)}/{int(r.n_eval)}",ci(r,"ap"),cell(r.roc_auc),
         ci(r,"delta_ap_vs_m1",3,True),ci(r,"delta_ap_vs_m3",3,True)]
        for name,_ in MODEL_SPECS for r in [indexed.loc[(name,LR)]]]))
    emit("**보조 모형 전체 비교.** 랜덤포리스트에서는 같은 알고리즘의 M1·M3를 기준으로 차이를 계산했다. 근거는 01_nlp_expansion_metrics.csv의 algorithm, model_id, ap, roc_auc, delta_ap_vs_m1, delta_ap_vs_m3 및 해당 구간 열이다.")
    emit(md_table(["모델","AP [95% 구간]","ROC-AUC","AP 차이 대 M1 [95% 구간]","AP 차이 대 M3 [95% 구간]"],[
        [name,ci(r,"ap"),cell(r.roc_auc),ci(r,"delta_ap_vs_m1",3,True),ci(r,"delta_ap_vs_m3",3,True)]
        for name,_ in MODEL_SPECS for r in [indexed.loc[(name,RF)]]]))
    term = topics[topics.kind.eq("live_minus_audio_unigram")].sort_values("rank")
    topic = topics[topics.kind.eq("nmf_topic")]
    example = ", ".join(term.term.astype(str).head(5))
    emit(f"전체 자료의 설명용 비교에서 라이브 쪽 상대 빈도가 높은 단어의 첫 다섯 항목은 ‘{example}’였다. 각 출연에서 단어 출현 수를 해당 매체 전체 토큰 수로 나눈 뒤 출연별로 평균했다. "
         f"토픽별 대표 표현 {len(topic)}개와 라이브 쪽 특징어 {len(term)}개는 02_nlp_top_terms_and_topics.csv의 kind, topic, rank, term, score, audio_mean_share, live_mean_share에 수록했다. "
         "특징어에는 아티스트명·언어 구성의 영향이 남을 수 있다. 이 표는 정답을 사용하지 않는다.")
    extensions = nlp[nlp.model_id.str.contains("+",regex=False)]
    ci_above = sum(r["delta_ap_vs_"+r.model_id[:2].lower()+"_ci_low"]>0 for _,r in extensions.iterrows())
    emit(f"각 확장 모형을 같은 알고리즘과 같은 출발 모형에 비교했을 때 AP 차이의 95% 구간 전체가 양수인 경우는 {ci_above}/{len(extensions)}개였다. "
         +"텍스트 표현을 넓히는 것만으로 기존 입력을 일관되게 능가한다는 근거는 이번 평가에서 제한적이다. "
         +"근거는 01_nlp_expansion_metrics.csv의 algorithm, model_id, delta_ap_vs_m1_ci_low, delta_ap_vs_m3_ci_low다.")
    emit(f"**총평①.** 두 알고리즘을 통틀어 가장 큰 관측 AP는 {bestname}·{alg_name[bestalg]}의 {best.ap:.5f}였다. "
         f"같은 알고리즘의 M1 대비 차이는 {ci(best,'delta_ap_vs_m1',4,True)}이며 {ci_statement(best,'delta_ap_vs_m1')}. "
         "어떤 표현이 유망한지와 그 표현이 다음 시즌에서도 우수한지는 별도의 판단이다. "
         "근거는 01_nlp_expansion_metrics.csv의 algorithm, model_id, ap, delta_ap_vs_m1 및 해당 구간 열이다.")
    emit("## 실험 2A · C9와 C10의 영상 수 질문")
    anchor = by_k.loc[(5,"M3")]
    audit = m["k5_reproduction"]
    emit(f"기존 설정은 음원 최대 5편, 라이브 최대 3편이다. 같은 팀 안에서 예측일 전 공개·수집 성공 영상을 원래 기준으로 정렬했다. "
         "음원은 공식성 점수 기준을 충족하는 영상을 우선하고, 수집 당시 댓글 수와 조회 수 순으로 골랐다. 이 수집일 정렬에는 회고적 정보가 남는다.\n\n"
         "음원만 1·2·3·5편으로 바꾸고, 요청한 수보다 적으면 확보한 영상을 모두 사용했다. 라이브는 최대 3편을 유지하고 선택한 음원에 맞춰 모델 3의 두 매체 차이를 다시 계산했다. "
         "근거는 00_PROF_EXT_MANIFEST.json의 k_protocol 및 build_phase4_dataset.py의 sel_aud, sel_liv, official_score, comment_count, view_count다.")
    emit(f"같은 영상·댓글 번호의 중복을 제거했다. 음원에서 {m['deduplication']['audio_removed']}건이 제거됐다. "
         +"원래 5편 조건에서 평시·발표 후·공연 후 고유 작성자 수와 정답을 원자료에 대조한 일치 건수는 각각 "
         +", ".join(f"{audit[col]['all_matched']}/{audit[col]['all_n']}" for col in ["u_pre_28d","u_ann_28d_prorated","u_post_28d","y"])+
         "였다. 전체 행의 계산값 일치를 검산했고 성능 평가에는 완전 관측 출연만 사용했다. 근거는 00_PROF_EXT_MANIFEST.json의 deduplication 및 k5_reproduction이다.")
    emit("**영상 수에 따른 관측 범위와 선별력.** 정답 변경 분모는 해당 K와 5편 조건이 모두 완전 관측이고 두 매체 지표가 존재하는 같은 출연이다. 근거는 03_video_k_sensitivity.csv의 record_type=bundle, k, n_complete, n_common, n_common_with_fewer_k, n_pos, n_paired_common, changed_y_vs5_common, model_id, ap, roc_auc 및 구간 열이다.")
    emit(md_table(["음원 최대","완전 관측","공통 평가(정답 1)","K편 미만 포함","5편 대비 정답 변경/공통 짝","M1 AP","M2 AP","M3 AP [95% 구간]","M3 ROC-AUC [95% 구간]"],[
         [k,int(r.n_complete),f"{int(r.n_common)} ({int(r.n_pos)})",int(r.n_common_with_fewer_k),
          f"{int(r.changed_y_vs5_common)}/{int(r.n_paired_common)}",cell(by_k.loc[(k,"M1")].ap),
          cell(by_k.loc[(k,"M2")].ap),ci(r,"ap"),ci(r,"roc_auc")] for k in KS for r in [by_k.loc[(k,"M3")]]]))
    k3 = by_k.loc[(3,"M3")]
    emit(f"**C9.** 최대 3편에서 5편으로 늘리면 두 조건에 공통인 출연 {int(k3.n_paired_common)}건 중 {int(k3.changed_y_vs5_common)}건에서 관측 정답이 달라졌다. "
         f"모델 3의 AP는 각각 {k3.ap:.5f}와 {anchor.ap:.5f}였지만 평가 가능한 출연 수도 {int(k3.n_eval)}건과 {int(anchor.n_eval)}건으로 달랐다. "
         "영상 수를 바꾸면 모델 입력과 정답의 관측 대상이 함께 바뀐다. 5편은 본연구의 비교 기준으로 유지할 수 있으며, 이 비교로 가장 좋은 편수까지 정할 수는 없다. "
         "근거는 03_video_k_sensitivity.csv의 k, model_id, n_eval, n_pos, ap, n_paired_common, changed_y_vs5_common이다.")
    emit("**대표 영상 쏠림.** 실제로 K편 이상 있고 관측된 사전 댓글이 한 건 이상인 출연에서, 가장 많은 댓글을 받은 영상의 사전 댓글 수를 묶음 전체 사전 댓글 수로 나눴다. "
         "같은 출연에서 사전 댓글 총량의 로그만 사용한 모형과 M1 각각에 이 점유율을 추가했다. 일별 과거 수집 범위가 제한된 영상에서는 관측된 댓글에 대한 점유율이다. "
         "근거는 03_video_k_sensitivity.csv의 record_type=concentration, reference_model, n_eval, n_pos, mean_top1_video_comment_share, delta_ap_vs_without_share, delta_auc_vs_without_share 및 구간 열이다.")
    emit(md_table(["K","기준 모형","정답 1/평가","평균 최대 영상 점유율","점유율 추가 ΔAP [95% 구간]","점유율 추가 ΔROC-AUC [95% 구간]"],[
        [int(r.k),r.reference_model,f"{int(r.n_pos)}/{int(r.n_eval)}",f"{100*r.mean_top1_video_comment_share:.1f}%",
         ci(r,"delta_ap_vs_without_share",3,True),ci(r,"delta_auc_vs_without_share",3,True)] for _,r in conc.iterrows()]))
    positive = int((conc.delta_ap_vs_without_share_ci_low>0).sum())
    negative = int((conc.delta_ap_vs_without_share_ci_high<0).sum())
    emit(f"점유율 추가에서 AP 차이의 구간 전체가 양수인 비교는 {positive}/{len(conc)}개, 음수인 비교는 {negative}/{len(conc)}개였다. "
         "대표 영상으로 댓글이 몰리는 정도와 그 정보가 모형의 순위를 안정적으로 개선하는지는 구분해야 한다. 근거는 03_video_k_sensitivity.csv의 reference_model, delta_ap_vs_without_share_ci_low, delta_ap_vs_without_share_ci_high다.")
    emit("## 실험 2B · C10의 무대 편성 집단 질문")
    emit(f"{TIER}에서 main_prime은 헤드라이너를 제외한 메인 스테이지 편성이다. 실제 공연 순서상 헤드라이너 바로 앞에서 연주했는지는 원자료로 확인할 수 없다. "
         "이 등급은 아시안 팝·뷰티풀 민트 라이프·그랜드 민트에만 기록됐다. 작은 집단에서 다시 학습하면 우연한 결과에 민감해지므로, 전체 공통 출연에서 아티스트를 가려 얻은 예측을 구간별로 나눠 평가했다. "
         "점유율 추가 모델은 전체 공통 출연의 가용 음원을 사용했고, 분모가 0이면 바깥 학습 자료의 중앙값으로 대치했다. "
         "근거는 01_lineups_2026_master.csv의 stage_name, stage_tier, festival_id와 04_stage_tier_subgroups.csv의 stage_tier, festival_scope, record_type이다.")
    main_table = stageall[stageall.stage_tier.eq("main_prime")]
    emit("**헤드라이너 제외 메인 스테이지의 모든 지정 모형.** 차이의 기준은 로지스틱 회귀 M1이다. 근거는 04_stage_tier_subgroups.csv의 model_id, algorithm, n_eval, n_pos, base_ap, ap, roc_auc, delta_ap_vs_m1, delta_ap_vs_m1_ci_width, low_power 및 구간 열이다.")
    emit(md_table(["모델","알고리즘","정답 1/평가","기저 AP","AP [95% 구간]","ROC-AUC","ΔAP 대 M1 [95% 구간]","ΔAP 구간 폭"],[
        [r.model_id,alg_name[r.algorithm],f"{int(r.n_pos)}/{int(r.n_eval)}",cell(r.base_ap),ci(r,"ap"),
         cell(r.roc_auc),ci(r,"delta_ap_vs_m1",3,True),cell(r.delta_ap_vs_m1_ci_width)] for _,r in main_table.iterrows()]))
    emit("**사전 지정한 다른 범위와 같은 축제 비교.** 아래는 모델 3이다. 같은 범위의 나머지 지정 모형은 같은 CSV에 모두 수록했다. 근거는 04_stage_tier_subgroups.csv의 festival_scope, stage_tier, n_pos, n_eval, base_ap, ap, roc_auc, delta_ap_vs_m1, low_power 및 구간 열이다.")
    simple = sub[(sub.model_id=="M3")&(sub.algorithm==LR)]
    emit(md_table(["축제 범위","편성 집단","정답 1/평가","기저 AP","AP [95% 구간]","ROC-AUC","ΔAP 대 M1 [95% 구간]","양성 10건 미만"],[
        [r.festival_scope,r.stage_tier,f"{int(r.n_pos)}/{int(r.n_eval)}",cell(r.base_ap),ci(r,"ap"),
         cell(r.roc_auc),ci(r,"delta_ap_vs_m1",3,True),"주의" if r.low_power else ""] for _,r in simple.iterrows()]))
    standard = stages[(stages.record_type=="three_fest_standardized_contrast")&(stages.model_id=="M3")&(stages.algorithm==LR)].iloc[0]
    rookie = m["stage_counts"]["rookie"]
    emit(f"**C10.** 메인 스테이지의 정답 1은 {int(ref3.n_pos)}/{int(ref3.n_eval)}건이고, M3−M1의 AP 차이는 {ci(ref3,'delta_ap_vs_m1',4,True)}로 {ci_statement(ref3,'delta_ap_vs_m1')}. "
         f"헤드라이너는 {int(head.n_pos)}/{int(head.n_eval)}건이고, 신인 편성 {rookie['pos']}/{rookie['n']}건은 사전 지정대로 비헤드라이너 전체에 포함했다. "
         f"세 축제의 비중을 양쪽 집단에서 각각 동일하게 맞춘 M3의 메인 스테이지−일반 무대 AP 차이는 {ci(standard,'delta_ap_main_minus_sub',4,True)}였다. "
         "각 집단 자체의 정답 비율이 달라 AP 수준 차이는 댓글을 추가한 효과와 구분해야 한다. "
         "근거는 04_stage_tier_subgroups.csv의 n_pos, n_eval, delta_ap_vs_m1, delta_ap_main_minus_sub 및 구간 열, 00_PROF_EXT_MANIFEST.json의 stage_counts다.")
    emit("## 논문에 넣을 때의 주의")
    emit("이 확장 검증은 이미 출연한 팀의 한 시즌을 돌아본 결과다. 댓글 작성일을 제한하더라도 영상 선정에는 수집 당시 누적 수치가, 일부 활동··무대 입력에는 사후 복원이 들어간다. "
         "사전에 지정한 모든 조합을 공개했지만 여러 모형·영상 수·집단을 한꺼번에 비교했고, 제시한 구간은 개별 비교의 구간이다. 전체 자료에서 가장 높은 조합을 선택한 뒤 같은 자료를 나눠 본 분석은 독립 재현으로 간주하기 어렵다.")
    emit("반복 출연은 아티스트 단위로 다시 뽑아 불확실성을 계산했다. 양성 사례가 적으면 일부 재표집에서 지표 자체를 계산하기 어렵고, 같은 축제 안의 공통 변동까지 모두 반영하지 못한다. "
         "단어 규칙은 글쓴이의 실제 의도를 확인해 주지 않는다. 검색·청취·티켓 구매와 출연에 귀속되는 변화는 이 분석에서 측정하지 않았다. "
         "다음 시즌에는 영상 목록과 무대 편성을 판단 당일에 고정하고 같은 표현·집단을 사전 지정해 재현성을 확인할 수 있다.")
    (OUTPUT/REPORT).write_text("\n\n".join(res).replace("활동··무대","활동·무대")+"\n",encoding="utf-8")


def run_extension(d, common, tags, baseline, m):
    try:
        compute_all(d,common,tags,baseline,m)
        report_from_tables(m)
        m["status"] = "complete"
        write_manifest(m)
    except Exception as exc:
        m["status"] = "blocked"
        m["blockers"].append(f"{type(exc).__name__}: {exc}")
        write_manifest(m)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate-only", action="store_true")
    parser.add_argument("--verify-repeat", action="store_true",
                        help="Run the full analysis twice from the original inputs and compare CSV bytes.")
    args = parser.parse_args()
    previous = None
    passes = 2 if args.verify_repeat and not args.gate_only else 1
    with threadpool_limits(limits=1):
        for attempt in range(passes):
            m = manifest()
            m["script_sha256"] = digest(Path(__file__))
            try:
                d = table("04_modeling_dataset_2026.csv")
                common, tags, baseline = gate(d, m)
                if not m["gate"]["passed"]:
                    m["status"] = "blocked_at_gate"
                    write_manifest(m)
                    raise SystemExit(2)
                if args.gate_only:
                    break
                run_extension(d, common, tags, baseline, m)
                if previous is not None:
                    matched = {name: previous[name] == m["csv_sha256"][name] for name in FILES}
                    m["reproducibility"] = {"independent_full_runs": 2, "byte_identical": matched,
                                           "first_run_sha256": previous, "fixed_seed": SEED}
                    if not all(matched.values()):
                        raise RuntimeError("Independent rerun CSV digest mismatch: "+str(matched))
                else:
                    m["reproducibility"] = {"independent_full_runs": 1, "csv_sha256": m["csv_sha256"]}
                previous = dict(m["csv_sha256"])
                write_manifest(m)
            except Exception as exc:
                m["status"] = "blocked"
                detail = f"{type(exc).__name__}: {exc}"
                if detail not in m["blockers"]:
                    m["blockers"].append(detail)
                write_manifest(m)
                raise
