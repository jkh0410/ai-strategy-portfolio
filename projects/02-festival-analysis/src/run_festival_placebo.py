"""Compare each 2026 festival appearance with eligible nonappearance calendars.

Usage: python run_festival_placebo.py --data DATA_DIR --lake COMMENT_LAKE --output RESULT_DIR
Expected source files are listed in FILES. No external API calls are made.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import shutil
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

SEED = 42
DRAWS = 10000
PERIOD = 28
FILES = ("04_modeling_dataset_2026.csv", "01_festivals_2026.csv", "02_videos_curated.csv")
LAKE_FILES = ("audio_comments.jsonl", "phase3_progress.json")
KEY = ["artist_id", "actual_festival"]


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def ordinal(day):
    return date.fromisoformat(day).toordinal()


def iso(day):
    return date.fromordinal(int(day)).isoformat()


def sha(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


@dataclass(frozen=True)
class Schedule:
    baseline: int
    announcement: int
    show: int

    @property
    def starts(self):
        return self.baseline, self.announcement, self.show

    def disjoint(self, other):
        return all(abs(a - b) >= PERIOD for a in self.starts for b in other.starts)

    def separate_episode(self, other):
        return self.show + PERIOD <= other.baseline or other.show + PERIOD <= self.baseline

    def fields(self, prefix):
        return {prefix + k: iso(v) for k, v in zip(("baseline", "announcement", "show"), self.starts)}


def schedule_for(row):
    return Schedule(*(ordinal(row[k]) for k in ("t0_date", "artist_ann_date", "perf_date")))


class Comments:
    def __init__(self, data, lake):
        self.meta = json.loads((lake / LAKE_FILES[1]).read_text(encoding="utf-8-sig"))["audio"]
        self.video_pool = defaultdict(list)
        for row in read_rows(data / FILES[2]):
            if row["role"] == "audio" and self.meta.get(row["video_id"], {}).get("status") == "ok":
                self.video_pool[row["artist_id"]].append(row)
        for pool in self.video_pool.values():
            pool.sort(
                key=lambda r: (
                    int(r["official_score"]) >= 2,
                    int(r["comment_count"] or 0),
                    int(r["view_count"] or 0),
                ),
                reverse=True,
            )
        self.by_video = defaultdict(lambda: defaultdict(set))
        seen = set()
        self.raw_rows = self.duplicates = self.fallback = 0
        with (lake / LAKE_FILES[0]).open(encoding="utf-8-sig") as fp:
            for line in fp:
                row = json.loads(line)
                self.raw_rows += 1
                key = (row["video_id"], row["comment_id"])
                if key in seen:
                    self.duplicates += 1
                    continue
                seen.add(key)
                author = row["author_channel_id"]
                self.fallback += int(author.startswith("disp:"))
                self.by_video[key[0]][ordinal(row["published_date_kst"])].add(author)
        self.count_cache = {}

    def bundle(self, row):
        return [v for v in self.video_pool[row["artist_id"]] if v["publish_date_kst"] < row["t0_date"]][
            :5
        ]

    def history_available(self, bundle, start):
        day = iso(start)
        return all(
            self.meta[v["video_id"]]["stop_date"] <= day
            and (
                not self.meta[v["video_id"]]["hit_page_cap"]
                or (self.meta[v["video_id"]]["oldest_kst"] or "9999") <= day
            )
            for v in bundle
        )

    def counts(self, bundle, schedule):
        vids = tuple(v["video_id"] for v in bundle)
        result = []
        for start in schedule.starts:
            key = (vids, start)
            if key not in self.count_cache:
                authors = set()
                for vid in vids:
                    for day in range(start, start + PERIOD):
                        authors.update(self.by_video[vid].get(day, ()))
                self.count_cache[key] = len(authors)
            result.append(self.count_cache[key])
        return tuple(result)


def measures(counts, prefix):
    base, ann, post = counts
    effective = max(ann, post)

    def label(val):
        return int(val - base >= 3 and 2 * (val + 1) >= 3 * (base + 1))

    return {
        prefix + k: v
        for k, v in dict(
            u_pre=base,
            u_ann=ann,
            u_post=post,
            u_eff=effective,
            delta=effective - base,
            ratio=(effective + 1) / (base + 1),
            y=label(effective),
            y_ann=label(ann),
            y_post=label(post),
        ).items()
    }


def possible_control(row, festival, wave_dates, actual_festival):
    actual = schedule_for(row)
    lag = actual.announcement - ordinal(row["ann1_date"])
    first = ordinal(festival["ann1_date"])
    if lag == 0:
        ann = first
    else:
        # Additional cohort only. Use a recorded later wave within 14 days of the real lag.
        available = [d for d in wave_dates if d > first and abs((d - first) - lag) <= 14]
        if not available:
            return None
        ann = min(available, key=lambda d: (abs((d - first) - lag), d))
    offset = actual.show - ordinal(actual_festival["fest_start"])
    show = min(ordinal(festival["fest_start"]) + offset, ordinal(festival["fest_end"]))
    assert offset >= 0
    if show - ann < PERIOD:
        return None
    return Schedule(ordinal(festival["t0_date"]), ann, show)


def build_pairs(data, lake):
    d = read_rows(data / FILES[0])
    fests = {r["festival_id"]: r for r in read_rows(data / FILES[1])}
    artist_rows = defaultdict(list)
    waves = defaultdict(set)
    for r in d:
        assert ordinal(r["ann1_date"]) - ordinal(r["t0_date"]) == PERIOD
        artist_rows[r["artist_id"]].append(r)
        waves[r["festival_id"]].add(ordinal(r["artist_ann_date"]))
    source = Comments(data, lake)
    checks, pairs = [], []
    for row in d:
        aid, fid = row["artist_id"], row["festival_id"]
        cal = schedule_for(row)
        artist = artist_rows[aid]
        single = len(artist) == 1
        first = row["artist_ann_date"] == row["ann1_date"]
        base = dict(
            artist_id=aid,
            canonical_ko=row["canonical_ko"],
            actual_festival=fid,
            festival_name=fests[fid]["festival_name"],
            actual_axis=row["objective_axis"],
            actual_half=row["half_year"],
            single_appearance=single,
            first_wave=first,
            exact_actual_announcement=row["artist_ann_date_exact"] == "True",
            complete_28d=row["audio_obs_complete_for_28d"] == "True",
            primary_frame=first and single,
            **cal.fields("actual_"),
        )
        rec = dict(
            base,
            n_other_festivals=0,
            n_wave_matched=0,
            n_windows_disjoint=0,
            n_bundle_available=0,
            n_controls=0,
        )
        checks.append(rec)
        if not base["complete_28d"]:
            rec["status"] = "incomplete_28d"
            continue
        if int(row["ann_window_days"]) != PERIOD:
            raise ValueError("Incompatible actual announcement span")
        bundle = source.bundle(row)
        counts = source.counts(bundle, cal)
        expected = tuple(int(float(row[k])) for k in ("u_pre_28d", "u_ann_28d_prorated", "u_post_28d"))
        assert len(bundle) == int(row["n_audio_vids_used"]) and len(bundle) > 0
        assert expected == counts, (aid, fid, expected, counts)
        observed = measures(counts, "actual_")
        assert observed["actual_y"] == int(float(row["delta_u"]) >= 3 and float(row["ratio_u"]) >= 1.5)
        rec.update(observed)
        real_cals = [schedule_for(r) for r in artist]
        if any(not cal.disjoint(schedule_for(r)) for r in artist if r["festival_id"] != fid):
            rec["status"] = "actual_overlaps_other_actual"
            continue
        played = {v["festival_id"] for v in artist}
        for cid, f in fests.items():
            if cid in played:
                continue
            rec["n_other_festivals"] += 1
            ctrl = possible_control(row, f, waves[cid], fests[fid])
            if ctrl is None:
                continue
            rec["n_wave_matched"] += 1
            if not all(ctrl.disjoint(c) for c in real_cals):
                continue
            rec["n_windows_disjoint"] += 1
            earlier = min(cal.baseline, ctrl.baseline)
            if any(v["publish_date_kst"] >= iso(earlier) for v in bundle):
                continue
            rec["n_bundle_available"] += 1
            if not source.history_available(bundle, earlier):
                continue
            rec["n_controls"] += 1
            pairs.append(
                dict(
                    base,
                    control_festival=cid,
                    control_name=f["festival_name"],
                    control_half=f["half_year"],
                    **ctrl.fields("control_"),
                    day_distance=abs(cal.show - ctrl.show),
                    control_before_actual=ctrl.show < cal.show,
                    episodes_disjoint=all(ctrl.separate_episode(c) for c in real_cals),
                    n_videos=len(bundle),
                    video_ids="|".join(v["video_id"] for v in bundle),
                    actual_wave_lag=cal.announcement - ordinal(row["ann1_date"]),
                    control_wave_lag=ctrl.announcement - ordinal(f["ann1_date"]),
                    **observed,
                    **measures(source.counts(bundle, ctrl), "control_"),
                )
            )
        if rec["n_controls"]:
            reason = "matched"
        elif not rec["n_wave_matched"]:
            reason = "no_compatible_wave"
        elif not rec["n_windows_disjoint"]:
            reason = "calendar_overlap"
        elif not rec["n_bundle_available"]:
            reason = "same_bundle_unavailable"
        else:
            reason = "history_incomplete"
        rec["status"] = reason
    out = (
        pd.DataFrame(pairs)
        .sort_values(KEY + ["day_distance", "control_festival"])
        .reset_index(drop=True)
    )
    out["is_nearest"] = ~out.duplicated(KEY)
    out["is_max_disjoint_set"] = False
    for _, grp in out.groupby(KEY, sort=False):
        idx = list(grp.index)
        schedules = {
            i: Schedule(
                *(ordinal(grp.at[i, "control_" + col]) for col in ("baseline", "announcement", "show"))
            )
            for i in idx
        }
        for n in range(len(idx), 0, -1):
            choices = [
                s
                for s in itertools.combinations(idx, n)
                if all(schedules[a].disjoint(schedules[b]) for a, b in itertools.combinations(s, 2))
            ]
            if choices:
                best = min(
                    choices,
                    key=lambda s: (
                        sum(out.at[i, "day_distance"] for i in s),
                        tuple(sorted(out.at[i, "control_festival"] for i in s)),
                    ),
                )
                out.loc[list(best), "is_max_disjoint_set"] = True
                break
    return (
        pd.DataFrame(checks),
        out,
        dict(
            raw_comments=source.raw_rows,
            duplicate_comments=source.duplicates,
            display_name_fallback_comments=source.fallback,
        ),
    )


def summarize_cases(pairs):
    result = []
    for _, g in pairs.groupby(KEY, sort=False):
        r = g.iloc[0]
        ratio = Fraction(int(r.actual_u_eff + 1), int(r.actual_u_pre + 1))
        controls = [Fraction(int(v.control_u_eff + 1), int(v.control_u_pre + 1)) for v in g.itertuples()]
        below = sum(x < ratio for x in controls)
        tied = sum(x == ratio for x in controls)
        n = len(g)
        k = int(g.control_y.sum())
        name = (
            ("실제만 급증" if k == 0 else "실제·대조 모두 급증")
            if r.actual_y
            else ("대조만 급증" if k else "어느 일정도 미충족")
        )
        result.append(
            dict(
                artist_id=r.artist_id,
                canonical_ko=r.canonical_ko,
                actual_festival=r.actual_festival,
                festival_name=r.festival_name,
                primary_frame=r.primary_frame,
                first_wave=r.first_wave,
                single_appearance=r.single_appearance,
                exact_actual_announcement=r.exact_actual_announcement,
                actual_u_pre=r.actual_u_pre,
                actual_u_ann=r.actual_u_ann,
                actual_u_post=r.actual_u_post,
                actual_delta=r.actual_delta,
                actual_ratio=r.actual_ratio,
                actual_y=r.actual_y,
                control_schedules=n,
                control_positive_schedules=k,
                control_rate=k / n,
                actual_minus_control_rate=r.actual_y - k / n,
                control_median_delta=g.control_delta.median(),
                control_median_ratio=g.control_ratio.median(),
                actual_ratio_above_n=below,
                actual_ratio_tied_n=tied,
                actual_ratio_below_n=n - tied - below,
                ratio_midrank_fraction=(below + 0.5 * tied) / n,
                comparison=name,
                nearest_festival=r.control_festival,
                nearest_control_y=r.control_y,
                nearest_u_pre=r.control_u_pre,
                nearest_u_ann=r.control_u_ann,
                nearest_u_post=r.control_u_post,
            )
        )
    return pd.DataFrame(result)


def estimate(pairs, name, desc, endpoint="y"):
    record = dict(
        analysis=name,
        description=desc,
        endpoint=endpoint,
        n_artists=0,
        n_appearances=0,
        n_placebo_schedules=0,
    )
    if pairs.empty:
        return record
    real, ctl = "actual_" + endpoint, "control_" + endpoint
    event = (
        pairs.groupby(KEY)
        .agg(real=(real, "first"), control=(ctl, "mean"), m=(ctl, "size"))
        .reset_index()
    )
    artists = event.groupby("artist_id")[["real", "control"]].mean()
    values = (artists.real - artists.control).to_numpy()
    rates = np.random.default_rng(SEED).choice(values, (DRAWS, len(values)), replace=True).mean(axis=1)
    lo, hi = np.quantile(rates, [0.025, 0.975])
    record.update(
        n_artists=len(artists),
        n_appearances=len(event),
        n_placebo_schedules=len(pairs),
        n_real_positive=int(event.real.sum()),
        n_placebo_positive=int(pairs[ctl].sum()),
        actual_rate=artists.real.mean(),
        control_rate=artists.control.mean(),
        difference=values.mean(),
        bootstrap_ci_low=lo,
        bootstrap_ci_high=hi,
        min_controls=int(event.m.min()),
        median_controls=float(event.m.median()),
        max_controls=int(event.m.max()),
        n_source_festivals=pairs.actual_festival.nunique(),
    )
    if event.m.max() == 1 and len(event) == len(artists):
        a = event.real.astype(bool)
        b = event.control.astype(bool)
        n10 = int((a & ~b).sum())
        n01 = int((~a & b).sum())
        record.update(
            only_actual=n10,
            only_placebo=n01,
            both=int((a & b).sum()),
            neither=int((~a & ~b).sum()),
            mcnemar_exact_p=binomtest(n10, n10 + n01).pvalue if n10 + n01 else 1.0,
        )
    return record


def analysis(pairs):
    main = pairs[pairs.primary_frame].copy()
    counts = main.groupby(KEY).actual_y.transform("size")
    tests = [
        (main, "main_all", "주 분석 · 밴드별 전체 미출연 일정"),
        (main[main.is_nearest], "replication_nearest", "예비 실험 재현 · 거리상 가장 가까운 한 일정"),
        (main[main.exact_actual_announcement], "exact_announcement", "개별 발표일 확인 팀"),
        (
            main[main.is_max_disjoint_set],
            "disjoint_controls",
            "미출연 일정 간에도 관측 창이 겹치지 않는 최대 조합",
        ),
        (
            main[main.episodes_disjoint],
            "disjoint_episodes",
            "평시 시작부터 공연 후 28일까지 전 구간이 분리됨",
        ),
        (main[counts >= 2], "two_or_more", "미출연 일정 2개 이상인 팀"),
        (main[counts >= 3], "three_or_more", "미출연 일정 3개 이상인 팀"),
        (
            main[main.control_before_actual],
            "earlier_placebos",
            "미출연 공연일이 실제 공연일보다 빠른 경우",
        ),
        (
            main[~main.control_before_actual],
            "later_placebos",
            "미출연 공연일이 실제 공연일보다 늦은 경우",
        ),
        (main[main.actual_half == main.control_half], "same_half", "실제·미출연 공연이 같은 반기"),
        (pairs[pairs.single_appearance], "single_any_wave", "보조 · 한 축제 출연팀, 후속 발표 포함"),
        (pairs, "expanded_clean", "보조 · 다수 축제 출연 중 다른 실제 창과 분리된 건까지 포함"),
    ]
    stats = [estimate(*x) for x in tests]
    for endpoint, label in [("y_ann", "발표 후 28일 단독"), ("y_post", "공연 후 28일 단독")]:
        stats.append(estimate(main, "main_" + endpoint, label, endpoint))
    for fest in sorted(main.actual_festival.unique()):
        stats.append(
            estimate(main[main.actual_festival != fest], "omit_" + fest, "실제 출연 축제 한 곳 제외")
        )
    return pd.DataFrame(stats)


def add_prior_predictions(events, archive_path):
    cols = [
        "artist_id",
        "festival_id",
        "y_true",
        "protocol",
        "sample_scope",
        "prob_logreg_m3",
        "cut_logreg_m3_balanced",
        "pred_label_m3_balanced",
    ]
    if archive_path is None:
        for col in ["phase5_m3_score", "phase5_m3_threshold", "phase5_predicted_label", "phase5_case"]:
            events[col] = pd.NA
        return events
    with zipfile.ZipFile(archive_path) as archive, archive.open("02_predictions_row_level.csv") as fp:
        predictions = pd.read_csv(fp, usecols=cols)
    z = predictions.loc[
        (predictions.sample_scope == "COMMON_445") & (predictions.protocol == "OOF_5FOLD")
    ].rename(
        columns={
            "festival_id": "actual_festival",
            "prob_logreg_m3": "phase5_m3_score",
            "cut_logreg_m3_balanced": "phase5_m3_threshold",
            "pred_label_m3_balanced": "phase5_predicted_label",
        }
    )
    result = events.merge(
        z.drop(columns=["sample_scope", "protocol"]), on=KEY, how="left", validate="one_to_one"
    )
    has = result.y_true.notna()
    assert (result.loc[has, "actual_y"] == result.loc[has, "y_true"]).all()
    assert (
        result.loc[has, "phase5_predicted_label"]
        == (result.loc[has, "phase5_m3_score"] >= result.loc[has, "phase5_m3_threshold"])
    ).all()
    names = {(0, 0): "TN", (1, 0): "FP", (0, 1): "FN", (1, 1): "TP"}
    result["phase5_case"] = [
        names[int(p), int(y)] if pd.notna(p) else pd.NA
        for p, y in zip(result.phase5_predicted_label, result.actual_y)
    ]
    return result.drop(columns="y_true")


def make_figure(stats, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.ticker import FuncFormatter
    from matplotlib.ft2font import FT2Font

    font = None
    for f in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR"]:
        try:
            if ord("축") in FT2Font(font_manager.findfont(f, fallback_to_default=False)).get_charmap():
                font = f
                break
        except (ValueError, OSError, RuntimeError):
            pass
    plt.rcParams.update(
        {"font.family": font or "DejaVu Sans", "axes.unicode_minus": False, "font.size": 12}
    )
    df = stats.set_index("analysis").loc[
        ["main_all", "replication_nearest", "main_y_ann", "main_y_post"]
    ]
    labels = (
        ["모든 미출연 일정", "가장 가까운 미출연 일정", "발표 후 28일만", "공연 후 28일만"]
        if font
        else [
            "All eligible calendars",
            "Nearest calendar",
            "Announcement window only",
            "Performance window only",
        ]
    )
    fig, ax = plt.subplots(figsize=(10.8, 4.5))
    fig.subplots_adjust(left=0.24, right=0.82, top=0.79, bottom=0.22)
    fig.text(
        0.045,
        0.94,
        (
            "같은 밴드에서 실제 출연 일정과 미출연 일정의 급증률 차이"
            if font
            else "Surge-rate difference between booked and nonbooked calendars"
        ),
        fontsize=17,
        weight="bold",
        color="#20394C",
        va="top",
    )
    fig.text(
        0.045,
        0.84,
        (
            "49팀에 동일한 가중치 적용 · 점은 차이의 추정값, 선은 팀 재표집 95% 구간"
            if font
            else "49 equally weighted artists. Points are differences; lines are artist-bootstrap 95% intervals."
        ),
        fontsize=10,
        color="#42566B",
    )
    ax.axvline(0, color="#405569", lw=1)
    for i, (_, r) in enumerate(df.iterrows()):
        color = "#087569" if i == 0 else "#476782"
        x = 100 * r.difference
        lo = 100 * r.bootstrap_ci_low
        hi = 100 * r.bootstrap_ci_high
        ax.hlines(i, lo, hi, color=color, lw=3)
        ax.vlines([lo, hi], i - 0.075, i + 0.075, color=color, lw=1.3)
        ax.scatter([x], [i], s=54, color=color, zorder=3)
        ax.text(
            1.02,
            i,
            f"{x:+.1f}  [{lo:+.1f}, {hi:+.1f}]",
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=10,
            color=color,
        )
    ax.set(
        yticks=np.arange(len(df)),
        yticklabels=labels,
        ylim=(len(df) - 0.6, -0.5),
        xlim=(-25, 25),
        xticks=[-20, -10, 0, 10, 20],
    )
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:+.0f}" if x else "0"))
    ax.set_xlabel(
        "실제 급증률에서 미출연 일정 급증률을 뺀 값 (%p)"
        if font
        else "Actual minus nonappearance surge rate (percentage points)"
    )
    ax.grid(axis="x", alpha=0.15)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6)
    for side in ["top", "left", "right"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#AAB9C1")
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    return font or "DejaVu Sans"


def table_md(head, rows):
    def esc(v):
        return str(v).replace("|", "／").replace("\n", " ")

    return "\n".join(
        ["| " + " | ".join(head) + " |", "| " + " | ".join(["---"] * len(head)) + " |"]
        + ["| " + " | ".join(map(esc, r)) + " |" for r in rows]
    )


def percent(v):
    return f"{100*v:.1f}%"


def diff(v):
    return f"{100*v:+.1f}"


def report_text(checks, pairs, cases, stats, counts):
    s = stats.set_index("analysis")
    primary, near = s.loc["main_all"], s.loc["replication_nearest"]
    primary_events = cases[cases.primary_frame].copy()
    pp = pairs[pairs.primary_frame]
    parts = []
    add = parts.append
    add(
        "# 출연하지 않은 축제 날짜에도 댓글이 급증할까?\n\n2026년 12월 7일 · 머신러닝 개인 프로젝트 · Phase 5 정답 해석 보완"
    )
    add(
        f"아티스트 {int(primary.n_artists)}팀의 공식 음원 영상을 고정하고 댓글을 세는 축제 일정만 바꿨다. 실제 출연 일정에서는 **{int(primary.n_real_positive)}/{int(primary.n_appearances)}팀({percent(primary.actual_rate)})**이 급증했다. 미출연 일정의 급증률은 팀별로 먼저 평균을 내면 **{percent(primary.control_rate)}**였다. 차이는 **{diff(primary.difference)}%p**, 팀 단위 95% 구간은 **{diff(primary.bootstrap_ci_low)}~{diff(primary.bootstrap_ci_high)}%p**였다. 이 표본에서 실제 출연 시기에 급증이 더 잦다는 근거를 얻지 못했다. [비교 결과표](03_sensitivity.csv)"
    )
    add("미출연 일정에서도 해당 날짜에 실제로 달린 댓글을 셌다. 대조값은 출연하지 않은 상태에서 관측한 반응이다. 그 팀이 그 축제에 출연했다면 보였을 반응은 관측할 수 없다.")
    add(f"## 같은 {int(primary.n_artists)}팀에서도 대조 일정의 선택이 결과를 바꿨다")
    lines = []
    for k, title in [
        ("replication_nearest", "가장 가까운 미출연 일정 1개"),
        ("main_all", "비교 가능한 미출연 일정 전부"),
    ]:
        v = s.loc[k]
        lines.append(
            (
                title,
                f"{int(v.n_real_positive)}/{int(v.n_appearances)}",
                f"{int(v.n_placebo_positive)}/{int(v.n_placebo_schedules)}",
                percent(v.actual_rate),
                percent(v.control_rate),
                diff(v.difference),
            )
        )
    add(
        table_md(
            [
                "대조 일정 선택",
                "실제 급증 팀/팀",
                "대조 급증 일정/일정",
                "실제 급증률",
                "대조 급증률¹",
                "실제−대조(%p)",
            ],
            lines,
        )
    )
    add(
        f"¹ 팀마다 대조 일정 수가 달라 각 팀의 ‘급증한 대조 일정 수 ÷ 비교한 대조 일정 수’를 구한 뒤 {int(primary.n_artists)}팀에 같은 가중치를 줬다. 일정을 모두 합산하면 {int(primary.n_placebo_schedules)}개 중 {int(primary.n_placebo_positive)}개({percent(primary.n_placebo_positive/primary.n_placebo_schedules)})다."
    )
    add(
        f"공연일이 가장 가까운 일정만 쓰면 실제에서만 급증한 팀 {int(near.only_actual)}팀, 대조에서만 급증한 팀 {int(near.only_placebo)}팀, 양쪽 모두 {int(near.both)}팀, 양쪽 모두 기준 미달 {int(near.neither)}팀이었다. 짝지은 이진 결과에 대한 정확 맥니마 검정의 양측 p값은 {near.mcnemar_exact_p:.3f}로 나타났다. 여기에 더한 {int(primary.n_placebo_schedules-near.n_placebo_schedules)}개 일정 중 {int(primary.n_placebo_positive-near.n_placebo_positive)}개에서도 급증이 나왔다."
    )
    g = primary_events.control_schedules.value_counts().sort_index()
    dist = ", ".join(f"{int(k)}개인 팀 {int(v)}팀" for k, v in g.items())
    add(
        f"팀별로 대조 일정이 {dist}이었다. 같은 팀의 대조 일정 사이에는 관측 창이 겹쳤다. 모든 창을 서로 겹치지 않게 고르면 {int(s.loc['disjoint_controls','n_placebo_schedules'])}개 일정만 남는다. 따라서 전체 {int(primary.n_placebo_schedules)}개 일정을 독립 표본으로 세면 불확실성을 작게 보게 된다."
    )
    add("![같은 49팀의 실제 출연과 미출연 일정 급증률 차이 및 95% 구간](fig01_paired_differences.png)")
    add(f"## 실제 급증 {int(primary.n_real_positive)}팀 중 어떤 팀이 미출연 일정에서도 급증했는가")
    counts_by_case = primary_events.comparison.value_counts()
    rows = []
    for key in ["실제만 급증", "실제·대조 모두 급증", "대조만 급증", "어느 일정도 미충족"]:
        rows.append((key, int(counts_by_case.get(key, 0))))
    add(table_md(["아티스트의 실제 일정과 전체 대조 일정 비교", "팀 수"], rows))
    add(
        "‘대조 급증’은 적어도 하나의 미출연 일정에서 기준을 충족했다는 뜻이다. 한 팀에 대조가 많으면 하나 이상 충족할 기회도 늘어난다. 개별 팀의 대조 결과는 항상 분모와 함께 읽는다. [팀별 근거](01_artist_comparisons.csv)"
    )
    examples = primary_events.set_index("canonical_ko")
    lines = []
    for name in ["이찬혁", "아타라요", "송소희", "더 월터스"]:
        if name not in examples.index:
            continue
        r = examples.loc[name]
        decision = (
            "—"
            if pd.isna(r.phase5_case)
            else f"{r.phase5_case} · {r.phase5_m3_score:.3f} / {r.phase5_m3_threshold:.3f}"
        )
        lines.append(
            (
                name,
                r.festival_name,
                f"{int(r.actual_u_pre)} → {int(r.actual_u_ann)} / {int(r.actual_u_post)}",
                int(r.actual_y),
                f"{int(r.control_positive_schedules)}/{int(r.control_schedules)}",
                decision,
            )
        )
    add(
        table_md(
            [
                "팀",
                "실제 축제",
                "평시 → 발표 후 / 공연 후 작성자(명)",
                "실제 정답",
                "대조 급증/일정",
                "기존 M3 판정 · 점수 / 임계값",
            ],
            lines,
        )
    )
    if primary_events.phase5_case.notna().any():
        add(
            f"이전 모델과 연결한 {primary_events.phase5_case.notna().sum()}/{len(primary_events)}팀은 공통 444건의 로지스틱 회귀 M3에서 해당 아티스트를 제외하고 만든 교차검증 예측이 있다. TP는 실제 급증을 맞힌 건, FN은 실제 급증을 놓친 건, FP는 실제 기준 미달을 급증으로 예측한 건이다. 점수가 해당 검증 임계값 이상이면 예측 라벨은 1이다."
        )
        add(
            "이찬혁은 모델이 놓쳤고 아타라요는 맞혔다. 대조 일정에서는 이찬혁에게 급증이 한 번도 없었고 아타라요는 모든 일정에서 급증했다. 적중 여부와 그 반응이 해당 공연 시기에 얼마나 이례적이었는지는 서로 다른 질문이다."
        )
    song = pp[pp.canonical_ko == "송소희"].sort_values("day_distance")
    if len(song):
        add(
            "송소희는 더 글로우에 실제 출연했다. 똑같은 공식 영상 묶음을 다음 세 미출연 일정에 대입했다."
        )
        add(
            table_md(
                ["미출연 일정", "평시(명)", "발표 후(명)", "공연 후(명)", "급증 정답"],
                [
                    (r.control_name, r.control_u_pre, r.control_u_ann, r.control_u_post, r.control_y)
                    for r in song.itertuples()
                ],
            )
        )
    add("## 발표와 공연을 나누면 방향이 달라진다")
    rows = []
    for k, label in [
        ("main_y_ann", "발표 후 28일"),
        ("main_y_post", "공연 후 28일"),
        ("main_all", "두 창 중 큰 값"),
    ]:
        v = s.loc[k]
        rows.append(
            (
                label,
                f"{int(v.n_real_positive)}/{int(v.n_artists)}",
                percent(v.actual_rate),
                percent(v.control_rate),
                diff(v.difference),
                f"[{diff(v.bootstrap_ci_low)}, {diff(v.bootstrap_ci_high)}]",
            )
        )
    add(
        table_md(
            ["정답에 쓴 창", "실제 급증/팀", "실제 급증률", "대조 급증률¹", "차이(%p)", "95% 구간(%p)"],
            rows,
        )
    )
    add(
        "발표 후에는 대조 일정의 급증률이 더 높았고, 공연 후에는 실제 일정이 더 높았다. 두 차이의 구간은 모두 0을 포함한다. 공연 후 반응은 다음 표본에서 따로 검증할 가설로 남는다."
    )
    add("## 어떤 비교가 가능했는가")
    a = checks[checks.primary_frame & checks.complete_28d]
    add(
        f"11개 축제 {len(checks)}개 출연 건 중 28일 완전 관측 {int(checks.complete_28d.sum())}건에서 실제 평시·발표·공연 창의 작성자 수를 원댓글로 다시 세어 Phase 5 집계와 대조했다. 비교의 출발점은 조사 대상에서 한 축제에만 출연했고 개인 발표일이 축제의 첫 발표일과 같은 {len(a)}팀이다. 관측 창이 겹친 {int((a.status=='calendar_overlap').sum())}팀, 같은 영상 묶음을 대조 시점에 확보할 수 없던 {int((a.status=='same_bundle_unavailable').sum())}팀을 제외했다. 실제 일정은 {int(primary.n_source_festivals)}개 축제에 걸친다. [출연 건별 포함·제외 기록](04_eligibility.csv)"
    )
    add(
        "1. 실제 기준은 기존 프로젝트와 동일하다. 평시는 축제 첫 라인업 발표 전 28일, 발표 후는 해당 팀의 발표일부터 28일, 공연 후는 공연일부터 28일이다. 같은 공식 음원·뮤직비디오 묶음에서 창마다 중복 계정을 한 번만 센다. 발표·공연 창 중 큰 값이 평시보다 3명 이상 늘고, 양쪽에 1을 더한 비율이 1.5배 이상이면 정답은 1이다.\n2. 그 팀이 출연하지 않은 조사 대상 축제에 동일 규칙을 적용했다. 가상 출연일은 축제 내 같은 회차의 날짜다. 축제 길이가 짧으면 마지막 날을 쓴다. 실제 창과 대조 창이 하루라도 겹치면 제외했다.\n3. 영상 묶음은 실제 출연의 원래 최대 5편을 그대로 사용했다. 모든 영상이 양쪽 평시 시작 전에 공개됐고, 수집 기록이 두 기간을 덮는지 확인했다. 예비 실험의 가장 가까운 일정은 공연일 사이의 절대 날짜 차이로 정하고 동점은 축제 ID 순으로 풀었다. 이 과정에는 정답을 사용하지 않았다.\n4. 실제와 대조의 차이 구간은 같은 팀의 모든 관측값을 묶어 팀 단위로 10,000회 복원추출한 2.5~97.5백분위다. 관측한 축제 달력을 고정하므로 새 축제·새 연도의 변동은 포함하지 않는다."
    )
    add("엄격하게 조건을 바꾼 결과도 함께 계산했다.")
    rows = []
    for k, title in [
        ("exact_announcement", "개별 발표일이 확인된 팀"),
        ("disjoint_episodes", "평시부터 공연 후까지 전 기간 분리"),
        ("same_half", "실제·미출연 공연이 같은 반기"),
        ("three_or_more", "대조 일정 3개 이상"),
        ("single_any_wave", "후속 라인업 공개 팀 포함"),
    ]:
        v = s.loc[k]
        rows.append(
            (
                title,
                int(v.n_artists),
                int(v.n_placebo_schedules),
                percent(v.actual_rate),
                percent(v.control_rate),
                diff(v.difference),
                f"[{diff(v.bootstrap_ci_low)}, {diff(v.bootstrap_ci_high)}]",
            )
        )
    add(
        table_md(
            ["조건", "팀", "대조 일정", "실제 급증률", "대조 급증률", "차이(%p)", "95% 구간(%p)"], rows
        )
    )
    add(
        "후속 공개 팀은 대조 축제에 기록된 후속 발표 중 실제의 발표 시차와 가장 가까운 날짜를 썼다. 시차가 14일을 넘으면 제외했다. 복수 출연팀도 별도로 검사했지만, 실제 출연 창끼리도 겹치지 않아야 한다는 조건 등을 적용하면 비교 가능한 복수 출연팀은 없었다. [전체 민감도 계산](03_sensitivity.csv)"
    )
    add("## 프로젝트에서 사용할 해석")
    add(
        "기존 정답 y=1의 의미는 ‘해당 관측 창에서 공식 영상 댓글 작성자 수가 급증했다’이다. 대조 결과는 이 정답에 붙이는 사후 해석 자료로 쓰는 것이 적절하다. 모델 성능표에는 원래 정답을 유지하고, 기획자 사례표에는 대조 일정 중 급증 횟수와 분모를 함께 제시한다. 대조 반응은 섭외 시점 이후 값을 포함할 수 있어 사전 입력 X에 넣으면 시점 누수가 생긴다."
    )
    add(
        "미출연은 조사한 11개 축제의 명단으로 확인했다. 같은 때의 신곡·방송·다른 공연·채널 성장과 계절성은 통제하지 못했다. 따라서 대조 일정의 급증을 모델의 오답으로 바꾸거나, 실제에서만 급증한 팀에 축제의 인과 효과가 있다고 결론내릴 수 없다. 각 팀의 관측 가능한 대조 일정도 1~3개로 제한된다."
    )
    add("## 근거와 재현")
    add(
        f"기존 Phase 5 자료의 2026년 축제·피처·공식 영상 표를 사용했다. Phase 3·4 음원 원댓글 {counts['raw_comments']:,}개 기록에서 같은 영상·댓글 ID의 재등장 {counts['duplicate_comments']:,}건을 제거했다. 결과 파일에 댓글 본문·작성자 ID를 담지 않았다. [축제별 비교쌍과 창 시작일](02_calendar_pairs.csv) · [원자료 해시와 실행 환경](manifest.json) · [실행 코드](src/run_festival_placebo.py)"
    )
    return "\n\n".join(parts) + "\n"


def generate(data, lake, output, phase5_zip, return_zip):
    import matplotlib
    import platform
    import scipy

    output.mkdir(parents=True, exist_ok=True)
    checks, pairs, counts = build_pairs(data, lake)
    cases = add_prior_predictions(summarize_cases(pairs), phase5_zip)
    stats = analysis(pairs)
    assert not checks.duplicated(KEY).any()
    assert not cases.duplicated(KEY).any()
    assert not pairs.duplicated(KEY + ["control_festival"]).any()
    assert checks.n_controls.sum() == len(pairs)
    assert len(cases) == checks.status.eq("matched").sum()
    assert cases.control_positive_schedules.sum() == pairs.control_y.sum()
    assert cases.actual_y.isin([0, 1]).all()
    events = cases.sort_values(
        ["primary_frame", "canonical_ko", "actual_festival"], ascending=[False, True, True]
    )
    tables = {
        "01_artist_comparisons.csv": events,
        "02_calendar_pairs.csv": pairs,
        "03_sensitivity.csv": stats,
        "04_eligibility.csv": checks,
    }
    for name, df in tables.items():
        df.to_csv(output / name, encoding="utf-8-sig", index=False, float_format="%.12g")
    fig = "fig01_paired_differences.png"
    font = make_figure(stats, output / fig)
    report = "00_미출연_일정_대조_결과.md"
    (output / report).write_text(report_text(checks, pairs, cases, stats, counts), encoding="utf-8")
    script = output / "src" / "run_festival_placebo.py"
    script.parent.mkdir(exist_ok=True)
    if script.resolve() != Path(__file__).resolve():
        shutil.copyfile(__file__, script)
    files = [report, *tables, fig, "src/run_festival_placebo.py"]
    inputs = {f: sha(data / f) for f in FILES}
    inputs.update({f: sha(lake / f) for f in LAKE_FILES})
    if phase5_zip is not None:
        inputs["recorded_phase5_return_zip"] = sha(phase5_zip)
    manifest = dict(
        study="2026 festival nonappearance calendar audit",
        source_project="Phase 5",
        seed=SEED,
        conditional_artist_bootstrap_draws=DRAWS,
        eligible_appearances=len(checks),
        verified_complete_actual_counts=int(checks.complete_28d.sum()),
        source_comment_audit=counts,
        primary_rule="One eligible appearance in all 11 festivals; actual artist announcement date equals first lineup date.",
        main_result=stats[stats.analysis == "main_all"].dropna(axis=1).to_dict("records")[0],
        rerun="python src/run_festival_placebo.py --data PATH_TO_DATA --lake PATH_TO_COMMENT_LAKE --phase5-return PATH_TO_PHASE5_ZIP --output rerun --zip FESTIVAL_PLACEBO_20261207.zip",
        rerun_notes="Use Python 3.11+ and the packages listed in versions. Point --data to the extracted Phase 5 data directory, or the original ml_dataset_2026 folder. The two comment_lake files are external inputs. --phase5-return only adds prior scores; omit it to run the calendar analysis alone.",
        versions=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            pandas=pd.__version__,
            scipy=scipy.__version__,
            matplotlib=matplotlib.__version__,
            figure_font=font,
        ),
        input_sha256=inputs,
        outputs={f: {"bytes": (output / f).stat().st_size, "sha256": sha(output / f)} for f in files},
        fields={
            "primary_frame": "Filter 01 and 02 by True for the headline results. Those tables cover all matched observations, including the later-wave sensitivity cohort.",
            "actual_y / control_y": "1 if both the increase is at least 3 unique authors and the add-one ratio is at least 1.5, otherwise 0; calculated per calendar.",
            "actual_* or control_* dates": "All date starts in KST, through start + 27 days inclusive.",
            "control_schedules": "Eligible, observed comparison festivals for this real appearance. Maximum 1 observation per candidate festival.",
            "ratio_midrank_fraction": "Within an artist, fraction of available control add-one ratios below the real ratio, counting ties at half weight. Descriptive only, not a probability or hypothesis test.",
            "actual_minus_control_rate": "Actual recorded binary response minus fraction of control calendars with a positive response.",
            "phase5_m3_score / phase5_predicted_label": "Original out-of-fold common-sample M3 logistic score and its decision using the earlier validation-balanced threshold. Missing if outside the earlier common sample or no return ZIP was supplied.",
            "control_rate": "Equal artist mean after averaging comparison festivals within a real appearance and real appearances within an artist.",
            "n_placebo_positive / n_placebo_schedules": "Pooled calendar counts before artist weighting. The two estimands can differ.",
            "bootstrap_ci_low/high": "Percentile interval for the paired difference on a 0–1 scale. Multiply by 100 for percentage points. Calendar set is fixed.",
            "nearest": "Smallest absolute performance-day distance, ties broken by control festival ID.",
            "is_max_disjoint_set": "Maximum count of non-overlapping control schedules per real appearance, then smallest total day distance and lexicographic festival IDs.",
            "status": "04 contains one row per original appearance. n_controls=0 for unmatched rows, which carry no observed control response.",
        },
    )
    for name, df in tables.items():
        manifest["outputs"][name]["rows"] = len(df)
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    if return_zip:
        return_zip.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(return_zip, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for name in [*files, "manifest.json"]:
                z.write(output / name, name)
        with zipfile.ZipFile(return_zip) as z:
            assert z.testzip() is None and len(z.namelist()) == len(files) + 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--lake", type=Path, required=True)
    parser.add_argument("--phase5-return", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--zip", type=Path)
    args = parser.parse_args()
    generate(args.data, args.lake, args.output, args.phase5_return, args.zip)


if __name__ == "__main__":
    main()
