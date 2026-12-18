"""Common-horizon comparisons and training-only calibration of the recorded label."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from run_festival_placebo import Comments, iso, ordinal, read_rows

HORIZONS = (14, 28, 42)
BASELINE_RULE = (3, 150)
GRID = list(product((2, 3, 4, 5, 7, 10), (125, 140, 150, 175, 200, 250)))
ALERT_CAPS = (0.05, 0.10, 0.15, 0.20)
SEED = 42
DRAWS = 5000
END_OF_CAPTURE = ordinal("2026-11-29") + 1


@dataclass(frozen=True)
class Calendar:
    first: int
    announcement: int
    show: int

    def ranges(self, horizon, endpoint):
        windows = [(self.first - horizon, self.first)]
        if endpoint in ("announcement", "either"):
            windows.append((self.announcement, self.announcement + horizon))
        if endpoint in ("performance", "either"):
            windows.append((self.show, self.show + horizon))
        return windows

    def observed_through(self, horizon):
        return self.show + horizon <= END_OF_CAPTURE


def disjoint(w1, w2):
    return all(b <= c or d <= a for (a, b), (c, d) in product(w1, w2))


def focal_calendar(row):
    return Calendar(*(ordinal(row[c]) for c in ("ann1_date", "artist_ann_date", "perf_date")))


def nonappearance_calendar(festival, event_offset):
    first = ordinal(festival["ann1_date"])
    show = min(ordinal(festival["fest_start"]) + event_offset, ordinal(festival["fest_end"]))
    return Calendar(first, first, show)


def label(before, after, u=3, r_percent=150):
    return ((after - before >= u) & (100 * (after + 1) >= r_percent * (before + 1))).astype(int)


class CalendarStudy:
    def __init__(self, data, lake):
        self.rows = read_rows(data / "04_modeling_dataset_2026.csv")
        self.festivals = {r["festival_id"]: r for r in read_rows(data / "01_festivals_2026.csv")}
        self.artists = defaultdict(list)
        for row in self.rows:
            self.artists[row["artist_id"]].append(row)
        self.source = Comments(data, lake)
        self.memo = {}

    def counts(self, videos, cal, h):
        ids = tuple(v["video_id"] for v in videos)
        totals = []
        for begin in (cal.first - h, cal.announcement, cal.show):
            key = ids, begin, h
            if key not in self.memo:
                actors = set()
                for vid in ids:
                    for day in range(begin, begin + h):
                        actors.update(self.source.by_video[vid].get(day, ()))
                self.memo[key] = len(actors)
            totals.append(self.memo[key])
        return np.array(totals, dtype=int)

    def coverage(self, videos, start):
        return bool(videos) and all(v["publish_date_kst"] < iso(start) for v in videos) and self.source.history_available(videos, start)

    def describe_actual(self):
        rec = []
        for row in self.rows:
            cal = focal_calendar(row)
            if row["audio_obs_complete_for_28d"] != "True":
                continue
            vids = self.source.bundle(row)
            pre, ann, post = self.counts(vids, cal, 28)
            stored = [float(row[k]) for k in ("u_pre_28d", "u_ann_28d_prorated", "u_post_28d")]
            assert cal.show - cal.announcement >= 28 and list((pre, ann, post)) == stored
            if cal.show - cal.announcement < 42 or not self.coverage(vids, cal.first - 42) or not cal.observed_through(42):
                continue
            for h in HORIZONS:
                b, a, p = self.counts(vids, cal, h)
                rec.append(dict(artist_id=row["artist_id"], canonical_ko=row["canonical_ko"],
                                festival_id=row["festival_id"], horizon=h, u_pre=b, u_ann=a, u_post=p,
                                label=int(label(b, max(a, p))), n_videos=len(vids)))
        result = pd.DataFrame(rec)
        assert result.groupby(["artist_id", "festival_id"]).size().eq(len(HORIZONS)).all()
        return result

    def pack_pair(self, row, control_artist, control_festival, endpoint, design, cal, comp, videos,
                  comp_videos, horizon, match_cost=np.nan):
        a = self.counts(videos, cal, horizon)
        b = self.counts(comp_videos, comp, horizon)
        return dict(design=design, endpoint=endpoint, horizon=horizon, artist_id=row["artist_id"],
                    canonical_ko=row["canonical_ko"], actual_festival=row["festival_id"],
                    exact_announcement=row["artist_ann_date_exact"] == "True",
                    control_artist_id=control_artist, control_festival=control_festival,
                    act_ann1=iso(cal.first), ctl_ann1=iso(comp.first), act_ann_date=iso(cal.announcement),
                    ctl_ann_date=iso(comp.announcement), act_perf_date=iso(cal.show), ctl_perf_date=iso(comp.show),
                    act_pre=a[0], act_ann=a[1], act_post=a[2], ctl_pre=b[0], ctl_ann=b[1], ctl_post=b[2],
                    act_video_n=len(videos), ctl_video_n=len(comp_videos), match_cost=match_cost)

    def within_artist(self):
        comparisons = []
        for artist, entries in self.artists.items():
            if len(entries) != 1:
                continue
            row = entries[0]
            fid = row["festival_id"]
            cal = focal_calendar(row)
            if row["audio_obs_complete_for_28d"] != "True" or cal.first != cal.announcement:
                continue
            videos = self.source.bundle(row)
            offset = cal.show-ordinal(self.festivals[fid]["fest_start"])
            for control_id, f in self.festivals.items():
                if control_id == fid:
                    continue
                control = nonappearance_calendar(f, offset)
                plan = [
                    ("within_same_pairs", "either", 42, HORIZONS),
                    ("within_same_pairs", "announcement", 42, HORIZONS),
                    ("within_same_pairs", "performance", 42, HORIZONS),
                    ("within_28_replication", "either", 28, (28,)),
                ]
                for design, endpoint, longest, lengths in plan:
                    if not cal.observed_through(longest) or not control.observed_through(longest):
                        continue
                    if endpoint in ("either", "announcement") and min(cal.show-cal.announcement, control.show-control.announcement) < longest:
                        continue
                    if not disjoint(cal.ranges(longest, endpoint), control.ranges(longest, endpoint)):
                        continue
                    if not self.coverage(videos, min(cal.first, control.first)-longest):
                        continue
                    for h in lengths:
                        comparisons.append(self.pack_pair(row, artist, control_id, endpoint, design,
                                                          cal, control, videos, videos, h))
        return pd.DataFrame(comparisons)

    def videos_as_of(self, artist, alday):
        # Source pool is curated. Its ranking here uses upload date and official source score.
        pool = [v for v in self.source.video_pool[artist] if v["publish_date_kst"] < iso(alday)]
        return sorted(pool,key=lambda v:(int(v["official_score"])>=2,v["publish_date_kst"],v["video_id"]),
                      reverse=True)[:5]

    def same_date(self):
        """Match distinct artists on time, origin, pre activity and audio bundle size."""
        treatment=[]
        for aid, rows in self.artists.items():
            if len(rows)!=1 or rows[0]["audio_obs_complete_for_28d"]!="True":
                continue
            r=rows[0];c=focal_calendar(r)
            videos=self.videos_as_of(aid,c.first-42)
            if c.show-c.announcement>=42 and c.observed_through(42) and self.coverage(videos,c.first-42):
                treatment.append((r,c,videos))
        t_ids={r["artist_id"] for r,_,_ in treatment}
        alternatives=[a for a in sorted(self.artists) if a not in t_ids]
        used={}
        invalid=10_000.
        unmatched=1000.
        costs=np.full((len(treatment), len(alternatives)+len(treatment)),invalid)
        costs[:,len(alternatives):]=unmatched
        for i,(r,c,vids) in enumerate(treatment):
            baseline=self.counts(vids,c,42)[0]
            kr=r["origin_country"]=="KR"
            for j,a in enumerate(alternatives):
                z=self.artists[a]
                if (z[0]["origin_country"]=="KR")!=kr or any(x["festival_id"]==r["festival_id"] for x in z):
                    continue
                intrinsic=[]
                for x in z:
                    cal=focal_calendar(x)
                    intrinsic.extend([(cal.announcement,cal.announcement+42),(cal.show,cal.show+42)])
                if not disjoint(c.ranges(42,"either"),intrinsic):
                    continue
                cv=self.videos_as_of(a,c.first-42)
                if abs(len(cv)-len(vids))>1 or not self.coverage(cv,c.first-42):
                    continue
                cb=self.counts(cv,c,42)[0]
                distance=abs(np.log1p(cb)-np.log1p(baseline))
                if distance>np.log(2)+1e-12:
                    continue
                costs[i,j]=distance+.15*abs(len(cv)-len(vids))
                used[i,j]=cv
        rs,cs=linear_sum_assignment(costs)
        result=[]
        for i,j in zip(rs,cs):
            if j>=len(alternatives):
                continue
            row,cal,vids=treatment[i]
            for h in HORIZONS:
                for mode in ("either","announcement","performance"):
                    result.append(self.pack_pair(row, alternatives[j], row["festival_id"], mode, "same_date_matched_artists",
                                                 cal, cal, vids, used[i,j], h, costs[i,j]))
        return pd.DataFrame(result),len(treatment)


def precision_of_pair(a, b):
    """Fraction of true-event scores above comparison scores, with half credit for ties."""
    return (a > b + 1e-12).astype(float) + .5 * (np.abs(a-b) <= 1e-12)


def bootstrap_mean(values):
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(SEED)
    indices = rng.integers(0, len(x), size=(DRAWS, len(x)))
    return np.quantile(x[indices].mean(axis=1), [.025, .975])


def add_measurements(pairs):
    z=pairs.copy()
    for which in ("act","ctl"):
        z[which+"_after"]=z[which+"_post"]
        mask=z.endpoint=="announcement"
        z.loc[mask,which+"_after"]=z.loc[mask,which+"_ann"]
        mask=z.endpoint=="either"
        z.loc[mask,which+"_after"]=z.loc[mask,[which+"_ann",which+"_post"]].max(axis=1)
        z[which+"_log_ratio"]=np.log((z[which+"_after"]+1)/(z[which+"_pre"]+1))
        z[which+"_y"]=label(z[which+"_pre"],z[which+"_after"])
    z["score_win"]=precision_of_pair(z.act_log_ratio,z.ctl_log_ratio)
    z["rate_difference"]=z.act_y-z.ctl_y
    z["log_ratio_difference"]=z.act_log_ratio-z.ctl_log_ratio
    return z


def compare_periods(pairs):
    summary=[];period_diffs=[]
    for (design,endpoint),g in pairs.groupby(["design","endpoint"],sort=False):
        for sample,z in [("all",g),("verified_announcement",g[g.exact_announcement])]:
            if sample=="verified_announcement" and endpoint=="performance":
                continue
            if z.empty:continue
            by_period={}
            for h,gr in z.groupby("horizon"):
                by=gr.groupby("artist_id")[["act_y","ctl_y","score_win","rate_difference","log_ratio_difference"]].mean()
                by_period[h]=by
                vlo,vhi=bootstrap_mean(by.rate_difference)
                clo,chi=bootstrap_mean(by.score_win)
                summary.append(dict(design=design,endpoint=endpoint,sample=sample,horizon=h,n_artists=len(by),
                                    n_calendar_pairs=len(gr),n_source_festivals=gr.actual_festival.nunique(),
                                    actual_positive_n=int(by.act_y.sum()),control_positive_pairs=int(gr.ctl_y.sum()),
                                    actual_rate=by.act_y.mean(),control_rate=by.ctl_y.mean(),
                                    rate_difference=by.rate_difference.mean(),rate_ci_low=vlo,rate_ci_high=vhi,
                                    paired_score_win=by.score_win.mean(),win_ci_low=clo,win_ci_high=chi,
                                    median_artist_log_ratio_difference=by.log_ratio_difference.median()))
            if set(by_period)==set(HORIZONS):
                for first,second in [(14,28),(42,28),(42,14)]:
                    a,b=by_period[first],by_period[second]
                    assert a.index.equals(b.index)
                    for metric in ("score_win","rate_difference"):
                        v=a[metric]-b[metric]
                        lo,hi=bootstrap_mean(v)
                        period_diffs.append(dict(design=design,endpoint=endpoint,sample=sample,metric=metric,
                                                 horizon=first,reference=second,n_artists=len(a),
                                                 difference=v.mean(),ci_low=lo,ci_high=hi))
    return pd.DataFrame(summary),pd.DataFrame(period_diffs)


def actual_period_table(actual):
    p=actual.pivot(index=["artist_id","festival_id"],columns="horizon",values="label")
    return pd.DataFrame([dict(horizon=h,n=len(p),positive_n=int(p[h].sum()),
                              baseline_zero=int(actual.loc[actual.horizon.eq(h),"u_pre"].eq(0).sum()),
                              changed_vs_28=int(p[h].ne(p[28]).sum()),
                              pos_only_in_horizon=int((p[h].eq(1)&p[28].eq(0)).sum()),
                              pos_only_in_28=int((p[h].eq(0)&p[28].eq(1)).sum())) for h in HORIZONS])


def calibration_periods(pairs, complete_prior, all_actual):
    """Tune a recorded-label rule using only calibration artists.

    Preserve an adequate positive band on the wider true-event training frame.
    Report background constraints as operating scenarios, including unavailable folds.
    """
    grid_rows=[]; picks=[]; predictions=[]
    folds=complete_prior.drop_duplicates("artist_id").set_index("artist_id").oof_fold.to_dict()
    actual=all_actual[all_actual.audio_obs_complete_for_28d].copy()
    actual["oof_fold"]=actual.artist_id.map(folds)
    assert actual.oof_fold.notna().all()
    keys=[("within_28_replication","either"),("within_same_pairs","performance"),("same_date_matched_artists","either")]
    for design,endpoint in keys:
        z=pairs[(pairs.design==design)&(pairs.endpoint==endpoint)&pairs.horizon.eq(28)].copy()
        if z.empty:
            continue
        if design=="same_date_matched_artists":
            assert z.artist_id.is_unique and z.control_artist_id.is_unique
            assert set(z.artist_id).isdisjoint(z.control_artist_id)
            # A whole matched pair is the unit. Exclude held comparison artists from the larger support tally.
            ordered={a:i%5 for i,a in enumerate(sorted(z.artist_id))}
            z["fold"]=z.artist_id.map(ordered)
        else:
            z["fold"]=z.artist_id.map(folds)
        assert z.fold.notna().all()
        for fold in sorted(z.fold.unique()):
            train=z[z.fold.ne(fold)]
            test=z[z.fold.eq(fold)]
            held=set(test.artist_id)|set(test.control_artist_id)
            assert held.isdisjoint(set(train.artist_id)|set(train.control_artist_id))
            support=actual[actual.oof_fold.ne(fold)&~actual.artist_id.isin(held)]
            after=support.u_eff_max if endpoint=="either" else support.u_post_28d
            measures=[]
            for u,r in GRID:
                aa=label(train.act_pre,train.act_after,u,r)
                cc=label(train.ctl_pre,train.ctl_after,u,r)
                b=train.assign(aa=aa,cc=cc).groupby("artist_id")[["aa","cc"]].mean()
                yy=label(support.u_pre_28d,after,u,r)
                by_axis=support.assign(y=yy).groupby("objective_axis").y.sum()
                valid=(int(b.aa.sum())>=5 and yy.sum()>=30 and by_axis.min()>=5)
                base=dict(design=design,endpoint=endpoint,fold=int(fold),u0=u,r0=r/100,ratio_pct=r,
                          train_matched_artists=len(b),train_matched_actual_positive=int(b.aa.sum()),
                          train_matched_actual_rate=b.aa.mean(),train_background_rate=b.cc.mean(),
                          wider_training_n=len(support),wider_training_positive=int(yy.sum()),
                          min_axis_training_positive=int(by_axis.min()),support_ok=bool(valid))
                grid_rows.append(base)
                measures.append(base)
            for cap in ALERT_CAPS:
                valid=[m for m in measures if m["support_ok"] and m["train_background_rate"]<=cap+1e-12]
                if not valid:
                    picks.append(dict(design=design,endpoint=endpoint,fold=int(fold),cap=cap,status="no_rule",n_test_artists=test.artist_id.nunique()))
                    continue
                best=max(valid,key=lambda x:(x["train_matched_actual_rate"],-x["train_background_rate"],x["u0"],x["r0"]))
                picks.append(dict(best,cap=cap,status="selected",n_test_artists=test.artist_id.nunique()))
                vec=test.assign(actual_y_tuned=label(test.act_pre,test.act_after,best["u0"],best["ratio_pct"]),
                                control_y_tuned=label(test.ctl_pre,test.ctl_after,best["u0"],best["ratio_pct"]),
                                cap=cap,u0=best["u0"],r0=best["r0"])
                predictions.append(vec)
    preds=pd.concat(predictions,ignore_index=True) if predictions else pd.DataFrame()
    chosen=pd.DataFrame(picks)
    comparison=[]
    for (design,ep,cap),g in chosen.groupby(["design","endpoint","cap"]):
        p=preds[(preds.design==design)&(preds.endpoint==ep)&(preds.cap==cap)] if not preds.empty else pd.DataFrame()
        base=dict(design=design,endpoint=ep,cap=cap,folds_total=len(g),folds_with_rule=int(g.status.eq("selected").sum()),
                  n_total_artists=int(g.n_test_artists.sum()),n_test_artists=p.artist_id.nunique() if not p.empty else 0)
        if not p.empty:
            by=p.groupby("artist_id")[["actual_y_tuned","control_y_tuned","act_y","ctl_y"]].mean()
            delta=(by.actual_y_tuned-by.control_y_tuned)
            ci=bootstrap_mean(delta)
            bg_ci=bootstrap_mean(by.control_y_tuned)
            base.update(actual_positive_n=int(by.actual_y_tuned.sum()),actual_rate=by.actual_y_tuned.mean(),
                        control_rate=by.control_y_tuned.mean(),difference=delta.mean(),ci_low=ci[0],ci_high=ci[1],
                        control_ci_low=bg_ci[0],control_ci_high=bg_ci[1],
                        baseline_actual_rate=by.act_y.mean(),baseline_control_rate=by.ctl_y.mean(),
                        baseline_actual_positive=int(by.act_y.sum()),n_pairs=len(p))
        comparison.append(base)
    return pd.DataFrame(grid_rows),chosen,preds,pd.DataFrame(comparison)
