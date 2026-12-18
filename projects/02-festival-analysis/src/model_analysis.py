"""Paired feature ablation and validation-only decision cutoffs on reused artist folds."""
from __future__ import annotations

import zipfile

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from run_phase5_all import (
    FLAG, GAPS, GRIDS, M1, M2, M3, SEED, SHORT, bootstrap_metrics, bootstrap_weights,
    folds, interval, label, stage_model, threshold_rules,
)

COMMON = "PHASE5_COMMON_444"
FULL = "PHASE5_COMPLETE_505"
REDUCED = "OMIT_SNAPSHOT_ESTIMATE_AND_SLOT_444"
ORIGINAL = "M3_original"
CONTEXT = "M3_context_same_params"
RETUNED = "M3_context_retuned"
VERIFIED = "M3_verified_same_params"
VERIFIED_RETUNED = "M3_verified_retuned"
SPECS = {
    "M2": M2,
    "M3_length_only": M2+[GAPS[0]],
    ORIGINAL: M3,
    "M3_no_exclusion": M2+[GAPS[0],"ungated_gap"],
    CONTEXT: M2+[GAPS[0],"adjusted_gap"],
    RETUNED: M2+[GAPS[0],"adjusted_gap"],
    VERIFIED: M2+[GAPS[0],"verified_gap"],
    VERIFIED_RETUNED: M2+[GAPS[0],"verified_gap"],
    "M3_context_add_negative": M2+[GAPS[0],"adjusted_gap","criticism_gap"],
}
POLICY_COSTS = {"Equal_cost":(1,1),"Miss_cost_3x":(3,1),"Review_cost_3x":(1,3)}


def prior_rows(archive_path):
    with zipfile.ZipFile(archive_path) as archive, archive.open("02_predictions_row_level.csv") as fp:
        frame=pd.read_csv(fp,low_memory=False)
    frame=frame[frame.protocol=="OOF_5FOLD"].copy()
    assert frame.groupby("artist_id").oof_fold.nunique().eq(1).all()
    return frame


def prep(features, tr, te):
    imputer=SimpleImputer(strategy="median",keep_empty_features=True)
    a=imputer.fit_transform(features[tr])
    b=imputer.transform(features[te])
    scaler=StandardScaler()
    return scaler.fit_transform(a),scaler.transform(b)


def operating_rules(y,p):
    rules=threshold_rules(y,p)
    rules["none"]=1.000001
    rules["all"]=0.
    levels=np.unique(np.r_[p,0,1.000001])
    positive=p[:,None]>=levels
    tp=y @ positive
    fp=positive.sum(axis=0)-tp
    for name,(fn_cost,fp_cost) in POLICY_COSTS.items():
        cost=fn_cost*(y.sum()-tp)+fp_cost*fp
        # A tie goes to the higher threshold, so fewer alerts require review.
        rules[name]=float(levels[np.flatnonzero(cost==cost.min())[-1]])
    return rules


def fit_oof(raw, context, prior):
    d=raw.merge(context,on=["festival_id","artist_id","canonical_ko"],how="left",validate="one_to_one")
    assert len(d)==len(raw) and d.common_444.notna().all()
    y=label(d)
    preds=[]; valid=[]; replication=[]
    plans=[(COMMON,"COMMON_445",list(GRIDS),list(SPECS)),
           (FULL,"COMPLETE_505",["LogisticRegression"],["M2",ORIGINAL,CONTEXT,VERIFIED,VERIFIED_RETUNED]),
           (REDUCED,"COMMON_445",["LogisticRegression"],["M2",ORIGINAL,CONTEXT,VERIFIED,VERIFIED_RETUNED])]
    for scope, prior_scope, algorithms, stages in plans:
        p=prior[prior.sample_scope==prior_scope].set_index("row_id").sort_index()
        idx=p.index.to_numpy()
        assert (d.artist_id.iloc[idx].to_numpy()==p.artist_id.to_numpy()).all()
        assert (y[idx]==p.y_true).all()
        fold_id=p.oof_fold.to_numpy()
        for j in sorted(np.unique(fold_id)):
            tr,te=idx[fold_id!=j],idx[fold_id==j]
            assert set(d.artist_id[tr]).isdisjoint(d.artist_id[te])
            splits=list(folds(d,tr,y,3,SEED+17))
            va=np.concatenate([b for _,b in splits])
            print("model_scope",scope,"fold",int(j),"train",len(tr),"test",len(te),flush=True)
            old_params={}
            for stage in stages:
                cols=SPECS[stage].copy()
                if scope==FULL and stage!="M2":cols+=[FLAG]
                if scope==REDUCED:cols=[c for c in cols if c not in {M1[0],M1[3]}]
                x=d[cols].to_numpy(float)
                cache=[prep(x,a,b) for a,b in splits]
                xt,xe=prep(x,tr,te)
                for alg in algorithms:
                    candidates=[old_params[alg]] if stage in (CONTEXT,VERIFIED) else GRIDS[alg]
                    best_ap=-np.inf; best=None
                    for param in candidates:
                        probs=[]
                        for (a,_),(xa,xb) in zip(splits,cache):
                            model=stage_model(alg,param).fit(xa,y[a])
                            probs.append(model.predict_proba(xb)[:,1])
                        pv=np.concatenate(probs)
                        ap=average_precision_score(y[va],pv)
                        if ap>best_ap:
                            best_ap=ap; best=param,pv
                    parameter,pv=best
                    if stage==ORIGINAL:old_params[alg]=parameter
                    model=stage_model(alg,parameter).fit(xt,y[tr])
                    s=model.predict_proba(xe)[:,1]
                    p_out=pd.DataFrame(dict(scope=scope,fold=int(j),row_id=te,artist_id=d.artist_id.iloc[te],
                                            festival_id=d.festival_id.iloc[te],canonical_ko=d.canonical_ko.iloc[te],
                                            stage=stage,algorithm=alg,y_true=y[te],score=s,parameter=parameter,
                                            context_changed=d.adjusted_gap.iloc[te].sub(d.immersion_gap_rebuilt.iloc[te]).abs().gt(1e-8),
                                            verified_changed=d.verified_gap.iloc[te].sub(d.immersion_gap_rebuilt.iloc[te]).abs().gt(1e-8)))
                    preds.append(p_out)
                    if stage in ("M2",ORIGINAL) and scope!=REDUCED:
                        c="prob_"+SHORT[alg]+("_m2" if stage=="M2" else "_m3")
                        assert c in p.columns
                        difference=float(np.max(np.abs(p.loc[te,c]-s)))
                        assert difference<1e-8,(scope,stage,alg,j,difference)
                        replication.append(dict(scope=scope,stage=stage,algorithm=alg,fold=int(j),
                                                n_eval=len(te),max_abs_diff=difference))
                    if alg=="LogisticRegression" and stage in (ORIGINAL,CONTEXT,VERIFIED):
                        for policy,threshold in operating_rules(y[va],pv).items():
                            mr=decision_counts(y[va],pv>=threshold)
                            valid.append(dict(scope=scope,fold=int(j),stage=stage,policy=policy,threshold=threshold,
                                              n_inner_val=len(va),inner_precision=mr["precision"],inner_recall=mr["recall"],
                                              inner_alerted=mr["n_alerted"],inner_tp=mr["tp"],inner_fp=mr["fp"],
                                              inner_fn=mr["fn"],selected_parameter=parameter))
    return pd.concat(preds,ignore_index=True),pd.DataFrame(valid),pd.DataFrame(replication)


def decision_counts(y,pred):
    y=np.asarray(y,int); pred=np.asarray(pred,bool)
    tn,fp,fn,tp=np.bincount(2*y+pred,minlength=4)
    return dict(tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),n_total=len(y),n_positive=int(y.sum()),
                n_alerted=int(tp+fp),precision=tp/(tp+fp) if tp+fp else np.nan,
                recall=tp/(tp+fn) if tp+fn else np.nan,specificity=tn/(tn+fp) if tn+fp else np.nan,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan)


def evaluate_rules(pred, decisions):
    z=pred[pred.algorithm.eq("LogisticRegression")&pred.stage.isin([ORIGINAL,CONTEXT,VERIFIED])]
    join=z.merge(decisions,on=["scope","fold","stage"],validate="many_to_many")
    join["predicted_label"]=(join.score>=join.threshold).astype(int)
    summaries=[]
    for (scope,stage,policy),s in join.groupby(["scope","stage","policy"],sort=False):
        m=decision_counts(s.y_true,s.predicted_label)
        rule=POLICY_COSTS.get(policy)
        summaries.append(dict(scope=scope,stage=stage,policy=policy,**m,
                              threshold_min=s.threshold.min(),threshold_max=s.threshold.max(),
                              cost_equal=m["fn"]+m["fp"],cost_fn3=3*m["fn"]+m["fp"],cost_fp3=m["fn"]+3*m["fp"],
                              optimized_cost=(rule[0]*m["fn"]+rule[1]*m["fp"]) if rule else np.nan))
    return pd.DataFrame(summaries),join


def summarize_model_effects(pred):
    out=[];diff=[]
    for (scope,alg),s in pred.groupby(["scope","algorithm"],sort=False):
        piv=s.pivot(index="row_id",columns="stage",values="score").sort_index()
        ids=s.drop_duplicates("row_id").set_index("row_id").loc[piv.index]
        assert not piv.isna().any().any()
        y=ids.y_true.to_numpy()
        w=bootstrap_weights(ids.artist_id)
        by_stage={}
        for stage in piv:
            score=piv[stage].to_numpy()
            ap=average_precision_score(y,score); auc=roc_auc_score(y,score)
            br,ba=bootstrap_metrics(y,score,w)
            al,ah=interval(ba); rl,rh=interval(br)
            by_stage[stage]=(ap,auc,ba,br)
            f3=ids.assign(score=score).sort_values(["score","artist_id"],ascending=[False,True])
            t10=f3.groupby("festival_id",group_keys=False).head(10)
            t20=f3.groupby("festival_id",group_keys=False).head(20)
            out.append(dict(scope=scope,algorithm=alg,stage=stage,n=len(ids),n_artists=ids.artist_id.nunique(),
                            n_pos=int(y.sum()),ap=ap,ap_ci_low=al,ap_ci_high=ah,roc_auc=auc,roc_ci_low=rl,
                            roc_ci_high=rh,top10_per_fest_hits=int(t10.y_true.sum()),top10_per_fest_returns=len(t10),
                            top20_per_fest_hits=int(t20.y_true.sum()),top20_per_fest_returns=len(t20)))
        for left,right in [(VERIFIED,ORIGINAL),(VERIFIED_RETUNED,ORIGINAL),(CONTEXT,ORIGINAL),(RETUNED,ORIGINAL),("M3_no_exclusion",ORIGINAL),
                           ("M3_context_add_negative",CONTEXT),("M3_length_only","M2"),(CONTEXT,"M2"),(ORIGINAL,"M2")]:
            if left not in by_stage or right not in by_stage:continue
            a,b=by_stage[left],by_stage[right]
            l,h=interval(a[2]-b[2]);lr,hr=interval(a[3]-b[3])
            delta=piv[left]-piv[right]
            diffuse=dict(scope=scope,algorithm=alg,stage=left,reference=right,n=len(ids),
                         ap_difference=a[0]-b[0],ap_ci_low=l,ap_ci_high=h,roc_difference=a[1]-b[1],
                         roc_ci_low=lr,roc_ci_high=hr,mean_absolute_score_change=delta.abs().mean(),
                         n_score_changed=int(delta.abs().gt(1e-8).sum()))
            diff.append(diffuse)
    return pd.DataFrame(out),pd.DataFrame(diff)
