"""Reproduce the 2026 festival calendar, cutoff, and comment-polarity follow-up."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

for _thread_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_var] = "1"

import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_limits

import calendar_analysis as cal
import model_analysis as models
import polarity as text
from figures_followup import make_figures
from report_followup import render_report
from run_festival_placebo import sha

DATE = "2026-12-08"
SOURCE_DIR = Path(__file__).resolve().parent
INPUTS = ("04_modeling_dataset_2026.csv","01_festivals_2026.csv","02_videos_curated.csv","04_pre_t0_text_corpus.jsonl.gz")
RAW_FILES = ("audio_comments.jsonl","phase3_progress.json")
TABLES = [
    "period_summary","period_differences","calendar_counts","actual_horizon_counts","actual_label_stability",
    "label_cutoff_train_grid","label_cutoff_selected","label_cutoff_evaluation","label_cutoff_test_pairs",
    "score_threshold_evaluation","score_threshold_validation","model_metrics","model_effects","model_scores",
    "polarity_by_appearance","polarity_sample_summary","polarity_all_auto_flags","polarity_sample_reviews",
    "phase5_reproduction",
]
FILES = ("run_followup.py","calendar_analysis.py","model_analysis.py","polarity.py","figures_followup.py",
         "report_followup.py","run_phase5_all.py","run_festival_placebo.py","audit_annotations.csv",
         "verified_context_remaining.csv")
FIGS = ("fig01_period_comparison.png","fig02_score_review_tradeoff.png","fig03_model3_polarity_effect.png")
REPORT = "00_후속_연구_결과.md"


def calculate(data, lake, original):
    src=pd.read_csv(data / INPUTS[0],encoding="utf-8-sig")
    prior=models.prior_rows(original)
    full=prior[prior.sample_scope.eq("COMPLETE_505")]
    assert len(full)==src.audio_obs_complete_for_28d.sum()==505
    study=cal.CalendarStudy(data,lake)
    actual=study.describe_actual()
    date_matches,eligible=study.same_date()
    pairs=cal.add_measurements(pd.concat([study.within_artist(),date_matches],ignore_index=True))
    assert not pairs.duplicated(["design","endpoint","horizon","artist_id","actual_festival",
                                 "control_artist_id","control_festival"]).any()
    old=pairs[pairs.design.eq("within_28_replication")]
    by=old.groupby("artist_id")[["act_y","ctl_y"]].mean()
    assert len(old)==117 and len(by)==49 and by.act_y.sum()==11 and old.ctl_y.sum()==29
    stability=cal.actual_period_table(actual)
    summary,diffs=cal.compare_periods(pairs)
    g,sel,cutpred,cd=cal.calibration_periods(pairs,full,src)
    features,pop,flags=text.compute_features(data,src)
    review,audit_summary=text.summarize_audit(text.audit_sample(pop),SOURCE_DIR/"audit_annotations.csv")
    verified,all_flags=text.verified_audit_tables(flags,review,SOURCE_DIR/"verified_context_remaining.csv")
    features,_,_=text.compute_features(data,src,verified)
    assert (features.audio_verified_excluded+features.live_verified_excluded<=features.audio_old_accepted+features.live_old_accepted).all()
    predictions,score_picks,old_check=models.fit_oof(src,features,prior)
    score_metrics,score_pairs=models.summarize_model_effects(predictions)
    policies,_=models.evaluate_rules(predictions,score_picks)
    tables=dict(zip(TABLES,[summary,diffs,pairs,actual,stability,g,sel,cd,cutpred,policies,score_picks,
                            score_metrics,score_pairs,predictions,features,audit_summary,all_flags,review,old_check]))
    metadata=dict(same_date_eligible=eligible,raw_audio_comment_rows=study.source.raw_rows,
                  duplicate_audio_comment_rows=study.source.duplicates,
                  model_reproduction_checks=len(old_check),
                  model_reproduction_max_abs_diff=old_check.max_abs_diff.max())
    return tables,metadata


def native(v):
    if isinstance(v,np.generic):
        return v.item()
    raise TypeError(type(v).__name__)


def export(r, meta, data, lake, phase5_return, out, archive):
    out.mkdir(parents=True,exist_ok=True)
    src=out/"src"
    src.mkdir(exist_ok=True)
    contents=[]
    manifest=dict(study="2026 festival reaction follow-up",analysis_date=DATE,seed=42,
                  model_bootstrap_draws=1000,calendar_bootstrap_draws=cal.DRAWS,verified_execution=meta,
                  versions={"python":sys.version.split()[0],"numpy":np.__version__,"pandas":pd.__version__,
                            "scipy":scipy.__version__,"scikit-learn":sklearn.__version__,
                            "matplotlib":matplotlib.__version__},
                  horizon_days=list(cal.HORIZONS),legacy_recorded_label={"increment":3,"smoothed_ratio":1.5},
                  rerun_command="python src/run_followup.py --data GPT_PHASE5_MODELING_HANDOFF_20261207.zip --lake PATH_TO_COMMENT_LAKE --phase5-return ANTIGRAVITY_PHASE5_RETURN_20261207.zip --output rerun --zip ML_FOLLOWUP_20261208.zip",
                  data_inputs={"phase5_handoff_zip_or_extracted_data_directory":list(INPUTS),
                               "comment_lake_directory":list(RAW_FILES),
                               "phase5_return_zip":"02_predictions_row_level.csv",
                               "bundled_manual_audit":"src/audit_annotations.csv and src/verified_context_remaining.csv match the supplied corpus"},
                  field_notes={
                      "act_pre/ann/post and ctl_pre/ann/post":"Unique accounts in inclusive window start through day n-1. act/ctl after is the endpoint-specific comparison value.",
                      "y_true":"Original observed 28-day surge label. The model score and validation decision cutoff are separate.",
                      "paired_score_win":"Artist-weighted actual/negative-control pairwise concordance of log smoothed growth ratios, counting ties at 0.5.",
                      "control_positive_pairs vs control_rate":"Former counts each observed comparison pair. Latter weights each actual artist equally.",
                      "sample=verified_announcement":"Additional analysis on individually verified announcement dates.",
                      "no_rule":"Calibration fold failed the provisional background or training support requirements. Held-out predictions missing for this scenario.",
                      "complete_505 / common_444":"Both use the same pre-existing artists across grouping folds. Each prediction comparison uses identical evaluated appearances.",
                      "M3_context / M3_verified":"Proximity-based exclusions versus confirmed performance/media critiques. All original feature denominators are retained.",
                      "auto flags audit":"All normalized strings selected in 505 complete appearances are reviewed. The earlier blind stratified sample is reported separately.",
                      "intervals":"Percentile artist bootstrap on fixed data and folds. Comment sample uses Wilson intervals for the sampled distinct texts.",
                      "1.000001 score threshold":"No alerts. The model score range is 0 through 1."},
                  input_sha256={**{f:sha(data/f) for f in INPUTS},
                                **{f:sha(lake/f) for f in RAW_FILES},
                                "ANTIGRAVITY_PHASE5_RETURN_20261207.zip":sha(phase5_return)},
                  outputs={})
    for i,name in enumerate(TABLES,1):
        filename=f"{i:02d}_{name}.csv";df=r[name]
        df.to_csv(out/filename,index=False,encoding="utf-8-sig",float_format="%.12g")
        manifest["outputs"][filename]={"rows":len(df)}
        contents.append(filename)
    for file in FILES:
        srcfile=SOURCE_DIR/file
        dst=src/file
        if dst.resolve()!=srcfile.resolve():
            shutil.copyfile(srcfile,dst)
        contents.append("src/"+file)
    manifest["figure_font"]=make_figures(r,out)
    (out/REPORT).write_text(render_report(r,meta),encoding="utf-8")
    contents.extend([REPORT,*FIGS])
    for name in contents:
        manifest["outputs"].setdefault(name,{}).update(sha256=sha(out/name),bytes=(out/name).stat().st_size)
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,default=native,allow_nan=False,indent=2)+"\n",
                                     encoding="utf-8")
    if archive:
        archive.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED) as z:
            for name in [REPORT,"manifest.json"]+[f for f in contents if f!=REPORT]:
                z.write(out/name,name)
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None and len(z.namelist())==len(contents)+1
    print("outputs",out.resolve(),flush=True)


def run(data, lake, previous, out, archive):
    with threadpool_limits(limits=1):
        if data.is_file():
            with TemporaryDirectory() as tmp, zipfile.ZipFile(data) as z:
                root=Path(tmp)
                for filename in INPUTS:
                    (root/filename).write_bytes(z.read("data/"+filename))
                results,meta=calculate(root,lake,previous)
                export(results,meta,root,lake,previous,out,archive)
        else:
            folder=data/"data" if (data/"data"/INPUTS[0]).is_file() else data
            results,meta=calculate(folder,lake,previous)
            export(results,meta,folder,lake,previous,out,archive)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--lake",type=Path,required=True)
    p.add_argument("--phase5-return",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--zip",type=Path)
    args=p.parse_args()
    run(args.data,args.lake,args.phase5_return,args.output,args.zip)


if __name__=="__main__":
    main()
