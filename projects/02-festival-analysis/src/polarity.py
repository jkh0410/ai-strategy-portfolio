"""Prespecified, outcome-blind context rules and stratified comment audit."""
from __future__ import annotations

import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from run_phase5_all import BASE, NEG

SEED = 42
AUDIT_PER_CELL = 18
BASE_MATCH = re.compile("|".join(map(re.escape, BASE)))
OLD_EXCLUSION = re.compile("|".join(map(re.escape, NEG)))

# Keep exact adverse predicates, and require a nearby topic about performance or its recording.
# The cleaned input has lost punctuation. A narrow character span is a transparent approximation.
TOPICS_AND_CUES = [
    (
        re.compile(
            r"음향|음질|음정|박자|템포|사운드|마이크|보컬|가창력|연출|조명|무대|연주|라이브|"
            r"발성|반주|목소리|영상|카메라|믹싱|볼륨|음량|기타|드럼|베이스|합주|현장|소리"
        ),
        re.compile(
            r"엉망|형편없|최악|별로(?:였|다|네|임|인듯)|불안정|안\s*좋(?:았|네|다|음|고|아)|"
            r"못\s*하(?:네|더라|더군|는\s*듯)|못\s*했(?:다|네|음|어요)|"
            r"흔들(?:렸|려서|리네|립니다|린다)|안\s*맞(?:네|음|았|는|아)|"
            r"안\s*들(?:려서|려요|렸|리네|립니다|린다|리는)|들리질\s*않|"
            r"묻(?:혀서|혔|히네|힙니다)|먹먹(?:했|하네)|"
            r"(?:너무|진짜|되게)\s*(?:작(?:아서|고|다|음|네)|시끄러)|"
            r"기대\s*이하|듣기\s*힘들|아쉽(?:다|네요|네|고|습니다)|아쉬웠"
        ),
        re.compile(r"(?:안|전혀|하나도)\s*$|(?:나쁘지|별로\s*없|못\s*간|못\s*가서|못\s*봤|가고\s*싶)"),
    ),
    (
        re.compile(
            r"\b(?:sound|audio|vocals?|voice|mix(?:ing)?|stage|performance|"
            r"microphone|mic|guitars?|drums?|recording|volume|video|camerawork|lighting)\b"
        ),
        re.compile(
            r"\b(?:terrible|awful|horrible|unlistenable|atrocious|mediocre|"
            r"out of (?:tune|sync)|off key|too quiet|too loud|bad (?:mix|sound|audio|vocals?)|"
            r"cannot hear|can t hear|couldn t hear|could not hear|can barely hear|"
            r"poor (?:mix|quality|audio|sound|vocals?)|not (?:very )?good|muffled|messy)\b"
        ),
        re.compile(r"\b(?:not|never|hardly|isn t|wasn t|aren t|weren t)\s*$"),
    ),
    (
        re.compile(r"音響|音質|歌声|演奏|ステージ|マイク|音量|ボーカル|ライブ|カメラ|映像|照明|ミックス"),
        re.compile(r"ひどい|酷い|下手|不安定|聞こえない|聴こえない|音が小さ|音が大きすぎ|音割れ|残念|最悪|音質が悪"),
        re.compile(r"悪くない|ひどくない|酷くない|下手じゃない"),
    ),
]
MARKER = re.compile(
    r"별로|아쉽|아쉬|안\s*들|안\s*좋|소리가\s*작|엉망|못하|못했|음정|흔들|불안|답답|시끄러|망했|"
    r"bad\b|poor\b|quiet\b|loud\b|flat\b|terrible|off.key|cannot hear|"
    r"悪|ひど|残念|下手|小さ|聞こえ"
)


def near_criticism(text):
    for topics, cues, guard in TOPICS_AND_CUES:
        writers = list(topics.finditer(text))
        if not writers:
            continue
        for hit in cues.finditer(text):
            left = text[max(0, hit.start() - 9):hit.start()]
            near = text[max(0, hit.start() - 15):hit.end() + 14]
            # The guard uses selected patterns and intentionally keeps venue/recording critiques.
            if guard.search(left) or ("못 간" in near or "못 봤" in near):
                continue
            if any(max(hit.start() - topic.end(), topic.start() - hit.end(), 0) <= 26 for topic in writers):
                return True
    return False


@lru_cache(maxsize=None)
def tags(text):
    has_term=BASE_MATCH.search(text) is not None
    old_neg=OLD_EXCLUSION.search(text) is not None
    criticism=has_term and not old_neg and near_criticism(text)
    return has_term,old_neg,criticism


def token_id(medium, text):
    return hashlib.sha256(f"{medium}\n{text}".encode("utf-8")).hexdigest()[:20]


def percentage(hits, n):
    return round(100*hits/n,2) if n else np.nan


def compute_features(data_path, model, verified_ids=frozenset()):
    data=model.set_index(["festival_id","artist_id"])
    audit=defaultdict(Counter)
    flagged=defaultdict(Counter)
    records=[]
    with gzip.open(data_path / "04_pre_t0_text_corpus.jsonl.gz", "rt", encoding="utf-8-sig") as fp:
        for line in fp:
            entry=json.loads(line)
            key=entry["festival_id"],entry["artist_id"]
            row=data.loc[key]
            assert entry["t0_date"]==row.t0_date
            counts={}
            eligible=bool(row.audio_obs_complete_for_28d and pd.notna(row.x3_immersion_gap_pp)
                          and pd.notna(row.x3_len_ratio_live_over_audio))
            for medium,col in [("audio","audio_x180_texts"),("live","live_pre_t0_texts")]:
                texts=[s.lower() for s in entry[col]]
                stats=dict(n=len(texts),all_mentions=0,old_excluded_mentions=0,
                           old_accepted=0,context_excluded=0,verified_excluded=0)
                for s in texts:
                    has_term,old_neg,flag=tags(s)
                    stats["all_mentions"]+=int(has_term)
                    stats["old_excluded_mentions"]+=int(has_term and old_neg)
                    stats["old_accepted"]+=int(has_term and not old_neg)
                    stats["context_excluded"]+=int(flag)
                    if flag and row.audio_obs_complete_for_28d:
                        flagged[medium][s]+=1
                    if eligible and has_term and not old_neg:
                        cell="context_removed" if flag else "retained_marker" if MARKER.search(s) else "retained_other"
                        audit[(medium,cell)][s]+=1
                    if verified_ids and has_term and not old_neg:
                        stats["verified_excluded"]+=int(token_id(medium,s) in verified_ids)
                for name,val in stats.items():
                    counts[f"{medium}_{name}"]=val
            def gap(kind):
                return round(percentage(counts["live_"+kind],counts["live_n"])
                             -percentage(counts["audio_"+kind],counts["audio_n"]),2)
            base=gap("old_accepted")
            assert (pd.isna(base) and pd.isna(row.x3_immersion_gap_pp)) or abs(base-row.x3_immersion_gap_pp)<1e-5
            for medium in ("audio","live"):
                counts[medium+"_context_kept"]=counts[medium+"_old_accepted"]-counts[medium+"_context_excluded"]
                counts[medium+"_verified_kept"]=counts[medium+"_old_accepted"]-counts[medium+"_verified_excluded"]
            records.append(dict(festival_id=key[0],artist_id=key[1],canonical_ko=row.canonical_ko,
                                immersion_gap_rebuilt=base,ungated_gap=gap("all_mentions"),
                                adjusted_gap=gap("context_kept"),criticism_gap=gap("context_excluded"),
                                verified_gap=gap("verified_kept"),
                                common_444=eligible,**counts))
    f=pd.DataFrame(records)
    assert len(f)==len(model) and not f.duplicated(["festival_id","artist_id"]).any()
    return f,audit,flagged


def audit_sample(audit):
    """Simple random sample of distinct text within each predeclared medium/flag stratum."""
    rows=[]
    for (medium,cell),pool in sorted(audit.items()):
        items=sorted(pool)
        rng=np.random.default_rng(SEED)
        for i in rng.choice(len(items),min(AUDIT_PER_CELL,len(items)),replace=False):
            txt=items[i]
            rows.append(dict(audit_id=token_id(medium,txt),medium=medium,stratum=cell,
                             stratum_text_n=len(items),stratum_occurrences=sum(pool.values()),
                             repeated_occurrences=pool[txt],text=txt))
    out=pd.DataFrame(rows).sort_values("audit_id").reset_index(drop=True)
    out["display_id"]=np.arange(1,len(out)+1)
    assert out.audit_id.is_unique
    return out


def summarize_audit(sample, annotations):
    labels=pd.read_csv(annotations,encoding="utf-8-sig")
    assert labels.audit_id.is_unique and set(sample.audit_id)==set(labels.audit_id)
    assert set(labels.target_critique).issubset({"yes","no","unclear"})
    joint=sample.drop(columns="text").merge(labels,on="audit_id",validate="one_to_one")
    results=[]
    for (m,s),sub in joint.groupby(["medium","stratum"]):
        counts=sub.target_critique.value_counts().to_dict()
        total=len(sub); y=counts.get("yes",0); uncertain=counts.get("unclear",0)
        ci=binomtest(y,total).proportion_ci(.95,method="wilson")
        results.append(dict(medium=m,stratum=s,population_distinct=int(sub.stratum_text_n.iloc[0]),
                            population_occurrences=int(sub.stratum_occurrences.iloc[0]),audited=total,
                            target_criticism=y,unclear=uncertain,other=counts.get("no",0),
                            clear_criticism_fraction=y/total,wilson_ci_low=ci.low,wilson_ci_high=ci.high))
    return joint,pd.DataFrame(results)


def verified_audit_tables(flagged, sample, more):
    """Account for all flags; include confirmed false negatives from the separate audit."""
    extra=pd.read_csv(more,encoding="utf-8-sig")
    assert extra.audit_id.is_unique and set(extra.target_critique)<={"yes","no","unclear"}
    inventory=pd.concat([sample[["audit_id","target_critique","audit_note_ko"]],extra],ignore_index=True)
    assert inventory.audit_id.is_unique
    extras=[]
    for medium,counter in sorted(flagged.items()):
        for txt,n in counter.items():
            extras.append(dict(audit_id=token_id(medium,txt),medium=medium,occurrences_in_complete_505=n))
    flags=pd.DataFrame(extras)
    recorded=flags.merge(inventory,on="audit_id",how="left",validate="one_to_one")
    assert recorded.target_critique.notna().all()
    assert set(extra.audit_id)==set(flags.audit_id)-set(sample.audit_id)
    verified=frozenset(inventory.loc[inventory.target_critique.eq("yes"),"audit_id"])
    return verified,recorded
