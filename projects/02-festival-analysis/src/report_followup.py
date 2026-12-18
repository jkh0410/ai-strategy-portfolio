"""Report the measured results from the generated analysis tables."""
from __future__ import annotations

import numpy as np

from model_analysis import COMMON, CONTEXT, FULL, ORIGINAL, REDUCED, VERIFIED, VERIFIED_RETUNED

DESIGN_KO = {
    "within_same_pairs": "같은 밴드, 날짜 변경",
    "within_28_replication": "같은 밴드, 기존 28일",
    "same_date_matched_artists": "같은 날짜, 다른 밴드",
}
ENDPOINT_KO = {"either": "발표·공연 중 큰 값", "announcement": "발표 후만", "performance": "공연 후만"}
POLICY_KO = {
    "default_0.5": "점수 0.5",
    "balanced": "검증에서 재현율·특이도 균형",
    "high_recall": "검증 재현율 70% 이상",
    "high_prec": "검증 정밀도 우선",
    "Miss_cost_3x": "급증을 놓치는 비용 3배",
    "Equal_cost": "두 오판의 비용 동일",
    "Review_cost_3x": "잘못 추천하는 비용 3배",
    "none": "추천 0건 기준선",
    "all": "전건 추천 기준선",
}
STAGE_KO={
    "M2":"모델 2",
    "M3_length_only":"모델 2 + 라이브/음원 길이 비율",
    ORIGINAL:"기존 모델 3",
    VERIFIED:"확인한 비판 제외 · 설정 고정",
    VERIFIED_RETUNED:"확인한 비판 제외 · 재튜닝",
    CONTEXT:"자동 문맥 제외 · 설정 고정",
    "M3_no_exclusion":"부정 제외 없이 모든 어휘 일치 포함",
    "M3_context_add_negative":"자동 문맥 제외 + 비판 비율 차이",
}


def mp(x):
    return f"{100*x:.1f}%" if np.isfinite(x) else "—"


def point(x):
    return f"{100*x:+.1f}"


def band(a,b):
    return f"[{point(a)}, {point(b)}]"


def dec(x,n=5):
    return f"{x:.{n}f}"


def table(head, rows):
    def text(item):
        return str(item).replace("|","／").replace("\n"," ")
    return "\n".join(["| "+" | ".join(head)+" |","| "+" | ".join(["---"]*len(head))+" |"]
                     +["| "+" | ".join(map(text,row))+" |" for row in rows])


def render_report(r, metadata):
    out=[]
    add=out.append
    periods=r["period_summary"]
    shifts=r["period_differences"]
    table_actual=r["actual_label_stability"]
    cal=r["calendar_counts"]
    tabcuts=r["label_cutoff_evaluation"]
    selected=r["label_cutoff_selected"]
    policy=r["score_threshold_evaluation"]
    metrics=r["model_metrics"]
    effects=r["model_effects"]
    ctx=r["polarity_by_appearance"]
    audit=r["polarity_sample_summary"]
    full_audit=r["polarity_all_auto_flags"]
    base=periods[periods["sample"].eq("all")]
    scope=metrics[(metrics.scope==COMMON)&metrics.algorithm.eq("LogisticRegression")].set_index("stage")
    diff=effects[(effects.scope==COMMON)&effects.algorithm.eq("LogisticRegression")&
                 effects.stage.eq(VERIFIED)&effects.reference.eq(ORIGINAL)].iloc[0]
    same=base[base.design.eq("same_date_matched_artists")&base.endpoint.eq("performance")].set_index("horizon")
    paired=base[base.design.eq("within_same_pairs")&base.endpoint.eq("either")].set_index("horizon")
    w14,w28,w42=paired.loc[14],paired.loc[28],paired.loc[42]
    main_policy=policy[(policy.scope==COMMON)&policy.stage.eq(ORIGINAL)].set_index("policy")
    focused=ctx[ctx.common_444]
    changed=int(focused.verified_gap.sub(focused.immersion_gap_rebuilt).abs().gt(1e-8).sum())
    verified_count=int(focused.audio_verified_excluded.sum()+focused.live_verified_excluded.sum())
    auto_count=int(focused.audio_context_excluded.sum()+focused.live_context_excluded.sum())
    first=tabcuts[tabcuts.design.eq("within_28_replication")&tabcuts.cap.eq(.10)].iloc[0]
    add("# 축제 반응 관측 기간·급증 기준·라이브 댓글 해석 후속 연구\n\n2026년 12월 8일 · 2026년 국내 음악 축제 자료")
    add(f"**공연 후 14일은 후속 관측의 우선 후보이고, 14일을 최적 기간으로 확정할 근거는 부족하다.** 같은 날짜의 출연·미출연 {int(same.loc[14,'n_artists'])}쌍에서 공연 후 14일 급증 차이는 {point(same.loc[14,'rate_difference'])}%p였다. 같은 팀의 날짜를 바꾼 대조에서도 14일 쪽 추정값이 높았지만, 기준 기간인 28일과의 차이를 확정하기 어렵다.")
    add(f"미출연 일정의 급증률을 학습에서 10% 이하로 제한해도 기존 28일 정답에는 기준을 고른 분할이 {int(first.folds_with_rule)}/{int(first.folds_total)}개에 그쳤다. 확인한 비판 댓글 {verified_count}개 항목을 제외한 모델 3의 로지스틱 회귀 평균정밀도는 **{dec(scope.loc[ORIGINAL,'ap'])} → {dec(scope.loc[VERIFIED,'ap'])}**였다. 같은 출연 건에서 확인한 교정 효과는 **{diff.ap_difference:+.5f}**였다.")
    add("## 1. 어느 기간이 축제 시기의 반응을 더 잘 구분하는가")
    add("축제마다 첫 라인업 발표 전을 평시로 놓고, 해당 팀 발표 후와 공연 후를 같은 길이로 관측했다. 각 창에서 같은 계정의 댓글은 한 명으로 센다. 기간만 바꿨을 때의 정답은 기존 기준인 순증 3명 이상과 1.5배 이상을 그대로 적용했다. 비율은 비교값과 평시값 양쪽에 1을 더한 뒤 나눴다.")
    add(table(["관측 길이","급증 출연/출연","평시 작성자 0명","28일과 판정이 달라진 출연"],[
        (f"{a.horizon}일",f"{a.positive_n}/{a.n}",int(a.baseline_zero),int(a.changed_vs_28)) for a in table_actual.itertuples()]))
    add("위 표는 28일 완전 관측 505건 중, 원래 영상 묶음과 발표·공연 구간을 유지하며 42일까지 비교할 수 있는 423건을 사용했다. 42일에서 추가로 빠진 경우는 발표 후 창이 공연에 들어가는 경우 64건과 평시 시작일에 영상이 아직 공개되지 않은 경우 18건이다. 전부 같은 423건을 비교했다. [출연별 원계산](04_actual_horizon_counts.csv)")
    add("**기간의 판별 기준은 실제와 대조의 급증률 차이, 그리고 실제의 증가 비율이 대조보다 높은 비중이다.** 동률은 절반으로 센다. 같은 아티스트에게 대조 일정이 여러 개면 팀 안에서 먼저 평균을 낸다. 기준 기간 28일보다 두 지표가 안정적으로 좋아지고 대조 방식에서도 일관될 때 기간 변경 근거로 삼는다.")
    rows=[]
    for design in ("within_same_pairs","same_date_matched_artists"):
        g=base[base.design.eq(design)]
        for ep in ("either","announcement","performance"):
            for v in g[g.endpoint.eq(ep)].sort_values("horizon").itertuples():
                rows.append((DESIGN_KO[design],ENDPOINT_KO[ep],f"{v.horizon}일",v.n_artists,v.n_calendar_pairs,
                             f"{v.actual_positive_n}/{v.n_artists} ({mp(v.actual_rate)})",mp(v.control_rate),
                             point(v.rate_difference),band(v.rate_ci_low,v.rate_ci_high),mp(v.paired_score_win)))
    add(table(["대조 설계","정답 창","길이","실제 팀","대조 짝","실제 급증","대조 급증률",
               "차이(%p)","차이 95% 구간(%p)","비율 순위 일치"],rows))
    add("**같은 밴드 대조**는 조사한 축제 중 한 곳에만 출연했고, 첫 발표일이 해당 팀의 발표일인 경우를 대상으로 했다. 그 팀이 출연하지 않은 축제 일정에 같은 공식 영상 묶음을 대입했다. 실제·대조 관측 창이 겹치거나 과거 댓글 기록이 끊긴 일정은 제외했다. 42일까지 비교 가능한 일정만을 고른 뒤 관측 기간을 14일과 28일로 줄였다. 발표·공연을 합친 분석과 각 창 단독 분석은 필요한 관측 창이 달라 포함 팀 수도 다르다.")
    exact=periods[(periods.design=="within_same_pairs")&periods.endpoint.eq("either")&periods["sample"].eq("verified_announcement")]
    add("개별 발표일 확인 팀에 한정한 민감도는 "+", ".join(f"{int(v.horizon)}일 {point(v.rate_difference)}%p({int(v.n_artists)}팀)" for v in exact.itertuples())+"였다. [기간 요약과 발표일 민감도](01_period_summary.csv)")
    ms=cal[(cal.design=="same_date_matched_artists")&cal.endpoint.eq("either")&cal.horizon.eq(42)]
    add(f"**같은 날짜 대조**는 42일이 관측되는 단일 출연팀 {metadata['same_date_eligible']}팀 중 비교 후보가 있는 {len(ms)}팀을 사용했다. 출연팀과 미출연팀의 국내·해외 구분을 맞췄고, 평시 작성자에 1을 더한 값이 두 배 이내이며 영상 수 차이가 한 편 이하인 경우만 매칭했다. 대조팀의 다른 확인된 축제 발표·공연 이후 42일 창이 평가 창과 겹치는 경우는 제외했다. 각 팀은 한 쌍에만 배정됐다. 42일 평시 작성자 중앙값은 출연팀 {ms.act_pre.median():g}명, 대조팀 {ms.ctl_pre.median():g}명이었고, 실제 축제는 {ms.actual_festival.nunique()}곳이다.")
    add("같은 날짜 대조의 영상은 42일 평시 시작 전에 공개된 기존 큐레이팅 목록에서 공식성·게시일 순으로 최대 5편을 골랐다. 같은 밴드 비교는 Phase 5의 영상 묶음을 그대로 재사용했다. 같은 날짜로 맞춰 계절 차이를 줄였어도 밴드별 신곡·방송·축제 외 공연은 남아 있다. [일정별 계산 근거](03_calendar_counts.csv)")
    q=shifts[(shifts.design=="same_date_matched_artists")&shifts.endpoint.eq("performance")&
             shifts["sample"].eq("all")&shifts.metric.eq("rate_difference")&shifts.horizon.eq(14)&shifts.reference.eq(28)].iloc[0]
    add(f"같은 날짜 대조의 공연 후 14일은 실제 {int(same.loc[14,'actual_positive_n'])}/{int(same.loc[14,'n_artists'])}팀, 대조 {int(same.loc[14,'control_positive_pairs'])}/{int(same.loc[14,'n_calendar_pairs'])}팀이 급증했다. 같은 짝에서 14일의 급증률 차이가 28일보다 {point(q.difference)}%p 컸지만, 95% 구간 {band(q.ci_low,q.ci_high)}%p에는 0이 들어 있다. 같은 밴드 대조에서는 공연 후 42일의 증가 비율 순위 지표가 28일보다 높았으나 급증률 차이는 두 기간 모두 음수였다. [같은 짝에서 계산한 기간 간 차이](02_period_differences.csv)")
    add("발표와 공연을 합친 정답에서 28일을 주 비교 기준으로 계속 쓸 근거는 비교 가능성이다. 공연 직후 반응만 따로 연구할 때는 14일을 우선 검증할 만하다. 이 결론은 관측한 다섯 축제의 달력과 표본에 묶여 있다. 대응 차이 구간은 아티스트 단위 또는 한 쌍 단위 5,000회 재표집으로 계산했다. 여러 길이와 반응 창 비교는 탐색적이다.")
    add("![실제와 미출연 대조의 급증률 차이](fig01_period_comparison.png)")
    add("## 2. 급증 정답 기준과 모델 점수 임계값")
    add("### 2.1 관측값을 0 또는 1로 기록하는 기준")
    add("정답 y=1은 고유 댓글 작성자 순증이 u0명 이상이고 보정한 비율이 r0배 이상인 경우다. y=0은 완전히 관측한 출연 건이 두 조건을 함께 충족하지 않은 경우다. 미출연 일정에서는 같은 규칙을 적용한 급증률을 평소 변동에서 발생할 수 있는 신호의 기준으로 썼다.")
    add("1. 아티스트 그룹을 다섯 분할로 고정한다. 같은 날짜 매칭에서는 출연팀과 미출연팀을 짝째 보관한다.\n2. 네 개의 학습 분할에서 순증 2·3·4·5·7·10명과 비율 1.25·1.40·1.50·1.75·2.00·2.50배의 조합을 비교한다.\n3. 팀별 가중치가 같은 대조 급증률이 목표 한도 이하인 조합을 찾는다. 대조와 짝지은 실제 학습팀의 급증이 5팀 이상이어야 한다. 더 넓은 실제 학습 표본에서는 급증이 30건 이상이고 축제 유형별로 최소 5건이어야 한다.\n4. 조건을 통과한 조합 중 실제 급증 포착률이 가장 높은 기준을 고른다. 동점이면 대조 급증률이 낮은 기준을 고른다. 그래도 동점이면 순증 기준과 배율 기준이 높은 순서로 고른다.\n5. 남겨 둔 분할에 기준을 한 번 적용한다. 선택 가능한 기준이 없는 분할은 그 사실을 기록한다.")
    add("5%·10%·15%·20%는 대조 급증에 대한 허용 수준을 달리한 운영 시나리오다. 급증 최소 건수도 평가가 가능한지 확인하기 위해 이번 분석에서 정한 설계값이다. 실제 섭외의 적정 비용이나 허용 위험은 여기에서 직접 관측하지 않았다.")
    rows=[]
    for w in tabcuts[tabcuts.cap.isin([.10,.15])].itertuples():
        rows.append((DESIGN_KO[w.design],ENDPOINT_KO[w.endpoint],mp(w.cap),f"{w.folds_with_rule}/{w.folds_total}",
                     f"{w.n_test_artists}/{w.n_total_artists}",
                     f"{int(w.actual_positive_n)}/{w.n_test_artists}" if w.n_test_artists else "—",
                     mp(w.control_rate),band(w.control_ci_low,w.control_ci_high),mp(w.baseline_control_rate)))
    add(table(["대조","정답 범위","학습 목표 한도","기준 선택 분할","시험팀/전체","시험 실제 급증",
               "시험 대조 급증률","대조율 95% 구간(%p)","같은 시험팀 기존 대조율"],rows))
    post=tabcuts[(tabcuts.design=="within_same_pairs")&tabcuts.cap.eq(.10)].iloc[0]
    add(f"기존 28일의 같은 밴드 대조는 10% 조건에서 일부 분할만 기준을 선택했다. 그 {int(first.n_test_artists)}팀의 보관 자료에서도 대조 급증률은 {mp(first.control_rate)}였다. 공연 후만 사용한 실험에서는 {int(post.folds_with_rule)}/{int(post.folds_total)}개 분할에서 기준을 고를 수 있었다. {int(post.n_test_artists)}팀 시험값은 실제 {int(post.actual_positive_n)}팀 급증, 팀별 대조 급증률 {mp(post.control_rate)}였고 급증률 차이의 95% 구간은 {band(post.ci_low,post.ci_high)}%p였다.")
    add("같은 날짜의 짝에서는 3명·1.25배가 10% 시나리오의 모든 분할에서 선택됐다. 이때 확인한 대조팀은 32팀이다. 같은 밴드의 다른 날짜를 쓰면 선택값이 달라지고 일부 분할에서 후보가 사라진다. 이번 자료에서는 기존 연구와 비교할 때 3명·1.5배를 관측 정의로 표시하고, 대조 급증률과 기간 민감도를 함께 제시할 근거가 있다. [학습 분할별 선택](07_label_cutoff_selected.csv) · [보관 자료 검증](08_label_cutoff_evaluation.csv)")
    add("### 2.2 모델 점수를 예측 라벨로 바꾸는 임계값")
    add("모델 점수는 모형의 양성 출력값이다. 임계값 이상이면 그 출연 건을 급증으로 예측한다. 원래 28일 정답과 모델 3 로지스틱 회귀의 같은 444건을 사용했다. 각 외부 시험 폴드의 임계값은 내부에서 아티스트를 가린 검증 점수로 정했다. 정밀도는 추천한 건 중 실제 급증 비율이고, 재현율은 실제 급증 82건 중 찾아낸 비율이다.")
    rows=[]
    for name in ["default_0.5","balanced","high_recall","high_prec","Miss_cost_3x","none"]:
        v=main_policy.loc[name]
        rows.append((POLICY_KO[name],f"{v.threshold_min:.3f}~{v.threshold_max:.3f}",
                     f"{int(v.n_alerted)}/{int(v.n_total)}",v.tp,v.fp,v.fn,mp(v.precision),mp(v.recall),v.cost_fn3))
    add(table(["규칙","검증 임계값 범위","추천 건/전체","적중","잘못 추천","놓친 급증","정밀도","재현율","3×놓침 + 잘못 추천"],rows))
    rr=main_policy.loc["high_recall"]; miss=main_policy.loc["Miss_cost_3x"]; none=main_policy.loc["none"]
    add(f"놓치지 않는 규칙은 {int(rr.tp)}/82건을 찾았고, {int(rr.n_alerted)}/444건을 확인해야 했다. 잘못 추천 1건을 비용 1, 놓친 급증 1건을 3으로 둔 예에서는 검증에서 비용을 줄이도록 정한 임계값의 시험 비용이 {int(miss.cost_fn3)}였다. 추천 0건의 같은 비용은 {int(none.cost_fn3)}였다. 업무에 넣을 기준은 실제 검토 가능 건수와 오류 비용을 먼저 정하고, 검증 자료에서 기준을 고른 뒤 보관 자료에서 단순 기준선보다 나은지 확인하는 방식으로 설정해야 한다. [점수 임계값 전체 성적](10_score_threshold_evaluation.csv) · [분할별 검증에서 정한 값](11_score_threshold_validation.csv)")
    add("![점수 임계값별 적중과 검토 부담](fig02_score_review_tradeoff.png)")
    add("## 3. 부정평가가 모델 3 성능에 미친 영향")
    original_count=int(focused.audio_old_accepted.sum()+focused.live_old_accepted.sum())
    auto_changed=int(focused.adjusted_gap.sub(focused.immersion_gap_rebuilt).abs().gt(1e-8).sum())
    add(f"기존 어휘 피처는 정제한 댓글 중 공연 관련 단어가 있고 부정 목록에 걸리지 않은 댓글의 비율을 라이브와 음원에서 각각 계산한 뒤 뺐다. 공통 444건에서 기존 규칙이 받아들인 항목은 {original_count:,}개였다. 같은 댓글이 여러 출연 기록에 들어갈 수 있어 항목 수는 고유 댓글 수와 다르다. 새 자동 규칙은 공연·음향 주제어 가까이에 평가 표현이 있는 {auto_count}개 항목을 걸렀고 {auto_changed}건의 어휘 비율 차이가 달라졌다.")
    add("자동 규칙의 적용 여부를 가린 채 각 영상 유형의 세 구간에서 정규화된 댓글 문장 18개씩을 무작위로 읽었다. 자동 제외, 비판 가능 단어가 있지만 남긴 문장, 그 밖에 남긴 문장이다. 현재 공연 또는 영상의 연주·음향·조명·촬영·연출을 구체적으로 비판한 문장을 확인 대상으로 삼았다. 참석 실패나 다른 공연 이야기, 노래를 더 듣고 싶다는 글은 구분했다. 칭찬과 비판이 섞였어도 대상의 구체적인 단점이 있으면 비판을 포함한 것으로 보았다.")
    add(table(["영상","표본 층","서로 다른 정제 문장","확인한 문장","명확한 비판","판정 보류"],[
        (v.medium,v.stratum,v.population_distinct,v.audited,v.target_criticism,v.unclear) for v in audit.itertuples()]))
    yes=int(full_audit.target_critique.eq("yes").sum()); undec=int(full_audit.target_critique.eq("unclear").sum())
    retained=int(r["polarity_sample_reviews"].query("stratum != 'context_removed' and target_critique == 'yes'").shape[0])
    add(f"완전 관측 자료에서 자동 규칙이 걸러낸 서로 다른 문장 {len(full_audit)}개를 전부 읽었고 {yes}개에서 비판을 확인했다. {undec}개는 판정을 보류했다. 자동 규칙이 남긴 표본에서도 비판 {retained}개를 추가로 확인했다. 예를 들어 실제 무대에서 기타 소리가 끊겼다는 글은 비판에 넣었고, 방청 기회를 놓쳐 아쉽다는 글은 제외 대상에서 뺐다. [검토 표본 집계](16_polarity_sample_summary.csv) · [자동 제외 문장 전체 검토](17_polarity_all_auto_flags.csv)")
    add(f"확인한 비판 문장에 해당하는 항목 중 공통 표본에서는 음원 {int(focused.audio_verified_excluded.sum())}개, 라이브 {int(focused.live_verified_excluded.sum())}개를 어휘 비율의 분자에서 제외했다. 분모와 댓글 길이 비율, 정답, 아티스트 그룹, 기본 모델 설정은 고정했다. {changed}/{len(focused)}건의 어휘 격차가 달라졌다. 규칙을 평가하는 동안 문장을 읽은 검토자는 한 명이다. 전체 댓글의 문맥 분류는 완료된 범위 밖에 있다.")
    add(table(["로지스틱 회귀 · 공통 444건","평균정밀도","ROC-AUC","축제별 상위 10 적중/추천"],[
        (STAGE_KO[st],dec(scope.loc[st,"ap"]),dec(scope.loc[st,"roc_auc"]),
         f"{int(scope.loc[st,'top10_per_fest_hits'])}/{int(scope.loc[st,'top10_per_fest_returns'])}")
        for st in ("M2","M3_length_only",ORIGINAL,VERIFIED,CONTEXT,"M3_no_exclusion","M3_context_add_negative")]))
    add("평균정밀도는 실제 급증 출연 건이 모델 점수 순위의 앞쪽에 얼마나 모이는지를 요약한다. 같은 아티스트를 평가에서 통째로 제외한 5분할에서 모았고, 내부 아티스트 그룹 분할로 설정을 골랐다. 교정의 주 비교는 기존 모델 3이 고른 설정을 그대로 적용했다. 설정을 다시 고른 경우와 라이브 없이 비교한 경우도 별도로 계산했다.")
    changes=effects[effects.scope.eq(COMMON)&effects.stage.eq(VERIFIED)&effects.reference.eq(ORIGINAL)]
    add(table(["설정 고정과 문맥 확인 교정","평균정밀도 차이","아티스트 95% 구간","ROC-AUC 차이"],[
        (v.algorithm,f"{v.ap_difference:+.5f}",f"[{v.ap_ci_low:+.5f}, {v.ap_ci_high:+.5f}]",f"{v.roc_difference:+.5f}")
        for v in changes.itertuples()]))
    additional=effects[(effects.scope.isin([FULL,REDUCED]))&effects.stage.eq(VERIFIED)&effects.reference.eq(ORIGINAL)]
    add("505건 보완 표본과 수집일 누적값을 역산한 댓글 규모·공개 무대 등급을 뺀 444건에서도 다시 계산했다. "+
        ", ".join(("505건" if v.scope==FULL else "두 변수 제외")+
                  f" 평균정밀도 차이 {v.ap_difference:+.5f} [{v.ap_ci_low:+.5f}, {v.ap_ci_high:+.5f}]"
                  for v in additional.itertuples())+".")
    add("비판이 어휘 점수에 섞인 사례는 확인됐다. 이번에 확인해 제거할 수 있었던 사례의 교정으로는 모델 3의 성능 저하를 설명하기 어렵다. 자동으로 더 넓게 제거한 경우도 차이의 구간은 0을 포함했다. 학습과 시험을 모두 다시 뽑는 변동과 전체 댓글을 문맥별로 분류했을 때의 효과는 이 구간에 들어가지 않는다. [비교별 평균정밀도 차이](13_model_effects.csv) · [출연별 교정량](15_polarity_by_appearance.csv)")
    add("![부정평가를 제외한 모델과 기존 모델 3의 짝지은 평균정밀도 차이](fig03_model3_polarity_effect.png)")
    add("## 자료와 재현")
    add(f"원댓글 기록 {metadata['raw_audio_comment_rows']:,}개에서 영상·댓글 ID 기준으로 재등장한 {metadata['duplicate_audio_comment_rows']}개를 제거했다. 실제 28일 완전 관측 505건의 작성자 수를 원자료로 다시 계산했다. 기존 Phase 5 예측값을 {metadata['model_reproduction_checks']}개 모델·폴드 조합에서 재현했고 가장 큰 점수 차이는 {metadata['model_reproduction_max_abs_diff']:.2g}였다. 출력에는 원댓글 본문과 작성자 계정이 없다. [기존 모델 재현 검사](19_phase5_reproduction.csv)")
    add("미출연 일정은 관측 연구의 부정 대조에 해당하는 설계다. 미출연 일정도 급증하는 결과는 계절성이나 외부 활동처럼 함께 움직이는 요인을 점검하는 근거로 읽었다. 점수 임계값은 모델 학습 자료와 분리된 검증 예측에서 정했다. [Lipsitch 외의 부정 대조 논문](https://pmc.ncbi.nlm.nih.gov/articles/PMC3053408/) · [scikit-learn의 의사결정 임계값 안내](https://scikit-learn.org/stable/modules/classification_threshold.html)")
    add("작업 폴더에서 Python으로 src/run_followup.py를 실행하면 표와 그림을 다시 만들 수 있다. 필요한 입력과 명령, 파일별 해시는 아래에 있다. [재현 환경 및 파일 목록](manifest.json)")
    return "\n\n".join(out)+"\n"
