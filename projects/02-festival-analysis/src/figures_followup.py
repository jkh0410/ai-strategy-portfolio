"""Publication figures for paired results, decision load and the model ablation."""
from __future__ import annotations

import numpy as np

from model_analysis import COMMON, CONTEXT, ORIGINAL, VERIFIED

TEAL = "#087C6C"
NAVY = "#234B70"
INK = "#173249"
MUTED = "#486476"
GRID = "#DCE6EC"
COLORS = (TEAL, NAVY, "#BC6D3A")


def make_figures(r, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.ft2font import FT2Font

    font=None
    for candidate in ("Malgun Gothic","NanumGothic","Noto Sans CJK KR","AppleGothic"):
        try:
            filename=font_manager.findfont(candidate,fallback_to_default=False)
            if all(ord(c) in FT2Font(filename).get_charmap() for c in "축제기간급증부정아티스트"):
                font=candidate
                break
        except (ValueError,RuntimeError,OSError):
            continue
    def words(ko,en):
        return ko if font else en

    plt.rcParams.update({"font.family":font or "DejaVu Sans","font.size":11,"axes.unicode_minus":False,
                         "figure.facecolor":"white","axes.axisbelow":True,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.edgecolor":"#AABCC6","axes.titlepad":12,
                         "text.color":INK,"axes.labelcolor":MUTED,"xtick.color":MUTED,"ytick.color":MUTED})

    def create(title, subtitle, n=2, width=12.5, height=5.2):
        fig, axes=plt.subplots(1,n,figsize=(width,height),constrained_layout=False,squeeze=False)
        fig.subplots_adjust(left=.09 if n>1 else .17,right=.96,top=.75,bottom=.16,wspace=.38)
        fig.text(.055,.94,title,fontsize=18,weight="bold",va="top")
        fig.text(.055,.85,subtitle,fontsize=10,color=MUTED,va="top")
        return fig,axes[0]

    def finish(fig,name):
        fig.savefig(out/name,dpi=165,facecolor="white")
        plt.close(fig)

    period=r["period_summary"]
    specs=[
        ("within_same_pairs","either",words("같은 밴드 · 발표 또는 공연","Same artist, announcement or show")),
        ("same_date_matched_artists","performance",words("같은 날짜 · 공연 후만","Same dates, after show only")),
    ]
    fig,axes=create(words("실제 출연과 미출연 대조의 급증률 차이","Actual minus comparison surge rate"),
                    words("기간별로 같은 짝 유지 · 순증 3명 및 1.5배 기준 · 아티스트 재표집 95% 구간",
                          "Matched units fixed across lengths. Cutoff +3 and 1.5x. Artist-bootstrap 95% intervals."))
    for ax,(design,ep,title) in zip(axes,specs):
        z=period[(period.design==design)&(period.endpoint==ep)&period["sample"].eq("all")].sort_values("horizon")
        ax.set_title(title+f" (n={int(z.n_artists.iloc[0])})",loc="left",fontweight="bold",fontsize=12)
        ax.axhline(0,color=MUTED,lw=1)
        ax.grid(axis="y",color=GRID)
        y=100*z.rate_difference.to_numpy()
        lo=100*z.rate_ci_low.to_numpy(); hi=100*z.rate_ci_high.to_numpy()
        for i,day in enumerate(z.horizon):
            ax.errorbar(i,y[i],yerr=[[max(0,y[i]-lo[i])],[max(0,hi[i]-y[i])]],
                        color=COLORS[i],marker="o",ms=7,capsize=4,lw=2)
            ax.text(i+.09,y[i]+1,f"{y[i]:+.1f}",color=COLORS[i],fontsize=10,weight="bold")
        ax.set(xticks=[0,1,2],xticklabels=[f"{h}"+words("일"," d") for h in z.horizon],
               ylim=(-33,39),xlim=(-.35,2.4),ylabel=words("급증률 차이 (%p)","Difference (pp)"))
    finish(fig,"fig01_period_comparison.png")

    fig,axes=create(words("모델 점수 기준을 낮추면 검토 건수가 늘어난다","Lower score thresholds increase the review load"),
                    words("기존 모델 3 로지스틱 회귀 · 444개 출연 건 · 실제 급증 82건",
                          "Original Model 3 logistic regression. 444 appearances. 82 observed surges."),
                    n=1,width=10,height=5.5)
    ax=axes[0]
    policy=r["score_threshold_evaluation"]
    z=policy[(policy.scope==COMMON)&(policy.stage==ORIGINAL)].set_index("policy")
    keep=[
        ("default_0.5",words("0.5","0.5")),
        ("Miss_cost_3x",words("놓침 비용 3배","Miss cost 3x")),
        ("high_prec",words("정밀도 우선","Precision first")),
        ("balanced",words("균형","Balanced")),
        ("high_recall",words("재현율 우선","Recall first")),
        ("all",words("전건 검토","Review all")),
    ]
    for (name,label),(dx,dy) in zip(keep,[(7,6),(-2,-19),(6,7),(8,-2),(-5,9),(-62,-13)]):
        v=z.loc[name]
        color=TEAL if name=="high_recall" else NAVY
        ax.scatter(v.n_alerted,v.tp,color=color,s=57,zorder=3)
        ax.annotate(f"{label} ({int(v.n_alerted)}, {int(v.tp)})",(v.n_alerted,v.tp),xytext=(dx,dy),
                    textcoords="offset points",fontsize=9,color=color)
    ax.axhline(82,color=GRID,ls="--",lw=1)
    ax.set(xlim=(-12,465),ylim=(-5,92),xlabel=words("검토 대상 출연 건수","Appearances flagged for review"),
           ylabel=words("실제 급증 적중 건수","Observed surges found"))
    ax.grid(color=GRID)
    finish(fig,"fig02_score_review_tradeoff.png")

    fig,axes=create(words("부정평가를 제외했을 때의 평균정밀도 차이","Average precision after excluding criticism"),
                    words("같은 출연 444건과 같은 설정 · 기존 모델 3 대비 · 아티스트 재표집 95% 구간",
                          "444 identical appearances and fixed settings. Change from original Model 3 with 95% intervals."),
                    n=1,width=10.8,height=5.0)
    a=axes[0]
    fx=r["model_effects"]
    z=fx[(fx.scope==COMMON)&fx.reference.eq(ORIGINAL)].pivot(index="algorithm",columns="stage",
                                                            values=["ap_difference","ap_ci_low","ap_ci_high"])
    alg=["LogisticRegression","KNN","DecisionTree","RandomForest"]
    axis_y=np.arange(len(alg))
    a.axvline(0,color=MUTED,lw=1)
    for k,stage in enumerate((VERIFIED,CONTEXT)):
        pos=axis_y+(-.13 if k==0 else .13)
        q=z.loc[alg]
        mid=q[("ap_difference",stage)].to_numpy()
        lo=q[("ap_ci_low",stage)].to_numpy();hi=q[("ap_ci_high",stage)].to_numpy()
        a.errorbar(mid,pos,xerr=[np.maximum(0,mid-lo),np.maximum(0,hi-mid)],fmt="o",ms=6,
                   capsize=3,lw=1.7,color=COLORS[k],
                   label=words("확인한 비판만 제외","Confirmed criticism only") if k==0 else
                         words("자동 규칙으로 제외","Automatic context rule"))
    a.grid(axis="x",color=GRID)
    a.set(yticks=axis_y,yticklabels=[words("로지스틱 회귀","Logistic regression"),"KNN",words("결정나무","Decision tree"),
                                  words("랜덤포레스트","Random forest")],
          ylim=(3.5,-.5),xlim=(-.036,.043),xlabel=words("평균정밀도 차이","Average precision difference"))
    a.legend(loc="upper right",fontsize=9,frameon=False)
    finish(fig,"fig03_model3_polarity_effect.png")
    return font or "DejaVu Sans"
