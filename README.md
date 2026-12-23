# AI Strategy & Verification Portfolio

**직접 겪은 문제와 데이터를 AI 서비스·시제품으로 구현하고, 원문과 운영 기록까지 대조해 검증합니다** (`JEONG KYUNGHO` / `@jkh0410`)

직접 기획·구축·운영한 웹 서비스(`Google Sheets·Apps Script·Firebase`, `Supabase PostgreSQL` 연동 구조), 머신러닝 데이터 연구, 운영 DB 이중 집계 대조, 고객 조사 및 승인형 업무 자동화 시제품을 정리한 포트폴리오 저장소입니다. 실제 개인정보·계좌·운영 DB 키·사내 기밀 문서는 보안상 분리하고, 마스킹된 동기화 보호 코드·읽기 전용 집계 SQL과 브라우저(`localStorage`)에 예시 데이터를 저장하는 공개 데모를 함께 수록했습니다. *(Euro Planner 지도는 외부 OpenStreetMap 타일을 사용합니다.)*

---

## 라이브 서비스 · 공개 데모 · 수료 검증

- **GitHub Pages 포트폴리오 허브:** [https://jkh0410.github.io/ai-strategy-portfolio/](https://jkh0410.github.io/ai-strategy-portfolio/)
- **Englitch 실서비스 (Netlify):** [https://englitch.netlify.app/](https://englitch.netlify.app/) *(활성 어휘 카드 1,506장)*
- **Euro Planner 공개 데모:** [https://jkh0410.github.io/ai-strategy-portfolio/euro-planner/](https://jkh0410.github.io/ai-strategy-portfolio/euro-planner/)
- **B Day Fun Thing & DB 집계 대조 데모:** [https://jkh0410.github.io/ai-strategy-portfolio/bday-funding/](https://jkh0410.github.io/ai-strategy-portfolio/bday-funding/)
- **Google AI Professional Certificate (8개 과정):** [Coursera 공식 검증](https://coursera.org/verify/professional-cert/358WXGD279KA) · 수료일 2026.12.18 (영문 수료증 기준 · 한국어 검증 화면에는 시차로 2026.12.19 표시)

---

## 프로젝트 요약

주요 프로젝트 5건을 정리한 통합 포트폴리오 저장소입니다. 기존 링크가 깨지지 않도록 폴더명은 그대로 유지했습니다.

| 프로젝트 | 핵심 역량 | AI 활용 · 검증 기준 | 확인된 결과 · 한계 |
| :--- | :--- | :--- | :--- |
| **[Englitch](./projects/01-englitch/)** | AI 작업 분담 및 생성 결과 품질 관리 | Notion 장기 기억·3역할 분리(확인한 진도를 연동 도구(MCP)로 웹 플래너에 반영). AI 완료 보고 엑셀 마지막 836행의 2,508칸 누락을 418행×2로 보완, 3초 연상 기준 제안 및 비전 AI 1,367장 검토 | 활성 **1,506장**(기본 1,398장+추가 카드 108장 · MP3 음성 216개). 전체 1,436행 중 마지막 836행(2,508칸) 누락 보완 및 기본 이미지 1,367장 전수 검수(부적합 421장 중 125장 교체·296장 해제). 실제 회상 시간은 미측정 |
| **[WORFIN](./projects/05-business-cases/)** | 사업 문제를 실제 업무 절차로 설계 | 핵심 고객군: 연 소득 7,500만 원 이상·복식부기 의무 IT 프리랜서(당시 내부 타깃 선정 조건). 경쟁사 3곳 비교·출처 14개·미주 15개 검토. 기본 수동 모드(담당자 표지 승인 → AI 본문 생성 → 담당자 본문 승인 → Pillow 출력). 4개 메뉴 웹 시연은 가상 예시·효과 미측정 | Python 모듈 5개·프롬프트 6종 · 가상 데이터 4행으로 승인 분기 점검 · 가상 문구 1080×1080 PNG 5장 출력 확인([시험 결과](./projects/05-business-cases/cardnews-workflow.md)). Figma 자동 배치 미검증 · 실제 게시 전 시제품 단계 검증 |
| **[페스티벌 분석](./projects/02-festival-analysis/)** | 데이터 기반 대안 비교 및 기회비용 선택 | KOPIS 50위 밖·음원 차트(5/24, 20.8%) 한계로 질문 전환. 11개 축제 출연 521건·댓글 197,038건 → 공통 444건(관측 급증 82건, 18.5%). 주 분석 미출연 117건 `−1.4%p` · 최근접 49쌍 `p=0.581` · 비판 표현 50건 제외 후 모델 3 AP `+0.00013` | 본분석 6전략: 모델 3 점수순(41건·200자리)이 기존 댓글 규모순(42건·182자리) 대비 비반복 후보 +18자리(협업 필터링 단독 215자리). 같은 216자리 사후 비교에서 **기본 모델 1 점수순은 급증 44건을 맞혔고 비반복 후보는 202자리**를 차지(비반복 8/11 축제 증가·감소 0, 펜타포트 제외 시 적중 −1건으로 일반화 유보) |
| **[Euro Planner](./projects/03-euro-planner/)** | 실사용 환경 설계 및 데이터 유실 예방 | iPad 단일 HTML 유지, 16개 시트 437행(일정 210행·구분 52행). 초기 데이터 수신 전 저장 제한과 티켓 목록 첫 수신 확인, 실제 날짜 비교·유동 일정 도시 우선 표시 + [동기화 보호 코드](./projects/03-euro-planner/architecture_snippets/firebase_sync_guard.js) | 원본 프로젝트 2개 저장소 합산 183커밋(중복 제외). AI 수정본 차이 46셀 중 날짜 형식 39셀 구분, 나머지 7셀 우선 검토. 공개 예제 5기능 확인 |
| **[B Day Fun Thing](./projects/04-bday-funding/)** | 외부 서비스 연동 및 사용자 기록의 신뢰성 판단 | Stitch 폐기 → Claude 로직 우선·Supabase 연동. 토스(계좌·금액 전달)·카카오페이(개인 링크)·계좌 복사 연결(인앱 브라우저에서는 토스를 계좌 복사로 대체). 송금 앱 이탈 누락을 줄이려고 앱 실행 전 참여 요청 저장 시도(계좌 복사는 복사 직후 저장 · 기존 품목 누적액 갱신 / 새 품목 초기 누적액 등록). 공개 데모에 5단계 가상 송금·고액 정렬 보완 추가 + [집계 SQL](./projects/04-bday-funding/audit_queries.sql) | 2026.12.10 집계: 표시액 449,741원(11/20 도달)이 참여 요청액 428,511원(22건·고유 표시명 20개)보다 5개 품목 순합 **21,230원** 많아 원인 미확정으로 두 값 보존 |

---

## 저장소 구조

```text
ai-strategy-portfolio/
├── docs/                                # GitHub Pages 정적 허브 & 인터랙티브 데모
│   ├── index.html
│   ├── euro-planner/index.html          # 기능 재현 공개 데모 (예시 데이터)
│   ├── bday-funding/index.html          # 예외 처리 & DB 집계 대조 데모 (예시 데이터)
│   └── assets/
├── projects/
│   ├── 01-englitch/                     # Englitch 3단계 발전사 · QA 기준 & UI 캡처
│   ├── 02-festival-analysis/            # 페스티벌 연구 요약, 차트, 정제된 Python 스크립트
│   ├── 03-euro-planner/                 # Euro Planner 요약, 데모 캡처 & 마스킹 동기화 코드
│   ├── 04-bday-funding/                 # B Day Fun Thing 스키마·예외 로직 & audit_queries.sql
│   └── 05-business-cases/               # WORFIN 고객 조사·시연·카드뉴스 시제품 요약 (기밀 제외)
└── README.md
```

---

## 프로젝트에서 지킨 네 가지 원칙

1. **피드백 수용과 기획 전환:** 대학 광고동아리 Co.ad 산학 광고제에서 피드백을 수용해 '랭닭 올림픽'에서 '랭닭 컴퍼니'로 기획을 전환하고 팀 우수상을 받았습니다.
2. **다음 사람이 이어받는 기록:** 공군 국방통합데이터센터 2센터 관제(사이버체계운용 30110)에서 교대 엑셀 기록과 후임 교육 자료를 정리했습니다.
3. **완료 보고 대신 원본 대조:** AI 완료 보고 엑셀의 마지막 836행 빈칸 적발 및 기기 전환 시 빈 화면 덮어쓰기 차단을 구현했습니다.
4. **AI 실행과 사람 판단·집계의 분리:** 담당자의 표지·본문 승인 이후 다음 단계가 실행되는 수동 모드와, 원인 미확정 차액(21,230원) 분리 보존 원칙을 지켰습니다.
