# B Day Fun Thing · Backend Schema, Transfer Flow, Exception Logic & Key Security

> **실제 운영 백엔드:** Supabase PostgreSQL (`public.wishlist`, `public.donations`)
> **공개 저장소 분리 원칙:** 실제 계좌번호, 개인 송금 링크(토스·카카오페이), 관리자 인증 정보, 비공개 Git 주소, Supabase URL/Anon Key를 모두 제거하고, 공개 웹 데모의 상태는 브라우저 `localStorage`에 저장되도록 분리했습니다.

---

## 1. 키 보안 및 샌드박스 분리 방식

```js
// Sanitized client initialization reference (Real URL & Anon Key excluded)
const supabase = createClient(
  '<YOUR_SUPABASE_URL>',
  '<YOUR_SUPABASE_ANON_KEY>'
);
```

- **공개 데모에서 실제 Supabase 키를 뺀 이유:** 정적 GitHub Pages에 실운영 `anon` 키와 쓰기 엔드포인트를 노출하면 외부 방문자의 테스트 입력·스팸·무료 할당량 소진 위험이 발생합니다.
- **검증 근거 보존:** 익명화된 스키마·예외 로직과 함께, 2026.12.10 읽기 전용 집계에 사용된 SQL([audit_queries.sql](./audit_queries.sql))을 공개해 백엔드 구조와 데이터 대조 방식을 코드로 확인할 수 있게 했습니다.

---

## 2. 확인된 운영 DB 테이블 컬럼 (`audit_queries.sql` 기준)

| 테이블 | 확인된 주요 컬럼 | 역할 |
| :--- | :--- | :--- |
| `public.wishlist` | `name`, `price`, `funded` | 선물 품목별 목표액(`price`) 및 화면 표시 누적액(`funded`) |
| `public.donations` | `id`, `gift`, `name`, `amount`, `created_at` | 개별 참여 요청 기록(표시명, 선물명, 금액, 생성 시각) |

*(참고: 위 스키마 외 미확인 컬럼은 임의로 추가하지 않았습니다.)*

---

## 3. 익명화된 운영본 송금 연결 및 기록 시점 흐름 (`commitDonation`)

실제 계좌번호와 개인 송금 링크는 모두 플레이스홀더로 대체했습니다.

- **2026.04.03 초기 구조:** 송금 앱 연결 후 사용자가 웹으로 돌아와 후원 완료 여부를 확인했습니다.
- **2026.04.10 변경 1 (기록 시점 이동):** 송금 앱에서 웹으로 돌아오지 않는 이탈을 고려해, 송금 앱 실행 전에 `commitDonation()`으로 참여 요청 저장을 먼저 시도하도록 바꿨습니다. 계좌 복사를 선택한 경우에는 복사를 실행한 뒤 저장을 시도합니다.
- **2026.04.10 변경 2 (인앱 브라우저 대응):** 토스 앱 연결이 어려운 인앱 브라우저에서는 토스 호출 대신 계좌 복사로 대체했습니다.

```js
// Anonymized production flow reference (NOT live code; NO real bank/account/URL)
function buildTossTransferLink(amount) {
  const bank = encodeURIComponent('<BANK_NAME>');
  const accountNo = '<ACCOUNT_NO_CLEAN>';
  let url = `<TOSS_TRANSFER_SCHEME>?bank=${bank}&accountNo=${accountNo}`;
  if (amount) url += `&amount=${amount}`;
  return url + '&origin=qr';
}

// 1) Account copy: safeCopy('<ACCOUNT_FULL>') -> await commitDonation()
// 2) Toss: await commitDonation() -> if (isInApp) safeCopy('<ACCOUNT_FULL>') else open buildTossTransferLink(amount)
// 3) KakaoPay: await commitDonation() -> open '<PERSONAL_KAKAO_PAY_LINK>' (no auto-filled amount claimed)
```

- **기존 등록 품목:** `public.donations`에 참여 요청을 저장한 뒤 `increment_funded` 누적액 갱신 함수(RPC)를 호출합니다.
- **새 품목 (사용자 직접 제안):** `public.donations`에 참여 요청을 저장한 뒤 `public.wishlist`에 요청액을 초기 누적액(`funded`)으로 등록합니다.
- **주의:** 실제 은행 입금 조회 API나 PG 결제가 아니며, 기록 함수 실패와 외부 앱 호출이 분리될 수 있으므로 참여 요청 건수를 실제 입금 완료 건수로 해석하지 않습니다.

---

## 4. 예외 처리 · 정렬 로직 (실제 운영본 vs 공개 데모 보완 구분)

### A. 200% 달성률 표시 및 막대 너비 제한 (`Math.min(100, pct)`)
목표 2만 원 상품에 기록 4만 원이 쌓이면 프로그레스 바 너비만 100%로 제한하고, 수치 표시(`200%`)는 제한하지 않습니다.

- **공개 데모 추가 보완 (`getFundingStatus`):** 목표액 300,000원에 기록 299,000원일 때 반올림 `100%` 표시와 달성 배지 오표시를 막기 위해, 달성·초과·임박 판정은 **반올림 전 원값**(`funded >= price`, `funded > price`, `rawRatio >= 0.7`)으로 분리했습니다.

### B. 실제 운영본의 정렬 로직 (`fundingScore` · 100만 단위 오름차순)
실제 운영본에서는 진행 상태별로 100만 단위의 기준값을 부여해 오름차순 정렬했습니다 *(과거 실제 코드 보존)*.

```js
// Historical production sorting formula
function fundingScore(item) {
  if (!item.price || item.price <= 0) return 5000000;          // 비정상 가격
  const pct = item.funded / item.price;                        // 반올림 전 비율
  if (pct >= 1) return 4000000 + item.price;                   // 4순위: 달성 완료
  if (pct >= 0.7) return 1000000 + (item.price - item.funded); // 1순위: 70% 이상 (잔액 적은 순)
  if (pct > 0) return 2000000 + item.price;                    // 2순위: 진행 중
  return 3000000 + item.price;                                 // 3순위: 아직 참여 전
}
```

### C. 공개 데모에서 추가 보완한 고액 품목 대응 정렬 로직 (`compareFundingPriority`)
기존 100만 단위 점수식에서는 목표 500만 원·기록 350만 원(70%, 잔액 150만 원 → 점수 2,500,000)이 목표 2만 원·기록 5천 원(25% → 점수 2,020,000)보다 뒤로 밀릴 수 있습니다. 공개 데모에서는 구간(tier)과 보조 정렬 키를 분리해 이 문제를 보완했습니다 *(공개 데모 전용 개선 · 과거 운영본 성과로 소급하지 않음)*.

```js
// Public demo enhancement: tier-first comparator immune to high-price overflow
function getSortKey(item) {
  const price = Number(item && item.price || 0);
  const funded = Number(item && item.funded || 0);
  if (!price || price <= 0) return [4, 0];
  const rawRatio = funded / price;
  if (funded >= price) return [3, price];           // 4순위: 100% 이상
  if (rawRatio >= 0.7) return [0, price - funded];  // 1순위: 70% 이상 100% 미만 (잔액 적은 순)
  if (funded > 0) return [1, price];                // 2순위: 0% 초과 70% 미만
  return [2, price];                                // 3순위: 0%
}
```

---

## 5. 2026-12-10 Supabase 운영 DB 읽기 전용 집계 요약 (정적 기록)

- 집계 쿼리 원문: [audit_queries.sql](./audit_queries.sql)
- `public.wishlist` 합계 **449,741원** (목표 1,278,530원 · 35.18%, 11/20개 도달 55%) vs `public.donations` 합계 **428,511원** (22건 · 고유 표시명 20개)
- 표시액이 참여 요청액 합계보다 **21,230원** 많았으나(5개 품목 순합) 원인과 실제 계좌 입금액을 확정할 수 없어 두 값을 각각 보존했습니다.
