# B Day Fun Thing · Backend Schema, Exception Logic & Key Security

> **실제 운영 백엔드:** Supabase PostgreSQL (`public.wishlist`, `public.donations`)  
> **공개 저장소 분리 원칙:** 실제 계좌번호, 카카오페이 송금 링크, 관리자 인증 정보, Supabase URL/Anon Key를 모두 제거하고, 공개 웹 데모의 상태는 브라우저 `localStorage`에 저장되도록 분리했습니다.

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
- **검증 근거 보존:** 대신 아래 익명화된 스키마·예외 로직과 함께, 2026.12.10 읽기 전용 집계에 사용된 SQL([audit_queries.sql](./audit_queries.sql))을 공개해 백엔드 구조와 데이터 대조 방식을 코드로 확인할 수 있게 했습니다.

---

## 2. 확인된 운영 DB 테이블 컬럼 (`audit_queries.sql` 기준)

| 테이블 | 확인된 주요 컬럼 | 역할 |
| :--- | :--- | :--- |
| `public.wishlist` | `name`, `price`, `funded` | 선물 품목별 목표액(`price`) 및 화면 표시 누적액(`funded`) |
| `public.donations` | `id`, `gift`, `name`, `amount`, `created_at` | 개별 후원 기록(표시명, 선물명, 금액, 생성 시각) |

*(참고: 위 스키마 외 미확인 컬럼은 임의로 추가하지 않았습니다.)*

---

## 3. 예외 처리 로직 (실제 Git · 공개 데모 기준)

### A. 200% 달성률 표시 및 막대 너비 제한 (`Math.min(100, pct)`)
목표 2만 원 상품에 후원 기록 4만 원이 쌓이면 프로그레스 바 너비만 100%로 제한하고, 수치 표시(`200%`)는 제한하지 않습니다.

```js
function calcFundingPct(funded, price) {
  if (!price || price <= 0) return 0;
  return Math.round((Number(funded || 0) / Number(price)) * 100);
}
// 막대 너비: const barW = Math.min(100, pct);
```

### B. 100만 단위 계층 오름차순 정렬 (`fundingScore`)
실제 앱과 공개 데모는 **점수가 낮은 순(오름차순)**으로 정렬하며, 진행 상태별로 **100만 단위의 기준값**(반올림 전 70% 이상 우선, 완료 후순위)을 부여합니다.

```js
function fundingScore(item) {
  if (!item.price || item.price <= 0) return 5000000;          // 비정상 가격
  const pct = item.funded / item.price;                        // 반올림 전 비율
  if (pct >= 1) return 4000000 + item.price;                   // 4순: 달성 완료
  if (pct >= 0.7) return 1000000 + (item.price - item.funded); // 1순: 70% 이상 (잔액 적은 순)
  if (pct > 0) return 2000000 + item.price;                    // 2순: 모금 진행 중
  return 3000000 + item.price;                                 // 3순: 아직 후원 전
}
// items.sort((a, b) => fundingScore(a) - fundingScore(b));
```

### C. 송금 앱 이동 전 저장 분기 (`commitDonation`)
웹 복귀 절차를 없애기 위해 송금 앱을 열기 전에 참여 요청을 먼저 저장합니다.
- **기존 등록 품목:** 참여 요청 저장 후 `increment_funded` 누적액 갱신 함수(RPC)를 호출합니다.
- **새 품목 (사용자 직접 추가):** 참여 요청 저장 후 요청액을 초기 누적액으로 등록합니다.
- **송금 앱 이동:** 위 기록 절차 이후 실행합니다 *(실제 은행 입금 확인은 별도)*.

---

## 4. 2026-12-10 Supabase 운영 DB 읽기 전용 집계 요약

- 집계 쿼리 원문: [audit_queries.sql](./audit_queries.sql)
- `public.wishlist` 합계 **449,741원** (목표 1,278,530원 · 35.18%, 11/20개 도달 55%) vs `public.donations` 합계 **428,511원** (22건 · 고유 표시명 20개)
- 표시액이 기록 합계보다 **21,230원** 많았으나(5개 품목 순합) 원인을 확인하지 못해 두 값을 그대로 남겼습니다. *(실제 계좌 입금액 및 취소·테스트 여부는 미확인)*
