/**
 * Euro Planner (v45.9) · Sanitized Architecture & Sync Guard Reference
 *
 * NOTICE:
 * - Based on archived Euro Planner code through v45.9 and Apps Script v4
 *   for portfolio architecture verification.
 * - All real credentials, Firebase database URLs, companion names, PINs, and personal
 *   travel records have been removed and replaced with <PLACEHOLDER> values.
 * - The public interactive demo in /docs/euro-planner/ stores demo state in browser
 *   localStorage (map tiles load from external OpenStreetMap) so external visitors
 *   cannot write to or exhaust any production database.
 *
 * Data flow in the archived code (live deployment of v45.9 unverified):
 *   Excel Plan -> Google Sheets -> Apps Script (v4 verified) -> Firebase RTDB <-> Web App <-> localStorage
 *   - Apps Script (v4) installs sheet change trigger and pushes to Firebase RTDB:
 *     * Reservations & packing: preserves app-added items during merge
 *     * Itinerary: replaced from sheet basis; city memos merged
 *   - Scope boundary: Apps Script v4 code verified; v6 full body & live trip sync rate unverified.
 */

// 1. Placeholder Config (Real keys kept only in private environment)
const FIREBASE_CONFIG = {
  apiKey: '<YOUR_FIREBASE_API_KEY>',
  authDomain: '<YOUR_PROJECT>.firebaseapp.com',
  databaseURL: 'https://<YOUR_PROJECT>-default-rtdb.asia-southeast1.firebasedatabase.app',
  projectId: '<YOUR_PROJECT_ID>',
};

// 2. v43 Ticket Initial-Receive Save Guard + Debounce + Echo Guard
// Note: v41 guarded check/personal data; v43 decoupled ticket writes and guarded initial ticket receive.
// Prevents empty client state from overwriting remote attachments before first snapshot arrives.
const DEBOUNCE_MS = 400;
const ECHO_GUARD_MS = 2000;

let _ticketsLoaded = false; // v43 ticket guard: false until initial remote ticket snapshot resolves
let _lastWrittenAt = 0;
let _saveTimer = null;

function onRemoteTicketsSnapshot(remoteTickets) {
  // Decoupled from check-state reset (v43): empty checks no longer clear tickets.
  _ticketsLoaded = true;
  if (Date.now() - _lastWrittenAt < ECHO_GUARD_MS) return;
  // Simplified reference: ticket merge logic omitted here; shows only initial-receive & echo guard.
  return remoteTickets || {};
}

// The caller checks write access and initial data readiness. This example isolates the ticket check.
function saveTickets(localTickets, writeFn) {
  if (!_ticketsLoaded) {
    // Blocked before initial remote ticket receive to prevent empty overwrite (v43)
    return false;
  }
  clearTimeout(_saveTimer);
  _saveTimer = setTimeout(() => {
    _lastWrittenAt = Date.now();
    writeFn(localTickets);
  }, DEBOUNCE_MS);
  return true;
}

// 3. v45.7 Backward-Compatible Multi-Ticket Normalization
// Wraps legacy single attachment object into an array; enforces 5MB per-file limit.
const MAX_TICKET_BYTES = 5 * 1024 * 1024;

function _getTicketArr(raw) {
  if (!raw) return [];
  if (Array.isArray(raw)) return raw;
  if (typeof raw === 'object' && raw.data) return [raw];
  return [];
}

function validateTicketSize(fileSize) {
  return typeof fileSize === 'number' && fileSize > 0 && fileSize <= MAX_TICKET_BYTES;
}

// 4. v45.9 Real-Date Comparison, Flexible-Day Fallback & Stored Coords Priority
function isItemToday(item, todayStr) {
  // v45.9 fix: compare real _date instead of city-relative day number (dk === 1)
  return Boolean(item && item._date && item._date === todayStr);
}

function resolveTodayTarget(cities, todayStr) {
  // Step 1: exact match by real date on fixed day blocks
  for (const city of cities) {
    const dayMatch = (city.days || []).find((d) => d._date === todayStr);
    if (dayMatch) return { cityId: city.id, dayKey: dayMatch.dk, mode: 'exact_day' };
  }
  // Step 2: flexible-day fallback (v45.9 follow-up): open city whose date range includes today
  const rangeMatch = cities.find(
    (c) => c.startDate && c.endDate && todayStr >= c.startDate && todayStr <= c.endDate
  );
  if (rangeMatch) return { cityId: rangeMatch.id, dayKey: null, mode: 'city_range_fallback' };
  return null;
}

async function resolveWaypointCoords(item, geocodeFn) {
  // v45.9 fix: use stored DB coordinates first; only geocode when missing
  if (typeof item?.lat === 'number' && typeof item?.lng === 'number') {
    return { lat: item.lat, lng: item.lng, source: 'stored_db_coords' };
  }
  const geo = await geocodeFn(item?.title || '');
  return geo ? { ...geo, source: 'geocoded_fallback' } : null;
}
