#!/usr/bin/env bash
# Take a local dev caller from "just signed up" to "can be admitted to a voice call".
#
# WHY THIS EXISTS
# ---------------
# A freshly signed-up account is Incomplete, and the client authenticator default-denies every
# route except a short allow-list — so POST /v1/voice/permission answers 403 profile_incomplete
# and the voice test client cannot dial. That 403 reads like "the backend is down" when the
# backend is up and enforcing exactly what it is supposed to.
#
# Completeness (squoot_be internal/auth/domain.go, IsProfileComplete) is five things:
#
#     first name · last name · country code · VERIFIED email · VERIFIED phone
#
# The page can fill the first three itself. It cannot do the verifications: the dev notifier
# PRINTS the code to the backend's container log instead of sending it, and a browser cannot
# read a container's log. This script can, so it does the whole sequence in one shot.
#
# Two things that will waste your time if you do this by hand:
#   * the phone must be E.164 (+61400000111). A local-format number is accepted by the profile
#     PATCH and then rejected by verify/send with a 422.
#   * the account's status is baked into the TOKEN CLAIMS, so the token you were holding before
#     promotion still says Incomplete. The confirm response reissues a pair; use that one.
#
# Usage:
#     ./scripts/complete-local-caller.sh [email] [password]
#
# Defaults match what the voice test client creates, so with no arguments it completes whatever
# caller the page last signed up. Re-running against an already-Active account is a no-op.

set -euo pipefail

API="${API:-http://localhost:8080}"
COMPOSE_DIR="${COMPOSE_DIR:-../squoot}"
EMAIL="${1:-}"
PASSWORD="${2:-Str0ng!Passw0rd}"
# Left empty by default: step 2 derives a unique number per account, because the backend
# refuses a phone already on file. Set it explicitly to pin one.
PHONE="${PHONE:-}"

if [ -z "$EMAIL" ]; then
  echo "usage: $0 <email> [password]" >&2
  echo "  (the voice client logs the email it signed up with)" >&2
  exit 2
fi

jqr() { python3 -c "import json,sys;d=json.load(sys.stdin);print(d$1)" 2>/dev/null || true; }

say() { printf '  %s\n' "$*"; }

echo "completing $EMAIL against $API"

# --- 1. a token. Log in; fall back to signing up if the account is new.
body="{\"email\":\"$EMAIL\",\"password\":\"$PASSWORD\",\"account_type\":\"client\"}"
resp="$(curl -sS -X POST "$API/v1/auth/login" -H 'Content-Type: application/json' -d "$body")"
token="$(printf '%s' "$resp" | jqr "['access_token']")"
if [ -z "$token" ]; then
  resp="$(curl -sS -X POST "$API/v1/auth/signup" -H 'Content-Type: application/json' -d "$body")"
  token="$(printf '%s' "$resp" | jqr "['access_token']")"
fi
[ -n "$token" ] || { echo "could not authenticate: $resp" >&2; exit 1; }
say "authenticated"

# --- 2. the three plain fields. Phone in E.164, or step 3 refuses it with a 422.
#
# The phone must also be UNIQUE across accounts: a second account claiming a number already on
# file is refused with 409 "an account with that phone number already exists". So unless one is
# given explicitly, derive a per-account number from a hash of the email rather than using a
# fixed default — a shared default works exactly once and then silently leaves every later
# caller with an empty profile.
#
# And the result is CHECKED. Ignoring this response is what made the earlier failure so
# confusing: the 409 passed unnoticed, the profile stayed blank, and the error surfaced two
# steps later as "no phone on file to verify".
if [ -z "${PHONE:-}" ] || [ "$PHONE" = "+61400000111" ]; then
  digits="$(printf '%s' "$EMAIL" | cksum | cut -d' ' -f1)"
  PHONE="+6140$(printf '%06d' $((digits % 1000000)))"
fi

profile_body="{\"first_name\":\"Local\",\"last_name\":\"Caller\",\"country_code\":\"AU\",\"phone\":\"$PHONE\"}"
profile_out="$(curl -sS -o /tmp/.ptt-profile.$$ -w '%{http_code}' -X PATCH "$API/v1/auth/profile" \
  -H "Authorization: Bearer $token" -H 'Content-Type: application/json' -d "$profile_body")"
profile_resp="$(cat /tmp/.ptt-profile.$$ 2>/dev/null || true)"; rm -f /tmp/.ptt-profile.$$
case "$profile_out" in
  2*) say "profile filled (phone $PHONE)" ;;
  409)
    echo "profile PATCH refused: $profile_resp" >&2
    echo "  that phone is taken by another local account. Re-run with a different one:" >&2
    echo "    PHONE=+61400123456 $0 $EMAIL" >&2
    exit 1 ;;
  *)
    echo "profile PATCH failed ($profile_out): $profile_resp" >&2
    exit 1 ;;
esac

# --- 3. verify each channel, reading the code back out of the backend's log.
codes_logged() {
  # Every code sent to ONE recipient, oldest first, one per line.
  #
  # The recipient is the discriminator, and it differs per channel: the email code is logged
  # `channel=email to=<address>`, the phone code `channel=sms to=<E.164 number>`. Filtering
  # everything by the email address therefore finds the email codes twice and the phone code
  # never — which confirms an email code against the phone challenge, answers 200, sets
  # nothing, and surfaces later as an unexplained 403.
  local recipient="$1"
  docker compose -f "$COMPOSE_DIR/docker-compose.yml" logs --tail 800 backend 2>/dev/null \
    | grep -F "to=$recipient" | grep -oE 'code is: [0-9]{4,8}' | grep -oE '[0-9]{4,8}' || true
}

for channel in email phone; do
  # Already verified? Then do not send at all.
  #
  # Sending first and interpreting the response afterwards is what made this script fail on an
  # account that was ALREADY fine: verify/send is rate limited per address, so a re-run against
  # a completed caller spent the budget and then reported 429 — indistinguishable, from the
  # outside, from a genuinely unverified account that cannot get a code. Checking first makes a
  # re-run on a good account free, and silent.
  if [ "$(curl -sS "$API/v1/auth/me" -H "Authorization: Bearer $token" | jqr "['${channel}_verified']")" = "True" ]; then
    say "$channel already verified"
    continue
  fi

  # Who this channel's code is addressed to in the log.
  if [ "$channel" = "phone" ]; then recipient="$PHONE"; else recipient="$EMAIL"; fi

  # The codes already on the log for that recipient, so the one taken below is provably new.
  # Signup sends its own email verification, so the email address already has one waiting.
  before_codes="$(codes_logged "$recipient")"

  code_status="$(curl -sS -o /dev/null -w '%{http_code}' -X POST "$API/v1/auth/verify/send" \
    -H "Authorization: Bearer $token" -H 'Content-Type: application/json' \
    -d "{\"channel\":\"$channel\"}")"
  case "$code_status" in
    202) ;;
    429)
      # Distinguished deliberately: "rate limited" and "already verified" look identical if
      # both are waved through with the same message, and only one of them is fine to ignore.
      echo "$channel: verify/send is rate limited (429). Wait a minute and re-run." >&2
      exit 1 ;;
    409|422)
      say "$channel: verify/send returned $code_status — already verified, continuing"
      continue ;;
    *)
      echo "$channel: verify/send returned $code_status" >&2
      exit 1 ;;
  esac

  code=""
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    sleep 1
    # The newest code for this recipient that was not already on the log before the send.
    now_codes="$(codes_logged "$recipient")"
    if [ "$now_codes" != "$before_codes" ]; then
      code="$(printf '%s\n' "$now_codes" | grep . | tail -1)"
      break
    fi
  done
  [ -n "$code" ] || { echo "no $channel code appeared in the backend log" >&2; exit 1; }

  confirm="$(curl -sS -X POST "$API/v1/auth/verify/confirm" \
    -H "Authorization: Bearer $token" -H 'Content-Type: application/json' \
    -d "{\"channel\":\"$channel\",\"code\":\"$code\"}")"
  # Confirming the LAST outstanding channel promotes the account and reissues the token pair.
  # Picking that up matters: the old token still carries status=Incomplete in its claims.
  fresh="$(printf '%s' "$confirm" | jqr "['tokens']['access_token']")"
  [ -n "$fresh" ] && token="$fresh"

  # Confirm said 200 — but check the SERVER's view, not the response. A code confirmed against
  # the wrong challenge answers 200 and sets nothing, which is precisely the failure this line
  # exists to catch.
  verified_flag="$(curl -sS "$API/v1/auth/me" -H "Authorization: Bearer $token" \
    | jqr "['${channel}_verified']")"
  if [ "$verified_flag" != "True" ] && [ "$verified_flag" != "true" ]; then
    echo "$channel confirm returned 200 but ${channel}_verified is still false" >&2
    exit 1
  fi
  say "$channel verified"
done

# --- 4. prove it: the thing the page actually needs.
status="$(curl -sS -o /dev/null -w '%{http_code}' -X POST "$API/v1/voice/permission" \
  -H "Authorization: Bearer $token")"
if [ "$status" = "201" ]; then
  echo "done — /v1/voice/permission returns 201. Reload the voice client."
else
  echo "still refused: /v1/voice/permission returned $status" >&2
  exit 1
fi
