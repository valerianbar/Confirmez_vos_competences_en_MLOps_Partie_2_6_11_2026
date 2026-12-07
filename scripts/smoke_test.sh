#!/usr/bin/env bash
# Test de fumée d'une API déployée (conteneur Docker, CI) :
# santé, prédiction valide, entrée invalide rejetée par Pydantic (422).
#
# Usage : scripts/smoke_test.sh [URL]      (défaut : http://127.0.0.1:8000)
set -euo pipefail
URL="${1:-http://127.0.0.1:8000}"

echo "Attente de l'API sur $URL ..."
for _ in $(seq 1 30); do
  curl -fsS "$URL/health" >/dev/null 2>&1 && break
  sleep 2
done
echo "health  : $(curl -fsS "$URL/health")"

payload='{"features": {"CODE_GENDER": "F", "AMT_INCOME_TOTAL": 135000, "AMT_CREDIT": 568800,
          "DAYS_BIRTH": -19241, "EXT_SOURCE_2": 0.79, "EXT_SOURCE_3": 0.16}}'
response=$(curl -fsS -X POST "$URL/predict" -H "Content-Type: application/json" -d "$payload")
echo "predict : $response"
python3 - "$response" <<'EOF'
import json, sys
r = json.loads(sys.argv[1])
assert 0 <= r["score"] <= 1, r
assert r["decision"] in ("accordé", "refusé"), r
assert r["refused"] == (r["score"] >= r["threshold"]), r
EOF

for invalid in '{"features": {"EXT_SOURCE_1": 2}}' '{"features": {"AMT_CREDIT": NaN}}'; do
  status=$(curl -s -o /dev/null -w '%{http_code}' -X POST "$URL/predict" \
    -H "Content-Type: application/json" -d "$invalid")
  if [ "$status" != "422" ]; then
    echo "Entrée invalide $invalid : code 422 attendu, reçu $status" >&2
    exit 1
  fi
done
echo "OK : santé, prédiction et validation des entrées (422)"
