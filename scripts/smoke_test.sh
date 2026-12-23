#!/usr/bin/env bash
# Start the given image with a tiny dataset and check that the API answers.
# Usage: scripts/smoke_test.sh IMAGE
set -euo pipefail

data=$(mktemp -d)
container=""
trap '[ -z "$container" ] || docker rm -f "$container" >/dev/null; rm -r "$data"' EXIT

cat > "$data/items.csv" <<'CSV'
item_id,title,text
p1,Trail shoes,running outdoor footwear
p2,Road shoes,running footwear
CSV
cat > "$data/ratings.csv" <<'CSV'
user_id,item_id,rating,timestamp
alice,p1,5,1
bob,p1,5,1
bob,p2,5,2
CSV
chmod -R a+rX "$data"

container=$(docker run -d -p 127.0.0.1::8000 -v "$data:/data:ro" "$1")
url="http://$(docker port "$container" 8000/tcp | head -n 1)"

for _ in $(seq 30); do
    if curl -fsS "$url/health" 2>/dev/null; then
        echo
        curl -fsS "$url/recommend/alice" | grep '"item_id":"p2"'
        exit 0
    fi
    sleep 1
done
echo "The API did not become healthy" >&2
docker logs "$container" >&2
exit 1
