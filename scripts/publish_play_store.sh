#!/usr/bin/env bash
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

#
# Publish the current example app version to Google Play. Used by .github/workflows/publish-on-tag.yml.
#   internal:   upload the bundle and notes built by build_play_store_assets.sh to internal testing
#   production: promote that internal testing release, with its notes, to production

set -euo pipefail

TRACK="${1:-}"
case "$TRACK" in internal | production) ;; *)
  echo "Usage: PLAY_TOKEN=<androidpublisher access token> $0 internal|production" >&2
  exit 2
  ;;
esac

cd "$(dirname "$0")/.."
VERSION="$(awk '$1 == "version:" { print $2 }' example/pubspec.yaml)"
NAME="${VERSION%%+*}"
CODE="${VERSION##*+}"
APP="androidpublisher/v3/applications/com.ultralytics.yolo"
API="https://androidpublisher.googleapis.com/$APP"

# Log every response, so a rejected request shows Google Play's reason
play() { curl -sS --fail-with-body -H "Authorization: Bearer $PLAY_TOKEN" "$@" | tee /dev/stderr; }

EDIT="$(play -X POST -H "Content-Length: 0" "$API/edits" | jq -er .id)"

if [ "$TRACK" = internal ]; then
  play -X POST -H "Content-Type: application/octet-stream" \
    --data-binary "@play-store-assets/ultralytics-yolo-$NAME-build$CODE.aab" \
    "https://androidpublisher.googleapis.com/upload/$APP/edits/$EDIT/bundles?uploadType=media" > /dev/null
  RELEASE="$(jq -n --arg name "$NAME" --arg code "$CODE" \
    --rawfile notes "play-store-assets/ultralytics-yolo-$NAME-whats-new.txt" \
    '{name: $name, versionCodes: [$code], releaseNotes: [{language: "en-US", text: $notes}]}')"
else
  RELEASE="$(play "$API/edits/$EDIT/tracks/internal" | jq -e --arg code "$CODE" \
    'first(.releases[] | select(.versionCodes | index($code)))')"
fi

jq '{releases: [. + {status: "completed"}]}' <<< "$RELEASE" \
  | play -X PUT -H "Content-Type: application/json" --data-binary @- "$API/edits/$EDIT/tracks/$TRACK" > /dev/null
play -X POST -H "Content-Length: 0" "$API/edits/$EDIT:commit" > /dev/null
