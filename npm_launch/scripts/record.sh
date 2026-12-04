#!/usr/bin/env bash
#
# Record a named topic list with rosbag.
#
#   rosrun npm_launch record.sh l515_fastlivo
#   rosrun npm_launch record.sh l515_full -o ~/bags/trial7 --lz4
#   rosrun npm_launch record.sh ./my.topics -n -- --split --duration=60
#
# Lists are at npm_launch/config/record/<name>.topics,

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LIST_DIR="$SCRIPT_DIR/../config/record"
[[ -d "$LIST_DIR" ]] || LIST_DIR="$(rospack find npm_launch 2>/dev/null)/config/record"

usage() {
  cat <<EOF
usage: record.sh <list|path.topics> [-o DIR] [-N NAME] [-b MB] [--lz4|--bz2]
                                   [-n|--dry-run] [-- <extra rosbag args>]

  -o DIR     output directory                  (default: \$NPM_BAG_DIR or ~/bags)
  -N NAME    bag name prefix                   (default: list name)
  -b MB      rosbag buffer size, 0 = unlimited (default: 1024)
  --lz4      compress chunks with lz4
  --bz2      compress chunks with bz2
  -n         print the rosbag command, record nothing

available lists:
EOF
  if [[ -d "$LIST_DIR" ]]; then
    for f in "$LIST_DIR"/*.topics; do
      [[ -e "$f" ]] || continue
      printf '  %-20s %s\n' "$(basename "$f" .topics)" \
        "$(grep -m1 '^#' "$f" | sed 's/^# *//')"
    done
  fi
  exit "${1:-1}"
}

[[ $# -ge 1 ]] || usage
case "$1" in -h|--help) usage 0 ;; esac

LIST_ARG="$1"; shift
# OUT_DIR="${NPM_BAG_DIR:-$HOME/bags}"
OUT_DIR="${NPM_BAG_DIR:-/media/ssd/rosbags/npm}"
BAG_NAME=""
BUFFSIZE=1024
COMPRESS=()
DRY_RUN=0
EXTRA=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    -o) OUT_DIR="$2"; shift 2 ;;
    -N) BAG_NAME="$2"; shift 2 ;;
    -b) BUFFSIZE="$2"; shift 2 ;;
    --lz4) COMPRESS=(--lz4); shift ;;
    --bz2) COMPRESS=(--bz2); shift ;;
    -n|--dry-run) DRY_RUN=1; shift ;;
    --) shift; EXTRA=("$@"); break ;;
    *) echo "record.sh: unknown argument '$1'" >&2; usage ;;
  esac
done

# --- resolve the list file -------------------------------------------------
if [[ -f "$LIST_ARG" ]]; then
  LIST="$LIST_ARG"
elif [[ -f "$LIST_DIR/$LIST_ARG.topics" ]]; then
  LIST="$LIST_DIR/$LIST_ARG.topics"
else
  echo "record.sh: no topic list '$LIST_ARG' (looked in $LIST_DIR)" >&2
  usage
fi
: "${BAG_NAME:=$(basename "$LIST" .topics)}"

mapfile -t TOPICS < <(sed 's/#.*//' "$LIST" | tr -d '\r' | awk 'NF')
if [[ ${#TOPICS[@]} -eq 0 ]]; then
  echo "record.sh: $LIST contains no topics" >&2
  exit 1
fi

# --- guard the image_transport codec mismatch ------------------------------
# compressedDepth only accepts 16UC1/32FC1; compressed only accepts
# rgb8/bgr8/mono8. Recording the wrong pairing wakes the lazy publisher and
# floods the driver with cv_bridge errors.
for t in "${TOPICS[@]}"; do
  if [[ "$t" == */compressedDepth && "$t" =~ (color|infra|mono|confidence) ]]; then
    echo "record.sh: WARNING $t -- compressedDepth on a non-depth stream" >&2
  fi
  if [[ "$t" == */compressed && "$t" =~ (depth|confidence) ]]; then
    echo "record.sh: WARNING $t -- compressed (JPEG) on a depth stream" >&2
  fi
done

# --- warn about topics nobody is publishing --------------------------------
if LIVE="$(rostopic list 2>/dev/null)"; then
  for t in "${TOPICS[@]}"; do
    grep -qxF "$t" <<<"$LIVE" || echo "record.sh: not advertised yet: $t" >&2
  done
else
  echo "record.sh: no rosmaster reachable, skipping topic check" >&2
fi

mkdir -p "$OUT_DIR"
PREFIX="$OUT_DIR/$BAG_NAME"

CMD=(rosbag record -o "$PREFIX" -b "$BUFFSIZE"
     "${COMPRESS[@]+"${COMPRESS[@]}"}" "${EXTRA[@]+"${EXTRA[@]}"}"
     "${TOPICS[@]}")

if [[ $DRY_RUN -eq 1 ]]; then
  printf '%q ' "${CMD[@]}"; echo
  exit 0
fi

echo "record.sh: $LIST -> ${PREFIX}_<stamp>.bag  (${#TOPICS[@]} topics)"
exec "${CMD[@]}"
