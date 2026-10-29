#!/bin/bash
# Submit the ESM job to whichever GPU partition has capacity right now.
#
#   bash scripts/sbatch_anygpu.sh scripts/allk.sbatch
#
# Picks the partition with the most idle nodes among the ones that carry A100s,
# plus the account that partition needs. Tier3 and sporc_gpu both have A100s and
# a 20-day limit; debug has A100s with a 1-day limit (fine for us); scavenger is
# preemptible so we try it last.
set -euo pipefail
job=${1:?pass the sbatch file to submit}
[ -f "$job" ] || { echo "no such file: $job"; exit 1; }

# idle-GPU-node counts per partition (A100 only; H100 has stricter booking rules)
idle() {
    sinfo -p "$1" -h -t idle -o "%G %D" | awk '/gpu:a100/ {s+=$2} END{print s+0}'
}
mix() {
    # "mix" nodes may still have a free GPU; counts as half-weight below
    sinfo -p "$1" -h -t mix -o "%G %D" | awk '/gpu:a100/ {s+=$2} END{print s+0}'
}

best_part=""; best_score=-1
for p in tier3 sporc-gpu sporc debug scavenger; do
    i=$(idle "$p"); m=$(mix "$p")
    score=$((i*10 + m))         # idle > mix; scavenger loses on both
    [ "$p" = "scavenger" ] && score=$((score - 100))
    [ "$p" = "debug" ]     && score=$((score - 1))        # 1-day cap
    printf "  %-10s  idle=%2d  mix=%2d  score=%d\n" "$p" "$i" "$m" "$score"
    if [ "$score" -gt "$best_score" ]; then
        best_score=$score; best_part=$p
    fi
done
[ -n "$best_part" ] || { echo "no GPU partition visible"; exit 1; }

acct=proteome                   # tumor and rc-onboard also work; proteome covers all three
echo
echo "submitting $job to $best_part (account $acct)"
sbatch --partition="$best_part" --account="$acct" "$job"
echo
squeue -u "$USER" -o "%.10i %.9P %.9j %.8T %.10M %R"
