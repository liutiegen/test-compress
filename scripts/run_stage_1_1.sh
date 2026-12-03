#!/usr/bin/env bash
# Run the whole stage-1.1 matrix and wait for it, in dependency order.
#
# Order matters: the baseline eval must finish before any variant is scored
# against it, and the variants themselves are GPU-bound so they serialise on the
# single GPU anyway. Submitting them all at once is fine (the scheduler queues
# them) but evaluating them all at once is not, because there is one GPU.
set -uo pipefail

KUBECONFIG_PATH="${KUBECONFIG_PATH:?}"
K="--kubeconfig $KUBECONFIG_PATH"
NS=tc
DIR="${DIR:-/root/test_compress_project/src/k8s/gen}"

wait_job() {
  local name="$1" timeout_s="${2:-3600}" start now phase
  start=$(date +%s)
  while true; do
    phase=$(kubectl $K -n "$NS" get pod -l "job-name=$name" -o jsonpath='{.items[0].status.phase}' 2>/dev/null || true)
    case "$phase" in
      Succeeded) echo "  $name: Succeeded"; return 0 ;;
      Failed)    echo "  $name: FAILED"; return 1 ;;
    esac
    now=$(date +%s)
    if (( now - start > timeout_s )); then
      echo "  $name: TIMEOUT after ${timeout_s}s (last=$phase)"
      return 2
    fi
    sleep 20
  done
}

echo "== stage 1.1: quantisation matrix"
kubectl $K apply -f "$DIR/pv_stage_1_1.yaml" || exit 1
# baseline first: it defines the reference every variant is scored against
kubectl $K apply -f "$DIR/job_eval_baseline.yaml" || exit 1
wait_job tc-eval-baseline 3600 || { echo "baseline eval failed; stopping"; exit 1; }

for f in "$DIR"/job_quant_*.yaml; do
  kubectl $K apply -f "$f" || exit 1
done
rc=0
for f in "$DIR"/job_quant_*.yaml; do
  name="tc-q-$(basename "$f" .yaml | sed 's/^job_quant_//; s/_/-/g')"
  wait_job "$name" 3600 || rc=1
done
[[ $rc -eq 0 ]] || { echo "one or more variants failed"; exit 1; }

echo "== stage 1.1: per-variant eval (sequential, one GPU)"
for f in "$DIR"/job_eval_*.yaml; do
  [[ "$(basename "$f")" == "job_eval_baseline.yaml" ]] && continue
  kubectl $K apply -f "$f" || exit 1
  name="tc-eval-$(basename "$f" .yaml | sed 's/^job_eval_//; s/_/-/g')"
  wait_job "$name" 5400 || rc=1
done

echo "== stage 1.1: select the winner"
kubectl $K apply -f "$DIR/job_select.yaml" || exit 1
wait_job tc-select 600 || exit 1
echo "done"
exit $rc