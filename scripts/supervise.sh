#!/usr/bin/env bash
# Drive stage 1.1 -> 1.2 -> 1.3 unattended, then release the GPU node.
#
# Written to be safe to run while stage 1.1's evals are already in flight: it
# waits for whatever is queued and only submits jobs that are not present yet.
# Every failure path still releases the GPU, because a failed run that keeps a
# 3090 billing overnight is worse than the failure itself.
#
# Progress is appended to logs/supervisor.log and each terminal event is pushed
# to notify.sh, so an unattended run reports its own outcome.
set -uo pipefail

CID="${CID:?}"
BUCKET="${BUCKET:-oss://test-llm-compressor}"
K="--kubeconfig /root/.kube/config_$CID"
NS=tc
ROOT=/root/test_compress_project
DIR="$ROOT/src/k8s/gen"
LOG="$ROOT/logs/supervisor.log"
LOCK="$ROOT/logs/supervisor.lock"

mkdir -p "$ROOT/logs"
# single instance: two supervisors would each try to release the same node
exec 9>"$LOCK"
flock -n 9 || { echo "another supervisor holds $LOCK"; exit 0; }

log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$LOG"; }
note() { notify.sh "test-compress: $*" >/dev/null 2>&1 || true; }

wait_job() {
  local name="$1" timeout_s="${2:-7200}" start now phase
  start=$(date +%s)
  while true; do
    phase=$(kubectl $K -n "$NS" get pod -l "job-name=$name" \
              -o jsonpath='{.items[0].status.phase}' 2>/dev/null || true)
    case "$phase" in
      Succeeded) log "  $name: Succeeded"; return 0 ;;
      Failed)    log "  $name: FAILED"; return 1 ;;
    esac
    now=$(date +%s)
    if (( now - start > timeout_s )); then
      log "  $name: TIMEOUT after ${timeout_s}s (last=$phase)"
      return 2
    fi
    sleep 30
  done
}

release_gpu() {
  log "releasing GPU node pool"
  # 0) any job still holding the GPU gets deleted first, otherwise the pod
  #    preempts the node and the instance lingers in NotReady
  kubectl $K -n "$NS" delete jobs --all --ignore-not-found >/dev/null 2>&1 || true
  # 1) wanted size 0 -- `scale-cluster-node-pool --count 0` is not honoured,
  #    the nodepool needs a PUT on desired_size
  aliyun cs PUT "/clusters/$CID/nodepools/np7f411506a64b40b5ad3f6092e807b276" \
    --body '{"scaling_group":{"desired_size":0}}' --region cn-shanghai >/dev/null 2>&1 \
    || log "  PUT desired_size=0 failed"
  for _ in $(seq 1 40); do
    sleep 30
    n=$(kubectl $K get nodes --no-headers 2>/dev/null | wc -l)
    [[ "$n" -eq 0 ]] && break
  done
  # 2) An ECS left behind by the ESS keeps billing even at desired_size=0. It
  #    must be identified by the instance NAME that ACK gives its own workers
  #    ("worker-k8s-for-cs-<cluster-id>"); matching on instance type + VPC would
  #    delete another agent's nodes, because a second cluster can share both.
  local leftover
  leftover=$(aliyun ecs describe-instances --biz-region-id cn-shanghai --region cn-shanghai \
    --cli-query 'Instances.Instance[].[InstanceId,InstanceName,InstanceType]' 2>/dev/null \
    | python3 -c "
import sys, json
cid = '$CID'
try:
    rows = json.load(sys.stdin)
except Exception:
    raise SystemExit
for iid, name, itype in rows:
    if name == 'worker-k8s-for-cs-' + cid and itype.startswith(('ecs.gn7t', 'ecs.gn7i')):
        print(iid)
")
  for i in $leftover; do
    aliyun ecs modify-instance-attribute --instance-id "$i" --deletion-protection false --region cn-shanghai >/dev/null 2>&1 || true
    aliyun ecs delete-instance --instance-id "$i" --biz-force true --force-stop true --region cn-shanghai >/dev/null 2>&1 || true
    log "  deleted leftover ECS $i"
  done
  # 3) verify by counting, not by trusting the API return
  left=$(aliyun ecs describe-instances --biz-region-id cn-shanghai --region cn-shanghai \
         --cli-query 'Instances.Instance[].[InstanceId,InstanceName]' 2>/dev/null \
         | python3 -c "
import sys, json
cid = '$CID'
try:
    rows = json.load(sys.stdin)
except Exception:
    print('?'); raise SystemExit
print(sum(1 for iid, name in rows if name == 'worker-k8s-for-cs-' + cid))
")
  log "GPU instances remaining: $left"
  note "run finished; GPU released (remaining gpu instances: $left)"
}

on_exit() {
  local rc=$?
  log "supervisor exiting rc=$rc"
  release_gpu
  ossutil cp "$ROOT/logs/supervisor.log" "$BUCKET/output/logs/supervisor.log" -f >/dev/null 2>&1 || true
  exit $rc
}
trap on_exit EXIT

IFS=$'\n' read -r -d '' -a VARS <<< "$(python3 -c "
import sys; sys.path.insert(0,'$ROOT/src')
from common.config import EXPERIMENT_IDS
print('\n'.join(EXPERIMENT_IDS))")"

log "== stage 1.1: waiting for quantisation + evals"
rc=0
for m in "${VARS[@]}"; do
  n="tc-q-${m//_/-}"
  phase=$(kubectl $K -n "$NS" get pod -l "job-name=$n" -o jsonpath='{.items[0].status.phase}' 2>/dev/null || true)
  [[ "$phase" == "Succeeded" ]] || wait_job "$n" 3600 || rc=1
done
[[ $rc -eq 0 ]] || { log "quantisation failures; aborting"; note "stage 1.1 quantisation failed"; exit 1; }

# baseline must exist before per-variant scoring; it was run first, so just check
ossutil stat "$BUCKET/output/stage1_1/baseline/eval_metrics.json" >/dev/null 2>&1 \
  || { log "baseline eval record missing"; note "baseline eval missing"; exit 1; }

for m in "${VARS[@]}"; do
  n="tc-eval-${m//_/-}-v1"
  phase=$(kubectl $K -n "$NS" get pod -l "job-name=$n" -o jsonpath='{.items[0].status.phase}' 2>/dev/null || true)
  if [[ "$phase" == "Succeeded" ]]; then log "  $n: already done"; continue; fi
  kubectl $K apply -f "$DIR/job_eval_$m.yaml" >/dev/null 2>&1 || true
  wait_job "$n" 5400 || rc=1
done
log "== stage 1.1: selection"
kubectl $K apply -f "$DIR/job_select.yaml" >/dev/null 2>&1 || { log "select apply failed"; exit 1; }
wait_job tc-select-v1 900 || { log "selection failed"; note "selection failed"; exit 1; }

ossutil cp "$BUCKET/output/stage1_1/best_scheme.json" /tmp/best.json -f >/dev/null 2>&1 || {
  log "best_scheme.json missing"; note "no winner record"; exit 1; }
WINNER=$(python3 -c "import json;print(json.load(open('/tmp/best.json'))['winner']['experiment'])")
log "winner: $WINNER"
python3 -c "
import json
d=json.load(open('/tmp/best.json'))
for r in d['candidates']:
    print('  %-20s worst=%6spp mean=%6spp holds=%s bytes=%s' % (
        r['experiment'], r['worst_delta_pp'], r['mean_delta_pp'], r['holds'], r['checkpoint_bytes']))
" | tee -a "$LOG"
note "stage 1.1 winner: $WINNER"

log "== stage 1.2: LoRA fine-tune of $WINNER"
kubectl $K apply -f "$DIR/pv_stage_1_2.yaml" >/dev/null 2>&1 || true
sed -e "s|QUANT_MODEL_PLACEHOLDER|/output/stage1_1/$WINNER/model|" \
    -e "s|MATRIX_ID_PLACEHOLDER|$WINNER|" \
    "$DIR/job_finetune.yaml" | kubectl $K apply -f - >/dev/null 2>&1 || {
      log "finetune apply failed"; note "finetune apply failed"; exit 1; }
wait_job tc-finetune-v1 7200 || { log "finetune failed"; note "finetune failed"; exit 1; }

log "== stage 1.3: deploy comparison"
kubectl $K apply -f "$DIR/pv_stage_1_3.yaml" >/dev/null 2>&1 || true
sed -e "s|/output/stage1_1/WINNER/model|/output/stage1_1/$WINNER/model|" \
    "$DIR/deployment_stage_1_3.yaml" | kubectl $K apply -f - >/dev/null 2>&1 || true
for label in baseline quantised finetuned; do
  wait_job "tc-measure-$label-v1" 7200 || rc=1
done
kubectl $K apply -f "$DIR/job_compare.yaml" >/dev/null 2>&1 || true
wait_job tc-compare-v1 900 || rc=1

ossutil cp "$BUCKET/output/stage1_3/comparison.json" /tmp/comparison.json -f >/dev/null 2>&1 && {
  python3 -c "
import json
d=json.load(open('/tmp/comparison.json'))
for r in d['rows']:
    print('  %-22s %s  worst=%spp holds=%s' % (r['label'], r['values'], r.get('worst_delta_pp'), r.get('holds')))
print('  missing:', d.get('missing'))
" | tee -a "$LOG"
  note "stage 1.3 comparison written ($(python3 -c "
import json;d=json.load(open('/tmp/comparison.json'));print(len(d['rows']))") rows)"
}
log "== ALL STAGES COMPLETE rc=$rc"
exit $rc