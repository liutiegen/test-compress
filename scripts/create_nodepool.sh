#!/usr/bin/env bash
# Create (or scale up) the GPU node pool this project runs on.
#
# Instance types are both A10 (sm86, 24 GB): bf16 and int4 W4A16 kernels are
# available, which is exactly what the stage-1.1 matrix needs. Two entries so a
# single type being sold out does not stall the run; the ESS picks whichever has
# stock and the taint + node label are set so only these pods land there.
#
# desired_size starts at 0 on purpose: the pool must exist before nodes cost
# anything, and the scale call is the deliberate spending decision.
set -euo pipefail

REGION="${REGION:-cn-shanghai}"
CLUSTER="${CLUSTER:?set CLUSTER}"
RG="rg-aek7ahmbjzgwjsa"
NODE_VSW="${NODE_VSW:-vsw-uf6648fub17c4fmadnu4e}"
NAME="${NAME:-np-tc-gpu}"
KEYPAIR="${KEYPAIR:-ecs_secret}"

aliyun cs create-cluster-node-pool \
  --cluster-id "$CLUSTER" \
  --nodepool-info "name=$NAME type=ess resource_group_id=$RG" \
  --auto-scaling enable=false \
  --management '{"enable":false}' \
  --scaling-group "{\"key_pair\":\"$KEYPAIR\",\"vswitch_ids\":[\"$NODE_VSW\"],\"instance_types\":[\"ecs.gn7t-c16g1.4xlarge\",\"ecs.gn7i-c16g1.4xlarge\"],\"instance_charge_type\":\"PostPaid\",\"image_id\":\"aliyun_4_x64_20G_container_optimized_alibase_20261103.vhd\",\"image_type\":\"AliyunLinux4ContainerOptimized\",\"system_disk_category\":\"cloud_essd\",\"system_disk_performance_level\":\"PL0\",\"internet_max_bandwidth_out\":100,\"system_disk_size\":100,\"desired_size\":0,\"internet_charge_type\":\"PayByTraffic\"}" \
  --node-config '{"node_os_config":{}}' \
  --kubernetes-config '{"runtime":"containerd","runtime_version":"2.3.4","unschedulable":false,"labels":[{"key":"tc-role","value":"gpu"}],"taints":[{"key":"nvidia.com/gpu","value":"present","effect":"NoSchedule"}]}' \
  --tee-config tee_enable=false \
  --region "$REGION"