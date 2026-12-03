#!/usr/bin/env bash
# Create the ACK cluster this project runs on.
# Kept as a script (not a one-off command line) so the exact spec is reviewable
# and re-runnable: a cluster is expensive and the addon list is part of the contract.
set -euo pipefail

REGION="${REGION:-cn-shanghai}"
RG="rg-aek7ahmbjzgwjsa"                       # rg-task-02
VPC="vpc-uf60rmh8tz5wdtl4kwrdx"               # same VPC the ACR vpc endpoint is linked to
NODE_VSW="${NODE_VSW:-vsw-uf6648fub17c4fmadnu4e}"   # 10.145.0.0/24 cn-shanghai-n
POD_VSW="${POD_VSW:-vsw-uf62utcjhxylnzikkuiqc}"     # 10.146.0.0/24 cn-shanghai-n
NAME="${NAME:-tt-compress-cluster}"

aliyun cs create-cluster \
  --addons name=metrics-server \
  --addons name=coredns \
  --addons name=managed-security-inspector \
  --addons '{"name":"terway-controlplane","config":"{\"ENITrunking\":\"true\"}"}' \
  --addons '{"name":"terway-eniip","config":"{\"IPVlan\":\"false\",\"NetworkPolicy\":\"false\",\"ENITrunking\":\"true\"}"}' \
  --addons name=csi-plugin \
  --addons name=managed-csiprovisioner \
  --addons '{"name":"storage-operator","config":"{\"CnfsOssEnable\":\"false\",\"CnfsNasEnable\":\"false\"}"}' \
  --addons '{"name":"loongcollector","config":"{\"IngressDashboardEnabled\":\"true\"}"}' \
  --addons '{"name":"ack-node-problem-detector","config":"{\"sls_project_name\":\"\"}"}' \
  --addons name=nginx-ingress-controller disabled=true \
  --addons name=ack-node-local-dns \
  --addons name=ack-nvidia-device-plugin \
  --api-audiences https://kubernetes.default.svc/ \
  --audit-log-config enabled=true \
  --cluster-spec ack.pro.small \
  --cluster-type ManagedKubernetes \
  --controlplane-log-components apiserver kcm scheduler ccm controlplane-events alb \
  --controlplane-log-ttl 30 \
  --deletion-protection true \
  --enable-rrsa true \
  --endpoint-public-access true \
  --ip-stack ipv4 \
  --is-enterprise-security-group true \
  --kubernetes-version 1.37.2-aliyun.1 \
  --logging-type SLS \
  --maintenance-window '{"enable":false}' \
  --name "$NAME" \
  --operation-policy '{"cluster_auto_upgrade":{"enabled":true,"channel":"stable"}}' \
  --pod-vswitch-ids "$POD_VSW" \
  --biz-profile Default \
  --proxy-mode ipvs \
  --biz-region-id "$REGION" \
  --resource-group-id "$RG" \
  --service-account-issuer https://kubernetes.default.svc/ \
  --service-cidr 192.168.0.0/16 \
  --snat-entry true \
  --support-policy Standard \
  --timezone Asia/Shanghai \
  --vpcid "$VPC" \
  --vswitch-ids "$NODE_VSW" \
  --region "$REGION"