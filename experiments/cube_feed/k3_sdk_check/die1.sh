#!/usr/bin/env bash
# On ychy-a2, from a new, empty results directory containing device.py.
set -euo pipefail
test "$(hostname -s)" = ychy-a2
exec flock -w 3600 /tmp/claude-k-die1.lock bash -seuo pipefail <<'LOCKED'
image=quay.io/ascend/vllm-ascend@sha256:e0e9b3bee1b50fec0b2dec802fa458b1ce0cc428521a41007735d1b85b3732c4
name=k3-die1-$$
test -c /dev/davinci1
sudo -n true
idle() {
    local rc=0
    sudo -n fuser /dev/davinci1 || rc=$?
    test "$rc" = 1
}
idle
cleanup() {
    local status=$?
    trap - EXIT
    if podman container exists "$name"; then podman rm -f "$name"; fi
    local exists=0
    podman container exists "$name" || exists=$?
    test "$exists" = 1 && idle || exit 1
    echo "container_absent=1 die1_fuser_empty=1"
    exit "$status"
}
trap cleanup EXIT
test ! -e device.log
rc=0
podman run --pull=never --rm --name "$name" --network none --group-add keep-groups \
    --device /dev/davinci1 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v "$PWD:/work" -w /work \
    -e ASCEND_RT_VISIBLE_DEVICES=0 --entrypoint bash "$image" \
    -lc 'source /usr/local/Ascend/cann-9.2.1/set_env.sh && python3 -u /work/device.py' 2>&1 | tee device.log || rc=$?
if grep -q 507033 device.log; then echo 'INVALID: 507033'; exit 1; fi
exit "$rc"
LOCKED
