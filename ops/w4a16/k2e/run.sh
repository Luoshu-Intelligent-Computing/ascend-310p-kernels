#!/usr/bin/env bash
set -euo pipefail
id=K2e-$(date -u +%Y%m%dT%H%M%SZ)
log="../ascend-lab/experiments/lowbit-gemv-310p/k2-/runs/$id"
mkdir -p "$log"
remote=$(cat <<'REMOTE'
set -euo pipefail
for cid in $(podman ps -q); do
    spec=$(podman inspect --format '{{json .Config.CreateCommand}}' "$cid")
    if [[ $spec == *'/dev/davinci1"'* ]]; then podman wait "$cid"; fi
done
die_idle() {
    local snapshot
    snapshot=$(npu-smi info -t proc-mem -i 8 -c 1) || return 1
    printf 'die1: %s\n' "$snapshot"
    [[ $snapshot =~ ^[[:space:]]*No\ process\ in\ device\.[[:space:]]*$ ]]
}
die_idle
base=/home/ychy/ascend-lab-runtime/k2e
mkdir -p "$base"; mkdir "$base/$id"; cd "$base/$id"; tar xf -
image=quay.io/ascend/vllm-ascend:v0.32.0rc1-310p
digest=sha256:e0e9b3bee1b50fec0b2dec802fa458b1ce0cc428521a41007735d1b85b3732c4
test "$(podman image inspect --format '{{.Digest}}' "$image")" = "$digest"
echo "$id $image@$digest"
trap 'rc=$?; die_idle || exit 1; exit "$rc"' EXIT
podman run --pull=never --rm --name "$id" --network none --group-add keep-groups \
    --device /dev/davinci1 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v "$PWD:/work:rw" -w /work \
    -e ASCEND_RT_VISIBLE_DEVICES=0 --entrypoint /bin/bash "$image@$digest" -lc '
    source /usr/local/Ascend/cann-9.2.1/set_env.sh || exit 1
    set -eu
    cmake -P ops/w4a16/k2e/compose.cmake
    cmake -S probe-src -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build -j4
    sha256sum build/libw4a16.so
    python3 -Bu ops/w4a16/k2e/measure.py /work/build/libw4a16.so' 2>&1 | tee device.log
REMOTE
)
tar --exclude=__pycache__ -cf - ops/w4a16 |
    ssh -o BatchMode=yes ychy-a2 "flock -w 3600 /tmp/claude-k-die1.lock -c $(printf %q "id=$id; $remote")" 2>&1 |
    tee "$log/run.log"
