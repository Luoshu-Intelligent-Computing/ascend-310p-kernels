#!/usr/bin/env bash
set -euo pipefail
id=C1b-$(date -u +%Y%m%dT%H%M%SZ)
remote=$(cat <<'REMOTE'
set -euo pipefail
dir=$HOME/ascend-lab-runtime/c1b/$id
mkdir -p "$dir"; cd "$dir"; tar xf -
image=quay.io/ascend/vllm-ascend@sha256:e0e9b3bee1b50fec0b2dec802fa458b1ce0cc428521a41007735d1b85b3732c4
src=experiments/cube_feed/c1b
opts=(--pull=never --rm --network none -v "$PWD:/work:rw" -w /work --entrypoint /bin/bash)
echo "$id $dir $image"
podman run "${opts[@]}" "$image" -c "source /usr/local/Ascend/cann-9.2.1/set_env.sh && cmake -S $src -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j4" 2>&1 | tee build.log
(
    flock -w 3600 9
    idle() {
        local state
        state=$(npu-smi info -t proc-mem -i 8 -c 1) || return 1
        echo "$state"; [[ $state =~ ^[[:space:]]*No\ process\ in\ device\.[[:space:]]*$ ]]
    }
    idle
    for cid in $(podman ps -q); do
        spec=$(podman inspect --format '{{json .Config.CreateCommand}}' "$cid")
        [[ $spec != *'/dev/davinci1"'* ]] || { echo "die1 mapped by $cid"; exit 1; }
    done
    cleanup() {
        rc=$?; set +e
        podman container exists "$id"; missing=$?
        idle && [[ $missing == 1 ]] || exit 1
        echo "post: container absent; die1 idle; rc=$rc"; exit "$rc"
    }
    trap cleanup EXIT
    status=0
    podman run "${opts[@]}" --name "$id" --group-add keep-groups \
        --device /dev/davinci1 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
        -v /etc/ascend_install.info:/etc/ascend_install.info:ro -e ASCEND_RT_VISIBLE_DEVICES=0 -e TASK_QUEUE_ENABLE=0 \
        "$image" -c "source /usr/local/Ascend/cann-9.2.1/set_env.sh && python3 -Bu $src/measure.py" 2>&1 | tee device.log || status=$?
    if grep -Fq '507033' device.log; then echo 'INVALID: 507033'; exit 1; fi
    exit "$status"
) 9>/tmp/claude-k-die1.lock
REMOTE
)
tar -cf - ops/w4a16/kernel.cpp experiments/cube_feed/c1b | ssh -o BatchMode=yes ychy-a2 "id=$id; $remote"
