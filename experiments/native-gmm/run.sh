#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
src=experiments/native-gmm
case ${1:-scan} in
    scan) entry=measure.py;;
    singleton-workset) entry=single_row.py;;
    *) exit 2;;
esac
id=C0-$(date -u +%Y%m%dT%H%M%SZ)
remote=$(cat <<'REMOTE'
set -euo pipefail
dir=$HOME/ascend-lab-runtime/c0/$id
mkdir -p "${dir%/*}"; mkdir "$dir"; cd "$dir"; tar xf -
image=quay.io/ascend/vllm-ascend@sha256:e0e9b3bee1b50fec0b2dec802fa458b1ce0cc428521a41007735d1b85b3732c4
src=experiments/native-gmm
opts=(--pull=never --rm --network none -v "$PWD:/work:rw" -w /work --entrypoint /bin/bash)
echo "$id $dir $image"
podman run "${opts[@]}" "$image" -c "python3 -m py_compile $src/*.py" 2>&1 | tee build.log
(
    flock -w 3600 9
    state() { npu-smi info -t proc-mem -i 8 -c 1; }
    idle='^[[:space:]]*No process in device\.[[:space:]]*$'
    while true; do
        s=$(state); echo "$s"
        busy=0
        cids=$(podman ps -q)
        for cid in $cids; do
            spec=$(podman inspect --format '{{json .HostConfig.Devices}}' "$cid")
            if [[ $spec == *'"/dev/davinci1"'* ]]; then busy=1; fi
        done
        if [[ $s =~ $idle && $busy == 0 ]]; then break; fi
        sleep 30
    done
    cleanup() {
        rc=$?; set +e
        podman container exists "$id"; missing=$?
        s=$(state) && [[ $s =~ $idle && $missing == 1 ]] || exit 1
        echo "$s"; echo "post: container absent; die1 idle; rc=$rc"; exit "$rc"
    }
    trap cleanup EXIT
    status=0
    podman run "${opts[@]}" --name "$id" --group-add keep-groups \
        --device /dev/davinci1 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
        -v /etc/ascend_install.info:/etc/ascend_install.info:ro -e ASCEND_RT_VISIBLE_DEVICES=0 -e TASK_QUEUE_ENABLE=0 \
        "$image" -c "source /usr/local/Ascend/cann-9.2.1/set_env.sh && python3 -Bu $src/$entry" 2>&1 | tee device.log || status=$?
    if grep -Fq '507033' device.log build.log; then echo 'INVALID: 507033'; exit 1; fi
    exit "$status"
) 9>/tmp/claude-k-die1.lock
REMOTE
)
tar -cf - "$src/routes.py" "$src/measure.py" "$src/single_row.py" "$src/run.sh" | ssh -o BatchMode=yes ychy-a2 "id=$id; entry=$entry; $remote"
