#!/usr/bin/env bash
#
# Does NVIDIA MPS make several training runs on one GPU faster? Three rounds of 8 minutes each:
#   4 runs without MPS, 4 runs with MPS, 8 runs with MPS       (SOAP, width 512 and depth 4 in turn, like the real runs)
# Needs a GPU of its own, so submit it as a job, from the project root:
#   bash scripts/msi_submit.sh  --job-name=mps_test --time=01:00:00 "bash scripts/mps_test.sh"
#   bash scripts/tamu_submit.sh --job-name=mps_test --time=01:00:00 "bash scripts/mps_test.sh"
# The results are in the job's .slurm.out file. The test runs are deleted at the end, unless one failed.

MINUTES=${MINUTES:-8}
D=runs/mps_test_${SLURM_JOB_ID:-local}
export OMP_NUM_THREADS=2
mkdir -p $D
bad=0

round() {                                         # round <name> <number of runs>
  name=$1; n=$2; pids=()
  for ((i = 0; i < n; i++)); do
    if ((i % 2)); then net="hidden=256 depth=4"; else net="hidden=512 depth=2"; fi
    python -m qcsurrogate.stage1.train $D/${name}_$i seed=$i gen_share=1.0 $net optimizer=soap lr=3e-3 beta1=0.95 beta2=0.95 \
      minutes=$MINUTES val_every=1000 > $D/${name}_$i.txt 2>&1 &
    pids+=($!)
  done
  nvidia-smi --query-gpu=power.draw,memory.used --format=csv,noheader,nounits -l 5 > $D/$name.gpu & watch=$!
  for i in "${!pids[@]}"; do
    wait ${pids[$i]} || { echo "$name: run $i failed:"; tail -n 3 $D/${name}_$i.txt; bad=1; }
  done
  kill $watch; wait $watch 2>/dev/null
  python - $D/$name $n <<'PY'
import csv, os, statistics, sys
rates = []
for i in range(int(sys.argv[2])):                 # steps per minute, from the first to the last row of log.csv
    path = f"{sys.argv[1]}_{i}/log.csv"
    r = list(csv.DictReader(open(path))) if os.path.exists(path) else []
    if len(r) > 1:
        rates.append((int(r[-1]["step"]) - int(r[0]["step"])) / (float(r[-1]["minutes"]) - float(r[0]["minutes"])))
gpu = [[float(x) for x in line.split(",")] for line in open(sys.argv[1] + ".gpu") if line.count(",") == 1]
if rates and gpu:
    print(f"{os.path.basename(sys.argv[1]):10s} {len(rates)} runs   all together {sum(rates) / 60:6.1f} steps/s   each {1e6 / 60 / statistics.mean(rates):5.1f} h per 1M steps"
          f"   power {statistics.median(g[0] for g in gpu):4.0f} W   memory {max(g[1] for g in gpu) / 1024:5.1f} GB", flush=True)
PY
}

round no_mps_4 4

# start MPS: programs started from here on share the GPU through it
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_${SLURM_JOB_ID:-local} CUDA_MPS_LOG_DIRECTORY=/tmp/mps_${SLURM_JOB_ID:-local}
mkdir -p $CUDA_MPS_PIPE_DIRECTORY
nvidia-cuda-mps-control -d || { echo "MPS does not start on this machine"; exit 1; }
trap 'echo quit | nvidia-cuda-mps-control' EXIT
export CUDA_VISIBLE_DEVICES=0                     # MPS holds only this job's GPU and numbers it 0

round mps_4 4
if [ -z "$(echo get_server_list | nvidia-cuda-mps-control)" ]; then echo "WARNING: the runs did not use MPS"; fi
round mps_8 8

if ((bad)); then echo "logs kept in $D"; exit 1; fi
rm -r $D
