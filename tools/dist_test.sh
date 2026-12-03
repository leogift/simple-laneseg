#!/usr/bin/env bash
set -x

timestamp=`date +"%y%m%d.%H%M%S"`

WORK_DIR=${WORK_DIR:-work_dirs/lanesegnet_r18_olv2_subset_A}
CONFIG=${CONFIG:-projects/configs/lanesegnet_regx800m_olv2_subset_A.py}

CHECKPOINT=${WORK_DIR}/latest.pth

GPUS=$1
PORT=${PORT:-28510}

python -m torch.distributed.run --nproc_per_node=$GPUS --master_port=$PORT \
    tools/test.py $CONFIG $CHECKPOINT --launcher pytorch \
    --out-dir ${WORK_DIR}/test --eval openlane_v2 ${@:2} \
    2>&1 | tee ${WORK_DIR}/test.${timestamp}.log
