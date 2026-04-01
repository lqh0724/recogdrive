set -x

TRAIN_TEST_SPLIT=navtest

export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
export NUPLAN_MAPS_ROOT="/home/lqh/navsim_workspace/dataset/maps"
export NAVSIM_EXP_ROOT="/data3/lqh/recogdrive/exp"
export NAVSIM_DEVKIT_ROOT="/data3/lqh/recogdrive"
export OPENSCENE_DATA_ROOT="/home/lqh/navsim_workspace/dataset"
export NCCL_IB_DISABLE=0
export NCCL_P2P_DISABLE=0
export NCCL_SHM_DISABLE=0

MASTER_PORT=${MASTER_PORT:-63669}
PORT=${PORT:-63665}
GPUS=${GPUS:-4}  #如果环境变量 GPUS 已经有值了，就用现成的；如果它是空的或者没定义，那就强行给它赋值为 4
GPUS_PER_NODE=${GPUS_PER_NODE:-4} 
NODES=$((GPUS / GPUS_PER_NODE))
export MASTER_PORT=${MASTER_PORT}
export PORT=${PORT}

echo "GPUS: ${GPUS}"
export CUDA_LAUNCH_BLOCKING=1


CHECKPOINT="/data3/lqh/recogdrive/models/ReCogDrive-2B-RL/ReCogDrive_Diffusion_Planner_2B_RL.ckpt"


# 1. Set NAVSIM dataset and related environment variables
# 2. Configure torchrun (e.g., single machine: --nproc_per_node=8; adjust for multi-node)
# 3. Set agent.vlm_path and agent.checkpoint_path CHECKPOINT
#nproc 指的是 "number of processes"（进程数）。 在深度学习中，通常 1 个进程 = 1 张显卡。 由于你手里只有 4 张卡，你必须把这个数字从 8 改成 4
# checkpoint 包含了权重文件。 它可能还包含一些额外信息，比如：当前训练到了第几轮（Epoch）、优化器的状态（Optimizer State）等。
torchrun \
    --nproc_per_node=4 \
    $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score_recogdrive.py \
    train_test_split=$TRAIN_TEST_SPLIT \
    agent=recogdrive_agent \
    agent.checkpoint_path="'$CHECKPOINT'" \
    agent.vlm_path='/data3/lqh/recogdrive/models/ReCogDrive-VLM-2B' \
    agent.cam_type='single' \
    agent.grpo=False \
    agent.cache_hidden_state=False \
    agent.vlm_type="internvl" \
    agent.dit_type="small" \
    agent.vlm_size="small" \
    agent.sampling_method="ddim" \
    experiment_name=recogdrive_agent_eval

