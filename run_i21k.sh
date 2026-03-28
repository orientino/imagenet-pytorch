#!/bin/bash
#SBATCH -J i21k
#SBATCH --qos=default
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=1-00:00:00
#SBATCH --output=%x-%j.out

SEED=42
WD=0
BS=256
EP=1
DATA=i21k
ACC_STEPS=4
LR=1e-3
MOM=0.9

DIR_DATA=data
DIR_OUTPUT=outputs

NAME=vit_lr${LR}_bs$((BS*ACC_STEPS))_mom${MOM}_ep${EP}_seed${SEED}

python train.py \
    --seed $SEED \
    --bs $BS \
    --lr $LR \
    --wd $WD \
    --mom $MOM \
    --data $DATA \
    --epochs $EP \
    --accum_steps $ACC_STEPS \
    --dir_data $DIR_DATA \
    --dir_output $DIR_OUTPUT \
    --run_name $NAME \
    --n_workers 8 \
    --log_interval 100 \
    --eval_interval 1000
