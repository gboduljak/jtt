# JtT: Rethinking Point Trajectory Diffusion for Diverse and Rigid Motion from an Image

This repository contains the JtT model, its training script, and the code for sampling from the released
checkpoints. Samples are scored with [whn-trackbench](https://github.com/gboduljak/whn-trackbench).

The sections below walk through reproducing the paper's results on Kubric-A, Physics 101 and MammalMotion.

## Setup

The commands in this README rely on a few variables. Set them once, then clone the two repositories.

```bash
export JTT=/path/to/jtt                       # this repository
export TB=/path/to/whn-trackbench             # the scoring repository
export WORK=/path/to/large/disk               # data, samples and scores; no spaces in the path
export JTT_HUB_DIR=$WORK/assets               # DINOv2 code and weights
export CKPTS=$WORK/ckpts                      # the released checkpoints
export PYJ=/path/to/envs/jtt/bin/python       # Python of the jtt environment
export PYS=/path/to/envs/jtt-score/bin/python # Python of the jtt-score environment
mkdir -p $WORK/{assets,ckpts,data,bench,samples,scores}
git clone https://github.com/gboduljak/jtt $JTT
git clone https://github.com/gboduljak/whn-trackbench $TB
```

There are three conda environments: `jtt` is needed for all three benchmarks, `jtt-score` for Kubric-A and Physics
101, and `mm-data` only for MammalMotion. Please create them one after the other rather than in parallel.

| Environment | Used for | File |
|---|---|---|
| `jtt` | sampling, data preparation, MammalMotion scoring | `envs/jtt.yml` |
| `jtt-score` | scoring with whn-trackbench | `envs/jtt-score.yml` |
| `mm-data` | building the MammalMotion evaluation windows | `envs/mm-data.yml` |

```bash
conda env create -p /path/to/envs/jtt       -f $JTT/envs/jtt.yml
conda env create -p /path/to/envs/jtt-score -f $JTT/envs/jtt-score.yml
```

Finally, download DINOv2 and our checkpoints (about 15 GB). The last command checks the downloaded checkpoints and
stays silent if every file is intact.

```bash
git clone https://github.com/facebookresearch/dinov2 $JTT_HUB_DIR/facebookresearch_dinov2_main
git -C $JTT_HUB_DIR/facebookresearch_dinov2_main checkout --detach 7b187bd4df8efce2cbcbbb67bd01532c19bf4c9c
mkdir -p $JTT_HUB_DIR/checkpoints
wget -q -O $JTT_HUB_DIR/checkpoints/dinov2_vits14_reg4_pretrain.pth \
  https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_reg4_pretrain.pth
for f in $(awk '{print $2}' $JTT/checkpoints.sha256); do
  echo $f; mkdir -p $CKPTS/$(dirname $f)
  [ -e $CKPTS/$f ] || { wget -q ${HF_TOKEN:+--header="Authorization: Bearer $HF_TOKEN"} -O $CKPTS/$f.part \
    https://huggingface.co/Gabrijel/jtt/resolve/main/$f && mv $CKPTS/$f.part $CKPTS/$f; }
done
(cd $CKPTS && sha256sum -c --quiet $JTT/checkpoints.sha256)
```

## Kubric-A

The Kubric-A results cover two models: `S_dense` and `B_dense`. For each of them we release
the checkpoints at 60K, 70K, 80K, 90K and 100K steps (`0060000` to `0100000`).

Start by downloading the benchmark. The sampler looks for it in a folder named `movi_a_rval`, hence the link. Then
sample each of the 10 checkpoints. The block below does it for one, where `m` is the model and `s` the step.
Sampling needs a GPU with 24 GB of memory. The 16 scenes are independent, so you can run them in parallel, one
process per GPU (set `CUDA_VISIBLE_DEVICES` for each).

```bash
cd $WORK && $PYJ $TB/scripts/download_benchmark.py --out $WORK/bench
mkdir -p $WORK/inputs && ln -sfn $WORK/bench/256x256/train $WORK/inputs/movi_a_rval

m=S_dense; s=0060000
for scene in $(seq 42 57); do
  cd $JTT && $PYJ sample_kubric.py --ckpt_path $CKPTS/kubric_a/$m/checkpoints/$s.pt --output_dir $WORK/samples/movi_a/$m/$s \
    --input_dir_base $WORK/inputs --scene_index $scene --rollouts $(seq 1 64)
done
```

Because each evaluation test case has 64 futures for one initial condition, we provide a faster, batched sampler `sample_kubric_batched.py`. However, for exact comparison with the paper, use `sample_kubric.py` (the slow, unbatched sampler), as batched sampling differs slightly—with core quality and rigidity metrics (FVMD, LRTL, Object motion, Precision) staying within ~0.5–1.6% mean |Δ|.

Scoring runs on the CPU, ideally with 32 cores. For each checkpoint, the first command computes FVMD, Best-of-K and
LRTL (the `whn_metrics` file) and the second the 3D rigid fit and object motion (the `additional_metrics` file).
Please keep the file names as they are: `summarize.py` reads the training step from the seven digits in the name,
and expects the `whn_metrics` files before the `additional_metrics` ones.

```bash
cd $TB
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 $PYS scripts/kubric/score_parallel.py \
    --data_root $WORK/bench/256x256/train --jobs 16 --threads 2 --whn_time_resampling \
    --output $WORK/scores/movi_a/$m/${s}_sde1000_whn_metrics.json $WORK/samples/movi_a/$m/$s/SDE/Euler/NFE=1000
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $PYS -m trackbench \
    --data_root $WORK/bench/256x256/train --include_gt --additional_metrics_only --workers 16 \
    --output $WORK/scores/movi_a/$m/${s}_sde1000_additional_metrics.json \
    $WORK/samples/movi_a/$m/$s/SDE/Euler/NFE=1000
```

Once all 10 checkpoints are sampled and scored, the last command prints the average over the five checkpoints of
each model, with the best one in parentheses.

```bash
S=$WORK/scores/movi_a
cd $TB && $PYS scripts/kubric/summarize.py --steps 60000 100000 \
    --row "S (Dense)=$S/S_dense/*_sde1000_whn_metrics.json,$S/S_dense/*_sde1000_additional_metrics.json" \
    --row "B (Dense)=$S/B_dense/*_sde1000_whn_metrics.json,$S/B_dense/*_sde1000_additional_metrics.json"
```

## Physics 101

The Physics 101 results use the five checkpoints from 160K to 200K steps.

First download the validation split, check it, and prepare the data for the sampler and for scoring.

```bash
D=$WORK/data/physics101/tars; mkdir -p $D/validation
R=https://huggingface.co/datasets/Gabrijel/what-happens-next-physics-101/resolve/ef56cf92c96a437e2c69e23893961dacdafc0627
for i in 0 1 2 3 4 5; do wget -q -O $D/validation/0000$i.tar $R/validation/0000$i.tar; done
(cd $D && grep ' validation/' $JTT/physics101.sha256 | sha256sum -c)
cd $TB && $PYS scripts/download_physics101.py --tars_dir $D --out $WORK/bench/physics101
cd $JTT && $PYJ prepare_physics101.py export --src $D --out $WORK/data/physics101/export --splits validation --workers 6
$PYJ prepare_physics101.py verify --src $D --out $WORK/data/physics101/export --splits validation --num 600
$PYJ pack_physics101.py pack --dataset_root $WORK/data/physics101/export --out $WORK/data/physics101_pack
```

Sampling a checkpoint uses four GPUs with 16 GB of memory each and writes about 8 GB of samples.

```bash
for s in 0160000 0170000 0180000 0190000 0200000; do
  cd $JTT && CUDA_VISIBLE_DEVICES=0,1,2,3 $PYJ sample_physics101.py --ckpt_path $CKPTS/physics101/checkpoints/$s.pt \
    --output_dir $WORK/samples/physics101/jtt/step_$s --dataset_root $WORK/data/physics101_pack --settings ode-10@16 \
    --gpus 0,1,2,3 --keep_samples 16
done
```

If you would rather run one process per GPU, start the same command four times with `--shard 0` to `--shard 3`
added, each with its own `CUDA_VISIBLE_DEVICES`, and then once more with `--merge_only` and `CUDA_VISIBLE_DEVICES=`
to merge the results.

Then score each checkpoint, for which 16 CPU cores are enough, and average over the five.

```bash
for s in 0160000 0170000 0180000 0190000 0200000; do
  cd $TB && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $PYS -m trackbench.physics101 \
    $WORK/samples/physics101/jtt/step_$s/ode-10 --data_root $WORK/bench/physics101 \
    --output $WORK/scores/physics101/jtt/step_$s.json --workers 16
done
cd $TB && $PYS scripts/physics101/summarize.py --row "JtT-B (Dense)=$WORK/scores/physics101/jtt/step_*.json"
```

## MammalMotion

The MammalMotion results use the five checkpoints from 960K to 1M steps. This is the heaviest of the three
benchmarks: sampling runs on 8 GPUs with 24 GB of memory each, scoring uses 64 CPU cores, and building the
evaluation windows needs about 400 GB of free disk space, most of it only temporarily.

The model takes DINOv3 ViT-L/16 features. Those weights are gated, so you first need to request access on [Meta's
download page](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/) and save
`dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth` in `$WORK/assets/`. Scoring uses the metric code of
[MotionForecasting](https://github.com/google-deepmind/motion-forecasting), which is licensed under CC BY-NC 4.0.

```bash
export PYD=/path/to/envs/mm-data/bin/python
export MF=$WORK/code/motion-forecasting
export DINOV3_REPO_DIR=$WORK/assets/dinov3
export DINOV3_VITL16_WEIGHTS=$WORK/assets/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
echo "8aa4cbddda325040fc78db2c272754af6ebe8ff2c55f6ec4f1964d8890f66035  $DINOV3_VITL16_WEIGHTS" | sha256sum -c
conda env create -p /path/to/envs/mm-data -f $JTT/envs/mm-data.yml
git clone https://github.com/facebookresearch/dinov3 $DINOV3_REPO_DIR
git -C $DINOV3_REPO_DIR checkout 6876159a11b4df116f30f667f8c9888617df0751
git clone https://github.com/google-deepmind/motion-forecasting $MF
git -C $MF checkout 4c3d54512452c887c7b7946e8ef8c19a609eee73
mkdir -p $MF/tools && cp $JTT/mammalmotion/mf_tools/*.py $MF/tools/
```

The official evaluation windows of MammalMotion are not public, but the procedure that builds them is. We follow that
procedure and release our windows: `mammalmotion/eval_windows_v1.jsonl` lists the 900 windows over all species and
the 567 Panthera windows, and the commands below rebuild them exactly.

Next, fetch the inputs (the tracks released with MotionForecasting, the MammalNet annotations and the MammalNet
videos) and build the evaluation windows. The `videos` step downloads and unpacks about 365 GB. It takes a few hours
and prints nothing until it ends.

```bash
cd $JTT
bash mammalmotion/fetch_inputs.sh release
bash mammalmotion/fetch_inputs.sh annotations
bash mammalmotion/fetch_inputs.sh videos
bash mammalmotion/rebuild_windows.sh
```

Finally, sample and score. For every checkpoint, the first command samples without the motion vector and the second
given the motion vector, with three Euler steps, a timestep shift of 12 and five samples (`ode-3-s12@5`). Each
command scores its samples when it is done. The last command prints Average (Best) over the five checkpoints for
both settings.

```bash
cd $JTT
P=$WORK/data/mammalmotion/eval_pack; R=$WORK/samples/mammalmotion
for S in 0960000 0970000 0980000 0990000 1000000; do
  $PYJ eval_mammalmotion.py job --task eval --ckpt $CKPTS/mammal_motion/checkpoints/$S.pt --out $R/$S --pack $P \
    --baseline_repo $MF --eval_sets all_species panthera --num_samples 5 --sampler_type ODE --sampling_method euler \
    --sampling_steps 100 --time_grid uniform --time_shift 1.0 --cfg_scale 1.0 \
    --batch_size 64 --gpus 0,1,2,3,4,5,6,7
  $PYJ eval_mammalmotion.py job --task sweep --ckpt $CKPTS/mammal_motion/checkpoints/$S.pt --out $R/${S}_vector --pack $P \
    --baseline_repo $MF --sweep_configs ode-3-s12@5 --sweep_sets all_species panthera --batch_size 64 --gpus 0,1,2,3,4,5,6,7
done
$PYJ eval_mammalmotion.py table $R
```

To run one process per GPU instead, start each `job` command eight times with `--shard 0` to `--shard 7` added, each
with one visible GPU, and then once more with `--merge_only` and `CUDA_VISIBLE_DEVICES=`. That last run does the
scoring.
