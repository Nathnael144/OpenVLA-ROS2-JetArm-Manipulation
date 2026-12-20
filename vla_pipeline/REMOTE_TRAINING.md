# Remote VLA Baseline Training

This baseline is a small custom VLA model for JetArm data:

- image
- instruction
- action vector

It is not OpenVLA fine-tuning yet. It is the first supervised VLA baseline.

## 1. Build the remote bundle on Jetson

From the workspace root:

```bash
cd /home/jetson/Documents/ros2_ws
bash experiments/vla_finetune/package_remote_training.sh
```

This creates:

```bash
experiments/vla_finetune/remote_bundle/jetarm_vla_baseline_remote.tar.gz
```

## 2. Copy the bundle to the remote machine

Example:

```bash
scp experiments/vla_finetune/remote_bundle/jetarm_vla_baseline_remote.tar.gz user@REMOTE_HOST:~/
```

## 3. Unpack on the remote machine

```bash
mkdir -p ~/jetarm_vla_remote
tar -xzf ~/jetarm_vla_baseline_remote.tar.gz -C ~/jetarm_vla_remote
cd ~/jetarm_vla_remote
```

## 4. Install Python dependencies

If you already have a working PyTorch environment, use it. Otherwise:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-vla-baseline.txt
```

If you need a CUDA build of PyTorch, install the correct wheel for that machine instead of the default CPU-only package path.

## 5. Start balanced baseline training

```bash
export MPLCONFIGDIR=/tmp/mplconfig
mkdir -p /tmp/mplconfig
python3 -u train_vla_baseline.py \
  --data-dir training_exports/balanced_v1_portable \
  --output-dir runs/vla_baseline_v1_remote \
  --epochs 12 \
  --batch-size 32 \
  --image-size 96 \
  --device cuda
```

If the remote machine has no GPU:

```bash
python3 -u train_vla_baseline.py \
  --data-dir training_exports/balanced_v1_portable \
  --output-dir runs/vla_baseline_v1_remote_cpu \
  --epochs 12 \
  --batch-size 16 \
  --image-size 96 \
  --device cpu
```

## 6. Output files

After training, check:

- `runs/.../best_model.pt`
- `runs/.../history.json`
- `runs/.../loss.png`
- `runs/.../reg_mae.png`
- `runs/.../discrete_acc.png`

## 7. Run inference on the remote machine

```bash
python3 infer_vla_baseline.py \
  --checkpoint runs/vla_baseline_v1_remote/best_model.pt \
  --image-path training_exports/balanced_v1_portable/images/episode_20260603_112359/frame_000000.jpg \
  --instruction "pick the red block and place it in the left zone" \
  --device cuda \
  --image-size 96
```

Replace `sample_image.jpg` with a real image path from the export or a copied dataset frame.

## Included in the bundle

- `action_vector.py`
- `vla_dataset.py`
- `train_vla_baseline.py`
- `infer_vla_baseline.py`
- `requirements-vla-baseline.txt`
- `training_exports/balanced_v1_portable`

Use the portable balanced export first. It includes the referenced RGB frames, so it can train on another machine without access to `/tmp/jetarm_vla_dataset`.
