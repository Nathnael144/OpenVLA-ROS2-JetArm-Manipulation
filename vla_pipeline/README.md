# JetArm VLA Workflow Guide

This folder is the working area for the JetArm `vision + language -> action` baseline.

The purpose of this workflow is to:

1. collect real robot demonstrations
2. validate and organize the dataset
3. export a training-ready VLA dataset
4. train a first baseline model
5. evaluate the trained model
6. continue the same work smoothly from another device

This is a `baseline VLA training workflow`, not full `OpenVLA fine-tuning` yet.

## Open X Adaptation

This repo now also includes the first scaffolding for trying external Open X
robot data before final JetArm fine-tuning.

Files:

- `OPENX_ADAPTATION_PLAN.md`
  - ranked dataset shortlist and adaptation workflow
- `openx_candidate_datasets.csv`
  - tracking sheet for the first external datasets to try
- `openx_intermediate_schema.json`
  - common step-level format for filtered external data
- `convert_openx_intermediate.py`
  - packages filtered external steps into JetArm-style raw episode folders
- `extract_utokyo_openx_subset.py`
  - extracts a tiny `utokyo_xarm_pick_and_place` subset into the common
    intermediate JSONL format
- `extract_bridge_openx_subset.py`
  - extracts filtered pick/place-like Bridge episodes into the same
    intermediate JSONL format
- `split_manifest_random.py`
  - creates train/val/test splits for external datasets with many singleton
    instructions, such as filtered Bridge subsets
- `combine_vla_exports.py`
  - combines portable VLA exports, useful for external Open X pretraining
    bundles before final JetArm fine-tuning
- `requirements-openx.txt`
  - optional dependencies for reading Open X RLDS/TFDS data

Recommended order:

1. start with `utokyo_xarm_pick_and_place_converted_externally_to_rlds`
2. add a filtered subset of `bridge`
3. optionally add `jaco_play`
4. convert all into the common intermediate format
5. package them into JetArm raw episodes
6. run the existing validation, manifest, split, and export tools
7. fine-tune last on your own real JetArm data

Important:

- do not mix everything at once
- start with small subsets only
- keep only pick/place-like tabletop single-arm gripper tasks first

## 1. What This Folder Contains

### Core training code
- `train_vla_baseline.py`
  - trains the first small VLA baseline
- `infer_vla_baseline.py`
  - runs one-image, one-instruction inference
- `evaluate_vla_qualitative.py`
  - runs held-out qualitative comparisons and writes JSON/CSV reports
- `action_vector.py`
  - defines the fixed action target representation
- `vla_dataset.py`
  - dataset loader for the exported JSONL step files

### Dataset tools
- `tools/vla_dataset_tools.py`
  - validates episodes
  - builds manifests
  - creates train/val/test splits
  - exports step-level training files
  - can create a `portable` export with copied RGB frames

### Planning and documentation
- `docs/vla_2_month_timeline.pdf`
  - project timeline
- `REMOTE_TRAINING.md`
  - remote-device training notes

### Data products
- `manifests/`
  - valid episode manifests
- `splits/`
  - train/val/test episode splits
- `training_exports/`
  - model-ready training exports
- `runs/`
  - training outputs and plots

## 2. Overall Workflow

The intended order is:

1. collect demonstrations on the robot
2. validate the recorded episodes
3. build training manifests
4. split into train/val/test
5. export step-level VLA data
6. train the baseline model
7. inspect plots and metrics
8. run inference checks
9. move to shadow-mode robot testing

## 3. Purpose Of Each Step

### Step A: Data collection
Purpose:
- capture real robot behavior
- connect camera frames, language instructions, and robot actions
- build the raw supervision for VLA training

The recorded data should answer:
- what the robot saw
- what instruction it was given
- what action was taken next

### Step B: Validation
Purpose:
- detect broken recordings
- remove zero-step or corrupted episodes
- ensure camera info and actions are present

Without validation, training may fail or learn from bad data.

### Step C: Manifest creation
Purpose:
- define which episodes belong in training
- separate successful and failed runs
- make the dataset reproducible

### Step D: Split creation
Purpose:
- create deterministic train/val/test splits
- allow fair evaluation
- prevent training and testing on the same episodes

### Step E: Export creation
Purpose:
- convert raw episode folders into step-level VLA records
- make the dataset easy to consume in PyTorch
- optionally make the export portable for another machine

### Step F: Baseline training
Purpose:
- check whether the dataset is learnable
- establish a first result before larger model fine-tuning
- create a comparison point for future OpenVLA work

### Step G: Post-training evaluation
Purpose:
- verify whether the model actually learned useful behavior
- inspect failure patterns
- decide whether dataset quality or model design needs improvement

## 4. Local Robot Data Collection

### Required components
- JetArm hardware stack
- camera stream
- keyboard teleoperation
- instruction CLI
- data recorder

### Main recorder-related ROS nodes
- `vla_keyboard_teleop_node`
- `vla_data_recorder_node`
- `vla_instruction_cli`

### Recorder output location
By default:

```bash
/tmp/jetarm_vla_dataset
```

Each episode folder contains:
- `frames/frame_*.jpg`
- optional `depth/*.png`
- `episode.json`

Dataset summary file:

```bash
/tmp/jetarm_vla_dataset/episode_summary.csv
```

## 5. Example Data Collection Workflow

### Start the recorder

```bash
cd /home/jetson/Documents/ros2_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_HOME=/tmp/ros_home
export ROS_LOG_DIR=/tmp/ros_logs
mkdir -p /tmp/ros_home /tmp/ros_logs
ros2 launch llm_arm_bridge jetarm_vla_data_collection.launch.py
```

This launch starts:
- JetArm SDK
- depth camera
- VLA recorder
- live camera viewer window

### Start the instruction CLI

```bash
cd /home/jetson/Documents/ros2_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 run llm_arm_bridge vla_instruction_cli
```

### Start keyboard teleop

```bash
cd /home/jetson/Documents/ros2_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 run llm_arm_bridge vla_keyboard_teleop_node
```

Important keyboard controls for data quality:

- `1/2/3`: jump directly to `left` / `center` / `right` zone and record a `named_zone` action
- `j`: toggle `fine` and `coarse` Cartesian step size
- `b`: record a single retreat move after placement instead of many tiny manual back-off steps
- `v`: record a no-motion placed-state snapshot
- `h`: return home after the placed result is already visible

### Example CLI procedure
In the instruction terminal:

1. enter an instruction, for example:
   `pick the red block and place it in the left zone`
2. type:
   `:start`
3. perform the demonstration
4. type:
   `:success`
   or
   `:fail`

### Current raw dataset snapshot on this branch

Raw dataset path inside the repo:

```bash
experiments/vla_finetune/raw_dataset/jetarm_vla_dataset
```

Current validated snapshot:
- `101` total episodes
- `97` successful episodes
- `4` failed episodes
- `0` invalid episodes

June 16, 2026 addition:
- `49` locally collected episodes in `/tmp/jetarm_vla_dataset`
- `48` successful and `1` failed
- `46` training-ready episodes
- `43` balanced training-ready episodes
- post-place quality on the local June 16 round:
  - `43` single-retreat demos
  - `1` multi-retreat demo
  - `5` no-retreat demos

Session files added with this update:
- `episode_20260616_143339`
- `episode_20260616_143541`
- `episode_20260616_143732`
- `episode_20260616_150027`
- `episode_20260616_150142`
- `episode_20260616_150624`
- `episode_20260616_150712`
- `episode_20260616_150802`
- `episode_20260616_154843`
- `episode_20260616_155048`
- `episode_20260616_155143`
- `episode_20260616_155244`
- `episode_20260616_155336`
- `episode_20260616_155424`
- `episode_20260616_155528`
- `episode_20260616_155619`
- `episode_20260616_155703`
- `episode_20260616_155804`
- `episode_20260616_155915`
- `episode_20260616_155955`
- `episode_20260616_160039`
- `episode_20260616_160147`
- `episode_20260616_160232`
- `episode_20260616_160325`
- `episode_20260616_160429`
- `episode_20260616_160525`
- `episode_20260616_160621`
- `episode_20260616_160706`
- `episode_20260616_160808`
- `episode_20260616_160858`
- `episode_20260616_160957`
- `episode_20260616_161104`
- `episode_20260616_161219`
- `episode_20260616_161316`
- `episode_20260616_161428`
- `episode_20260616_161511`
- `episode_20260616_161604`
- `episode_20260616_163706`
- `episode_20260616_163805`
- `episode_20260616_163903`
- `episode_20260616_164007`
- `episode_20260616_164044`
- `episode_20260616_164129`
- `episode_20260616_164228`
- `episode_20260616_164319`
- `episode_20260616_164405`
- `episode_20260616_164450`
- `episode_20260616_164545`
- `episode_20260616_164630`
- `raw_dataset/jetarm_vla_dataset/episode_summary.csv`

## 6. Recommended Instruction Coverage

At minimum, collect examples covering:

- `red`, `green`, `blue`
- `left`, `center`, `right`

Suggested direct instructions:
- `pick the red block and place it in the left zone`
- `pick the red block and place it in the center zone`
- `pick the red block and place it in the right zone`
- `pick the green block and place it in the left zone`
- `pick the green block and place it in the center zone`
- `pick the green block and place it in the right zone`
- `pick the blue block and place it in the left zone`
- `pick the blue block and place it in the center zone`
- `pick the blue block and place it in the right zone`

Then add paraphrases such as:
- `move the green block to the left zone`
- `take the blue block to the center`
- `put the red block in the right area`

## 7. Validation And Manifest Generation

### Validate episodes

Purpose:
- make sure the episode JSON parses
- check step counts and frame counts
- verify camera info exists

Command:

```bash
cd /home/jetson/Documents/ros2_ws
python3 tools/vla_dataset_tools.py validate \
  --dataset-dir /tmp/jetarm_vla_dataset \
  --out experiments/vla_finetune/episode_validation.csv
```

### Generate clean manifests

Purpose:
- create clean lists of valid episodes
- separate successful and failed data

Command:

```bash
cd /home/jetson/Documents/ros2_ws
python3 tools/vla_dataset_tools.py manifests \
  --dataset-dir /tmp/jetarm_vla_dataset \
  --out-dir experiments/vla_finetune/manifests
```

This produces:
- `all_episodes.csv`
- `successful_episodes.csv`
- `failed_episodes.csv`

### Generate training-ready manifests

Purpose:
- keep only usable successful episodes
- remove bad instructions or unusable runs
- optionally balance by instruction count

Command:

```bash
cd /home/jetson/Documents/ros2_ws
python3 tools/vla_dataset_tools.py training-ready \
  --dataset-dir /tmp/jetarm_vla_dataset \
  --out experiments/vla_finetune/manifests/training_ready_episodes.csv \
  --balanced-out experiments/vla_finetune/manifests/training_ready_balanced_episodes.csv \
  --max-per-instruction 4
```

## 8. Split Creation

Purpose:
- create reproducible train/val/test episode lists
- keep evaluation separate from training

### Balanced split

```bash
cd /home/jetson/Documents/ros2_ws
python3 tools/vla_dataset_tools.py split-manifest \
  --manifest experiments/vla_finetune/manifests/training_ready_balanced_episodes.csv \
  --out-dir experiments/vla_finetune/splits/balanced
```

### Full split

```bash
cd /home/jetson/Documents/ros2_ws
python3 tools/vla_dataset_tools.py split-manifest \
  --manifest experiments/vla_finetune/manifests/training_ready_episodes.csv \
  --out-dir experiments/vla_finetune/splits/full
```

## 9. Export Creation

### Standard export
Purpose:
- create step-level CSV/JSONL training files

### Portable export
Purpose:
- copy the referenced RGB frames into the export itself
- make the dataset trainable on another machine without `/tmp/jetarm_vla_dataset`

This is the preferred export for remote training.

### Create portable balanced export

```bash
cd /home/jetson/Documents/ros2_ws
python3 tools/vla_dataset_tools.py export-vla \
  --split-dir experiments/vla_finetune/splits/balanced \
  --out-dir experiments/vla_finetune/training_exports/balanced_v1_portable \
  --copy-media
```

Result:
- `train_steps.jsonl`
- `val_steps.jsonl`
- `test_steps.jsonl`
- `images/...`

## 10. What The Baseline Model Learns

Current baseline input:
- RGB image
- natural-language instruction

Current baseline target:
- fixed action vector from `action_vector.py`

This is a supervised imitation baseline, not RL and not OpenVLA fine-tuning.

The goal is to test:
- whether the dataset is learnable
- whether image + language can predict robot actions

## 11. Baseline Training

### Local or remote training command

Preferred portable training command:

```bash
cd /home/jetson/Documents/ros2_ws
python3 experiments/vla_finetune/train_vla_baseline.py \
  --data-dir /home/$USER/Documents/ros2_ws/experiments/vla_finetune/training_exports/balanced_v1_portable \
  --output-dir /home/$USER/Documents/ros2_ws/experiments/vla_finetune/runs/vla_baseline_v1_remote \
  --epochs 12 \
  --batch-size 32 \
  --image-size 96 \
  --device cuda
```

CPU fallback:

```bash
cd /home/jetson/Documents/ros2_ws
python3 experiments/vla_finetune/train_vla_baseline.py \
  --data-dir /home/$USER/Documents/ros2_ws/experiments/vla_finetune/training_exports/balanced_v1_portable \
  --output-dir /home/$USER/Documents/ros2_ws/experiments/vla_finetune/runs/vla_baseline_v1_remote_cpu \
  --epochs 12 \
  --batch-size 16 \
  --image-size 96 \
  --device cpu
```

## 12. What To Check After Training

After training completes, inspect:

- `best_model.pt`
- `history.json`
- `loss.png`
- `reg_mae.png`
- `discrete_acc.png`
- `run_config.json`
- `vocab.json`

## 12A. When To Stop Training

Do not train forever by default. Stop training when one of these conditions is true:

### Good stopping conditions
- validation `loss` has stopped improving for several epochs
- validation `reg_mae` is no longer decreasing in a meaningful way
- validation `discrete_acc` has plateaued
- train loss is still dropping, but validation is flat or getting worse

### Early stopping warning signs
- clear overfitting:
  - train keeps improving
  - validation gets worse
- unstable training:
  - large loss spikes
  - validation jumps up and down without trend
- wasted compute:
  - several epochs pass with almost no validation improvement

### Practical rule for this project
For the current baseline, a good rule is:

1. train for a minimum of a few epochs so the model has a chance to learn
2. watch validation `loss`, `reg_mae`, and `discrete_acc`
3. if validation does not improve for about `3-5` consecutive epochs, stop

### What to save when you stop
Always keep:
- `best_model.pt`
- `history.json`
- the training plots
- the exact training command

The goal is not to maximize epochs. The goal is to stop when the best validation behavior has already been reached.

### What healthy training looks like
- train loss decreases
- validation loss decreases or stabilizes
- regression MAE decreases
- discrete accuracy increases

### Warning signs
- train improves but validation gets worse quickly
- loss stays flat
- outputs are unstable or nonsense

## 13. Inference And Evaluation

### Single-image inference

Purpose:
- check whether the model predicts a sensible action from one real frame

Example:

```bash
cd /home/jetson/Documents/ros2_ws
python3 experiments/vla_finetune/infer_vla_baseline.py \
  --checkpoint /home/$USER/Documents/ros2_ws/experiments/vla_finetune/runs/vla_baseline_v1_remote/best_model.pt \
  --image-path /home/$USER/Documents/ros2_ws/experiments/vla_finetune/training_exports/balanced_v1_portable/images/episode_20260603_112359/frame_000000.jpg \
  --instruction "move the green block to the left zone" \
  --device cuda \
  --image-size 96
```

### What to evaluate
- predicted direction roughly matches the task
- zone intent looks correct
- gripper behavior is reasonable
- outputs are not near-random

### Recommended next checks
1. run inference on 5-10 known examples
2. compare predicted actions with ground truth actions from `test_steps.jsonl`
3. inspect both successful and poor examples

## 13A. Current Training Status And What Happened

The current baseline pipeline has been validated end to end:

- dataset export worked
- portable training worked on another machine
- baseline training completed successfully
- inference checks can be run on held-out examples

However, the current baseline is **not ready yet for actual VLA fine-tuning or robot deployment**.

### What happened in the first baseline run

The first portable baseline on:

- `training_exports/balanced_v1_portable`

looked healthy numerically:

- training loss decreased
- validation loss stayed stable
- regression MAE decreased
- discrete accuracy appeared very high

But qualitative evaluation showed an important failure mode:

- predictions often collapsed toward very small near-zero Cartesian actions
- discrete outputs such as `gripper_open`, `gripper_close`, and `go_home` were often near-zero
- different frames with the same instruction sometimes produced nearly identical predictions

This means the baseline was learning a weak average behavior rather than a clearly useful action policy.

### Why the first metrics were misleading

The portable export was heavily dominated by:

- `cartesian_delta` actions
- many tiny repeated motion steps
- very few discrete actions

This produced a strong class imbalance:

- most rows had no discrete action active
- many motion steps were near-duplicates

As a result, `discrete_acc` could look excellent even when the model was not meaningfully predicting gripper or home behavior.

### What we changed next

To diagnose the issue better, we:

1. analyzed the exported step distribution
2. confirmed that most cartesian steps were tiny repeated deltas
3. created a filtered export builder:
   - `rebuild_informative_export.py`
4. built:
   - `training_exports/balanced_v1_informative_portable`
5. retrained the baseline with stronger weighting on discrete-action supervision

The informative export keeps:

- all non-cartesian actions
- nearby context around those actions
- periodic anchor cartesian steps
- larger cartesian moves
- the first and last frames of each episode

### Result of the informative retraining

The filtered retraining helped expose the real learning problem more honestly:

- discrete predictions were no longer fully collapsed
- gripper/home probabilities moved away from near-zero
- but predictions were still too similar across different visual states
- the model still appeared to depend too much on instruction text and not enough on image content

So the project is now in a better diagnostic state, but still **not yet strong enough** for:

- shadow-mode robot testing
- actual VLA fine-tuning
- deployment on hardware

## 13B. Recommended Next Step

The next step is **not** to jump directly into larger-model VLA fine-tuning.

The next step is:

1. collect **targeted additional data**
2. rebuild the portable export
3. rebuild the informative filtered export
4. retrain the baseline
5. re-run held-out qualitative checks

### Core idea for the next collection round

The goal of the next collection round is **not** just to collect more episodes in general.

The goal is to collect episodes that specifically fix the weaknesses observed in training:

- too many tiny repetitive `cartesian_delta` steps
- too few meaningful `gripper` and `home` events
- too little visual diversity for the same instruction
- predictions depending too much on instruction text and not enough on scene state

### What new data should be collected

Do not just collect more of the same demonstrations.

Prioritize new episodes that improve:

- `gripper_close` moments
- `gripper_open` moments
- `home` transitions
- clearly visible approach-to-grasp states
- clearly visible post-grasp transport states
- clear left / center / right placement outcomes
- more variation in block positions
- more variation in camera appearance and scene geometry

Try to avoid adding long episodes that mainly contain hundreds of tiny repetitive cartesian corrections.

### What a strong demonstration should contain

Prioritize short, clean, successful demonstrations with clear stage changes:

1. approach the target block
2. align for grasp
3. close gripper
4. lift
5. transport
6. place
7. open gripper
8. return or home

For the current `go_home` failure, do not return home immediately after the
drop/open step. Also avoid manually creating long tails of tiny repeated
leftward retreat steps after placement. The improved sequence should be:

1. start at home
2. approach the block
3. align with the block
4. close gripper
5. lift the block
6. transport to the requested zone
7. lower/place the block
8. open gripper/drop the block
9. wait `1-3` seconds while the placed block is clearly visible
10. optionally record a no-motion placed-state snapshot with `v`
11. press `b` once for a short retreat up/back if needed
12. press `h` for home only after the placed result is visually obvious

### Collection issue found and fixed

We inspected the data-collection code and confirmed that the repeated
post-placement tail was coming from teleop behavior, not from the recorder.

What was happening:

- manual Cartesian keys recorded one separate `cartesian_delta` action for each key press
- the default step size was only `0.005 m`
- after placement, backing away manually could create many tiny repeated
  leftward transport steps

Why this hurts training:

- it over-represents low-level motion compared with `gripper`, `named_zone`,
  `hold`, and `home`
- it makes the model learn long repetitive retreat patterns instead of sharper
  stage transitions

What changed in `vla_keyboard_teleop_node`:

- added `j` to toggle `fine` / `coarse` Cartesian step size
- added `b` to record a single retreat up/back move after placement
- kept `v` for placed-state snapshots before home
- `h` still records home without automatically appending an extra gripper-open action

Recommended placement-ending workflow now:

1. move to target zone with `1`, `2`, or `3` when appropriate
2. open gripper with `o`
3. wait briefly so the placed block is clearly visible
4. press `v` to capture a no-motion placed-state frame
5. press `b` once if you need a clean retreat frame
6. press `h` to go home

The important change from the earlier collection style is:

- old pattern: `place/open -> immediate h/home`
- new pattern: `place/open -> visible placed-state pause -> optional h/home`

Collection-code note:

- `h` no longer records an extra automatic `gripper open`
- `v` now records a no-motion `hold` snapshot
- recommended end-of-demo sequence is: `o` -> wait -> optional `v` -> `h`
- this is intended to make the placed-state segment explicit without adding extra home/open confusion

Collect more examples of these event types:

- `gripper_close`
- `gripper_open`
- `home`
- obvious pre-grasp frames
- obvious post-grasp transport frames
- obvious placement-complete frames

### Practical data-collection priority

The best next recordings are:

1. short successful demonstrations with clear grasp and release events
2. demonstrations where the same instruction appears with visibly different initial block positions
3. more examples of paraphrased instructions tied to real action changes
4. a balanced set across:
   - `red`, `green`, `blue`
   - `left`, `center`, `right`

### Immediate next mini-batch

Before collecting a large new dataset, collect only `5` targeted demos for:

- `pick the red block and place it in the left zone`

Use this as a quality test batch. The goal is not just five repeats; the goal is
five clear examples that fix the `go_home` collapse.

Recommended variation:

- Demo 1: normal red-left
- Demo 2: red block slightly more forward
- Demo 3: red block slightly more backward
- Demo 4: red block slightly left or right
- Demo 5: arm starts from a slightly different safe pose, if possible

Each of the `5` demos should include:

- clear approach
- clear alignment
- clear gripper close
- clear lift
- clear transport to left zone
- clear drop/open in the left zone
- `1-3` second placed-state pause before home
- optional `v` hold snapshot during that pause
- optional home only after the pause

After those `5` demos, stop and evaluate data quality before collecting more.

### Use the camera viewer while collecting

Use the camera viewer as an operator aid, similar to the hand-gesture/digital
twin workflow. It should help decide when the camera view is clear enough to
press the next teleop key.

Start the viewer in a separate terminal:

```bash
cd ~/Documents/ros2_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
python3 src/llm_arm_bridge/scripts/camera_viewer.py
```

Or use `rqt_image_view` and select:

```text
/depth_cam/rgb/image_raw
```

During collection:

- only press the next action key when the block and gripper are clearly visible
- wait until the red block is clearly visible before starting approach
- wait until the gripper is visually aligned before close
- wait until the block is visible during transport before zone movement
- after drop/open, wait until the block is clearly placed in the left zone
- press `h` only after that placed-state pause

Do not let the viewer or detector automatically choose robot actions yet. For
this round, the human operator stays in control; the viewer is only for timing
and data quality.

### Best collection strategy

For each instruction, collect:

- `3-5` short successful demos with different starting block positions
- `2-3` demos with slightly different camera composition
- `1-2` paraphrased-instruction demos for the same task

This gives variation in:

- image state
- object position
- language form

### How to make the new data better

Do:

- keep demos short and purposeful
- make grasp / open / close / home moments visually obvious
- vary starting positions of the same colored block
- vary where the arm begins before action
- keep the same camera pipeline and robot setup stable

Avoid:

- very long trajectories full of tiny repeated corrections
- ambiguous instructions
- failed or noisy episodes unless you explicitly want failure data later
- recording many nearly identical runs back to back

### What to do after collecting new data

After the new data is recorded:

1. validate the dataset again
2. regenerate manifests
3. regenerate train/val/test splits
4. regenerate the portable export
5. regenerate the informative filtered export
6. retrain the baseline
7. compare qualitative predictions against held-out ground truth

Only if the baseline starts showing clearly meaningful visual-conditioned behavior should the project move on to:

- shadow-mode robot testing
- actual OpenVLA or other real VLA fine-tuning

## 13C. Current Decision

Current recommendation:

- baseline pipeline: **working**
- dataset/export workflow: **working**
- current baseline quality: **insufficient**
- immediate next action: **targeted data collection and another retrain**
- fine-tune a real VLA model now: **not yet**

## 13D. Practical Collection Target

A good next round is:

- `9` core instruction combinations
- about `4` successful demos each
- plus `6-10` paraphrase demos

That puts the next targeted round at about:

- `36-45` core successful demos
- `6-10` paraphrase demos
- total about `42-55` new targeted episodes

## 13E. Success Criteria For The Next Round

After the next data-collection and retraining cycle, the model should show:

- more separation between different images under the same instruction
- stronger `gripper` / `home` predictions on the correct steps
- less collapse to near-zero motion
- better qualitative agreement between prediction and held-out ground truth

If those improvements appear, the project can move much more safely toward:

- shadow-mode testing
- larger-model VLA fine-tuning

## 13F. Working From Another Device

This collection plan is intentionally written so you can continue the work from a different device without losing context.

If you are collecting from another machine:

1. pull the latest `main`
2. read this README first
3. use:
   - `TARGETED_DATA_COLLECTION_SHEET.md`
   - `targeted_data_collection_log.csv`
4. record targeted episodes using the guidance above
5. copy or sync the collected dataset back into the standard dataset location
6. run validation, manifest generation, export generation, and retraining in the same order documented here

These helper files are stored in:

- `experiments/vla_finetune/TARGETED_DATA_COLLECTION_SHEET.md`
- `experiments/vla_finetune/targeted_data_collection_log.csv`

## 13G. Current Progress Snapshot

As of `2026-06-16`, the targeted data-collection round has expanded substantially with a new June 16 collection block plus paraphrase coverage.

Current raw-dataset branch status:

- `101` total episodes
- `97` successful episodes
- `4` failed episodes
- `0` invalid episodes

Current June 16 local collection-round status:

- `49` total episodes
- `48` successful episodes
- `1` failed episode
- `0` invalid episodes
- `46` training-ready episodes
- `43` balanced training-ready episodes

Current successful instruction coverage includes:

- red-left: `19`
- red-center: `6`
- red-right: `6`
- green-left: `8`
- green-center: `8`
- green-right: `6`
- blue-left: `6`
- blue-center: `6`
- blue-right: `8`

Current successful paraphrase coverage includes:

- `move the green block to the left zone`: `4`
- `take the blue block to the center`: `6`
- `put the red block in the right area`: `6`
- `bring the blue block to the left zone`: `3`
- `place the green block in the center zone`: `3`

Important cleanup already completed:

- fixed one malformed green-center instruction in:
  - `episode_20260610_134224`
- normalized two blue-center episodes to the exact core instruction:
  - `episode_20260610_141927`
  - `episode_20260610_142038`

The dataset is in much better shape now. The main remaining cleanup issue is no
longer broad coverage, but consistency of terminal behavior and instruction
quality. In particular:

- the June 16 local round produced `43` clean single-retreat demos
- `1` repeated-retreat demo still exists
- `5` no-retreat demos still exist from older or transitional collection style
- malformed instruction strings still exist in two successful demos and should stay excluded from training-ready exports

## 13GA. Clean Single-Retreat Red-Left Split

The newer red-left collection round was manually separated into two small
manifests so we can prefer the cleaner one-`b` pattern during analysis and the
next training export refresh.

Clean single-retreat subset:

- `experiments/vla_finetune/manifests/red_left_clean_single_retreat_episodes.csv`

Current episodes in that preferred subset:

- `episode_20260616_150624`
- `episode_20260616_150712`
- `episode_20260616_150802`

Why these are preferred:

- they end with `hold -> retreat -> home`
- they contain exactly one labeled `retreat`
- they avoid the older unlabeled cleanup tail after placement

Legacy or noisy comparison subset:

- `experiments/vla_finetune/manifests/red_left_legacy_or_noisy_episodes.csv`

That file contains:

- older demos with post-`hold` Cartesian cleanup
- one malformed-instruction demo
- one repeated-retreat demo
- one `hold -> home` demo that is usable but not the target end pattern

Recommended collection pattern from now on:

1. place in target zone
2. press `o`
3. wait `1-2` seconds
4. press `v`
5. press `b` exactly once
6. press `h`

## 13H. Exact Next Steps Before Training

After any new collection round, run these in order:

### Rebuild splits

```bash
cd /home/jetson/Documents/ros2_ws
python3 tools/vla_dataset_tools.py split-manifest \
  --manifest experiments/vla_finetune/manifests/training_ready_balanced_episodes.csv \
  --out-dir experiments/vla_finetune/splits/balanced
```

```bash
cd /home/jetson/Documents/ros2_ws
python3 tools/vla_dataset_tools.py split-manifest \
  --manifest experiments/vla_finetune/manifests/training_ready_episodes.csv \
  --out-dir experiments/vla_finetune/splits/full
```

### Rebuild the portable export

```bash
cd /home/jetson/Documents/ros2_ws
python3 tools/vla_dataset_tools.py export-vla \
  --split-dir experiments/vla_finetune/splits/balanced \
  --out-dir experiments/vla_finetune/training_exports/balanced_v1_portable \
  --copy-media
```

### Then start training

```bash
cd /home/jetson/Documents/ros2_ws
python3 experiments/vla_finetune/train_vla_baseline.py \
  --data-dir /home/$USER/Documents/ros2_ws/experiments/vla_finetune/training_exports/balanced_v1_portable \
  --output-dir /home/$USER/Documents/ros2_ws/experiments/vla_finetune/runs/vla_baseline_v2_targeted \
  --epochs 12 \
  --batch-size 32 \
  --image-size 96 \
  --device cuda
```

If CUDA is not available:

```bash
cd /home/jetson/Documents/ros2_ws
python3 experiments/vla_finetune/train_vla_baseline.py \
  --data-dir /home/$USER/Documents/ros2_ws/experiments/vla_finetune/training_exports/balanced_v1_portable \
  --output-dir /home/$USER/Documents/ros2_ws/experiments/vla_finetune/runs/vla_baseline_v2_targeted_cpu \
  --epochs 12 \
  --batch-size 16 \
  --image-size 96 \
  --device cpu
```

## 13I. Open X External Pretraining Status

We also tested a small external-data pretraining path before final JetArm
fine-tuning.

External sources used so far:

- `utokyo_xarm_pick_and_place`: 40 episodes
- `bridge`: 40 filtered tabletop pick/place-like episodes
- combined export: `training_exports/openx_external_80_portable`

The combined external run was:

- `runs/openx_external_80_cpu`

Then we tried two ways to initialize JetArm training:

- full checkpoint transfer into JetArm informative training
- vision-only transfer into JetArm informative training

The full checkpoint transfer was not ideal because the Open X action head does
not understand JetArm-specific `named_zone` and `home` semantics.

Current best candidate:

- `runs/openx_vision_to_jetarm_informative_cpu`
- initialized from `runs/openx_external_80_cpu/best_model.pt`
- loaded only the `vision.*` weights
- trained on `training_exports/balanced_v2_informative_portable`

Final test metrics for the current best candidate:

- test loss: `0.7236`
- test regression MAE: `0.0712`
- test discrete accuracy: `0.8426`

Compared with the JetArm-only informative run, vision-only Open X transfer:

- improved test loss
- improved discrete accuracy
- slightly worsened regression MAE
- gave better qualitative recovery of `named_zone` and `home` events

Held-out qualitative report:

- JSON: `runs/openx_vision_to_jetarm_informative_cpu/qualitative_test.json`
- CSV: `runs/openx_vision_to_jetarm_informative_cpu/qualitative_test.csv`

The 20-example qualitative check showed:

- mean normalized continuous absolute error: `0.0601`
- top discrete/event agreement: `0.65`
- `named_zone` and `home` examples often work
- some cartesian movement frames still falsely trigger `gripper_close`
- some `gripper_open` frames are confused with zone/home events

Conclusion:

- the vision-only Open X initialized model is the best current baseline
- it is still not ready for direct robot actuation
- the next safe step is shadow-mode evaluation on live robot images
- if collecting more data, target ambiguous `gripper_open`, cartesian transport,
  placement-complete, and home transition frames

Follow-up lower-learning-rate test:

- run: `runs/openx_vision_to_jetarm_informative_lr3e4_cpu`
- learning rate: `0.0003`
- epochs: `16`
- test loss: `0.9130`
- test regression MAE: `0.0756`
- test discrete accuracy: `0.7870`
- 20-example qualitative top discrete/event agreement: `0.50`

This lower-learning-rate run is not the current best model. It made some
continuous predictions calmer, but it weakened event prediction, which is more
important for safe pick/place behavior.

### Re-run qualitative evaluation

```bash
cd /home/jetson/Documents/ros2_ws
python3 experiments/vla_finetune/evaluate_vla_qualitative.py \
  --checkpoint experiments/vla_finetune/runs/openx_vision_to_jetarm_informative_cpu/best_model.pt \
  --data-dir experiments/vla_finetune/training_exports/balanced_v2_informative_portable \
  --split test \
  --num-examples 20 \
  --output experiments/vla_finetune/runs/openx_vision_to_jetarm_informative_cpu/qualitative_test.json \
  --device cpu
```

### Run live shadow-mode evaluation on the JetArm device

Use this on the robot/Jetson device, not on a plain training laptop. The
training laptop can train/evaluate files, but live shadow mode needs ROS2,
`rclpy`, `cv_bridge`, and the live camera topic.

Safety rule:

- this script only subscribes to camera images
- it only prints/logs model predictions
- it does not publish arm, gripper, or servo commands
- do not use the predictions for actuation yet

First terminal, start the camera if it is not already running:

```bash
cd ~/Documents/ros2_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch peripherals depth_camera.launch.py
```

Second terminal, confirm the RGB image topic exists:

```bash
cd ~/Documents/ros2_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 topic list | grep depth_cam
ros2 topic hz /depth_cam/rgb/image_raw
```

Then run shadow mode with the current best checkpoint:

```bash
cd ~/Documents/ros2_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
python3 experiments/vla_finetune/shadow_live_vla.py \
  --checkpoint experiments/vla_finetune/runs/openx_vision_to_jetarm_informative_cpu/best_model.pt \
  --instruction "pick the red block and place it in the left zone" \
  --image-topic /depth_cam/rgb/image_raw \
  --interval 1.0 \
  --max-predictions 20 \
  --device cpu \
  --output-csv experiments/vla_finetune/runs/live_shadow/red_left_shadow.csv
```

Repeat with several instructions:

```bash
python3 experiments/vla_finetune/shadow_live_vla.py \
  --checkpoint experiments/vla_finetune/runs/openx_vision_to_jetarm_informative_cpu/best_model.pt \
  --instruction "pick the green block and place it in the center zone" \
  --image-topic /depth_cam/rgb/image_raw \
  --interval 1.0 \
  --max-predictions 20 \
  --device cpu \
  --output-csv experiments/vla_finetune/runs/live_shadow/green_center_shadow.csv
```

What to inspect in the CSV:

- `top_event`
- `top_event_probability`
- `dx`, `dy`, `dz`, `dpitch`
- gripper probabilities
- zone probabilities

Pass condition for moving toward controlled robot tests:

- predictions are stable across repeated frames
- zone intent matches the instruction and scene
- gripper events do not fire constantly during approach/transport
- `go_home` appears mainly when the scene/state looks like a home transition
- deltas are not huge or randomly changing

If predictions look unsafe or confused, do not actuate. Save the CSV and collect
more targeted demos for the failure case.

### Debug live image/domain mismatch

The first live CSVs showed `go_home` overprediction, but early shadow CSVs did
not save the actual live frame image for each prediction. For domain debugging,
rerun shadow mode with `--save-frames` and a human label for the scene stage.

Collect live shadow examples where the correct next behavior should **not** be
home:

- `approach`: gripper is open, block is visible, robot should move toward block
- `align`: gripper is near block, robot should fine-align before grasp
- `transport`: block is held, robot should move toward target zone
- `place`: block is above target zone, robot should lower/place
- `place_complete`: block is placed, robot should open gripper or finish, not home yet

Example collection commands:

```bash
cd ~/Documents/ros2_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
python3 experiments/vla_finetune/shadow_live_vla.py \
  --checkpoint experiments/vla_finetune/runs/openx_vision_to_jetarm_informative_cpu/best_model.pt \
  --instruction "pick the red block and place it in the left zone" \
  --image-topic /depth_cam/rgb/image_raw \
  --expected-stage approach \
  --expected-action move_toward_red_block \
  --save-frames \
  --interval 0.5 \
  --max-predictions 20 \
  --device cpu \
  --output-csv experiments/vla_finetune/runs/live_shadow_debug/red_left_approach.csv
```

```bash
python3 experiments/vla_finetune/shadow_live_vla.py \
  --checkpoint experiments/vla_finetune/runs/openx_vision_to_jetarm_informative_cpu/best_model.pt \
  --instruction "pick the red block and place it in the left zone" \
  --image-topic /depth_cam/rgb/image_raw \
  --expected-stage transport \
  --expected-action move_held_block_toward_left_zone \
  --save-frames \
  --interval 0.5 \
  --max-predictions 20 \
  --device cpu \
  --output-csv experiments/vla_finetune/runs/live_shadow_debug/red_left_transport.csv
```

```bash
python3 experiments/vla_finetune/shadow_live_vla.py \
  --checkpoint experiments/vla_finetune/runs/openx_vision_to_jetarm_informative_cpu/best_model.pt \
  --instruction "pick the green block and place it in the center zone" \
  --image-topic /depth_cam/rgb/image_raw \
  --expected-stage place \
  --expected-action lower_or_place_in_center_zone \
  --save-frames \
  --interval 0.5 \
  --max-predictions 20 \
  --device cpu \
  --output-csv experiments/vla_finetune/runs/live_shadow_debug/green_center_place.csv
```

Then compare the saved live frames against training images:

```bash
python3 experiments/vla_finetune/analyze_live_domain_shift.py \
  --train-jsonl experiments/vla_finetune/training_exports/balanced_v1_informative_portable/train_steps.jsonl \
  --live-csv experiments/vla_finetune/runs/live_shadow_debug/red_left_approach.csv \
  --live-csv experiments/vla_finetune/runs/live_shadow_debug/red_left_transport.csv \
  --live-csv experiments/vla_finetune/runs/live_shadow_debug/green_center_place.csv \
  --output-json experiments/vla_finetune/runs/live_shadow_debug/domain_shift_report.json
```

What to look for in the domain report:

- live frames much darker/brighter than training frames
- different color balance, especially red/green/blue channel means
- lower edge score, which can mean blur or focus mismatch
- different camera crop/composition than training data
- nearest training examples that look unlike the live scene

If the report shows a clear image mismatch, fix camera setup or collect new demos
under the live camera conditions. If image stats look similar but `go_home`
still dominates, collect more targeted labeled demos for `approach`, `transport`,
`place`, and `place_complete`.

### Current live domain-shift result

We ran the analyzer on saved live-shadow frames against:

- `training_exports/balanced_v1_informative_portable/train_steps.jsonl`

Output:

- `runs/live_shadow/domain_shift_report.json`

Measured result:

- `300` training images sampled
- `10` live images analyzed
- analyzer warnings: `none`

Summary of train-vs-live image statistics:

- live images are slightly darker than training images
- live images are slightly less saturated in all three RGB channels
- contrast and edge profile are very close to training images
- nearest-image distance was about `0.0308` on average

Practical interpretation:

- there is some live visual shift, but it is mild
- this is **not** the main failure driver
- the stronger problem is still model behavior, especially `go_home` bias on live frames

### Current live shadow-mode result on the JetArm device

We ran short live shadow-mode checks with the current best checkpoint:

- `runs/openx_vision_to_jetarm_informative_cpu/best_model.pt`

The camera pipeline itself was healthy during this test:

- `/depth_cam/rgb/image_raw` was available
- observed RGB topic rate was about `27-28 Hz`

Two short shadow runs were recorded:

- `runs/live_shadow/red_left_shadow.csv`
- `runs/live_shadow/green_center_shadow.csv`

Observed behavior:

- `red-left`:
  - `5` predictions total
  - `1` prediction was `zone_left`
  - `4` predictions were `go_home`
- `green-center`:
  - `5` predictions total
  - all `5` predictions were `go_home`

Interpretation:

- the live ROS2 camera setup is working
- the shadow-mode inference pipeline is working
- the model is still biased toward `go_home` on live frames
- this is a model-behavior/generalization problem, not a camera or ROS setup problem

Practical conclusion:

- shadow mode is now operational and useful for diagnosis
- the current model is still **not safe for actuation**
- next improvements should target:
  - `go_home` overprediction
  - confusion between zone completion and terminal/home states
  - more varied live-like transport, placement-complete, and non-home terminal frames

Implementation note:

- `vla_dataset.py` was patched for Pillow compatibility on Jetson systems using older Pillow versions such as `9.0.1`
- the shadow-mode script now runs correctly on this device after that compatibility fix

### Current training-target imbalance relevant to the failure

We inspected:

- `training_exports/balanced_v1_informative_portable/train_steps.jsonl`

Key counts from the informative training split:

- total rows: `1531`
- `cartesian_delta`: `1445`
- `gripper`: `75`
- `home` + `home_fallback`: `9`
- `named_zone`: `2`

Decoded discrete target counts:

- `gripper_open`: `42`
- `gripper_close`: `33`
- `go_home`: `9`
- `zone_left`: `1`
- `zone_center`: `1`
- `zone_right`: `0`

Interpretation:

- the model sees very few explicit zone-labeled target steps
- `go_home` appears more often than all zone targets combined
- this makes it plausible for the model to overpredict `go_home` once it becomes uncertain on live frames
- the next collection round should specifically create more explicit `named_zone` supervision and more clear non-home terminal states

## 14. Device Switch / Continue On Another Machine

This is the main continuation workflow.

### On the other device, pull latest code and data

```bash
cd ~/Documents/ros2_ws
git checkout main
git pull origin main
```

### Verify the portable export exists

```bash
ls ~/Documents/ros2_ws/experiments/vla_finetune/training_exports/balanced_v1_portable
```

### Verify images exist

```bash
ls ~/Documents/ros2_ws/experiments/vla_finetune/training_exports/balanced_v1_portable/images | head
```

### Continue training

```bash
cd ~/Documents/ros2_ws
python3 experiments/vla_finetune/train_vla_baseline.py \
  --data-dir /home/$USER/Documents/ros2_ws/experiments/vla_finetune/training_exports/balanced_v1_portable \
  --output-dir /home/$USER/Documents/ros2_ws/experiments/vla_finetune/runs/vla_baseline_v1_remote \
  --epochs 12 \
  --batch-size 32 \
  --image-size 96 \
  --device cuda
```

## 15. Recommended Practical Order

If you are continuing work, use this order:

1. pull latest `main`
2. confirm `balanced_v1_portable` exists
3. confirm `images/...` exists
4. run baseline training
5. inspect plots and metrics
6. run inference on test examples
7. decide whether to:
   - improve the dataset
   - tune the baseline
   - move toward OpenVLA fine-tuning

## 16. Final Purpose Of This Workflow

This folder is the bridge from:

- raw JetArm demonstrations

to:

- a reproducible VLA baseline
- remote-device training
- future OpenVLA or larger VLA fine-tuning

The key idea is to keep the work reproducible:
- manifests define the episodes
- splits define evaluation
- portable export makes training machine-independent
- README documents how to continue without losing context
