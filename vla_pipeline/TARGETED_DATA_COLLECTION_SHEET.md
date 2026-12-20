# Targeted VLA Data Collection Sheet

This sheet is for the next JetArm VLA collection round.

## Goal

Collect demonstrations that improve:

- visual diversity for the same instruction
- `gripper_close` coverage
- `gripper_open` coverage
- `home` coverage
- clear pre-grasp / grasp / transport / place transitions

Avoid collecting long episodes that are mostly tiny repeated cartesian corrections.

## Core Instructions

Record a balanced set across:

- colors: `red`, `green`, `blue`
- zones: `left`, `center`, `right`

Core instruction grid:

1. `pick the red block and place it in the left zone`
2. `pick the red block and place it in the center zone`
3. `pick the red block and place it in the right zone`
4. `pick the green block and place it in the left zone`
5. `pick the green block and place it in the center zone`
6. `pick the green block and place it in the right zone`
7. `pick the blue block and place it in the left zone`
8. `pick the blue block and place it in the center zone`
9. `pick the blue block and place it in the right zone`

Paraphrase examples:

1. `move the green block to the left zone`
2. `take the blue block to the center`
3. `put the red block in the right area`

## Recommended Target

For each core instruction:

- `3-5` successful demonstrations
- vary block start position
- vary arm start pose slightly
- keep the camera pipeline the same

For paraphrases:

- `1-2` successful demonstrations per paraphrase

Good total next round:

- `36-45` core successful demos
- `6-10` paraphrase demos
- total: about `42-55` new episodes

## What A Good Episode Looks Like

Try to include these clearly:

1. target block visible before motion
2. clear approach toward the block
3. clear gripper close event
4. clear lift / transport state
5. clear placement state
6. clear gripper open event
7. optional clean home return

## What To Vary Deliberately

For the same instruction, vary:

- block x/y start position
- distance from the gripper at start
- slight arm starting pose changes
- surrounding clutter amount if safe
- camera composition naturally caused by scene setup

## What To Avoid

- very long episodes with many tiny repeated corrections
- unclear or partial successes
- episodes with missing camera info
- repeated near-identical setups back to back
- instruction text accidentally containing CLI noise

## Recording Checklist

Before recording:

1. recorder running
2. instruction CLI running
3. keyboard teleop running
4. target block and zone chosen
5. setup variation noted

After each episode:

1. mark `success` or `fail`
2. log the instruction
3. log block color
4. log target zone
5. log setup variation
6. note whether grasp/open/home were clearly visible

## After Collection

Run this order:

1. validate the dataset
2. regenerate manifests
3. regenerate balanced splits
4. regenerate `balanced_v1_portable`
5. regenerate `balanced_v1_informative_portable`
6. retrain the baseline
7. run held-out qualitative checks

## File To Fill In

Use:

- `experiments/vla_finetune/targeted_data_collection_log.csv`

Fill one row per episode during or right after collection.
