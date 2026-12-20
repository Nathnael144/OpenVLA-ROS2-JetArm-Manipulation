# VLA Next Steps

Use this as the short checklist after training finishes.

## 1. Check Training Outputs

Make sure the run folder contains:

- `best_model.pt`
- `history.json`
- `loss.png`
- `reg_mae.png`
- `discrete_acc.png`
- `run_config.json`
- `vocab.json`

## 2. Inspect Training Health

Open:

- `loss.png`
- `reg_mae.png`
- `discrete_acc.png`

What you want:

- train loss goes down
- val loss goes down or stabilizes
- `reg_mae` decreases
- `discrete_acc` increases

Red flags:

- train improves but val gets worse fast
- loss is flat from the start
- unstable spikes across epochs

## 3. Read Final Metrics

Open `history.json` and record:

- last validation `loss`
- last validation `reg_mae`
- last validation `discrete_acc`
- test `loss`
- test `reg_mae`
- test `discrete_acc`

## 4. Run Single-Sample Inference

Test a few examples with:

- seen instruction
- paraphrased instruction
- different colors and zones

Check:

- `raw_vector`
- `decoded_action`

Goal:

- predicted motion should roughly match the expected task

## 5. Compare Against Ground Truth

Pick a few rows from:

- `test_steps.jsonl`

For each one:

1. note the instruction
2. note the ground-truth `action_json`
3. run inference on the same image
4. compare prediction vs true action

## 6. Build A Small Evaluation Summary

At minimum save:

- train loss
- val loss
- test loss
- test regression MAE
- test discrete accuracy

Also collect:

- good predictions
- wrong predictions
- ambiguous predictions

## 7. Do Shadow-Mode Robot Testing

Do not execute full robot actions immediately.

First:

- run the model live on camera frames
- print predicted actions
- log decoded actions

Check whether outputs are sane before actuation.

## 8. Move To Controlled Real Tests

Only after shadow mode looks reasonable:

- use the same camera view
- use the same block layout style
- use the same instruction style as training
- test only `3-5` simple tasks first
- stop if actions look unsafe

## 9. Save Paper-Ready Notes

Keep:

- dataset version: `balanced_v1_portable`
- model type: `baseline CNN + text encoder`
- output action vector: `10-D`
- training command
- plots
- metrics
- qualitative observations

## 10. Best Immediate Order

Do this next:

1. inspect `loss.png`, `reg_mae.png`, `discrete_acc.png`
2. read `history.json`
3. run inference on `5-10` examples
4. compare predictions with ground truth
5. decide whether the model is good enough for shadow-mode robot testing
