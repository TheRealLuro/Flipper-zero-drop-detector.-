# Model Card — FliPort Motion Classifier

A lightweight 1-D convolutional neural network that classifies short windows of
Flipper Zero IMU data into one of four motion states. Designed to be small
enough to run inside firmware-class memory budgets.

---

## Task

Multi-class time-series classification of 6-axis IMU data (3-axis accelerometer +
3-axis gyroscope) into **4 motion states**:

| Label | Index | Meaning |
| ----- | ----- | ------- |
| `idle`    | 0 | Device stationary |
| `walking` | 1 | Carried while walking |
| `fidget`  | 2 | Handling / fidgeting |
| `drop`    | 3 | Free-fall / impact event |

The product priority is **never missing a drop** (high drop recall), so drop is
the safety-critical class.

## Dataset

- **Source:** Real IMU recordings collected on a Flipper Zero (ICM42688P IMU,
  100 Hz, ±16 g accel / ±2000 dps gyro) using the **FliPort** data-collector FAP
  in [`flipper-zero/expo_app`](flipper-zero/expo_app). Each session is written as
  one labeled CSV (`order, ax, ay, az, gx, gy, gz`) to the SD card.
- **Stored at:** [`model/data/user_data/`](model/data/user_data) — one folder per class.
- **Class counts (raw files):** drop = 38, fidget = 24, walking = 14, idle = 6.
  The shipped model was trained and tested on part of these: 10 drop, 21 fidget,
  9 walking and 4 idle recordings. The other 28 drop recordings were never used.
- **Windowing:** 250-sample sliding window (2.5 s @ 100 Hz). Each window → 249
  feature vectors. The shipped model's data used stride 125 (≈50% overlap). The
  `TRAIN.bin`/`TEST.bin` now in `model/data` were rebuilt later from the same
  recordings with the workbench's auto stride, which cuts about 51 almost identical
  windows from each 300-sample drop clip.
- **Features (4 per timestep):** accel magnitude², gyro magnitude², and the
  first difference (delta) of each. Squared magnitudes are deliberate — they
  avoid `sqrt`, which is expensive on a Cortex-M4.
- **Split:** stratified, **file-level** (whole files go to train *or* test, never
  both), 80/20, seed 42. Per-feature mean/std normalization is fit on train only.
  With this split the test set has **no idle windows** and only two drop recordings.
- **Prep code:** [`model/scripts/data.py`](model/scripts/data.py) (and the
  equivalent C++ in the desktop workbench's *Build dataset* tab).

## Architecture

A 5-layer 1-D CNN (`build_model` in [`model/src/main.cpp`](model/src/main.cpp)):

```
Input (4 channels × 249 timesteps)
  → Conv1D(in=4, out=8, kernel=7, stride=2)  → ReLU
  → GlobalMaxPool1D  (8 values)
  → Dense(8 → 4)
  → Softmax
```

- **Parameters:** 268 (≈1 KB at FP32).
- Implemented from scratch in C++ on a custom tiny tensor library
  (`bean_tensor` / "BeanTensor lite") — **no PyTorch / TensorFlow / scikit-learn**
  at train or inference time. The same forward pass runs in the desktop app's
  Predict tab and, ported to C, on the Flipper
  ([`flipper-zero/drop-dect/model.c`](flipper-zero/drop-dect/model.c)).

## Training procedure

- **Optimizer:** plain per-sample SGD with a fused softmax + cross-entropy
  gradient (`dL/dz = p − target`).
- **Final model:** 100 epochs, learning rate 0.01, batch size 1, seed 42.
- **Weight init:** He-uniform (Conv1D), Xavier-uniform (Dense).
- **Output artifact:** [`model/data/model.json`](model/data/model.json) — weights,
  an `arch` block so Predict/Tune rebuild the exact same shape, and a
  `normalization` block with the mean/std the weights were trained with. The
  weights are only valid with those stats, so the detector, Predict and Tune read
  them from here and not from `TRAIN.bin`, which can be rebuilt independently.
- **Fine-tuning:** [`model/scripts/tuning.py`](model/scripts/tuning.py) mixes
  user-collected CSVs with the original train set and continues SGD, keeping the
  model's normalization stats. Every run is archived to `model/runs/<timestamp>/`.

## Evaluation results

### Test windows

Held-out file-level test set (598 windows). Run:
[`model/runs/2026-05-27_08-04-51`](model/runs/2026-05-27_08-04-51), which includes
the `TEST.bin` it was scored on.

| Metric | Result | Windows |
| ------ | ------ | ------- |
| **Overall test accuracy** | **89.6 %** | 536 / 598 |
| walking recall | 82.7 % | 167 / 202 |
| fidget recall | 93.1 % | 367 / 394 |
| drop recall | 100 % | 2 / 2 |
| idle recall | not measured | 0 / 0 |

Per-class F1 is 0.89 for walking and 0.94 for fidget, above the proposal target of
0.85. For drop it is 0.18: both drop windows were found, but 18 other windows (17
of them from one walking recording) were also called drops. Two drop windows are too few to
support a claim about drop recall, so see the next table.

### Drops, by recording

Every recording replayed through the firmware's `model.c` on a PC, on the
detector's own schedule (a prediction every 25 samples, 0.5 threshold). A recording
counts once if the siren would have sounded at any point.

| Recordings | Siren sounded |
| ---------- | ------------- |
| Drops never used in training or testing | **22 / 28** |
| Drops in the test set | 2 / 2 |
| Drops in the training set | 7 / 8 |
| Non-drops (idle, walking, fidget; 250+ samples) | 2 / 39 (false alarms) |

All 6 missed unseen drops peak below 2.4 g, meaning the clip has no hard impact, and
2 of them show no free-fall either. The 22 that were caught all peak above 6 g. Both
false alarms come from the 6 non-drop test recordings.

### Reproducing these numbers

`flipper-zero/drop-dect/test` builds `model.c` for a PC and fails if the shipped
weights stop matching the table above:

```
cmake -S flipper-zero/drop-dect/test -B build-host
cmake --build build-host --config Release
ctest --test-dir build-host -C Release --output-on-failure
```

The same program does the replay: `model_host_test --replay <model.json> <csv>...`.
The drop recordings used for training are `622721114`, `622730526`, `622738667`,
`622746463`, `622755882`, `622772827`, `622793248` and `622801971`; for testing,
`622661361` and `622811426`.

## Known limitations

- **Soft drops are missed.** The model was trained on 8 drop clips and seems to
  rely on the impact. A fall that is caught or lands on something soft may not
  trigger it.
- **`idle` has no test result.** Only 6 idle files exist and none contributes a test
  window. On its training windows idle scores 98 % (1372 / 1394), which says
  nothing about new recordings.
- **Small, single-operator dataset** → limited subject/device diversity; results
  may not generalize across users or hardware.
- **Drop captures are short, scripted clips** (300 samples), not naturalistic
  in-the-wild falls.
- **Accuracy has not been measured on the device.** The detector in
  [`flipper-zero/drop-dect`](flipper-zero/drop-dect) runs this model on the Flipper,
  but the numbers above come from recorded data on a PC.
- **Older builds of the detector used the wrong normalization.** They paired these
  weights with stats from a later `TRAIN.bin`, which drops accuracy on the 598 test
  windows to 39.3 %. Rebuild the app if yours predates the `normalization` block
  in `model.json`.

## Intended use

- **Intended:** offline / desktop experimentation with embedded-scale motion
  classification, and as the training backend for the Flipper-side detector in
  `flipper-zero/drop-dect`. Drop detection is the headline use case.
- **Not intended:** safety-, medical-, or fall-alert-critical deployments; use as
  a general human activity recognizer; any setting where a missed `idle`/`walking`
  distinction matters. Treat outputs as best-effort signals, not guarantees.
