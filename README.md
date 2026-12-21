# SSL_Video_MemDPC

<!-- registry:begin (Physical AI Model Taxonomy & Registry v1.3, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `representation.feature_embedding` |
| Learning paradigm (method) | self_supervised |
| weights_origin | workshop (trained here) |
| evidence_level | smoke |
| S verdict | **pass**, seed repeats 3/4 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 3).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | KITTI-MOTS 8-frame clips 64 x 192 (pre-training unlabelled); OXTS speed / yaw-rate clip probe |
| Verdict | **pass** - converged, probe below random-init error |
| Metric | clip-probe test MSE (speed, yaw rate; std units) = **0.6426** (reference: chance / trivial baseline = 0.9929) |
| Training loss, first 10 % → last 10 % | 3.09901 → 0.94059 |
| Compute | 0.01 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 3/4 pass |

![training loss](results/curve.png)

## Notes

MemDPC (Han et al. 2020): per-frame CNN, 4 blocks of 2 frames, ConvGRU over blocks 1-3, future block prediction as a softmax-addressed memory (64 slots), dense InfoNCE (tau 0.1) against the actual block 4 features; pre-training 4000 steps x 32 clips; probe 1333 train / 640 test clips; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/ssl_video.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/ssl_video.py --model memdpc
python - <<'EOF'
import json; print(json.load(open("runs/ssl_memdpc/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
