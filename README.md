# SSCM — Stratum-Set Conformal Measurement

Code and data for *Beyond Predicted Groups: Distribution-Free Measurement
Guarantees for Chart Understanding*.

Everything here is produced by the scripts in `code/`. The four stages —
benchmark generation, measurement, detection, conformal calibration — are
separate programs that talk to each other through JSON Lines files, so any one
of them can be replaced without touching the others. If you want to test your
own reader, write a `readings/` file in the format below and skip stages 1–2.
If you want to test your own detector, write a `detectors/` file and skip
stage 3.

Only stages 1–3 need a GPU. The conformal stage is CPU-only and a full
200-split evaluation of one configuration runs in a few minutes single-threaded.

## Layout

```
bench/       item lists with ground truth
readings/    raw per-item model output, one file per model per dataset
detectors/   raw per-item detector scores
code/        the four stages plus the analysis scripts
results/     the text output each table in the paper was read from
```

## File formats

`bench/*.jsonl` — one record per figure. `value` is the ground truth, `axis_lo`
and `axis_hi` the axis limits the figure was drawn with, and the remaining
fields are the factorial cell it belongs to:

```json
{"id": "f050_005", "family": "bar", "scale": "log", "gridlines": "on",
 "origin": "zero", "unit_prefixed": true, "n_marks": 5, "index": 4,
 "value": 6.031149007686233, "unit": "mg",
 "y_min": 1.6233, "y_max": 33.1224,
 "axis_lo": 1.0767, "axis_hi": 41.1375,
 "image": "...", "cell": 50}
```

`readings/*.jsonl` — one record per figure, carrying the model's output before
any transformation. `y_hat` is the greedy point reading; `raw_sample` and
`raw_prompt` are the parsed decodes the two stochastic scores are computed
from; `stated_lo`/`stated_hi` are the model's own stated range. The three
scores are precomputed for convenience, but `raw_*` is the primary record, so a
reader can define a different score without re-running the model. Nothing is
imputed: a decode that does not parse is simply absent from `raw_*`.

```json
{"id": "f050_005", "scale": "log", "gridlines": "on", "origin": "zero",
 "n_marks": 5, "unit_prefixed": true,
 "y_hat": 5.0, "value": 6.031149, "err": 0.062174,
 "u_sample": 0.197122, "u_prompt": 0.081279, "u_stated": 0.047697,
 "axis_lo": 1.0767, "axis_hi": 41.1375, "y_min": 1.6233, "y_max": 33.1224,
 "raw_sample": [1.5, 8.0, 5.0, 8.0, 6.0, 8.0],
 "raw_prompt": [5.0, 7.0, 7.0, 10.0],
 "stated_lo": 1.5, "stated_hi": 8.0}
```

`detectors/*.jsonl` — one record per item, holding the detector's probability
for the positive class and the true label it is to be scored against. The
generated benchmark carries two detectors in one file, one per grouping:

```json
{"id": "f050_005", "scale": "log", "n_marks": 5,
 "p_log": 0.99982, "p_many": 0.03733}
```

and the real-chart and counting detectors carry one:

```json
{"id": "ca86b52fe236f40ef9b5fdac70dd6a6c", "prov": "human", "p_pos": 0.90037}
```

The conformal stage reads only the probability. It never sees the detector's
own argmax except through that number, which is what lets the same detector
file be used by the plug-in estimator and by SSCM without either one being
given an advantage.

## Reproducing the tables

Generate the four-family benchmark (1280 figures, seed fixed):

```
python3 code/metro_gen3.py --out_dir DATA --per_cell 10 --seed 7
```

Measure, then detect (needs a GPU and the model weights):

```
python3 code/metro_eval.py     --bench DATA/metro_pilot.jsonl --model MODEL --out readings/x.jsonl
python3 code/stratum_detect.py --bench DATA/metro_pilot.jsonl --model MODEL --out detectors/x.jsonl
```

The conformal stage, which is where every number in the paper comes from:

```
# Table 6 (four chart families), Table 7 (four models)
python3 code/sscm3.py --meas readings/qwen25vl7b_families.jsonl \
                      --det  detectors/detect_qwen25vl7b.jsonl \
                      --group scale --heuristic u_stated \
                      --alpha 0.1 --deltas 0.05 --asym log:0.6 --splits 200

# Table 8 (real charts: ChartQA, and object counting: COCO).
# sscm7 is the single-geometry variant: these domains have no axis transform,
# so the hull and the max-of-quantiles construction coincide and only the set
# calibration differs. --pos/--neg name the two groups.
python3 code/sscm7.py --meas readings/qwen25vl7b_chartqa.jsonl \
                      --det  detectors/detect_chartqa_text.jsonl \
                      --pos human --neg machine \
                      --heuristic u_stated --alpha 0.1 --deltas 0.02,0.05,0.1

# Table 5 (set-construction ablation): same as above with
#   --setcal global | --setcal topk --topk 1 | --setcal thresh --tau 0.1
# Table 4 (CQR base family): code/sscm5.py, same arguments.
# Table 9 (distribution shift): code/sscm4.py.
# Table 3 (432-configuration grid): code/parse_v2.py over the sweep output.
```

`results/` holds the text output of each of these runs, so a reader can check
the tables against the raw output without running anything.

Both commands above were last run from this directory on a CPU-only laptop,
with no arguments beyond those shown, and reproduced the paper's numbers
exactly: the pooled row of Table 6 (plug-in 0.828, SSCM 0.894, union 0.905,
oracle 0.903; widths 32.83 and 33.84) and the right-hand column of Table 8
(plug-in 0.895/0.79, SSCM 0.901/1.01, union 0.902/3.98). The conformal stage
needs only the Python standard library.

## What is fixed and what is not

The split seed is 0 and the benchmark seed is 7; both are in the scripts rather
than passed in, so a rerun reproduces the same figures and the same 200 splits.
Model decoding is greedy for the point reading and temperature 1.0 for the
stochastic score, in `bfloat16`. Model weights are not redistributed here: the
four readers are Qwen2.5-VL-7B-Instruct, Qwen2.5-VL-3B-Instruct,
LLaVA-OneVision-7B and SmolVLM2-2.2B-Instruct, all public.

Two caveats worth reading before you trust a rerun. Decoding is not bit-exact
across GPU models and library versions, so the per-item readings will move
slightly; the conformal stage, given the `readings/` files shipped here, is
deterministic and will reproduce the paper's tables exactly. And the ChartQA
and COCO images are not redistributed here — `readings/` contains the model
output for them, which is what the conformal stage needs, but regenerating
those readings requires the original datasets.

## The method itself

If you only want the guarantee, you do not need any of this. The construction
is about sixty lines: calibrate one threshold per *true* group on a held-out
detector split, admit every group whose score clears its own threshold, always
include the detector's argmax, build the interval each admitted group would
have built, and return the hull in value space. `code/sscm3.py` is the
reference implementation; the rest of the file is the baselines and the
bookkeeping.
