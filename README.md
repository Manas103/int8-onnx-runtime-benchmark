# quantbench

A small harness I wrote to answer a question I kept hand-waving about: when you
quantize a CV model to INT8 and run it through different runtimes, **what do you
actually pay in accuracy and what do you actually win in latency** — and where
does Intel's OpenVINO Execution Provider quietly fall back to CPU instead of
running the graph the way you assumed?

It takes a torchvision model, exports it to ONNX, runs INT8 post-training
quantization against a calibration set, and then benchmarks the FP32 and INT8
graphs across three runtimes:

- **ONNX Runtime, CPU EP** — the baseline everyone has.
- **ONNX Runtime, OpenVINO Execution Provider** — ORT hands eligible subgraphs
  to OpenVINO and runs the rest on CPU.
- **Native OpenVINO** — the OpenVINO runtime directly, ORT out of the loop.

For each (runtime, precision) it reports top-1/top-5 accuracy *and* a full
latency distribution (median, p95, p99, warmup excluded), plus a partition
analysis showing which ops the OpenVINO EP kept versus handed back to CPU.

## Why I built it

I'd read the "INT8 is ~4x smaller and faster" line a hundred times but never
actually measured the *trade*: how much top-1 you give back, whether the wins
hold at the tail (p99, not just the mean), and whether the runtime you picked is
even running the quantized kernels you think it is. The OpenVINO EP especially —
it advertises offload, but a pre-quantized QDQ graph doesn't always partition the
way the docs imply. I wanted one command that produces an honest table instead of
a vibe.

## What it measures (and what it doesn't)

The measurement discipline is the whole point, so it's worth being explicit:

- **Warmup is discarded.** The first few inferences pay for graph compilation and
  allocator warmup; those iterations run but their timings never enter the
  sample.
- **Percentiles, not just means.** A mean hides the tail. The OS scheduler will
  hand you the occasional slow iteration, and p95/p99 are where a "fast" runtime
  stops looking fast. Throughput is derived from the *median*, which I trust more
  than the mean when there's a tail.
- **Fixed seeds.** The calibration and eval sets are generated deterministically,
  so a run is reproducible end to end.
- **Per-channel weight quantization** is on by default. For depthwise-heavy nets
  like MobileNet, per-tensor weight quant throws away accuracy that per-channel
  keeps, so I default to the version that gives a fair fight.

The honest caveat: the default data is a **deterministic synthetic image set**,
not ImageNet. I made that choice so the whole pipeline runs unattended on any
x86 box with no dataset download and no network at run time. That means the
*absolute* top-1 numbers are not meaningful — but the *relative* FP32-vs-INT8
delta, the per-sample prediction agreement, and the latency numbers all are. The
data loader exposes the same interface you'd point at a folder of real JPEGs, so
swapping in ImageNet (or any labelled set) is a one-line change in
`quantbench/data.py`.

## Results on my machine

MobileNetV2, batch size 1, 60 timed iterations after 8 warmup, on an AMD x86 CPU
(both the OpenVINO EP and native OpenVINO ran on the CPU plugin):

| Provider | Precision | Median (ms) | p95 (ms) | p99 (ms) | Throughput (it/s) |
|---|---|---|---|---|---|
| ort-cpu | fp32 | 1.86 | 3.83 | 5.52 | 537 |
| ort-cpu | int8 | 0.99 | 1.19 | 1.35 | 1009 |
| ort-openvino-ep | fp32 | 1.68 | 1.84 | 1.96 | 595 |
| ort-openvino-ep | int8 | 0.79 | 0.96 | 1.10 | 1263 |
| openvino-native | fp32 | 1.09 | 1.82 | 2.96 | 920 |
| openvino-native | int8 | 1.16 | 2.41 | 2.50 | 863 |

A few things I didn't expect going in:

- **INT8 on the OpenVINO EP was the fastest combination** (0.79 ms median, ~2.1x
  over the ORT-CPU FP32 baseline), and its tail was the tightest — p99 barely
  above its median, where ORT-CPU FP32's p99 is ~3x its median.
- **Native OpenVINO didn't win at INT8 here.** On this CPU plugin its INT8 path
  was slower than its FP32 path and slower than the ORT+OpenVINO-EP INT8 path.
  That's a real, reproducible result on this box, not a typo — exactly the kind
  of thing you'd miss if you assumed "native must be fastest" and never measured.
- The INT8 graphs kept FP32-vs-INT8 **argmax agreement around 0.85–0.90** on the
  eval set, i.e. quantization rarely flipped a prediction.

Re-run it on your hardware; the numbers will differ and that's the point.

## The OpenVINO EP fallback finding

This is the part I'd actually talk about in an interview. When you hand the
OpenVINO EP a **pre-quantized QDQ INT8 graph**, the per-kernel profile in this
`onnxruntime-openvino` build attributes every node to the CPU EP — the EP fuses
whatever it claims into a single opaque node whose internal op timings aren't
emitted as separate kernel events, so the standard profiling path can't see the
individual offloaded ops. `quantbench/partition.py` reports exactly what the
profile shows rather than inventing offload that isn't visible: in my runs it
lists the QLinearConv / QLinearAdd / QuantizeLinear nodes as the CPU-side
remainder.

The takeaway isn't "the EP is broken" — it's that **"I'm using the OpenVINO EP"
does not by itself tell you what ran where**, and a benchmark that doesn't dump
the partition is hiding that from you. The harness makes the assumption checkable
instead of assumed. The quantized-op delta (`QuantizeLinear`/`DequantizeLinear`
counts the static quantizer injected) is reported alongside it so you can see
exactly how the graph was rewritten.

## How to run it

Install the harness plus the runtime stack. The one gotcha:
`onnxruntime-openvino` provides **both** the OpenVINO Execution Provider and the
bundled OpenVINO runtime — do **not** also install plain `onnxruntime` in the
same environment, they conflict.

```bash
pip install -e .
pip install torch torchvision onnx onnxruntime-openvino openvino
```

Then run the whole pipeline:

```bash
python -m quantbench.cli --model mobilenet_v2 --out artifacts --verbose
```

That exports the model, quantizes it, benchmarks every available runtime, and
writes to `artifacts/`:

- `results.md` / `results.csv` — the table above
- `accuracy_vs_latency.png`, `latency_percentiles.png` — the plots
- `summary.json` — everything, including FP32-vs-INT8 deltas, the quantized-op
  delta, and the partition analysis
- `calibration.npz` — the exact calibration set used (for reproducibility)

Runtimes that aren't available on the host (e.g. native OpenVINO on a box without
the runtime) are skipped with a logged note rather than failing the run, so the
same command works on a plain-CPU machine and on one with the full Intel stack.

```
--model         torchvision model: mobilenet_v2 (default) or resnet18
--calib-samples calibration set size (default 64)
--eval-samples  eval set size (default 64)
--warmup        discarded warmup iterations (default 10)
--iterations    timed iterations (default 100)
--seed          RNG seed (default 0)
```

## Layout

```
quantbench/
  models.py      torchvision model loading + ONNX export
  data.py        calibration / eval data + preprocessing
  quantize.py    INT8 static PTQ (QDQ, per-channel) + op histograms
  runtimes.py    ORT-CPU, ORT-OpenVINO-EP, native OpenVINO backends
  benchmark.py   warmup-excluded latency timing
  stats.py       percentile / latency-summary math
  accuracy.py    top-1/top-5 + FP32-vs-INT8 deltas
  partition.py   OpenVINO EP partition / fallback analysis
  report.py      tables, CSV, plots
  cli.py         end-to-end driver
tests/           unit tests for every module + integration tests on the real path
```

## Tests

```bash
pip install pytest coverage
coverage run -m pytest
coverage report
```

The unit tests cover the harness logic (stats, accuracy, partition, data,
report, benchmark) with no heavy dependencies. The integration tests run the
real export -> quantize -> infer path on a tiny config and include a numerical-
tolerance check that the ONNX FP32 graph matches eager torch, a check that INT8
predictions track FP32, and a smoke test per runtime.

> One Windows note: with `torch`, `onnxruntime-openvino`, and `openvino` all
> imported in the same process, the interpreter can emit a `0xc0000139`
> entry-point error during shutdown (a native DLL unload-order quirk) *after*
> the tests have already passed. It doesn't affect results — check pytest's own
> pass/fail summary, not the post-teardown exit code.

## What's not done

- No GPU/NPU benchmarking. The OpenVINO device is hard-wired to `CPU`; the GPU
  plugin is detected but guarded off because I can't validate it unattended on
  CI-style hardware.
- The eval data is synthetic by default (see above). Real-dataset accuracy is a
  data-loader swap away but I didn't want a download in the default path.
- Quantization is post-training static only. No QAT, no mixed-precision search.

## License

MIT — see [LICENSE](LICENSE).
