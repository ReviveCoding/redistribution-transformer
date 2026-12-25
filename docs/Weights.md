# Frozen RDT inference

The distribution contains 72 fitted models, each with three anchor seeds. The files hold coefficients, numerical tree splits and leaves, mixtures and policy parameters. Twelve models also include the cumulative rule. The [manifest](weights.sha256) lists each filename and its SHA-256.

Download `rdt-models.zip` from [Releases](https://github.com/ReviveCoding/redistribution-transformer/releases) to the repository root. Use Linux with Python 3.12 and g++.

```bash
echo "5eb5798f1383969ad8a03bf3524a9134aadca1e3bd6b953aee6370e3cf2ecbaf  rdt-models.zip" | sha256sum -c -
python -m zipfile -e rdt-models.zip .
python -m pip install -r requirements.txt
python -m src.infer
python -m src.infer --model age_2601
```

The first run checks every model on five synthetic rows and verifies probability and winner constraints. The second prints the feature width for one model. To score your own encoded rows, run the following command with a new output path.

```bash
python -m src.infer --model age_2601 --input rows.npz --output predictions.npz
```

Supply numeric arrays in the original feature order. For N rows, `x` is N by model width, `z` is N by 4 logits, and `q` and `t` are N by 4 probability matrices. The `anchor` array has shape (3, N, 4) in seed order 201, 202, 203. Each of the five output arrays follows that same shape. The cumulative rule also needs earlier forecasts and uses the [archive interface](Archive.md). The file format alone does not establish feature compatibility.

## Reproduce the benchmark

With the original encoded inputs and labels in the [archive layout](Archive.md#archive-layout), run `bash verify.sh --frozen`. This compares 1,656 mean negative log-likelihoods against [the per-seed table](../results/expected.csv) at an absolute tolerance of 1e-8. The replay covered 180 values in each stage H through O and 216 in P. The maximum absolute difference was 8.89e-16 or less. The distribution omits observation arrays, labels, identifiers, upstream models and preprocessing data.
