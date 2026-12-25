# RDT | Probability redistribution under margin constraints

[한국어 안내](README_KO.md) · [Research reports](docs/) · [Aggregate results](results/)

How much can a four-class classifier improve its probabilities while keeping its original decision? RDT (Redistribution Transformer) studies this question by varying what a correction may change. This release covers the probability correction stage. It takes reference distributions and expert predictions as inputs. A full Transformer training pipeline is outside its scope.

## Run the synthetic experiment

Use Linux, Python 3.12 and Bash. Install a C++17 compiler for the optional native comparison. The tested versions were Python 3.12.16 and GCC 14.2.

```bash
git clone https://github.com/ReviveCoding/redistribution-transformer.git
cd redistribution-transformer
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash verify.sh --demo
```

The example generates 300 training rows, 300 validation rows and 65 held-out rows. It fits the experts and selects policies without using the held-out labels. It reports mean negative log-likelihood (NLL) and changes to the winning class for three reference predictions per row.

With `g++`, the same command compares Python and C++ on 438 validation candidates and all six outputs. It also checks that requesting an output separately gives the same result as requesting all outputs together. Use `bash verify.sh --python --demo` to skip native compilation. Both paths check 4,096 projection cases and tied maxima.

## What each variant protects

Let $p$ be the reference prediction, $q$ the corrected prediction and $j$ the first class with maximum reference probability. Define the margin against competitor $i$ as $m_i(p) = \log(p_j / p_i)$. The strict variants enforce

$$
m_i(p) \leq m_i(q) \leq m_i(p) + \log 4.
$$

The cumulative variant also protects the largest prior margin for each competitor. Keeping the winner alone allows a correction to reduce its margin. The free variant may change the decision.

| Study | Output | Correction | Stage P mean NLL |
|---|---|---|---:|
| [v0.1a](docs/RDT_v0.1a_KO.md) | `a` | Minimax target with two transport steps | 1.167283 |
| [v0.1b](docs/RDT_v0.1b_KO.md) | `b_winner` | Preserve the winning class | 1.146985 |
| v0.1b | `b_free` | Use the unconstrained expert mixture | 1.141763 |
| v0.1b | `b_strict` | Preserve every reference margin | 1.164600 |
| [v0.1c](docs/RDT_v0.1c_KO.md) | `c` | Redistribute mass in two steps under margin constraints | 1.164349 |
| v0.1c | `c_cumulative` | Protect the historical margin envelope | 1.164377 |

## Reading the evidence

The table reports [archived results](results/expected.csv) on four equally weighted tasks, 12,288 evaluation rows and nine seed combinations per task. Lower NLL is better. The variants have different constraints. These numbers come from the original study and the synthetic example produces separate results.

On stage P, v0.1c reduced mean NLL by 0.000251 relative to strict v0.1b. The [paired comparisons](results/c_P.csv) show a lower NLL for direct KL correction under the same margins (1.164216) and for the more flexible Ball baseline (1.145349). These results do not establish an independent NLL advantage for redistribution.

The [CPU measurements](docs/Runtime_KO.md) cover a prepared model call on one row with three seeds. Median time fell from 92.323 to 20.386 microseconds across nine runs against the preceding implementation. This measurement excludes input preparation and training.

## Repository guide

| Path | Contents |
|---|---|
| [src/demo.py](src/demo.py) | End-to-end synthetic example and parity checks |
| [src](src/) | Variant implementations, policy selection, inference and evaluation |
| [common](common/) | Shared probability operations, experts, model packing and validation |
| [native](native/) | C++17 inference and candidate scoring |
| [docs](docs/) | Korean research reports and performance audits |
| [results](results/) | Aggregate metrics, seed-level scores, checksums and timing records |

The public release excludes individual records, identifiers, labels, derived input arrays and fitted model packs. The archived study commands described in the reports require those separate inputs. Use `sha256sum --quiet -c SHA256SUMS` in a clean checkout to verify the public files.
