# RDT v0.1a · v0.1b · v0.1c

[English](README.md) · [합성 데이터 예제](src/demo.py) · [집계 결과](results/)

이 공개판에서는 네 클래스 확률을 보정할 때 기존 1순위와 경쟁자별 마진을 보호하는 방법을 비교한다. 개별 관측값, 식별자, 정답, 파생 입력 배열과 학습된 모델은 제외했다.

## 공개판 실행

Linux에서 Python 3.12 환경을 사용한다. g++가 있으면 C++17 구현도 함께 검증한다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash verify.sh --demo
```

합성 데이터 300행으로 학습하고 300행으로 정책을 선택한 뒤 별도 65행에서 여섯 출력을 검사한다. Python만 사용하려면 `bash verify.sh --python --demo`를 실행한다. 아래 표는 원 연구의 집계 결과다. 합성 예제의 수치는 별도로 출력한다.

## 원 연구 결과

세 버전이 공유하는 확률 계산과 검증 코드를 `common/`에 모았다. `src/`에는 버전별 동작과 실행 도구가 있다. 여덟 가지 실행 최적화와 검증 결과는 [최신 실행 성능 분석](docs/Runtime_KO.md)에 정리했다. [직전 코드 검증](docs/Code_Audit_KO.md)과 [공통화 기록](docs/Efficiency_KO.md)은 당시에 사용한 명령과 측정값을 보존한다.

| 버전 | 이전 표기 | 유지한 기능 | P 평균 NLL |
|---|---|---|---:|
| RDT v0.1a | v26 | 보호형 확률 수송 | 1.167283 |
| RDT v0.1b | v27 | 승자 고정형 b_winner | 1.146985 |
| RDT v0.1b | v27 | 자유형 b_free | 1.141763 |
| RDT v0.1b | v27 | 마진 보존형 b_strict | 1.164600 |
| RDT v0.1c | v28 | 두 단계 재분배 c | 1.164349 |
| RDT v0.1c | v28 | 누적 마진형 c_cumulative | 1.164377 |

승자 고정형은 기존 1순위를 유지하고 자유형은 1순위 변경을 허용한다. 마진 보존형과 c의 기준은 저장된 anchor다. 누적형은 이전 여섯 단계의 경쟁자별 최대 마진을 모두 보호한 추가 검증이며 P에서만 평가했다. 표의 수치는 같은 12,288행과 9개 시드 조합에서 얻은 과제 균등 평균이다. 각 조건의 허용 행동이 다르다.

P에서 v0.1c의 평균 NLL은 마진 보존형 v0.1b보다 0.000251 낮았다. [동일 마진 직접 KL 보정과 일반 Ball](results/c_P.csv)은 각각 1.164216과 1.145349를 기록했다. 이 실험에서 재분배 자체의 우위는 확인되지 않았다.

## 전체 연구 자료 보유자용 실행 절차

아래부터는 별도의 연구 자료가 있는 환경에서만 쓸 수 있는 명령과 파일 구조를 설명한다. 공개판에서는 위의 합성 예제를 사용한다.

전체 연구 자료의 압축을 푼 다음 `RDT` 폴더에서 실행한다. 검증 환경은 Linux x86-64, Python 3.12.16, GCC 14.2.0이다. 패키지 버전은 `requirements.txt`에 고정했다.

```bash
sha256sum --quiet -c SHA256SUMS
python -m pip install -r requirements.txt
bash verify.sh
```

| 명령 | 확인하는 내용 |
|---|---|
| `bash verify.sh` | H부터 P까지 같은 학습 데이터를 공유해 재학습 및 정책 선택을 수행한 뒤 NLL 1,656건을 대조한다. a는 저장한 계수를 사용한다. |
| `bash verify.sh P` | P의 216건을 재검증한다. 여러 단계 문자를 나열할 수 있다. |
| `bash verify.sh --frozen` | C++ 라이브러리와 저장 가중치로 전 단계를 확인한다. 학습과 정책 탐색을 생략한다. |
| `bash verify.sh --check` | 원본 배열 924개, KL 투영 4,096개, 동점, 개별 출력과 수송을 검사한다. g++가 있으면 잘못된 모델과 32행 전후의 처리, 캐시 무효화와 126개 출력 조합도 확인한다. |
| `bash verify.sh --jobs 4 --suite` | 재학습, 72개 모델 재구축, 252개 정책 검사를 묶어 같은 트리를 한 번만 학습한다. |
| `bash verify.sh --jobs 4 --exact` | 직전 버전의 확률 배열과 바이트 단위로 대조한다. C++를 사용하면 재학습과 고정 가중치 추론을 모두 검사한다. |
| `bash verify.sh --jobs auto --memory-mib 1024 --suite` | 현재 메모리와 1,024 MiB 작업 예산을 적용한다. |
| `bash verify.sh --expert-cache --jobs 4 --suite` | 첫 실행에서 학습한 CatBoost 모델을 보관하고 다음 실행부터 입력과 설정이 같을 때 재사용한다. |
| `bash verify.sh --outputs b_winner,b_free --frozen P` | P의 승자 고정형과 자유형만 선택해 계산한다. |
| `bash verify.sh --jobs 4` | 최대 4개 프로세스로 독립적인 학습 구간을 나누어 전 단계를 검증한다. |
| `bash verify.sh --jobs 4 --grid` | 일반형과 누적형의 후보 18,396개를 Python과 C++로 대조하고 저장된 정책 252개를 확인한다. |
| `bash verify.sh --python P` | P의 정책 선택을 NumPy로 실행한다. g++가 없어도 동작한다. |
| `bash verify.sh --rebuild` | a를 포함한 가중치와 정책을 72개 학습 구간에서 다시 만들고 저장값과 대조한다. 원본을 덮어쓰지 않는다. |
| `bash verify.sh --profile P 3` | P의 계산 구간별 시간을 세 번 측정해 표준 출력으로 보낸다. |

기본 작업 수는 1이다. `--jobs N` 또는 `--jobs auto`, `--memory-mib N` 등은 실행 모드 앞에 쓴다. 그룹 수, 논리 CPU 수와 시작 시점의 메모리 추정량으로 병렬도를 정한다. `--memory-mib`는 작업 메모리 추정 예산이다. 강제 상한은 없고 최소 한 작업을 실행한다. `--profile`은 항상 순차 실행한다.

g++가 있으면 소스·헤더·컴파일러·옵션이 같은 C++ 라이브러리를 재사용한다. `--expert-cache`가 있어야 이전 실행의 CatBoost 모델을 재사용한다. 독립 재학습에는 이 옵션을 생략한다. 기본 캐시 위치는 `$XDG_CACHE_HOME/rdt-v01` 또는 `~/.cache/rdt-v01`이다. `RDT_CACHE_DIR`로 소유자만 쓰는 전용 경로를 지정할 수 있다. `--no-cache`는 영구 캐시를 사용하지 않는다. `--python`은 NumPy로 정책을 선택한다. `--frozen`, `--grid`, `--suite`는 g++가 필요하다. 모든 명령은 `bash verify.sh --help`에서 확인할 수 있다.

기존 진입점 `python src/run.py P`, `python src/check.py`, `bash native/verify.sh P H I J L`도 유지했다. `native/verify.sh`를 인수 없이 실행하면 기존과 같이 P만 검증한다. 재현할 때는 수치 라이브러리를 단일 스레드로 지정하는 `verify.sh`를 권한다.

## 선택 실행

`src.run.predict`는 입력 경로와 단계 문자를 받아 시드, 출력별 확률 배열, 평가 정답을 반환한다. 각 확률 배열은 평가행 수 × 4다. `outputs`를 생략하면 그 단계의 모든 출력을 돌려준다. 한 경로만 선택하면 다른 경로의 독립적인 학습과 계산을 건너뛴다. 누적형은 보호할 마진을 만드는 a와 b 마진 보존형을 내부에서 함께 실행한다.

```python
from common.data import paths, read_input
from src.run import predict

f = paths("P")[0]
for seed, outputs, y in predict(f, "P", outputs=("b_winner", "b_free")):
    winner = outputs["b_winner"]
    free = outputs["b_free"]

original_arrays = read_input(f)
```

저장 가중치로 반복 추론할 때는 같은 모델의 준비 결과를 재사용한다. `Frozen.evaluate`는 기존 출력 순서를 보존한다. `Frozen.select`는 요청한 종류만 반환하며, `c_cumulative`에는 P의 과거 확률이 필요하다. 선택 가능한 이름은 `a`, `b_winner`, `b_free`, `b_strict`, `c`, `c_cumulative`다. 마지막 항목은 P에만 있다.

```python
from common.cache import build
from common.data import paths, read_input
from common.models import load_pack
from src.frozen import Frozen

f = paths("P")[0]
engine = Frozen(build())
prepared = engine.prepare(load_pack(f.stem, full=True))
data = read_input(f, evaluation_only=True, metadata=False)
data.pop("y")
result = engine.select(data, prepared, ("b_winner", "c_cumulative"))
```

`inputs` 아래 파일은 이제 단계별 평가 특징과 기준 확률 차분만 담고 있다. 예전에 개별 NPZ를 직접 열었던 분석 코드는 위의 `read_input(f)`로 원래 키, 자료형, 순서와 값을 복원하면 된다. 가중치는 `common.models.load_pack(f.stem, full=True)`로 가져온다. 두 함수는 신뢰할 수 있는 패키지 내부 자료를 대상으로 한다.

## 보존 범위

- `common/prefix`에는 학습 300행과 검증 300행, `common/labels`에는 평가 정답, 식별자, 그룹과 일부 단계의 신규 집단 표시가 있다. 평가는 정답을 분리한 상태로 계산한다. P의 과거 보호 확률은 `inputs/P`에 무손실 차분으로 남겼다.
- `common/models`에는 72개 모델별 계수, 트리, 혼합 가중치와 선택 정책이 있다. `life_2103`에서 학습 구간에 한 클래스가 없어 교사 예측을 사용하는 기존 예외를 유지했다.
- `common/native`에는 공통 수학 연산과 전문가, 안전 보정이 있다. `native/all.cpp`의 `run_abc`는 a, 자유형, 승자 고정형, c 원계산, c 수치 여유 적용 순으로 각 네 칸을 반환한다. `run_rows`는 b 마진 보존형을 마지막 네 칸에 추가한다. `src/frozen.py`가 P의 누적형을 완성한다.
- `results/expected.csv`는 원래 시드별 기준값이다. `scores.csv`는 과제별 분해, `b_O.csv`의 fresh는 새 그룹 결과다. `c_P.csv`와 `c_history.csv`는 비교군, `c_cumulative.csv`는 누적형이다. `c_timing.csv`, `native_checks.txt`와 `python_checks.txt`는 이전 측정 기록이다. `results/efficiency`의 `runtime_` 표가 최신 검증 자료이며 `audit_` 표는 직전 측정값이다.
- `docs`의 기존 연구 기록과 결과표의 이전 식별자를 유지했다. 표 안의 과거 경로는 당시 실험 환경을 가리킨다. 공통 입력 이전의 원자료 처리, 이전 기준 모델 학습 및 과거 전체 단건 지연시간 측정 환경은 포함하지 않는다.
