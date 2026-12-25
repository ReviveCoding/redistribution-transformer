# Redistribution Transformer (RDT)

[English](README.md) · [합성 예제](src/demo.py) · [연구 보고서](docs/) · [집계 결과](results/) · [릴리스 v0.1.0](https://github.com/ReviveCoding/redistribution-transformer/releases/tag/v0.1.0)

분류 모델이 고른 1순위를 그대로 유지하면서 예측 확률을 얼마나 개선할 수 있을까?

RDT는 네 클래스 분류기의 출력에서 여러 모델의 예측을 결합하고 클래스 사이의 확률을 재분배한다. 이 저장소에서는 1순위를 바꿀 수 있는 경우, 1순위만 유지하는 경우, 각 경쟁 클래스에 대한 마진까지 지키는 경우를 비교한다.

[평가 P](results/scores.csv)에서 v0.1b의 승자 고정형과 마진 보존형은 모든 행에서 같은 클래스를 선택했다. 그런데 평균 음의 로그우도(NLL)는 1순위만 유지할 때 1.146985, 마진까지 보존할 때 1.164600이었다. 정확도만 비교하면 이 차이를 놓친다.

## 빠른 시작

Linux에서 Bash와 Python 3.12를 사용한다. `g++`가 있으면 C++17 구현을 빌드해 Python 결과와 비교한다.

```bash
git clone https://github.com/ReviveCoding/redistribution-transformer.git
cd redistribution-transformer
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash verify.sh --demo
```

[합성 예제](src/demo.py)는 학습용 300행, 검증용 300행, 평가용 65행을 생성해 여섯 출력의 NLL과 1순위 변경 횟수를 보여준다. 1순위 변경을 허용하는 출력은 `b_free`뿐이다.

| 명령 | 검증 범위 |
|---|---|
| `bash verify.sh --python --demo` | 투영 사례 4,096건, 동점 처리, 여섯 출력의 제약 조건 |
| `bash verify.sh --demo` (`g++` 설치 시) | 위 항목에 더해 후보 438건, Python과 C++의 일치 여부, 개별 출력과 동시 출력의 일치 여부 |
| `sha256sum --quiet -c SHA256SUMS` | 현재 버전의 파일 무결성 |

공개판에는 소스 코드, 연구 문서, 집계 결과와 합성 예제가 있다. 개별 관측값, 식별자, 평가 정답, 파생 입력 배열과 학습된 모델은 제외했다. 원 연구를 재실행하려면 별도의 연구 자료가 필요하다.

## 마진을 보존한다는 의미

1위와 2위의 확률이 0.50과 0.25라면 두 확률의 비는 2대 1이다. 이를 0.44와 0.34로 보정해도 순위는 같지만 비율은 약 1.29대 1로 줄어든다. 마진 보존형은 이 비율을 최소 2대 1로 유지한다.

<details>
<summary>한 행에 두 가지 보정을 적용해 보기</summary>

```python
import numpy as np
from common.math_ops import top
from src.b import strict

p = np.array([[0.50, 0.25, 0.15, 0.10]])
target = np.array([[0.44, 0.34, 0.16, 0.06]])

print(top(p, target).round(4))              # [[0.44   0.34   0.16   0.06  ]]
print(strict(p, target, beta=1).round(4))   # [[0.5222 0.2611 0.1567 0.06  ]]
```

기준 확률을 $p$, 보정 확률을 $q$, 기준 1순위를 $j$라 하자. 경쟁 클래스 $i$에 대한 마진은 $m_i(p)=\log(p_j/p_i)$다. [마진 보존 검사](common/validation.py)는 다음 범위를 확인한다.

$$
m_i(p) \leq m_i(q) \leq m_i(p) + \log 4.
$$

누적형은 경쟁 클래스별로 과거의 최대 마진도 지킨다. 기준 확률이 동점이면 최댓값이 처음 등장한 클래스를 선택한다.

</details>

## 평가 P 결과

원 연구는 네 과제에서 이전에 사용하지 않은 12,288행을 평가했다. 각 행을 아홉 가지 시드 조합으로 평가한 뒤 네 과제의 평균에 같은 가중치를 적용했다. NLL은 낮을수록 좋다.

| 버전 | 출력 | 보정 방법 | 평균 NLL |
|---|---|---|---:|
| [v0.1a](src/a.py) | `a` | 미니맥스 목표를 향해 두 단계로 확률 이동 | 1.167283 |
| [v0.1b](src/b.py) | `b_free` | 전문가 혼합 확률을 그대로 사용 | 1.141763 |
| v0.1b | `b_winner` | 1순위 유지 | 1.146985 |
| v0.1b | `b_strict` | 경쟁 클래스별 마진 보존 | 1.164600 |
| [v0.1c](src/c.py) | `c` | 마진을 지키며 첫 이동 결과로 두 번째 이동 결정 | 1.164349 |
| v0.1c | `c_cumulative` | 과거의 마진까지 누적 보존 | 1.164377 |

### 재분배 자체가 성능을 높였나?

v0.1c의 평균 NLL은 v0.1b 마진 보존형보다 0.000251 낮았다. 같은 마진 제약을 적용한 직접 KL 투영은 1.164216으로 v0.1c보다 조금 더 낮았다. 마진을 줄일 수 있는 일반 Ball은 1.145349였다.

![평가 P에서 v0.1c와 직접 KL의 NLL 차이. exam에서는 v0.1c가, television에서는 직접 KL이 앞섰다. 네 과제 평균의 구간에는 0이 포함된다.](docs/stage-p.svg)

v0.1c에서 직접 KL의 NLL을 뺀 평균 차이는 +0.000133이고 99% 구간은 [−0.000067, +0.000337]이다. 이번 실험에서는 재분배 자체의 우위를 확인하지 못했다. 과제와 시드를 고정하고 각 과제 안에서 두 방법을 같은 그룹 단위로 묶어 20,000회 복원 추출했다.

[대조군별 비교](results/c_P.csv) · [시드별 점수](results/expected.csv) · [그룹 중복 검사](results/groups.csv) · [실험 설계와 한계](docs/RDT_v0.1c_KO.md)

## CPU 추론 시간

모델을 미리 준비한 뒤 한 행을 세 시드로 처리하는 호출 시간을 9회 측정했다. 회차별 평균의 중앙값이 직전 구현의 92.323 µs에서 20.386 µs로 줄어 4.53배 빨라졌다. 파일 읽기, 모델 준비, 상위 모델 예측, 누적형 후처리는 측정에서 제외했다.

[실측 기록](results/efficiency/runtime_calls.csv) · [측정 방법](docs/Runtime_KO.md) · [C++ 추론](native/all.cpp) · [Python 인터페이스](src/frozen.py)

## 연구 기록

과거 보고서의 v26, v27, v28은 각각 v0.1a, v0.1b, v0.1c다.

- [v0.1a · 미니맥스 목표와 확률 수송](docs/RDT_v0.1a_KO.md), [기준 모델 비교](docs/RDT_v0.1a_Tests_KO.md)
- [v0.1b · 승자 고정과 마진 보존의 비용](docs/RDT_v0.1b_KO.md)
- [v0.1c · 두 단계 재분배와 직접 보정](docs/RDT_v0.1c_KO.md)
- [실행 최적화](docs/Runtime_KO.md), [코드 검증](docs/Code_Audit_KO.md), [공통 모듈 정리](docs/Efficiency_KO.md)

<details>
<summary>전체 연구 자료 보유자용 실행 절차와 파일 구조</summary>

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

</details>
