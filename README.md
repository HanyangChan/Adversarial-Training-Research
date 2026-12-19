# TDAT CIFAR-10 연구 프로젝트

CIFAR-10에서 ResNet-18로 TDAT를 학습하고, 학습 공격의 스텝 수·강도·초기화와 테스트 시 좌우반전 평균의 영향을 비교했습니다.

[정량 평가](#정량-평가) · [정성 평가](#정성-평가) · [설치](#설치) · [방법별 설정](proposed/README.md) · [공식 구현](vendor/TDAT)

## 정량 평가

Windows 11과 RTX 3060 Ti에서 같은 학습 표본 50,000장으로 110에포크를 학습했습니다. 배치 크기는 128이며 마지막 체크포인트를 테스트 이미지 10,000장으로 평가했습니다. 모든 수치는 seed 0 한 번의 관측값입니다.

| 방법과 설정 | 순수 학습 | 학습 전체 | Clean | PGD-20 | AutoAttack |
|---|---:|---:|---:|---:|---:|
| [TDAT · FGSM](configs/cifar10_baseline.yaml) | 1:54:48 | 2:54:29 | 82.25% | 56.17% | 48.24% |
| [PGD-2 · 보폭 8/255](proposed/cifar10_tdat_c_pgd2.yaml) | 2:20:35 | 3:20:00 | **91.67%** | 23.13% | 0.87% |
| [PGD-5 · 보폭 2/255](proposed/cifar10_tdat_c_pgd5.yaml) | 3:38:50 | 4:38:07 | 80.56% | **57.72%** | 49.81% |
| [공격 강도 점진적 증가](proposed/cifar10_tdat_a.yaml) | 1:53:22 | 2:52:40 | 83.00% | 56.25% | 47.99% |
| [초기 섭동 균등분포](proposed/cifar10_tdat_b.yaml) | 1:54:03 | 2:53:31 | 82.71% | 56.31% | 48.39% |
| [TDAT + 좌우반전 평균](tdat/flip_average.py) | 기존 모델 사용 | 추가 학습 없음 | 82.50% | 57.54% | **50.22%** |

시간은 시:분:초 단위입니다. 순수 학습은 각 에포크의 학습 시간을 합한 값입니다. 학습 전체에는 매 에포크의 Clean·PGD-10 평가와 체크포인트 저장도 포함됩니다. 아래 최종 평가 시간은 별도로 측정했습니다.

### 좌우반전 평균의 평가 비용

같은 모델로 입력과 좌우반전 입력의 로짓을 평균합니다. PGD-20과 AutoAttack은 이 평균을 출력하는 모델을 직접 공격합니다.

| 평가 | TDAT | 좌우반전 평균 | 정확도 차이 |
|---|---:|---:|---:|
| Clean | 3.08초 | 3.90초 | +0.25%p |
| PGD-20 | 57.43초 | 114.06초 | +1.37%p |
| AutoAttack standard | 2시간 00분 40초 | 4시간 02분 03초 | +1.98%p |

학습 당시 기준 커밋은 `2455c79`입니다. 제안 방법에는 당시 미커밋 변경이 포함됐습니다. PGD-2와 PGD-5는 보폭도 달라 스텝 수만의 효과를 분리하기 어렵습니다.

[원본 코드·논문 차이점](docs/PROVENANCE.md), [데이터·분할·라이선스 확인 상태](docs/DATASET.md), [테스트 결과](docs/VALIDATION.md)를 먼저 확인하세요. 공개 코드의 `tan`과 batch momentum 덮어쓰기 동작은 보존했습니다. 원본 파일 자체는 번역하거나 수정하지 않았습니다.

### 특징 맵 좌우반전과 채널 변환

TDAT의 동일한 `epoch-109.pt`에서 분기 위치와 채널 변환을 비교했습니다. [특징 반전](tdat/feature_flip.py)은 선택한 레이어까지 한 번 계산하고 원본 특징과 폭 방향으로 뒤집은 특징을 각각 나머지 레이어에 통과시켜 로짓을 평균합니다. 두 공격 모두 평균 로짓을 직접 공격했습니다. 아래 시간은 추가 학습을 제외한 단일 실행 측정값입니다.

| 방법 | PGD-20 | 시간(초) | AutoAttack standard | 시간(초) |
|---|---:|---:|---:|---:|
| TDAT | 56.17% | 57.43 | 48.24% | 7,239.70 |
| 입력 반전 평균 | 57.54% | 114.06 | 50.22% | 14,523.25 |
| Layer1 단순 반전 | 55.77% | 98.20 | — | — |
| Layer2 단순 반전 | 54.62% | 83.14 | — | — |
| Layer3 단순 반전 | 56.12% | 72.17 | 48.30% | 8,589.03 |
| Layer3 필터 유사도 | 56.17% | 69.03 | — | — |
| Layer3 1×1 합성곱 · MSE | 56.51% | 70.93 | 48.90% | 8,071.03 |
| Layer3 1×1 합성곱 · MSE + 증류 | 56.35% | 72.46 | 48.81% | 8,120.24 |

AutoAttack에서 TDAT보다 Layer3 단순 반전은 6장, MSE 단독은 66장, MSE와 증류를 함께 사용한 방식은 57장을 더 맞혔습니다. MSE 단독은 테스트 10,000장 중 4,890장을 맞혔습니다. 모두 seed 0에서 얻은 결과이며 대시는 측정값이 없는 항목입니다.

- [필터 유사도](tdat/filter_flip.py)는 Layer3 마지막 블록의 두 번째 합성곱 필터를 좌우반전하고 코사인 유사도가 가장 높은 채널을 선택합니다. 추가 학습 없이 256개 중 2개 채널이 서로 교환됐습니다.
- [채널 변환](tdat/channel_flip.py)은 ResNet과 BatchNorm 통계를 고정하고 항등 초기화한 1×1 합성곱만 학습합니다. 실제 반전 입력의 특징을 목표로 MSE를 최소화합니다. 증류 실험은 실제 반전 입력의 예측 분포를 교사로 사용해 온도 1에서 KL 발산을 0.001배 가중해 더했습니다. 두 방식 모두 CIFAR-10 학습 분할에서 Adam으로 5에포크, 학습률 0.001을 사용했습니다.

#### 재현 명령

PowerShell에서 기존 TDAT 체크포인트와 새 학습 출력 경로를 사용합니다. AutoAttack은 `requirements-autoattack.txt` 설치가 필요합니다.

```powershell
$baseArgs = @('--config', 'configs/cifar10_baseline.yaml', '--checkpoint', 'runs/baseline-s0/epoch-109.pt', '--device', 'cuda')
python -m tdat.evaluate @baseArgs --feature-flip-stage 3 --attack autoattack --output runs/baseline-s0/layer3-autoattack.json
python -m tdat.evaluate @baseArgs --filter-flip --attack pgd20 --output runs/filter-flip-pgd20.json
python -m tdat.train_channel_flip @baseArgs --stage 3 --epochs 5 --output runs/channel-flip-l3
python -m tdat.evaluate @baseArgs --channel-flip runs/channel-flip-l3/transform.pt --attack pgd20 --output runs/channel-flip-l3/pgd20.json
python -m tdat.evaluate @baseArgs --channel-flip runs/channel-flip-l3/transform.pt --attack autoattack --output runs/channel-flip-l3/autoattack.json
python -m tdat.train_channel_flip @baseArgs --stage 3 --epochs 5 --distill-weight 0.001 --output runs/l3-distill
python -m tdat.evaluate @baseArgs --channel-flip runs/l3-distill/transform.pt --attack autoattack --output runs/l3-distill/autoattack.json
```

단순 반전 위치는 `--feature-flip-stage`에 1~4를 지정합니다. Layer4 직후에는 전역 평균 풀링이 공간 순서를 제거합니다. 다른 공격을 실행할 때는 `--attack`과 결과 파일 경로를 함께 바꿉니다.

### 학습 중 강건 정확도 변화

PGD-2로 학습한 모델은 에포크 12에서 15 사이에 Clean 정확도가 7.53%p 올랐지만 PGD-10 정확도는 36.28%p 떨어졌습니다. 마지막 에포크에도 두 지표의 차이는 64.47%p였습니다.

| 에포크 | Clean | PGD-10 |
|---:|---:|---:|
| 12 | 58.21% | 41.15% |
| 15 | 65.74% | 4.87% |
| 109 | 91.67% | 27.20% |

여기서 PGD-2는 학습 입력을 만드는 방법이고 PGD-10은 매 에포크의 평가 공격입니다. 최종 비교에는 PGD-20과 AutoAttack을 사용했습니다.

## 정성 평가

[PGD-10 사례 추출 코드](pgd_examples.py)로 원본을 맞히고 공격 후 틀린 첫 두 이미지를 골랐습니다. 각 이미지에 같은 섭동이 적용된 상태에서 입력 방향만 바꾸고 [두 방향의 로짓을 평균](tdat/flip_average.py)했습니다.

| CIFAR-10 테스트 인덱스 | 정답 | 공격 전 예측 | 공격 후 예측 | 공격 후 좌우반전 예측 | 로짓 평균 예측 |
|---|---|---|---|---|---|
| 4 | 개구리 | 개구리 | 사슴 | 개구리 | **개구리** |
| 6 | 자동차 | 자동차 | 고양이 | 개 | **자동차** |

**개구리**는 공격 후 사슴(12.88%)과 개구리(12.84%)의 예측 확률 차이가 0.04%p였습니다. 좌우반전한 입력에서는 개구리가 1위로 올라왔고, 로짓 평균 후에도 1위를 유지했습니다.

**자동차**는 두 방향에서 각각 다른 동물이 1위였습니다. 클래스별 점수를 평균하자 두 방향 모두에서 1위가 아니었던 자동차가 가장 높은 점수를 받았습니다. 두 방향의 최상위 예측만 보면 놓치는 사례입니다.

이 두 사례는 단일 입력 TDAT를 공격한 뒤 같은 이미지로 예측 변화를 살펴본 결과입니다. 위 정량 평가에서는 좌우반전 평균 모델 자체를 공격해 테스트 10,000장의 정확도를 측정했습니다.

## 설치

Python 3.10–3.12를 권장합니다. 저장소 루트에서 실행합니다.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell에서는 다음 명령 사용
# .venv\Scripts\Activate.ps1
```

Linux CPU:

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Windows/Linux NVIDIA CUDA 12.1: 호환되는 NVIDIA 드라이버가 필요합니다.

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

macOS Apple Silicon MPS:

```bash
python -m pip install -r requirements.txt
```

AutoAttack은 공식 소스의 특정 커밋을 사용하는 선택 의존성입니다.

```bash
python -m pip install -r requirements-autoattack.txt
```

실제 원본 ResNet18을 사용하는 CPU synthetic 검증입니다. 데이터 다운로드와 GPU 학습은 실행하지 않습니다.

```bash
python -m pytest -q -s tests
```

현재 클라우드에서는 `source /workspace/tdat-venv/bin/activate`로 준비된 환경을 사용할 수 있습니다.
