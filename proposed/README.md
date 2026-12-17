# TDAT A·B·C 제안 실험

저장소 루트에서 가상환경을 활성화합니다. Baseline은 `python -m tdat.train`, 제안 방법(A·B·C 및 조합)은 `python -m proposed.train`으로 실행합니다. 두 진입점은 학습 루프, 모델, 데이터 분할, 평가를 공유합니다. 모든 제안 설정은 전체 CIFAR-10 학습셋 50,000장(`data.train_fraction: 1.0`), 테스트셋 10,000장, `seed: 0`, 110 epoch, batch size 128, `feature_consistency.enabled: false`를 사용합니다.

## 제안 구성 요소

- **A — 공격 강도 조절 (`attack_schedule`)**: `warmup_epochs: 10` 동안 학습 섭동 반경 `epsilon`과 보폭 `alpha`를 선형 증가시킵니다. Epoch 0에서 `0`, epoch 5에서 `0.5 * train.epsilon` (`4/255`), epoch 10부터 `train.epsilon`·`train.alpha` 전체 값을 사용하며, 매 epoch의 실제 값은 `history.json`의 `train_epsilon`과 `train_alpha`에 `[0, 1]` 픽셀 단위로 기록됩니다.
- **B — 공격 초기화 (`perturbation_init: uniform`)**: 학습 시작 시 첫 섭동 `δ₀`을 원소별 `±alpha` 고정 크기 대신 `Uniform(-epsilon, epsilon)`에서 균일 샘플링합니다. 첫 모델 입력은 기존 TDAT처럼 `x + δ₀`를 그대로 사용하고, 첫 업데이트부터 섭동 반경과 픽셀 범위 `[0, 1]`을 적용합니다. 이후 배치는 직전 배치의 최종 섭동을 이어받습니다.
- **C — 학습 공격 방법 변경 (`train_attack_steps`)**: 단일 스텝 FGSM 대신 동일한 TDAT soft-label 손실의 입력 기울기를 여러 번 계산하는 다중 스텝 학습 공격(PGD-2, PGD-5)을 사용합니다. 초기 logits는 TDAT 손실에 계속 사용하고, 마지막 스텝의 결과로 모델을 한 번 학습합니다. 중간 forward는 학습 모드의 배치 통계로 정규화하며 BatchNorm 이동 통계는 초기 및 최종 forward에서만 갱신합니다.
  - **PGD-2**: `train_attack_steps: 2`, `train.alpha: 8` (`8/255`)
  - **PGD-5**: `train_attack_steps: 5`, `train.alpha: 2` (`2/255`)

> [!NOTE]
> `attack_schedule` (A)이 켜져 있으면 epoch 0의 학습 반경이 `0`이므로, `A+B` 또는 `A+B+C` 조합에서는 epoch 0 시작 시 `δ₀`가 `0`으로 초기화됩니다. 따라서 `perturbation_init: uniform` (B)의 단독 효과는 `A`가 꺼진 조건(`B`, `BC`)에서 직접 확인할 수 있습니다.

## 실험 설정 목록

| 조건 | `--config` | A (`attack_schedule.enabled`) | B (`perturbation_init`) | C (`train_attack_steps`) | `train.alpha` |
| --- | --- | --- | --- | --- | --- |
| Baseline | `configs/cifar10_baseline.yaml` | `false` (미사용) | `baseline` | `1` | `8` |
| TDAT-A | `proposed/cifar10_tdat_a.yaml` | `true` | `baseline` | `1` | `8` |
| TDAT-B | `proposed/cifar10_tdat_b.yaml` | `false` | `uniform` | `1` | `8` |
| TDAT-C (PGD-2) | `proposed/cifar10_tdat_c_pgd2.yaml` | `false` | `baseline` | `2` | `8` |
| TDAT-C (PGD-5) | `proposed/cifar10_tdat_c_pgd5.yaml` | `false` | `baseline` | `5` | `2` |
| TDAT-AB | `proposed/cifar10_tdat_ab.yaml` | `true` | `uniform` | `1` | `8` |
| TDAT-AC (PGD-2) | `proposed/cifar10_tdat_ac_pgd2.yaml` | `true` | `baseline` | `2` | `8` |
| TDAT-AC (PGD-5) | `proposed/cifar10_tdat_ac_pgd5.yaml` | `true` | `baseline` | `5` | `2` |
| TDAT-BC (PGD-2) | `proposed/cifar10_tdat_bc_pgd2.yaml` | `false` | `uniform` | `2` | `8` |
| TDAT-BC (PGD-5) | `proposed/cifar10_tdat_bc_pgd5.yaml` | `false` | `uniform` | `5` | `2` |
| TDAT-ABC (PGD-2) | `proposed/cifar10_tdat_abc_pgd2.yaml` | `true` | `uniform` | `2` | `8` |
| TDAT-ABC (PGD-5) | `proposed/cifar10_tdat_abc_pgd5.yaml` | `true` | `uniform` | `5` | `2` |

## 실행 및 평가 예시

### B 기반 단독 비교

기존 대조군은 `runs/tdat-b-s0`입니다. 세 조건 모두 seed 0, batch size 128, 110 epoch, 배치당 섭동 기울기 1회, 동일한 모델 SGD와 평가 예산을 사용합니다.

| 설정 접미사 | 섭동 초기화와 갱신 |
| --- | --- |
| `b_warmup` | 첫 반경과 보폭은 2/255이며 epoch 10까지 선형으로 8/255에 도달합니다. 초기 섭동은 ±2/255에서 균일 추출합니다. |
| `b_momentum` | B와 같은 초기화 후 원시 기울기의 지수이동평균(계수 0.9)의 부호 방향으로 상승합니다. |
| `b_adam` | B와 같은 초기화 후 편향 보정 Adam 방향으로 상승합니다. 계수는 0.9와 0.999, 분모 안정화 상수는 1e-8, 감쇠는 0입니다. |

Momentum과 Adam의 상태는 실행당 한 번 초기화하고 배치 위치별로 다음 배치와 epoch까지 전달합니다. 두 조건의 반경과 보폭은 8/255입니다. 각 갱신 후 픽셀 범위와 섭동 반경을 적용합니다. 새 설정의 `history.json`에 기록되는 `mean_abs_delta_change`는 투영 후 섭동과 직전 섭동 사이의 원소별 절대 차이를 epoch 전체에서 평균한 값이며 단위는 [0, 1]입니다.

아래 PowerShell 명령은 저장소 루트의 활성 가상환경에서 세 조건을 차례로 학습하고 마지막 체크포인트를 평가합니다.

```powershell
$env:PYTHONIOENCODING = 'utf-8'
foreach ($variant in 'b_warmup', 'b_momentum', 'b_adam') {
    $config = "proposed/cifar10_tdat_$variant.yaml"
    $output = "runs/tdat-$variant-s0"
    python -m proposed.train --config $config --device cuda --output $output
    if ($LASTEXITCODE -ne 0) { throw "$variant 학습 실패" }
    foreach ($attack in 'clean', 'pgd20', 'autoattack') {
        python -m tdat.evaluate --config $config --checkpoint "$output/epoch-109.pt" --device cuda --attack $attack --output "$output/$attack-epoch109.json"
        if ($LASTEXITCODE -ne 0) { throw "$variant $attack 평가 실패" }
    }
}
```

단독 비교(1단계), 전체 조합 및 Ablation(2–3단계) 모두 동일한 seed, 분할, epoch 수, optimizer, 평가 설정으로 실행하고, 다중 스텝(`train_attack_steps` > 1) 조건에서는 학습 시간과 VRAM도 함께 비교합니다.

```powershell
python -m tdat.train --config configs/cifar10_baseline.yaml --device cuda --output runs/baseline-s0
python -m proposed.train --config proposed/cifar10_tdat_a.yaml --device cuda --output runs/tdat-a-s0
python -m proposed.train --config proposed/cifar10_tdat_b.yaml --device cuda --output runs/tdat-b-s0
python -m proposed.train --config proposed/cifar10_tdat_c_pgd2.yaml --device cuda --output runs/tdat-c-pgd2-s0
python -m proposed.train --config proposed/cifar10_tdat_c_pgd5.yaml --device cuda --output runs/tdat-c-pgd5-s0
```

조건별 마지막 체크포인트 `epoch-109.pt`를 [최종 평가 절차](../README.md#최종-평가)에 따라 Clean·PGD-20·AutoAttack으로 평가합니다. PGD와 AutoAttack의 평가 반경은 `eval.epsilon: 8`입니다.

```powershell
python -m tdat.evaluate --config proposed/cifar10_tdat_b.yaml --checkpoint runs/tdat-b-s0/epoch-109.pt --device cuda --attack clean --output runs/tdat-b-s0/clean.json
python -m tdat.evaluate --config proposed/cifar10_tdat_b.yaml --checkpoint runs/tdat-b-s0/epoch-109.pt --device cuda --attack pgd20 --output runs/tdat-b-s0/pgd20.json
python -m tdat.evaluate --config proposed/cifar10_tdat_b.yaml --checkpoint runs/tdat-b-s0/epoch-109.pt --device cuda --attack autoattack --output runs/tdat-b-s0/aa.json
```
## B의 첫 섭동 범위만 줄이는 실험

`cifar10_tdat_b_init2.yaml`은 학습 시작 시 균일 섭동을 ±2/255에서 한 번 뽑습니다. 첫 업데이트부터 마지막까지 반경과 보폭은 각각 8/255이며, 이후 배치와 epoch에는 기존 B처럼 섭동을 이어 씁니다. 기존 B와 비교하면 초기화 범위의 효과를, B + Warmup과 비교하면 같은 초기 범위에서 시작한 두 공격 스케줄의 차이를 볼 수 있습니다.

저장소 루트의 PowerShell에서 다음 명령으로 seed 0 학습과 마지막 체크포인트 평가를 실행합니다.

```powershell
. .\.venv\Scripts\Activate.ps1
$config = 'proposed/cifar10_tdat_b_init2.yaml'
$output = 'runs/tdat-b-init2-s0'
python -m proposed.train --config $config --device cuda --output $output
if ($LASTEXITCODE -ne 0) { throw '학습 실패' }
foreach ($attack in 'clean', 'pgd20', 'autoattack') {
    python -m tdat.evaluate --config $config --checkpoint "$output/epoch-109.pt" --device cuda --attack $attack --output "$output/$attack-epoch109.json"
    if ($LASTEXITCODE -ne 0) { throw "$attack 평가 실패" }
}
```

110 epoch 종료 후 전체 테스트셋에서 Clean 82.71%, PGD-20 56.31%, AutoAttack 48.39%를 **모두 엄격히 초과**해야 후속 검증 후보로 둡니다. 하나라도 동률이거나 낮으면 기존 B를 유지합니다.

## FGSM과 다중 스텝 PGD 학습 결과

CIFAR-10, seed 0, RTX 3060 Ti에서 110 epoch 학습한 마지막 체크포인트를 테스트 이미지 10,000장으로 평가했습니다. 시간 단위는 시:분:초입니다.

| 학습 공격 | 보폭 | 순수 학습 시간 | epoch 평가 포함 시간 | Clean | PGD-20 | AutoAttack | 최대 할당 VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| FGSM | 8/255 | 1:54:48 | 2:54:29 | 82.25% | 56.17% | 48.24% | 1.28 GiB |
| PGD-2 | 8/255 | 2:20:35 | 3:20:00 | 91.67% | 23.13% | 0.87% | 1.30 GiB |
| PGD-5 | 2/255 | 3:38:50 | 4:38:07 | 80.56% | 57.72% | 49.81% | 1.30 GiB |

원본 기록은 각각 `runs/baseline-s0`, `runs/tdat-c-pgd2-s0`, `runs/tdat-c-pgd5-s0`에 있습니다. 시간은 학습 metadata.json의 training_seconds와 total_seconds를 반올림했으며 최종 별도 평가 시간은 제외했습니다. 학습 커밋은 모두 `2455c792`이며 PGD 두 실행에는 미커밋 변경이 있었습니다.

## 공격 강도를 점진적으로 높인 FGSM 학습 결과

TDAT-A는 FGSM 학습의 최대 섭동 범위와 보폭을 함께 선형 증가시켰습니다. 두 값은 epoch 0에서 0, epoch 5에서 4/255, epoch 10부터 8/255였습니다. 아래는 RTX 3060 Ti에서 동일한 CIFAR-10 학습 표본과 seed 0으로 110 epoch 학습한 결과입니다.

| 학습 조건 | 순수 학습 시간 | epoch 평가 포함 시간 | Clean 정확도 | PGD-20 정확도 | AutoAttack 정확도 |
|---|---:|---:|---:|---:|---:|
| 기존 TDAT (8/255 고정) | 1:54:48 | 2:54:29 | 82.25% | 56.17% | 48.24% |
| TDAT-A (0에서 8/255까지 증가) | 1:53:22 | 2:52:40 | 83.00% | 56.25% | 47.99% |

시간 단위는 시:분:초이며 최종 체크포인트의 별도 평가 시간은 제외했습니다. 실행 기록은 각각 `runs/baseline-s0`와 `runs/tdat-a-full-s0-matched`에 있습니다. 학습 커밋은 모두 `2455c792`이며 TDAT-A에는 미커밋 변경이 있었습니다.
