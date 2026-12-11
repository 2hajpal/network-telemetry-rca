# Network Telemetry RCA

NiKA의 유선망 에뮬레이션에서 장애 유형과 발생 위치를 함께 추론하는 실험이다. 공개 토폴로지는 라우터 29대와 L3 스위치 5대, 인프라 링크 41개, 트래픽 호스트 8개로 구성된다. 장비·포트·위치 라벨은 실험용 식별자를 사용한다.

## 실험 환경

| 항목 | 원 실험에서 사용한 환경 |
|---|---|
| 운영체제 | WSL 2에서 실행한 Ubuntu 22.04.5 LTS (Jammy Jellyfish), x86-64 |
| Linux 커널 | `6.6.87.2-microsoft-standard-WSL2` |
| 하드웨어 | Intel Core i7-14700K. 실험 환경에서 인식한 논리 CPU 28개, 메모리 약 31 GiB |
| 시뮬레이션 | Python 3.12.16, NiKA 커밋 `7324960044f7`, Kathará 3.8.4, Docker Engine 28.5.2 |
| 에뮬레이션 이미지 | `nika/base:0.2.0`, `nika/frr:0.2.0` |
| 모델 학습·평가 | Python 3.10.11, PyTorch 2.6.0+cpu, NumPy 1.24.2. 네 모델 모두 CPU에서 PyTorch 연산 스레드 4개로 실행 |

## 기존 데이터로 평가 또는 학습

저장소를 복제한 디렉터리에서 다음 명령으로 학습용 Python 환경을 만들고 공개 데이터를 받는다. Linux의 bash 명령을 기준으로 한다.

```bash
python3.10 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r training/requirements.txt
python fetch.py
python training/run.py evaluate --output outputs/reference
python training/run.py train --output outputs/retrained
```

`fetch.py`가 이 저장소의 v1.0.0 릴리스에서 학습 데이터와 가중치를 받아 SHA-256을 검증하고 압축을 푼다. 소스 ZIP으로 받았으면 `python fetch.py --repo OWNER/REPOSITORY`를 사용한다. 실행 결과는 새 출력 경로에 기록한다. 재학습한 가중치는 `--checkpoints outputs/retrained`로 다시 평가할 수 있다.

| 모델 | 입력 관측 길이 | 유형·위치 공동 macro F1 |
|---|---:|---:|
| MLP | 1초 | 0.6030 |
| GNN | 1초 | 0.6101 |
| Transformer | 15초 | 0.9440 |
| GNN + Transformer | 15초 | 0.9744 |

입력은 방향별 송·수신 비트율, 패킷률, 오류율, 드롭률 8종과 장비 CPU 이용률이다. 포트 상태와 시간 요약은 제외했다. 정상은 유형만, 링크 다운·링크 플랩은 유형과 정확한 링크, CPU 과부하는 유형과 정확한 라우터가 일치해야 해당 클래스의 true positive로 센다. 표의 값은 네 클래스 F1의 산술평균이다. 학습 시드는 71이며, 학습·검증·시험은 트래픽 배경 42·9·9개로 분리했다. 클래스별 수치와 학습 설정은 [experiment/metrics.json](experiment/metrics.json)에 있다.

## 시뮬레이션 실행

별도의 Linux x86-64 실험 머신, Python 3.12, git, Docker Engine과 Kathará VDE 플러그인이 필요하다. 이 실험은 시작 시 엔진에 기존 컨테이너가 없는지 검사한다. Docker CLI와 Python SDK가 같은 실험 전용 엔진을 보도록 설정한다. 플러그인이 활성화돼 있고 해당 엔진에 접근할 수 있는지 먼저 확인한다. 사용한 플러그인은 `kathara/katharanp_vde:amd64`이고 Docker Engine은 28.5.2다.

```bash
docker info
docker plugin ls
# 실험 전용 엔진의 DockerRootDir을 지정한다.
export LAB_DOCKER_ROOT="$(docker info --format '{{.DockerRootDir}}')"
bash simulation/setup.sh
simulation/run.sh prepare --mode smoke --output outputs/smoke
simulation/run.sh check --batch outputs/smoke
simulation/run.sh run --batch outputs/smoke
```

`setup.sh`는 고정한 NiKA 커밋과 별도의 Python 환경을 준비하고 해당 버전의 Dockerfile로 FRR·호스트 이미지를 빌드한다. 기본 NiKA 실행 모드는 local이다. 네트워크 설치가 필요한 경우 [NiKA](https://github.com/sands-lab/nika/tree/7324960044f7c524d86e4859a07f260a664f79ac)의 Kathará 백엔드 설치 문서를 참고한다. 스모크 계획은 5개 케이스, 9회 실행으로 구성돼 있다. 트래픽 시작 후 30초에 장애를 주입하고 90초에 조치 분기를 실행하며 150초에 관측을 마친다. 장비 간 관리 관계를 모델링한 7개 링크와 포트가 미확정이던 1개 링크는 경로 계산에만 사용한다.

전체 실험의 고정 배치를 다시 실행하려면 다음 명령을 사용한다. 포트와 CPU는 1초 단위로 수집하며 실제 이벤트 시각과 KPI는 실행에 따라 달라질 수 있다.

```bash
mkdir -p outputs/full
cp experiment/plan.json experiment/network.xml outputs/full/
simulation/run.sh check --batch outputs/full
simulation/run.sh run --batch outputs/full
```

성공한 실행에서 생성한 데이터 경로는 배치의 `dataset/latest.json`에 기록된다. 전체 배치에서 새로 내보낸 데이터는 `python training/run.py train --dataset <export-dir> --output outputs/new-training`으로 학습한다. 스모크 배치는 시뮬레이션 점검용으로, 전체 학습에 필요한 분할을 포함하지 않는다.

## 릴리스 파일

- `dataset-v1.tar.gz`에는 실행 1,138개의 그래프 인덱스·관측 텐서, RCA 행 32,460개, What-if 행과 조치 결과 658쌍이 들어 있다. 추적용 원시 로그와 provenance 테이블은 모델의 입력에 쓰이지 않아 배포 대상에서 제외했다.
- `checkpoints-v1.tar.gz`에는 네 RCA 모델의 가중치·정규화 통계·클래스와 그래프 순서가 들어 있다. 포트별 관측과 원인 위치 라벨은 토폴로지와 동일한 공개 ID를 사용한다. 패킷 손상을 포함해 수집한 원래 클래스는 데이터에 보존했고, 이번 RCA 평가에서는 해당 케이스를 제외한다.
