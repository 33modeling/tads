<!-- repo-navigation:begin -->
# tads 작업 지침

TADS — Trajectory-Anchored Data Selection.

먼저 `README.md`를 읽는다. 더 필요하면 `docs/CODE.md`(파일별 역할과 핵심 로직), `docs/ARCHITECTURE.md`(설계와 모듈 연결), `docs/USAGE.md`(실행, 검사, 배포 방법), `docs/code-atlas.md`(데이터 흐름과 바꿀 때 영향받는 곳)를 본다. 고칠 파일이 있는 폴더에 `AGENTS.md`가 따로 있으면 그 규칙을 먼저 따른다.

## 명령

저장소 맨 위 폴더에서 실행한다.

```bash
python3 -m py_compile tads/eval.py
python3 -m py_compile tads/train.py
python3 -m pytest -q tests/test_data.py
python3 -m pytest -q tests/test_evals_registry.py
```

## 고치는 곳

- `baselines/lima/data.py`: `glob`, `json`(함수 안에서 `import json as _json`로 다시 들여옴)
- `tads/eval.py`: 평가
- `tads/train.py`: 학습
- `baselines/q2q/train.py`: 학습
- `baselines/lima/train.py`: 학습
- `baselines/nait/train.py`: 학습
- `baselines/selectit/train.py`: 학습
- `scripts/run_main_7b.sh`
- `scripts/download_lima.sh`
- `tests/`: 검사. 동작을 바꾸면 그 동작을 확인하는 검사도 함께 고친다.

## 일하는 규칙

- 질문에는 답만 한다. 고치라는 말이 있을 때 고치고, 시킨 범위만 바꾼다.
- 시작할 때 `git status --short`를 본다. 내가 바꾸지 않은 변경은 그대로 두고, 내 파일만 골라 커밋한다.
- 파일 이름, 명령, 숫자는 기억이 아니라 파일을 열어 확인하고 쓴다. 확인하지 못한 것은 확인하지 못했다고 적는다.
- 비밀번호, 토큰, 개인 자료는 커밋과 출력에 넣지 않는다. 커밋 문구와 파일에 AI 도구 이름이나 서명을 넣지 않는다.

## 끝내는 기준

1. 바꾼 뒤 `python3 -m py_compile tads/eval.py`, `python3 -m py_compile tads/train.py`, `python3 -m pytest -q tests/test_data.py`, `python3 -m pytest -q tests/test_evals_registry.py` 중 바꾼 부분에 해당하는 것을 실행했고 모두 통과했다. 실패하면 출력 그대로 보고하고 원인을 고친다.
2. 커밋하고 push한 뒤 `git ls-remote origin HEAD`가 내 커밋과 같은지 확인했다.
3. 보고에 바뀐 점, 실행한 명령과 결과, 하지 못한 확인을 적었다.
<!-- repo-navigation:end -->

<!-- guide-maintenance:begin -->
## 작업 지침을 갱신할 때

- 입력 하나를 읽는 지점부터 결과가 만들어지는 곳까지 추적한다. 정상 입력과 빈 입력에서 출력 형식과 실패 처리가 바뀌지 않았는지 확인한다. (`tads/train.py`, `tests/test_data.py`)
- 원본이나 생성 경로가 바뀌면 이 문서의 해당 경로와 검증 방법을 갱신한다. 실행 명령은 작업 위치와 통과 기준을 함께 적고 배포 단계가 있으면 반영 대상까지 확인한다.
- 새 저장소를 만들면 그 코드와 설정을 조사해 첫 커밋에 루트 `AGENTS.md`를 포함한다. 목적, 편집 원본과 생성물, 검증한 명령과 통과 기준, 해당하는 배포 절차를 적고 첫 푸시 후 원격 파일을 확인한다.
<!-- guide-maintenance:end -->

<!-- local-model:begin -->
## 로컬 모델에 맡겨 볼 일

새 PC에서 Muse Glimmer 30B나 Qwen4-35B-A3B 같은 로컬 모델로 작업할 때 이 목록에서 고른다. 두 모델은 글과 이미지를 읽고 글만 쓴다. 이 저장소에서 돌려 본 기록은 아직 없으니(2026-12-29) 한 번에 한 가지만 맡기고, 위 규칙과 검사로 결과를 확인한다.

- `tads/core/scorer.py`의 `select_top_b`에 점수가 모두 같은 입력·뽑을 수가 후보보다 많은 입력 시험을 `tests/test_scorer.py`에 추가
- `tads/data/sft_prompts.py`의 `tokenize_alpaca`에서 빈 출력·긴 지시문 처리 버그 찾기와 `tests/test_data.py` 보강
- `tads/core/trajectory_anchor.py`의 계산과 `docs/CODE.md` 설명을 대조해 다른 곳 정리
- `baselines/data_agent/agent.py`의 `_compute_gae`에 짧은 보상 열을 손으로 계산한 값과 비교하는 시험 추가
- `scripts/make_table.sh`의 평균 칸이 결과가 빠진 벤치마크를 빼고 계산하는 점을 확인하고 표에 계산에 쓴 개수 표시
- 뽑힌 학습 예제 표본을 주제·지시 종류별로 분류하고 겹치는 예제 표시

로컬 모델만으로 안 되는 일:

- GPU에서 도는 7B 학습과 벤치마크 평가
- 평가 자료 내려받기
- 비교 방법 원 논문과 구현의 일치 확인, 결과 해석
<!-- local-model:end -->
