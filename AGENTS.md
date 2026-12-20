> **Before editing** · Read this guide and the [project overview](./README.md). Follow any more specific instructions along the path to each target file. Check the working tree for existing edits and identify the relevant tests before making changes.

<!-- repo-navigation:begin -->
# 에이전트 작업 가이드 · tads

TADS — Trajectory-Anchored Data Selection.

- 작업 전 읽을 문서 · `README.md`, `docs/ARCHITECTURE.md`, `docs/CODE.md`, `docs/USAGE.md`.

## 변경 지점 찾기

- 환경·빌드 설정 · `pyproject.toml`, `requirements.txt`. 버전과 작업 디렉터리를 확인하고 기존 잠금 파일을 유지한다.
- 평가 — `tads/eval.py` · `parse_args`, `main`, `_data_dir_for` · `argparse`, `torch`, `json.dump`
- 학습 — `tads/train.py` · `parse_args`, `_setup_ddp`, `main`, `_atomic_json_dump` · `argparse`, `torch`, `json.dump`
- 학습 — `baselines/q2q/train.py` · `parse_args`, `_load_alpaca_raw`, `main`, `_atomic_json_dump` · `argparse`, `torch`, `json.dump`
- 학습 — `baselines/lima/train.py` · `parse_args`, `main` · `argparse`, `torch`, `json.dump`
- 학습 — `baselines/nait/train.py` · `parse_args`, `_build_and_write`, `main`, `_ensure_seed_file` · `argparse`, `torch`, `json.dump`
- 학습 — `baselines/selectit/train.py` · `parse_args`, `_load_rating_prompts`, `_load_raw_records`, `main` · `argparse`, `torch`, `json.dump`
- `scripts/run_main_7b.sh` · `run_ddp`, `run_parallel_single_gpu`
- `scripts/download_lima.sh`

## 함께 추적할 참조

- `tads/eval.py`에서 참조하는 경로 · `tads/core/utils.py`, `tads/modeling/loader.py`, `tads/core/run_layout.py`.
- `tads/train.py`에서 참조하는 경로 · `tads/core/schedulers.py`, `tads/core/timing.py`, `tads/core/run_layout.py`, `tads/core/trajectory_anchor.py`.
- `baselines/q2q/train.py`에서 참조하는 경로 · `tads/core/data_io.py`, `tads/core/schedulers.py`, `tads/core/timing.py`, `tads/core/utils.py`.
- `baselines/lima/train.py`에서 참조하는 경로 · `tads/core/schedulers.py`, `tads/core/timing.py`, `tads/core/utils.py`, `tads/modeling/loader.py`.
- 이름이나 형식을 바꾸기 전에 참조 측의 기본값과 경로 해석을 확인한다. 직접 적힌 참조만으로 동적 로딩이나 모든 호출 관계가 드러나지는 않는다.
- 작성 당시 변경 이력에서 함께 살펴볼 파일 · `tests/test_broadcast_selection.py`, `scripts/make_table.sh`. 작업 시점에는 `git log -5 --oneline -- .`에서 범위를 다시 확인한다.

## 작업 순서와 회귀 기준

- `tads/eval.py`의 `main` 본문에서 `parse_args`, `_data_dir_for` 호출을 확인한다. 반환 형식이나 예외 처리를 바꾸면 이 호출부의 분기도 검토한다.
- `tads/train.py`의 `main` 본문에서 `parse_args`, `_apply_overrides`, `_setup_ddp`, `_atomic_json_dump` 호출을 확인한다. 반환 형식이나 예외 처리를 바꾸면 이 호출부의 분기도 검토한다.
- `baselines/q2q/train.py`의 `main` 본문에서 `parse_args`, `_load_alpaca_raw`, `_extract_ins_res`, `_atomic_json_dump` 호출을 확인한다. 반환 형식이나 예외 처리를 바꾸면 이 호출부의 분기도 검토한다.
- 작은 고정 입력으로 전처리 전후 표본 수, 분할 키, 텐서 모양과 누락 처리부터 확인한다. 지표 변경은 수작업으로 계산 가능한 예에서 분모와 집계 순서를 대조한다.
- 기준군과 변경군의 시드·설정·데이터 버전·평가 예산을 맞춘다. 기존 산출물을 덮지 않는다. 짧은 로컬 검증으로 전체 실험 결과를 추론하지 않고 유료 자원이나 장시간 학습을 시작하지 않는다.
- `tads/eval.py` · 저장 직전 실패를 가정해 원본 보존 여부를 확인한다. 새 결과를 다시 읽어 키와 항목 수를 대조한다.
- `tads/eval.py` · 장치와 자료형, 배치 축을 명시하고 작은 고정 예제에서 수치 허용 오차를 정한다.

## 검증과 인계

- `tests/test_scorer.py` 검토할 사례 · `test_pool_reward_variance_ratio`, `test_pool_reward_equal_variance`.
- `tests/test_evals_registry.py` 검토할 사례 · `test_registry_lists_known_benchmarks`, `test_registry_returns_correct_class`.
- `tests/test_utils.py`에서 `tads/core/utils.py` 참조를 확인한다. 검토할 사례 · `test_load_config_defaults_chain`, `test_load_config_list_defaults`.
- 빠른 구문 검사 · `python3 -m py_compile tads/eval.py`, `python3 -m py_compile tads/train.py`. 파싱 성공만으로 동작을 판정하지 않는다.
- 검사 후보 · `tests/test_data.py` — `_encode`, `encode`.
- 검사 후보 · `tests/test_scorer.py` — `test_pool_reward_variance_ratio`, `test_pool_reward_equal_variance`.
- 검사 후보 · `tests/test_evals_registry.py` — `test_registry_lists_known_benchmarks`, `test_registry_returns_correct_class`.
- 검사 후보 · `tests/test_utils.py` — `test_load_config_defaults_chain`, `test_load_config_list_defaults`.
- 좁은 범위로 재현할 때는 테스트의 사전 조건과 외부 의존성을 먼저 읽고 `python3 -m pytest -q tests/test_data.py`, `python3 -m pytest -q tests/test_evals_registry.py` 중 해당하는 명령을 선택한다.
- 작업 전후 `git status --short`로 기존 변경을 구분한다. `git diff --cached --check`와 `git diff --cached --stat`으로 커밋 범위를 확인한다. 실행한 검사와 미실행 사유를 구분하고 인증값과 개인 자료는 제외한다.
<!-- repo-navigation:end -->
