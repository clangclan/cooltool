# cooltool — Regenerative-Cooling Thermal-Hydraulic Analyzer / 재생냉각 간이 해석 도구

[![CI](https://github.com/clangclan/cooltool/actions/workflows/ci.yml/badge.svg)](https://github.com/clangclan/cooltool/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11-3.13](https://img.shields.io/badge/Python-3.11%E2%80%933.13-3776AB.svg)](https://www.python.org/)

STEP/STL 연소기 솔리드에서 냉각 유로를 자동 인식하고, 냉각제 유량과 운전 조건으로 벽온도·열유속·냉각제 온도상승·압력손실·비등/CHF 여유를 계산하는 데스크톱 도구입니다 (한국어/영어 GUI, Vulkan GPU 3D 뷰어 + CPU 폴백).

Desktop thermal-hydraulic tool for liquid rocket regenerative cooling: reads a chamber solid (STEP/STL), automatically recognises cooling channels, and computes hot-wall temperatures, heat flux, coolant temperature rise, pressure drop, and boiling/CHF margins (KO/EN GUI, Vulkan GPU 3D viewer with CPU fallback).

---

## 빠른 시작 / Quick Start

### 방법 1: Windows 원클릭 설치 (Python 미설치 PC 포함) / Windows 1-click
1. [Releases](https://github.com/clangclan/cooltool/releases)에서 최신 `cooltool-v*.zip`을 내려받아 압축을 풉니다.
2. **`install.bat`** 더블클릭 — Python 3.11–3.13이 없으면 공식 Python 3.13을 `winget`으로 자동 설치한 뒤 `.venv`와 패키지를 구성합니다.
3. **`run.bat`** 더블클릭 — GUI 실행!

### 방법 2: 터미널 1줄 설치 (`pip` 또는 `uv`) / 1-line install (Windows / macOS / Linux)
```bash
# Python 3.11–3.13 환경에서 pip 설치
pip install git+https://github.com/clangclan/cooltool.git
cooltool
```
또는 Python이 없어도 [uv](https://docs.astral.sh/uv/)로 바로 실행:
```bash
uvx --from git+https://github.com/clangclan/cooltool.git --python 3.13 cooltool
```

### 명령행 실행 / Command Line (CLI)
```bash
cooltool model.stp --case examples/example_case.json --out outdir
# 영어 출력 / English output:
cooltool model.stp --case examples/example_case.json --out outdir --lang en
# 또는 모듈 실행 / or module mode:
python -m cooltool model.stp --case examples/example_case.json --out outdir
```

---

## 예제 및 단위 주의사항 / Example & Units

- 예제 형상 생성: `python examples/make_example.py` → `examples/example_chamber.stl` (`install.bat` 실행 시 자동 생성), 입력 파일: `examples/example_case.json`
- **참고**: 동봉 예제는 경고 표시 동작을 확인할 수 있도록 **CuCrZr 허용 벽온도(873 K)를 일부러 넘도록 설정된 가상 케이스**입니다 (도구 오류가 아닙니다).
  - *Note: the bundled example intentionally exceeds the CuCrZr allowable wall temperature (873 K) so warning indicators can be verified.*
- **단위 기준 / Units**:
  - 모든 정압(재킷 입구압, 연소실 압력 등): **절대압 `[bar(a) / bar abs]`** (차압 ΔP만 `[bar]`)
  - 온도: **절대온도 `[K]`** (`293.15 K = 20 °C`)
  - 유량: **전체 유로 합계 `[kg/s]`**

---

## 설명서 & 테스트 / Manual & Tests

- 한국어 설명서: [docs/manual_ko.md](docs/manual_ko.md) (GUI 상단 **[사용법 / 설명서]** 버튼에서도 바로 열람 가능)
- English Manual: [docs/manual_en.md](docs/manual_en.md)
- 자동 테스트 / Automated tests: `run_tests.bat` 또는 `pytest -q`

---

## 프로젝트 구성 / Layout

| 경로 / Path | 내용 / Description |
|---|---|
| `cooltool/mesh_io.py` | STEP (`cascadio` / OpenCASCADE) 및 STL 읽기 |
| `cooltool/slicer.py`, `geometry.py` | 축 자동 인식, 단면 슬라이싱, 냉각유로 추출 및 검토 수정 |
| `cooltool/view3d.py`, `render_gpu.py`, `render3d.py` | 3D 모델 뷰어: Vulkan GPU (`wgpu`), 미지원 시 CPU z-buffer 폴백 |
| `cooltool/worker.py` | 형상 인식·해석 백그라운드 워커 프로세스 (중단 지원) |
| `cooltool/gas.py` | Cantera 연소 평형 및 노즐 팽창 (Bartz / Ambrok) |
| `cooltool/coolant.py` | 냉각제 물성 (IPA 내장 실기체 표 + CoolProp HEOS) |
| `cooltool/materials.py` | 벽 재료 물성 (`CuCrZr`, `GRCop-42`, `Inconel 718`, `SS316L` 등) |
| `cooltool/wallayer.py` | 벽면 물성 변화 보정 (고열유속/초임계 경계층) |
| `cooltool/solver.py` | 1D/2.5D 재생냉각 열유동 해석 솔버 |
| `cooltool/gui.py`, `launch.py`, `cli.py`, `plots.py`, `i18n.py`, `userio.py` | GUI, 실행기, CLI, 그래프, 한/영 다국어, 입출력 |
| `examples/` | 가상 예제 형상 생성기 및 입력 케이스 |
| `tests/` | 62개 자동 검증 테스트 스위트 |
| `DISCLAIMER.txt` | 면책 고지 (KO/EN) |
| `LICENSE` | MIT 라이선스 |

---

## 라이선스 및 면책 / License & Disclaimer

- 본 소프트웨어는 **[MIT License](LICENSE)**로 배포됩니다.
- 근사 해석 도구이며 설계 검증의 유일한 근거로 사용할 수 없습니다. 결과의 불확도와 한계는 [docs/manual_ko.md](docs/manual_ko.md) 5장 및 [DISCLAIMER.txt](DISCLAIMER.txt)를 참고하세요.
