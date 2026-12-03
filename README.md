# Raman 통합 제어 (unified)

RTsetup · TCsetup · codex 브랜치에 흩어져 있던 기능을 **코드 하나 + 셋업 프로파일**로 합친 버전입니다.
기존 탭 7개(라이브·스펙트럼·맵핑·Z 보정 맵핑·Homoepi·온도 로그·분석)는 **라이브 / 맵핑 / 데이터** 탭 3개와 도킹 패널로 바뀌었습니다.

## 실행

| 파일 | 내용 |
|---|---|
| `run.bat` | 처음 실행 때 `.venv`를 만들고 `requirements.txt`를 설치한 뒤 앱을 띄웁니다. 마지막에 쓴 셋업으로 시작합니다. |
| `run_sim.bat` | 장비 없이 시뮬레이션 셋업으로 실행합니다 (화면·흐름 확인용). |
| `run.bat --setup RT` | 셋업을 지정해 시작합니다 (`RT`, `RT_MF`, `TC`, `VISION`, `SIM`). |

Python 3.10 이상이 필요합니다. Hamamatsu 카메라는 DCAM-API 드라이버(`dcamapi.dll`)가 설치되어 있어야 합니다.

## 셋업 프로파일 — `raman/setups/*.json`

셋업마다 다른 것은 여기서만 고칩니다. 코드를 고칠 필요가 없습니다.

| 항목 | 뜻 |
|---|---|
| `stage.driver` | `precibeo` (XYZ), `hybrid` (MF XY + Precibeo Z), `sim` |
| `stage.port`, `stage.xy_port` | 기본 COM 포트. 스테이지 패널에서 바꾸면 그 값이 저장됩니다. |
| `caps.x/y/z_trigger_out` | 그 축에 위치 트리거(TO) 출력이 있는지. 맵핑의 '자동' 취득 방식이 이것을 보고 정합니다. |
| `caps.blocking_moves`, `stick_slip` | MF XY처럼 이동이 끝날 때까지 기다리는 스테이지 / 단방향 스캔이 필요한 스테이지 |
| `limits.max_speed_um_s` | 이 속도를 넘는 요청은 제한합니다 (MF는 실측 2000). |
| `limits.fly_margin_s` | HW fly 트리거 간격 = 노출 + 이 값. 작을수록 빠르지만 프레임을 놓칠 수 있습니다 (놓치면 자동으로 속도를 낮춰 다시 찍음). |
| `limits.sw_settle_s` | SW 스텝에서 이동 뒤 촬영 전 대기 기본값 |
| `features` | 켤 패널: `piak10`, `vision`, `dark` |

PC마다 다른 사용자 설정은 `user/` 폴더(저장소에 안 올라감)에 자동 저장됩니다.
- `user/settings.json`: 마지막 입력값, 보정, 분석 구간
- `user/samples.json`: 시료 라이브러리 (표면 찾기 규칙)
- `user/PIAK10/`: PIAK10 보정 파일
- `user/vision_calibration.json`: Vision 배율 (없으면 `raman/setups/`의 기본값)

측정 데이터 기본 위치는 `data/`, 로그는 `logs/raman.log`입니다.

## 실장비 첫 시험 순서 (RT · Precibeo XYZ)

한 단계가 정상이어야 다음 단계로 넘어가세요. 문제가 생기면 `logs/raman.log`와 `logs/stacks.log`를 보내 주세요.

1. **시뮬레이션**: `run_sim.bat` → 연결 → 라이브 → 3×3 맵핑. 이 PC의 설치가 정상인지 확인.
2. **카메라**: `run.bat --setup RT` → 툴바 `연결 ▸ 카메라` → `▶ 라이브`(F5).
   카메라 패널에서 ROI·비닝·노출을 적용하고 라이브 스펙트럼이 예전 프로그램과 같은지 확인.
3. **보정**: 상태바의 `보정` → 3점 보정 또는 Si 자동 보정. 520 cm⁻¹ 피크 위치 확인.
4. **스테이지**: 스테이지 패널에서 포트 선택 → 연결 → 위치 표시 확인 → Jog 1 µm, 10 µm.
5. **SW 스텝 소형 맵**: 맵핑 탭 ④ 취득 방식 `SW 스텝`, 5×5, 간격 1 µm. 끝나면 맵을 눌러 스펙트럼 확인.
6. **HW fly 소형 맵**: 취득 방식 `HW fly`, 10×5.
   - 하단의 "포인트당 ms"와 상태줄의 "fly 속도 보정" 문구를 확인합니다.
   - "다시 찍기"가 자주 나오면 `fly_margin_s`를 늘리세요.
7. **Z 우선 소형 측정**: ② `Z 우선`, ③ `포인트마다 표면 추적`, 시료 프리셋 선택 → `현재 위치에서 시험 스윕`으로 표면을 제대로 잡는지 먼저 확인 → 3×3.
8. **보정면**: ③ `보정면 따라가기` → `기준점 · 자동 초점…` → 3×3 측정 → 면 맞추기 → 맵핑에 적용 → 소형 맵.
9. **중단·재개**: 맵핑 도중 `■ 중단` → `이어서 측정…`으로 같은 폴더를 골라 이어지는지 확인.
10. 실제 크기의 10% → 전체 맵.

## 실장비로 아직 검증하지 않은 부분

시뮬레이션과 단위 테스트(`python -m pytest`, 32개)로는 확인했지만, 실제 장비에서 처음 돌아가는 부분입니다.

- **카메라 소프트웨어 트리거** (`SOFTWARE` 모드): 안 되면 자동으로 INTERNAL + 새 프레임 확인으로 바꾸고, 대기를 노출 시간 이상으로 늘립니다.
- **HW fly**: 축을 X·Y 모두 지원하고, 줄 방향을 번갈아 바꾸는 왕복 스캔도 지원하도록 일반화했습니다. RTsetup은 +X 단방향만 검증됐습니다.
  - 왕복 fly에서 Precibeo TO 재무장(반대 부호를 먼저 썼다가 원하는 부호로 다시 쓰기)이 실제로 듣는지 확인이 필요합니다.
  - 문제가 있으면 ④에서 `단방향`을 켜세요. RTsetup에서 검증된 방식과 같습니다.
- **Z fly** (Z 우선 + Z 위치 트리거): 새 기능입니다. 문제가 있으면 ④ 취득 방식을 `SW 스텝`으로 두면 기존 Homoepi 고속 경로와 같습니다.
- **노출이 끝나면 바로 다음 이동 (실험)**: DCAM `EXPOSUREEND` 이벤트를 씁니다. 기본으로 꺼져 있습니다.
- **MF + Precibeo 하이브리드**: RTsetup의 어댑터 코드를 그대로 가져왔지만, 새 엔진에서 실장비로 돌린 적은 없습니다.
- **PIAK10 · Vision · CSN210**: 각 브랜치의 드라이버를 그대로 가져왔고, 패널 연결은 새로 만들었습니다.

## 폴더

```
raman/
  hardware/      장비 드라이버 (DCAM, Precibeo, MF, 하이브리드, PIAK10, Vision, 시뮬레이션)
  acquisition/   맵핑 계획·엔진·보정면
  analysis/      채널·온도·수식, 표면 찾기, 두께, MoS2
  storage/       측정 폴더 저장·재개, 맵 레이어, 내보내기
  ui/            화면
  setups/        셋업 프로파일
tests/           단위·통합 테스트 (시뮬레이션 장비)
legacy/          예전 RTsetup 코드 그대로 (legacy 폴더에서 python main.py로 실행 가능)
Machine_Leaning/ PeakNet 모델 (라이브 탭 전처리 > PeakNet, torch 필요)
docs/            재구축 기획안
```

Alignment 모니터는 아직 `legacy/alignment_main.py`로 실행합니다 (예전 카메라 코드 사용).
