# PaperScope 실행 안내

Python 3.12 환경에서 확인했습니다. 모든 명령은 저장소 최상위 폴더에서 실행합니다. GPU가 없으면 CPU를 사용합니다.

## 1. 환경 준비

```bash
python -m venv .venv
```

Linux와 macOS에서는 `source .venv/bin/activate`, Windows PowerShell에서는 `.\.venv\Scripts\Activate.ps1`로 활성화합니다.

```bash
python -m pip install -r paper_gui/requirements.txt
```

## 2. 한영 통합 체크포인트 설치

체크포인트는 별도 배포 파일입니다. 이 저장소를 복제해도 가중치는 내려받지 않습니다. 한국어 어휘를 확장한 토크나이저와 네 단계 분류층, 학습 당시의 라벨 목록이 모두 필요합니다. 신뢰할 수 있는 출처에서 받은 `paperscope_bilingual.zip`을 저장소 루트에 두고 실행합니다.

```bash
python -m zipfile -e paperscope_bilingual.zip output/bilingual/selected
```

다음 파일이 있는지 확인하세요.

```text
output/bilingual/selected/
├── args.json
├── label_encoders.json
└── best_model/
    ├── config.json
    ├── pytorch_model.bin
    ├── tokenizer.json
    └── tokenizer_config.json
```

## 3. 분류하기

```bash
python -m paper_gui
```

[http://127.0.0.1:7860](http://127.0.0.1:7860)에서 엽니다. 원격 VS Code에서는 **포트** 탭에서 7860을 비공개로 전달하고 표시된 주소를 엽니다. 다른 경로에서는 `python -m paper_gui --folder /path/to/selected --port 7861`처럼 지정합니다. 서버를 종료하려면 Ctrl+C를 누릅니다.

**예시 불러오기**에서 연습용 논문과 입력 조합을 선택한 뒤 **분류하기**를 누릅니다. **다음 조합**으로 누락 항목을 바꿀 수 있습니다. **예시 닫기**를 누르면 기존 입력을 복원합니다.

| API 필드 | 입력 | 최대 글자 수 |
| --- | --- | ---: |
| `title` | 국문 제목 | 500 |
| `title_eng` | 영문 제목 | 500 |
| `abstract` | 국문 초록 | 10,000 |
| `abstract_eng` | 영문 초록 | 10,000 |

빈칸과 `NaN`, `null`은 제외합니다. 네 항목 모두 비어 있으면 분류 요청을 거절합니다. 특수 토큰을 포함한 512토큰 한도에서 제목을 우선하고 남은 길이는 초록에 나누어 배정합니다.

### 명령줄 예시

```bash
python -m multi_head.bilingual --title "의료 영상 분할" --abstract_eng "We segment lesions in MRI scans using convolutional neural networks."
```

### 로컬 API 예시

```python
import requests

response = requests.post(
    "http://127.0.0.1:7860/api/classify",
    json={"title": "의료 영상 분할", "abstract_eng": "We segment lesions in MRI scans."},
    timeout=30,
)
response.raise_for_status()
for candidates in response.json()["levels"]:
    print(candidates[0])
```

응답의 `fields`는 사용한 입력, `truncated`는 길이 제한 적용 여부입니다. `levels`에는 대분류, 중분류, 소분류, 세분류 순으로 영문 후보와 점수가 들어 있습니다. 단계별 점수는 모델의 상대적인 예측값입니다. 네 단계가 독립적이므로 최종 경로를 분류표와 대조하세요.

이 서버는 로컬 사용을 전제로 합니다. 본문을 파일이나 데이터베이스에 저장하지 않습니다. 결과 복사를 누르면 클립보드에 복사됩니다.

## 테스트

체크포인트 없이 입력 조합과 API를 검사할 수 있습니다.

```bash
python -m unittest discover -s tests -p test_bilingual.py -v
python -m unittest discover -s tests -p test_paper_gui.py -v
```

글꼴은 [SUIT](https://github.com/sunn-us/SUIT)를 사용합니다. [SIL Open Font License](static/SUIT-LICENSE.txt)를 함께 제공합니다.
