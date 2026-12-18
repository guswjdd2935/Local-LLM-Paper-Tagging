# PaperScope · 한영 논문 분야 분류

국문·영문 제목과 초록을 입력하면 SciBERT 단일 모델이 대분류부터 세분류까지 연구 분야를 예측합니다. 한 항목만 있어도 분류할 수 있고, 각 단계에서 상위 후보 3개를 확인할 수 있습니다.

[설치와 실행](paper_gui/README.md) · [입력 처리 코드](multi_head/bilingual.py) · [기존 실험 가이드](docs/experiments.md)

![PaperScope에서 국문과 영문을 함께 입력해 의료 영상 논문을 분류한 화면](docs/paperscope.png)

## 빠른 시작

**한영 통합 체크포인트가 필요합니다.** 원본 논문과 모델 가중치는 이 저장소에 포함하지 않습니다. 별도로 받은 `paperscope_bilingual.zip`을 [설치 안내](paper_gui/README.md)에 따라 `output/bilingual/selected/`에 풀고 저장소 루트에서 실행하세요.

```bash
python -m pip install -r paper_gui/requirements.txt
python -m paper_gui
```

[로컬 화면](http://127.0.0.1:7860/)에서 **예시 불러오기**를 누르세요. 연습용 논문 4편에 15가지 입력 조합을 적용할 수 있습니다. 입력 내용은 로컬에서 처리하며 서버에 저장하지 않습니다.

## 최종 모델 평가

한영 논문 17,116편을 학습 13,727편, 검증 1,683편, 테스트 1,706편으로 나눴습니다. 입력 누락을 섞은 검증 세트의 종합 점수를 기준으로 한영 네 항목을 모두 사용해 학습한 SciBERT의 10에포크 체크포인트를 선택했습니다.

| 테스트 입력 | 종합 점수 | 전체 경로 일치율 | 세분류 정확도 |
| --- | ---: | ---: | ---: |
| 국문·영문 제목과 초록 모두 | 76.77% | 62.78% | 64.65% |
| 누락 조합 혼합 | 71.31% | 56.92% | 58.73% |

종합 점수는 각 단계의 정답에 0.25점씩 부여한 평균입니다. 전체 경로 일치율은 네 단계가 모두 맞은 비율입니다. 영문에서 자동 생성한 태그를 대응하는 국문에 연결해 평가했으므로 전문가가 직접 분류한 새 논문에서는 결과가 다를 수 있습니다.

## 기존 태깅 및 검색 실험

TF-IDF, 로컬 LLM, SciBERT로 추출한 태그를 비교하고 FAISS로 학문 분류 경로를 검색할 수 있습니다. 아래 TF-IDF 예제는 별도 체크포인트 없이 실행할 수 있습니다.

## 예제 논문 3편으로 시작하기

Python 3.10 환경에서 확인했습니다. 모든 명령은 저장소 최상위 폴더에서 실행합니다. 아래는 Windows PowerShell 기준입니다.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m local_llm.keyword_extraction --input_data examples/papers.csv --top_k 3 --output_path keyword.csv
```

[예제 CSV](examples/papers.csv)에는 직접 만든 가상 논문 3편이 있습니다. 이 단계에서는 모델 다운로드 없이 태그와 점수를 `keyword.csv`에 저장합니다. 예를 들어 첫 논문 *Battery fault detection*에서는 `battery`, `voltage`, `fault`가 추출됩니다.

## 로컬 LLM으로 태그 생성하기

Ollama가 실행 중인 컴퓨터에서 아래 명령을 사용합니다. 기본 모델은 `qwen2.5:7b`, 기본 서버는 `http://localhost:11434`입니다. 설치된 다른 모델을 쓰려면 `--ollama_model`을 지정합니다.

```powershell
ollama pull qwen2.5:7b
python -m local_llm.local_llm --input_data examples/papers.csv --output_csv llm.csv --output_jsonl llm.jsonl
```

`llm.csv`에는 태그, 근거 구절, 신뢰도와 원문 포함 여부가 저장됩니다. `llm.jsonl`에는 모델 원문 응답도 들어갑니다. 같은 경로로 다시 실행하면 이전 결과가 덮어써집니다.

> **데이터 처리**  로컬 LLM 스크립트는 제목과 초록을 지정한 Ollama 서버로 보냅니다. 별도 비교 실험인 [pseudo_label.py](local_llm/pseudo_label.py)는 OpenAI API에 입력을 전송하고 비용이 발생할 수 있습니다. 로컬 실험에는 API 키가 필요 없습니다.

## SciBERT와 FAISS로 분류 경로 찾기

모델 실험에 필요한 패키지를 설치하고 [예제 분류표](examples/taxonomy.csv)를 색인합니다. 처음 실행할 때 SciBERT 모델과 NLTK 영어 품사 태거를 내려받습니다.

```powershell
python -m pip install -r requirements-models.txt
python -m nltk.downloader averaged_perceptron_tagger_eng
python -m document_embedding.search_space --csv examples/taxonomy.csv --output_dir dataset/example_index
python -m hierarchical.inference --input examples/papers.csv --search_space_dir dataset/example_index --target_row 0
```

`output/hierarchical/`에서 `span_candidates.csv`로 후보 구절을, `tagging_results.csv`로 상위 태그를, `faiss_hierarchy_results.csv`로 분류 경로와 유사도를 확인합니다. 전체 입력을 처리하려면 `--target_row 0`을 생략합니다.

## 실험별 코드

| 폴더 | 내용 |
| --- | --- |
| [paper_gui](paper_gui/) | 한영 통합 논문 분류 웹 화면과 로컬 API |
| [local_llm](local_llm/) | 데이터 전처리, TF-IDF·Ollama·SciBERT 비교, 태그 평가 및 시각화 |
| [attention](attention/) | SciBERT 어텐션과 문서 유사도를 이용한 태그 추출 |
| [document_embedding](document_embedding/) | 학문 분류표 색인 생성과 제목·초록 전체를 이용한 검색 |
| [hierarchical](hierarchical/) | 명사 구절 추출 후 FAISS로 학문 분야 연결 |
| [keyword_train](keyword_train/) | 논문 키워드를 활용한 토큰 중요도 학습과 추론 |
| [multi_head](multi_head/) | 대·중·소·세분류를 예측하는 멀티헤드 분류기와 인코더 8종 비교 |
| [notebooks](notebooks/) | 데이터 탐색과 어텐션 시각화 |
| [Presentation](Presentation/) | 회의 및 발표 자료 |

**[실험 가이드](docs/experiments.md)** 에서 입력 열, 모델 번호, 학습·추론 명령과 평가 시 주의점을 확인할 수 있습니다.

## 테스트

기본 테스트는 TF-IDF와 모의 Ollama 응답 처리를 검사합니다. 전체 테스트는 모델용 패키지와 GUI 패키지를 설치한 뒤 실행합니다. 작은 무작위 BERT 모델을 임시 폴더에 만들어 학습, 체크포인트 복원, 분류 및 FAISS 검색을 검증합니다.

```powershell
python -m unittest discover -s tests -p test_tagging.py -v
python -m pip install -r requirements-models.txt -r paper_gui/requirements.txt
python -m unittest discover -s tests -v
```
