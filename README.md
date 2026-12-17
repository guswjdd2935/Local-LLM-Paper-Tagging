# Local-LLM-Paper-Tagging

Local LLM-Based Academic Paper Tagging System

영문 논문의 제목과 초록에서 핵심 태그를 추출하고 학문 분류 경로를 예측하는 융합캡스톤디자인 프로젝트입니다. TF-IDF, 로컬 LLM, SciBERT가 추출한 태그를 비교할 수 있습니다. 분류 경로는 FAISS로 유사한 분류명을 검색하거나, 네 단계의 분류를 각각 예측하는 멀티헤드 모델로 구합니다.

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
| [local_llm](local_llm/) | 데이터 전처리, TF-IDF·Ollama·SciBERT 비교, 태그 평가 및 시각화 |
| [attention](attention/) | SciBERT 어텐션과 문서 유사도를 이용한 태그 추출 |
| [document_embedding](document_embedding/) | 학문 분류표 색인 생성과 제목·초록 전체를 이용한 검색 |
| [hierarchical](hierarchical/) | 명사 구절 추출 후 FAISS로 학문 분야 연결 |
| [keyword_train](keyword_train/) | 논문 키워드를 활용한 토큰 중요도 학습과 추론 |
| [multi_head](multi_head/) | 대·중·소·세분류를 예측하는 멀티헤드 분류기와 인코더 8종 비교 |
| [notebooks](notebooks/) | 데이터 탐색과 어텐션 시각화 |
| [Presentation](Presentation/) | 회의 및 발표 자료 |

실제 데이터, 모델 가중치, 학습 결과는 이 저장소에 포함하지 않습니다. **[실험 가이드](docs/experiments.md)** 에서 입력 열, 모델 번호, 학습·추론 명령과 평가 시 주의점을 확인할 수 있습니다.

## 테스트

기본 테스트는 TF-IDF와 모의 Ollama 응답 처리를 검사합니다. 전체 테스트는 모델용 패키지를 설치한 뒤 실행합니다. 작은 무작위 BERT 모델을 임시 폴더에 만들어 학습, 체크포인트 복원, 분류 및 FAISS 검색을 검증합니다.

```powershell
python -m unittest discover -s tests -p test_tagging.py -v
python -m unittest discover -s tests -v
```
