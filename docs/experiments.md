# 실험 가이드

[README](../README.md)의 가상 환경에서 `python -m pip install -r requirements-models.txt`를 실행한 뒤, 저장소 루트에서 필요한 실험만 선택합니다. 아래 파일은 해당 실험에 사용할 수 있는 데이터를 직접 준비해야 합니다.

## 입력 파일

| 기본 경로 | 필요한 열과 용도 |
| --- | --- |
| `dataset/raw_data_en_tag.xlsx` | `title`, `abstract`. 멀티헤드 학습 시 `대분류`, `중분류`, `소분류`, `세분류`도 필요합니다. 영문 열 이름 `major`, `middle`, `minor`, `detail`도 지원합니다. |
| `dataset/한국연구재단학문분류표_영문.csv` | UTF-8 형식의 `대분류명`, `중분류명`, `소분류명`, `분류명 (영문)`. FAISS는 첫 행 또는 둘째 행에서 헤더를 읽습니다. [예시](../examples/taxonomy.csv) |
| `dataset/english.xlsx` | `title`, `abstract`, `keyword_1`부터 `keyword_5`까지. 키워드 학습에 사용합니다. |
| `dataset/raw_data.xlsx` | 전처리 실험용 원본입니다. 두 번째 행의 `title`, `abstract`, `keyword`와 각각의 `_eng` 열을 읽습니다. |

모든 실험에 같은 파일이 필요하지는 않습니다. 태그 추출만 할 때는 [제목과 초록이 있는 CSV](../examples/papers.csv)로 시작할 수 있습니다. 생성한 결과에도 제목과 초록이 포함될 수 있으므로 공개 전에 내용을 확인하세요.

## 1. 태그 추출 방식 비교

README에서 만든 `keyword.csv`와 `llm.csv`를 사용합니다. 세 방식에 같은 논문을 같은 순서로 입력하세요.

```powershell
python -m local_llm.baseline --input_data examples/papers.csv --output_path attention.csv --combined_alpha 0.3
python -m local_llm.eval --input_paths keyword.csv,llm.csv,attention.csv
```

- `--combined_alpha`는 후보 구절 점수에 반영할 어텐션 비중입니다. 문서와 구절 사이의 코사인 유사도도 함께 사용합니다.
- `tagging_eval_results/evaluation_summary.csv`에는 문서와 태그 간 의미 유사도, 태그 다양성, 원문에서 근거를 찾지 못한 비율 등이 기록됩니다. 원문 포함 여부는 문자열 비교이므로 같은 뜻의 다른 표현도 불일치로 집계될 수 있습니다.
- `python -m attention.extract_tags --input examples/papers.csv`는 별도 어텐션 추출기로 논문별 태그와 처리 시간을 `extracted_tags.csv`에 저장합니다.
- 원본 Excel을 전처리하려면 `python -m local_llm.preprocessing`을 실행합니다. 결과는 `dataset/preprocessing.csv`입니다. Jupyter에서 [두 노트북](../notebooks/)을 실행할 때는 작업 폴더를 `notebooks/`로 둡니다.

선택 실험인 `local_llm.pseudo_label`은 `python -m pip install openai`와 환경 변수 `OPENAI_API_KEY` 설정이 필요합니다. 외부 전송이 허용된 데이터만 사용하세요.

## 2. 학문 분류표 검색

```powershell
python -m document_embedding.search_space
python -m hierarchical.inference --max_rows 10
python -m document_embedding.document_faiss
```

첫 명령이 `dataset/search_space/`에 색인과 분류 경로 정보를 만듭니다. 두 번째는 추출한 태그를 검색하고, 세 번째는 제목과 초록 전체를 이용해 각 논문의 검색 결과를 `document_taxonomy_results.csv`에 저장합니다. 분류표나 인코더를 바꾸면 새 색인을 만들어야 합니다. 예제와 실제 색인은 `--output_dir`과 `--search_space_dir`로 구분합니다.

## 3. 키워드 기반 학습

```powershell
python -m keyword_train.train --input dataset/english.xlsx --epochs 30 --batch_size 8
python -m keyword_train.inference --input dataset/english.xlsx --max_rows 10
```

학습·검증·테스트를 60%·10%·30%로 나눕니다. 기본 시드는 42입니다. 학습 중 검증 손실이 가장 낮은 모델을 `checkpoints/keyword_train/best/`에 저장합니다. 추론에는 제목·초록과 2단계의 색인이 필요합니다. `output/keyword_train/`에서 학습 이력과 태그, 분류 경로, 처리 시간을 확인할 수 있습니다.

## 4. 멀티헤드 분류

```powershell
python -m multi_head.run_experiment --model_id 2 --debug --output_root output/debug
python -m multi_head.run_experiment --model_id 2 --epochs 10 --batch_size 8
python -m multi_head.infer_checkpoints_on_test --model_id 2 --epochs 2,4,6,8,10
```

첫 명령은 최대 64건으로 한 에포크만 실행합니다. 두 번째 명령은 전체 파일로 학습합니다. 세 번째는 저장한 테스트 행을 사용해 체크포인트별 예측을 다시 계산합니다. 원본 행 순서를 유지하세요. 분류표 파일은 읽기 가능 여부를 확인하며, 클래스 목록은 학습에 입력한 논문의 분류 열로 만듭니다.

| ID | 인코더 | ID | 인코더 |
| --- | --- | --- | --- |
| 1 | all-MiniLM-L6-v2 | 5 | SPECTER2 base |
| 2 | BGE small en v1.5 | 6 | BGE large en v1.5 |
| 3 | all-mpnet-base-v2 | 7 | SciBERT cased |
| 4 | BGE base en v1.5 | 8 | SciBERT uncased |

`--model_id all`은 [등록된 모델](../multi_head/utils/model_registry.py)을 순서대로 학습합니다. 모델마다 가중치와 체크포인트를 별도로 저장하므로 디스크 공간을 확인하세요. 결과는 `output/multi_head/model_comparison/`에서 확인합니다.

학습한 2번 모델로 논문 한 편을 분류하는 예시입니다.

```powershell
$exp = "output/multi_head/experiments/model_2_bge_small_en_v15"
python -m multi_head.predict_model --model_id 2 --checkpoint_dir "$exp/best_model" --label_encoders "$exp/label_encoders.json" --title "Battery fault detection" --abstract "Voltage sensors detect battery faults." --output predictions.csv
```

[기존 SciBERT 실험](../multi_head/scibert/)은 별도의 체크포인트 형식을 사용합니다. `python -m multi_head.scibert.run_experiment --model_id 7 --debug`로 실행합니다. 이 실험의 출력은 `output/scibert/`에 저장되며 `python -m multi_head.scibert.predict_model --title "Battery fault detection"`으로 예측할 수 있습니다.

### 평가 결과 해석

네 단계에서 각각 맞힌 분류에 0.25점씩 부여한 평균이 `hierarchical_score`입니다. `full_path_accuracy`는 네 단계의 정답이 모두 있는 논문 중 전체 경로를 맞힌 비율입니다. 분류별 출력은 독립적이므로 분류표에 없는 경로가 만들어질 수 있습니다.

두 멀티헤드 실험 모두 원래의 평가 방식을 유지합니다. 데이터는 약 80%·10%·10%로 나누지만, 학습 도중 테스트 점수로 `best_model`을 선택합니다. 이 수치를 독립적인 최종 성능으로 해석하면 과대평가될 수 있습니다. 새 성능을 보고할 때는 검증 세트로 모델을 선택하고 별도로 보관한 테스트 세트에서 평가하세요.
