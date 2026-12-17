import argparse

import pandas as pd

from .attention_tag_extractor import AttentionTagExtractor


def main():
    parser = argparse.ArgumentParser(description="Extract SciBERT attention tags from title and abstract.")
    parser.add_argument("--input", default="dataset/translation_review.csv")
    parser.add_argument("--output", default="extracted_tags.csv")
    parser.add_argument("--model_name", default="allenai/scibert_scivocab_uncased")
    args = parser.parse_args()
    paper_df = pd.read_csv(args.input)

    extractor = AttentionTagExtractor(
        model_name=args.model_name,
        max_length=512,
        attention_threshold=0.03,
        top_n_tags=10,
    )

    all_results = []

    for idx, row in paper_df.iterrows():
        result = extractor.extract_tags(title=row["title"], abstract=row["abstract"], return_embeddings=False)

        predicted_tags = [tag["tag"] for tag in result["tags"]]

        tag_scores = [tag["tag_score"] for tag in result["tags"]]

        all_results.append(
            {
                "title": row["title"],
                "abstract": row["abstract"],
                "predicted_tags": predicted_tags,
                "tag_scores": tag_scores,
                "inference_time_sec": result["runtime"]["single_sample_inference_time_sec"],
            }
        )

    result_df = pd.DataFrame(all_results)

    result_df.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
