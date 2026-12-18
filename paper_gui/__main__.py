"""Run PaperScope on the local loopback interface."""

import argparse
import math
from pathlib import Path
from threading import Lock

from flask import Flask, request

from multi_head.bilingual import DEFAULT, FIELDS, classify, load


def create_app(folder=DEFAULT):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 128 * 1024
    tokenizer, model, encoders = load(folder)
    lock = Lock()

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/api/status")
    def status():
        return {
            "device": "GPU" if next(model.parameters()).is_cuda else "CPU",
            "model": "SciBERT · 한영 통합",
            "bilingual": True,
        }

    @app.post("/api/classify")
    def classify_paper():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return {"error": "입력 형식을 확인해 주세요."}, 400

        fields = {}
        for key in FIELDS:
            value = data.get(key)
            if value is None or (isinstance(value, float) and math.isnan(value)):
                continue
            limit = 500 if key.startswith("title") else 10000
            if not isinstance(value, str) or len(value) > limit:
                return {"error": "입력 형식이나 글자 수를 확인해 주세요."}, 400
            fields[key] = value

        try:
            with lock:
                return classify(fields, tokenizer, model, encoders)
        except ValueError as exc:
            return {"error": str(exc)}, 400

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--folder", type=Path, default=DEFAULT)
    args = parser.parse_args()
    try:
        app = create_app(args.folder)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    app.run(host="127.0.0.1", port=args.port, debug=False)


if __name__ == "__main__":
    main()
