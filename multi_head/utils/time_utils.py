import time
from dataclasses import dataclass


@dataclass
class InferenceTimer:
    start_time: float = 0.0
    end_time: float = 0.0

    def __enter__(self) -> "InferenceTimer":
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.end_time = time.perf_counter()

    @property
    def elapsed_seconds(self) -> float:
        if self.end_time == 0.0:
            return time.perf_counter() - self.start_time
        return self.end_time - self.start_time


def per_sample_ms(total_seconds: float, num_samples: int) -> float:
    if num_samples <= 0:
        return 0.0
    return total_seconds / num_samples * 1000.0
