"""Рабочий процесс оценки; запускается отдельно с таймаутом и лимитами.

Это НЕ полноценная песочница для недоверенного кода: см. docs/TEACHER.md.
"""
import importlib.util
import json
import math
import sys
from pathlib import Path


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: eval_worker.py /absolute/path/to/evaluate.py function_name")
    file_path, name = Path(sys.argv[1]), sys.argv[2]
    spec = importlib.util.spec_from_file_location("student_evaluator", str(file_path))
    if spec is None or spec.loader is None:
        raise ValueError("Не удалось импортировать оценочную функцию")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    function = getattr(module, name, None)
    if not callable(function):
        raise ValueError(f"В модуле отсутствует функция {name}()")
    for index, line in enumerate(sys.stdin):
        if not line.strip():
            continue
        record = json.loads(line)
        result = function(record)
        if isinstance(result, (int, float)) and not isinstance(result, bool):
            result = {"score": float(result), "reason": ""}
        if not isinstance(result, dict) or isinstance(result.get("score"), bool):
            raise ValueError(f"record {index}: score() должен вернуть float или dict со score")
        score = result.get("score")
        if not isinstance(score, (int, float)) or not math.isfinite(score) or not (0 <= score <= 1):
            raise ValueError(f"record {index}: score должен быть числом в [0,1]")
        reason = str(result.get("reason", ""))[:500]
        print(json.dumps({"score": float(score), "reason": reason}, ensure_ascii=False), flush=False)


if __name__ == "__main__":
    main()
