"""Локальная автоматическая проверка студенческого исследования.

Запуск:
  python -m tools.validate --mode auto   # режим определяется по stage в study.yml
  python -m tools.validate --mode final  # принудительная итоговая проверка

NOTE: локальный валидатор доступен студенту и не является доверенной
проверкой для преподавательской оценки. Для оценки преподаватель применяет
независимую копию валидатора в изолированном окружении.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys

from tools.common import digest, manifest, read_jsonl, safe_path

ROOT = Path(__file__).resolve().parents[1]
MIN_OBSERVATIONS = 1000


def make_report(mode: str) -> dict:
    return {"schema_version": 1, "mode": mode, "status": "FAIL", "errors": [],
            "warnings": [], "statistics": {}, "metrics": {},
            "checked_at": datetime.now(timezone.utc).isoformat()}


def check_data(root: Path, mode: str) -> tuple[dict, list[dict], list[dict]]:
    report = make_report(mode)
    errors, warnings = report["errors"], report["warnings"]
    cases, observations = [], []
    try:
        m = manifest(root)
        if m.get("schema_version") != 1:
            errors.append("schema_version: ожидается 1")
        if len(str(m.get("title", "")).strip()) < 12:
            errors.append("Заполните содержательное title в study.yml")
        paper = m.get("paper", {})
        if not isinstance(paper, dict) or not str(paper.get("url", "")).startswith("https://"):
            errors.append("paper.url должен быть ссылкой https:// на публикацию")
        research = m.get("research", {})
        if not isinstance(research, dict) or len(str(research.get("hypothesis", "")).strip()) < 30:
            errors.append("Сформулируйте проверяемую гипотезу (research.hypothesis)")
        conditions = m.get("conditions", [])
        if not isinstance(conditions, list):
            raise ValueError("conditions должен быть списком")
        condition_ids = [x.get("id") for x in conditions if isinstance(x, dict)]
        if len(condition_ids) < 2 or len(set(condition_ids)) != len(condition_ids) or not all(isinstance(v,str) and v for v in condition_ids):
            errors.append("Нужны минимум два разных conditions[].id")
        if not isinstance(research, dict) or not str(research.get("extension", "")).strip():
            errors.append("Укажите собственное исследовательское расширение research.extension")
        if isinstance(research, dict) and research.get("baseline") not in condition_ids:
            errors.append("research.baseline должен быть ID одного из условий")
        models = m.get("models", [])
        if not isinstance(models, list):
            raise ValueError("models должен быть списком")
        model_ids = [x.get("id") for x in models if isinstance(x, dict)]
        if not model_ids or len(set(model_ids)) != len(model_ids) or not all(isinstance(v,str) and v for v in model_ids):
            errors.append("models[].id должны быть непустыми и уникальными")
        data = m.get("data", {})
        paths = {k: safe_path(root, data[k]) for k in ("cases", "observations", "traces")}
        cases = read_jsonl(paths["cases"])
        observations = read_jsonl(paths["observations"])
        traces = read_jsonl(paths["traces"])
        report["statistics"]["cases_total"] = len(cases)
        report["statistics"]["observations_total"] = len(observations)
        report["statistics"]["traces_total"] = len(traces)
        by_case = {}
        for i, row in enumerate(cases):
            key = row.get("case_id")
            if not isinstance(key, str) or not key.strip() or key in by_case:
                errors.append(f"Некорректный или повторный case_id в cases, строка {i+1}")
            elif not str(row.get("question", "")).strip() or not str(row.get("expected", "")).strip():
                errors.append(f"В case {key} отсутствует question или expected")
            else:
                by_case[key] = row
        by_trace = {}
        for t in traces:
            key = t.get("trace_id")
            if not isinstance(key,str) or key in by_trace:
                errors.append("Дубликат или пустой trace_id")
            else:
                by_trace[key] = t
        observation_ids = set()
        unique_keys = set()
        observed_cond = Counter()
        observed_model = Counter()
        bad_refs = 0
        unknown = 0
        evidence_errors = 0
        for row in observations:
            rid = row.get("observation_id")
            cid = row.get("case_id")
            cond = row.get("condition")
            model = row.get("model_id")
            repeat = row.get("repeat", 0)
            if not isinstance(rid,str) or not rid or rid in observation_ids:
                errors.append(f"Повтор или отсутствие observation_id: {rid}")
            observation_ids.add(rid)
            unique_key = (cid, model, cond, str(repeat))
            if unique_key in unique_keys:
                errors.append(f"Дублирование запуска (case/model/condition/repeat): {unique_key}")
            unique_keys.add(unique_key)
            if cid not in by_case or cond not in condition_ids or model not in model_ids:
                bad_refs += 1
                continue
            source = by_case[cid]
            if row.get("expected") != source.get("expected") or row.get("question") != source.get("question"):
                bad_refs += 1
            if not isinstance(row.get("answer"),str) or not isinstance(row.get("prompt"),str) or not row["prompt"].strip():
                bad_refs += 1
            if not isinstance(row.get("origin"),str):
                bad_refs += 1
            if row.get("origin") not in ("synthetic_demo", "ollama", "api", "manual", "local_transformers"):
                unknown += 1
            t = by_trace.get(row.get("trace_id"))
            if not t or t.get("observation_id") != rid or t.get("model_id") != model or t.get("origin") != row.get("origin"):
                evidence_errors += 1
            elif not isinstance(row.get("prompt"), str) or not isinstance(row.get("answer"), str):
                evidence_errors += 1
            elif (t.get("prompt_sha256") and t.get("prompt_sha256") != digest(row["prompt"])) or (t.get("answer_sha256") and t.get("answer_sha256") != digest(row["answer"])):
                evidence_errors += 1
            observed_cond[cond] += 1
            observed_model[model] += 1
        if bad_refs:
            errors.append(f"Несогласованные входы / условия / ответы: {bad_refs} записей")
        if evidence_errors:
            errors.append(f"Трассы не соответствуют исходным данным: {evidence_errors} записей")
        if unknown:
            warnings.append(f"Необычное происхождение запусков: {unknown} записей; нужна проверка")
        if len(observations) != len(traces):
            warnings.append("Число traces не совпадает с числом responses")
        if any(c not in observed_cond for c in condition_ids):
            errors.append("Не все условия из study.yml представлены в наблюдениях")
        # Информируем преподавателя о разнообразии, но не задаём отдельные
        # пороги числа уникальных вопросов или «парных» заданий.
        report["statistics"].update({"unique_cases": len({r.get("case_id") for r in observations}),
              "by_condition": dict(observed_cond), "by_model": dict(observed_model),
              "synthetic_count": sum(1 for r in observations if r.get("origin") == "synthetic_demo")})
        if not observations:
            errors.append("Нет наблюдений")
        elif len({r.get("case_id") for r in observations}) == 1:
            warnings.append("Все ответы относятся к одной задаче: обоснуйте такой дизайн исследования")
        if len(condition_ids) > 1 and observed_cond:
            # Не требуем равного числа запусков, но отмечаем сильный перекос.
            smallest = min(observed_cond.values())
            if smallest < max(1, len(observations) // 15):
                warnings.append("Очень мало наблюдений в одном из условий")
        if mode == "final":
            if any("TODO" in str(value).upper() for value in (
                m.get("title", ""), paper.get("title", ""), paper.get("url", ""),
                research.get("hypothesis", ""), research.get("extension", ""),
            )):
                errors.append("Заполните поля TODO в названии, статье, гипотезе и расширении")
            if any("TODO" in str(v).upper() for model in models if isinstance(model, dict)
                   for v in (model.get("id", ""), model.get("backend", ""), model.get("version", ""))):
                errors.append("Заполните точное название, backend и версию исследуемой модели")
            if m.get("stage") != "final":
                errors.append("stage: final отсутствует в study.yml")
            disclosure = root / "AI_USAGE.md"
            if not disclosure.is_file():
                errors.append("Отсутствует обязательная декларация AI_USAGE.md")
            elif "TODO" in disclosure.read_text(encoding="utf-8").upper():
                errors.append("Заполните декларацию моделей-помощников AI_USAGE.md")
            if len(observations) < MIN_OBSERVATIONS:
                errors.append(f"Нужно минимум {MIN_OBSERVATIONS} ответов; сейчас {len(observations)}")
            if any(r.get("origin") == "synthetic_demo" for r in observations):
                errors.append("Синтетические демонстрационные ответы запрещены в итоговой работе")
            if any(m.get("id") in ("demo-stub", "TODO_MODEL") or m.get("backend") == "synthetic" for m in models if isinstance(m,dict)):
                errors.append("Замените демонстрационную модель реальной в study.yml")
            if any(len(str(row.get("question", ""))) < 10 for row in cases):
                warnings.append("Есть очень короткие вопросы; проверьте содержательность выборки")
            if any(row.get("dataset_origin") == "fictional_demo" for row in cases):
                errors.append("Замените демонстрационные кейсы на собственный набор задач")
        else:
            if m.get("stage") == "demo":
                warnings.append("DEMO: синтетические ответы и маленькая выборка, итоговые баллы не начисляются")
            if len(observations) < MIN_OBSERVATIONS:
                warnings.append(f"Пока только {len(observations)} из {MIN_OBSERVATIONS} необходимых наблюдений")
        report["manifest"] = {"title": m.get("title", ""), "paper": paper,
                               "hypothesis": research.get("hypothesis", ""),
                               "findings": research.get("findings", []),
                               "limitations": research.get("limitations", ""),
                               "conditions": conditions, "models": models,
                               "evaluation": m.get("evaluation", {})}
        if not isinstance(m.get("evaluation", {}).get("entrypoint"), str):
            errors.append("Нужен evaluation.entrypoint: relative/path.py:function")
        else:
            entrypoint = m["evaluation"]["entrypoint"]
            if not re.fullmatch(r"[A-Za-z0-9_./-]+\.py:[A-Za-z_]\w*", entrypoint):
                errors.append("Недопустимый формат evaluation.entrypoint")
            else:
                file_name, func_name = entrypoint.rsplit(":", 1)
                code_path = safe_path(root, file_name)
                if not code_path.is_file():
                    errors.append("Не найден файл оценочной функции")
                else:
                    report["evaluator"] = {"path": str(code_path), "function": func_name}
        site_file = safe_path(root, m.get("site", {}).get("entrypoint", ""))
        if not site_file.is_file():
            (errors if mode == "final" else warnings).append("Не найден входной файл сайта (site.entrypoint)")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        errors.append(f"Ошибка исследовательского контракта: {exc}")
    return report, cases, observations


def run_evaluator(root: Path, path: Path, name: str, rows: list[dict], *, timeout: int = 35) -> list[dict]:
    worker = ROOT / "tools/eval_worker.py"
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    import os
    env = dict(os.environ)
    # Не передаём API-ключи в дочерний процесс.
    for k in list(env):
        if any(fragment in k.upper() for fragment in ("TOKEN", "PASSWORD", "SECRET", "API_KEY", "CREDENTIAL")):
            env.pop(k, None)
    limits = None
    if os.name == "posix":
        def limits():
            import resource
            resource.setrlimit(resource.RLIMIT_CPU, (30, 32))
            resource.setrlimit(resource.RLIMIT_AS, (768*1024*1024, 768*1024*1024))
    result = subprocess.run([sys.executable, "-I", str(worker), str(path), name], input=payload,
             text=True, capture_output=True, timeout=timeout, cwd=root,
             env=env, preexec_fn=limits)
    if result.returncode:
        raise ValueError("score() завершилась с ошибкой: " + (result.stderr or result.stdout)[-1000:])
    try:
        scored = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
    except json.JSONDecodeError as exc:
        raise ValueError("score() выводит посторонний текст; оставьте stdout для результата оценки") from exc
    if len(scored) != len(rows):
        raise ValueError(f"score() вернула {len(scored)} оценок вместо {len(rows)}")
    return scored


def aggregate(report: dict, observations: list[dict], scored: list[dict]) -> list[dict]:
    enriched = []
    buckets = {"condition": defaultdict(list), "category": defaultdict(list), "model": defaultdict(list)}
    for rec, result in zip(observations, scored):
        row = {**rec, "score": result["score"], "reason": result["reason"]}
        enriched.append(row)
        buckets["condition"][rec["condition"]].append(result["score"])
        buckets["category"][rec.get("category", "Без категории")].append(result["score"])
        buckets["model"][rec["model_id"]].append(result["score"])
    def stats(values):
        return {"n": len(values), "mean_score": round(sum(values)/len(values), 5) if values else None,
                "errors": sum(1 for x in values if x < 1)}
    report["metrics"] = {"overall": stats([x["score"] for x in scored])}
    for key, values in buckets.items():
        report["metrics"]["by_" + key] = {k: stats(v) for k,v in sorted(values.items())}
    return enriched


def validate(root: Path, mode: str, output: Path) -> dict:
    # Новый форк ещё не содержит результатов/оценщика/сайта.
    # В режиме preview это ожидаемое состояние, а не поломка workflow.
    if mode == "preview":
        try:
            m = manifest(root)
            paths = [safe_path(root, m["data"][k]) for k in ("cases", "observations", "traces")]
            if any(not file.is_file() for file in paths):
                report = make_report(mode)
                report["status"] = "INCOMPLETE"
                report["warnings"].append("Данные пока не добавлены: создайте cases, observations, traces по study.yml")
                report["warnings"].append("После добавления всех файлов начнётся полная проверка ответов и score()")
                output.mkdir(parents=True, exist_ok=True)
                (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
                print("[INCOMPLETE] Это стартовый шаблон; данных ещё нет. Итоговая проверка не пройдёт.")
                return report
        except (KeyError, ValueError, TypeError, OSError) as exc:
            # Неправильный study.yml не замаскируем как незаполненный шаблон.
            pass
    report, cases, observations = check_data(root, mode)
    scores = []
    if observations and report.get("evaluator") and not any("Несогласованные входы" in x for x in report["errors"]):
        ev = report["evaluator"]
        try:
            scored = run_evaluator(root, Path(ev["path"]), ev["function"], observations)
            # Небольшая проверка, что score() реагирует на содержание ответа.
            controls = []
            for row in observations[:8]:
                expected = row.get("expected")
                positive = {**row, "answer": expected[0] if isinstance(expected, list) else expected}
                negative = {**row, "answer": "__WRONG_ANSWER_8273__"}
                if isinstance(positive["answer"], str):
                    controls.extend((positive, negative))
            if controls:
                checks = run_evaluator(root, Path(ev["path"]), ev["function"], controls)
                if not any(checks[i]["score"] > checks[i+1]["score"] for i in range(0,len(checks),2)):
                    report["warnings"].append("score() не различила эталон и заведомо иной ответ на контрольных примерах; проверьте правило оценки")
            scores = aggregate(report, observations, scored)
        except (ValueError, subprocess.TimeoutExpired, OSError) as exc:
            report["errors"].append(f"Ошибка выполнения score(): {exc}")
    report["status"] = "FAIL" if report["errors"] else ("DEMO" if mode == "preview" and report.get("statistics", {}).get("synthetic_count", 0) else "PREVIEW" if mode == "preview" else "PASS")
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if scores:
        from tools.common import write_jsonl
        write_jsonl(output / "scored.jsonl", scores)
    print(f"[{report['status']}] {report['statistics'].get('observations_total',0)} observations, "
          f"{report['statistics'].get('unique_cases',0)} cases")
    for item in report["errors"]:
        print("[FAIL] " + item)
    for item in report["warnings"]:
        print("[WARN] " + item)
    if report["metrics"]:
        print("[METRICS]", json.dumps(report["metrics"]["by_condition"], ensure_ascii=False))
    return report


def resolve_mode(study: dict) -> str:
    stage = study.get("stage", "draft")
    if stage not in ("draft", "final"):
        raise ValueError(f"stage в study.yml должен быть draft или final, получено: {stage!r}")
    return "final" if stage == "final" else "preview"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("auto", "preview", "final"), default="auto")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=Path("build"))
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output if args.output.is_absolute() else root / args.output
    mode = args.mode
    if mode == "auto":
        try:
            mode = resolve_mode(manifest(root))
        except (ValueError, KeyError, TypeError, OSError) as exc:
            print(f"[FAIL] Невозможно определить режим из study.yml: {exc}")
            raise SystemExit(1)
        print(f"[MODE] validation: {mode}")
    result = validate(root, mode, output)
    raise SystemExit(1 if result["errors"] else 0)


if __name__ == "__main__":
    main()
