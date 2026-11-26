"""Тесты проверяющего инструмента: создают временные искусственные данные.

Это НЕ данные для сдачи и НЕ подтверждение реальных вызовов моделей.
"""
import json
from pathlib import Path
import tempfile
import unittest

import yaml

from tools.common import read_jsonl, write_jsonl
from tools.validate import validate


class CheckerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        # Фикстура принадлежит тестам и НЕ зависит от студенческого study.yml.
        self.write_test_manifest(stage='draft')
        (self.root / 'AI_USAGE.md').write_text('Models used for implementation: none; test fixture.', encoding='utf-8')

    def write_test_manifest(self, stage='draft'):
        """Стабильный тестовый паспорт, одинаковый для всех исследований."""
        m = {
            'schema_version': 1,
            'stage': stage,
            'title': 'Контрольный эксперимент для проверки валидатора',
            'paper': {
                'title': 'Test research paper',
                'url': 'https://arxiv.org/abs/2307.03172',
            },
            'research': {
                'hypothesis': 'Точность ответов модели меняется при изменении экспериментального условия.',
                'baseline': 'baseline',
                'extension': 'Проверка альтернативного условия experiment на контрольных примерах.',
                'limitations': 'Данные искусственные и используются только внутри автотестов.',
                'findings': [],
            },
            'models': [
                {'id': 'tiny-local-model', 'backend': 'ollama', 'version': 'test-only'}
            ],
            'conditions': [
                {'id': 'baseline', 'label': 'base'},
                {'id': 'experiment', 'label': 'exp'},
            ],
            'data': {
                'cases': 'data/cases.jsonl',
                'observations': 'data/responses.jsonl',
                'traces': 'data/traces.jsonl',
                'source': 'Контрольный набор автотестов',
                'source_url': '',
                'selection': 'Сгенерировано отдельно от студенческой работы',
            },
            'evaluation': {
                'entrypoint': 'experiments/evaluate.py:score',
                'score_name': 'Сопоставление ответа с эталоном',
            },
            'site': {'entrypoint': 'site/index.html'},
        }
        (self.root / 'study.yml').write_text(
            yaml.safe_dump(m, allow_unicode=True, sort_keys=False), encoding='utf-8'
        )

    def valid_fixture(self):
        """250 искусственных задач, 2 условия, 2 повтора: 1000 записей."""
        for d in ('data', 'site', 'experiments'):
            (self.root / d).mkdir(exist_ok=True)
        cases = []
        obs = []
        traces = []
        for i in range(250):
            question = f'Назовите точное значение придуманного контрольного кода номер {i + 1}.'
            expected = f'CODE-{i + 1}'
            case = {'case_id': f'q{i}', 'question': question, 'expected': expected, 'category': 'lookup'}
            cases.append(case)
            for c in ('baseline', 'experiment'):
                for repeat in (0, 1):
                    rid = f'{i}-{c}-{repeat}'
                    answer = expected if c == 'experiment' else 'Другая строка'
                    rec = {
                        'observation_id': rid, 'case_id': case['case_id'], 'condition': c,
                        'model_id': 'tiny-local-model', 'repeat': repeat,
                        'question': question, 'expected': expected,
                        'prompt': question, 'answer': answer, 'category': 'lookup',
                        'trace_id': 'trace-' + rid, 'origin': 'ollama'
                    }
                    obs.append(rec)
                    traces.append({'trace_id': rec['trace_id'], 'observation_id': rid,
                                   'model_id': 'tiny-local-model', 'origin': 'ollama'})
        write_jsonl(self.root / 'data/cases.jsonl', cases)
        write_jsonl(self.root / 'data/responses.jsonl', obs)
        write_jsonl(self.root / 'data/traces.jsonl', traces)
        (self.root / 'experiments/evaluate.py').write_text(
            'def score(record):\n'
            '    return {"score": float(record["answer"] == record["expected"]), "reason": "match"}\n',
            encoding='utf-8')
        (self.root / 'site/index.html').write_text('<!doctype html><title>Test fixture</title>', encoding='utf-8')
        self.write_test_manifest(stage='final')

    def check(self, mode):
        return validate(self.root, mode, self.root / 'build')

    def test_new_fork_preview_incomplete_is_not_red(self):
        report = self.check('preview')
        self.assertEqual(report['status'], 'INCOMPLETE')
        self.assertFalse(report['errors'])

    def test_new_fork_final_fails(self):
        report = self.check('final')
        self.assertEqual(report['status'], 'FAIL')

    def test_minimum_valid_fixture_and_recalculation(self):
        self.valid_fixture()
        report = self.check('final')
        self.assertEqual(report['status'], 'PASS', report['errors'])
        self.assertEqual(report['statistics']['observations_total'], 1000)
        self.assertEqual(report['statistics']['unique_cases'], 250)
        self.assertEqual(report['metrics']['by_condition']['baseline']['mean_score'], 0)
        self.assertEqual(report['metrics']['by_condition']['experiment']['mean_score'], 1)
        self.assertTrue((self.root / 'build/report.json').is_file())
        self.assertTrue((self.root / 'build/scored.jsonl').is_file())
        self.assertFalse((self.root / 'dist').exists(), 'CI не должен собирать студенческий сайт')

    def test_no_minimum_unique_cases_or_paired_cases(self):
        # 1000 наблюдений по 50 случаям: отсутствие порога 200 разных заданий.
        self.valid_fixture()
        cases_path = self.root / 'data/cases.jsonl'
        obs_path = self.root / 'data/responses.jsonl'
        traces_path = self.root / 'data/traces.jsonl'
        cases = read_jsonl(cases_path)[:50]
        old = read_jsonl(obs_path)
        template = {(r['case_id'], r['condition']): r for r in old if r['case_id'] in {c['case_id'] for c in cases}}
        obs, traces = [], []
        for case in cases:
            for condition in ('baseline', 'experiment'):
                for repeat in range(10):
                    record = dict(template[(case['case_id'], condition)])
                    record['repeat'] = repeat
                    record['observation_id'] = f"{case['case_id']}-{condition}-{repeat}"
                    record['trace_id'] = 'trace-' + record['observation_id']
                    obs.append(record)
                    traces.append({'trace_id': record['trace_id'], 'observation_id': record['observation_id'],
                                   'model_id': 'tiny-local-model', 'origin': 'ollama'})
        write_jsonl(cases_path, cases)
        write_jsonl(obs_path, obs)
        write_jsonl(traces_path, traces)
        report = self.check('final')
        self.assertEqual(report['status'], 'PASS', report['errors'])
        self.assertEqual(report['statistics']['unique_cases'], 50)
        self.assertEqual(report['statistics']['observations_total'], 1000)

    def test_fixture_is_independent_of_student_manifest(self):
        """Изменения в исследовательском паспорте не ломают тестовую фикстуру."""
        m = yaml.safe_load((self.root / 'study.yml').read_text(encoding='utf-8'))
        m['stage'] = 'final'
        m['conditions'] = [{'id': 'no_context'}, {'id': 'cot_with_context'}]
        m['models'] = [{'id': 'qwen-user', 'backend': 'local_transformers', 'version': 'user'}]
        (self.root / 'study.yml').write_text(yaml.safe_dump(m, allow_unicode=True), encoding='utf-8')
        self.valid_fixture()
        report = self.check('final')
        self.assertEqual(report['status'], 'PASS', report['errors'])

    def test_less_than_1000_still_fails(self):
        self.valid_fixture()
        for name in ('responses', 'traces'):
            path = self.root / f'data/{name}.jsonl'
            write_jsonl(path, read_jsonl(path)[:999])
        report = self.check('final')
        self.assertEqual(report['status'], 'FAIL')
        self.assertTrue(any('1000' in x for x in report['errors']))

    def test_auto_mode_stage_selection(self):
        # Проверка выбора режима для одного workflow, без студенческого сайта.
        from tools.validate import resolve_mode
        m = yaml.safe_load((self.root / 'study.yml').read_text(encoding='utf-8'))
        self.assertEqual(resolve_mode(m), 'preview')
        m['stage'] = 'final'
        self.assertEqual(resolve_mode(m), 'final')
        m['stage'] = 'invalid'
        with self.assertRaises(ValueError):
            resolve_mode(m)

    def test_duplicate_observations_fail(self):
        self.valid_fixture()
        path = self.root / 'data/responses.jsonl'
        rows = read_jsonl(path)
        rows[1]['observation_id'] = rows[0]['observation_id']
        write_jsonl(path, rows)
        self.assertEqual(self.check('final')['status'], 'FAIL')

    def test_missing_site_fails_final_only(self):
        self.valid_fixture()
        (self.root / 'site/index.html').unlink()
        self.assertEqual(self.check('final')['status'], 'FAIL')
        self.assertEqual(self.check('preview')['status'], 'PREVIEW')

    def test_synthetic_origin_fails_final(self):
        self.valid_fixture()
        path = self.root / 'data/responses.jsonl'
        rows = read_jsonl(path)
        rows[0]['origin'] = 'synthetic_demo'
        write_jsonl(path, rows)
        self.assertEqual(self.check('final')['status'], 'FAIL')


if __name__ == '__main__':
    unittest.main()
