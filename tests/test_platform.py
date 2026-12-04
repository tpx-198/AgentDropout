import copy
from email.message import Message
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from httpx import ReadError, Request, Response
from langchain_openai.chat_models.base import OpenAIConnectionError, OpenAIModelNotFoundError, OpenAITimeoutError
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage

from ad_l.models import ModelAdapter, ModelSettings, create_model
from ad_l.platform_service import PlatformService, SettingsStore, default_config
from ad_l.roles import PROMPTS, create_team
from ad_l.topology import load_policy
from platform_server import make_handler


class PlatformTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        for dataset in ('gsm8k', 'aqua', 'svamp', 'multiarith'):
            directory = self.root / 'data' / dataset
            directory.mkdir(parents=True)
            for split in ('train', 'test'):
                rows = []
                for index in range(4):
                    row = {'id': f'{dataset}:{split}:{index}', 'dataset': dataset, 'split': split,
                           'question': f'{dataset} {split} question {index}: 3 + 2?', 'target': '5', 'answer_type': 'numeric'}
                    if dataset == 'aqua':
                        row.update(answer_type='choice', target='A', choices=['five', 'six'])
                    rows.append(row)
                (directory / f'{split}.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
        self.service = PlatformService(self.root)
        self.config = default_config()
        self.config['training'].update(limit=2, steps=2, batch_size=2)
        self.config['evaluation'].update(limit=2)

    def tearDown(self):
        if self.service.active:
            self.service.cancel(self.service.active)
            self.wait_for_idle()
        self.temporary.cleanup()

    def wait_for_idle(self):
        deadline = time.monotonic() + 20
        while self.service.active is not None and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertIsNone(self.service.active, 'background job did not finish')

    def test_settings_persist_keys_privately_and_support_clear(self):
        public = self.service.store.save(self.config, {'agent_1': 'private-test-credential'})
        self.assertTrue(public['key_present']['agent_1'])
        self.assertNotIn('private-test-credential', json.dumps(public))
        if os.name == 'posix':
            self.assertEqual(os.stat(self.service.store.path).st_mode & 0o777, 0o600)
        reopened = SettingsStore(self.service.store.path)
        self.assertTrue(reopened.public()['key_present']['agent_1'])
        public = reopened.save(self.config, clear_keys=['agent_1'])
        self.assertFalse(public['key_present']['agent_1'])
        with self.assertRaises(ValueError):
            reopened.save(self.config, {'final': 'bad\nvalue'})

    def test_training_then_paired_evaluation_uses_heldout_samples_and_freezes_weights(self):
        self.service.store.save(self.config)
        job = self.service.submit('train', self.config)
        self.wait_for_idle()
        result = self.service.public_job(job['id'])
        self.assertEqual(result['status'], 'completed', result['message'])
        self.assertEqual(result['completed_steps'], 2)
        self.assertEqual(result['summary']['model_calls'], 60)
        self.assertIsNone(result['summary']['accuracy'])
        self.assertEqual(result['summary']['real_api_calls'], 0)
        self.assertTrue(all(row['group'] == 'training' for row in result['rows']))
        identity = f"job:{job['id']}"
        config = copy.deepcopy(self.config)
        config['evaluation']['checkpoint'] = identity
        checkpoint = self.service._checkpoint(identity)
        before = checkpoint.read_bytes()
        job = self.service.submit('evaluate', config)
        self.wait_for_idle()
        result = self.service.public_job(job['id'])
        self.assertEqual(result['status'], 'completed', result['message'])
        self.assertEqual(result['progress'], 16)
        self.assertEqual(checkpoint.read_bytes(), before)
        rows = self.service.export(job['id'])['details']['rows']
        baseline = [row['sample_id'] for row in rows if row['group'] == 'baseline']
        trained = [row['sample_id'] for row in rows if row['group'] == 'trained']
        self.assertEqual(baseline, trained)
        self.assertTrue(all(row['split'] == 'test' for row in rows))
        self.assertEqual(result['summary']['trained']['attempted'], 8)

    def test_task_routing_trains_from_paired_rollouts_and_is_used_with_matching_models(self):
        self.config['topology'].update(topology='chain', temporal='none', density=0.1, layers=4)
        self.config['evaluation'].update(datasets=['gsm8k'], limit=2, mode='fixed', threshold=0.99)
        self.config['training'].update(datasets=['gsm8k'], steps=2, batch_size=2)
        self.config['models'] = {node: {**spec, 'backend': 'openai', 'model': 'routing-stub'}
                                 for node, spec in self.config['models'].items()}
        keys = dict.fromkeys(self.config['models'], 'test-key')
        self.config = self.service.store.save(self.config, keys)['config']
        self.assertNotIn('topology', self.config['topology'])
        self.assertNotIn('temporal', self.config['topology'])
        self.assertNotIn('mode', self.config['evaluation'])

        def factory(settings, **kwargs):
            return ModelAdapter(FakeListChatModel(responses=['The answer is 5']), settings)

        def invoke(adapter, messages):
            return AIMessage(content='The answer is 5',
                             usage_metadata={'input_tokens': 3, 'output_tokens': 1, 'total_tokens': 4})

        with patch('ad_l.platform_service.create_model', side_effect=factory), \
                patch.object(ModelAdapter, 'invoke', autospec=True, side_effect=invoke):
            training = self.service.submit('train', self.config, allow_real_api=True)
            self.wait_for_idle()
            identity = f"job:{training['id']}"
            _, metadata = load_policy(self.service._checkpoint(identity))
            self.assertEqual(metadata['task_router']['models']['policy']['samples'], 4)
            self.assertEqual(metadata['task_router']['models']['compact']['samples'], 2)
            self.assertIsNotNone(metadata['task_router']['models']['compact']['cost'])
            for step in metadata['history']:
                for first, second in zip(step['episodes'][::2], step['episodes'][1::2]):
                    self.assertEqual(first['sample_id'], second['sample_id'])
                    self.assertNotEqual(first['routing']['route'], second['routing']['route'])

            self.config['evaluation']['checkpoint'] = identity
            evaluation = self.service.submit('evaluate', self.config, allow_real_api=True)
            self.wait_for_idle()
            rows = self.service.export(evaluation['id'])['details']['rows']
            self.assertEqual([row['routing']['source'] for row in rows], ['task_rules'] * 2 + ['learned'] * 2)
            for row in rows:
                expected = 1 + sum(len(round_graph['active']) for round_graph in row['execution']['rounds'])
                self.assertEqual(row['result']['real_api_calls'], expected)

            self.config['models']['agent_1']['model'] = 'different-stub'
            evaluation = self.service.submit('evaluate', self.config, allow_real_api=True)
            self.wait_for_idle()
            rows = self.service.export(evaluation['id'])['details']['rows']
            self.assertTrue(all(row['routing']['source'] == 'task_rules' for row in rows))

    def test_paired_evaluation_continues_after_transport_errors_and_scores_matched_samples(self):
        self.config['training'].update(datasets=['gsm8k'], steps=1, batch_size=1)
        training = self.service.submit('train', self.config)
        self.wait_for_idle()
        self.assertEqual(self.service.public_job(training['id'])['status'], 'completed')
        self.config['evaluation'].update(datasets=['gsm8k'], limit=3, checkpoint=f"job:{training['id']}")
        self.config['models']['agent_1'].update(backend='openai', model='test-model', timeout=180)
        self.service.store.save(self.config, {'agent_1': 'stub-key'})

        request = Request('POST', 'https://example.com/v1/chat/completions')
        disconnect = OpenAIConnectionError(message='private-provider-message', request=request)
        disconnect.__cause__ = ReadError('private-transport-message', request=request)
        missing = OpenAIModelNotFoundError('private-model-error', response=Response(404, request=request), body=None)
        answer = AIMessage(content='The answer is 5')
        settings = ModelSettings(backend='openai', model='test-model', timeout=180)
        real_stub = ModelAdapter(FakeListChatModel(responses=['The answer is 5']), settings)

        def model_factory(settings, **kwargs):
            return real_stub if settings.backend == 'openai' else create_model(settings, **kwargs)

        cases = (
            (True, 2, [disconnect], 'completed', 13, 'baseline'),
            (True, 2, [disconnect, disconnect], 'completed_with_errors', 12, 'baseline'),
            (False, 2, [disconnect], 'completed_with_errors', 11, 'baseline'),
            (True, 8, [disconnect, disconnect], 'completed_with_errors', 12, 'trained'),
            (True, 2, [missing], 'failed', 3, 'baseline'),
        )
        for retry, successes_before_error, errors, status, expected_calls, error_group in cases:
            with self.subTest(retry=retry, status=status, group=error_group):
                if retry:
                    self.config['evaluation'].pop('retry_transient', None)
                else:
                    self.config['evaluation']['retry_transient'] = False
                plan = self.service.plan(self.config, 'evaluate')
                self.assertEqual(plan['real_api_calls'], 12)
                self.assertEqual(plan['real_api_attempt_limit'], 24 if retry else 12)
                attempts = [*([answer] * successes_before_error), *errors, *([answer] * 12)]
                with patch('ad_l.platform_service.create_model', side_effect=model_factory), \
                        patch.object(real_stub, 'invoke', side_effect=attempts) as invoke:
                    job = self.service.submit('evaluate', self.config, allow_real_api=True)
                    self.wait_for_idle()
                record = self.service.export(job['id'])
                summary = record['summary']
                self.assertEqual(summary['status'], status, summary['message'])
                self.assertNotIn('private-', json.dumps(record))
                self.assertEqual(invoke.call_count, expected_calls)
                rows = record['details']['rows']
                baseline = [row for row in rows if row['group'] == 'baseline']
                trained = [row for row in rows if row['group'] == 'trained']
                self.assertTrue(baseline[0]['correct'])
                failed_call = next(call for row in rows if row['group'] == error_group
                                   for call in row['result']['trace'] if 'attempt_errors' in call)
                self.assertEqual(len(failed_call['attempt_errors']), len(errors))
                if errors[0] is disconnect:
                    self.assertEqual(failed_call['attempt_errors'][0]['cause_types'], ['ReadError'])
                else:
                    self.assertEqual(failed_call['attempt_errors'][0]['http_status'], 404)
                if retry and errors[0] is disconnect:
                    calls = invoke.call_args_list
                    self.assertEqual(calls[successes_before_error], calls[successes_before_error + 1])
                if status == 'failed':
                    self.assertEqual(trained, [])
                    self.assertIn('初始拓扑组', summary['message'])
                    self.assertIn('接口找不到该模型', summary['message'])
                else:
                    self.assertEqual([row['sample_id'] for row in baseline], [row['sample_id'] for row in trained])
                    self.assertEqual(len(baseline), 3)
                    self.assertTrue(all(group[-1]['correct'] for group in (baseline, trained)))
                    for group in summary['summary'].values():
                        self.assertEqual(group['scored'], 3 if status == 'completed' else 2)
                        self.assertEqual(group['diagnostic_ratio'], 1.0)
                    if status == 'completed_with_errors':
                        self.assertIn('两组均完成 2 / 3 题', summary['message'])

    def test_import_preserves_manually_selected_team_size(self):
        path = self.root / "configs" / "agents.json"
        path.parent.mkdir()
        path.write_text(json.dumps({agent.node_id: {"backend": "mock", "model": "imported"}
                                    for agent in create_team()}))
        for count in (2, 8):
            with self.subTest(count=count):
                config = copy.deepcopy(self.config)
                team = create_team(count)
                config["topology"]["agents"] = count
                config["roles"] = ["Inspector"] * (count - 1)
                config["role_prompts"] = {"agent_1": {"instructions": "Check constraints."},
                                          "final": {"name": "Reviewer"}}
                config["models"] = {agent.node_id: copy.deepcopy(self.config["models"]["agent_1"])
                                    for agent in team}
                config["evaluation"].update(datasets=["gsm8k"], limit=1)
                self.service.store.save(config)

                imported = self.service.import_local_config()["config"]
                self.assertEqual(imported["topology"]["agents"], count)
                self.assertEqual(imported["roles"], config["roles"])
                self.assertEqual(imported["role_prompts"], config["role_prompts"])
                self.assertEqual(set(imported["models"]), set(config["models"]))
                self.assertEqual(imported["models"]["agent_1"]["model"], "imported")
                self.assertEqual(imported["models"]["final"]["model"], "imported")
                if count == 8:
                    self.assertEqual(imported["models"]["agent_7"], config["models"]["agent_7"])
                self.assertEqual(self.service.plan(imported, "evaluate")["model_calls"], 2 * (count - 1) + 1)

    def test_evaluation_blocks_prompt_overlap_outside_sampled_questions(self):
        self.config['evaluation'].update(datasets=['aqua'], limit=1)
        plan = self.service.plan(self.config, 'evaluate')
        self.assertNotIn('aqua:test:0', plan['sample_ids'])

        decision = {**PROMPTS['decision'], 'few_shot': 'Q: AQUA  TEST\nquestion 0: 3 + 2?\nA: A'}
        with patch.dict(PROMPTS, {'decision': decision}):
            with self.assertRaisesRegex(ValueError, r'FinalRefer \(few_shot\): aqua:test:0'):
                self.service.submit('evaluate', self.config)
        for node in ('agent_2', 'final'):
            with self.subTest(node=node):
                self.config['role_prompts'] = {node: {'instructions': decision['few_shot']}}
                with self.assertRaisesRegex(ValueError, rf'{node} \(instructions\): aqua:test:0'):
                    self.service.submit('evaluate', self.config)
        self.assertEqual(self.service.history(), [])

    def test_custom_roles_round_trip_through_settings_training_and_evaluation(self):
        prompts = {'agent_1': {'name': '证据核验员', 'instructions': 'Check the claims against the given evidence.'},
                   'final': {'name': '结论编辑', 'instructions': 'Report the best-supported conclusion.'}}
        self.config['role_prompts'] = prompts
        self.config['training'].update(datasets=['gsm8k'], steps=1, batch_size=1)
        self.config['evaluation'].update(datasets=['aqua'], limit=1)
        saved = self.request('/api/config', body={'config': self.config})
        self.assertEqual(saved['body']['config']['role_prompts'], prompts)
        boot = self.request('/api/bootstrap')['body']
        self.assertEqual(boot['config']['role_prompts'], prompts)
        self.assertEqual(boot['role_examples']['FinalRefer'], PROMPTS['decision']['system'])
        self.assertEqual(SettingsStore(self.service.store.path).public()['config']['role_prompts'], prompts)

        job = self.service.submit('train', saved['body']['config'])
        self.wait_for_idle()
        identity = f"job:{job['id']}"
        settings = self.request('/api/checkpoint-settings', body={'checkpoint': identity})
        self.assertEqual(settings['body']['role_prompts'], prompts)
        training = self.service.export(job['id'])['details']['rows'][0]
        training_calls = {call['node_id']: call for call in training['result']['trace']}
        self.assertEqual(training_calls['agent_1']['messages'][0]['content'], prompts['agent_1']['instructions'])
        self.assertIn('The answer is <number>', training_calls['final']['messages'][0]['content'])
        self.assertTrue(training['correct'])

        self.config['evaluation']['checkpoint'] = identity
        self.config['models']['final']['mock_response'] = 'The answer is A'
        job = self.service.submit('evaluate', self.config)
        self.wait_for_idle()
        rows = self.service.export(job['id'])['details']['rows']
        self.assertEqual({row['group'] for row in rows}, {'baseline', 'trained'})
        for row in rows:
            self.assertTrue(row['correct'])
            for call in row['result']['trace']:
                node = call['node_id']
                if node in prompts:
                    self.assertEqual(call['role'], prompts[node]['name'])
                    self.assertTrue(call['messages'][0]['content'].startswith(prompts[node]['instructions']))
                    default = PROMPTS['decision'] if node == 'final' else PROMPTS['roles']['Math Solver']
                    self.assertNotIn(default['few_shot'], call['messages'][1]['content'])
                if node == 'final':
                    self.assertIn('using one letter', call['messages'][0]['content'])

    def test_role_config_rejects_unknown_nodes_and_uses_defaults_for_older_settings(self):
        del self.config['role_prompts']
        self.assertEqual(self.service.store.save(self.config)['config']['role_prompts'], {})
        for prompts in ({'agent_5': {'instructions': 'Check constraints.'}}, {'final': {'instructions': 42}}):
            with self.subTest(prompts=prompts):
                self.config['role_prompts'] = prompts
                result = self.request('/api/config', body={'config': self.config})
                self.assertEqual(result['status'], 400)

    def test_node_pruning_produces_a_checkpoint_and_reduces_paired_call_budget(self):
        self.config["training"].update(datasets=["gsm8k"], steps=1, batch_size=1,
                                       node_prune_count=1, prune_rate=0)
        self.config["evaluation"].update(datasets=["gsm8k"], limit=1)
        training = self.service.submit("train", self.config)
        self.wait_for_idle()
        self.assertEqual(self.service.public_job(training["id"])["summary"]["model_calls"], 12)
        self.config["evaluation"]["checkpoint"] = f"job:{training['id']}"
        budget = self.service.evaluation_budget(self.config)
        self.assertEqual(sum(budget["calls_by_agent"].values()), 7)
        plan = self.service.plan(self.config, "evaluate")
        self.assertEqual(plan["calls_by_group"], {"baseline": 9, "trained": 7})
        job = self.service.submit("evaluate", self.config)
        self.wait_for_idle()
        result = self.service.public_job(job["id"])
        self.assertEqual(result["status"], "completed")
        for group, calls in plan["calls_by_group"].items():
            self.assertEqual(result["summary"][group]["model_calls"], calls)

    def test_evaluation_prunes_an_inactive_real_backend_before_credentials_are_required(self):
        self.config["topology"]["rounds"] = 1
        self.config["training"].update(datasets=["gsm8k"], steps=1, batch_size=1, node_prune_count=1, lr=1e-4)
        for spec in self.config["models"].values():
            spec["mock_response"] = "The answer is 0"
        training = self.service.submit("train", self.config)
        self.wait_for_idle()
        self.config["evaluation"].update(datasets=["gsm8k"], limit=1, compare=False, checkpoint=f"job:{training['id']}")
        calls = self.service.evaluation_budget(self.config)["calls_by_agent"]
        inactive = next(node for node, count in calls.items() if count == 0)
        self.config["models"][inactive].update(backend="openai", model="requires-credentials")
        plan = self.service.plan(self.config, "evaluate")
        self.assertEqual(plan["calls_by_agent"][inactive], 0)
        self.assertEqual(plan["real_api_calls"], 0)
        job = self.service.submit("evaluate", self.config)
        self.wait_for_idle()
        result = self.service.public_job(job["id"])
        self.assertEqual(result["status"], "completed", result["message"])
        self.assertEqual(result["summary"]["current"]["model_calls"], 4)

    def test_aptbench_runs_as_evaluation_only_with_task_specific_prompts(self):
        dataset = 'aptbench_dr'
        directory = self.root / 'data' / dataset
        directory.mkdir()
        rows = [
            {'id': 'aptbench_dr:choice', 'dataset': dataset, 'split': 'test',
             'question': 'Select supported statements.', 'answer_type': 'multi_choice',
             'choices': ['one', 'two', 'three', 'four'], 'target': 'B,D'},
            {'id': 'aptbench_dr:text', 'dataset': dataset, 'split': 'test',
             'question': 'Give the concise research result.', 'answer_type': 'text', 'target': 'PRIVATE_TEXT_RESULT'},
        ]
        (directory / 'test.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
        self.assertIn({'name': dataset, 'splits': {'test': 2}}, self.service.dataset_catalog())
        self.config['evaluation'].update(datasets=[dataset], limit=2)
        self.assertEqual(self.service.plan(self.config, 'evaluate')['model_calls'], 18)

        def respond(adapter, messages):
            system = messages[0].content
            if not system.startswith('Select or produce'):
                return AIMessage(content='I reviewed the evidence.')
            if 'comma-separated' in system:
                return AIMessage(content='The answer is D, B')
            return AIMessage(content='The answer is PRIVATE_TEXT_RESULT')

        with patch.object(ModelAdapter, 'invoke', respond):
            job = self.service.submit('evaluate', self.config)
            self.wait_for_idle()
        result = self.service.export(job['id'])
        self.assertEqual(result['summary']['status'], 'completed')
        for row in result['details']['rows']:
            self.assertTrue(row['correct'])
            for call in row['result']['trace']:
                self.assertNotIn('PRIVATE_TEXT_RESULT', str(call['messages']))
                self.assertIn('supplied context', call['messages'][0]['content'])
                original = PROMPTS['decision'] if call['node_id'] == 'final' else PROMPTS['roles'][call['role']]
                if original['few_shot']:
                    self.assertNotIn(original['few_shot'].strip(), call['messages'][-1]['content'])

        self.config['training']['datasets'] = [dataset]
        with self.assertRaisesRegex(ValueError, '有效数据集'):
            self.service.plan(self.config, 'train')

    def test_cancel_stops_between_calls_and_blocks_concurrent_jobs(self):
        entered, release = threading.Event(), threading.Event()
        original = ModelAdapter.invoke

        def slow(adapter, messages):
            entered.set()
            release.wait(5)
            return original(adapter, messages)

        with patch.object(ModelAdapter, 'invoke', slow):
            job = self.service.submit('train', self.config)
            self.assertTrue(entered.wait(5))
            with self.assertRaisesRegex(ValueError, '已有任务'):
                self.service.submit('evaluate', self.config)
            self.service.cancel(job['id'])
            release.set()
            self.wait_for_idle()
        result = self.service.public_job(job['id'])
        self.assertEqual(result['status'], 'cancelled')
        self.assertEqual(result['completed_steps'], 0)
        self.assertEqual(result['summary']['model_calls'], 1)
        self.assertEqual(self.service.checkpoints(), [])

    def test_explicit_api_keys_are_injected_without_environment_mutation_or_export(self):
        self.config['models']['agent_1'].update(backend='deepseek', model='fake-live-model', base_url='https://example.com/v1')
        self.config['evaluation'].update(datasets=['gsm8k'], limit=1)
        self.service.store.save(self.config, {'agent_1': 'private-live-stub-key'})
        with self.assertRaisesRegex(ValueError, '勾选'):
            self.service.submit('evaluate', self.config)
        environment = dict(os.environ)
        seen = []

        def factory(settings, **options):
            seen.append(options.get('api_key'))
            return ModelAdapter(FakeListChatModel(responses=['The answer is 5']), settings)

        with patch('ad_l.platform_service.create_model', side_effect=factory):
            job = self.service.submit('evaluate', self.config, allow_real_api=True)
            self.wait_for_idle()
        self.assertIn('private-live-stub-key', seen)
        self.assertEqual(dict(os.environ), environment)
        record = self.service.export(job['id'])
        self.assertEqual(record['summary']['status'], 'completed')
        self.assertEqual(record['summary']['summary']['current']['real_api_calls'], 2)
        self.assertNotIn('private-live-stub-key', json.dumps(record))

    def test_training_recovers_a_transient_timeout_and_reports_unavailable_models(self):
        self.config['training'].update(datasets=['gsm8k'], steps=1, batch_size=1)
        self.config['models']['agent_1'].update(backend='openai', model='test-model', timeout=60)
        self.service.store.save(self.config, {'agent_1': 'private-stub-key'})
        plan = self.service.plan(self.config, 'train')
        self.assertEqual(plan['real_api_calls'], 4)
        self.assertEqual(plan['real_api_attempt_limit'], 8)
        disabled = copy.deepcopy(self.config)
        disabled['training']['retry_transient'] = False
        self.assertEqual(self.service.plan(disabled, 'train')['real_api_attempt_limit'], 4)

        request = Request('POST', 'https://example.com/v1/chat/completions')
        timeout = OpenAITimeoutError(request)
        missing = OpenAIModelNotFoundError('private-response-body', response=Response(404, request=request), body=None)
        answer = AIMessage(content='The answer is 5', usage_metadata={'input_tokens': 3, 'output_tokens': 4, 'total_tokens': 7})
        for failures, status, attempts in (([timeout], 'completed', 5), ([timeout, timeout], 'failed', 2),
                                          ([missing], 'failed', 1)):
            with self.subTest(failures=failures, status=status):
                def factory(settings, **kwargs):
                    return ModelAdapter(FakeListChatModel(responses=['The answer is 5']), settings)

                with patch('ad_l.platform_service.create_model', side_effect=factory), \
                        patch('ad_l.models.ModelAdapter.invoke', side_effect=[*failures, *([answer] * 18)]):
                    job = self.service.submit('train', self.config, allow_real_api=True)
                    self.wait_for_idle()
                record = self.service.export(job['id'])
                summary = record['summary']
                self.assertEqual(summary['status'], status, summary['message'])
                self.assertEqual(summary['summary']['real_api_calls'], attempts)
                self.assertIsNone(summary['summary']['usage'])
                first_call = record['details']['rows'][0]['result']['trace'][0]
                self.assertEqual(first_call['retry_error_type'], None if failures[0] is missing else 'OpenAITimeoutError')
                if status == 'completed':
                    self.assertEqual(summary['completed_steps'], 1)
                    self.assertEqual(summary['summary']['model_calls'], 12)
                    self.assertGreater(summary['summary']['known_usage']['total_tokens'], 0)
                elif failures[0] is missing:
                    self.assertIn('接口找不到该模型', summary['message'])
                    self.assertNotIn('private-response-body', json.dumps(record))
                else:
                    self.assertIn('请求超时（配置 60 秒）', summary['message'])
                    self.assertIn('已重试一次', summary['message'])

    def test_restart_marks_an_incomplete_job_interrupted(self):
        identity = 'a' * 32
        job = {'id': identity, 'status': 'running', 'name': 'test', 'kind': 'train', 'created_at': '2026-11-16T00:00:00Z',
               'progress': 0, 'total': 1, 'summary': {}}
        self.service._persist(job)
        reopened = PlatformService(self.root)
        self.assertEqual(reopened.public_job(identity)['status'], 'interrupted')

    def request(self, path, *, body=None, origin=None, host='127.0.0.1:8765', token='test-token'):
        handler_type = make_handler(self.service, 'test-token')
        handler = handler_type.__new__(handler_type)
        handler.server = SimpleNamespace(server_port=8765)
        handler.path = path
        handler.headers = Message()
        handler.headers['Host'] = host
        if origin:
            handler.headers['Origin'] = origin
        output = io.BytesIO()
        handler.wfile = output
        response = {'headers': {}}
        handler.send_response = lambda value: response.update(status=value)
        handler.send_header = lambda name, value: response['headers'].update({name: value})
        handler.end_headers = lambda: None
        if body is not None:
            raw = json.dumps(body).encode()
            handler.rfile = io.BytesIO(raw)
            handler.headers['Content-Length'] = str(len(raw))
            handler.headers['Content-Type'] = 'application/json'
            handler.headers['X-ADL-Token'] = token
            handler.do_POST()
        else:
            handler.do_GET()
        response['body'] = json.loads(output.getvalue())
        return response

    def test_http_contract_rejects_cross_origin_and_redacts_credentials(self):
        self.service.store.save(self.config, {'final': 'secret-key-in-local-store'})
        result = self.request('/api/bootstrap')
        self.assertEqual(result['status'], 200)
        self.assertNotIn('secret-key-in-local-store', json.dumps(result))
        self.assertEqual(self.request('/api/jobs', body={}, token='wrong')['status'], 403)
        self.assertEqual(self.request('/api/config', body={'config': self.config}, origin='https://example.com')['status'], 403)
        self.assertEqual(self.request('/api/bootstrap', host='evil.example:8765')['status'], 403)
        self.assertEqual(self.request('/api/config', body={'config': self.config})['status'], 200)
        plan = self.request('/api/plan', body={'config': self.config, 'kind': 'train'})
        self.assertEqual(plan['body']['model_calls'], 72)


if __name__ == '__main__':
    unittest.main()
