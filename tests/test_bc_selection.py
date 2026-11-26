import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from ogpo.runners.bc_runner import bc_selection_reason, prefer_positive_bc, prefer_interval_bc
from scripts.libero import resolve_bc_selection


class BCSelectionTests(unittest.TestCase):
    def test_positive_selection_and_fallback(self):
        self.assertFalse(prefer_positive_bc(0))
        self.assertTrue(prefer_positive_bc(.8))
        self.assertTrue(prefer_positive_bc(.6, .8))
        self.assertFalse(prefer_positive_bc(.9, .6))
        self.assertTrue(prefer_positive_bc(.5, .6))
        self.assertTrue(prefer_positive_bc(.24, .5))
        self.assertFalse(prefer_positive_bc(.04, .24))
        self.assertFalse(prefer_positive_bc(0, .6))

    def test_interval_preferred_then_smallest_positive_fallback(self):
        def select(rates):
            chosen = None
            for rate in rates:
                if prefer_interval_bc(rate, chosen):
                    chosen = rate
            return chosen
        self.assertEqual(select([0, .08, .64, .32, .28, .04]), .32)
        self.assertEqual(select([0, .64, .16, .08, .20, 0]), .08)
        self.assertEqual(select([.80, .60, 1., .72]), .60)
        self.assertIsNone(select([0, 0, 0]))
        self.assertEqual(select([.25, .5, .28]), .25)
        self.assertEqual(select([.8, .5, .32]), .5)

    def test_full_bc_budget_and_selection_in_runner(self):
        from ogpo.runners import bc_runner as runner
        class Agent:
            updates = 0
            def bc_update(self, batch):
                self.updates += 1
                return self, {}
            def compute_flow_actions(self, **kwargs): return np.zeros(1)
            def sample_actions(self, **kwargs): return np.zeros(1)
        class Dataset:
            def sample(self, *args): return {'actions': np.zeros(1)}
            def sample_sequence(self, *args, **kwargs): return {}
        class Logger:
            def log(self, *args, **kwargs): pass
        for rates, expected in [([.08,.32,.04,.48,.12,.08,.04,0,.2,.16],1000),
                                ([.8,.64,.16,.08,.12,.04,.08,0,.2,.16],3000)]:
            with self.subTest(rates=rates), tempfile.TemporaryDirectory() as tmp:
                agent = Agent(); calls = []
                def evaluate(*args, **kwargs):
                    step, episodes = args[6], args[7]
                    calls.append((step,episodes))
                    return {'success': rates[step//500-1]}
                def save(agent, directory, step):
                    Path(directory).mkdir(parents=True,exist_ok=True)
                    (Path(directory)/'params_latest.pkl').write_text(str(step))
                cfg = dict(bc_select_policy='interval_or_smallest_positive',
                           bc_select_success_min=.25,bc_select_success_max=.5,bc_select_stop=False)
                with patch.object(runner,'_run_evaluation',side_effect=evaluate), \
                     patch.object(runner,'save_agent',side_effect=save), \
                     patch.object(runner,'log_memory'), \
                     patch.object(runner.jax,'block_until_ready',side_effect=lambda a:a):
                    runner.run_bc_training(agent,Dataset(),None,None,cfg,Logger(),tmp,
                        bc_pi_steps=5000,horizon_length=4,discount=.99,batch_size=256,
                        n_eval_envs=1,eval_episodes=25,eval_interval_bc=500,
                        clip_bc=False,step_data_log_interval=0)
                self.assertEqual(agent.updates,5000)
                self.assertEqual(calls,[(step,25) for step in range(500,5001,500) for _ in range(2)])
                selected=Path(tmp)/'bc_selected'
                self.assertEqual(json.loads((selected/'selection.json').read_text())['bc_updates'],expected)
                self.assertEqual((selected/'params_latest.pkl').read_text(),str(expected))

    def test_requested_interval_and_first_eval_exception(self):
        cfg = dict(bc_select_success_min=.25, bc_select_success_max=.5,
                   bc_select_max_inclusive=True, bc_select_first_above_max=True)
        for rate in (.25, .28, .48, .5):
            self.assertIsNotNone(bc_selection_reason(rate, 2, cfg))
        self.assertIsNone(bc_selection_reason(.24, 1, cfg))
        self.assertEqual(bc_selection_reason(.8, 1, cfg), 'first evaluation above maximum')
        self.assertIsNone(bc_selection_reason(.8, 2, cfg))
        self.assertIsNone(bc_selection_reason(.5, 1, {'bc_select_success_max': .5}))

    def test_final_checkpoint_requires_final_evaluations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / 'run/logs/test'
            log.mkdir(parents=True)
            (log/'flags.json').write_text('{}')
            (log/'params_latest.pkl').write_bytes(b'final checkpoint')
            spec = root/'bc.json'
            spec.write_text(json.dumps({'output_dir': str(root/'run'),
                                        'overrides': {'training.bc_pi_steps': 5000}}))
            cfg = {'bc_selection_spec': str(spec), 'bc_checkpoint_selection': 'final'}
            for name in ('eval.csv', 'eval_sde.csv'):
                (log/name).write_text('step,success\n4500,0.0\n')
            with self.assertRaises(RuntimeError):
                resolve_bc_selection(cfg)
            for name in ('eval.csv', 'eval_sde.csv'):
                (log/name).write_text('step,success\n5000,0.04\n')
            result = resolve_bc_selection(cfg)
            self.assertEqual(result['bc_source']['bc_updates'], 5000)
            self.assertEqual(result['bc_source']['ode_success'], .04)
            self.assertEqual(result['overrides']['checkpoint.restore_bc_path'], str(log/'params_latest.pkl'))

    def test_resolve_only_selected_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = root/'bc.json'
            spec.write_text(json.dumps({'output_dir': str(root/'run')}))
            cfg = {'bc_selection_spec': str(spec)}
            with self.assertRaises(RuntimeError):
                resolve_bc_selection(cfg)
            selected = root/'run/logs/test/bc_selected'
            selected.mkdir(parents=True)
            (selected/'selection.json').write_text(json.dumps({'bc_updates': 500, 'ode_success': .32}))
            (selected/'params_latest.pkl').write_bytes(b'selected checkpoint')
            result = resolve_bc_selection(cfg)
            self.assertEqual(result['bc_source']['bc_updates'], 500)
            self.assertEqual(result['overrides']['checkpoint.restore_bc_path'], str(selected/'params_latest.pkl'))
            self.assertEqual(len(result['bc_source']['sha256']), 64)

if __name__ == '__main__':
    unittest.main()
