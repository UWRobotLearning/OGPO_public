import json
from pathlib import Path
import tempfile
import unittest
from ogpo.runners.bc_runner import bc_selection_reason, prefer_positive_bc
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
