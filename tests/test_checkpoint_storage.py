import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from ogpo.utils.main_helper import save_rolling_checkpoint


class MustNotSerialize:
    def __reduce__(self):
        raise AssertionError('Replay buffer serialization was attempted')


class CheckpointStorageTests(unittest.TestCase):
    def test_weights_only_preserves_agent_and_never_serializes_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with patch('ogpo.utils.main_helper.get_checkpoint_dir',return_value=tmp), patch.dict('os.environ',{'OGPO_SAVE_REPLAY_BUFFER':'0'}):
                save_rolling_checkpoint({'weights':[1,2]},MustNotSerialize(),10000,10000,100,'test')
                save_rolling_checkpoint({'weights':[3,4]},MustNotSerialize(),20000,20000,100,'test')
            self.assertEqual({p.name for p in root.iterdir()},{'20000_agent.pkl','20000_meta.json'})
            with (root/'20000_agent.pkl').open('rb') as stream:
                self.assertEqual(pickle.load(stream)['weights'],{'0':3,'1':4})
            self.assertFalse(json.loads((root/'20000_meta.json').read_text())['replay_buffer_saved'])

    def test_replay_opt_in_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch('ogpo.utils.main_helper.get_checkpoint_dir',return_value=tmp), patch.dict('os.environ',{'OGPO_SAVE_REPLAY_BUFFER':'1'}):
                save_rolling_checkpoint({'weight':1},{'data':[1]},10000,10000,100,'test')
            self.assertTrue((Path(tmp)/'10000_buffer.pkl').exists())

if __name__=='__main__': unittest.main()
