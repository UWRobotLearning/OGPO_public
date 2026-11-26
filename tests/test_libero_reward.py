import unittest
import numpy as np
from envs.libero_utils import LiberoEnv

class Client:
    def __init__(self, prediction=(.7,.8)):
        self.prediction=prediction
        self.calls=[]
    def predict(self, frames, task):
        self.calls.append((frames,task))
        return np.array([self.prediction])

class RewardTests(unittest.TestCase):
    def env(self, evaluation=False, reward='robometer'):
        env=LiberoEnv.__new__(LiberoEnv)
        env.evaluation=evaluation
        env.cfg={'reward':reward,'prompt':'close drawer','max_frames':8}
        env.reward_client=Client()
        env.reward_history=[np.zeros((2,2,3),np.uint8)]
        env.connection=type('Pipe',(),{'send':lambda *a:None})()
        env.receive=lambda:dict(sparse=1,terminated=True,truncated=False)
        def convert(result):
            env.last_image=np.ones((2,2,3),np.uint8)
            return {'state':np.zeros(8)}
        env.convert=convert
        return env
    def test_training_does_not_use_oracle_reward_or_success_buffer_label(self):
        env=self.env();env.reward_client=Client((.2,.1))
        _,reward,terminated,_,info=env.step(np.zeros(7))
        self.assertAlmostEqual(reward,-.8)
        self.assertTrue(terminated)
        self.assertEqual(info['success'],1)
        self.assertEqual(info['training_success'],0)
        frames=env.reward_client.calls[0][0][0]
        self.assertEqual(frames.shape,(2,2,2,3))
        self.assertTrue((frames[-1]==1).all())
    def test_evaluation_uses_oracle_without_model_call(self):
        env=self.env(evaluation=True)
        self.assertEqual(env.step(np.zeros(7))[1],0)
        self.assertEqual(env.reward_client.calls,[])
    def test_sparse_unchanged(self):
        env=self.env(reward='sparse_minus_one')
        self.assertEqual(env.step(np.zeros(7))[1],0)
        self.assertEqual(env.reward_client.calls,[])
    def test_svm_stores_outcome_and_does_not_call_robometer(self):
        env=self.env(reward='svm')
        self.assertEqual(env.step(np.zeros(7))[1],1)
        self.assertEqual(env.reward_client.calls,[])
        env.receive=lambda:dict(sparse=0,terminated=False,truncated=False)
        self.assertEqual(env.step(np.zeros(7))[1],0)

    def test_invalid_model_output_is_fatal(self):
        env=self.env();env.reward_client=Client((np.nan,.5))
        with self.assertRaises(ValueError):env.step(np.zeros(7))

if __name__=='__main__':unittest.main()
