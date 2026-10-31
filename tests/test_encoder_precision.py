import unittest
import jax
import jax.numpy as jnp
import numpy as np
from ogpo.networks.encoders.paligemma import GemmaTrunk, GemmaEmbedder, SigLIPViT


class EncoderPrecisionTests(unittest.TestCase):
    def test_bfloat16_gemma_carry_and_embeddings(self):
        embed = GemmaEmbedder(vocab=32, hidden=8)
        ids = jnp.array([1, 2, 3])
        params = embed.init(jax.random.key(0), ids)
        params = jax.tree.map(lambda x: x.astype(jnp.bfloat16), params)
        embedded = embed.apply(params, ids)
        self.assertEqual(embedded.dtype, jnp.bfloat16)
        trunk = GemmaTrunk(depth=2, hidden=8, num_heads=2, num_kv_heads=1,
                           head_dim=4, mlp_hidden=16, vocab=32)
        x = jnp.ones((1, 3, 8), jnp.bfloat16)
        params = trunk.init(jax.random.key(1), x.astype(jnp.float32))
        params = jax.tree.map(lambda x: x.astype(jnp.bfloat16), params)
        result = jax.jit(trunk.apply)(params, x)
        self.assertEqual(result.dtype, jnp.bfloat16)
        self.assertTrue(np.isfinite(np.asarray(result, dtype=np.float32)).all())

    def test_bfloat16_siglip(self):
        model = SigLIPViT(num_classes=8, patch_size=(4, 4), width=8, depth=1,
                          mlp_dim=16, num_heads=2, posemb='learn', pool_type='none',
                          scan=True, dtype_mm='bfloat16')
        x = jnp.ones((1, 8, 8, 3), jnp.float32)
        params = model.init(jax.random.key(2), x)
        params = jax.tree.map(lambda x: x.astype(jnp.bfloat16), params)
        result = jax.jit(model.apply)(params, x)
        self.assertEqual(result.dtype, jnp.bfloat16)
        self.assertTrue(np.isfinite(np.asarray(result, dtype=np.float32)).all())

if __name__ == '__main__':
    unittest.main()
