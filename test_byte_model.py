"""Exercise a one-block F32 GGUF built entirely in a temporary directory."""
from hashlib import sha256
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from byte_model import ByteModel


def string(text):
    raw = text.encode('utf-8')
    return struct.pack('<Q', len(raw)) + raw


def strings(items):
    return struct.pack('<IIQ', 9, 8, len(items)) + b''.join(map(string, items))


def write_fixture(path: Path, *, seed=1999, context=8, merges=(), swap=False) -> Path:
    special = iter(range(256, 512))
    labels = [chr(i if 33 <= i <= 126 or 161 <= i <= 172 or i >= 174 else next(special))
              for i in range(256)]
    if swap:
        labels[0], labels[1] = labels[1], labels[0]

    metadata = {
        'general.architecture': struct.pack('<I', 8) + string('gpt2'),
        'tokenizer.ggml.model': struct.pack('<I', 8) + string('gpt2'),
        'tokenizer.ggml.tokens': strings(labels),
        'tokenizer.ggml.merges': strings(merges),
        'tokenizer.ggml.token_type': struct.pack('<IIQ', 9, 5, 256) + struct.pack('<i', 1)*256,
        'gpt2.attention.layer_norm_epsilon': struct.pack('<If', 6, 1e-5),
    }
    for key, value in [('context_length', context), ('embedding_length', 8), ('block_count', 1),
                       ('feed_forward_length', 32), ('attention.head_count', 1)]:
        metadata['gpt2.'+key] = struct.pack('<II', 4, value)

    shapes = {'token_embd.weight': (256, 8), 'position_embd.weight': (context, 8),
              'output_norm.weight': (8,), 'output_norm.bias': (8,), 'output.weight': (256, 8)}
    for name, shape in [('attn_norm', (8,)), ('attn_qkv', (24, 8)), ('attn_output', (8, 8)),
                        ('ffn_norm', (8,)), ('ffn_up', (32, 8)), ('ffn_down', (8, 32))]:
        shapes[f'blk.0.{name}.weight'] = shape
        shapes[f'blk.0.{name}.bias'] = shape[:1]

    rng = np.random.default_rng(seed)
    header = bytearray(struct.pack('<4sIQQ', b'GGUF', 3, len(shapes), len(metadata)))
    for name, field in metadata.items():
        header.extend(string(name) + field)
    data = bytearray()
    for name, shape in shapes.items():
        data.extend(bytes(-len(data) % 32))
        header.extend(string(name) + struct.pack('<I', len(shape)))
        for dimension in reversed(shape):
            header.extend(struct.pack('<Q', dimension))
        header.extend(struct.pack('<IQ', 0, len(data)))
        data.extend(rng.normal(0, .2, shape).astype('<f4').tobytes())
    path.write_bytes(header + bytes(-len(header) % 32) + data)
    return path


class ByteModelTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / 'fixture.gguf'

    def test_cache_rollover_and_reset_match_fresh_predictions(self):
        model = ByteModel(write_fixture(self.path))
        self.assertEqual(model.context, 8)
        self.assertEqual(model.parameters, 5048)
        self.assertEqual(model.sha256, sha256(self.path.read_bytes()).hexdigest())
        reference = ByteModel(self.path)
        ids = []
        for token in (0, 255, 32, 64, 128, 10, 7, 23, 191, 3):
            ids.append(token)
            reference.reset()
            actual = model.logits(ids)
            self.assertEqual(actual.shape, (256,))
            self.assertTrue(np.isfinite(actual).all())
            self.assertGreater(np.std(actual), 0)
            fresh = reference.logits(ids[-model.context:])
            np.testing.assert_allclose(actual, fresh, rtol=1e-5, atol=1e-6)
        model.reset()
        reference.reset()
        np.testing.assert_allclose(model.logits([0]), reference.logits([0]))

    def test_known_logits(self):
        # Independent float64 forward pass over the seeded F32 tensors with tanh GELU.
        expected = [0.11779552, -0.07399029, 0.09589764, 0.02117385, -0.09755192]
        model = ByteModel(write_fixture(self.path))
        np.testing.assert_allclose(model.logits([0, 255, 32])[:5], expected, atol=1e-6)

    def test_reject_merges_and_wrong_token_order(self):
        for options in ({'merges': ['a b']}, {'swap': True}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                ByteModel(write_fixture(self.path, **options))

    def test_reject_bad_magic_and_truncated_tensors(self):
        data = write_fixture(self.path).read_bytes()
        for bad in (b'XXXX'+data[4:], data[:-4]):
            self.path.write_bytes(bad)
            with self.assertRaises(ValueError):
                ByteModel(self.path)


if __name__ == '__main__':
    unittest.main()
