"""CPU inference for F32 GPT-2 GGUF files with one token per byte."""
import hashlib
import io
import math
from pathlib import Path
import struct

import numpy as np


def _load(data):
    stream = io.BytesIO(data)

    def scalar(code):
        size = struct.calcsize('<' + code)
        return struct.unpack('<' + code, stream.read(size))[0]

    def text():
        size = scalar('Q')
        if size > len(data) - stream.tell():
            raise ValueError('Truncated GGUF string')
        return stream.read(size).decode('utf-8')

    def value(kind):
        if kind == 8:
            return text()
        if kind == 9:
            item, count = scalar('I'), scalar('Q')
            if item == 9 or count > 65536:
                raise ValueError('Unsupported GGUF array')
            return [value(item) for _ in range(count)]
        return scalar('BbHhIif?xxQqd'[kind])

    if stream.read(4) != b'GGUF' or scalar('I') != 3:
        raise ValueError('Expected a little-endian GGUF v3 file')
    count, fields = scalar('Q'), scalar('Q')
    if not 1 <= count <= 4096 or not 1 <= fields <= 4096:
        raise ValueError('Unsupported GGUF header size')
    meta = {}
    for _ in range(fields):
        key = text()
        if key in meta:
            raise ValueError('Duplicate GGUF metadata')
        meta[key] = value(scalar('I'))
    alignment = meta.get('general.alignment', 32)
    if type(alignment) is not int or alignment < 1 or alignment & (alignment - 1):
        raise ValueError('Invalid GGUF alignment')
    spans = {}
    for _ in range(count):
        name, rank = text(), scalar('I')
        if name in spans or rank not in (1, 2):
            raise ValueError('Expected unique vector and matrix tensors')
        shape = tuple(scalar('Q') for _ in range(rank))[::-1]
        if scalar('I') != 0:
            raise ValueError('Only F32 tensors are supported')
        offset = scalar('Q')
        if not all(shape) or offset % alignment:
            raise ValueError('Invalid tensor size or offset')
        spans[name] = (offset, shape)
    base = ((stream.tell() + alignment - 1) // alignment) * alignment
    tensors = {}
    end = 0
    for name, (offset, shape) in sorted(spans.items(), key=lambda pair: pair[1][0]):
        if offset < end:
            raise ValueError('Overlapping tensor data')
        end = offset + 4 * math.prod(shape)
        if base + end > len(data):
            raise ValueError('Truncated tensor data')
        tensors[name] = np.ndarray(shape, dtype='<f4', buffer=data, offset=base + offset)
    return meta, tensors


def _byte_labels():
    extra = iter(range(256, 324))
    return [chr(i if 33 <= i <= 126 or 161 <= i <= 172 or i >= 174 else next(extra))
            for i in range(256)]


class ByteModel:
    """One generation stream. Input IDs are literal bytes, with no special tokens."""

    def __init__(self, path: Path):
        data = path.read_bytes()
        self.sha256 = hashlib.sha256(data).hexdigest()
        try:
            meta, self.w = _load(data)
            self._validate(meta)
        except (KeyError, IndexError, struct.error, TypeError, OverflowError) as exc:
            raise ValueError('Incomplete or unsupported GPT-2 GGUF') from exc
        self.parameters = sum(t.size for t in self.w.values())
        self._cache = np.empty((self.depth, 2, self.heads, self.context, self.dim), np.float32)
        self.reset()

    def _validate(self, m):
        if (m['general.architecture'] != 'gpt2' or m['tokenizer.ggml.model'] != 'gpt2'
                or m['tokenizer.ggml.tokens'] != _byte_labels()
                or m.get('tokenizer.ggml.merges') or m.get('tokenizer.ggml.add_bos_token')
                or m.get('tokenizer.ggml.add_eos_token')):
            raise ValueError('Expected GPT-2 with byte IDs 0 to 255 and no merges or added tokens')
        self.context, self.depth = m['gpt2.context_length'], m['gpt2.block_count']
        self.heads = m['gpt2.attention.head_count']
        self.eps = m['gpt2.attention.layer_norm_epsilon']
        d, f = m['gpt2.embedding_length'], m['gpt2.feed_forward_length']
        if (not all(type(n) is int and n > 0 for n in (self.depth, self.context, self.heads, d, f))
                or d % self.heads or not 0 < self.eps < 1 or self.depth > 340
                or self.depth * self.context * d > 2**27 or self.heads * self.context**2 > 2**26):
            raise ValueError('Invalid or oversized CPU model dimensions')
        self.dim = d // self.heads
        expected = {'token_embd.weight': (256, d), 'position_embd.weight': (self.context, d),
                    'output_norm.weight': (d,), 'output_norm.bias': (d,), 'output.weight': (256, d)}
        for i in range(self.depth):
            for name, shape in [('attn_norm', (d,)), ('attn_qkv', (3*d, d)), ('attn_output', (d, d)),
                                ('ffn_norm', (d,)), ('ffn_up', (f, d)), ('ffn_down', (d, f))]:
                base = f'blk.{i}.{name}'
                expected[base + '.weight'] = shape
                expected[base + '.bias'] = shape[:1]
        if expected != {k: v.shape for k, v in self.w.items()}:
            raise ValueError('Unexpected GPT-2 tensor names or shapes')

    def reset(self):
        self._prefix = b''

    def _norm(self, x, name):
        y = x - x.mean(-1, keepdims=True)
        y /= np.sqrt((y*y).mean(-1, keepdims=True) + self.eps)
        return y * self.w[name + '.weight'] + self.w[name + '.bias']

    def _linear(self, x, name):
        return x @ self.w[name + '.weight'].T + self.w[name + '.bias']

    def logits(self, ids: list[int]) -> np.ndarray:
        window = bytes(ids[-self.context:])
        n = len(window)
        if not n:
            raise ValueError('Empty context')
        # A shifted window must recompute learned positions from zero.
        start = len(self._prefix) if window[:-1] == self._prefix else 0
        self.reset()
        tokens = np.frombuffer(window, dtype=np.uint8)
        x = self.w['token_embd.weight'][tokens[start:]] + self.w['position_embd.weight'][start:n]
        future = np.triu_indices(n, 1) if not start else None
        for i in range(self.depth):
            b = f'blk.{i}.'
            qkv = self._linear(self._norm(x, b + 'attn_norm'), b + 'attn_qkv')
            q, k, v = qkv.reshape(n-start, 3, self.heads, self.dim).transpose(1, 2, 0, 3)
            keys, values = self._cache[i]
            keys[:, start:n] = k
            values[:, start:n] = v
            scores = q @ keys[:, :n].swapaxes(1, 2) / math.sqrt(self.dim)
            if future is not None:
                scores[:, future[0], future[1]] = -np.inf
            attn = np.exp(scores - scores.max(-1, keepdims=True))
            attn /= attn.sum(-1, keepdims=True)
            mixed = (attn @ values[:, :n]).transpose(1, 0, 2).reshape(x.shape)
            x += self._linear(mixed, b + 'attn_output')
            h = self._linear(self._norm(x, b + 'ffn_norm'), b + 'ffn_up')
            h = 0.5 * h * (1 + np.tanh(math.sqrt(2/math.pi) * (h + 0.044715*h*h*h)))
            x += self._linear(h, b + 'ffn_down')
        result = self.w['output.weight'] @ self._norm(x[-1], 'output_norm')
        if not np.isfinite(result).all():
            raise ValueError('Model produced non-finite logits')
        self._prefix = window
        return result
