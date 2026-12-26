"""Exercise the local HTTP interface, sampling and replay without opening a port."""
from http.client import HTTPResponse
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import trinity
from test_byte_model import write_fixture


def request(models, path, raw=None, **changes):
    headers = {'Host': trinity.HOST, 'Connection': 'close'}
    method = 'GET' if raw is None else 'POST'
    if raw is not None:
        headers.update({
            'Origin': trinity.ORIGIN, 'Content-Type': 'application/octet-stream',
            'Content-Length': len(raw), 'X-Model': 'm1', 'X-Temperature': 0,
            'X-Seed': 1999, 'X-Top-P': .93, 'X-Bytes': 48,
        })
    headers.update(changes)
    head = f'{method} {path} HTTP/1.1\r\n'
    head += ''.join(f'{key}: {value}\r\n' for key, value in headers.items())
    client, endpoint = socket.socketpair()
    with client, endpoint:
        endpoint.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 65536)
        client.settimeout(2)
        endpoint.settimeout(2)
        client.sendall((head+'\r\n').encode()+(raw or b''))
        client.shutdown(socket.SHUT_WR)
        trinity.Window(endpoint, ('127.0.0.1', 0), SimpleNamespace(models=models))
        with HTTPResponse(client) as response:
            response.begin()
            return response.status, response.read()


class TrinityTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.models = {}
        for i in (1, 2):
            path = write_fixture(Path(folder.name) / f'{i}.gguf', seed=i, context=128)
            self.models[f'm{i}'] = path, trinity.ByteModel(path)

    def get(self, path, **changes):
        return request(self.models, path, **changes)

    def post(self, data, **changes):
        return request(self.models, '/debug/run', data, **changes)

    def test_asset_allowlist_and_model_catalog(self):
        for path in trinity.STATIC:
            self.assertEqual(self.get(path)[0], 200)
        for path in ('/archive', '/trinity.py', '/../README.md', '/1.gguf'):
            self.assertEqual(self.get(path)[0], 404)
        self.assertEqual(self.get('/', Host='invalid')[0], 403)
        models = json.loads(self.get('/debug/models')[1])
        self.assertEqual(models, trinity.catalog(self.models))
        self.assertNotEqual(models['m1']['sha256'], models['m2']['sha256'])
        self.assertEqual(models['m1']['filename'], '1.gguf')

    def test_exact_bytes_and_model_scores(self):
        for raw in (b'hi', b'hi\n'):
            status, body = self.post(raw)
            self.assertEqual(status, 200)
            result = json.loads(body)
            self.assertEqual(result['in_bytes'], list(raw))
            self.assertEqual(len(result['out_bytes']), 48)
            scores = self.models['m1'][1].logits(list(raw))
            self.assertEqual(result['out_bytes'][0], scores.argmax())
            self.assertEqual(result['trace'][0]['top'][0][0], scores.argmax())
            for entry in result['trace']:
                self.assertEqual(len(entry['top']), 5)
                self.assertEqual(entry['top'][0], [entry['id'], entry['prob']])

    def test_rollover_and_utf8(self):
        raw = ('é' * 64).encode()
        result = json.loads(self.post(raw)[1])
        self.assertEqual(result['in_bytes'], list(raw))
        self.assertEqual([step['dropped'] for step in result['trace']], list(range(48)))
        self.assertEqual(result['output'], bytes(result['out_bytes']).decode(errors='replace'))

    def test_invalid_input(self):
        for data, status in [(b'\xff', 400), (b'\n', 400), (b'', 413), (b'x'*129, 413)]:
            self.assertEqual(self.post(data)[0], status)
        for key, value in [('X-Temperature', 'nan'), ('X-Bytes', 999), ('X-Model', 'invalid'),
                           ('X-Seed', -1), ('X-Top-P', 0)]:
            self.assertEqual(self.post(b'a', **{key: value})[0], 400)
        self.assertEqual(self.post(b'a', Origin='invalid')[0], 403)

    def test_replay_sampling_and_tampering(self):
        cfg = dict(models=['m1', 'm2'], format='line', prefix='', suffix='\n',
                   temperature=.9, bytes=48, seed=1999, top_p=.93)
        run = dict(settings=cfg, message='hi', input='hi\n', responses=[])
        for key in cfg['models']:
            result = json.loads(self.post(b'hi\n', **{'X-Model': key, 'X-Temperature': .9})[1])
            result['checkpoint'] = trinity.catalog(self.models)[key]
            run['responses'].append(result)
        report = dict(version='trinity-v1', runs=[run])
        self.assertEqual(trinity.replay(report, self.models), 2)
        run['responses'][1]['trace'][1]['id'] += 1
        with self.assertRaises(ValueError):
            trinity.replay(report, self.models)

    def test_new_request_starts_fresh(self):
        first = json.loads(self.post(b'first')[1])
        self.post(b'second')
        again = json.loads(self.post(b'first')[1])
        self.assertEqual(first['trace'], again['trace'])


if __name__ == '__main__':
    unittest.main()
