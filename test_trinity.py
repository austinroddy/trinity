"""Exercise the local HTTP interface, sampling and replay without opening a port."""
from http.client import HTTPResponse
import json
import socket
import unittest

import trinity


def request(path, raw=None, **changes):
    headers = {'Host': trinity.HOST, 'Connection': 'close'}
    method = 'GET' if raw is None else 'POST'
    if raw is not None:
        headers.update({
            'Origin': trinity.ORIGIN, 'Content-Type': 'application/octet-stream',
            'Content-Length': len(raw), 'X-Model': 'repeat', 'X-Temperature': 0,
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
        trinity.Window(endpoint, ('127.0.0.1', 0), None)
        with HTTPResponse(client) as response:
            response.begin()
            return response.status, response.read()


class TrinityTests(unittest.TestCase):
    def test_visible_demo_and_asset_allowlist(self):
        for path in trinity.STATIC:
            status, body = request(path)
            self.assertEqual(status, 200)
            if path in ('/', '/debug'):
                self.assertIn('DEMO · NO TRAINED MODEL', body.decode())
        self.assertEqual(request('/archive')[0], 404)
        self.assertEqual(request('/trinity.py')[0], 404)
        self.assertEqual(request('/../README.md')[0], 404)
        self.assertEqual(request('/', Host='invalid')[0], 403)
        models = json.loads(request('/debug/models')[1])
        self.assertEqual(set(models), {'repeat', 'advance'})
        self.assertTrue(all(item['parameters'] == 0 for item in models.values()))

    def test_line_break_changes_both_rules(self):
        for rule, raw, first in [('repeat', b'hi', b'iiii'), ('advance', b'hi', b'jklm'),
                                 ('repeat', b'hi\n', b'\n'*4), ('advance', b'hi\n', b'abcd')]:
            status, body = request('/debug/run', raw, **{'X-Model': rule})
            self.assertEqual(status, 200)
            result = json.loads(body)
            self.assertEqual(result['in_bytes'], list(raw))
            self.assertEqual(result['out_bytes'][:4], list(first))
            self.assertEqual(result['trace'][0]['top'][0], [first[0], .6])

    def test_rollover_and_utf8(self):
        text = 'é'*64
        result = json.loads(request('/debug/run', text.encode())[1])
        self.assertEqual(len(result['in_bytes']), 128)
        self.assertEqual([step['dropped'] for step in result['trace']], list(range(48)))
        self.assertEqual(result['out_bytes'], [169]*48)
        self.assertEqual(result['output'], '�'*48)

    def test_invalid_input(self):
        for data, status in [(b'\xff', 400), (b'\n', 400), (b'', 413), (b'x'*129, 413)]:
            self.assertEqual(request('/debug/run', data)[0], status)
        for key, value in [('X-Temperature', 'nan'), ('X-Bytes', 999), ('X-Model', 'invalid'),
                           ('X-Seed', -1), ('X-Top-P', 0)]:
            self.assertEqual(request('/debug/run', b'a', **{key: value})[0], 400)
        self.assertEqual(request('/debug/run', b'a', Origin='invalid')[0], 403)

    def test_replay_sampling_and_tampering(self):
        cfg = dict(models=['repeat', 'advance'], format='line', prefix='', suffix='\n',
                   temperature=.9, bytes=48, seed=1999, top_p=.93)
        run = dict(settings=cfg, message='hi', input='hi\n', responses=[])
        for key in cfg['models']:
            result = json.loads(request('/debug/run', b'hi\n',
                                        **{'X-Model': key, 'X-Temperature': .9})[1])
            result['checkpoint'] = trinity.CATALOG[key]
            run['responses'].append(result)
        report = json.loads(json.dumps(dict(version='trinity-demo-v1', runs=[run])))
        self.assertEqual(trinity.replay(report), 2)
        report['runs'][0]['responses'][1]['trace'][1]['id'] += 1
        with self.assertRaises(ValueError):
            trinity.replay(report)

    def test_low_top_p_keeps_the_leading_byte(self):
        sampled = trinity.predict('repeat', b'hi', .9, 48, 77, .1)
        self.assertEqual(sampled['output'], 'i'*48)


if __name__ == '__main__':
    unittest.main()
