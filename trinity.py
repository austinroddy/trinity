"""Inspect and replay local byte-level language model predictions."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from math import isclose
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from byte_model import ByteModel

HOME = Path(__file__).resolve().parent
ADDRESS = ('127.0.0.1', 19991)
HOST = '%s:%s' % ADDRESS
ORIGIN = 'http://' + HOST
STATIC = {
    '/': ('debug.html', 'text/html'),
    '/debug': ('debug.html', 'text/html'),
    '/debug.js': ('debug.js', 'application/javascript'),
    '/debug.css': ('debug.css', 'text/css'),
}


def catalog(models):
    return {
        key: dict(label=path.name, filename=path.name, context=model.context,
                  parameters=model.parameters, sha256=model.sha256)
        for key, (path, model) in models.items()
    }


def predict(models, key, raw, temperature, count, seed, top_p):
    _, model = models[key]
    limit = model.context
    if not 1 <= len(raw) <= limit or not raw.decode().strip():
        raise ValueError('Expected a nonempty UTF-8 prompt that fits the model')
    if temperature not in (0, .65, .75, .9) or count not in (48, 80, 128):
        raise ValueError('Unsupported temperature or output length')
    if not 0 <= seed < 2**32 or not .01 <= top_p <= 1:
        raise ValueError('Invalid sampling settings')
    rng = np.random.default_rng(seed)
    ids = list(raw)
    trace = []
    model.reset()
    try:
        for _ in range(count):
            scores = model.logits(ids[-limit:])
            shifted = scores - scores.max()
            mass = np.exp(shifted, dtype=np.float64)
            mass /= mass.sum()
            order = np.argsort(-mass, kind='stable')
            if temperature:
                weights = np.exp(shifted[order] / temperature, dtype=np.float64)
                cutoff = np.searchsorted(weights.cumsum(), top_p * weights.sum()) + 1
                weights = weights[:cutoff]
                chosen = int(rng.choice(order[:cutoff], p=weights / weights.sum()))
            else:
                chosen = int(order[0])
            trace.append(dict(id=chosen, prob=float(mass[chosen]),
                              dropped=max(0, len(ids) - limit),
                              top=[[int(i), float(mass[i])] for i in order[:5]]))
            ids.append(chosen)
    finally:
        model.reset()
    output = ids[len(raw):]
    return dict(model=key, in_bytes=list(raw), out_bytes=output,
                output=bytes(output).decode(errors='replace'), trace=trace,
                seed=seed, top_p=top_p)


def same_trace(saved, actual):
    if len(saved) != len(actual):
        return False
    for a, b in zip(saved, actual):
        if (a['id'] != b['id'] or a['dropped'] != b['dropped']
                or not isclose(a['prob'], b['prob'], abs_tol=1e-6)
                or len(a['top']) != len(b['top'])):
            return False
        for (x, px), (y, py) in zip(a['top'], b['top']):
            if x != y or not isclose(px, py, abs_tol=1e-6):
                return False
    return True


def replay(report, models):
    checkpoints = catalog(models)
    runs = report['runs']
    if report['version'] != 'trinity-v1' or not runs:
        raise ValueError('Expected an exported Trinity session')
    total = 0
    for number, run in enumerate(runs, 1):
        cfg = run['settings']
        wrappers = (cfg['prefix'], cfg['suffix'])
        if cfg['format'] != 'custom' and wrappers != {'raw': ('', ''), 'line': ('', '\n')}[cfg['format']]:
            raise ValueError(f'Formatting changed in test {number}')
        raw = (cfg['prefix']+run['message']+cfg['suffix']).encode()
        if raw != run['input'].encode() or not 1 <= len(run['responses']) <= len(cfg['models']) <= 2:
            raise ValueError(f'Invalid input or response count in test {number}')
        for key, response in zip(cfg['models'], run['responses']):
            if response['checkpoint'] != checkpoints[key]:
                raise ValueError(f'Checkpoint changed in test {number}')
            expected = predict(models, key, raw, cfg['temperature'], cfg['bytes'],
                               cfg['seed'], cfg['top_p'])
            trace = expected.pop('trace')
            if (any(response[k] != v for k, v in expected.items())
                    or not same_trace(response['trace'], trace)):
                raise ValueError(f'Prediction or trace changed in test {number}')
            total += 1
    return total


class Window(BaseHTTPRequestHandler):
    timeout = 10

    def log_message(self, *args):
        pass

    def send(self, data, mime='application/json'):
        self.send_response(200)
        self.send_header('Content-Type', mime+'; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get('Host') != HOST:
            return self.send_error(403)
        if self.path == '/debug/models':
            return self.send(json.dumps(catalog(self.server.models)).encode())
        if self.path not in STATIC:
            return self.send_error(404)
        name, mime = STATIC[self.path]
        self.send((HOME/name).read_bytes(), mime)

    def do_POST(self):
        if (self.path != '/debug/run' or self.headers.get('Host') != HOST
                or self.headers.get('Origin') != ORIGIN
                or self.headers.get('Content-Type') != 'application/octet-stream'):
            return self.send_error(403)
        try:
            key = self.headers['X-Model']
            _, model = self.server.models[key]
            size = int(self.headers.get('Content-Length', 0))
            if not 1 <= size <= model.context:
                return self.send_error(413)
            raw = self.rfile.read(size)
            if len(raw) != size:
                return self.send_error(400)
            start = perf_counter()
            response = predict(self.server.models, key, raw, float(self.headers['X-Temperature']),
                               int(self.headers['X-Bytes']), int(self.headers['X-Seed']),
                               float(self.headers['X-Top-P']))
            response['ms'] = round((perf_counter()-start)*1000, 3)
        except (KeyError, ValueError, TypeError):
            return self.send_error(400)
        self.send(json.dumps(response).encode())


def isolate(event, args):
    if event in ('socket.connect', 'socket.sendto', 'socket.sendmsg', 'socket.getaddrinfo',
                 'socket.gethostbyname', 'socket.gethostbyaddr', 'socket.getnameinfo',
                 'os.posix_spawn', 'os.exec', 'subprocess.Popen', 'os.system'):
        raise PermissionError('External connections and subprocesses disabled')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('models', nargs='+', type=Path, metavar='MODEL.gguf',
                        help='one or two local F32 byte-level GPT-2 checkpoints')
    parser.add_argument('--replay', type=Path, metavar='SESSION.json')
    args = parser.parse_args()
    if len(args.models) > 2:
        parser.error('Supply one model or two models for comparison')
    try:
        models = {f'm{i}': (path, ByteModel(path)) for i, path in enumerate(args.models, 1)}
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.replay:
        sys.addaudithook(isolate)
        try:
            count = replay(json.loads(args.replay.read_bytes()), models)
        except (ValueError, KeyError, AttributeError, TypeError, OSError, OverflowError):
            raise SystemExit('Session could not be verified')
        print(f'Verified {count} responses including the byte traces.')
        return
    with HTTPServer(ADDRESS, Window) as server:
        server.models = models
        sys.addaudithook(isolate)
        print('Trinity ready at', ORIGIN, flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
