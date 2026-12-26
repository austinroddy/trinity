"""Offline demonstration of Trinity's input, sampling, trace and replay controls."""
import argparse
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter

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
CONTEXT = 128
LABELS = {'repeat': 'Repeat last byte', 'advance': 'Advance alphabet'}
DISTRIBUTION = (0.60, 0.20, 0.10, 0.07, 0.03)
CATALOG = {
    key: dict(label=label, filename='Rule / ' + key, parameters=0, context=CONTEXT,
              sha256=sha256(Path(__file__).read_bytes()+key.encode()).hexdigest())
    for key, label in LABELS.items()
}


def choices(rule, previous):
    if rule == 'repeat':
        return [[(previous+i) % 256, p] for i, p in enumerate(DISTRIBUTION)]
    if rule == 'advance':
        start = (previous - 96) % 26 if 97 <= previous <= 122 else 0
        return [[97 + (start+i) % 26, p] for i, p in enumerate(DISTRIBUTION)]
    raise ValueError('Unknown rule')


def predict(rule, raw, temperature, count, seed, top_p):
    if not 1 <= len(raw) <= CONTEXT or not raw.decode().strip():
        raise ValueError('Expected a nonempty UTF-8 message up to 128 bytes')
    if temperature not in (0, .65, .75, .9) or count not in (48, 80, 128):
        raise ValueError('Unsupported temperature or output length')
    if not 0 <= seed < 2**32 or not .01 <= top_p <= 1:
        raise ValueError('Invalid sampling settings')
    rng = Random(seed)
    weights = [p**(1/temperature) for p in DISTRIBUTION] if temperature else []
    threshold = top_p * sum(weights)
    while len(weights) > 1 and sum(weights[:-1]) >= threshold:
        weights.pop()
    output = bytearray()
    trace = []
    for step in range(count):
        top = choices(rule, output[-1] if output else raw[-1])
        index = rng.choices(range(len(weights)), weights=weights)[0] if weights else 0
        chosen, probability = top[index]
        output.append(chosen)
        trace.append(dict(id=chosen, prob=probability, top=top,
                          dropped=max(0, len(raw)+step-CONTEXT)))
    return dict(model=rule, in_bytes=list(raw), out_bytes=list(output),
                output=output.decode(errors='replace'), trace=trace, seed=seed, top_p=top_p)


def replay(report):
    runs = report['runs']
    if report['version'] != 'trinity-demo-v1' or not runs:
        raise ValueError('Expected an exported Trinity demo session')
    total = 0
    for number, run in enumerate(runs, 1):
        cfg = run['settings']
        wrappers = (cfg['prefix'], cfg['suffix'])
        if cfg['format'] != 'custom' and wrappers != {'raw': ('', ''), 'line': ('', '\n')}[cfg['format']]:
            raise ValueError(f'Formatting changed in test {number}')
        raw = (cfg['prefix']+run['message']+cfg['suffix']).encode()
        if raw != run['input'].encode() or not 1 <= len(run['responses']) <= len(cfg['models']) <= 2:
            raise ValueError(f'Invalid input or response count in test {number}')
        for rule, response in zip(cfg['models'], run['responses']):
            expected = predict(rule, raw, cfg['temperature'], cfg['bytes'], cfg['seed'], cfg['top_p'])
            if response['checkpoint'] != CATALOG[rule] or any(response[k] != v for k, v in expected.items()):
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
            return self.send(json.dumps(CATALOG).encode())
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
            size = int(self.headers.get('Content-Length', 0))
            if not 1 <= size <= CONTEXT:
                return self.send_error(413)
            raw = self.rfile.read(size)
            if len(raw) != size:
                return self.send_error(400)
            start = perf_counter()
            response = predict(self.headers['X-Model'], raw, float(self.headers['X-Temperature']),
                               int(self.headers['X-Bytes']), int(self.headers['X-Seed']),
                               float(self.headers['X-Top-P']))
            response['ms'] = round((perf_counter()-start)*1000, 3)
        except (ValueError, TypeError):
            return self.send_error(400)
        self.send(json.dumps(response).encode())


def isolate(event, args):
    if event in ('socket.connect', 'socket.sendto', 'socket.sendmsg', 'socket.getaddrinfo',
                 'socket.gethostbyname', 'socket.gethostbyaddr', 'socket.getnameinfo',
                 'os.posix_spawn', 'os.exec', 'subprocess.Popen', 'os.system'):
        raise PermissionError('External connections and subprocesses disabled')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', type=Path, metavar='SESSION.json')
    args = parser.parse_args()
    if args.replay:
        sys.addaudithook(isolate)
        try:
            count = replay(json.loads(args.replay.read_bytes()))
        except (ValueError, KeyError, AttributeError, TypeError, OSError):
            raise SystemExit('Session could not be verified')
        print(f'Verified {count} responses including the byte traces.')
        return
    with HTTPServer(ADDRESS, Window) as server:
        sys.addaudithook(isolate)
        print('Trinity demo ready at', ORIGIN, flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
