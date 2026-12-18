"""Контракты, целостность пакетов и фильтр объёма. Без API и весов."""
import json
import sqlite3
import tempfile
import threading
import unittest
from http.server import HTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from ms_engine import CONTRACT, INPUT_COLUMNS, MIN, Engine, check, liquid_windows
from ms_service import Handler, Runtime
from ms_tf import HISTORY, STEPS, ingest, initialize, online


def fixture(symbol, end):
    return dict(symbol=symbol, windowStartTimestamp=end-63*MIN, windowEndTimestamp=end,
                state='READY', pointsCollected=64, expectedPoints=64, reason=None,
                features=[[0, 100, 103, 99, 101, 2] for _ in range(64)])


def envelope(*items):
    return dict(contractVersion=CONTRACT, featureColumns=INPUT_COLUMNS, timeframe='1m',
                lookbackSteps=64, items=list(items))


class FixtureModel(Engine):
    version = 'fixture-local'

    def __init__(self):
        self.d = dict(enter=.2, hold=.2)
        self.last = {}

    def scores(self, windows, times):
        return [[.02, .08, .9]], [[.05, .1, .85]]


class Contract(unittest.TestCase):
    def test_strict_feature_types_and_keys(self):
        env, now = envelope(), 201*MIN
        item = fixture('ABC', now-MIN)
        for key in ('', ' ', ' ABC', 'A\x00B', 'X'*65, 'A\ud800'):
            self.assertEqual(check(env, dict(item, symbol=key), now), 'INVALID_KEY')
        for value in (True, False, '1', None, float('nan'), float('inf')):
            item['features'][0][0] = value
            self.assertEqual(check(env, item, now), 'INVALID_FEATURES')

    def test_open_close_and_timeout(self):
        env, t = envelope(), 200*MIN
        item = fixture('ABC', t)
        self.assertEqual(check(env, item, t+MIN-1), 'NOT_CLOSED')
        self.assertIsNone(check(env, item, t+MIN))
        self.assertIsNone(check(env, item, t+15*MIN))
        self.assertEqual(check(env, item, t+15*MIN+1), 'STALE')
        self.assertEqual(FixtureModel().predict(env, item, t+3*MIN)['paperSide'], 1)
        self.assertEqual(FixtureModel().predict(env, item, t+3*MIN+1)['paperSide'], 0)

    def test_model_error_does_not_consume_window(self):
        model = FixtureModel()
        item = fixture('ABC', 200*MIN)
        for invalid in ([[0, 0, np.nan]], [[.1, .2]], [[.3, .2, .4]], [[-.01, .01, 1]]):
            with patch.object(model, 'scores', return_value=(invalid, [[0, 1, 0]])):
                self.assertEqual(model.predict(envelope(), item, 201*MIN), {'status':'MODEL_ERROR'})
            self.assertFalse(model.last)
        self.assertEqual(model.predict(envelope(), item, 201*MIN)['status'], 'OK')


class Batch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = FixtureModel()
        with patch('ms_service.load_models', return_value=(self.model, {}, {'release':'test'})):
            self.rt = Runtime(Path(tmp.name), Path(tmp.name), 'stack')
        self.assertTrue(self.rt.ready)
        self.addCleanup(self.rt.close)

    def test_deduplication_across_and_inside_batches(self):
        a = fixture('ABC', 200*MIN)
        b = fixture('DEF', 200*MIN)
        earlier = fixture('ABC', 199*MIN)
        newer = fixture('ABC', 201*MIN)
        answers = self.rt.predict_many(envelope(), [a, a, earlier, b, newer], 202*MIN)
        self.assertEqual([x['status'] for x in answers],
                         ['OK', 'DUPLICATE', 'OUT_OF_ORDER', 'OK', 'OK'])
        self.assertEqual(self.rt.predict(envelope(), newer, 202*MIN)['status'], 'DUPLICATE')
        self.assertEqual(self.rt.db.execute('SELECT COUNT(*) FROM bars').fetchone()[0], 129)

    def test_http_failure_rolls_back_then_retry_succeeds(self):
        t = 200*MIN
        first, second = fixture('ABC', t), fixture('DEF', t)
        with HTTPServer(('127.0.0.1', 0), Handler) as server:
            server.rt = self.rt
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            def post(route, body):
                req = Request(f'http://127.0.0.1:{server.server_port}/'+route,
                              data=json.dumps(body).encode())
                with urlopen(req, timeout=5) as response:
                    return json.load(response)
            try:
                with self.assertRaises(HTTPError) as err:
                    post('timeframe', {'symbol':' ', 'timeframe':'5m'})
                self.assertEqual(err.exception.code, 400)
                err.exception.close()
                env = envelope(first, second)
                probabilities = self.model.scores(None, None)
                with patch('ms_service.time.time_ns', return_value=(t+MIN)*1000000):
                    with patch.object(self.model, 'scores', side_effect=[probabilities, ValueError('model')]):
                        with self.assertRaises(HTTPError) as err:
                            post('predict', env)
                        self.assertEqual(err.exception.code, 503)
                        err.exception.close()
                    for table in ('bars', 'delivered'):
                        self.assertEqual(self.rt.db.execute('SELECT COUNT(*) FROM '+table).fetchone()[0], 0)
                    self.assertEqual([a['status'] for a in post('predict', env)], ['OK', 'OK'])
                    self.assertEqual(post('predict', env), [{'status':'DUPLICATE'}]*2)
            finally:
                server.shutdown()
                worker.join()


class Timeframes(unittest.TestCase):
    def test_batched_window_filter(self):
        for length in set(HISTORY.values()):
            w = np.ones((2, length, 6))
            w[:, :length//2, 5] = 0
            w[1, length//2, 5] = 0
            self.assertEqual(liquid_windows(w).tolist(), [True, False])

    def test_volume_on_aggregated_candles_and_no_phantom_delivery(self):
        db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        initialize(db)
        class Predictor:
            def predict_proba(self, x):
                return np.array([[.2, .3, .5]])
        predictor = Predictor()
        tf = '5m'
        art = dict(models={tf:[predictor, predictor]}, version='local')
        width, length = STEPS[tf], HISTORY[tf]
        n = length*width
        now = n*MIN
        for zero_bars in (length//2, length//2+1):
            symbol = f'ABC{zero_bars}'
            # Only one non-zero minute in each liquid 5-minute candle.
            with db:
                ingest(db, symbol, [(i*MIN, 0, 1, 2, 1, 2,
                                     int(i//width >= zero_bars and i%width == 0)) for i in range(n)], now)
            if zero_bars > length//2:
                for _ in range(2):
                    self.assertEqual(online(db, art, symbol, tf, now)['status'], 'LOW_LIQUIDITY')
                continue
            with patch.object(predictor, 'predict_proba', return_value=np.array([[0, .1, np.nan]])):
                self.assertEqual(online(db, art, symbol, tf, now)['status'], 'MODEL_ERROR')
            r = online(db, art, symbol, tf, now)
            self.assertEqual(r['status'], 'OK')
            self.assertEqual(r['windowEndTimestamp'], now-width*MIN)
            self.assertEqual(r['windowCloseTimestamp'], now)
            self.assertEqual(online(db, art, symbol, tf, now)['status'], 'DUPLICATE')
        self.assertEqual(db.execute('SELECT COUNT(*) FROM tf_delivered').fetchone()[0], 1)


if __name__ == '__main__':
    unittest.main()
