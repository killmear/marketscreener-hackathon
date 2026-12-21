"""Сквозная проверка рабочего профиля с отдельным получателем."""
import json,unittest, threading
import csv
from datetime import datetime, timezone
from http.server import HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import requests
from ms_demo import Replay,Handler
from ms_engine import ROOT,MIN,CONTRACT,INPUT_COLUMNS,EVENT,STATE
from ms_feed import DATA
from ms_stack import Stack,design
from ms_prepare import matrix, prepare

@unittest.skipUnless((ROOT / "artifacts/dec20.joblib").is_file(), "Требуются веса V1")
class Acceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m=Stack()

    def setUp(self):
        self.m.last.clear()
        self.t=1797593880000
        self.i=dict(symbol='TEST',windowStartTimestamp=self.t-63*MIN,windowEndTimestamp=self.t,
            state='READY',pointsCollected=64,expectedPoints=64,reason=None,
            features=[[i/10,100+i,102+i,99+i,101+i,10] for i in range(64)])
        self.e=dict(contractVersion=CONTRACT,featureColumns=INPUT_COLUMNS,timeframe='1m',
                    lookbackSteps=64,items=[self.i])

    def test_roundtrip(self):
        with HTTPServer(('127.0.0.1',0),Handler) as server:
            server.mock=self.m
            worker=threading.Thread(target=server.serve_forever,daemon=True)
            worker.start()
            try:
                def post():
                    r=requests.post(f'http://127.0.0.1:{server.server_port}/predict',json=self.e,timeout=20)
                    r.raise_for_status()
                    return r.json()[0]
                with patch('ms_demo.time.time_ns',return_value=(self.t+MIN)*1000000):
                    result=post()
                    self.assertEqual(post(),{'status':'DUPLICATE'})
                self.assertEqual(result['model_version'],self.m.version)
                self.assertEqual(result['windowCloseTimestamp'],self.t+MIN)
                self.assertEqual(result['output_contract'],'ms-mock-v1')
                self.assertIn(result['predicted_turn_event'],EVENT)
                self.assertIn(result['predicted_turn_state'],STATE)
                for k in ('event_probabilities','state_probabilities'):
                    self.assertAlmostEqual(sum(result[k].values()),1)
            finally:
                server.shutdown()
                worker.join()

    def test_no_signal(self):
        r=Replay(self.m)
        for key,value in [('state','WARMUP'),('timestamps',[1]),('features',[])]:
            r.accept(dict(self.e,items=[dict(self.i,**{key:value})]),self.t+MIN)
        r.accept(self.e,self.t+16*MIN)
        self.assertEqual(set(r.count),{'WARMUP','GAP','INVALID_FEATURES','STALE'})
        self.assertFalse(r.receipts or r.positions or r.model.last)

    def test_components(self):
        w=np.asarray([self.i['features']],dtype=float)
        x=matrix(w,[self.t])
        for bundle in self.m.bundles:
            self.assertEqual(design(bundle,x,w).shape,(1,60))
        m2=Stack()
        p=self.m.scores(w,[self.t])
        q=m2.scores(w,[self.t])
        np.testing.assert_allclose(p,q,atol=1e-6)

    def test_synthetic_train_inference(self):
        """Из CSV в обучающую матрицу и из READY в оба ансамбля без архива API."""
        with TemporaryDirectory() as home:
            root = Path(home)
            day = root / '2026-12-14'
            day.mkdir()
            start = int(datetime(2026, 12, 14, tzinfo=timezone.utc).timestamp() * 1000)
            # Штатный загрузчик 14 декабря проверяет полноту набора из 65 CSV.
            # У первых трёх инструментов история совпадает, а будущие 10 цен различаются.
            inputs = {}
            for k in range(65):
                symbol = f'SYN{k:02d}'
                t = start + (k // 3) * MIN
                price = 100 + k // 3
                bars = []
                with (day / f'{symbol}.csv').open('w', newline='', encoding='utf8') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['timestamp', 'symbol', *INPUT_COLUMNS])
                    for j in range(74):
                        opening = price
                        step = 1 if (j // 4) % 2 == 0 else -1
                        price += step if j < 64 else 4 * (k % 3 - 1)
                        row = [j % 9 - 4, opening, max(opening, price) + 1,
                               min(opening, price) - 1, price, 10 + j]
                        writer.writerow([t + j * MIN, symbol, *row])
                        if j < 64:
                            bars.append(row)
                inputs[symbol] = dict(self.i, symbol=symbol, features=bars,
                                      windowStartTimestamp=t, windowEndTimestamp=t + 63 * MIN)

            # Перенаправляем только каталоги, оставляя разметку и расчёт признаков штатными.
            with patch('ms_prepare.DATA', root), patch('ms_validate.DATA', root):
                prepare(14)
            with np.load(root / 'split14.npz') as data:
                np.testing.assert_array_equal(data['y'][0, :3, 1], [-1, 0, 1])
                ids = [0, 1, 2, 64]
                x, w = data['x'][ids], data['w'][ids]
                np.testing.assert_allclose(x[:3], np.repeat(x[:1], 3, axis=0), equal_nan=True)
                batch = [b['meta'].predict_proba(design(b, x, w)) for b in self.m.bundles]
                for i, index in enumerate(ids):
                    item = inputs[data['s'][index]]
                    now = item['windowEndTimestamp'] + MIN
                    with patch('ms_stack.design', wraps=design) as observed:
                        result = self.m.predict(dict(self.e, items=[item]), item, now)
                    self.assertEqual(result['status'], 'OK')
                    self.assertEqual(observed.call_count, 2)
                    for j, field in enumerate(('event_probabilities', 'state_probabilities')):
                        _, live_x, live_w = observed.call_args_list[j].args
                        np.testing.assert_array_equal(live_w[0], w[i])
                        np.testing.assert_allclose(live_x[0], x[i], equal_nan=True)
                        np.testing.assert_allclose(list(result[field].values()), batch[j][i], atol=1e-5)

    @unittest.skipUnless((DATA/'split17.npz').exists(),'Проверка по декабрьскому архиву')
    def test_train_inference(self):
        d=dict(np.load(DATA/'split17.npz'))
        ix=[0,47,1000,2597]
        w,t=d['w'][ix],d['t'][ix]
        np.testing.assert_allclose(matrix(w,t),d['x'][ix],equal_nan=True)
        for j,b in enumerate(self.m.bundles):
            batch=b['meta'].predict_proba(design(b,d['x'][ix],w))
            for i in range(len(ix)):
                single=self.m.scores(w[i:i+1],t[i:i+1])[j]
                np.testing.assert_allclose(single[0],batch[i],atol=1e-5)

if __name__=='__main__': unittest.main()
