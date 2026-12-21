import json, threading, unittest
from contextlib import contextmanager
from unittest.mock import patch
from http.server import HTTPServer
import numpy as np
import requests
from ms_decision import Decision,VERSION,MIN,actions,features,ROOT
from ms_demo import Handler,Replay

class DecisionRuleTests(unittest.TestCase):
    def test_decision_gate(self):
        p=np.array([[.1,.2,.7],[.1,.2,.7],[.1,.2,.7],[.7,.2,.1]])
        self.assertEqual(actions([0,-1,1,-1],p,.5).tolist(),[0,0,1,-1])
        self.assertEqual(actions([1],p[:1],.8).tolist(),[0])
        with self.assertRaises(ValueError):
            features(p,p*2)

@unittest.skipUnless(
    all((ROOT / "artifacts" / name).is_file() for name in ("dec20.joblib", "decision.joblib")),
    "Требуются веса V1 и Decision",
)
class DecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=Decision()

    def setUp(self):
        self.model.last.clear()
        fixture=json.loads((ROOT/'examples.json').read_bytes())
        self.env=fixture['input']
        self.i=self.env['items'][0]
        self.now=fixture['success']['receivedAt']

    def test_rejected(self):
        model=self.model
        for item,now in [(dict(self.i,state='WARMUP'),self.now),(dict(self.i,features=[]),self.now),
                         (self.i,self.now-1),(self.i,self.now+15*MIN)]:
            answer=model.predict(self.env,item,now)
            self.assertNotIn('signal',answer)
            self.assertNotIn('decision',answer)
        self.assertFalse(model.last)
        late=model.predict(self.env,self.i,self.now+2*MIN+1)
        self.assertEqual(late['skip_reason'],'LATE')
        self.assertIsNone(late['signal'])

    def test_model_failure(self):
        with patch.object(self.model.art['model'],'predict_proba',side_effect=RuntimeError()):
            self.assertEqual(self.model.predict(self.env,self.i,self.now),{'status':'DECISION_ERROR'})
        self.assertFalse(self.model.last)
        self.assertEqual(self.model.predict(self.env,self.i,self.now)['status'],'OK')

    @contextmanager
    def local_predict(self):
        with HTTPServer(('127.0.0.1',0),Handler) as server, requests.Session() as session:
            session.trust_env=False
            server.mock=self.model
            worker=threading.Thread(target=server.serve_forever,daemon=True)
            worker.start()
            try:
                def post(env):
                    r=session.post(f'http://127.0.0.1:{server.server_port}/predict',json=env,
                                   timeout=10,allow_redirects=False)
                    r.raise_for_status()
                    return r.json()
                with patch('ms_demo.time.time_ns',return_value=self.now*1000000):
                    yield post
            finally:
                server.shutdown()
                worker.join()

    def test_http_dry_run(self):
        with self.local_predict() as post:
            answer=post(self.env)[0]
            self.assertEqual(post(self.env)[0],{'status':'DUPLICATE'})
        self.assertEqual(answer['model_version'],VERSION)
        self.assertEqual(answer['output_contract'],'ms-decision-result-v1')
        self.assertEqual(answer['windowCloseTimestamp'],self.now)
        self.assertGreaterEqual(answer['createdAt'],answer['state_available_ms'])
        self.assertGreaterEqual(answer['createdAt'],answer['event_available_ms'])
        self.assertAlmostEqual(sum(answer['decision_probabilities'].values()),1)
        self.assertEqual(answer['signal'],{-1:'SELL',0:None,1:'BUY'}[answer['paperSide']])

    def test_synthetic_decision_outcomes(self):
        """Три искусственных ряда проходят через оба ансамбля и Decision по HTTP."""
        cases = [
            ('SYN_A', [100 + min(j, 64 - j) / 10 for j in range(65)], 'BUY', 1),
            ('SYN_B', [100 + j for j in range(65)], 'SELL', -1),
            ('SYN_C', [100] * 65, 'NO_SIGNAL', 0),
        ]
        items = []
        for symbol, prices, _, _ in cases:
            bars = [[0, o, max(o, c), min(o, c), c, 10] for o, c in zip(prices, prices[1:])]
            items.append(dict(self.i, symbol=symbol, features=bars))
        with self.local_predict() as post:
            answers = post(dict(self.env, items=items))
        self.assertEqual(len(answers), len(cases))
        for result, (symbol, _, expected, side) in zip(answers, cases):
            with self.subTest(symbol=symbol):
                self.assertEqual(result['status'], 'OK')
                self.assertEqual(result['symbol'], symbol)
                self.assertEqual(result['windowCloseTimestamp'], self.now)
                self.assertEqual(result['model_version'], VERSION)
                self.assertEqual(result['decision'], expected)
                self.assertEqual(result['paperSide'], side)
                self.assertEqual(result['signal'], expected if side else None)
                self.assertAlmostEqual(sum(result['decision_probabilities'].values()), 1)

    def test_decisions_match_archive(self):
        from ms_feed import DATA
        if not (DATA/'decision-test.csv').exists(): self.skipTest('Требуется архив')
        import pandas as pd
        df=pd.read_csv(DATA/'decision-test.csv')
        d=np.load(DATA/'split17.npz')
        for side in (-1,0,1):
            index=df.index[df.decision.eq(side)][0]
            t=int(d['t'][index])
            item=dict(self.i,symbol=str(d['s'][index]),windowStartTimestamp=t-63*MIN,
                      windowEndTimestamp=t,features=d['w'][index].tolist())
            self.model.last.clear()
            prediction=self.model.predict(self.env,item,t+MIN)
            self.assertEqual(prediction['paperSide'],side)
            self.assertEqual(prediction['ruleSide'],df.rule[index])
            np.testing.assert_allclose(list(prediction['decision_probabilities'].values()),
                df.loc[index,['sell','absent','buy']].to_numpy(dtype=float),atol=1e-5)
