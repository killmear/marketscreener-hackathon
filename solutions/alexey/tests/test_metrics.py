import numpy as np
from src.evaluate import temporal
from src.models.core import scores


def test_latency_switches_and_gap():
    y=np.array([0,1,1,1,0,-1,-1,1,1,0])
    p=np.array([0,0,1,1,0,0,0,1,1,0])
    adjacent=np.ones(9,dtype=bool)
    adjacent[6]=False
    m=temporal(y,p,adjacent)
    assert m["events"]==2 and m["missed"]==1 and m["delay"]["mean"]==1
    assert m["false_switches"]==1 and m["changes"]==3
    assert m["pairs"]==8 and m["false_per_1000"]==125


def test_perfect_classification():
    y=np.array([-1,0,1])
    assert scores(y,y)["macro_f1"]==1
