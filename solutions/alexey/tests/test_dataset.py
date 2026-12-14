import numpy as np
import pandas as pd
import pytest
from src.common import MIN, COLS
from src.data.audit import project
from src.data.prepare import inside, examples, BOUNDS
from src.features.builder import build
from src.labels.direction import label
from src.demo import fixture


def bars(n=100):
    x = np.array(fixture(BOUNDS[1])["items"][0]["features"])
    return np.column_stack((BOUNDS[0]+np.arange(n)*MIN,np.resize(x,(n,6))))


@pytest.mark.parametrize("price,target",[(101,1),(99,-1),(100,0),(100.2,0),(99.8,0)])
def test_labels(price,target):
    assert label(np.array([[100]+[price]*10]))[0]==target


def test_last_close_and_min_hits():
    z = np.array([[100]+[101]*9+[100],[100]*5+[101]*6,[100]*4+[101]*7])
    assert label(z).tolist()==[0,0,1]


def test_barrier_independent():
    df = pd.DataFrame(bars(),columns=["timestamp",*COLS]).assign(symbol="A")
    def sample(data):
        return list(examples(project(data,"A")))[0]
    ref = sample(df)
    for col in (np.nan, 0, np.arange(len(df)), -1):
        for a,b in zip(ref,sample(df.assign(signal_barrier=col))):
            np.testing.assert_array_equal(a,b)


def test_symbol_isolation():
    df = pd.DataFrame(bars(),columns=["timestamp",*COLS]).assign(symbol="A")
    df.loc[55,"symbol"]="B"
    with pytest.raises(ValueError):
        project(df,"A")


@pytest.mark.parametrize("i,left,right",[(1,"train","validation"),(2,"validation","test")])
def test_embargo(i,left,right):
    x = bars(200)
    x[:,0]=BOUNDS[i]+np.arange(-100,100)*MIN
    a = next(examples(inside(x,left)))[0]
    b = next(examples(inside(x,right)))[0]
    assert len(a)==len(b)==27
    assert a[-1]+11*MIN==BOUNDS[i]==b[0]-63*MIN


def test_invalid_in_future_and_gaps():
    assert not list(examples(bars(73)))
    x = bars(74)
    assert len(next(examples(x))[2])==1
    for a in (np.nan,np.inf,-1):
        bad=x.copy()
        bad[-1,5]=a
        assert not list(examples(bad))
    x[40:,0]+=MIN
    assert not list(examples(x))
    x[40:,0]-=2*MIN
    assert not list(examples(x))


def test_future_only_changes_target():
    x = bars(74)
    x[64:,2:6]=120
    _,a,y=next(examples(x))
    x[64:,1:]=[2,85,85,85,85,0]
    _,b,z=next(examples(x))
    np.testing.assert_array_equal(a,b)
    assert y[0]==1 and z[0]==-1


def test_offline_online_features():
    x = bars()
    _,f,_=next(examples(x))
    for j in (0,1,16,26):
        one=build(x[j:j+64,1:])[0]
        np.testing.assert_array_equal(f[j],one)
        assert one[2]==pytest.approx(x[j+63,5]/x[j+53,5]-1)
    flat=np.tile([0,5,5,5,5,0],(64,1))
    assert np.isfinite(build(flat)).all() and build(flat)[0,8]==.5
