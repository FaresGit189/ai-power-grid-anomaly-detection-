import numpy as np
import pandas as pd
import pytest
from gridstudy.evaluate import evaluate, validate

def fixture():
    rng=np.random.default_rng(42)
    rows=[]
    for grid in ["a","b","c"]:
        for scenario in range(8):
            for i in range(30):
                y=int(i%5==0)
                rows.append((grid,scenario,y,rng.normal()+2*y))
    return pd.DataFrame(rows,columns=["grid","scenario","label","measurement"])

def test_evaluation():
    r=evaluate(fixture(),["measurement"])
    assert len(r)==72
    assert r.f1.between(0,1).all()
    assert r.fpr.between(0,1).all()

def test_metadata_leakage():
    with pytest.raises(ValueError):
        validate(fixture(),["label"])

def test_missing_metadata():
    with pytest.raises(ValueError):
        validate(fixture().drop(columns="scenario"),["measurement"])
