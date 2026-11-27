import numpy as np
from modules.calibration import ece, fit_temperature, metrics
from modules.uncertainty import selective, risk_coverage
from modules.statistics import paired_bootstrap, mcnemar, holm

def test_calibration_and_selective():
    logits=np.array([[3.,0.],[0.,3.],[2.,1.]])
    y=np.array([0,1,1]); m=metrics(logits,y)
    assert 0<=m['ece']<=1 and m['nll']>0 and m['brier']>=0
    assert fit_temperature(logits,y)>0
    from modules.prediction import probabilities
    p=probabilities(logits)
    assert selective(p,y,.5)['coverage']==1
    assert 0<=risk_coverage(p,y)['aurc']<=1

def test_paired_statistics():
    y=np.array([0,1,0,1]); a=np.array([0,0,0,1]); b=y.copy()
    result=paired_bootstrap(y,a,b,repeats=100,seed=1)
    assert result['effect']==.25 and mcnemar(y,a,b)['b_only_correct']==1
    assert holm([.01,.04])==[.02,.04]
