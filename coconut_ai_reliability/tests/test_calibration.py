import numpy as np
from modules.prediction import probabilities
from modules.calibration import ece

def test_temperature_preserves_prediction():
    logits=np.array([[1.,2.,0.],[4.,0.,1.]])
    assert np.array_equal(probabilities(logits).argmax(1),probabilities(logits,3).argmax(1))
    assert ece(np.array([[1.,0.],[0.,1.]]),np.array([0,1]))[0]==0
