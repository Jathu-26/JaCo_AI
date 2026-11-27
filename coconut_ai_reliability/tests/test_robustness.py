import numpy as np
from modules.robustness import corrupt, classification_metrics

def test_corruption_deterministic_and_metrics():
    image=np.full((16,16,3),128,dtype=np.uint8)
    assert np.array_equal(corrupt(image,'noise',10,7),corrupt(image,'noise',10,7))
    assert corrupt(image,'brightness',.5).mean()==64
    m=classification_metrics([0,1],[0,1],[1,1],2)
    assert m['flip_rate']==.5 and m['accuracy_reduction']==.5
