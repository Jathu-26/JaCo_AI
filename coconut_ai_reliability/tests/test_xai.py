import numpy as np
from modules.xai_alignment import alignment, background_attribution

def test_alignment():
    heat=np.array([[1.,0.],[0.,0.]])
    mask=np.array([[255,0],[0,0]],dtype=np.uint8)
    result=alignment(heat,mask,.5)
    assert result['iou']==1 and result['dice']==1
    assert background_attribution(heat,mask)==0
