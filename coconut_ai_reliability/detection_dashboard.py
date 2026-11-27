"""Disease prediction with optional weight-derived visual explanations."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import hashlib

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import torch

from modules.preprocessing import read_image
from modules.prediction import predict, logits_for, probabilities
from modules.batch_processing import safe_name
from modules.gradcam_analysis import heatmaps, overlay
from modules.calibration import fit_temperature
from modules.dataset import samples


@st.cache_data(show_spinner='Fitting model temperature on validation data')
def validation_temperature(path: str, stamp: int, root: str, config: dict, device: str, _model) -> float | None:
    items=samples(Path(root)/'data','validation',config['classes'])
    if not items: return None
    logits=[]; labels=[]
    for image_path,label in items:
        logits.append(logits_for(_model,read_image(image_path),config,device)[0]); labels.append(label)
    return fit_temperature(np.asarray(logits),np.asarray(labels))


def render(config: dict, checkpoint: Path, name: str, device: str, cached_model) -> None:
    st.subheader('Explainable Disease Detection')
    choice=st.radio('Models',['Selected model','Both models'],horizontal=True)
    names=[name] if choice=='Selected model' else [key for key in ('resnet50','efficientnet_b0') if key in config['models']]
    root=Path(__file__).resolve().parent
    paths={key:(Path(config['models'][key]) if Path(config['models'][key]).is_absolute() else root/config['models'][key]) for key in names}
    missing=[key for key,path in paths.items() if not path.is_file()]
    if missing:
        st.warning(f"Train or import compatible checkpoints for: {', '.join(missing)}")
        return
    mode=st.radio('Input',['Single image','Multiple images','Folder'],horizontal=True)
    files=st.file_uploader('Drag and drop PNG/JPEG images',type=['png','jpg','jpeg'],
        accept_multiple_files='directory' if mode=='Folder' else mode=='Multiple images',key=f'detect_{mode}')
    threshold=st.slider('Uncertain prediction threshold',.2,.99,.65,.01)
    quality=st.checkbox('Reject very blurry or low-detail images',value=True)
    explain=st.checkbox('Generate Grad-CAM, Grad-CAM++ and Eigen-CAM',value=True)
    target=st.selectbox('Explanation target',['Predicted class',*config['classes']])
    actual=st.selectbox('Actual label, if known',['Unknown',*config['classes']])
    opacity=st.slider('Heatmap opacity',.1,.9,.45,.05)
    if not files: return
    entries=files if isinstance(files,list) else [files]
    signature=(tuple((key,str(path),path.stat().st_mtime_ns) for key,path in paths.items()),threshold,quality,explain,target,actual,
               tuple((file.name,hashlib.sha256(file.getvalue()).hexdigest()) for file in entries))
    if st.session_state.get('detection_signature')!=signature:
        st.session_state.pop('detection_results',None)
        st.session_state.pop('detection_explanations',None)
    if st.button('Classify and explain images',type='primary'):
        models={}; temperatures={}
        for key,path in paths.items():
            metadata=torch.load(path,map_location='cpu',weights_only=True)['metadata']
            model_config={**config,'preprocessing':metadata['preprocessing']}
            model,_=cached_model(key,str(path),path.stat().st_mtime_ns,model_config)
            models[key]=(model,model_config)
            dataset_root=path.parent.parent if path.is_absolute() and path.parent.name=='models' else root
            temperatures[key]=validation_temperature(str(path),path.stat().st_mtime_ns,str(dataset_root),model_config,device,model)
        rows=[]; explanations={}; bar=st.progress(0)
        for index,file in enumerate(entries):
            try:
                safe_name(file.name.replace('\\','/'))
                image=read_image(file.getvalue())
                variance=float(cv2.Laplacian(cv2.cvtColor(image,cv2.COLOR_RGB2GRAY),cv2.CV_64F).var())
                if quality and variance<5:
                    rows.append({'image':file.name,'model':'','status':'Unsupported image quality','prediction':'',
                                 'raw_confidence':None,'calibrated_confidence':None,'detail':'Very low image detail'})
                    continue
                predictions={}
                for key,(model,model_config) in models.items():
                    result=predict(model,image,model_config,device)
                    predicted=int(np.argmax(result['probabilities']))
                    temp=temperatures[key]
                    calibrated=float(probabilities(np.asarray(result['logits'])[None,:],temp)[0,predicted]) if temp else None
                    confidence=calibrated if calibrated is not None else result['confidence']
                    predictions[key]=result['class']
                    rows.append({'image':file.name,'model':key,'status':'Uncertain — expert review' if confidence<threshold else 'Prediction',
                        'prediction':result['class'],'actual_label':None if actual=='Unknown' else actual,
                        'correct':None if actual=='Unknown' else result['class']==actual,
                        'raw_confidence':result['confidence'],'calibrated_confidence':calibrated,
                        **{f'P({label})':float(value) for label,value in zip(config['classes'],result['probabilities'])}})
                    if explain:
                        target_index=predicted if target=='Predicted class' else config['classes'].index(target)
                        explanations[(file.name,key)]={'image':image,'maps':heatmaps(model,key,image,model_config,device,target_index),
                                                       'target':config['classes'][target_index]}
                if len(predictions)>1:
                    agreement=len(set(predictions.values()))==1
                    for row in rows[-len(predictions):]: row['model_agreement']=agreement
            except Exception as exc:
                rows.append({'image':file.name,'model':'','status':'Failed','prediction':'','detail':str(exc)})
            finally:
                bar.progress((index+1)/len(entries))
        st.session_state['detection_results']=rows
        st.session_state['detection_explanations']=explanations
        st.session_state['detection_signature']=signature
    rows=st.session_state.get('detection_results')
    if rows:
        table=pd.DataFrame(rows)
        st.dataframe(table,hide_index=True)
        st.download_button('Download predictions CSV',table.to_csv(index=False),'disease_predictions.csv',mime='text/csv')
        explanations=st.session_state.get('detection_explanations',{})
        if explanations:
            selected=st.selectbox('Image and model explanation',list(explanations),format_func=lambda value:f'{value[0]} · {value[1]}')
            item=explanations[selected]
            st.caption(f"Target: {item['target']}. Eigen-CAM is class-agnostic. A heatmap alone does not prove a diagnosis.")
            for method,heat in item['maps'].items():
                st.markdown(f'**{method}** · colour legend: blue low, red high')
                left,right=st.columns(2)
                left.image(item['image'],caption='Original',width='stretch')
                rendered=overlay(item['image'],heat,opacity)
                right.image(rendered,caption=method,width='stretch')
                for label,output in (('heatmap',np.uint8(np.clip(heat,0,1)*255)),('overlay',rendered)):
                    buffer=BytesIO(); Image.fromarray(output).save(buffer,format='PNG')
                    identifier=hashlib.sha256(selected[0].encode()).hexdigest()[:12]
                    st.download_button(f'Download {method} {label}',buffer.getvalue(),
                        f'{identifier}_{selected[1]}_{method.replace("+","plus")}_{label}.png',mime='image/png',
                        key=f'detect_{selected}_{method}_{label}')
        st.caption('Healthy is returned only when the model has a Healthy class. Calibration uses validation images only.')
