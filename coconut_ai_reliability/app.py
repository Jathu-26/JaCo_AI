from __future__ import annotations
from io import BytesIO
from pathlib import Path
import json
import yaml
import numpy as np
import cv2
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import torch
from PIL import Image, ImageOps
from modules.preprocessing import read_image
from modules.model_loader import load_model
from modules.prediction import predict, logits_for, probabilities
from modules.robustness import corrupt, classification_metrics
from modules.background_analysis import interventions
from modules.image_tools import combined_effects, foreground_mask, separated_images, replace_background
from batch_dashboard import render as render_batch
from modules.gradcam_analysis import heatmaps, overlay
from modules.xai_faithfulness import curves
from modules.xai_alignment import alignment, background_attribution, stability
from modules.calibration import metrics, ece, fit_temperature
from modules.uncertainty import selective, risk_coverage, threshold_for_coverage, ood_detection
from modules.statistics import paired_bootstrap, mcnemar
from modules.reporting import record
from modules.dataset import samples, leakage_report
from modules.automated import class_metrics
from automated_dashboard import render as render_automated
from ui_components import NAVIGATION, design_system, header
from ui_pages import dashboard, dataset_management, dataset_splitting, training_page, trained_models, individual_results, experiment_history, reports
from labeling_ui import render as render_labeling
from studio_dashboard import render as render_studio
from duplicate_dashboard import render as render_duplicates
from export_dashboard import render as render_exports
from detection_dashboard import render as render_detection
from modules.studio import profiles, read_profile, active_config

ROOT = Path(__file__).resolve().parent
BASE_CONFIG = yaml.safe_load((ROOT/'config.yaml').read_text(encoding='utf-8'))
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
st.set_page_config(page_title='JaCo AI | Coconut Intelligence', page_icon='🥥', layout='wide')
st.session_state.setdefault('navigation','Dashboard')
st.session_state.setdefault('dark_theme',False)
STUDIO_PROFILES=profiles(ROOT)
pending_dataset=st.session_state.pop('activate_studio',None)
if pending_dataset:
    st.session_state['active_studio']=pending_dataset
    st.session_state['active_dataset_choice']=pending_dataset
    for old_key in ('automated_run','automated_images','detection_results','training_run_id','batch_run'):
        st.session_state.pop(old_key,None)
active_id=st.session_state.get('active_studio')
ACTIVE_ROOT=next((folder for folder in STUDIO_PROFILES if folder.name==active_id),None)
CONFIG=active_config(BASE_CONFIG,ACTIVE_ROOT)
DATA_ROOT=ACTIVE_ROOT or ROOT
st.sidebar.markdown('## 🌴 JaCo AI')
st.sidebar.caption('Coconut Intelligence & Deep Learning Platform')
profile_options=[None]+[folder.name for folder in STUDIO_PROFILES]
profile_index=profile_options.index(active_id) if active_id in profile_options else 0
profile_choice=st.sidebar.selectbox('Active dataset',profile_options,index=profile_index,key='active_dataset_choice',
    format_func=lambda choice: 'Legacy five-class dataset' if choice is None else read_profile(next(folder for folder in STUDIO_PROFILES if folder.name==choice))['name'])
if profile_choice!=active_id:
    st.session_state['active_studio']=profile_choice
    for old_key in ('automated_run','automated_images','detection_results','training_run_id','batch_run'):
        st.session_state.pop(old_key,None)
    st.rerun()
for group,entries in NAVIGATION.items():
    st.sidebar.caption(group.upper())
    for icon,label in entries:
        if st.sidebar.button(f'{icon}  {label}',key=f'nav_{label}',type='primary' if st.session_state['navigation']==label else 'secondary',width='stretch'):
            st.session_state['navigation']=label; st.rerun()
st.sidebar.divider()
st.session_state['dark_theme']=st.sidebar.toggle('Dark theme',value=st.session_state['dark_theme'])
design_system(st.session_state['dark_theme'])
model_names=list(CONFIG['models'])
selected_name=st.session_state.get('selected_model',model_names[0])
name = st.sidebar.selectbox('Selected model',model_names,index=model_names.index(selected_name) if selected_name in model_names else 0)
st.session_state['selected_model']=name
@st.cache_data(show_spinner=False)
def checkpoint_metadata(path: str, stamp: int) -> dict:
    return torch.load(path,map_location='cpu',weights_only=True).get('metadata',{})
checkpoint = ROOT/CONFIG['models'][name]
if checkpoint.is_file():
    try:
        checkpoint_meta=checkpoint_metadata(str(checkpoint),checkpoint.stat().st_mtime_ns)
        if checkpoint_meta.get('classes')==CONFIG['classes'] and checkpoint_meta.get('preprocessing'):
            CONFIG['preprocessing']=checkpoint_meta['preprocessing']
    except (ValueError,RuntimeError,OSError):
        pass
st.sidebar.caption(f'Device: {DEVICE} · Checkpoint: {checkpoint.name}')
page=st.session_state['navigation']
status='Completed' if st.session_state.get('automated_run') else 'Ready' if checkpoint.exists() else 'Checkpoint needed'
header(page,name,CONFIG['dataset_id'],status)
reassessment_flag=DATA_ROOT/'results'/'REEVALUATION_REQUIRED.json'
if reassessment_flag.is_file():
    st.warning('Dataset labels changed or new labelled training images were added. Review affected splits and rerun relevant training or evaluations before using older results.')

@st.cache_resource(show_spinner='Loading coconut-trained model')
def cached_model(model_name, path, stamp, model_config):
    return load_model(model_name, path, model_config, DEVICE)

def model_and_meta():
    if not checkpoint.exists():
        st.warning(f'Missing trained checkpoint: {checkpoint}. Train a model with train.py or add a compatible checkpoint.')
        st.stop()
    try: return cached_model(name, str(checkpoint), checkpoint.stat().st_mtime_ns, CONFIG)
    except Exception as exc: st.error(str(exc)); st.stop()

def image_input(label='Upload PNG or JPEG', key='image'):
    uploaded = st.file_uploader(label, type=['png','jpg','jpeg'], key=key)
    if uploaded is None: return None, None
    try: return read_image(uploaded.getvalue()), uploaded.name
    except ValueError as exc: st.error(str(exc)); return None, None

def download_image(label, image, filename, image_format='PNG', key=None):
    picture = Image.fromarray(image.astype(np.uint8))
    if image_format == 'JPEG' and picture.mode == 'RGBA':
        white = Image.new('RGB',picture.size,(255,255,255))
        white.paste(picture,mask=picture.getchannel('A'))
        picture = white
    out = BytesIO(); picture.save(out,format=image_format)
    st.download_button(label,out.getvalue(),filename,mime='image/jpeg' if image_format == 'JPEG' else 'image/png',key=key,width='stretch')


def image_card_preview(image):
    """Pad previews to one size while leaving downloaded pixels unchanged."""
    picture = Image.fromarray(image.astype(np.uint8))
    preview = ImageOps.contain(picture,(360,210))
    canvas = Image.new(picture.mode,(360,210),(245,250,247,0) if picture.mode == 'RGBA' else (245,250,247))
    canvas.paste(preview,((360-preview.width)//2,(210-preview.height)//2))
    return np.asarray(canvas)


@st.cache_data(show_spinner='Separating foreground and background')
def automatic_foreground(image_bytes: bytes) -> np.ndarray:
    return foreground_mask(read_image(image_bytes))

def dataset_batch(model, split, transform=None, model_config=None):
    items = samples(DATA_ROOT/'data',split,CONFIG['classes'])
    if not items: st.warning(f'No labelled images in data/{split}/<class name>/'); st.stop()
    labels=[]; logits=[]; ids=[]; latencies=[]
    progress=st.progress(0)
    for index,(path,label) in enumerate(items):
        image=read_image(path)
        if transform: image=transform(image,index)
        output,ms=logits_for(model,image,model_config or CONFIG,DEVICE)
        labels.append(label); logits.append(output); ids.append(str(path.relative_to(DATA_ROOT))); latencies.append(ms)
        progress.progress((index+1)/len(items))
    progress.empty()
    return np.asarray(labels),np.asarray(logits),ids,np.asarray(latencies)

def chart(x,y,xlabel,ylabel):
    fig,ax=plt.subplots(); ax.plot(x,y,marker='o'); ax.set(xlabel=xlabel,ylabel=ylabel); ax.grid(alpha=.25); st.pyplot(fig)
    buf=BytesIO(); fig.savefig(buf,format='png',bbox_inches='tight'); st.download_button('Download chart',buf.getvalue(),f'{ylabel.lower().replace(" ","_")}.png'); plt.close(fig)

if page in ('Dashboard','Home'):
    dashboard(CONFIG,DATA_ROOT)
elif page == 'Dataset Studio':
    render_studio(ROOT,ACTIVE_ROOT)
elif page == 'Dataset Management':
    render_labeling(DATA_ROOT,CONFIG['classes'])
elif page == 'Dataset Splitting':
    if ACTIVE_ROOT: render_studio(ROOT,ACTIVE_ROOT)
    else: dataset_splitting(CONFIG,ROOT)
elif page == 'Model Training':
    training_page(CONFIG,DATA_ROOT,DEVICE)
elif page == 'Trained Models':
    trained_models(CONFIG,DATA_ROOT)
elif page == 'Disease Detection':
    render_detection(CONFIG,checkpoint,name,DEVICE,cached_model)
elif page == 'Settings':
    st.subheader('Settings')
    st.json({'active_dataset':CONFIG['dataset_id'],'classes':CONFIG['classes'],
             'preprocessing':CONFIG['preprocessing'],'device':DEVICE})
elif page == 'Individual Image Results':
    individual_results(CONFIG)
elif page == 'Experiment History':
    experiment_history()
elif page == 'Export Reports':
    reports()
elif page == 'Export Results':
    render_exports()
elif page == 'Automated Testing':
    render_automated(CONFIG,DATA_ROOT,DEVICE,cached_model)
elif page == 'Image Processing':
    st.markdown('<div class="jaco-workspace-title"><strong>▧ Image Processing Workspace</strong><span>Adjust image effects, separate the subject, and download each result.</span></div>',unsafe_allow_html=True)
    single_tab, batch_tab = st.tabs(['Single Image', 'Batch Folder'])
    with single_tab:
        upload_col,controls_col = st.columns([1,1.2],gap='medium')
        image = None
        with upload_col:
            with st.container(border=True):
                st.subheader('⬆ Uploaded image')
                uploaded = st.file_uploader('Choose a PNG or JPEG',type=['png','jpg','jpeg'],key='image_tools_upload')
                if uploaded is not None:
                    try:
                        image_bytes = uploaded.getvalue()
                        image = read_image(image_bytes)
                        stem = Path(uploaded.name).stem
                        st.image(image,caption=uploaded.name,width='stretch')
                        st.success('Image ready for processing')
                    except ValueError as exc:
                        st.error(str(exc))
                else:
                    st.info('Upload an image to start. Processing does not require a trained model.')
        with controls_col:
            with st.container(border=True):
                st.subheader('⚙ Processing controls')
                output_format = st.selectbox('Download format',['PNG','JPEG'],key='image_tools_format')
                extension = 'png' if output_format == 'PNG' else 'jpg'
                brightness = st.slider('☀ Brightness factor',0.1,2.5,1.35,0.05,key='image_tools_brightness')
                blur = st.slider('◌ Blur strength',0.5,10.0,2.0,0.5,key='image_tools_blur')
                noise = st.slider('⁙ Noise strength',1,60,20,key='image_tools_noise')
                st.caption('Brightness below 1 darkens; above 1 brightens.')
                effects = st.multiselect('Combine two or three effects',['Brightness','Blur','Noise'],default=['Brightness','Blur'],key='image_tools_combined_effects')
                st.divider()
                st.markdown('**Change background**')
                background_choice = st.selectbox('Replacement',['Background color','Uploaded image','Blurred original'],key='image_tools_background_choice')
                background_color = st.color_picker('Choose background color','#2E86AB',key='image_tools_background_color') if background_choice == 'Background color' else None
                if background_choice == 'Background color':
                    st.caption('The original foreground stays visible; this color fills the background behind it.')
                background_file = st.file_uploader('Upload replacement background',type=['png','jpg','jpeg'],key='image_tools_background_upload') if background_choice == 'Uploaded image' else None
                mask_file = st.file_uploader('Optional foreground mask',type=['png','jpg','jpeg'],key='image_tools_mask')
                st.caption('Automatic separation is approximate. A white foreground on a black mask gives more precise selection.')
                invert_mask = st.checkbox('Invert foreground selection',key='image_tools_invert_mask')
                edge_adjustment = st.slider('Adjust mask edge (pixels)',-10,10,0,key='image_tools_mask_edge')
        results_col = st.container()
        with results_col:
            with st.container(border=True):
                st.subheader('▥ Results / Output')
                if image is None:
                    st.info('Processed images and separate download buttons will appear here after upload.')
                else:
                    with st.container(border=True):
                        st.markdown('**🌿 Disease detection result**')
                        if checkpoint.exists():
                            if st.button('Analyze uploaded image',key='image_tools_detect',width='stretch'):
                                try:
                                    active_model,_ = cached_model(name,str(checkpoint),checkpoint.stat().st_mtime_ns,CONFIG)
                                    st.session_state['image_tools_prediction'] = (image_bytes,name,checkpoint.stat().st_mtime_ns,CONFIG['dataset_id'],predict(active_model,image,CONFIG,DEVICE))
                                except Exception as exc:
                                    st.error(str(exc))
                            saved_prediction = st.session_state.get('image_tools_prediction')
                            if saved_prediction and saved_prediction[:4] == (image_bytes,name,checkpoint.stat().st_mtime_ns,CONFIG['dataset_id']):
                                st.metric('Prediction',saved_prediction[4]['class'])
                                st.progress(float(saved_prediction[4]['confidence']),text=f"Confidence: {saved_prediction[4]['confidence']:.1%}")
                        else:
                            st.caption('Train or load a model checkpoint to show a disease prediction.')
                    st.markdown('**Image outputs · preview and download**')
                    if output_format == 'JPEG':
                        st.caption('JPEG fills transparent areas with white. Choose PNG to keep transparency.')
                    variants = [
                        ('Original',image,'original'),
                        ('Blur',corrupt(image,'blur',blur),'blur'),
                        ('Brightness',corrupt(image,'brightness',brightness),'brightness'),
                        ('Noise',corrupt(image,'noise',noise,CONFIG['seed']),'noise'),
                    ]
                    if len(effects) >= 2:
                        suffix = '_'.join(effect.lower() for effect in effects)
                        variants.append(('Combined effects',combined_effects(image,[effect.lower() for effect in effects],brightness,blur,noise,int(CONFIG['seed'])),suffix))
                    else:
                        st.caption('Select at least two effects to create a combined image.')
                    try:
                        mask = foreground_mask(image,read_image(mask_file.getvalue())) if mask_file else automatic_foreground(image_bytes)
                        if invert_mask: mask = ~mask
                        if edge_adjustment:
                            kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*abs(edge_adjustment)+1,)*2)
                            mask=(cv2.dilate if edge_adjustment>0 else cv2.erode)(mask.astype(np.uint8),kernel)>0
                        if not mask.any() or mask.all(): raise ValueError('Corrected mask must contain both foreground and background')
                        foreground_image,background_image = separated_images(image,mask)
                        variants.extend([('Foreground only',foreground_image,'foreground'),('Background only',background_image,'background')])
                        replacement = None
                        if background_choice == 'Background color':
                            replacement = tuple(bytes.fromhex(background_color.lstrip('#')))
                        elif background_choice == 'Blurred original':
                            replacement = corrupt(image,'blur',10)
                        elif background_file is not None:
                            replacement = read_image(background_file.getvalue())
                        if replacement is not None:
                            result_label = 'Foreground + background color' if background_choice == 'Background color' else 'Foreground + new background'
                            result_suffix = 'foreground_background_color' if background_choice == 'Background color' else 'foreground_new_background'
                            variants.insert(1,(result_label,replace_background(image,mask,replacement),result_suffix))
                        elif background_choice == 'Uploaded image':
                            st.info('Upload a replacement background to create the combined result.')
                        with st.expander('View foreground selection'):
                            st.image(mask.astype(np.uint8)*255,caption='White = foreground',width=300)
                    except ValueError as exc:
                        st.warning(str(exc))
                    for start in range(0,len(variants),3):
                        for column,(label,variant,suffix) in zip(st.columns(3,gap='medium'),variants[start:start+3]):
                            with column:
                                with st.container(border=True):
                                    st.image(image_card_preview(variant),width='stretch')
                                    st.markdown(f'<div class="jaco-image-label">{label}</div>',unsafe_allow_html=True)
                                    download_image('↓ Download',variant,f'{stem}_{suffix}.{extension}',output_format,key=f'image_tools_download_{suffix}')
    with batch_tab:
        render_batch(DATA_ROOT, CONFIG['classes'], int(CONFIG['seed']))
elif page == 'Research Overview':
    st.write('Evaluate held-out coconut disease models for robustness, explanation quality and calibration. All displayed metrics are measured from supplied checkpoints and images.')
    st.info('Place labelled images in data/train, data/validation and data/test, each with subfolders matching config.yaml class names. Keep test images untouched until final evaluation.')
    st.write({'classes':CONFIG['classes'],'dataset':CONFIG['dataset_id'],'split':CONFIG['split_id'],'seed':CONFIG['seed']})
elif page == 'Dataset Explorer':
    counts=[{'split':s,'images':len(samples(DATA_ROOT/'data',s,CONFIG['classes']))} for s in ('train','validation','test')]
    st.dataframe(pd.DataFrame(counts))
    if st.button('Check cross-split duplicates'):
        conflicts=leakage_report(DATA_ROOT/'data',CONFIG['classes']); st.write(f'{len(conflicts)} possible cross-split duplicates'); st.dataframe(pd.DataFrame(conflicts))
elif page == 'Leakage Review':
    render_duplicates(DATA_ROOT, CONFIG['classes'], ROOT)
elif page == 'Model Evaluation':
    model,meta=model_and_meta(); image,image_id=image_input()
    if image is not None:
        st.image(image,caption=image_id,width=400)
        result=predict(model,image,CONFIG,DEVICE)
        st.metric('Prediction',result['class']); st.metric('Confidence',f"{result['confidence']:.3f}")
        st.dataframe(pd.DataFrame({'class':CONFIG['classes'],'probability':result['probabilities']}))
        download_image('Download original',image,'original.png')
    if st.button('Evaluate held-out test set'):
        y,z,ids,lat=dataset_batch(model,'test'); p=probabilities(z); pred=p.argmax(axis=1)
        st.write(class_metrics([{'true_index':int(actual),'pred_index':int(predicted)}
                                for actual,predicted in zip(y,pred)],CONFIG['classes']))
        st.metric('Mean inference latency (ms)',f'{lat.mean():.1f}')
        st.download_button('Download predictions',pd.DataFrame({'image_id':ids,'true':y,'predicted':pred,'confidence':p.max(axis=1)}).to_csv(index=False),'predictions.csv')
elif page == 'H1 — Robustness':
    model,meta=model_and_meta(); image,image_id=image_input()
    kind=st.selectbox('Corruption',['brightness','blur','noise'])
    levels={'brightness':[.5,.75,1,1.25,1.5],'blur':[1,2,3,4,5],'noise':[5,10,20,30,40]}[kind]
    severity=st.select_slider('Severity',options=levels,value=levels[2]); seed=st.number_input('Random seed',value=int(CONFIG['seed']))
    if image is not None:
        changed=corrupt(image,kind,severity,int(seed)); before=predict(model,image,CONFIG,DEVICE); after=predict(model,changed,CONFIG,DEVICE)
        a,b=st.columns(2); a.image(image,caption=f"Original: {before['class']} ({before['confidence']:.3f})"); b.image(changed,caption=f"Modified: {after['class']} ({after['confidence']:.3f})")
        st.write('Prediction changed:',before['class']!=after['class']); download_image('Download modified',changed,'modified.png')
        mask_file=st.file_uploader('Foreground mask for background experiments',type=['png','jpg','jpeg'])
        if mask_file:
            try:
                mask=read_image(mask_file.getvalue()); outputs=interventions(image,mask,int(seed)); baseline=before['probabilities']; rows=[]
                for label,variant in outputs.items():
                    r=predict(model,variant,CONFIG,DEVICE); rows.append({'intervention':label,'prediction':r['class'],'confidence':r['confidence'],'probability_change_L1':float(np.abs(r['probabilities']-baseline).sum())}); st.image(variant,caption=label,width=250)
                st.dataframe(pd.DataFrame(rows)); st.caption('Foreground control perturbs the foreground while keeping the background. Review mask quality before interpreting changes.')
            except ValueError as exc: st.error(str(exc))
    if st.button('Run dataset severity sweep'):
        y,clean,ids,_=dataset_batch(model,'test'); base=clean.argmax(axis=1); rows=[]
        for level in levels:
            yy,z,_,_=dataset_batch(model,'test',lambda im,i:corrupt(im,kind,level,int(seed)+i))
            values=classification_metrics(y,base,z.argmax(axis=1),len(CONFIG['classes']))
            rows.append({'severity':level,**{k:v for k,v in values.items() if k!='per_class_recall'}})
        df=pd.DataFrame(rows); st.dataframe(df); st.line_chart(df.set_index('severity')[['accuracy','macro_f1','flip_rate']]); st.download_button('Download sweep CSV',df.to_csv(index=False),'robustness.csv')
        st.caption('H1 thresholds: >5 percentage point macro-F1 reduction under moderate corruption; >10% background prediction flips. Use paired confidence intervals for conclusions.')
elif page == 'H2 — Explainability':
    model,meta=model_and_meta(); image,image_id=image_input()
    if image is not None:
        result=predict(model,image,CONFIG,DEVICE); target=int(result['probabilities'].argmax()); opacity=st.slider('Overlay opacity',0.0,1.0,.45)
        maps=heatmaps(model,name,image,CONFIG,DEVICE,target)
        columns=st.columns(3)
        for col,(method,heat) in zip(columns,maps.items()):
            col.image(overlay(image,heat,opacity),caption=method); col.download_button('Download heatmap array',BytesIO(np.asarray(heat).astype(np.float32).tobytes()).getvalue(),f'{method}.float32')
        st.caption('Eigen-CAM is class agnostic; Grad-CAM and Grad-CAM++ use the predicted class. Faithfulness uses the same fixed target, blurred baseline, regions and schedule.')
        if st.checkbox('Run insertion and deletion (computationally expensive)'):
            rows=[]
            for method,heat in maps.items():
                output=curves(model,image,heat,target,CONFIG,DEVICE); rows.append({'method':method,'insertion_auc':output['insertion_auc'],'deletion_auc':output['deletion_auc']})
                st.write(method); st.line_chart(pd.DataFrame({'fraction':output['fraction'],'insertion':output['insertion'],'deletion':output['deletion']}).set_index('fraction'))
            st.dataframe(pd.DataFrame(rows)); st.download_button('Download faithfulness CSV',pd.DataFrame(rows).to_csv(index=False),'faithfulness.csv')
        symptom=st.file_uploader('Expert symptom mask',type=['png','jpg','jpeg'],key='symptom'); foreground=st.file_uploader('Foreground mask',type=['png','jpg','jpeg'],key='foreground')
        threshold=st.slider('Heatmap threshold',0.0,1.0,.5)
        rows=[]
        for method,heat in maps.items():
            row={'method':method}
            try:
                if symptom: row.update(alignment(heat,read_image(symptom.getvalue()),threshold))
                if foreground: row['background_attribution']=background_attribution(heat,read_image(foreground.getvalue()))
            except ValueError as exc: st.error(str(exc))
            rows.append(row)
        st.dataframe(pd.DataFrame(rows))
        if st.checkbox('Explanation stability'):
            kind=st.selectbox('Perturbation',['brightness','blur','noise']); level=st.number_input('Severity',min_value=.1,value=1.25)
            changed=corrupt(image,kind,level,CONFIG['seed']); prediction=predict(model,changed,CONFIG,DEVICE)
            changed_maps=heatmaps(model,name,changed,CONFIG,DEVICE,target)
            st.write('Prediction changed:',prediction['class']!=result['class'])
            st.dataframe(pd.DataFrame([{'method':m,'spearman':stability(maps[m],changed_maps[m])} for m in maps]))
elif page == 'H3 — Calibration':
    active_run=st.session_state.get('automated_run')
    if active_run:
        st.subheader('Stored audit calibration and selective prediction')
        current_threshold=st.slider('Acceptance confidence threshold',0.0,1.0,.8,key='stored_h3_threshold')
        for audit_model,audit_data in active_run['models'].items():
            summary=audit_data['summary']['h3']
            st.write('Model:',audit_model)
            if summary:
                st.dataframe(pd.DataFrame([{'setting':'Before',**summary['before']},{'setting':'After',**summary['after']}]))
                labelled=[r for r in audit_data['results'] if r['true_index'] is not None]
                z=np.asarray([r['logits'] for r in labelled]); y=np.asarray([r['true_index'] for r in labelled]); p=probabilities(z,summary['temperature'])
                st.write('Selective prediction:',selective(p,y,current_threshold))
                st.bar_chart(pd.DataFrame({'confidence':p.max(axis=1)}))
                st.line_chart(pd.DataFrame({'coverage':summary['coverage_curve'],'risk':summary['risk_curve']}).set_index('coverage'))
                bins_table=pd.DataFrame(summary['reliability_bins'],columns=['left','right','count','accuracy','confidence'])
                st.bar_chart(bins_table[['accuracy','confidence']])
                st.dataframe(pd.DataFrame({'image_id':[r['image_id'] for r in labelled],'confidence':p.max(axis=1),
                    'decision':np.where(p.max(axis=1)>=current_threshold,'Accepted','Referred for Expert Review'),
                    'correct':p.argmax(axis=1)==y}))
            else: st.info('Labelled test and validation data are required for calibration metrics.')
    model,meta=model_and_meta(); bins=st.slider('ECE bins',2,30,15)
    if st.button('Evaluate validation and test calibration'):
        vy,vz,_,_=dataset_batch(model,'validation'); ty,tz,ids,_=dataset_batch(model,'test')
        temperature=fit_temperature(vz,vy); st.metric('Validation-fitted temperature',f'{temperature:.4f}')
        comparison=pd.DataFrame([{'setting':'before',**metrics(tz,ty,bins=bins)},{'setting':'after',**metrics(tz,ty,temperature,bins)}]); st.dataframe(comparison)
        p=probabilities(tz,temperature); score,diagram=ece(p,ty,bins)
        st.bar_chart(pd.DataFrame(diagram,columns=['left','right','count','accuracy','confidence'])[['accuracy','confidence']]); curve=risk_coverage(p,ty); chart(curve['coverage'],curve['risk'],'Coverage','Selective risk')
        threshold=threshold_for_coverage(probabilities(vz,temperature),.8)
        st.write('Validation threshold for 80% coverage:',threshold,'Test:',selective(p,ty,threshold),'AURC:',curve['aurc'])
        st.download_button('Download calibration CSV',comparison.to_csv(index=False),'calibration.csv')
        st.download_button('Download temperature JSON',json.dumps({'temperature':temperature,'fit_split':'validation','model':name,'checkpoint':checkpoint.name}),'temperature.json')
        st.caption('NLL is mean negative log probability of the true class; Brier is mean sum of squared errors across all classes. Positive temperature preserves top-1 class and accuracy.')
    st.subheader('Calibration under corruption')
    corruption=st.selectbox('Corruption for calibration sweep',['brightness','blur','noise'],key='h3corruption')
    if st.button('Run corruption calibration sweep'):
        vy,vz,_,_=dataset_batch(model,'validation'); temperature=fit_temperature(vz,vy)
        levels={'brightness':[1,.75,.5,1.25,1.5],'blur':[0,1,2,3,4],'noise':[0,5,10,20,30]}[corruption]
        rows=[]
        for level in levels:
            if corruption=='blur' and level==0:
                y,z,_,_=dataset_batch(model,'test')
            else:
                y,z,_,_=dataset_batch(model,'test',lambda im,i:corrupt(im,corruption,level,CONFIG['seed']+i))
            rows.append({'corruption':corruption,'severity':level,'temperature':temperature,**metrics(z,y,temperature,bins)})
        df=pd.DataFrame(rows); st.dataframe(df); st.line_chart(df.set_index('severity')[['ece','nll','brier']])
        st.download_button('Download corruption calibration CSV',df.to_csv(index=False),'corruption_calibration.csv')
    st.subheader('OOD confidence inspection')
    ood_files=st.file_uploader('Upload labelled OOD PNG/JPEG images',type=['png','jpg','jpeg'],accept_multiple_files=True,key='oodfiles')
    if ood_files and st.button('Evaluate OOD detection against labelled test split'):
        _,id_logits,_,_=dataset_batch(model,'test'); ood_logits=[]
        for file in ood_files:
            try: ood_logits.append(logits_for(model,read_image(file.getvalue()),CONFIG,DEVICE)[0])
            except ValueError as exc: st.error(f'{file.name}: {exc}')
        if ood_logits:
            id_p=probabilities(id_logits); ood_p=probabilities(np.asarray(ood_logits))
            st.write(ood_detection(id_p,ood_p)); st.caption('OOD score is 1 − maximum softmax probability. Results assess this score on the supplied OOD sample only.')
    image,image_id=image_input('Upload image for selective prediction or OOD inspection',key='h3image')
    if image is not None:
        threshold=st.slider('Expert review threshold',.5,.95,.8); result=predict(model,image,CONFIG,DEVICE)
        st.write(result['class'],result['confidence'])
        if result['confidence']<threshold: st.warning('Uncertain prediction — Expert review recommended.')
        st.caption('Softmax confidence does not establish OOD detection reliability. Labelled ID and OOD sets are required for AUROC/AUPR.')
elif page == 'Model Comparison':
    st.write('Use identical held-out test images for both model checkpoints. Metrics are displayed only after measured evaluation.')
    if st.button('Compare available models'):
        rows=[]
        for model_name,path in CONFIG['models'].items():
            full=ROOT/path
            if not full.exists(): continue
            model_config={**CONFIG,'preprocessing':checkpoint_metadata(str(full),full.stat().st_mtime_ns)['preprocessing']}
            model,_=cached_model(model_name,str(full),full.stat().st_mtime_ns,model_config)
            y,z,_,lat=dataset_batch(model,'test',model_config=model_config); result=metrics(z,y)
            baseline=class_metrics([{'true_index':int(actual),'pred_index':int(predicted)}
                                    for actual,predicted in zip(y,z.argmax(1))],CONFIG['classes'])
            rows.append({'model':model_name,**result,'macro_f1':baseline['macro_f1'],'latency_ms':lat.mean()})
        if rows: st.dataframe(pd.DataFrame(rows))
        else: st.warning('No compatible checkpoints available')
elif page == 'Statistical Analysis':
    st.write('Paired tests require predictions on the same held-out images. Bootstrap intervals show the difference between two prediction sets.')
    if st.button('Compare checkpoints statistically'):
        outputs=[]
        for model_name in ('resnet50','efficientnet_b0'):
            path=CONFIG['models'][model_name]
            full=ROOT/path
            if not full.exists(): st.warning(f'Missing {full}'); st.stop()
            model_config={**CONFIG,'preprocessing':checkpoint_metadata(str(full),full.stat().st_mtime_ns)['preprocessing']}
            model,_=cached_model(model_name,str(full),full.stat().st_mtime_ns,model_config)
            y,z,ids,_=dataset_batch(model,'test',model_config=model_config); outputs.append((y,z.argmax(1),ids))
        if outputs[0][2]!=outputs[1][2]: st.error('Test image identifiers differ'); st.stop()
        y,a,_=outputs[0]; b=outputs[1][1]
        st.write('Accuracy difference:',paired_bootstrap(y,a,b,seed=CONFIG['seed']))
        st.write('Macro-F1 difference:',paired_bootstrap(y,a,b,metric='macro_f1',seed=CONFIG['seed']))
        st.write('McNemar:',mcnemar(y,a,b))
        st.caption('Interpret p-values with planned comparisons and Holm correction. Three independent training seeds are recommended.')
else:
    st.write('Download measured results from each experiment page. Every research record should contain model, checkpoint, dataset, split, image ID, experiment, parameters, seed, metric, value and UTC timestamp.')
    st.download_button('Download experiment configuration',json.dumps(CONFIG,indent=2),'config.json')
    st.download_button('Download report template', '# Coconut AI Reliability Audit\n\nFill with exported measured results, sample sizes, confidence intervals, and limitations.\n','report.md')

