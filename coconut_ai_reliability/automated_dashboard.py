from __future__ import annotations
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, ZIP_DEFLATED
import json
import hashlib
import platform
import time
import uuid
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
import streamlit as st
import torch
import torchvision
from modules.automated import collect_uploads, run_image, aggregate
from modules.calibration import fit_temperature
from modules.dataset import samples
from modules.prediction import logits_for
from modules.preprocessing import read_image
from modules.robustness import corrupt
from modules.gradcam_analysis import overlay
from modules.audit_store import list_runs, load_run, save_run


def _image_bytes(image: np.ndarray) -> bytes:
    buffer = BytesIO(); Image.fromarray(image.astype(np.uint8)).save(buffer, format='PNG'); return buffer.getvalue()


def _manifest(upload) -> dict[str, str]:
    if upload is None: return {}
    table = pd.read_csv(upload)
    if not {'image_id', 'label'}.issubset(table.columns):
        raise ValueError('Manifest must have image_id and label columns')
    return dict(zip(table.image_id.astype(str), table.label.astype(str)))


def _temperature(model, config, device, uploaded_validation, manifest, test_digests: set[str], root: Path) -> tuple[float | None, str]:
    if uploaded_validation:
        images, failures = collect_uploads(uploaded_validation, config['classes'], manifest)
        if failures: raise ValueError(f'Validation input errors: {failures[:3]}')
        pairs = [(im.image, im.label) for im in images if im.label is not None]
        source = 'uploaded validation set'
    else:
        items = samples(root/'data', 'validation', config['classes'])
        pairs = ((read_image(path), label) for path, label in items)
        source = 'local data/validation'
    logits=[]; labels=[]
    for image,label in pairs:
        if hashlib.sha256(image.tobytes()).hexdigest() in test_digests:
            raise ValueError('Validation and uploaded test sets contain the same image; temperature fitting stopped')
        logits.append(logits_for(model,image,config,device)[0]); labels.append(label)
    if not labels: return None, 'No labelled validation images; temperature not fitted'
    z = np.asarray(logits)
    y = np.asarray(labels)
    return fit_temperature(z, y), source


def _report_pdf(run: dict) -> bytes:
    buffer = BytesIO()
    with PdfPages(buffer) as pdf:
        fig, ax = plt.subplots(figsize=(8.3, 11.7)); ax.axis('off')
        lines = ['Automated Coconut AI Reliability Audit', '', f"Generated: {run['timestamp_utc']}",
                 f"Dataset split: {run['split_id']}", f"Images uploaded: {run['uploaded']}",
                 f"Successfully tested: {run['tested']}", f"Failed processing: {len(run['failures'])}",
                 f"Random seed: {run['seed']}", f"Software: Python {run['versions']['python']}; PyTorch {run['versions']['torch']}", '']
        for name, data in run['models'].items():
            lines += [f'Model: {name}', f"Checkpoint: {data['checkpoint']}",
                      f"Temperature source: {data['temperature_source']}",
                      f"Baseline: {json.dumps(data['summary']['baseline'])}",
                      f"H3: {json.dumps({k:v for k,v in (data['summary']['h3'] or {}).items() if k not in ('coverage_curve','risk_curve','reliability_bins')})}", '']
        lines += ['Interpretation: Results are measured on the supplied images.',
                  'Unlabelled images cannot support accuracy or calibration metrics.',
                  'Single-image XAI appearance does not establish explanation faithfulness.']
        ax.text(.04,.98,'\n'.join(lines),va='top',fontsize=9,wrap=True,transform=ax.transAxes)
        pdf.savefig(fig); plt.close(fig)
        for name, data in run['models'].items():
            fig, axes = plt.subplots(2,1,figsize=(8.3,11.7))
            h1 = pd.DataFrame(data['summary']['h1'])
            if not h1.empty:
                for kind, group in h1[h1['corruption'].isin(['brightness','blur','noise'])].groupby('corruption'):
                    axes[0].plot(range(len(group)),group['flip_rate'],marker='o',label=kind)
                axes[0].legend(); axes[0].set(title=f'{name}: prediction flip rate',xlabel='Severity index',ylabel='Flip rate')
            h3 = data['summary']['h3']
            if h3: axes[1].plot(h3['coverage_curve'],h3['risk_curve']); axes[1].set(title='Risk–coverage',xlabel='Coverage',ylabel='Selective risk')
            pdf.savefig(fig); plt.close(fig)
    return buffer.getvalue()


def _artifacts_zip(run: dict, image_lookup: dict[str,np.ndarray]) -> bytes:
    def safe_image_path(image_id: str) -> str:
        parts=[part for part in PurePosixPath(image_id.replace('\\','/')).parts if part not in ('','.','..')]
        folders=[part.replace(':','_') for part in parts[:-1]]
        stem=Path(parts[-1] if parts else 'image').stem.replace(':','_')
        suffix=hashlib.sha256(image_id.encode('utf-8')).hexdigest()[:12]
        return '/'.join([*folders,f'{stem}_{suffix}'])
    buffer=BytesIO()
    with ZipFile(buffer,'w',ZIP_DEFLATED) as archive:
        archive.writestr('audit.json',json.dumps(run,default=lambda obj: obj.tolist() if isinstance(obj,np.ndarray) else str(obj),indent=2))
        for model_name, data in run['models'].items():
            flat=[]; h1=[]; h2=[]
            for row in data['results']:
                flat.append({k:row.get(k) for k in ('image_id','model','true_label','predicted_label','raw_confidence','calibrated_confidence','correct','h1_status','h2_evaluation','h3_decision')})
                h1.extend(row['h1'])
                for x in row['h2']:
                    h2.append({k:v for k,v in x.items() if k not in ('heatmap','insertion','deletion','fraction')})
                    safe=safe_image_path(row['image_id'])
                    heat=x['heatmap']; method=x['method'].replace('+','plus')
                    archive.writestr(f'{model_name}/heatmaps/{safe}_{method}.png',_image_bytes(np.uint8(np.clip(heat,0,1)*255)))
                    archive.writestr(f'{model_name}/overlays/{safe}_{method}.png',_image_bytes(overlay(image_lookup[row['image_id']],heat,.45)))
            archive.writestr(f'{model_name}/images.csv',pd.DataFrame(flat).to_csv(index=False))
            archive.writestr(f'{model_name}/h1.csv',pd.DataFrame(h1).to_csv(index=False))
            archive.writestr(f'{model_name}/h2.csv',pd.DataFrame(h2).to_csv(index=False))
        for image_id,image in image_lookup.items():
            archive.writestr(f'originals/{safe_image_path(image_id)}.png',_image_bytes(image))
    return buffer.getvalue()


def render(config: dict, root: Path, device: str, cached_model) -> None:
    st.header('Automated research audit')
    saved_ids=list_runs(root)
    saved_id=st.selectbox('Saved audit', ['']+saved_ids, format_func=lambda value: value or 'Choose a saved audit') if saved_ids else ''
    if saved_id and st.button('Open saved audit'):
        saved, saved_images=load_run(root,saved_id)
        st.session_state['automated_run']=saved
        st.session_state['automated_images']=saved_images
    st.write('Upload images, a folder, or a labelled ZIP; select a model and click **RUN ALL TESTS**. H2 performs many model evaluations per image and can take a long time on CPU.')
    mode=st.radio('Upload mode',['Files / ZIP','Folder','Generated dataset'],horizontal=True)
    generated_source_ids={}; generated_masks={}
    if mode=='Files / ZIP':
        files=st.file_uploader('Test images or labelled ZIP',type=['jpg','jpeg','png','zip'],accept_multiple_files=True,key='auto_files')
    elif mode=='Folder':
        files=st.file_uploader('Test image folder',type=['jpg','jpeg','png'],accept_multiple_files='directory',key='auto_folder')
    else:
        runs=sorted((root/'generated_datasets').glob('*/manifest.csv')) if (root/'generated_datasets').exists() else []
        selected_run=st.selectbox('Generated dataset run',runs,format_func=lambda p:p.parent.name) if runs else None
        files=[]
        if selected_run:
            table=pd.read_csv(selected_run).fillna('')
            choices=sorted({(str(row.operation),str(row.severity)) for row in table.itertuples() if row.status=='completed'})
            chosen=st.selectbox('Transformation and severity',choices,format_func=lambda x:f'{x[0]} / {x[1]}') if choices else None
            if chosen:
                rows=table[(table.operation==chosen[0]) & (table.severity==chosen[1]) & (table.status=='completed')]
                if any(rows.split.astype(str)!='test'):
                    st.error('Generated audit input must be assigned to the test split. Select a test run.'); return
                class LocalImage:
                    def __init__(self,path,name,foreground=False): self.path,self.name,self.foreground=path,name,foreground
                    def getvalue(self):
                        if not self.foreground: return self.path.read_bytes()
                        # The audit expects RGB; make transparent foreground areas neutral.
                        with Image.open(self.path) as picture:
                            rgba=picture.convert('RGBA')
                            neutral=Image.new('RGBA',rgba.size,(128,128,128,255))
                            neutral.alpha_composite(rgba)
                            buffer=BytesIO(); neutral.convert('RGB').save(buffer,format='PNG')
                            return buffer.getvalue()
                for row in rows.itertuples():
                    path=selected_run.parent/row.output_path
                    if path.is_file():
                        files.append(LocalImage(path,row.image_id,chosen[0]=='foreground'))
                        generated_source_ids[row.image_id]=row.source_image_id
                        if row.mask_path and (selected_run.parent/row.mask_path).is_file():
                            generated_masks[row.image_id]=read_image(selected_run.parent/row.mask_path)
                st.caption(f'{len(files)} generated test images selected. Source IDs and class paths are preserved.')
    manifest_file=st.file_uploader('Optional test CSV manifest (image_id,label)',type=['csv'],key='auto_manifest')
    validation=st.file_uploader('Optional separate labelled validation ZIP or files for temperature fitting',type=['jpg','jpeg','png','zip'],accept_multiple_files=True,key='auto_validation')
    validation_manifest=st.file_uploader('Optional validation CSV manifest',type=['csv'],key='auto_validation_manifest')
    masks=st.file_uploader('Optional verified foreground masks, matched by image filename',type=['jpg','jpeg','png'],accept_multiple_files=True,key='auto_masks')
    symptom_masks=st.file_uploader('Optional expert symptom masks, matched by image filename',type=['jpg','jpeg','png'],accept_multiple_files=True,key='auto_symptoms')
    model_choice=st.selectbox('Model selection',[*config['models'],'Both models'])
    split_id=st.text_input('Test split identifier',value=config['split_id'])
    seed=st.number_input('Random seed',value=int(config['seed']))
    threshold=st.slider('Expert review confidence threshold',.5,.95,.8)
    steps=st.slider('Insertion/deletion steps',5,30,10)
    try: manifest=_manifest(manifest_file); val_manifest=_manifest(validation_manifest)
    except ValueError as exc: st.error(str(exc)); return
    images, input_failures=collect_uploads(files or [],config['classes'],manifest)
    st.write(f'Valid unique images: **{len(images)}** · Input failures / duplicates: **{len(input_failures)}**')
    if images:
        distribution=pd.Series([config['classes'][im.label] if im.label is not None else 'Unlabelled' for im in images]).value_counts()
        st.bar_chart(distribution)
    if input_failures: st.dataframe(pd.DataFrame(input_failures))
    selected=[name for name in ('resnet50','efficientnet_b0') if name in config['models']] if model_choice=='Both models' else [model_choice]
    buttons=st.columns(4)
    selected_run=None
    for col,label,flags in zip(buttons,['RUN ALL TESTS','Run H1','Run H2','Run H3'],[(True,True,True),(True,False,False),(False,True,False),(False,False,True)]):
        if col.button(label,type='primary' if label=='RUN ALL TESTS' else 'secondary'): selected_run=flags
    resume_run=None
    if saved_id and st.button('Resume saved audit with matching uploaded images'):
        prior,prior_images=load_run(root,saved_id)
        current={item.image_id:item.image for item in images}
        if set(current)!=set(prior_images) or any(not np.array_equal(current[key],prior_images[key]) for key in current):
            st.error('Upload the same test images used by this audit before resuming.')
        elif prior.get('status')=='completed':
            st.info('This audit is already complete.')
        else:
            resume_run=prior
            selected_run=tuple(prior['config'][key] for key in ('h1','h2','h3'))
            selected=prior['config']['models']
    if selected_run:
        if not images: st.error('Upload at least one valid image'); return
        missing=[name for name in selected if not (root/config['models'][name]).is_file()]
        if missing: st.error(f'Missing trained coconut checkpoint(s): {missing}. Train or add them before testing.'); return
        mask_lookup={**generated_masks,**{Path(f.name).stem:read_image(f.getvalue()) for f in (masks or [])}}
        symptom_lookup={Path(f.name).stem:read_image(f.getvalue()) for f in (symptom_masks or [])}
        mask_hashes={key:hashlib.sha256(value.tobytes()).hexdigest() for key,value in mask_lookup.items()}
        symptom_hashes={key:hashlib.sha256(value.tobytes()).hexdigest() for key,value in symptom_lookup.items()}
        if validation:
            validation_signature=[(file.name,hashlib.sha256(file.getvalue()).hexdigest()) for file in validation]
        else:
            validation_signature=[(str(path),path.stat().st_size,path.stat().st_mtime_ns)
                                  for path,_ in samples(root/'data','validation',config['classes'])]
        validation_signature=hashlib.sha256(json.dumps({'images':validation_signature,'labels':val_manifest},sort_keys=True).encode()).hexdigest()
        checkpoint_signatures={key:(root/config['models'][key]).stat().st_mtime_ns
                               for key in selected}
        if resume_run and (resume_run['config'].get('foreground_mask_hashes',{})!=mask_hashes or
                           resume_run['config'].get('symptom_mask_hashes',{})!=symptom_hashes or
                           resume_run['config'].get('validation_signature')!=validation_signature or
                           resume_run['config'].get('checkpoint_signatures')!=checkpoint_signatures):
            st.error('The masks, validation inputs or checkpoints differ from this audit. Resume requires the original inputs.'); return
        from datetime import datetime,timezone
        run=resume_run or {'run_id':uuid.uuid4().hex,'status':'running','timestamp_utc':datetime.now(timezone.utc).isoformat(),'uploaded':len(images)+len(input_failures),'tested':0,'failures':input_failures.copy(),
             'split_id':split_id,'seed':int(seed),'config':{'h1':selected_run[0],'h2':selected_run[1],'h3':selected_run[2],
             'threshold':threshold,'faithfulness_steps':steps,'models':selected,
             'foreground_mask_hashes':mask_hashes,'symptom_mask_hashes':symptom_hashes,
             'validation_signature':validation_signature,'checkpoint_signatures':checkpoint_signatures},
             'source_image_ids':generated_source_ids,
             'versions':{'python':platform.python_version(),'torch':torch.__version__,'torchvision':torchvision.__version__,'streamlit':st.__version__},'models':{}}
        image_lookup={item.image_id:item.image for item in images}
        save_run(root,run,image_lookup)
        start=time.perf_counter(); progress=st.progress(0); total=len(images)*len(selected)
        done=sum(len(data['results']) for data in run['models'].values())
        for model_name in selected:
            path=root/config['models'][model_name]
            try:
                checkpoint_meta=torch.load(path,map_location='cpu',weights_only=True)['metadata']
                model_config={**config,'preprocessing':checkpoint_meta['preprocessing']}
                model,meta=cached_model(model_name,str(path),path.stat().st_mtime_ns,model_config)
            except Exception as exc: st.error(f'{model_name}: {exc}'); return
            previous=run['models'].get(model_name,{})
            temperature=previous.get('temperature'); temperature_source=previous.get('temperature_source','Not fitted')
            if selected_run[2] and not previous:
                try: temperature,temperature_source=_temperature(model,model_config,device,validation,val_manifest,{item.digest for item in images},root)
                except Exception as exc: run['failures'].append({'image_id':'validation','stage':f'{model_name} temperature','reason':str(exc)})
                if temperature is None:
                    run['failures'].append({'image_id':'validation','stage':f'{model_name} H3 calibration','reason':temperature_source if temperature_source != 'Not fitted' else 'Temperature fitting failed'})
            results=previous.get('results',[])
            run['models'][model_name]={'checkpoint':str(path),'checkpoint_metadata':meta,'temperature':temperature,
                'temperature_source':temperature_source,'results':results,'summary':previous.get('summary')}
            for item in images:
                if any(row['image_id']==item.image_id for row in results):
                    continue
                try:
                    result=run_image(model,model_name,item,model_config,device,*selected_run,
                        foreground=mask_lookup.get(item.image_id,mask_lookup.get(Path(item.image_id).stem)),symptom=symptom_lookup.get(Path(item.image_id).stem),
                        threshold=run['config']['threshold'],steps=run['config']['faithfulness_steps'],seed=run['seed'],temperature=temperature)
                    results.append(result)
                    run['failures'].extend({'image_id':item.image_id,'model':model_name,**error} for error in result['errors'])
                except Exception as exc:
                    run['failures'].append({'image_id':item.image_id,'model':model_name,'stage':'baseline','reason':str(exc)})
                done+=1; progress.progress(done/total)
                run['tested']=done
                save_run(root,run,image_lookup)
            run['models'][model_name]['summary']=aggregate(results,config['classes'],temperature if selected_run[2] else None)
            save_run(root,run,image_lookup)
        progress.empty(); run['tested']=sum(len(data['results']) for data in run['models'].values()); run['duration_seconds']=time.perf_counter()-start
        run['status']='completed' if run['tested']==total else 'partial'
        save_run(root,run,image_lookup)
        st.session_state['automated_run']=run
        st.session_state['automated_images']={item.image_id:item.image for item in images}
    run=st.session_state.get('automated_run')
    if not run: return
    st.subheader('Overview')
    st.caption(f"Saved audit {run.get('run_id','session only')} · Started {run['timestamp_utc']} · Status {run.get('status','completed')}. Results belong to this audit's saved inputs and checkpoints.")
    a,b,c,d=st.columns(4); a.metric('Uploaded images',run['uploaded']); b.metric('Model-image evaluations',run['tested']); c.metric('Failures / unevaluated tests',len(run['failures'])); d.metric('Execution time (s)',f"{run.get('duration_seconds',0):.1f}")
    for model_name,data in run['models'].items():
        st.subheader(model_name)
        summary=data.get('summary')
        if summary is None:
            st.info('This model is still processing. Resume the saved audit to finish its summary.'); continue
        st.write('Checkpoint:',data['checkpoint']); st.write('Baseline:',summary['baseline'] or 'Labels unavailable')
        tabs=st.tabs(['H1 robustness','H2 explanations','H3 calibration','Per-image explorer'])
        with tabs[0]:
            h1=pd.DataFrame(summary['h1']); st.dataframe(h1)
            if not h1.empty:
                for kind,group in h1[h1.corruption.isin(['brightness','blur','noise'])].groupby('corruption'):
                    st.write(kind)
                    chart_data=group.melt(id_vars=['severity'],value_vars=[c for c in ('corrupted_accuracy','corrupted_macro_f1','flip_rate') if c in group],var_name='metric',value_name='value')
                    st.plotly_chart(px.line(chart_data,x='severity',y='value',color='metric',markers=True,title=f'{model_name}: {kind}'),width='stretch')
        with tabs[1]:
            st.dataframe(pd.DataFrame(summary['h2']))
            st.dataframe(pd.DataFrame(summary['h2_comparisons']))
            st.caption('Eigen-CAM is class agnostic. Heatmap appearance and symptom overlap alone do not prove faithfulness.')
        with tabs[2]:
            h3=summary['h3']
            if h3:
                st.write('Validation-fitted temperature:',h3['temperature'],'Source:',data['temperature_source'])
                st.dataframe(pd.DataFrame([{'setting':'before',**h3['before']},{'setting':'after',**h3['after']}]))
                st.line_chart(pd.DataFrame({'coverage':h3['coverage_curve'],'risk':h3['risk_curve']}).set_index('coverage'))
                bins=pd.DataFrame(h3['reliability_bins'],columns=['left','right','count','accuracy','confidence'])
                st.bar_chart(bins[['accuracy','confidence']]); st.write('AURC:',h3['aurc'])
            else: st.info('Calibration metrics require labelled test images and labelled validation images.')
            if summary['h3_corruption']:
                st.write('Calibration under corruption')
                st.dataframe(pd.DataFrame(summary['h3_corruption']))
        with tabs[3]:
            rows=data['results']; table=pd.DataFrame([{k:r.get(k) for k in ('image_id','model','true_label','predicted_label','raw_confidence','calibrated_confidence','correct','h1_status','h2_evaluation','h3_decision')} for r in rows])
            search=st.text_input('Search filename',key=f'search_{model_name}'); disease=st.selectbox('Disease filter',['All']+config['classes'],key=f'disease_{model_name}')
            incorrect=st.checkbox('Incorrect only',key=f'incorrect_{model_name}'); failures=st.checkbox('Robustness failures only',key=f'failures_{model_name}')
            filtered=table[table.image_id.str.contains(search,case=False,regex=False)]
            if disease!='All': filtered=filtered[(filtered.true_label==disease)|(filtered.predicted_label==disease)]
            if incorrect: filtered=filtered[filtered.correct==False]
            if failures: filtered=filtered[filtered.h1_status=='FAIL']
            st.dataframe(filtered)
            if not filtered.empty:
                selected=st.selectbox('Open image report',filtered.image_id.tolist(),key=f'open_{model_name}')
                detail=next(r for r in rows if r['image_id']==selected); original=st.session_state.get('automated_images',{}).get(selected)
                if original is None: st.warning('The saved source image is unavailable.'); continue
                st.image(original,caption=selected,width=400)
                st.write({k:detail.get(k) for k in ('true_label','predicted_label','confidence','correct','h1_status','h2_evaluation','h3_decision')})
                for test in detail['h1']:
                    with st.expander(f"{test['corruption']} {test['severity']}: {test['modified_prediction']}"):
                        if test['corruption'] in ('brightness','blur','noise'):
                            st.image(corrupt(original,test['corruption'],test['severity'],run['seed']),width=300)
                        st.json({k:v for k,v in test.items() if k not in ('modified_logits',)})
                for x in detail['h2']:
                    with st.expander(x['method']):
                        st.image(overlay(original,x['heatmap'],.45),width=400)
                        st.line_chart(pd.DataFrame({'fraction':x['fraction'],'insertion':x['insertion'],'deletion':x['deletion']}).set_index('fraction'))
                        st.write({k:v for k,v in x.items() if k not in ('heatmap','insertion','deletion','fraction')})
    if run['failures']:
        st.subheader('Failed and unavailable tests'); st.dataframe(pd.DataFrame(run['failures']))
    st.subheader('Research exports')
    images=st.session_state['automated_images']
    st.download_button('Download results and heatmaps ZIP',_artifacts_zip(run,images),'coconut_audit_results.zip',mime='application/zip')
    if run.get('status')=='completed':
        st.download_button('Download PDF report',_report_pdf(run),'coconut_audit_report.pdf',mime='application/pdf')

