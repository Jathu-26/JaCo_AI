from __future__ import annotations
from datetime import datetime, timezone
from io import BytesIO
import base64
from pathlib import Path
from zipfile import ZipFile, BadZipFile
import json
import subprocess
import sys
import shutil
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import torch
from PIL import Image
from modules.dataset import samples, leakage_report
from modules.preprocessing import read_image
from modules.automated import collect_uploads
from training_manager import start_training, list_runs, read_run, request_cancel
from ui_components import metric_card, section, status_badge


def _run(): return st.session_state.get('automated_run')


def dashboard(config: dict, root: Path) -> None:
    run=_run(); counts={s:len(samples(root/'data',s,config['classes'])) for s in ('train','validation','test')}
    image_style=''
    preview=next(iter(samples(root/'data','train',config['classes'])),None)
    if preview:
        try:
            with Image.open(preview[0]) as preview_image:
                preview_image=preview_image.convert('RGB')
                preview_image.thumbnail((900,600))
                buffer=BytesIO(); preview_image.save(buffer,format='JPEG',quality=80)
            image_style=f' style="--hero-image:url(data:image/jpeg;base64,{base64.b64encode(buffer.getvalue()).decode()})"'
        except OSError:
            pass
    st.markdown(f'''<div class="jaco-hero">
      <div><div class="jaco-hero-kicker">JaCo AI · Coconut Intelligence</div>
      <h1>Coconut Intelligence &amp;<br><span>Deep Learning Platform</span></h1>
      <p><em>Detect. Process. Explain. Trust.</em></p>
      <p>Explore coconut disease detection, adjustable image processing, model explanations, and reliability assessment in one workspace.</p></div>
      <div class="jaco-hero-art"{image_style}><span>🌿 Coconut image analysis</span></div>
    </div>''',unsafe_allow_html=True)
    hero_actions=st.columns([1,1,2])
    if hero_actions[0].button('▶ Start analyzing',key='hero_detect',type='primary',width='stretch'):
        st.session_state['navigation']='Model Evaluation'; st.rerun()
    if hero_actions[1].button('▦ Process an image',key='hero_process',width='stretch'):
        st.session_state['navigation']='Image Processing'; st.rerun()
    features=[('🌿','Disease Detection','Identify a disease from an uploaded image using a trained model.'),
              ('▧','Image Processing','Adjust blur, brightness, noise, and background; download each image.'),
              ('◉','Explainable AI','Inspect Grad-CAM, Grad-CAM++, and Eigen-CAM results.'),
              ('◇','Model Reliability','Assess robustness, calibration, and research audit results.')]
    for col,(icon,title,description) in zip(st.columns(4),features):
        col.markdown(f'<div class="jaco-feature"><span>{icon}</span><strong>{title}</strong><p>{description}</p></div>',unsafe_allow_html=True)
    st.markdown('### Research status')
    models=[p for p in (root/'models').glob('*.pth')]
    all_results=[r for d in run['models'].values() for r in d['results']] if run else []
    baseline=next((d['summary']['baseline'] for d in run['models'].values() if d['summary']['baseline']),None) if run else None
    h3=next((d['summary']['h3'] for d in run['models'].values() if d['summary']['h3']),None) if run else None
    h1=next((d['summary']['h1'] for d in run['models'].values() if d['summary']['h1']),None) if run else None
    cards=[('▤','Total datasets','1' if sum(counts.values()) else 'Not Available','Local prepared dataset'),
           ('▦','Total images',str(sum(counts.values())) if sum(counts.values()) else 'Not Available','Images in train, validation and test'),
           ('◈','Trained models',str(len(models)),'Compatible checkpoint files present'),
           ('◷','Completed experiments',str(len(all_results)) if run else 'Not Available','Model-image evaluations from the current audit'),
           ('◎','Test accuracy',f"{baseline['accuracy']:.1%}" if baseline else 'Not Available','Accuracy requires labelled test images'),
           ('◉','Macro-F1',f"{baseline['macro_f1']:.3f}" if baseline else 'Not Available','Unweighted mean of per-class F1'),
           ('◐','Robustness degradation',f"{max((x['macro_f1_degradation'] for x in h1 if x['macro_f1_degradation'] is not None),default=0):.3f}" if h1 else 'Not Available','Maximum measured macro-F1 decrease among evaluated severities'),
           ('◌','Calibration ECE',f"{h3['after']['ece']:.3f}" if h3 else 'Not Available','ECE after validation-fitted temperature scaling')]
    for start in (0,4):
        cols=st.columns(4)
        for col,data in zip(cols,cards[start:start+4]):
            with col: metric_card(*data)
    section('Quick actions')
    actions=st.columns(4)
    for col,label,target in zip(actions,['Upload Dataset','Train Model','Run All Tests','View Results'],['Dataset Management','Model Training','Automated Testing','Individual Image Results']):
        if col.button(label,width='stretch'): st.session_state['navigation']=target; st.rerun()
    left,right=st.columns(2)
    with left:
        section('Dataset class distribution')
        rows=[{'class':cls,'split':s,'count':sum(1 for p in (root/'data'/s/cls).rglob('*') if p.suffix.lower() in ('.jpg','.jpeg','.png'))} for s in counts for cls in config['classes']]
        st.plotly_chart(px.bar(pd.DataFrame(rows),x='class',y='count',color='split',barmode='group'),width='stretch')
    with right:
        section('Research evaluation progress')
        for phase,done in [('Dataset prepared',sum(counts.values())>0),('Model trained',bool(models)),('H1 evaluated',bool(h1)),('H2 evaluated',bool(run and any(d['summary']['h2'] for d in run['models'].values()))),('H3 evaluated',bool(h3))]:
            st.write(('✅' if done else '○')+' '+phase)
        section('Recent training runs')
        recent=list_runs()[:3]
        st.dataframe(pd.DataFrame([{'run':r['run_id'],'model':r['options']['model'],'status':r['status']} for r in recent]),hide_index=True)
    if run:
        section('Recent testing experiment')
        st.write(f"{run['timestamp_utc']} · {run['tested']} model-image evaluations · {len(run['failures'])} recorded failures or unavailable tests")
        if len(run['models'])>1:
            values=[{'model':name,**(data['summary']['baseline'] or {})} for name,data in run['models'].items()]
            st.plotly_chart(px.bar(pd.DataFrame(values),x='model',y=[c for c in ('accuracy','macro_f1') if c in values[0]],barmode='group'),width='stretch')


def dataset_management(config: dict, root: Path) -> None:
    section('Dataset library','Inspect prepared splits and validate uploads before importing new data.')
    counts=[{'split':s,'images':len(samples(root/'data',s,config['classes']))} for s in ('train','validation','test')]
    cols=st.columns(3)
    for col,row in zip(cols,counts): col.metric(row['split'].title(),row['images'])
    source=st.radio('Input type',['ZIP or images','Local folder'],horizontal=True)
    files=st.file_uploader('Drag files here',type=['zip','png','jpg','jpeg'],accept_multiple_files=True,key='dataset_files') if source=='ZIP or images' else st.file_uploader('Select folder',type=['png','jpg','jpeg'],accept_multiple_files='directory',key='dataset_folder')
    manifest=st.file_uploader('Optional CSV manifest (image_id,label)',type=['csv'],key='dataset_manifest')
    mapping={}
    if manifest:
        try:
            table=pd.read_csv(manifest)
            if not {'image_id','label'}.issubset(table.columns): raise ValueError('CSV needs image_id,label columns')
            mapping=dict(zip(table.image_id.astype(str),table.label.astype(str)))
        except Exception as exc: st.error(str(exc)); return
    images,errors=collect_uploads(files or [],config['classes'],mapping)
    if images or errors:
        st.write(f'Valid unique images: **{len(images)}** · Duplicates/corrupt/label errors: **{len(errors)}**')
        if errors: st.dataframe(pd.DataFrame(errors))
        distribution=pd.Series([config['classes'][x.label] if x.label is not None else 'Unlabelled' for x in images]).value_counts()
        if not distribution.empty: st.plotly_chart(px.bar(x=distribution.index,y=distribution.values,labels={'x':'Class','y':'Images'}),width='stretch')
        search=st.text_input('Search preview filenames'); filtered=[x for x in images if search.lower() in x.image_id.lower()]
        page=st.number_input('Preview page',min_value=1,max_value=max(1,(len(filtered)+11)//12),value=1)
        for offset in range((page-1)*12,min(page*12,len(filtered)),4):
            for col,item in zip(st.columns(4),filtered[offset:offset+4]):
                col.image(item.image,caption=f'{item.image_id} · {config["classes"][item.label] if item.label is not None else "Unlabelled"}',width='stretch')
        if st.button('Save validated upload to dataset library',disabled=not images):
            library=root/'datasets'; folder=library/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'); folder.mkdir(parents=True)
            for item in images:
                target=folder/(config['classes'][item.label] if item.label is not None else 'Unlabelled')
                target.mkdir(exist_ok=True)
                name=Path(item.image_id).stem+'_'+item.digest[:10]+'.png'
                Image.fromarray(item.image).save(target/name)
            (folder/'manifest.csv').write_text(pd.DataFrame([{'image_id':x.image_id,'label':config['classes'][x.label] if x.label is not None else ''} for x in images]).to_csv(index=False),encoding='utf-8')
            st.success(f'Saved {len(images)} images to {folder}')
    if st.button('Run prepared-split leakage check'):
        with st.spinner('Checking image hashes across splits'):
            conflicts=leakage_report(root/'data',config['classes'])
        st.write(f'{len(conflicts)} cross-split duplicate flags'); st.dataframe(pd.DataFrame(conflicts))


def dataset_splitting(config: dict, root: Path) -> None:
    section('Dataset splitting','Existing train, validation and test folders are preserved. The split preview is based on the selected source library.')
    libraries=[p for p in (root/'datasets').iterdir() if p.is_dir()] if (root/'datasets').exists() else []
    existing={s:len(samples(root/'data',s,config['classes'])) for s in ('train','validation','test')}
    st.write('Active split:',existing)
    source=st.selectbox('Source dataset library',libraries,format_func=lambda p:p.name) if libraries else None
    train=st.slider('Training percentage',50,90,70); validation=st.slider('Validation percentage',5,30,15)
    test=100-train-validation
    if test<5: st.error('Testing percentage must be at least 5%'); return
    st.metric('Testing percentage',f'{test}%')
    st.plotly_chart(px.bar(x=['Train','Validation','Test'],y=[train,validation,test],labels={'x':'Split','y':'Percent'}),width='stretch')
    seed=st.number_input('Random seed',value=int(config['seed']))
    st.info('Group-aware perceptual hashing is used by prepare_dataset.py. Duplicate leakage is checked before training. Existing active splits are never replaced.')
    if source is not None:
        st.write('Source images by class:',{cls:len(list((source/cls).rglob('*.png'))) for cls in config['classes']})
    can_generate=source is not None and not any(existing.values())
    if st.button('Generate Dataset Split',disabled=not can_generate,help='Requires a saved dataset library and an empty active data split.'):
        with st.spinner('Generating a stratified, duplicate-grouped split'):
            completed=subprocess.run([sys.executable,str(root/'prepare_dataset.py'),'--source',str(source),'--seed',str(seed),
                '--train-fraction',str(train/100),'--validation-fraction',str(validation/100)],cwd=root,capture_output=True,text=True)
        if completed.returncode: st.error(completed.stderr or completed.stdout)
        else: st.success('Dataset split generated'); st.code(completed.stdout)
    if source is not None and any(existing.values()): st.caption('The active split already contains images. Archive it in a separate workspace before making another active split.')


@st.fragment(run_every='2s')
def training_page(config: dict, root: Path, device: str) -> None:
    section('Model training','Training runs in a background Python process. The page reads real epoch events and can request cancellation between batches.')
    active=next((r for r in list_runs() if r['status'] in ('running','cancelling')),None)
    if active: st.info(f"Active: {active['run_id']} · {active['status']}")
    with st.expander('Training configuration',expanded=True):
        a,b,c=st.columns(3)
        model=a.selectbox('Architecture',[*config['models'],'both']); epochs=b.number_input('Epochs',1,200,20); batch=c.selectbox('Batch size',[4,8,16,32],index=1)
        learning_rate=a.number_input('Learning rate',min_value=1e-6,max_value=.1,value=1e-4,format='%.6f')
        optimizer=b.selectbox('Optimizer',['AdamW','SGD']); image_size=c.selectbox('Image size',[128,160,192,224,256],index=3)
        early=a.number_input('Early stopping patience (0 disables)',0,50,0)
        augmentation=b.checkbox('Horizontal flip augmentation',value=True)
        selected_device=c.selectbox('Device',['auto','cpu']+(['cuda'] if torch.cuda.is_available() else []))
        weight_decay=a.number_input('Weight decay',0.0,.1,1e-4,format='%.6f')
        scheduler=b.selectbox('Learning rate schedule',['none','cosine','step'])
        pretrained=c.checkbox('ImageNet transfer learning',value=False,disabled=model=='jaco_cnn')
        seed=st.number_input('Random seed',value=int(config['seed']))
    options={'model':model,'epochs':int(epochs),'batch_size':batch,'learning_rate':float(learning_rate),'optimizer':optimizer,
             'image_size':image_size,'early_stopping':int(early),'augmentation':augmentation,'device':selected_device,'seed':int(seed),
             'weight_decay':float(weight_decay),'scheduler':scheduler,'pretrained':bool(pretrained),
             'data_root':str(root),'config':config}
    controls=st.columns(3)
    if controls[0].button('Start Training',type='primary',disabled=active is not None):
        try: st.session_state['training_run_id']=start_training(options)['run_id']; st.rerun()
        except Exception as exc: st.error(str(exc))
    run_id=st.session_state.get('training_run_id') or (active['run_id'] if active else None)
    if run_id:
        run=read_run(run_id)
        if controls[1].button('Stop Training',disabled=run['status']!='running'):
            try: request_cancel(run_id); st.warning('Cancellation requested. Training will stop after the current batch.'); st.rerun()
            except Exception as exc: st.error(str(exc))
        if controls[2].button('Refresh progress'): st.rerun()
        if run['status'] in ('cancelled','failed') and run.get('command'):
            if st.button('Resume interrupted training'):
                from training_manager import resume_training
                try: resume_training(run_id); st.rerun()
                except Exception as exc: st.error(str(exc))
        status_badge('PASS' if run['status']=='completed' else 'REVIEW' if run['status'] in ('running','cancelling') else 'FAIL')
        st.write(f"Run: {run_id} · Status: {run['status']} · PID: {run['pid']}")
        epochs_data=[e for e in run['events'] if e['event']=='epoch']
        batch_data=[e for e in run['events'] if e['event']=='batch']
        if batch_data:
            latest=batch_data[-1]
            st.progress(latest['batch']/max(latest['batches'],1),text=f"{latest['model']} · epoch {latest['epoch']} · batch {latest['batch']}/{latest['batches']}")
            st.write(f"Current training loss: {latest['train_loss']:.4f} · Training accuracy: {latest['train_accuracy']:.1%} · Estimated remaining: {latest['eta_seconds']:.0f} s")
        if epochs_data:
            frame=pd.DataFrame(epochs_data); total_epochs=run['options']['epochs']*(2 if run['options']['model']=='both' else 1)
            st.progress(min(1.,len(frame)/total_epochs),text=f"Epochs completed: {len(frame)} / {total_epochs}")
            cols=st.columns(4)
            for col,title,key in zip(cols,['Training loss','Validation loss','Validation accuracy','Validation Macro-F1'],['train_loss','validation_loss','validation_accuracy','validation_macro_f1']): col.metric(title,f"{frame.iloc[-1][key]:.4f}")
            st.metric('Elapsed time (s)',f"{frame.iloc[-1]['elapsed_seconds']:.1f}")
            st.line_chart(frame.set_index('epoch')[['train_loss','validation_loss']]); st.line_chart(frame.set_index('epoch')[['train_accuracy','validation_accuracy','validation_macro_f1']])
        if run['status']=='completed': st.success('Training completed. Best validation checkpoints are available in Trained Models.')
        with st.expander('Training logs'):
            log=Path(run['log_path']); st.code(log.read_text(encoding='utf-8',errors='replace')[-12000:] if log.exists() else 'No log yet')
    section('Recent runs')
    st.dataframe(pd.DataFrame([{'run_id':r['run_id'],'model':r['options']['model'],'status':r['status'],'started_utc':r['started_utc']} for r in list_runs()[:20]]),hide_index=True)


def trained_models(config: dict, root: Path) -> None:
    section('Trained models','Validation metrics are shown separately from final test metrics.')
    rows=[]
    for name,relative in config['models'].items():
        path=root/relative; row={'model':name,'checkpoint_status':'Available' if path.is_file() else 'Missing','checkpoint':str(path)}
        if path.is_file():
            try:
                blob=torch.load(path,map_location='cpu',weights_only=True); meta=blob.get('metadata',{})
                if meta.get('architecture')!=name or meta.get('classes')!=config['classes']:
                    row['checkpoint_status']='Incompatible class order or architecture'
                row.update({'dataset':meta.get('dataset_id'),'best_epoch':meta.get('best_epoch'),
                            'display_name':meta.get('display_name',name),
                            'validation_accuracy':meta.get('validation_accuracy'),'validation_macro_f1':meta.get('validation_macro_f1'),
                            'training_date':datetime.fromtimestamp(path.stat().st_mtime,timezone.utc).isoformat()})
            except Exception as exc: row['checkpoint_status']=f'Invalid: {exc}'
        rows.append(row)
    st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
    available=[r for r in rows if r['checkpoint_status']=='Available']
    if available:
        selected=st.selectbox('Select checkpoint',available,format_func=lambda r:r.get('display_name',r['model']))
        st.download_button('Export checkpoint',Path(selected['checkpoint']).read_bytes(),Path(selected['checkpoint']).name)
        display_name=st.text_input('Registry display name',value=selected.get('display_name',selected['model']))
        if st.button('Rename model entry'):
            path=Path(selected['checkpoint']); blob=torch.load(path,map_location='cpu',weights_only=True)
            blob['metadata']['display_name']=display_name.strip() or selected['model']
            temporary=path.with_suffix('.tmp'); torch.save(blob,temporary); temporary.replace(path); st.rerun()
        if st.button('Select for Testing'): st.session_state['selected_model']=selected['model']; st.session_state['navigation']='Automated Testing'; st.rerun()
        if st.button('Compare Models'): st.session_state['navigation']='Model Comparison'; st.rerun()
    else: st.info('No trained coconut checkpoint is available. Open Model Training to create one.')
    st.divider()
    st.markdown('**Import a compatible trained checkpoint**')
    import_arch=st.selectbox('Checkpoint architecture',list(config['models']),key='import_arch')
    uploaded=st.file_uploader('PyTorch checkpoint (.pth)',type=['pth'],key='import_checkpoint')
    target=root/config['models'][import_arch]
    overwrite=st.checkbox('Replace existing checkpoint',key='import_overwrite') if target.exists() else True
    if st.button('Validate and import checkpoint',disabled=uploaded is None or not overwrite):
        from modules.model_loader import load_model
        target.parent.mkdir(parents=True,exist_ok=True)
        temporary=target.with_suffix('.import.tmp')
        try:
            temporary.write_bytes(uploaded.getvalue())
            metadata=torch.load(temporary,map_location='cpu',weights_only=True)['metadata']
            validation_config={**config,'preprocessing':metadata['preprocessing']}
            load_model(import_arch,temporary,validation_config,'cpu')
            temporary.replace(target)
            st.success(f'Imported compatible checkpoint: {target.name}'); st.rerun()
        except Exception as exc:
            st.error(str(exc))
        finally:
            temporary.unlink(missing_ok=True)


def individual_results(config: dict) -> None:
    run=_run(); section('Individual image results')
    if not run: st.info('Run an automated audit first. Results stay available while this Streamlit session is open.'); return
    rows=[]
    for model,data in run['models'].items():
        for r in data['results']:
            rows.append({'image_id':r['image_id'],'model':model,'actual_class':r['true_label'],'predicted_class':r['predicted_label'],
                         'confidence':r['confidence'],'correct':r['correct'],'h1_status':r['h1_status'],'h2_assessment':r['h2_evaluation'],
                         'h3_decision':r['h3_decision'],'completion':'Complete' if not r['errors'] else 'Review'})
    frame=pd.DataFrame(rows); a,b,c,d=st.columns(4)
    query=a.text_input('Search filename'); model=b.selectbox('Model',['All']+list(run['models'])); disease=c.selectbox('Disease',['All']+config['classes']); status=d.selectbox('H1 status',['All','PASS','FAIL','REVIEW','NOT EVALUATED'])
    frame=frame[frame.image_id.str.contains(query,case=False,regex=False)]
    if model!='All': frame=frame[frame.model==model]
    if disease!='All': frame=frame[(frame.actual_class==disease)|(frame.predicted_class==disease)]
    if status!='All': frame=frame[frame.h1_status==status]
    frame=frame.sort_values('confidence',ascending=st.toggle('Sort confidence ascending',value=False))
    page=st.number_input('Page',1,max(1,(len(frame)+24)//25),1)
    st.dataframe(frame.iloc[(page-1)*25:page*25],hide_index=True,width='stretch')
    if frame.empty: return
    chosen=st.selectbox('Open detailed analysis',frame.apply(lambda r:f"{r['model']} · {r['image_id']}",axis=1).tolist())
    model_name,image_id=chosen.split(' · ',1)
    result=next(r for r in run['models'][model_name]['results'] if r['image_id']==image_id)
    image=st.session_state['automated_images'][image_id]
    tabs=st.tabs(['Overview','H1 Results','H2 Heatmaps','H2 Faithfulness','H3 Confidence','Experiment History'])
    with tabs[0]: st.image(image,width=400); st.write({k:result.get(k) for k in ('true_label','predicted_label','confidence','correct','h1_status','h2_evaluation','h3_decision')})
    with tabs[1]: st.dataframe(pd.DataFrame([{k:v for k,v in r.items() if k!='modified_logits'} for r in result['h1']]))
    with tabs[2]:
        from modules.gradcam_analysis import overlay
        opacity=st.slider('Heatmap opacity',0.,1.,.45)
        cols=st.columns(3)
        for col,x in zip(cols,result['h2']): col.image(overlay(image,x['heatmap'],opacity),caption=x['method'],width='stretch')
    with tabs[3]:
        for x in result['h2']:
            st.write(x['method'], 'Insertion AUC:',x['insertion_auc'],'Deletion AUC:',x['deletion_auc'])
            st.line_chart(pd.DataFrame({'fraction':x['fraction'],'insertion':x['insertion'],'deletion':x['deletion']}).set_index('fraction'))
    with tabs[4]: st.write('Class probabilities:'); st.dataframe(pd.DataFrame({'class':config['classes'],'probability':result['probabilities']})); st.write('Decision:',result['h3_decision'])
    with tabs[5]: st.json({'checkpoint':run['models'][model_name]['checkpoint'],'split_id':run['split_id'],'configuration':run['config'],'seed':run['seed'],'errors':result['errors']})


def experiment_history() -> None:
    section('Experiment history')
    run=_run()
    if run: st.json({k:v for k,v in run.items() if k not in ('models',)})
    rows=[{'run_id':r['run_id'],'model':r['options']['model'],'status':r['status'],'started_utc':r['started_utc']} for r in list_runs()]
    if rows: st.dataframe(pd.DataFrame(rows),hide_index=True)
    else: st.info('No training runs recorded yet.')


def reports() -> None:
    section('Research reports','Exports contain measured results from the current audit.')
    run=_run()
    if not run: st.info('Run an automated audit to generate a report.'); return
    from automated_dashboard import _report_pdf,_artifacts_zip
    model=st.selectbox('Model',['All']+list(run['models']))
    run_date=datetime.fromisoformat(run['timestamp_utc']).date()
    date=st.date_input('Experiment date',value=run_date)
    if date != run_date:
        st.info('No experiment from the selected date is stored in this session.'); return
    chosen_models=run['models'] if model=='All' else {model:run['models'][model]}
    view_run={**run,'models':chosen_models,'tested':sum(len(d['results']) for d in chosen_models.values())}
    st.write('Experiment:', 'H1, H2 and H3 according to saved configuration')
    st.write('Preview:',{'timestamp_utc':run['timestamp_utc'],'split_id':run['split_id'],'model_selection':model,'tested':view_run['tested'],'failures':len(run['failures'])})
    st.download_button('Download PDF report',_report_pdf(view_run),'research_report.pdf',mime='application/pdf')
    st.download_button('Download results ZIP',_artifacts_zip(view_run,st.session_state['automated_images']),'research_results.zip',mime='application/zip')
    st.download_button('Download JSON configuration',json.dumps({k:v for k,v in view_run.items() if k!='models'},indent=2),'experiment_config.json')

