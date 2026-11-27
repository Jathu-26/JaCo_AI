from __future__ import annotations
from pathlib import Path, PurePosixPath
import pandas as pd
import plotly.express as px
import streamlit as st
from modules.labeling import unpack_uploads, read_manifest, save_labels, edit_saved_labels, add_labelled_to_training, library_path


def _manifest(upload) -> dict[str,str]:
    if upload is None: return {}
    table=pd.read_csv(upload)
    if not {'image_id','label'}.issubset(table.columns):
        raise ValueError('CSV must contain image_id,label columns')
    return dict(zip(table.image_id.astype(str),table.label.astype(str)))


def _preview(root: Path, images, classes, key_prefix: str, mapping: dict[str,str], batch: bool) -> dict[str,str | None]:
    options=['Unlabelled']+classes
    existing_by_hash={r['sha256']:r for r in read_manifest(root)}
    groups={}
    if batch:
        for item in images:
            group=str(PurePosixPath(item.name).parent)
            groups.setdefault(group,[]).append(item)
        st.caption('Assign a label to each folder. Folder-name matches are suggestions until you confirm the reviewed labels below.')
        for group,items in groups.items():
            inferred=next((x.inferred_label for x in items if x.inferred_label),None)
            default=options.index(inferred) if inferred in options else 0
            chosen=st.selectbox(f'{group} · {len(items)} images',options,index=default,key=f'{key_prefix}_group_{group}')
            if st.button(f'Apply {chosen} to {group}',key=f'{key_prefix}_apply_{group}'):
                for item in items: st.session_state[f'{key_prefix}_label_{item.sha256}']=chosen
                st.rerun()
    search=st.text_input('Search images',key=f'{key_prefix}_search')
    disease=st.selectbox('Filter by selected label',['All']+options,key=f'{key_prefix}_filter')
    visible=[]
    for item in images:
        chosen=st.session_state.get(f'{key_prefix}_label_{item.sha256}',item.inferred_label or mapping.get(item.name,mapping.get(PurePosixPath(item.name).name,'Unlabelled')))
        if search.lower() in item.name.lower() and (disease=='All' or chosen==disease): visible.append(item)
    page=st.number_input('Gallery page',1,max(1,(len(visible)+11)//12),1,key=f'{key_prefix}_page')
    st.caption(f'Showing {len(visible)} of {len(images)} images · page {page}')
    for offset in range((page-1)*12,min(page*12,len(visible)),4):
        for col,item in zip(st.columns(4),visible[offset:offset+4]):
            col.image(item.image,caption=item.name,width='stretch')
            default=existing_by_hash.get(item.sha256,{}).get('label') or item.inferred_label or mapping.get(item.name,mapping.get(PurePosixPath(item.name).name,'Unlabelled'))
            if default not in options: default='Unlabelled'
            key=f'{key_prefix}_label_{item.sha256}'
            if key not in st.session_state: st.session_state[key]=default
            col.selectbox('Disease label',options,key=key)
            if item.sha256 in existing_by_hash:
                col.caption(f"Saved as {existing_by_hash[item.sha256]['label'] or 'Unlabelled'} · ID {existing_by_hash[item.sha256]['image_id'][:10]}")
            elif item.inferred_label: col.caption('Folder suggestion — review before saving')
    assignments={}
    for item in images:
        value=st.session_state.get(f'{key_prefix}_label_{item.sha256}')
        if value is None:
            value=item.inferred_label or mapping.get(item.name,mapping.get(PurePosixPath(item.name).name,'Unlabelled'))
        assignments[item.sha256]=None if value=='Unlabelled' else value
    return assignments


def _upload_tab(root: Path, classes: list[str], batch: bool) -> None:
    prefix='lab_batch' if batch else 'lab_individual'
    mode=st.radio('Upload source',['Folder','ZIP archive','Multiple images'] if batch else ['One or multiple images'],horizontal=True,key=f'{prefix}_mode')
    if mode=='Folder': files=st.file_uploader('Drag or select a folder of images',type=['jpg','jpeg','png'],accept_multiple_files='directory',key=f'{prefix}_folder')
    elif mode=='ZIP archive': files=st.file_uploader('Drag a ZIP dataset here',type=['zip'],accept_multiple_files=True,key=f'{prefix}_zip')
    else: files=st.file_uploader('Drag one or more PNG/JPEG images here',type=['jpg','jpeg','png'],accept_multiple_files=True,key=f'{prefix}_files')
    with st.expander('Advanced: import labels from CSV'):
        csv_file=st.file_uploader('Optional existing CSV manifest',type=['csv'],key=f'{prefix}_csv')
        st.caption('CSV columns: image_id,label. The app generates its own persistent manifest when you save.')
    try: mapping=_manifest(csv_file)
    except ValueError as exc: st.error(str(exc)); return
    invalid=sorted({value for value in mapping.values() if value not in classes and value!='Unlabelled'})
    if invalid:
        st.error('CSV contains labels outside the configured disease classes: '+', '.join(invalid)); return
    source_name=st.text_input('Source dataset or collection',value='batch' if batch else 'individual',key=f'{prefix}_source')
    images,errors=unpack_uploads(files or [],classes,source_name.strip() or 'unspecified')
    capture_group=st.text_input('Optional source plant or capture group for this upload',key=f'{prefix}_capture_group')
    if capture_group:
        for item in images: item.source_group=capture_group.strip()
    st.write(f'Images ready for review: **{len(images)}**')
    if errors:
        st.warning(f'{len(errors)} files were rejected or duplicated'); st.dataframe(pd.DataFrame(errors),hide_index=True)
    if not images: return
    inferred=sum(item.inferred_label is not None for item in images)
    if inferred: st.info(f'{inferred} images have folder-name label suggestions. Confirm them after review before saving.')
    assignments=_preview(root,images,classes,prefix,mapping,batch)
    counts=pd.Series([label or 'Unlabelled' for label in assignments.values()]).value_counts()
    st.plotly_chart(px.bar(x=counts.index,y=counts.values,labels={'x':'Selected label','y':'Images'},title='Labels to save'),width='stretch')
    saved={r['sha256']:r for r in read_manifest(root)}
    conflicts=[item for item in images if item.sha256 in saved and (saved[item.sha256]['label'] or None)!=assignments[item.sha256]]
    if conflicts: st.warning(f'{len(conflicts)} images already have different saved labels.')
    confirmed=st.checkbox('I reviewed folder and CSV label suggestions',key=f'{prefix}_review') if (inferred or mapping) else True
    overwrite=st.checkbox('Confirm overwriting existing labels',key=f'{prefix}_overwrite') if conflicts else False
    if st.button('Save Labels',key=f'{prefix}_save',type='primary',disabled=not confirmed or (bool(conflicts) and not overwrite)):
        try:
            outcome=save_labels(root,images,assignments,classes,confirm_overwrite=overwrite)
            if (root/'profile.json').exists():
                from modules.studio import update_profile
                update_profile(root)
            st.session_state.pop('automated_run',None)
            st.success(f"Saved {outcome['saved']} new images; updated {outcome['updated']} labels. Manifest: {library_path(root)/'manifest.csv'}")
            if outcome['affected_splits']: st.warning('Prior results and models using these labels need reevaluation: '+', '.join(outcome['affected_splits']))
        except Exception as exc: st.error(str(exc))


def _saved_library(root: Path, classes: list[str]) -> None:
    st.subheader('Saved labelled image library')
    rows=read_manifest(root)
    a,b,c=st.columns(3)
    a.metric('Total images',len(rows)); b.metric('Labelled',sum(bool(r['label']) for r in rows)); c.metric('Unlabelled',sum(not r['label'] for r in rows))
    if not rows:
        st.info('No labels saved yet. Upload images above; the CSV manifest is created automatically.'); return
    count=pd.Series([r['label'] or 'Unlabelled' for r in rows]).value_counts()
    st.plotly_chart(px.bar(x=count.index,y=count.values,labels={'x':'Disease class','y':'Images'},title='Saved class distribution'),width='stretch')
    search=st.text_input('Search saved images',key='saved_search')
    filter_label=st.selectbox('Filter saved labels',['All','Unlabelled']+classes,key='saved_filter')
    visible=[r for r in rows if search.lower() in r['original_name'].lower() and (filter_label=='All' or (r['label'] or 'Unlabelled')==filter_label)]
    page=st.number_input('Saved-image page',1,max(1,(len(visible)+24)//25),1,key='saved_page')
    subset=visible[(page-1)*25:page*25]
    frame=pd.DataFrame([{'image_id':r['image_id'],'original_name':r['original_name'],'label':r['label'] or 'Unlabelled','source':r['source'],'updated_utc':r['updated_utc']} for r in subset])
    if frame.empty: st.info('No images match this filter.'); return
    edited=st.data_editor(frame,hide_index=True,width='stretch',disabled=['image_id','original_name','source','updated_utc'],
        column_config={'label':st.column_config.SelectboxColumn('Disease label',options=['Unlabelled']+classes,required=True)},key='saved_label_editor')
    edits={row['image_id']:None if row['label']=='Unlabelled' else row['label'] for _,row in edited.iterrows() if row['label']!=frame.loc[frame.image_id==row['image_id'],'label'].iloc[0]}
    if edits:
        st.warning(f'{len(edits)} existing labels will change. The image will remain in its original split if already split.')
        confirm=st.checkbox('Confirm changes to saved labels',key='saved_confirm')
        if st.button('Save corrected labels',disabled=not confirm,type='primary'):
            try:
                outcome=edit_saved_labels(root,edits,classes,confirm_overwrite=True)
                if (root/'profile.json').exists():
                    from modules.studio import update_profile
                    update_profile(root)
                st.session_state.pop('automated_run',None)
                st.success(f"Updated {outcome['updated']} labels")
                if outcome['affected_splits']: st.warning('Reevaluate affected splits: '+', '.join(outcome['affected_splits']))
                st.rerun()
            except Exception as exc: st.error(str(exc))
    selected=st.selectbox('Preview saved image',subset,format_func=lambda r:f"{r['original_name']} · {r['image_id'][:10]}")
    path=library_path(root)/(selected['label'] or 'Unlabelled')/(selected['image_id']+'.png')
    if path.is_file(): st.image(str(path),caption=f"{selected['original_name']} · {selected['label'] or 'Unlabelled'}",width=350)
    st.download_button('Download generated manifest CSV',(library_path(root)/'manifest.csv').read_bytes(),'dataset_manifest.csv',mime='text/csv')
    st.caption('Newly labelled library images are added only to the training split. Validation and test remain held out.')
    if st.button('Add reviewed labelled images to training split'):
        with st.spinner('Checking active splits for duplicates and adding reviewed images'):
            try:
                result=add_labelled_to_training(root,classes)
                if result['added']: st.session_state.pop('automated_run',None)
                st.success(f"Added {result['added']} training images; {result['already_present']} already present; {result['duplicate_rejected']} duplicates rejected.")
                if result['added']: st.warning('Existing models and experiments may need retraining or reevaluation; see the reevaluation flag.')
            except Exception as exc: st.error(str(exc))


def render(root: Path, classes: list[str]) -> None:
    st.subheader('Dataset Management · Image Labelling')
    st.write('Upload images, review disease labels, and save them to a persistent dataset library. Folder names are suggestions until you confirm them.')
    tabs=st.tabs(['Individual Images','Folder / Batch'])
    with tabs[0]: _upload_tab(root,classes,False)
    with tabs[1]: _upload_tab(root,classes,True)
    _saved_library(root,classes)
    with st.expander('Prepared split validation'):
        from modules.dataset import samples, leakage_report
        st.write({split:len(samples(root/'data',split,classes)) for split in ('train','validation','test')})
        if st.button('Check cross-split duplicates'):
            with st.spinner('Checking image hashes'): conflicts=leakage_report(root/'data',classes)
            st.write(f'{len(conflicts)} possible duplicate flags'); st.dataframe(pd.DataFrame(conflicts))
