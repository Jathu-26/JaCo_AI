"""Batch tab for the existing JaCo AI Image Processing Workspace."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import streamlit as st
from PIL import Image

from modules.batch_processing import OPERATIONS, archive, cancel, create_run, is_active, start, status

LABELS = {'noise': 'Noise', 'blur': 'Blur', 'brightness': 'Brightness',
          'foreground': 'Foreground', 'background': 'Background',
          'background_replaced': 'Background Replaced'}


def render(root: Path, classes: list[str], default_seed: int) -> None:
    st.caption('Every transformation starts from the original. Generated files are saved progressively under generated_datasets.')
    choices = ['Images or ZIP', 'Folder upload', 'Local dataset folder']
    if (root / 'profile.json').exists(): choices.append('Dataset Studio split')
    source = st.radio('Input source', choices, horizontal=True)
    files = []
    local = None
    if source == 'Images or ZIP':
        files = st.file_uploader('Drag and drop images or a ZIP dataset', type=['png', 'jpg', 'jpeg', 'zip'],
                                 accept_multiple_files=True, key='batch_files') or []
    elif source == 'Folder upload':
        files = st.file_uploader('Select a folder with disease class subfolders', type=['png', 'jpg', 'jpeg'],
                                 accept_multiple_files='directory', key='batch_folder') or []
    elif source == 'Local dataset folder':
        folder = st.text_input('Absolute local dataset folder path', key='batch_local_path')
        local = Path(folder) if folder else None
        st.caption('The folder must be accessible to the Streamlit server.')
    else:
        studio_split = st.selectbox('Dataset split to process', ['train', 'validation', 'test'])
        local = root / 'data' / studio_split
        st.caption(f'Using verified Dataset Studio images from {local}')
    if files:
        st.write(f'{len(files)} uploaded entries · {sum(f.size for f in files) / 1024**2:.1f} MB')
        previews = [f for f in files if Path(f.name).suffix.lower() in ('.png', '.jpg', '.jpeg')][:6]
        if previews:
            columns = st.columns(min(3, len(previews)))
            for index, file in enumerate(previews):
                columns[index % len(columns)].image(file, caption=file.name, width='stretch')

    operations = st.multiselect('Transformations', list(OPERATIONS), default=['noise', 'blur', 'brightness'],
                                 format_func=lambda op: LABELS[op])
    mode = st.radio('Severity mode', ['Custom single severity', 'Multiple severity levels'], horizontal=True)
    levels = {}
    if mode == 'Custom single severity':
        a, b, c = st.columns(3)
        levels['custom'] = {'noise': a.slider('Gaussian noise σ', 0.0, 80.0, 20.0, 1.0),
                            'blur': b.slider('Gaussian blur σ', 0.1, 15.0, 2.0, .1),
                            'brightness': c.slider('Brightness factor', .1, 2.5, 1.2, .05)}
    else:
        defaults = {'mild': (8.0, 1.0, .85), 'moderate': (20.0, 2.5, .65),
                    'severe': (40.0, 5.0, .4)}
        for name, values in defaults.items():
            st.markdown(f'**{name.title()}**')
            a, b, c = st.columns(3)
            levels[name] = {'noise': a.slider(f'{name} noise σ', 0.0, 80.0, values[0], 1.0),
                            'blur': b.slider(f'{name} blur σ', .1, 15.0, values[1], .1),
                            'brightness': c.slider(f'{name} brightness factor', .1, 2.5, values[2], .05)}
        st.caption('Brightness below 1 reduces light; above 1 increases it.')
    seed = st.number_input('Reproducible noise seed', value=default_seed, step=1)
    split = studio_split if source == 'Dataset Studio split' else st.selectbox('Source split', ['test', 'validation', 'train'], help='All variants of one source retain this split.')
    masks = []
    background_mode, background_color, background = 'color', '#2E86AB', None
    if any(op in operations for op in ('foreground', 'background', 'background_replaced')):
        masks = st.file_uploader('Optional corrected masks (white foreground, matching paths or unique filenames)',
                                 type=['png', 'jpg', 'jpeg'], accept_multiple_files=True, key='batch_masks') or []
        st.caption('Preview generated masks below. Upload corrected masks and create a new run when boundaries need adjustment.')
    if 'background_replaced' in operations:
        background_mode = st.radio('Replacement background', ['color', 'image'], horizontal=True)
        if background_mode == 'color':
            background_color = st.color_picker('Background colour', '#2E86AB')
        else:
            background = st.file_uploader('Custom background image', type=['png', 'jpg', 'jpeg'], key='batch_background')

    expected_input = len(files) if source == 'Folder upload' else sum(1 for f in files if Path(f.name).suffix.lower() != '.zip')
    expected_variants = sum(len(levels) if op in ('noise', 'blur', 'brightness') else 1 for op in operations)
    st.write(f'Selected transformations: **{", ".join(LABELS[op] for op in operations) or "none"}** · '
             f'Expected outputs: **{expected_input * expected_variants}** before ZIP or local folder inspection')
    if st.button('Start batch processing', type='primary', disabled=not operations or not (files or local), key='batch_start'):
        if background_mode == 'image' and background is None and 'background_replaced' in operations:
            st.error('Upload a replacement background image.')
        else:
            configuration = {'operations': operations, 'levels': levels, 'seed': int(seed), 'split': split,
                             'studio_source': source == 'Dataset Studio split',
                             'background_mode': background_mode, 'background_color': background_color,
                             'background_only_method': 'Replace foreground pixels with the original image-wide per-channel mean; no inpainting.'}
            try:
                run = create_run(root, files, configuration, classes, masks,
                                 background.getvalue() if background else None, local)
                st.session_state['batch_run'] = str(run)
                if status(run)['total_images']:
                    start(run)
                st.rerun()
            except (ValueError, OSError) as exc:
                st.error(str(exc))

    @st.fragment(run_every='2s')
    def show_run():
        run_name = st.session_state.get('batch_run')
        if not run_name:
            return
        run = Path(run_name)
        if not run.is_dir() or root.resolve() not in run.resolve().parents:
            return
        state = status(run)
        st.subheader('Batch processing dashboard')
        a, b, c, d = st.columns(4)
        a.metric('Uploaded images', state['total_images'])
        b.metric('Folders', state['folder_count'])
        c.metric('Completed', state['completed'])
        d.metric('Failed images', state.get('failed_images', 0))
        interrupted = state['state'] == 'running' and not is_active(run)
        st.caption(f"Valid image size: {state['total_bytes'] / 1024**2:.1f} MB · Expected outputs: {state['expected']} · Failed outputs: {state['failed']} · State: {'interrupted' if interrupted else state['state']}")
        st.progress(min(1.0, (state['completed'] + state['failed']) / max(state['expected'], 1)))
        st.write(f"Current operation: {state.get('current_operation') or '—'} · "
                 f"Speed: {state.get('speed', 0):.2f} outputs/s · Remaining: {state.get('eta_seconds', 0):.0f} s")
        run_config = json.loads((run / 'config.json').read_text(encoding='utf-8'))
        for operation in run_config['operations']:
            attempted = state.get('operation_progress', {}).get(operation, 0)
            total = state['total_images'] * (len(run_config['levels']) if operation in ('noise', 'blur', 'brightness') else 1)
            st.progress(min(1.0, attempted / max(total, 1)), text=f'{LABELS[operation]}: {attempted}/{total}')
        left, right = st.columns(2)
        if left.button('Cancel batch', disabled=not is_active(run)):
            cancel(run)
        if right.button('Resume batch', disabled=is_active(run) or state['state'] not in ('cancelled', 'ready', 'running')):
            start(run); st.rerun()
        if state['state'] == 'running':
            if st.button('Refresh progress'):
                st.rerun()
        if state['warnings']:
            with st.expander(f"Invalid file warnings ({len(state['warnings'])})"):
                st.write(state['warnings'])
        with st.expander('Processing logs'):
            st.code('\n'.join(state.get('logs', [])))
        manifest = run / 'manifest.csv'
        if manifest.exists():
            with manifest.open(newline='', encoding='utf-8') as handle:
                completed = [row for row in csv.DictReader(handle) if row['status'] == 'completed']
            if completed:
                st.subheader('Image previews and individual downloads')
                page_size = 100
                page_count = (len(completed) + page_size - 1) // page_size
                page = st.number_input('Gallery page', min_value=1, max_value=page_count, value=1)
                choices = completed[(page-1)*page_size:page*page_size]
                row = st.selectbox('Processed image', choices, format_func=lambda r: f"{r['operation']}/{r['severity']}/{r['image_id']}")
                image_path = run / row['output_path']
                if image_path.is_file():
                    st.image(str(image_path), width=360)
                    with image_path.open('rb') as stream:
                        st.download_button('Download selected image', stream, image_path.name, mime='image/png')
                if row['mask_path']:
                    mask_path = run / row['mask_path']
                    if mask_path.exists():
                        st.image(str(mask_path), caption='Saved segmentation mask', width=260)
        if state['state'] in ('completed', 'cancelled') and state['completed']:
            st.subheader('Download processed datasets')
            for operation in json.loads((run / 'config.json').read_text(encoding='utf-8'))['operations']:
                if st.button(f'Download {LABELS[operation]} Images', key=f'build_{operation}'):
                    path = archive(run, operation)
                    st.session_state[f'batch_zip_{operation}'] = str(path)
                path = Path(st.session_state.get(f'batch_zip_{operation}', ''))
                if path.is_file() and path.parent == run:
                    with path.open('rb') as stream:
                        st.download_button(f'Save {LABELS[operation]} ZIP', stream, path.name,
                                           mime='application/zip', key=f'download_{operation}')
            if st.button('Download All Processed Images'):
                st.session_state['batch_zip_all'] = str(archive(run))
            path = Path(st.session_state.get('batch_zip_all', ''))
            if path.is_file() and path.parent == run:
                with path.open('rb') as stream:
                    st.download_button('Save All Processed Images ZIP', stream, path.name, mime='application/zip')
            with manifest.open('rb') as stream:
                st.download_button('Download CSV processing manifest', stream, 'manifest.csv', mime='text/csv')
            with (run / 'config.json').open('rb') as stream:
                st.download_button('Download JSON configuration', stream, 'config.json', mime='application/json')
            st.caption('Generated variants are available in Automated Testing for H1, H2 and H3. Keep source IDs in one split.')

    show_run()
