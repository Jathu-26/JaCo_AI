"""Dataset Studio profile and class controls."""
from __future__ import annotations

from pathlib import Path
import streamlit as st
import pandas as pd

from modules.studio import DEFAULT_CLASSES, create_profile, delete_image, edit_image, export_dataset, inspect_library, read_profile, rename_class, update_profile
from modules.labeling import read_manifest, library_path, set_verification, edit_saved_labels
from modules.studio_split import split_studio


def render(root: Path, active: Path | None) -> None:
    st.subheader('Dataset Studio')
    st.caption('Create a labelled dataset, verify its images, prepare held-out splits, and train your own classifiers.')
    with st.expander('Create a dataset', expanded=active is None):
        name = st.text_input('Dataset name', key='studio_new_name')
        classes = st.text_area('Initial classes, one per line', value='\n'.join(DEFAULT_CLASSES), key='studio_new_classes')
        if st.button('Create dataset', type='primary'):
            try:
                folder = create_profile(root, name, [line.strip() for line in classes.splitlines() if line.strip()])
                st.session_state['activate_studio'] = folder.name
                st.rerun()
            except ValueError as exc: st.error(str(exc))
    if active is None:
        st.info('Create or select a dataset in the sidebar to start.')
        return
    profile = read_profile(active)
    st.write(f"**{profile['name']}** · Version {profile['version']} · {len(profile['classes'])} classes · Split: {profile['split_id'] or 'not prepared'}")
    tabs = st.tabs(['Classes', 'Images', 'Split and export'])
    with tabs[0]:
        st.dataframe(pd.DataFrame({'class': profile['classes'], 'index': range(len(profile['classes']))}), hide_index=True)
        new_class = st.text_input('Add disease or pest class')
        if st.button('Add class'):
            try:
                update_profile(active, classes=profile['classes'] + [new_class]); st.rerun()
            except ValueError as exc: st.error(str(exc))
        old = st.selectbox('Class to rename', profile['classes'])
        new = st.text_input('New class name')
        if st.button('Rename class'):
            try:
                rename_class(active, old, new); st.rerun()
            except (ValueError, FileExistsError) as exc: st.error(str(exc))
        st.caption('Class changes invalidate checkpoints trained with the prior ordered class list.')
    with tabs[1]:
        rows = read_manifest(active)
        a, b, c = st.columns(3)
        a.metric('Images', len(rows))
        b.metric('Labelled', sum(bool(row['label']) for row in rows))
        c.metric('Unlabelled', sum(not row['label'] for row in rows))
        if rows:
            st.bar_chart(pd.Series([row['label'] or 'Unlabelled' for row in rows]).value_counts())
            if st.button('Check duplicates and corrupt images'):
                st.session_state['studio_quality'] = (active.name, profile['version'], inspect_library(active))
            cached_quality = st.session_state.get('studio_quality')
            if cached_quality and cached_quality[:2] == (active.name, profile['version']):
                issues = cached_quality[2]
                st.write(f'{len(issues)} quality flags')
                if issues: st.dataframe(pd.DataFrame(issues), hide_index=True)
            search = st.text_input('Search images', key='studio_search')
            label = st.selectbox('Filter by class', ['All', 'Unlabelled'] + profile['classes'])
            verified = st.selectbox('Verification', ['All', 'Verified', 'Not verified'])
            visible = [row for row in rows if search.lower() in row['original_name'].lower()
                       and (label == 'All' or (row['label'] or 'Unlabelled') == label)
                       and (verified == 'All' or (row['reviewed'] == 'true') == (verified == 'Verified'))]
            page = st.number_input('Gallery page', 1, max(1, (len(visible) + 19) // 20), 1)
            chosen = visible[(page - 1) * 20:page * 20]
            st.dataframe(pd.DataFrame(chosen), hide_index=True)
            selected_ids = st.multiselect('Select images for a batch action',
                [row['image_id'] for row in chosen], format_func=lambda image_id: next(
                    row['original_name'] for row in chosen if row['image_id'] == image_id))
            if selected_ids:
                action = st.selectbox('Batch action', ['Mark verified', 'Mark not verified', 'Relabel', 'Delete'])
                target_label = st.selectbox('New label', ['Unlabelled'] + profile['classes']) if action == 'Relabel' else None
                confirm = st.checkbox(f'Confirm {action.lower()} for {len(selected_ids)} images')
                if st.button('Apply batch action', disabled=not confirm):
                    try:
                        if action == 'Mark verified': set_verification(active, selected_ids, True)
                        elif action == 'Mark not verified': set_verification(active, selected_ids, False)
                        elif action == 'Relabel':
                            edit_saved_labels(active, {image_id: None if target_label == 'Unlabelled' else target_label
                                                       for image_id in selected_ids}, profile['classes'], True)
                            update_profile(active)
                        else:
                            for image_id in selected_ids: delete_image(active, image_id)
                        st.rerun()
                    except (ValueError, OSError) as exc: st.error(str(exc))
            if chosen:
                selected = st.selectbox('Preview image', chosen, format_func=lambda row: row['original_name'])
                path = library_path(active) / (selected['label'] or 'Unlabelled') / (selected['image_id'] + '.png')
                if path.is_file(): st.image(str(path), width=320)
                st.caption(f"ID: {selected['image_id']} · {selected['width']} × {selected['height']} · Group: {selected['source_group'] or 'unspecified'}")
                rotation = st.selectbox('Rotate image', [0, 90, 180, 270])
                crop = st.slider('Crop edges (%)', 0, 40, 0)
                if st.button('Save image edit', disabled=rotation == 0 and crop == 0):
                    try: edit_image(active, selected['image_id'], rotation, crop); st.rerun()
                    except (ValueError, OSError) as exc: st.error(str(exc))
                if st.button('Delete selected image'):
                    delete_image(active, selected['image_id']); st.rerun()
            st.caption('Use Dataset Management to upload, label, verify, and correct saved images.')
        if st.button('Open Dataset Management'):
            st.session_state['navigation'] = 'Dataset Management'; st.rerun()
    with tabs[2]:
        st.write('The same split manifest is used by both architectures.')
        train = st.slider('Training %', 50, 90, 70, key='studio_train')
        validation = st.slider('Validation %', 5, 30, 15, key='studio_validation')
        test = 100 - train - validation
        st.metric('Testing %', test)
        seed = st.number_input('Split seed', value=42, key='studio_seed')
        if st.button('Prepare group-aware split', disabled=test < 5):
            try:
                result = split_studio(active, train / 100, validation / 100, int(seed))
                st.success(f"Split {result['split_id']} prepared across {result['groups']} independent groups")
                st.json(result['counts']); st.rerun()
            except (ValueError, FileNotFoundError) as exc: st.error(str(exc))
        if (active / 'split_manifest.csv').exists():
            st.download_button('Download split manifest', (active / 'split_manifest.csv').read_bytes(), 'split_manifest.csv')
        versions = sorted((active / 'versions').glob('v*'))
        if versions:
            chosen_version = st.selectbox('Dataset version snapshot', versions, format_func=lambda path: path.name)
            if st.button('Build version ZIP'):
                from zipfile import ZipFile, ZIP_DEFLATED
                target = active / f'{chosen_version.name}.zip'
                with ZipFile(target, 'w', ZIP_DEFLATED) as archive:
                    for path in chosen_version.rglob('*'):
                        if path.is_file(): archive.write(path, path.relative_to(chosen_version).as_posix())
                st.session_state['studio_version_zip'] = str(target)
            version_zip = Path(st.session_state.get('studio_version_zip', ''))
            if version_zip.is_file() and version_zip.parent == active:
                st.download_button('Download version snapshot', version_zip.read_bytes(), version_zip.name)
        if st.button('Build dataset ZIP'):
            st.session_state['studio_export'] = str(export_dataset(active))
        export = Path(st.session_state.get('studio_export', ''))
        if export.is_file() and export.parent == active:
            st.download_button('Download complete dataset', export.read_bytes(), f"{profile['name']}.zip")
        st.download_button('Download class mapping', (active / 'class_mapping.json').read_bytes(), 'class_mapping.json')
