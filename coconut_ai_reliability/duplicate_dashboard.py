"""Researcher review of cross-split duplicate candidates."""
from __future__ import annotations

from pathlib import Path
from collections import Counter

import pandas as pd
import streamlit as st

from modules.duplicate_review import load_review, scan, set_decision, rebuild_profile


def render(dataset_root: Path, classes: list[str], workspace_root: Path) -> None:
    st.header('Dataset leakage review')
    st.write('Review cross-split exact and high-similarity image pairs. Unreviewed candidates continue to block training. Exact and shared-source matches stay confirmed.')
    if st.button('Scan current dataset', type='primary'):
        with st.spinner('Comparing prepared images'):
            scan(dataset_root, classes)
    report = load_review(dataset_root)
    items = report.get('items', [])
    if not report.get('scanned_utc'):
        st.info('Run a scan to create the review list.'); return
    counts = Counter(item['status'] for item in items)
    st.caption(f"Last scan: {report['scanned_utc']} · {len(items)} candidate pairs · {counts['confirmed']} confirmed · {counts['unreviewed']} unreviewed · {counts['rejected']} rejected")
    if items:
        statuses = st.multiselect('Show verification status', ['unreviewed', 'confirmed', 'rejected'], default=['unreviewed','confirmed'])
        visible = [item for item in items if item['status'] in statuses]
        st.dataframe(pd.DataFrame([{key:item[key] for key in ('pair_id','first_name','second_name','first_label','second_label','first_split','second_split','ssim','phash_distance','status')} for item in visible]), hide_index=True)
        if visible:
            page_size = 20
            pages = max(1, (len(visible) + page_size - 1) // page_size)
            page = st.number_input('Candidate page', min_value=1, max_value=pages, value=1)
            for item in visible[(page-1)*page_size:page*page_size]:
                with st.expander(f"{item['first_name']} ↔ {item['second_name']} · SSIM {item['ssim']:.4f} · {item['status']}"):
                    left, right = st.columns(2)
                    left.image(str(dataset_root / item['first']), caption=f"{item['first']} · {item['first_label']} · {item['first_split']}", width='stretch')
                    right.image(str(dataset_root / item['second']), caption=f"{item['second']} · {item['second_label']} · {item['second_split']}", width='stretch')
                    st.caption(f"Decoded-pixel exact: {item['exact']} · Source match: {item['source_match']} · 8×8 hash distance: {item['phash_distance']}")
                    a,b = st.columns(2)
                    if a.button('Confirm duplicate', key='confirm_'+item['pair_id']):
                        set_decision(dataset_root, item['pair_id'], 'confirmed'); st.rerun()
                    if b.button('Reject false positive', key='reject_'+item['pair_id'], disabled=item['exact'] or item['source_match']):
                        set_decision(dataset_root, item['pair_id'], 'rejected'); st.rerun()
    if dataset_root == workspace_root:
        st.subheader('Rebuild a group-aware split')
        st.write('Creates a new Dataset Studio profile. Source files and existing results remain in place. Confirmed and unresolved candidates stay in the same split.')
        name = st.text_input('New dataset name', 'Reviewed legacy dataset')
        seed = st.number_input('Split seed', value=42, step=1)
        verified = st.checkbox('I verified the existing folder labels as ground truth')
        if st.button('Create reviewed dataset and split', disabled=not verified):
            try:
                with st.spinner('Copying images and preparing reproducible splits'):
                    folder, outcome = rebuild_profile(workspace_root, classes, name, seed=int(seed))
                st.session_state['activate_studio'] = folder.name
                st.success(f"Created {folder.name} · split {outcome['split_id']}. Select it from Active dataset.")
                st.json(outcome)
            except Exception as exc:
                st.error(f'Rebuild stopped: {exc}')
