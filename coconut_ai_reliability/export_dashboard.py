"""Exports of measured research results."""
from __future__ import annotations

from io import BytesIO
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from automated_dashboard import _artifacts_zip, _report_pdf


def render() -> None:
    st.header('Export measured results')
    run = st.session_state.get('automated_run')
    if not run:
        st.info('Run an experiment in Automated Testing to export measured results.')
        return
    rows=[]; h1=[]; h2=[]
    for model_name,data in run['models'].items():
        for result in data['results']:
            rows.append({key: result.get(key) for key in ('image_id','model','true_label','predicted_label','raw_confidence','calibrated_confidence','correct','h1_status','h2_evaluation','h3_decision')})
            h1.extend(result['h1'])
            h2.extend({'image_id':result['image_id'],'model':model_name,**{key:value for key,value in item.items() if key not in ('heatmap','insertion','deletion','fraction')}} for item in result['h2'])
    table=pd.DataFrame(rows)
    st.dataframe(table, hide_index=True)
    st.download_button('Download predictions CSV',table.to_csv(index=False),'predictions.csv',mime='text/csv')
    serialized=json.dumps(run,default=lambda obj: obj.tolist() if isinstance(obj,np.ndarray) else str(obj),indent=2)
    st.download_button('Download complete results JSON',serialized,'research_results.json',mime='application/json')
    workbook=BytesIO()
    with pd.ExcelWriter(workbook,engine='openpyxl') as writer:
        table.to_excel(writer,sheet_name='Predictions',index=False)
        pd.DataFrame(h1).to_excel(writer,sheet_name='H1',index=False)
        pd.DataFrame(h2).to_excel(writer,sheet_name='H2',index=False)
        pd.DataFrame(run['failures']).to_excel(writer,sheet_name='Failures',index=False)
    st.download_button('Download results Excel',workbook.getvalue(),'research_results.xlsx',mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
    chart_rows=[]
    for model_name,data in run['models'].items():
        for item in (data.get('summary') or {}).get('h1',[]):
            if item['corrupted_accuracy'] is not None:
                chart_rows.append({'model':model_name,'corruption':item['corruption'],'severity':str(item['severity']),'accuracy':item['corrupted_accuracy']})
    if chart_rows:
        chart=pd.DataFrame(chart_rows)
        fig,ax=plt.subplots(figsize=(9,5))
        for (model,corruption),group in chart.groupby(['model','corruption']):
            ax.plot(range(len(group)),group['accuracy'],marker='o',label=f'{model} {corruption}')
        ax.set(xlabel='Severity index',ylabel='Measured accuracy',title='H1 robustness')
        ax.legend(fontsize=7)
        chart_file=BytesIO();fig.savefig(chart_file,format='png',dpi=160,bbox_inches='tight');plt.close(fig)
        st.download_button('Download H1 chart PNG',chart_file.getvalue(),'h1_accuracy.png',mime='image/png')
    if run.get('status','completed')=='completed':
        st.download_button('Download research report PDF',_report_pdf(run),'research_report.pdf',mime='application/pdf')
    else:
        st.info('Resume this audit in Automated Testing to produce its complete PDF report.')
    images=st.session_state.get('automated_images',{})
    if images:
        st.download_button('Download complete audit ZIP',_artifacts_zip(run,images),'research_audit.zip',mime='application/zip')
