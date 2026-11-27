"""Real Chrome smoke checks for the localhost Streamlit app."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import re

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright


CHROME=Path('C:/Program Files/Google/Chrome/Application/chrome.exe')


def main() -> None:
    picture=BytesIO()
    Image.fromarray(np.random.default_rng(42).integers(0,256,(80,80,3),dtype=np.uint8)).save(picture,format='PNG')
    with sync_playwright() as playwright:
        browser=playwright.chromium.launch(executable_path=str(CHROME),headless=True,args=['--no-sandbox'])
        page=browser.new_page(accept_downloads=True)
        page.goto('http://localhost:8501',wait_until='domcontentloaded',timeout=60000)
        page.get_by_text('Dashboard',exact=True).first.wait_for(timeout=60000)
        page.get_by_role('button',name='Image Processing').click()
        page.get_by_text('Image Processing Workspace').wait_for(timeout=60000)
        assert page.get_by_role('tab',name='Single Image').count()==1
        assert page.get_by_role('tab',name='Batch Folder').count()==1
        page.locator('input[type=file]').first.set_input_files({'name':'synthetic.png','mimeType':'image/png','buffer':picture.getvalue()})
        page.get_by_text('Image ready for processing').wait_for(timeout=60000)
        assert page.get_by_role('slider').count()>=3
        with page.expect_download(timeout=60000) as downloaded:
            page.get_by_role('button',name='↓ Download').first.click()
        assert downloaded.value.suggested_filename.endswith('.png')
        page.get_by_role('tab',name='Batch Folder').click()
        page.get_by_text('Input source').first.wait_for(timeout=60000)
        page.locator('input[type=file]').last.set_input_files({'name':'synthetic.png','mimeType':'image/png','buffer':picture.getvalue()})
        page.get_by_text(re.compile('1 uploaded entries')).wait_for(timeout=60000)
        page.get_by_role('button',name='Start batch processing').click()
        page.get_by_text('Processing logs').wait_for(timeout=60000)
        page.get_by_role('button',name='Leakage Review').click()
        page.get_by_text('Dataset leakage review').wait_for(timeout=60000)
        page.get_by_role('button',name='Export Results').click()
        page.get_by_text('Export measured results').first.wait_for(timeout=60000)
        print('Chrome: navigation, single upload, sliders, download, batch tab, leakage review and exports passed')
        browser.close()


if __name__=='__main__': main()
