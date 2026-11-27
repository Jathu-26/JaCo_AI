"""Check visible Batch Folder controls against their rendered backgrounds in Chrome."""
from __future__ import annotations

import os
import re
from pathlib import Path

from playwright.sync_api import sync_playwright


def main() -> None:
    port=os.environ.get('JACO_TEST_PORT','8502')
    with sync_playwright() as playwright:
        browser=playwright.chromium.launch(executable_path='C:/Program Files/Google/Chrome/Application/chrome.exe',headless=True,args=['--no-sandbox'])
        page=browser.new_page(viewport={'width':1536,'height':900},device_scale_factor=1)
        page.goto(f'http://localhost:{port}',wait_until='domcontentloaded',timeout=60000)
        if os.environ.get('JACO_TEST_DARK')=='1':
            page.get_by_text('Dark theme',exact=True).click()
        page.get_by_role('button',name='Image Processing').click()
        page.get_by_role('tab',name='Batch Folder').click()
        page.get_by_text('Input source').first.wait_for(timeout=60000)
        elements={
            'inactive tab':page.get_by_role('tab',name='Single Image'),
            'active tab':page.get_by_role('tab',name='Batch Folder'),
            'input label':page.get_by_text('Input source').first,
            'upload button':page.get_by_role('button',name='Upload').first,
            'sidebar dataset':page.get_by_role('combobox',name='Active dataset'),
        }
        for name,element in elements.items():
            if not element.count(): raise AssertionError(f'Missing {name}')
            values=element.evaluate('''node => {
                let current=node, bg='transparent';
                while (current && (bg==='transparent' || bg==='rgba(0, 0, 0, 0)')) {
                    bg=getComputedStyle(current).backgroundColor; current=current.parentElement;
                }
                return {text:node.value || node.textContent.trim(),color:getComputedStyle(node).color,background:bg};
            }''')
            print(name,values,flush=True)
            if name=='sidebar dataset':
                print('sidebar selector check',element.evaluate('''node => ({matched:node.matches('[data-testid="stSidebar"] .react-aria-ComboBox input[role="combobox"]'),
                    rulePresent:[...document.querySelectorAll('style')].some(s=>s.textContent.includes('.react-aria-ComboBox input[role="combobox"]'))})'''),flush=True)
            def luminance(value):
                channels=[int(part)/255 for part in re.findall(r'\d+',value)[:3]]
                linear=[part/12.92 if part<=.04045 else ((part+.055)/1.055)**2.4 for part in channels]
                return sum(weight*part for weight,part in zip((.2126,.7152,.0722),linear))
            foreground=luminance(values['color']); background=luminance(values['background'])
            ratio=(max(foreground,background)+.05)/(min(foreground,background)+.05)
            assert ratio>=4.5, f'{name} contrast is only {ratio:.2f}:1'
        page.screenshot(path='contrast_batch.png',full_page=False)
        browser.close()


if __name__=='__main__': main()
