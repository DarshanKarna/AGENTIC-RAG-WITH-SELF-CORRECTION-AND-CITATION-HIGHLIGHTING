from playwright.sync_api import sync_playwright
import time

def take_logo_screenshot():
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        
        try:
            page.goto('http://localhost:5173', timeout=5000)
        except Exception:
            page.goto('http://localhost:8001', timeout=5000)
        
        page.wait_for_selector('.logo-mark', state='visible')
        time.sleep(2)
        
        # Make the parent elements transparent so the corners are clean
        page.evaluate('''
            document.body.style.background = 'transparent';
            if (document.querySelector('.sidebar')) {
                document.querySelector('.sidebar').style.background = 'transparent';
            }
        ''')
        
        logo_element = page.locator('.logo-mark')
        logo_element.screenshot(path='combined_logo.png', omit_background=True)
        
        browser.close()

if __name__ == "__main__":
    take_logo_screenshot()
