# scrape_arxiv_selenium.py
import os
import csv
import math
import time
from datetime import datetime
from selenium import webdriver
from selenium.common.exceptions import NoSuchElementException
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options

# ─── CONFIG ────────────────────────────────────────────────────────────────────
OUTPUT_FOLDER   = "scraped_data"
OUTPUT_CSV_FILE = "arxiv_papers.csv"
MAX_PAPERS      = int(os.environ.get("MAX_PAPERS", "20000"))  # upper limit
PAGE_SIZE       = 25          # arXiv shows 25 results per page by default
SEARCH_QUERY    = "cat:cs.LG+OR+cat:cs.CR+OR+blockchain+OR+deep+learning" # 2020 time line forward
RETRY_LIMIT     = 3
DELAY_SECONDS   = 2           # Polite delay between requests
# ────────────────────────────────────────────────────────────────────────────────

BASE_SEARCH_URL = (
    "https://arxiv.org/search/"
    f"?query={SEARCH_QUERY}"
    "&searchtype=all"
    f"&size={PAGE_SIZE}"
    "&order=-announced_date_first"
)

def safe_make_folder(folder):
    os.makedirs(folder, exist_ok=True)


def init_csv(filepath):
    if not os.path.exists(filepath):
        with open(filepath, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["url","title","abstract","authors","published","category","read_time"])


def estimate_read_time(text, wpm=200):
    words = len(text.split())
    minutes = max(1, math.ceil(words / wpm))
    return f"{minutes} min"


def parse_date(raw):
    try:
        parts = raw.replace('Submitted', '').strip()
        return datetime.strptime(parts, '%d %b %Y').date().isoformat()
    except Exception:
        return ''


def extract_page_results(driver):
    results = []
    items = driver.find_elements(By.CSS_SELECTOR, 'li.arxiv-result')
    for li in items:
        try:
            url = li.find_element(By.CSS_SELECTOR, 'p.list-title a').get_attribute('href')
            title = li.find_element(By.CSS_SELECTOR, 'p.title').text.strip().replace('\n', ' ')

            # Attempt full abstract, fallback to short if missing
            try:
                abs_elem = li.find_element(By.CSS_SELECTOR, 'span.abstract-full')
                raw_abs = abs_elem.get_attribute('innerText')
            except NoSuchElementException:
                raw_abs = li.find_element(By.CSS_SELECTOR, 'span.abstract-short').text
            abstract = raw_abs.replace('▼ less', '').replace('▲ more', '').strip().replace('\n', ' ')

            authors = '; '.join([a.text for a in li.find_elements(By.CSS_SELECTOR, 'p.authors a')])

            meta = li.find_element(By.CSS_SELECTOR, 'p.is-size-7').text
            published = ''
            if 'Submitted' in meta:
                for part in meta.split(';'):
                    if 'Submitted' in part:
                        published = parse_date(part)
                        break

            category = li.find_element(By.CSS_SELECTOR, 'span.tag.is-small').text.strip()
            results.append({
                'url': url,
                'title': title,
                'abstract': abstract,
                'authors': authors,
                'published': published,
                'category': category
            })
        except Exception as e:
            print(f"⚠️ Error parsing result: {e}")
    return results


def scrape_arxiv():
    safe_make_folder(OUTPUT_FOLDER)
    csv_path = os.path.join(OUTPUT_FOLDER, OUTPUT_CSV_FILE)
    init_csv(csv_path)

    # Setup Selenium WebDriver (headless Chrome)
    chrome_opts = Options()
    # Suppress Chrome logging
    chrome_opts.add_argument('--disable-logging')
    chrome_opts.add_argument('--log-level=3')
    chrome_opts.add_argument('--headless')
    chrome_opts.add_argument('--no-sandbox')
    chrome_opts.add_argument('--disable-dev-shm-usage')

    # Redirect chromedriver logs to null
    service = Service(log_path=os.devnull)
    driver = webdriver.Chrome(service=service, options=chrome_opts)

    scraped = 0
    page_num = 0

    while scraped < MAX_PAPERS:
        offset = page_num * PAGE_SIZE
        url = BASE_SEARCH_URL + f"&start={offset}"
        print(f"🌐 Loading page {page_num+1} (offset {offset}): {url}")

        # Retry logic for page load
        for attempt in range(1, RETRY_LIMIT + 1):
            try:
                driver.get(url)
                time.sleep(DELAY_SECONDS)
                break
            except Exception as e:
                print(f"❌ Error loading page (attempt {attempt}): {e}")
                if attempt == RETRY_LIMIT:
                    print("🚫 Max retries reached. Exiting.")
                    driver.quit()
                    return
                time.sleep(DELAY_SECONDS * attempt)

        results = extract_page_results(driver)
        if not results:
            print("✅ No more results found; stopping.")
            break

        to_take = min(len(results), MAX_PAPERS - scraped)
        batch = results[:to_take]

        # Write to CSV
        with open(csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            for r in batch:
                rt = estimate_read_time(r['abstract'])
                writer.writerow([
                    r['url'], r['title'], r['abstract'],
                    r['authors'], r['published'], r['category'], rt
                ])

        scraped += to_take
        print(f"✅ Scraped {scraped}/{MAX_PAPERS} papers so far.")
        if to_take < len(results):
            break
        page_num += 1

    driver.quit()
    print(f"\n🎉 Done! Total papers scraped: {scraped}")
    print(f"➡️ CSV saved at: {csv_path}")


if __name__ == "__main__":
    scrape_arxiv()
