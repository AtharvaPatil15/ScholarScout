# clean_arxiv_csv.py
import argparse
import os
import shutil
import re
import sys
import hashlib
from datetime import datetime

from typing import Optional, List

import pandas as pd
import logging

# optional dependencies
try:
    from bs4 import BeautifulSoup
    _HAS_BS4 = True
except Exception:
    _HAS_BS4 = False

try:
    from langdetect import detect
    _HAS_LANGDETECT = True
except Exception:
    _HAS_LANGDETECT = False

try:
    from tqdm import tqdm
    tqdm.pandas()
    _HAS_TQDM = True
except Exception:
    _HAS_TQDM = False

    # basic logger for script hygiene
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# -------------------------- Helper functions --------------------------

RE_CONTROL = re.compile(r"[\x00-\x1F\x7F]+")
RE_TIMESTAMP = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
RE_NUMERIC_LINE = re.compile(r"^\s*\d+\s*$", flags=re.MULTILINE)
RE_BRACKET_NOISE = re.compile(r"\[.*?\]|\(.*?\)", flags=re.IGNORECASE | re.DOTALL)
RE_MULTIPLE_WHITESPACE = re.compile(r"\s{2,}")
RE_DOLLAR_INLINE = re.compile(r"\$(?:[^$\\]|\\.)*\$")
RE_DOUBLE_DOLLAR = re.compile(r"\$\$(?:.|\n)*?\$\$")
RE_LATEX_ENV = re.compile(r"\\begin\{.*?\}.*?\\end\{.*?\}", flags=re.DOTALL)
RE_LATEX_BRACK = re.compile(r"\\\[.*?\\\]", flags=re.DOTALL)
RE_CITATION = re.compile(r"\[\d+(?:,\s*\d+)*\]")
RE_FILLERS = re.compile(r"\b(?:um|uh|you know|i mean|sort of|kind of|like)\b", flags=re.IGNORECASE)

NOISE_WORDS_IN_BRACKETS = [
    'music', 'applause', 'laughs', 'laughter', 'noise', 'silence', 'crosstalk', 'breathing', 'cheering'
]

CATEGORY_MAP = {
    'ml': 'machine_learning',
    'machine learning': 'machine_learning',
    'ml.ai': 'machine_learning',
    'cs.ai': 'artificial_intelligence',
    'cs': 'computer_science'
}


def sha1_text(s: str) -> str:
    return hashlib.sha1(s.encode('utf-8')).hexdigest()


def strip_html(text: str) -> str:
    if not text:
        return text
    if _HAS_BS4:
        return BeautifulSoup(text, 'lxml').get_text(separator=' ')
    # fallback regex (less robust)
    return re.sub(r'<[^>]+>', ' ', text)


def remove_latex(text: str) -> str:
    if not text:
        return text
    t = RE_DOUBLE_DOLLAR.sub(' ', text)
    t = RE_DOLLAR_INLINE.sub(' ', t)
    t = RE_LATEX_ENV.sub(' ', t)
    t = RE_LATEX_BRACK.sub(' ', t)
    return t


def remove_timestamps_and_indices(text: str) -> str:
    t = RE_TIMESTAMP.sub(' ', text)
    t = RE_NUMERIC_LINE.sub(' ', t)
    return t


def remove_bracket_stage_noises(text: str) -> str:
    # remove bracketed noises if they match known patterns like [music], (applause)
    def _bracket_filter(m):
        inner = m.group(0)[1:-1].lower()
        for w in NOISE_WORDS_IN_BRACKETS:
            if w in inner:
                return ' '
        # otherwise keep it (return original) but most bracketed tokens are noise -> remove
        return ' '

    # aggressively remove common bracketed noises
    t = re.sub(r"\[.*?\]|\(.*?\)", _bracket_filter, text, flags=re.DOTALL)
    return t


def remove_control_chars(text: str) -> str:
    return RE_CONTROL.sub(' ', text)


def normalize_whitespace(text: str) -> str:
    if text is None:
        return text
    t = text
    t = t.replace('\u00a0', ' ')
    t = RE_MULTIPLE_WHITESPACE.sub(' ', t)
    return t.strip()


def clean_text_pipeline(raw: str, remove_fillers: bool = False) -> str:
    if not raw or not isinstance(raw, str):
        return ''
    s = raw
    s = strip_html(s)
    s = remove_latex(s)
    s = remove_timestamps_and_indices(s)
    s = remove_bracket_stage_noises(s)
    s = RE_CITATION.sub(' ', s)
    s = remove_control_chars(s)
    if remove_fillers:
        s = RE_FILLERS.sub(' ', s)
    s = normalize_whitespace(s)
    return s


def normalize_authors(raw: str) -> str:
    if pd.isna(raw):
        return ''
    s = str(raw).strip()
    if not s:
        return ''
    # unify common separators ; | and multiple spaces
    s = re.sub(r'[;|\\/]+', ',', s)
    # replace multiple commas/spaces
    s = re.sub(r'\s*,\s*', ', ', s)
    s = re.sub(r'\s+', ' ', s)
    # trim each author
    parts = [p.strip() for p in s.split(',') if p.strip()]
    return ', '.join(parts)


def normalize_category(raw: str) -> str:
    if pd.isna(raw):
        return ''
    s = str(raw).strip().lower()
    s = s.replace(' ', '_')
    s = s.replace('/', '_')
    s = CATEGORY_MAP.get(s, s)
    return s


# -------------------------- Main pipeline --------------------------

def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description='Clean arXiv CSV for embeddings')
    p.add_argument('input_csv', nargs='?', default='./scraped_data/arxiv_papers.csv', help='path to source CSV (run on a COPY). If omitted, defaults to ./scraped_data/arxiv_papers.csv')
    p.add_argument('--output', '-o', default='./scraped_data/arxiv_papers_cleaned.csv', help='output CSV path (default: ./scraped_data/arxiv_papers_cleaned.csv)')
    p.add_argument('--drop-read-time', dest='drop_read_time', action='store_true', help='drop read_time column if present')
    p.add_argument('--min-words', type=int, default=20, help='minimum words required in text')
    p.add_argument('--lang', type=str, default=None, help='if set, detect language and drop non-matching rows (e.g. en)')
    p.add_argument('--remove-fillers', action='store_true', help='remove filler words (um, uh, like, etc)')
    p.add_argument('--sample-size', type=int, default=100, help='how many rows to sample for QA CSV')
    p.add_argument('--force-encoding', type=str, default='utf-8', help='encoding to use when reading/writing')
    p.add_argument('--no-lang-detect', action='store_true', help='do not attempt language detection even if langdetect is installed')
    # default to dropping read_time to match common expectations; pass --no-lang-detect to skip language detection
    p.set_defaults(drop_read_time=True)
    args = p.parse_args(argv)

    input_csv = args.input_csv
    if not os.path.exists(input_csv):
        logging.error('ERROR: input file not found: %s', input_csv)
        sys.exit(2)

    # 1) Make a safe copy
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    base_copy = os.path.splitext(os.path.basename(input_csv))[0] + '_raw_copy_' + timestamp + '.csv'
    copy_path = os.path.join(os.path.dirname(input_csv), base_copy)
    logging.info('Making a safe copy: %s', copy_path)
    shutil.copy2(input_csv, copy_path)

    # 2) Read CSV
    logging.info('Loading CSV (this may take a while for large files) ...')
    df = pd.read_csv(input_csv, encoding=args.force_encoding, on_bad_lines='skip')
    original_count = len(df)
    logging.info('Rows loaded: %d', original_count)

    # keep backup of original index
    df = df.reset_index().rename(columns={'index': 'original_row_index'})

    # 2) Drop completely empty / irrelevant columns
    if 'published' in df.columns:
        df = df.drop(columns=['published'])
        logging.info('Dropped column: published')
    if args.drop_read_time and 'read_time' in df.columns:
        df = df.drop(columns=['read_time'])
        logging.info('Dropped column: read_time')

    # 3) Deduplicate - first pass by URL
    if 'url' in df.columns:
        # normalize url column a bit
        df['url'] = df['url'].astype(str).str.strip()
        # mark obviously missing urls as empty string
        df.loc[df['url'].isin(['nan', 'None', 'NoneType']), 'url'] = ''
        before = len(df)
        df = df.drop_duplicates(subset=['url'], keep='first')
        after = len(df)
        logging.info('Deduped by url: %d rows removed', before - after)
    else:
        logging.info('No url column found -> skipping url dedupe')

    # Also dedupe by exact title + abstract for rows where url is empty
    df['title'] = df.get('title', '').astype(str)
    df['abstract'] = df.get('abstract', '').astype(str)

    mask_no_url = df['url'].fillna('').astype(str) == ''
    if mask_no_url.any():
        before = len(df)
        # create compound key
        df['title_abstract_key'] = (df['title'].fillna('') + '\n' + df['abstract'].fillna('')).str.strip()
        # dedupe only those with empty url
        # strategy: keep first occurrence of each key
        df = df.drop_duplicates(subset=['title_abstract_key', 'url'], keep='first')
        after = len(df)
        logging.info('Deduped by title+abstract for rows without url: %d rows removed (global change)', before - after)
        df = df.drop(columns=['title_abstract_key'])

    # 4) Remove rows with no usable text (title+abstract < min words)
    # 5) Create/standardize text field
    def make_text_row(row: pd.Series) -> str:
        t = ''
        title = (row.get('title') or '')
        abstract = (row.get('abstract') or '')
        title = str(title).strip()
        abstract = str(abstract).strip()
        if title and abstract:
            t = title + '\n\n' + abstract
        elif abstract:
            t = abstract
        elif title:
            t = title
        else:
            t = ''
        return t

    df['text_raw'] = df.apply(make_text_row, axis=1)

    # drop rows with empty text_raw
    before = len(df)
    df = df[df['text_raw'].str.strip().astype(bool)]
    after = len(df)
    logging.info('Removed %d rows with empty title+abstract', before - after)

    # compute raw word counts
    df['raw_word_count'] = df['text_raw'].apply(lambda s: len(str(s).split()))

    before = len(df)
    df = df[df['raw_word_count'] >= args.min_words]
    after = len(df)
    logging.info('Removed %d rows with < %d words in title+abstract', before - after, args.min_words)

    # 6) Clean the text content
    logging.info('Cleaning text content ...')
    if _HAS_TQDM:
        df['text'] = df['text_raw'].progress_apply(lambda s: clean_text_pipeline(s, remove_fillers=args.remove_fillers))
    else:
        df['text'] = df['text_raw'].apply(lambda s: clean_text_pipeline(s, remove_fillers=args.remove_fillers))

    # ensure non-empty
    before = len(df)
    df = df[df['text'].str.strip().astype(bool)]
    after = len(df)
    logging.info('Removed %d rows where cleaned text became empty', before - after)

    # recompute word/char counts
    df['text_word_count'] = df['text'].apply(lambda s: len(str(s).split()))
    df['text_char_count'] = df['text'].apply(lambda s: len(str(s)))

    # 7) Handle filler/frequent noise: already optional during cleaning

    # 8) Language detection
    if args.lang and _HAS_LANGDETECT and not args.no_lang_detect:
            logging.info('Detecting language for each row ...')
        def detect_lang_safe(s: str) -> str:
            try:
                return detect(s)
            except Exception:
                return ''

        if _HAS_TQDM:
            df['language'] = df['text'].progress_apply(detect_lang_safe)
        else:
            df['language'] = df['text'].apply(detect_lang_safe)

        before = len(df)
        df = df[df['language'] == args.lang]
        after = len(df)
        logging.info('Removed %d rows that were not language=%s', before - after, args.lang)
    else:
        if args.lang and not _HAS_LANGDETECT and not args.no_lang_detect:
            logging.warning('langdetect not installed — skipping language detection. If you want it, pip install langdetect')
        df['language'] = ''

    # 9) Normalize metadata fields
    if 'url' in df.columns:
        df['url'] = df['url'].astype(str).str.strip()
        # mark urls that do not start with http(s)
        df['url_valid_like'] = df['url'].str.lower().str.startswith('http')

    if 'authors' in df.columns:
        df['authors'] = df['authors'].apply(normalize_authors)
    else:
        df['authors'] = ''

    if 'category' in df.columns:
        df['category'] = df['category'].apply(normalize_category)
    else:
        df['category'] = ''

    # 10) Flag extremes and edge-cases
    df['flag_long_text'] = df['text_word_count'] > 2500
    df['flag_short_abstract'] = df['abstract'].apply(lambda s: len(str(s).split()) if s else 0) < 20

    # 11) Final dedupe & near-duplicate check
    logging.info('Final dedupe using SHA1(text) ...')
    df['text_sha1'] = df['text'].apply(sha1_text)
    before = len(df)
    df = df.drop_duplicates(subset=['text_sha1'], keep='first')
    after = len(df)
    logging.info('Removed %d duplicate texts (sha1)', before - after)

    # 12) QA sampling
    sample_n = min(args.sample_size, len(df))
    if sample_n > 0:
        sample_df = df.sample(sample_n, random_state=42)
        sample_csv = os.path.splitext(args.output)[0] + '_sample_for_QA.csv'
        sample_df.to_csv(sample_csv, index=False, encoding=args.force_encoding)
        logging.info('Saved QA sample (%d rows) -> %s', sample_n, sample_csv)

    # 13) Save outputs
    # define output columns
    out_cols = ['url', 'title', 'authors', 'category', 'text', 'language', 'original_row_index',
                'text_word_count', 'text_char_count', 'flag_long_text', 'flag_short_abstract']
    # ensure columns exist
    for c in out_cols:
        if c not in df.columns:
            df[c] = ''

    df_out = df[out_cols]
    df_out.to_csv(args.output, index=False, encoding=args.force_encoding)
    logging.info('Saved cleaned CSV -> %s', args.output)

    # print short summary
    final_count = len(df_out)
    logging.info('\nSummary:')
    logging.info('  original rows:    %d', original_count)
    logging.info('  final rows:       %d', final_count)
    logging.info('  dropped rows:     %d', original_count - final_count)
    logging.info('\nQuick checks:')
    logging.info('  text column exists and non-empty for all rows: %s', str(df_out['text'].str.strip().astype(bool).all()))
    logging.info('  sample saved for QA: %d rows', sample_n)
    logging.info('\nDone. If you want, I can now help with chunking & embedding the cleaned CSV.')


if __name__ == '__main__':
    main()

