"""
Run:
    python Scraping/main.py --test                 # 5 sources x 20 articles, quick check
    python Scraping/main.py                        # full run, target 50000 successes
    python Scraping/main.py --skip-discovery       # reuse existing article_links_50k.csv
    python Scraping/main.py --max-minutes 240      # stop politely after 4 hours
"""
from __future__ import annotations

import argparse
from pathlib import Path
import asyncio
import csv
import gzip
import json
import os
import queue
import random
import re
import sys
import threading
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse
from urllib.robotparser import RobotFileParser

import feedparser
import httpx
from bs4 import BeautifulSoup

try:
    import trafilatura
except ImportError:
    trafilatura = None
try:
    import lxml  # noqa: F401
    PARSER = "lxml"
except ImportError:
    PARSER = "html.parser"

csv.field_size_limit(2**31 - 1)

# --------------------------------------------------------------------------- #
# CONFIG
# --------------------------------------------------------------------------- #
TARGET_SUCCESS = 50000          # target number of successfully scraped articles
PER_SOURCE_LINKS = 1500          # links to discover per source (more than needed, some fail)
LINKS_FILE = str(Path(__file__).resolve().parents[2] / "Scraper_Data/links/article_links_50k.csv")
OUTPUT_FILE = str(Path(__file__).resolve().parents[2] / "Scraper_Data/news_articles_61k.csv")
MIN_CONTENT_CHARS = 200

# discovery
DISC_CONCURRENCY = 25            # sources discovered in parallel
DISC_DELAY = 0.3                 # seconds between requests to the same site
MAX_SITEMAPS = 40
MAX_CRAWL_PAGES = 12

# phase 1 - static
STATIC_CONCURRENCY = 150         # total requests in flight
STATIC_PER_SOURCE = 3            # in flight per source
STATIC_DELAY = (0.15, 0.5)
STATIC_TIMEOUT = httpx.Timeout(12.0, connect=6.0)
PHASE2_RETRIES = 2               # retry attempts per failed page
PHASE2_DELAY = 3.0               # seconds to wait before every phase-2 fetch
PHASE2_PER_SOURCE = 1            # phase-2 workers per source
BROWSER_ONLY_AFTER = 12          # tries before judging a source
BROWSER_ONLY_RATIO = 0.8         # share blocked -> source goes browser-only

# phase 3 - selenium
BROWSERS = 5
BROWSER_STAGGER = 2.0            # seconds between launching each browser at the start
PAGE_LOAD_TIMEOUT = 10           # a page must load within 10 s (then it is stopped)
HUMAN_BUDGET = 5.0               # extra seconds after load for scrolling / reading like a person
HUMAN_PRE_DELAY = (0.6, 1.6)     # pause before opening each page
RESTART_BROWSER_EVERY = 150      # pages, avoids memory leaks
FAIL_STREAK_LIMIT = 6            # blocked/captcha in a row -> skip rest of source

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")

SOURCES = """
bbc.com theguardian.com npr.org usatoday.com cbsnews.com
nbcnews.com independent.co.uk dw.com euronews.com scmp.com
abc.net.au smh.com.au nzherald.co.nz globalnews.ca cbc.ca
irishtimes.com news.sky.com foxnews.com dawn.com thenews.com.pk
tribune.com.pk geo.tv arynews.tv samaa.tv brecorder.com
nation.com.pk pakistantoday.com.pk thefridaytimes.com propakistani.pk bolnews.com
dailytimes.com.pk aaj.tv techcrunch.com theverge.com wired.com
arstechnica.com zdnet.com cnet.com gizmodo.com mashable.com
techradar.com venturebeat.com thenextweb.com slashdot.org tomshardware.com
androidauthority.com 9to5mac.com macrumors.com sciencedaily.com space.com
livescience.com scientificamerican.com medicalnewstoday.com healthline.com nasa.gov
forbes.com businessinsider.com fortune.com cnbc.com investopedia.com
entrepreneur.com inc.com fastcompany.com skysports.com goal.com
sportskeeda.com cbssports.com thehill.com axios.com propublica.org
vox.com huffpost.com variety.com rollingstone.com lifehacker.com
latimes.com time.com yahoo.com theconversation.com csmonitor.com
ksl.com boston.com chicagotribune.com ajc.com oregonlive.com
seattletimes.com denverpost.com tampabay.com pbs.org al.com
cleveland.com chronicle.com wxyz.com wbur.org wral.com
abc7.com cbs8.com nbcchicago.com wtop.com wcvb.com
""".split()

COLUMNS = ["title", "publish_date", "author", "content", "link", "scraped_at", "status", "error"]
FINAL = {"success", "not_found", "captcha"}

COMMON_SITEMAPS = ["/sitemap.xml", "/sitemap_index.xml", "/news-sitemap.xml",
                   "/sitemap-news.xml", "/wp-sitemap.xml", "/sitemap/sitemap.xml"]
COMMON_FEEDS = ["/feed", "/rss", "/rss.xml", "/feed.xml", "/atom.xml", "/index.xml"]
TRACKING = {"fbclid", "gclid", "mc_cid", "mc_eid", "igshid", "ref", "ocid"}
SKIP_SEG = {
    "tag", "tags", "category", "categories", "author", "authors", "page", "search", "about",
    "about-us", "contact", "contact-us", "privacy", "privacy-policy", "terms", "login",
    "register", "signup", "cart", "shop", "product", "products", "topic", "topics", "archive",
    "archives", "feed", "wp-content", "wp-json", "wp-admin", "video", "videos", "gallery",
    "photos", "jobs", "advertise", "subscribe", "newsletter", "sitemap", "cdn-cgi", "comments",
    "profile", "user", "users",
}
SKIP_EXT = re.compile(r"\.(jpe?g|png|gif|webp|svg|pdf|zip|mp3|mp4|css|js|xml|json|ico|gz|rss)$", re.I)
PAGINATION = re.compile(r"(/page/\d+|[?&](page|paged|pg)=\d+)", re.I)
BAD_SM = ("tag", "category", "author", "page", "product", "video", "image",
          "attachment", "taxonomy", "user", "comment")
BOT_MARKERS = ["captcha", "verify you are human", "are you a robot", "access denied",
               "just a moment", "cf-browser-verification", "enable javascript and cookies",
               "unusual traffic", "attention required", "request blocked", "pardon our interruption"]
TITLE_MARKERS = ("just a moment", "attention required", "access denied", "verify you are human",
                 "captcha", "pardon our interruption", "robot or human")


# --------------------------------------------------------------------------- #
# URL helpers
# --------------------------------------------------------------------------- #
def normalize_source(s):
    s = s.strip()
    if not re.match(r"^https?://", s, re.I):
        s = "https://" + s
    p = urlparse(s)
    return f"{p.scheme.lower()}://{p.netloc.lower()}"


def clean_url(url):
    p = urlparse(url.strip())
    q = [(k, v) for k, v in parse_qsl(p.query, keep_blank_values=True)
         if not (k.lower().startswith("utm_") or k.lower() in TRACKING)]
    path = p.path or "/"
    if len(path) > 1:
        path = path.rstrip("/")
    return urlunparse((p.scheme.lower(), p.netloc.lower(), path, "", urlencode(q), ""))


def _bare(host):
    return host.lower().split(":")[0].removeprefix("www.")


def same_site(url, host):
    h, b = _bare(urlparse(url).netloc), _bare(host)
    return h == b or h.endswith("." + b)


def looks_like_article(url, trusted=False):
    p = urlparse(url)
    if SKIP_EXT.search(p.path):
        return False
    q = {k.lower() for k, _ in parse_qsl(p.query)}
    if q & {"p", "id", "article", "story", "storyid", "newsid", "post"}:
        return True
    segs = [s for s in p.path.split("/") if s]
    if not segs or any(s.lower() in SKIP_SEG for s in segs):
        return False
    if trusted:
        return True
    last = segs[-1]
    if re.search(r"/(19|20)\d{2}/(0?[1-9]|1[0-2])(/|$)", p.path):
        return True
    if re.search(r"\d{5,}", last) or last.count("-") >= 2:
        return True
    if last.lower().endswith((".html", ".htm", ".php", ".aspx")) and len(segs) >= 2:
        return True
    return len(last) >= 25


def looks_blocked(html):
    low = html[:60_000].lower()
    return any(m in low for m in BOT_MARKERS)


# --------------------------------------------------------------------------- #
# STAGE 1: DISCOVERY
# --------------------------------------------------------------------------- #
async def get(client, url, delay):
    if delay:
        await asyncio.sleep(delay)
    try:
        return await client.get(url)
    except httpx.HTTPError:
        return None


def parse_sitemap(content):
    if content[:2] == b"\x1f\x8b":
        try:
            content = gzip.decompress(content)
        except Exception:
            return "error", []
    try:
        root = ET.fromstring(content)
    except ET.ParseError:
        return "error", []
    kind = root.tag.split("}")[-1]
    entries = []
    for el in root:
        loc = lastmod = None
        for ch in el:
            t = ch.tag.split("}")[-1]
            if t == "loc":
                loc = (ch.text or "").strip()
            elif t == "lastmod":
                lastmod = (ch.text or "").strip()
        if loc:
            entries.append((loc, lastmod or ""))
    return kind, entries


def sitemap_priority(url, lastmod):
    u = url.lower()
    if any(w in u for w in BAD_SM):
        return (-1, "")
    return (2 if any(w in u for w in ("news", "post", "article", "story", "blog")) else 0,
            lastmod or u)


async def sitemap_items(client, base, host, robots_sm, delay, want):
    queue_ = deque(robots_sm or [urljoin(base, p) for p in COMMON_SITEMAPS])
    seen, items, fetched = set(), [], 0
    while queue_ and fetched < MAX_SITEMAPS and len(items) < want * 3:
        sm = queue_.popleft()
        if sm in seen:
            continue
        seen.add(sm)
        r = await get(client, sm, delay)
        fetched += 1
        if r is None or r.status_code != 200:
            continue
        kind, entries = parse_sitemap(r.content)
        if kind == "sitemapindex":
            kids = [(sitemap_priority(l, m), l) for l, m in entries]
            kids = sorted((k for k in kids if k[0][0] >= 0), reverse=True)
            queue_.extendleft(reversed([l for _, l in kids]))
        elif kind == "urlset":
            trusted = "news" in sm.lower()
            for loc, lm in entries:
                u = clean_url(loc)
                if same_site(u, host) and looks_like_article(u, trusted):
                    items.append((u, lm))
    return items


async def feed_items(client, base, home_html, host, delay):
    cands = []
    if home_html:
        soup = BeautifulSoup(home_html[:300_000], "html.parser")
        for l in soup.find_all("link", rel="alternate"):
            t, href = (l.get("type") or "").lower(), l.get("href")
            if href and ("rss" in t or "atom" in t) and "comment" not in href.lower():
                cands.append(urljoin(base + "/", href))
    if not cands:
        cands = [urljoin(base, p) for p in COMMON_FEEDS]
    items = []
    for url in list(dict.fromkeys(cands))[:5]:
        r = await get(client, url, delay)
        if r is None or r.status_code != 200:
            continue
        head = r.content[:4000].lower()
    