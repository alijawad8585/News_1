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
TARGET_SUCCESS = 60000          # target number of successfully scraped articles
PER_SOURCE_LINKS = 1500          # links to discover per source (more than needed, some fail)
LINKS_FILE = str(Path(__file__).resolve().parents[1] / "Scraper_Data/links/article_links_52k.csv")
OUTPUT_FILE = str(Path(__file__).resolve().parents[1] / "Scraper_Data/scrapped_data.csv")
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
news.un.org reliefweb.int unicef.org who.int unfpa.org
undp.org unhcr.org iom.int wfp.org fao.org
voanews.com globalvoices.org ipsnews.net commondreams.org theworld.org
thenewhumanitarian.org countercurrents.org peoplesdispatch.org democracynow.org truthout.org
app.com.pk pakobserver.net radio.gov.pk minutemirror.com.pk pakistanpressfoundation.org
islamabadpost.com.pk en.dailypakistan.com.pk technologytimes.pk techjuice.pk dailythepatriot.com
texastribune.org calmatters.org minnpost.com vtdigger.org inewsource.org
oregoncapitalchronicle.com coloradonewsline.com washingtonstatestandard.com michiganadvance.com nebraskaexaminer.com
floridaphoenix.com georgiarecorder.com virginiamercury.com ncnewsline.com ohiocapitaljournal.com
news.mongabay.com grist.org insideclimatenews.org carbonbrief.org climatechangenews.com
yaleclimateconnections.org earth.org e360.yale.edu skepticalscience.com climatenexus.org
phys.org eurekalert.org scitechdaily.com sciencealert.com universetoday.com
noaa.gov usgs.gov nsf.gov esa.int home.cern
hackaday.com techdirt.com bleepingcomputer.com theregister.com omgubuntu.co.uk
itsfoss.com phoronix.com lwn.net linuxiac.com 9to5linux.com
huggingface.co machinelearningmastery.com marktechpost.com kdnuggets.com artificialintelligence-news.com
krebsonsecurity.com securityaffairs.com schneier.com welivesecurity.com isc.sans.edu
worldbank.org imf.org oecd.org brookings.edu pewresearch.org
news.mit.edu news.stanford.edu news.harvard.edu news.berkeley.edu ox.ac.uk
nih.gov cdc.gov medlineplus.gov fda.gov health.harvard.edu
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
        if not (b"<rss" in head or b"<feed" in head or b"<rdf" in head):
            continue
        for e in feedparser.parse(r.content).entries:
            link = e.get("link")
            if not link:
                continue
            u = clean_url(link)
            if same_site(u, host) and looks_like_article(u, trusted=True):
                dt = e.get("published_parsed") or e.get("updated_parsed")
                items.append((u, time.strftime("%Y-%m-%dT%H:%M:%SZ", dt) if dt else ""))
    return items


async def crawl_items(client, base, host, home_html, rp, delay, want):
    found = {}
    start = base + "/"
    todo, seen, visited = deque([start]), {start}, 0
    cache = {start: home_html}
    while todo and visited < MAX_CRAWL_PAGES and len(found) < want:
        page = todo.popleft()
        visited += 1
        html = cache.pop(page, None)
        if html is None:
            if not rp.can_fetch("*", page):
                continue
            r = await get(client, page, delay)
            if r is None or r.status_code != 200 or "html" not in r.headers.get("content-type", ""):
                continue
            html = r.text
        soup = BeautifulSoup(html[:1_500_000], "html.parser")
        nxt, sections = [], []
        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            if href.startswith(("#", "mailto:", "javascript:", "tel:")):
                continue
            u = clean_url(urljoin(page, href))
            if not u.startswith("http") or not same_site(u, host):
                continue
            if PAGINATION.search(u):
                nxt.append(u)
            elif looks_like_article(u):
                found.setdefault(u, "")
            elif page == start:
                segs = [s for s in urlparse(u).path.split("/") if s]
                if len(segs) == 1 and len(segs[0]) <= 20 and segs[0].lower() not in SKIP_SEG \
                        and not SKIP_EXT.search(segs[0]):
                    sections.append(u)
        for u in nxt + sections[:8]:
            if u not in seen:
                seen.add(u)
                todo.append(u)
    return list(found.items())


async def discover_source(client, source, want):
    base, delay = normalize_source(source), DISC_DELAY
    r = await get(client, base + "/robots.txt", 0)
    text = ""
    if r is not None:
        fp = urlparse(str(r.url))
        base = f"{fp.scheme}://{fp.netloc.lower()}"
        if r.status_code == 200 and "html" not in r.headers.get("content-type", "").lower():
            text = r.text
    rp = RobotFileParser()
    rp.parse(text.splitlines())
    if not rp.can_fetch("*", base + "/"):
        return [], "robots_disallow"
    cd = rp.crawl_delay("*")
    if cd:
        delay = min(max(delay, float(cd)), 5.0)
    host = urlparse(base).netloc
    robots_sm = re.findall(r"(?im)^\s*sitemap:\s*(\S+)", text)

    cand = {}
    for u, lm in await sitemap_items(client, base, host, robots_sm, delay, want):
        cand.setdefault(u, (lm, "sitemap"))

    home_html = ""
    if len(cand) < want:
        h = await get(client, base + "/", delay)
        if h is not None and h.status_code == 200 and "html" in h.headers.get("content-type", ""):
            home_html = h.text
        for u, lm in await feed_items(client, base, home_html, host, delay):
            cand.setdefault(u, (lm, "rss"))
    if len(cand) < want and home_html and not looks_blocked(home_html[:3000]):
        for u, lm in await crawl_items(client, base, host, home_html, rp, delay, want - len(cand)):
            cand.setdefault(u, (lm, "crawl"))

    items = [(u, lm, m) for u, (lm, m) in cand.items() if rp.can_fetch("*", u)]
    dated = sorted((i for i in items if i[1]), key=lambda i: i[1], reverse=True)
    items = (dated + [i for i in items if not i[1]])[:want]
    return items, "ok" if items else "no_links"


async def run_discovery(sources, want, path):
    sem = asyncio.Semaphore(DISC_CONCURRENCY)
    headers = {"User-Agent": UA, "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
               "Accept-Language": "en-US,en;q=0.9"}
    total = 0
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source", "article_url", "lastmod", "discovery_method"])
        async with httpx.AsyncClient(headers=headers, timeout=httpx.Timeout(20.0), follow_redirects=True) as client:
            async def one(src):
                async with sem:
                    try:
                        return src, *await discover_source(client, src, want)
                    except Exception as e:
                        return src, [], f"error:{type(e).__name__}"
            tasks = [asyncio.create_task(one(s)) for s in sources]
            for i, fut in enumerate(asyncio.as_completed(tasks), 1):
                src, items, note = await fut
                for u, lm, m in items:
                    w.writerow([src, u, lm, m])
                f.flush()
                total += len(items)
                print(f"[discovery {i}/{len(sources)}] {src:<26} {len(items):>5} links  ({note})")
    print(f"Discovery done: {total} links -> {path}\n")


# --------------------------------------------------------------------------- #
# EXTRACTION (runs in worker processes for static pages)
# --------------------------------------------------------------------------- #
ARTICLE_TYPES = {"article", "newsarticle", "reportagenewsarticle", "blogposting"}


def _jsonld(soup):
    out = []

    def walk(v):
        if isinstance(v, dict):
            k = v.get("@type", [])
            k = [k] if isinstance(k, str) else k
            if any(str(x).lower() in ARTICLE_TYPES for x in k):
                out.append(v)
            for c in v.values():
                walk(c)
        elif isinstance(v, list):
            for c in v:
                walk(c)

    for s in soup.find_all("script", type="application/ld+json"):
        try:
            walk(json.loads(s.string or s.get_text()))
        except (ValueError, TypeError):
            continue
    return out


def _person(v):
    if isinstance(v, dict):
        return v.get("name", "")
    if isinstance(v, list):
        return ", ".join(n for n in (_person(x) for x in v) if n)
    return v if isinstance(v, str) else ""


def extract_html(html, lastmod=""):
    """Returns (record_dict, ok). Order: JSON-LD -> <p> tags -> trafilatura (longest wins)."""
    rec = {"title": "", "publish_date": "", "author": "", "content": ""}
    soup = BeautifulSoup(html, PARSER)
    jl = _jsonld(soup)
    og = soup.find("meta", attrs={"property": "og:title"})
    page_title = (og.get("content", "").strip() if og else "") or (
        soup.title.get_text(strip=True) if soup.title else "")
    for el in soup(["script", "style", "nav", "footer", "header", "aside", "form", "noscript"]):
        el.decompose()

    best = ""
    for d in jl:
        t = d.get("headline") or d.get("name")
        if isinstance(t, str) and t.strip():
            rec["title"] = t.strip()
        if not rec["author"]:
            rec["author"] = _person(d.get("author"))
        dp = d.get("datePublished", "")
        if isinstance(dp, str) and dp and not rec["publish_date"]:
            rec["publish_date"] = dp
        body = d.get("articleBody", "")
        if isinstance(body, str) and len(body) > len(best):
            best = body.strip()
    rec["title"] = rec["title"] or page_title
    if not rec["author"]:
        tag = soup.find("meta", attrs={"name": "author"})
        if tag:
            rec["author"] = tag.get("content", "")
    if not rec["publish_date"]:
        for attrs in ({"property": "article:published_time"}, {"name": "datePublished"},
                      {"property": "og:published_time"}):
            tag = soup.find("meta", attrs=attrs)
            if tag and tag.get("content"):
                rec["publish_date"] = tag["content"]
                break
    rec["publish_date"] = rec["publish_date"] or lastmod

    if len(best) < MIN_CONTENT_CHARS:
        box = soup.find("article") or soup.find(attrs={"itemprop": "articleBody"}) or soup.find("main")
        ps = box.find_all("p") if box else soup.find_all("p")
        text = "\n".join(t for t in (p.get_text(" ", strip=True) for p in ps) if len(t) >= 40)
        if len(text) > len(best):
            best = text
    if len(best) < MIN_CONTENT_CHARS and trafilatura is not None:
        try:
            text = trafilatura.extract(html) or ""
            if len(text) > len(best):
                best = text
        except Exception:
            pass
    rec["content"] = best
    return rec, len(best.strip()) >= MIN_CONTENT_CHARS


# --------------------------------------------------------------------------- #
# OUTPUT (append-only CSV, thread-safe, resumable)
# --------------------------------------------------------------------------- #
class Out:
    def __init__(self, path, resume, target, stop):
        self.lock, self.target, self.stop = threading.Lock(), target, stop
        self.counts, self.done, self.n = Counter(), {}, 0
        self.t0 = time.time()
        exists = os.path.exists(path) and os.path.getsize(path) > 0
        if resume and exists:
            self._migrate(path)
            with open(path, newline="", encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    if row.get("link"):
                        self.done[row["link"]] = row.get("status", "")
            self.counts.update(s for s in self.done.values() if s == "success")
            print(f"Resumed: {len(self.done)} rows already in {path} "
                  f"({self.counts['success']} success)")
            self.f = open(path, "a", newline="", encoding="utf-8")
            self.w = csv.DictWriter(self.f, fieldnames=COLUMNS, extrasaction="ignore")
        else:
            self.f = open(path, "w", newline="", encoding="utf-8-sig")
            self.w = csv.DictWriter(self.f, fieldnames=COLUMNS, extrasaction="ignore")
            self.w.writeheader()
        if self.counts["success"] >= target:
            stop.set()

    @staticmethod
    def _migrate(path):
        """Old files had 'date' and no 'scraped_at'. Rewrite them to the new header once."""
        with open(path, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        with open(path, newline="", encoding="utf-8-sig") as f:
            header = next(csv.reader(f), [])
        if header == COLUMNS:
            return
        print("Old output format found -> upgrading columns (date -> publish_date, + scraped_at)")
        tmp = path + ".tmp"
        with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                if "date" in r and "publish_date" not in r:
                    r["publish_date"] = r.pop("date")
                r.setdefault("scraped_at", "")
                w.writerow(r)
        os.replace(tmp, path)

    def write(self, link, status, error="", data=None):
        row = {"title": "", "publish_date": "", "author": "", "content": "", "link": link,
               "scraped_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "status": status, "error": "" if status == "success" else error}
        if data:
            row.update(data)
        with self.lock:
            if self.f.closed:
                return
            self.w.writerow(row)
            self.f.flush()
            self.n += 1
            self.counts[status] += 1
            if self.counts["success"] >= self.target:
                self.stop.set()
            if self.n % 500 == 0:
                mins = (time.time() - self.t0) / 60
                print(f"[progress] {self.counts['success']} success | "
                      f"{self.counts['blocked'] + self.counts['captcha']} blocked/captcha | "
                      f"{self.counts['not_found']} 404 | {mins:.1f} min")

    def close(self):
        with self.lock:
            self.f.close()


def interleave(recs):
    by = defaultdict(deque)
    for r in recs:
        by[r["source"]].append(r)
    out = []
    while by:
        for s in list(by):
            out.append(by[s].popleft())
            if not by[s]:
                del by[s]
    return out


# --------------------------------------------------------------------------- #
# PHASE 1: STATIC (async)
# --------------------------------------------------------------------------- #
async def static_stage(todo, out, stop, bq, pool):
    loop = asyncio.get_running_loop()
    gsem = asyncio.Semaphore(STATIC_CONCURRENCY)       # overall safety cap on requests in flight
    by_src = defaultdict(deque)
    for r in todo:
        by_src[r["source"]].append(r)
    headers = {"User-Agent": UA, "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
               "Accept-Language": "en-US,en;q=0.9"}

    async def fetch(client, url):
        """One GET. Returns (status, error, response)."""
        async with gsem:
            try:
                r = await client.get(url)
            except httpx.HTTPError as e:
                return "failed", type(e).__name__, None
        code = r.status_code
        if code in (404, 410):
            return "not_found", f"HTTP {code}", r
        if code == 429 or code >= 500:
            return "failed", f"HTTP {code}", r
        if code >= 400:
            return "blocked", f"HTTP {code}", r
        if "html" not in r.headers.get("content-type", "").lower():
            return "no_content", "not html", r
        return "ok", "", r

    async def extract(rec, r):
        data, ok = await loop.run_in_executor(pool, extract_html, r.text, rec["lastmod"])
        if ok:
            return "success", "", data
        if looks_blocked(r.text):
            return "blocked", "bot-check page", None
        return "no_content", "no text in static HTML", None

    async def run_source(client, src, recs):
        """Everything for ONE source: phase 1 workers, then (right away) its phase 2 worker."""
        work, retry = deque(recs), deque()
        tries = [0, 0]                       # [attempts, blocked]
        browser_only = [False]

        # ---- phase 1: one attempt per page ----
        async def p1():
            while work and not stop.is_set():
                rec = work.popleft()
                if browser_only[0]:
                    bq.put(rec)
                    continue
                status, error, r = await fetch(client, rec["link"])
                data = None
                if status == "ok":
                    status, error, data = await extract(rec, r)
                tries[0] += 1
                tries[1] += status == "blocked"
                if (not browser_only[0] and tries[0] >= BROWSER_ONLY_AFTER
                        and tries[1] / tries[0] >= BROWSER_ONLY_RATIO):
                    browser_only[0] = True
                    print(f"[static] {src}: mostly blocked -> browser only")
                if status in ("success", "not_found"):
                    out.write(rec["link"], status, error, data)
                else:
                    rec["why"] = f"{status}: {error}"
                    if status == "failed":
                        retry.append(rec)
                    else:
                        bq.put(rec)
                await asyncio.sleep(random.uniform(*STATIC_DELAY))

        await asyncio.gather(*(p1() for _ in range(STATIC_PER_SOURCE)))

        # ---- phase 2: 3 s delay before each fetch, up to PHASE2_RETRIES retries ----
        if retry and not stop.is_set():
            print(f"[phase 2] {src}: retrying {len(retry)} failed pages")

        async def p2():
            while retry and not stop.is_set():
                rec = retry.popleft()
                if browser_only[0]:
                    bq.put(rec)
                    continue
                status, error, data = "failed", rec.get("why", ""), None
                for _ in range(PHASE2_RETRIES):
                    if stop.is_set():
                        return
                    await asyncio.sleep(PHASE2_DELAY)
                    status, error, r = await fetch(client, rec["link"])
                    if status == "ok":
                        status, error, data = await extract(rec, r)
                    if status != "failed":
                        break
                    try:                                    # respect Retry-After when given
                        wait = min(float(r.headers.get("retry-after", "")), 10) if r is not None else 0
                    except ValueError:
                        wait = 0
                    if wait:
                        await asyncio.sleep(wait)
                if status in ("success", "not_found"):
                    out.write(rec["link"], status, error, data)
                else:                                       # still failed -> phase 3 (browser)
                    tail = f" (after {PHASE2_RETRIES} retries)" if status == "failed" else ""
                    rec["why"] = f"{status}: {error}{tail}"
                    bq.put(rec)

        await asyncio.gather(*(p2() for _ in range(PHASE2_PER_SOURCE)))

    limits = httpx.Limits(max_connections=STATIC_CONCURRENCY + 50, max_keepalive_connections=100)
    async with httpx.AsyncClient(headers=headers, timeout=STATIC_TIMEOUT, follow_redirects=True,
                                 limits=limits) as client:
        await asyncio.gather(*(run_source(client, src, recs) for src, recs in by_src.items()))
    print("[static] phases 1 and 2 finished for all sources")


# --------------------------------------------------------------------------- #
# PHASE 3: SELENIUM - one thread per source, 5 browsers shared, 10 s page load
# --------------------------------------------------------------------------- #
def make_driver(kind, headless):
    from selenium import webdriver
    if kind == "edge":
        opts, ctor = webdriver.EdgeOptions(), webdriver.Edge
    else:
        opts, ctor = webdriver.ChromeOptions(), webdriver.Chrome
    if headless:
        opts.add_argument("--headless=new")
    opts.page_load_strategy = "eager"           # do not wait for every image/ad
    for a in ("--window-size=1366,768", "--disable-gpu", "--no-sandbox",
              "--disable-dev-shm-usage", "--mute-audio", "--log-level=3", f"--user-agent={UA}"):
        opts.add_argument(a)
    opts.add_experimental_option("prefs", {"profile.managed_default_content_settings.images": 2})
    d = ctor(options=opts)
    d.set_page_load_timeout(PAGE_LOAD_TIMEOUT)
    d.set_script_timeout(4)
    return d


CONSENT_JS = ("const b=[...document.querySelectorAll('button,a')].find(e=>"
              "/^(accept( all)?( cookies)?|i agree|agree|got it|ok)$/i.test((e.innerText||'').trim()));"
              "if(b){b.click();return true}return false;")


def act_human(driver, left):
    """Pause, move the mouse a little and scroll down in uneven steps, like a person reading."""
    def alive(need=0.6):
        return left() > need

    try:
        from selenium.webdriver import ActionChains
        body = driver.find_element("tag name", "body")
        ActionChains(driver).move_to_element_with_offset(body, random.randint(20, 200), random.randint(20, 200)) \
            .pause(random.uniform(0.1, 0.3)) \
            .move_by_offset(random.randint(30, 250), random.randint(20, 200)).perform()
    except Exception:
        pass
    if alive(1):
        time.sleep(random.uniform(0.4, 0.9))                        # "reading" the headline
    if alive(2):
        try:
            driver.execute_script(CONSENT_JS)                       # accept a cookie banner like a visitor
        except Exception:
            pass
    for step in range(random.randint(3, 5)):
        if not alive(1):
            break
        dy = random.randint(250, 700) * (-1 if step == 3 and random.random() < 0.4 else 1)
        try:
            driver.execute_script("window.scrollBy({top: arguments[0], behavior: 'smooth'});", dy)
        except Exception:
            break
        time.sleep(min(random.uniform(0.4, 1.1), max(0.1, left() - 0.5)))


def browser_fetch(driver, rec):
    """One page. Load must finish within PAGE_LOAD_TIMEOUT s, then up to HUMAN_BUDGET s of
    human-like behaviour. Returns (status, error, data)."""
    from selenium.common.exceptions import TimeoutException
    time.sleep(random.uniform(*HUMAN_PRE_DELAY))                    # a person does not open pages instantly
    timed_out = False
    try:
        driver.get(rec["link"])
    except TimeoutException:
        timed_out = True
        try:
            driver.execute_script("window.stop();")
        except Exception:
            pass
    deadline = time.time() + HUMAN_BUDGET

    def left():
        return deadline - time.time()

    try:
        act_human(driver, left)
        html, title = driver.page_source, (driver.title or "").lower()
        data, ok = extract_html(html, rec["lastmod"])
        if not ok and left() > 2 and not any(m in title for m in TITLE_MARKERS):
            time.sleep(min(2.5, left() - 0.5))                      # give JavaScript a moment
            html = driver.page_source
            data, ok = extract_html(html, rec["lastmod"])
        if ok:
            return "success", "", data
        if any(m in title for m in TITLE_MARKERS) or looks_blocked(html):
            return "captcha", "human check / access denied page (skipped, not bypassed)", None
        return ("failed", f"page did not load within {PAGE_LOAD_TIMEOUT}s", None) if timed_out \
            else ("no_content", "no article text even with JavaScript", None)
    except Exception as e:
        raise RuntimeError(str(e)[:150])


class _Slot:
    """One shared browser. Source threads borrow a slot for one page, then give it back."""
    def __init__(self):
        self.driver, self.used = None, 0

    def close(self):
        try:
            self.driver and self.driver.quit()
        except Exception:
            pass
        self.driver = None


def browser_stage(bq, out, stop, args):
    """Starts a dispatcher thread. It reads bq and gives every source its OWN thread and queue.
    Only args.browsers pages are open at the same moment (shared slots)."""
    slots = queue.Queue()
    all_slots = [_Slot() for _ in range(args.browsers)]
    for sl in all_slots:
        slots.put(sl)
    launch_lock, last_launch = threading.Lock(), [0.0]
    streak, banned, lock = Counter(), {}, threading.Lock()

    def open_driver(sl):
        with launch_lock:                                           # browsers start a bit apart
            wait = BROWSER_STAGGER - (time.time() - last_launch[0])
            if wait > 0:
                time.sleep(wait)
            sl.driver = make_driver(args.browser, not args.headed)
            last_launch[0] = time.time()
        sl.used = 0

    def borrow():
        while not stop.is_set():
            try:
                return slots.get(timeout=1)
            except queue.Empty:
                continue
        return None

    def source_worker(src, q):
        while not stop.is_set():
            rec = q.get()
            if rec is None:
                break
            url = rec["link"]
            with lock:
                skip = banned.get(src)
            if skip:
                out.write(url, skip, f"skipped: {FAIL_STREAK_LIMIT} blocked pages in a row from {src}")
                continue
            sl = borrow()
            if sl is None:
                break
            try:
                try:
                    if sl.driver is None or sl.used >= RESTART_BROWSER_EVERY:
                        sl.close()
                        open_driver(sl)
                    sl.used += 1
                    status, error, data = browser_fetch(sl.driver, rec)
                except Exception as e:                              # crashed browser -> new one next time
                    sl.close()
                    status, error, data = "failed", f"browser error: {str(e)[:120]}", None
            finally:
                slots.put(sl)
            with lock:
                if status in ("captcha", "blocked"):
                    streak[src] += 1
                    if streak[src] >= FAIL_STREAK_LIMIT:
                        banned[src] = status
                elif status == "success":
                    streak[src] = 0
            out.write(url, status, error or rec.get("why", ""), data)

    def dispatcher():
        src_q, src_threads = {}, []
        try:
            while not stop.is_set():
                try:
                    rec = bq.get(timeout=1)
                except queue.Empty:
                    continue
                if rec is None:
                    break
                src = rec["source"]
                if src not in src_q:
                    src_q[src] = queue.Queue()
                    t = threading.Thread(target=source_worker, args=(src, src_q[src]),
                                         daemon=True, name=f"browser-{src}")
                    src_threads.append(t)
                    t.start()
                src_q[src].put(rec)
        finally:
            for q in src_q.values():
                q.put(None)
            end = time.time() + 20
            for t in src_threads:
                t.join(timeout=None if not stop.is_set() else max(0.1, end - time.time()))
            for sl in all_slots:
                sl.close()

    t = threading.Thread(target=dispatcher, daemon=True, name="browser-dispatcher")
    t.start()
    return [t]


# --------------------------------------------------------------------------- #
# MAIN
# --------------------------------------------------------------------------- #
def read_links(path, limit_sources, per_source):
    groups, seen = defaultdict(list), set()
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            u, s = (row.get("article_url") or "").strip(), (row.get("source") or "").strip()
            if u and s and u not in seen:
                seen.add(u)
                groups[s].append({"source": s, "link": u, "lastmod": row.get("lastmod", "")})
    keys = list(groups)[:limit_sources] if limit_sources else list(groups)
    out = []
    for k in keys:
        out.extend(groups[k][:per_source] if per_source else groups[k])
    return out


def main():
    global TARGET_SUCCESS, STATIC_PER_SOURCE
    ap = argparse.ArgumentParser(description="Discover + scrape up to 50k news articles")
    ap.add_argument("--target", type=int, default=TARGET_SUCCESS, help="stop after this many successes")
    ap.add_argument("--per-source", type=int, default=PER_SOURCE_LINKS, help="links to discover per source")
    ap.add_argument("--links", default=LINKS_FILE)
    ap.add_argument("--output", default=OUTPUT_FILE)
    ap.add_argument("--skip-discovery", action="store_true", help="reuse the existing links file")
    ap.add_argument("--static-per-source", type=int, default=STATIC_PER_SOURCE,
                    help="phase 1: parallel requests per source (default 3)")
    ap.add_argument("--browsers", type=int, default=BROWSERS, help="parallel Selenium browsers (default 5)")
    ap.add_argument("--browser", choices=["chrome", "edge"], default="chrome")
    ap.add_argument("--headed", action="store_true", help="show the browser windows")
    ap.add_argument("--no-browser", action="store_true", help="static phase only")
    ap.add_argument("--max-minutes", type=float, default=0, help="stop politely after N minutes")
    ap.add_argument("--fresh", action="store_true", help="ignore existing output file")
    ap.add_argument("--test", action="store_true", help="5 sources x 20 articles, target 60")
    args = ap.parse_args()
    STATIC_PER_SOURCE = max(1, args.static_per_source)

    sources, limit_sources, per_src = SOURCES, 0, 0
    if args.test:
        args.target, limit_sources, per_src = 60, 5, 20
        sources = SOURCES[:5]
        args.links = str(Path(__file__).resolve().parents[1] / "Scraper_Data/links/article_links_test.csv")
        args.output = str(Path(__file__).resolve().parents[1] / "Scraper_Data/news_articles_test.csv")
        args.per_source = 60
        args.skip_discovery = False

    # ---- stage 1 ----
    if not args.skip_discovery or not os.path.exists(args.links):
        print(f"STAGE 1: discovering up to {args.per_source} links for {len(sources)} sources\n")
        asyncio.run(run_discovery(sources, args.per_source, args.links))

    # ---- stage 2 ----
    stop = threading.Event()
    if args.max_minutes:
        threading.Timer(args.max_minutes * 60, stop.set).start()
    out = Out(args.output, not args.fresh, args.target, stop)
    recs = read_links(args.links, limit_sources, per_src)
    todo = interleave([r for r in recs if out.done.get(r["link"]) not in FINAL])
    print(f"STAGE 2: {len(recs)} links, {len(todo)} to scrape, target {args.target} successes\n")
    if not todo or stop.is_set():
        print("Nothing to do.")
        out.close()
        return

    bq = queue.Queue()
    threads = []
    if not args.no_browser:
        try:
            import selenium  # noqa: F401
            threads = browser_stage(bq, out, stop, args)
        except ImportError:
            print("Selenium is not installed -> browser phase off.  pip install selenium")
    pool = ProcessPoolExecutor(max_workers=max(2, (os.cpu_count() or 4) - 1))
    try:
        asyncio.run(static_stage(todo, out, stop, bq, pool))
        if threads:
            for _ in threads:
                bq.put(None)
            print("Static phase finished, waiting for the browsers to finish...")
            while any(t.is_alive() for t in threads) and not stop.is_set():
                time.sleep(1)
        else:                                        # no browser: record leftovers as failed
            while not bq.empty():
                r = bq.get_nowait()
                out.write(r["link"], "failed", r.get("why", "needs browser"))
    except KeyboardInterrupt:
        print("\nStopped by user. Everything finished so far is saved.")
        stop.set()
    finally:
        stop.set()
        time.sleep(1)
        pool.shutdown(wait=False, cancel_futures=True)
        out.close()

    print("\n" + "=" * 60 + "\nSUMMARY\n" + "=" * 60)
    for s, c in sorted(out.counts.items()):
        print(f"  {s:<12} {c}")
    print(f"CSV: {args.output}   time: {(time.time() - out.t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
