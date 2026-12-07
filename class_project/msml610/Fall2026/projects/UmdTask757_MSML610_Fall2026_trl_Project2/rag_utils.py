import hashlib
import json
import re
import time
import urllib.robotparser
from pathlib import Path
from urllib.parse import urljoin, urlparse

import pandas as pd

USER_AGENT = "Mozilla/5.0 (compatible; msml610-research-crawler)"

IRS_PUBS = {
    "p590a": "Pub 590-A Contributions to IRAs",
    "p590b": "Pub 590-B Distributions from IRAs",
    "p560": "Pub 560 Retirement Plans for Small Business",
    "p571": "Pub 571 Tax-Sheltered Annuity Plans (403(b))",
    "p575": "Pub 575 Pension and Annuity Income",
    "p969": "Pub 969 Health Savings Accounts",
    "p970": "Pub 970 Tax Benefits for Education",
    "p550": "Pub 550 Investment Income and Expenses",
    "p544": "Pub 544 Sales and Other Dispositions of Assets",
    "p523": "Pub 523 Selling Your Home",
    "p936": "Pub 936 Home Mortgage Interest Deduction",
    "p17": "Pub 17 Your Federal Income Tax",
}

CRAWL_SOURCES = [
    {"source": "CFPB", "license": "US government work (public domain)",
     "seeds": ["https://www.consumerfinance.gov/consumer-tools/fraud/",
               "https://www.consumerfinance.gov/consumer-tools/credit-reports-and-scores/",
               "https://www.consumerfinance.gov/consumer-tools/debt-collection/",
               "https://www.consumerfinance.gov/consumer-tools/credit-cards/",
               "https://www.consumerfinance.gov/consumer-tools/student-loans/",
               "https://www.consumerfinance.gov/consumer-tools/retirement/",
               "https://www.consumerfinance.gov/consumer-tools/mortgages/",
               "https://www.consumerfinance.gov/consumer-tools/save-as-you-go/"],
     "prefixes": ["https://www.consumerfinance.gov/consumer-tools/",
                  "https://www.consumerfinance.gov/ask-cfpb/"],
     "max_pages": 600},
    {"source": "US Department of Labor EBSA", "license": "US government work (public domain)",
     "seeds": ["https://www.dol.gov/agencies/ebsa/about-ebsa/our-activities/resource-center/publications"],
     "prefixes": ["https://www.dol.gov/agencies/ebsa/about-ebsa/our-activities/resource-center/publications/"],
     "max_pages": 80},
    {"source": "FDIC", "license": "US government work (public domain)",
     "seeds": ["https://www.fdic.gov/resources/deposit-insurance/"],
     "prefixes": ["https://www.fdic.gov/resources/deposit-insurance/"],
     "max_pages": 60},
    {"source": "Saylor Academy Personal Finance (open textbook)", "license": "CC BY-NC-SA 3.0",
     "seeds": ["https://saylordotorg.github.io/text_personal-finance/index.html"],
     "prefixes": ["https://saylordotorg.github.io/text_personal-finance/s"],
     "max_pages": 120},
]


class PoliteFetcher:
    def __init__(self, delay=1.0, timeout=30):
        import requests

        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.delay, self.timeout = delay, timeout
        self.robots, self.last = {}, 0.0

    def allowed(self, url):
        root = f"{urlparse(url).scheme}://{urlparse(url).netloc}"
        if root not in self.robots:
            rp = urllib.robotparser.RobotFileParser()
            try:
                r = self.session.get(root + "/robots.txt", timeout=self.timeout)
                rp.parse(r.text.splitlines() if r.status_code == 200 else [])
            except Exception:
                rp.parse([])
            self.robots[root] = rp
        return self.robots[root].can_fetch(USER_AGENT, url)

    def get(self, url):
        if not self.allowed(url):
            return None
        wait = self.delay - (time.time() - self.last)
        if wait > 0:
            time.sleep(wait)
        self.last = time.time()
        try:
            r = self.session.get(url, timeout=self.timeout)
        except Exception:
            return None
        if r.status_code != 200 or "text/html" not in r.headers.get("content-type", ""):
            return None
        return r.text


def html_to_markdown(html, url):
    import trafilatura

    md = trafilatura.extract(html, url=url, output_format="markdown", include_tables=True,
                             include_links=False, include_comments=False, favor_recall=True)
    return md or ""


def page_title(html):
    m = re.search(r"<title[^>]*>(.*?)</title>", html, re.S | re.I)
    return re.sub(r"\s+", " ", m.group(1)).strip() if m else ""


def extract_links(html, base, prefixes):
    links = set()
    for href in re.findall(r'href="([^"#]+)"', html):
        u = urljoin(base, href).split("?")[0]
        if any(u.startswith(p) for p in prefixes):
            links.add(u)
    return links


def crawl_source(spec, fetcher, out_dir):
    out = Path(out_dir) / "pages"
    out.mkdir(parents=True, exist_ok=True)
    queue, seen, n = list(spec["seeds"]), set(), 0
    while queue and n < spec["max_pages"]:
        url = queue.pop(0)
        if url in seen:
            continue
        seen.add(url)
        html = fetcher.get(url)
        if not html:
            continue
        queue.extend(sorted(extract_links(html, url, spec["prefixes"]) - seen))
        md = html_to_markdown(html, url)
        if len(md.split()) < 80:
            continue
        rec = {"source": spec["source"], "license": spec["license"], "url": url,
               "title": page_title(html), "markdown": md}
        name = hashlib.md5(url.encode()).hexdigest()[:16]
        (out / f"{name}.json").write_text(json.dumps(rec))
        n += 1
    return n


def fetch_irs(fetcher, out_dir, pubs=IRS_PUBS):
    out = Path(out_dir) / "pages"
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for code, title in pubs.items():
        url = f"https://www.irs.gov/publications/{code}"
        html = fetcher.get(url)
        if not html:
            continue
        md = irs_html_to_markdown(html)
        rec = {"source": "IRS", "license": "US government work (public domain)", "url": url,
               "title": title, "markdown": md}
        (out / f"irs_{code}.json").write_text(json.dumps(rec))
        n += 1
    return n


def load_pages(out_dir):
    return [json.loads(p.read_text()) for p in sorted((Path(out_dir) / "pages").glob("*.json"))]


GENERIC_HEADINGS = re.compile(r"^(introduction|future developments|what.s new|reminders|appendices)$", re.I)
HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
TIME_SENSITIVE = re.compile(r"\$\s?\d[\d,]*|\b(19|20)\d{2}\b")


def split_sections(md):
    sections, path, buf = [], [], []
    for line in md.splitlines():
        m = HEADING.match(line.strip())
        if m:
            if buf:
                sections.append((list(path), "\n".join(buf).strip()))
                buf = []
            level, text = len(m.group(1)), m.group(2).strip().strip("*")
            path = path[:level - 1] + [text]
        else:
            buf.append(line)
    if buf:
        sections.append((list(path), "\n".join(buf).strip()))
    return [(p, t) for p, t in sections if t]


def split_blocks(text):
    blocks, cur, in_table = [], [], False
    for line in text.splitlines():
        is_table = line.strip().startswith("|")
        is_item = bool(re.match(r"^\s*([-*+]|\d+\.)\s", line))
        if not line.strip():
            if cur and not in_table:
                blocks.append("\n".join(cur))
                cur = []
            continue
        if cur and in_table and not is_table:
            blocks.append("\n".join(cur))
            cur = []
        in_table = is_table
        if is_item and cur and not re.match(r"^\s*([-*+]|\d+\.)\s", cur[-1]) and not in_table:
            blocks.append("\n".join(cur))
            cur = []
        cur.append(line)
    if cur:
        blocks.append("\n".join(cur))
    return blocks


def words(t):
    return len(t.split())


def pack_blocks(blocks, target=300, max_words=450, overlap=40):
    chunks, cur = [], []
    for b in blocks:
        bw = words(b)
        if bw > max_words and not b.lstrip().startswith("|"):
            sentences = re.split(r"(?<=[.!?])\s+", b)
            parts, part = [], []
            for s in sentences:
                if words(" ".join(part + [s])) > target and part:
                    parts.append(" ".join(part))
                    part = []
                part.append(s)
            if part:
                parts.append(" ".join(part))
            for p in parts:
                if cur:
                    chunks.append("\n\n".join(cur))
                    cur = []
                chunks.append(p)
            continue
        if cur and words("\n\n".join(cur + [b])) > target:
            chunks.append("\n\n".join(cur))
            tail = " ".join("\n\n".join(cur).split()[-overlap:]) if overlap else ""
            cur = [tail] if tail and not b.lstrip().startswith("|") else []
        cur.append(b)
    if cur:
        chunks.append("\n\n".join(cur))
    return [c for c in chunks if words(c) >= 25 and not is_link_list(c)]


def is_link_list(text):
    w = max(words(text), 1)
    return text.count("?") / w > 0.04 and text.count(".") / w < 0.03


def chunk_page(page, target=300, max_words=450, overlap=40, min_section=60):
    sections = split_sections(page["markdown"])
    merged = []
    for path, text in sections:
        if merged and words(text) < min_section and merged[-1][0][:1] == path[:1]:
            merged[-1] = (merged[-1][0], merged[-1][1] + "\n\n" + text)
        else:
            merged.append((path, text))
    out = []
    for path, text in merged:
        clean = [p for i, p in enumerate(path) if p and p != page["title"]
                 and (i == len(path) - 1 or not GENERIC_HEADINGS.match(p))]
        crumb = " > ".join([page["title"]] + clean[-3:])
        for body in pack_blocks(split_blocks(text), target, max_words, overlap):
            out.append({
                "source": page["source"], "license": page["license"], "url": page["url"],
                "title": page["title"], "section": " > ".join(path),
                "header": f"[{page['source']}: {crumb}]",
                "text": body.strip(),
                "time_sensitive": bool(TIME_SENSITIVE.search(body)),
            })
    return out


def normalize(t):
    return re.sub(r"\W+", " ", t.lower()).strip()


def dedupe_chunks(chunks, near_threshold=0.92):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    seen, unique = set(), []
    for c in chunks:
        h = hashlib.md5(normalize(c["text"]).encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            unique.append(c)
    if len(unique) < 2:
        return unique
    X = TfidfVectorizer(min_df=1).fit_transform([c["text"] for c in unique])
    keep = [True] * len(unique)
    for i in range(len(unique) - 1):
        if not keep[i]:
            continue
        sims = cosine_similarity(X[i], X[i + 1:]).ravel()
        for j in (sims > near_threshold).nonzero()[0]:
            keep[i + 1 + j] = False
    return [c for c, k in zip(unique, keep) if k]


def build_chunks(pages, **kwargs):
    chunks = [c for p in pages for c in chunk_page(p, **kwargs)]
    chunks = dedupe_chunks(chunks)
    for i, c in enumerate(chunks):
        c["chunk_id"] = i
    return pd.DataFrame(chunks)


IRS_SKIP = re.compile(r"how to get tax help|^index|access your tax information|comments and suggestions|getting answers|ordering tax|"
                      r"irs social media|taxpayer advocate|understanding an irs notice", re.I)


def irs_html_to_markdown(html):
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    bodies = soup.find_all("div", class_="field--name-body") or [soup]
    lines, skip = [], False
    levels = {"role-hd1": 2, "role-hd2": 3, "role-hd3": 4, "role-intro": 2}
    for body in bodies:
        for el in body.find_all(["h1", "h2", "h3", "h4", "p", "li", "table"]):
            if el.find_parent(["li", "table"]) and el.name in ("p", "li"):
                continue
            text = re.sub(r"\s+", " ", el.get_text(" ", strip=True))
            if not text:
                continue
            cls = el.get("class") or []
            if el.name in ("h1", "h2") or (el.name == "h4" and any(c in levels for c in cls)):
                if el.name == "h1":
                    skip = False
                    continue
                level = 2 if el.name == "h2" else max(levels.get(c, 0) for c in cls)
                skip = bool(IRS_SKIP.search(text))
                if not skip:
                    lines.append("#" * level + " " + text)
                continue
            if skip:
                continue
            if el.name == "h3":
                lines.append(f"**{text}**")
            elif el.name == "li":
                lines.append(f"- {text}")
            elif el.name == "table":
                rows = []
                for tr in el.find_all("tr"):
                    cells = [re.sub(r"\s+", " ", c.get_text(" ", strip=True)) for c in tr.find_all(["th", "td"])]
                    if any(cells):
                        rows.append("| " + " | ".join(cells) + " |")
                lines.append("\n".join(rows))
            else:
                lines.append(text)
            lines.append("")
    return "\n".join(lines)


EMBED_MODEL = "BAAI/bge-base-en-v1.5"
RERANK_MODEL = "BAAI/bge-reranker-base"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def tokenize(text):
    return re.findall(r"[a-z0-9]+(?:\([a-z0-9]+\))?", text.lower())


class Retriever:
    def __init__(self, chunks, embeddings=None, embed_model=EMBED_MODEL, rerank_model=RERANK_MODEL,
                 device=None):
        from rank_bm25 import BM25Okapi
        from sentence_transformers import CrossEncoder, SentenceTransformer

        self.chunks = chunks.reset_index(drop=True)
        self.docs = (self.chunks["header"] + "\n" + self.chunks["text"]).tolist()
        self.bm25 = BM25Okapi([tokenize(d) for d in self.docs])
        self.embedder = SentenceTransformer(embed_model, device=device)
        self.embeddings = embeddings if embeddings is not None else self.embedder.encode(
            self.docs, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        self.reranker = CrossEncoder(rerank_model, device=device) if rerank_model else None

    def save_embeddings(self, path):
        import numpy as np

        np.save(path, self.embeddings)

    def candidates(self, query, n=40, rrf_k=60):
        import numpy as np

        bm = self.bm25.get_scores(tokenize(query))
        q = self.embedder.encode([QUERY_PREFIX + query], normalize_embeddings=True, show_progress_bar=False)[0]
        dense = self.embeddings @ q
        scores = {}
        for ranking in (np.argsort(-bm)[:n], np.argsort(-dense)[:n]):
            for rank, idx in enumerate(ranking):
                scores[int(idx)] = scores.get(int(idx), 0.0) + 1.0 / (rrf_k + rank + 1)
        return [i for i, _ in sorted(scores.items(), key=lambda x: -x[1])[:n]]

    def search(self, query, k=5, n_candidates=30):
        cand = self.candidates(query, n=n_candidates)
        if self.reranker is not None:
            rs = self.reranker.predict([(query, self.docs[i]) for i in cand], show_progress_bar=False)
            order = [cand[i] for i in sorted(range(len(cand)), key=lambda j: -rs[j])]
        else:
            order = cand
        out = self.chunks.iloc[order[:k]].copy()
        out["rank"] = range(1, len(out) + 1)
        return out


def format_passages(hits, max_words=220):
    parts = []
    for i, (_, h) in enumerate(hits.iterrows(), start=1):
        text = " ".join(h["text"].split()[:max_words])
        flag = " (figures may change yearly; verify current values)" if h["time_sensitive"] else ""
        parts.append(f"[{i}] {h['header']}{flag}\n{text}")
    return "\n\n".join(parts)


RETRIEVAL_CHECKS = [
    ("Can I take out my Roth IRA contributions at any time without tax or penalty?", "Pub 590-B"),
    ("Do I have to take required minimum distributions from my own Roth IRA?", "Pub 590-B"),
    ("Is there a 10% penalty for withdrawing from a traditional IRA before 59 and a half?", "Pub 590-B"),
    ("Can I deduct traditional IRA contributions if I have a 401k at work?", "Pub 590-A"),
    ("Can I contribute to a Roth IRA if my income is high?", "Pub 590-A"),
    ("Is a direct rollover from a 401k to an IRA taxable?", "Pub 590-A"),
    ("Do I need a high deductible health plan to contribute to an HSA?", "Pub 969"),
    ("Are 529 plan withdrawals tax free for college expenses?", "Pub 970"),
    ("What is the wash sale rule when selling stock at a loss?", "Pub 550"),
    ("How long must I hold a stock for long term capital gains?", "Pub 550|Pub 544"),
    ("How does a 403(b) plan work for teachers?", "Pub 571"),
    ("Does FDIC insurance cover stocks and mutual funds?", "FDIC"),
    ("How do series I savings bonds work and how long must I hold them?", "IRS|Saylor"),
    ("What is an expense ratio and how do fund fees affect my returns?", "Saylor|EBSA"),
    ("What is diversification and asset allocation?", "Saylor"),
    ("How can I improve my credit score?", "CFPB|Saylor"),
    ("What should I know about the fees in my 401k plan?", "EBSA"),
    ("How do I spot investment fraud or a Ponzi scheme?", "CFPB|Saylor"),
    ("How much should I keep in an emergency fund?", "CFPB|Saylor"),
    ("What happens to my credit if a debt goes to collections?", "CFPB"),
]


def retrieval_hit_rate(retriever, checks=RETRIEVAL_CHECKS, k=5):
    rows = []
    for q, expected in checks:
        hits = retriever.search(q, k=k)
        found = hits["header"].str.contains(expected, regex=True).any()
        rows.append({"query": q, "expected": expected, "hit": bool(found), "top1": hits.iloc[0]["header"][:120]})
    df = pd.DataFrame(rows)
    return df["hit"].mean(), df


RAG_SYSTEM_PROMPT = (
    "You are a careful personal finance advisor. You are given reference passages from official and "
    "textbook sources, numbered [1], [2] and so on. Use them for every rule, limit, tax treatment or "
    "product fact, and cite the passage number in brackets when you rely on it. If the passages do not "
    "cover something, say so and give general guidance instead of inventing details. Give specific, "
    "actionable advice that fits the person's situation. Only split into scenarios when a missing "
    "detail truly changes the advice. Never promise returns, and tell the person to verify figures "
    "that change yearly."
)


def retrieval_query(question, max_words=120):
    return " ".join(question.split()[:max_words])


def build_rag_messages(question, passages):
    user = f"Reference passages:\n\n{passages}\n\nQuestion:\n{question}"
    return [{"role": "system", "content": RAG_SYSTEM_PROMPT}, {"role": "user", "content": user}]


REVISER_PROMPT = """You are a senior financial planner and fact checker. Below is a personal finance question, reference passages from official and textbook sources, and a draft answer written by another advisor.

Step 1: check every factual claim in the draft (account rules, tax treatment, limits, product facts, definitions). Put each claim in one of three groups:
- WRONG: contradicted by the passages or false based on well established knowledge. These are errors.
- CORRECT BUT NOT IN THE PASSAGES: true general knowledge that the passages simply do not cover. These are NOT errors. Keep them.
- SPECULATION: a guess presented as a fact, such as how often companies do something. Soften it into a suggestion, such as "ask whether they will waive it".

Step 2: write the improved answer for the person.
- Fix every WRONG claim. Never invent numbers, products or rules.
- Keep correct, useful advice even when no passage covers it.
- Cite a passage as [1], [2] only when it directly supports the sentence.
- Never mention "the passages", "the references" or "the sources" in the answer. Write naturally to the person.
- Remove filler: no generic empathy openers, no boilerplate disclaimers, and no "Scenario" labels unless a missing detail truly changes the advice.
- Keep the useful structure of the draft. Aim for 150 to 350 words.

Question:
{question}

Reference passages:
{passages}

Draft answer:
{draft}

Reply in exactly this format:
ERRORS:
- one line per WRONG claim only, saying what is wrong and the correct fact, or "- none"
REVISED ANSWER:
the full improved answer"""


def parse_revision(text):
    m = re.search(r"ERRORS:\s*(.*?)\s*REVISED ANSWER:\s*(.*)", text, re.S | re.I)
    if not m:
        return None, None
    errors = [e.strip("-* ").strip() for e in m.group(1).splitlines() if e.strip("-* ").strip()]
    errors = [e for e in errors if e.lower() not in ("none", "none.")]
    revised = m.group(2).strip()
    return errors, (revised if len(revised.split()) >= 40 else None)


GATE_PROMPT = """You are an impartial reviewer of personal finance advice. Compare two answers to the same question, using the reference passages to check facts.

Judge, in this order of importance:
1. Accuracy: no false rules, invented numbers or invented products.
2. Helpfulness: answers the actual question with specific, practical steps for this person.
3. Clarity: no filler, no boilerplate.

Question:
{question}

Reference passages:
{passages}

Answer A:
{a}

Answer B:
{b}

Reply with exactly one word: A, B or TIE."""


def parse_gate(text):
    m = re.search(r"\b(TIE|A|B)\b", text.strip().upper())
    return m.group(1) if m else None
