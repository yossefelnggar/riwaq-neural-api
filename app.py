# -*- coding: utf-8 -*-
"""Riwaq Neural API — a neural retrieval service over Riwaq's own articles only.

Pure Python + numpy: an Arabic-aware TF-IDF index plus a small neural encoder
(2-layer MLP trained contrastively with in-batch negatives) that maps passages
and questions into the same 64-d vector space. No paid services, no external
model downloads. Every answer is grounded in Riwaq articles and cites them.

POST /ask  (header: X-API-Key)  {"question": "..."}
"""
import concurrent.futures
import hmac
import html
import json
import math
import os
import random
import re
import time
import urllib.request
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

# ============ corpus (Riwaq's own articles) ============


BASE = 'https://riwaq-ar.pages.dev'
UA = {'User-Agent': 'Mozilla/5.0 (compatible; RiwaqNN/1.0; +https://riwaq-ar.pages.dev)'}
SECTIONS = {'economy': 'اقتصاد وأعمال', 'science': 'علوم', 'health': 'طب وصحة', 'success': 'قصص نجاح'}

def _get(url, timeout=25):
    req = urllib.request.Request(url, headers=UA)
    return urllib.request.urlopen(req, timeout=timeout).read().decode('utf-8', 'ignore')

def _clean(s):
    s = re.sub(r'<[^>]+>', ' ', s)
    s = html.unescape(s)
    return re.sub(r'\s+', ' ', s).strip()

def _sections():
    out = {}
    for slug in SECTIONS:
        for page in range(1, 6):
            url = f'{BASE}/s/{slug}' + ('' if page == 1 else f'?page={page}')
            try:
                h = _get(url)
            except Exception:
                break
            found = re.findall(r'href="(/post/[a-z0-9\-]+)"', h)
            new = [p for p in found if p not in out]
            for p in new:
                out[p] = slug
            if not new or len(new) < 3:
                break
    return out

def _rss():
    out = []
    try:
        x = _get(f'{BASE}/rss.xml')
        for it in re.findall(r'<item>(.*?)</item>', x, re.S):
            l = re.search(r'<link>(.*?)</link>', it, re.S)
            t = re.search(r'<title>(.*?)</title>', it, re.S)
            if l:
                out.append((l.group(1).strip(), html.unescape(_clean(t.group(1))) if t else ''))
    except Exception:
        pass
    return out

def _post(path):
    try:
        h = _get(BASE + path)
    except Exception:
        return None
    t = re.search(r'<h1[^>]*>(.*?)</h1>', h, re.S)
    d = re.search(r'<meta name="description" content="([^"]*)"', h)
    body = re.search(r'<article class="article">(.*?)</article>', h, re.S)
    blocks = []
    if body:
        for m in re.finditer(r'<(h2|h3|p|li)[^>]*>(.*?)</\1>', body.group(1), re.S):
            txt = _clean(m.group(2))
            if txt and len(txt) > 12:
                blocks.append(txt)
    text = '\n'.join(blocks)
    if len(text) < 400:
        # some articles nest markup inside <article>; fall back to the whole page's paragraphs
        blocks = [t for t in (_clean(m.group(1)) for m in re.finditer(r'<p[^>]*>(.*?)</p>', h, re.S)) if len(t) > 40]
        text = '\n'.join(blocks)
    if len(text) < 400:
        return None
    date = re.search(r'"datePublished":"([^"]+)"', h)
    return {'slug': path.split('/')[-1], 'url': BASE + path,
            'title': _clean(t.group(1)) if t else '',
            'desc': html.unescape(d.group(1)) if d else '',
            'date': date.group(1) if date else '', 'text': text}

def build_corpus(log=print):
    secs = _sections()
    rss = dict(_rss())
    paths = sorted(secs.keys() | {('/post/' + u.split('/post/')[-1]) for u, _ in rss.items()})
    log(f'riwaq: {len(paths)} article paths')
    docs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for d in ex.map(_post, paths):
            if not d:
                continue
            slug = '/post/' + d['slug']
            d['section'] = SECTIONS.get(secs.get(slug, ''), '')
            if not d['title'] and rss.get(d['url']):
                d['title'] = rss[d['url']]
            docs.append(d)
    docs.sort(key=lambda d: d.get('date', ''), reverse=True)
    log(f'riwaq: {len(docs)} articles parsed')
    return docs

CACHE = os.environ.get('RIWAQ_CACHE', '/tmp/riwaq_corpus.json')

def load_corpus(log=print):
    docs = build_corpus(log=log)
    if docs:
        try:
            with open(CACHE, 'w', encoding='utf-8') as f:
                json.dump(docs, f, ensure_ascii=False)
        except Exception:
            pass
        return docs
    if os.path.exists(CACHE):
        log('riwaq: live fetch empty, using cached corpus')
        return json.load(open(CACHE, encoding='utf-8'))
    raise RuntimeError('no corpus')

# ============ engine (TF-IDF + trained encoder) ============


AR_DIAC = re.compile(r'[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]')
STOP = set("""من في علي الى عن ان ما لا لم لن هو هي هم هن نحن انا انت هذا هذه ذلك تلك التي الذي الذين مع بعد قبل بين كل بعض غير حيث كما قد كان كانت يكون تكون ايضا او ثم حتي اذا لكن بل عند لدي منذ خلال حول ضد دون سوي اي كيف لماذا ماذا متي اين هل هناك هنالك يمكن ولا وما ومن وفي وهو وهي به بها له لها فيه فيها عليه عليها الي انه انها كده كدا يعني زي برضو كمان ليه ليش ازاي ازاى ايه ايش فين امتى ده دي دا دول بقى بقي ممكن عايز عاوز كام قد ازا مشكو""".split())
PREFIX = ('وال','بال','كال','فال','لل','ال','بي','و','ف','ب','ك','ل')
SUFFIX = ('ات','ون','ين','ان','ها','هم','نا','ية','ه','ي')

def norm(s: str) -> str:
    s = AR_DIAC.sub('', s)
    for a, b in (('أ','ا'),('إ','ا'),('آ','ا'),('ٱ','ا'),('ى','ي'),('ئ','ي'),('ؤ','و'),('ة','ه')):
        s = s.replace(a, b)
    s = re.sub(r'[^\w\u0600-\u06FF\s]+', ' ', s)
    return re.sub(r'\s+', ' ', s).lower().strip()

def stem(t: str) -> str:
    for p in PREFIX:
        if len(t) - len(p) >= 3 and t.startswith(p):
            t = t[len(p):]; break
    for s in SUFFIX:
        if len(t) - len(s) >= 3 and t.endswith(s):
            t = t[:-len(s)]; break
    return t

def toks(s: str):
    return [stem(t) for t in norm(s).split() if len(t) > 1 and t not in STOP]

def features(s: str):
    """unigrams + bigrams of stems"""
    t = toks(s)
    f = list(t)
    f += [t[i] + '_' + t[i+1] for i in range(len(t)-1)]
    return f

class Index:
    def __init__(self, docs, max_features=2800, min_df=1):
        self.docs = docs
        self.passages = []      # list of dict(text, article_idx, pos)
        for di, d in enumerate(docs):
            chunks = self._chunk(d['text'])
            head = (d.get('title', '') + ' ' + d.get('desc', '')).strip()
            for pos, c in enumerate(chunks):
                self.passages.append({'text': c, 'doc': di, 'pos': pos,
                                      'index_text': (head + ' ' + c) if pos == 0 else (d.get('title', '') + ' ' + c)})
        df = {}
        for p in self.passages:
            for f in set(features(p['index_text'])):
                df[f] = df.get(f, 0) + 1
        items = [(f, c) for f, c in df.items() if c >= min_df]
        items.sort(key=lambda x: -x[1])
        items = items[:max_features]
        self.vocab = {f: i for i, (f, _) in enumerate(items)}
        N = len(self.passages)
        self.idf = np.zeros(len(self.vocab), dtype=np.float32)
        for f, i in self.vocab.items():
            self.idf[i] = math.log((1 + N) / (1 + df[f])) + 1.0
        self.X = np.zeros((N, len(self.vocab)), dtype=np.float32)
        for pi, p in enumerate(self.passages):
            self.X[pi] = self.vector(p['index_text'])
        self.norm_rows(self.X)

    @staticmethod
    def _chunk(text, target=420, minlen=140):
        parts = [p.strip() for p in text.split('\n') if p.strip()]
        out, cur = [], ''
        for p in parts:
            if len(cur) + len(p) + 1 <= target * 1.6:
                cur = (cur + ' ' + p).strip()
                if len(cur) >= target:
                    out.append(cur); cur = ''
            else:
                if cur: out.append(cur)
                cur = p if len(p) <= target * 2 else p
        if cur: out.append(cur)
        out = [c for c in out if len(c) >= minlen] or out
        return out

    @staticmethod
    def norm_rows(M):
        n = np.linalg.norm(M, axis=1, keepdims=True)
        n[n == 0] = 1.0
        M /= n

    def vector(self, text):
        v = np.zeros(len(self.vocab), dtype=np.float32)
        fs = features(text)
        if not fs: return v
        tf = {}
        for f in fs: tf[f] = tf.get(f, 0) + 1
        for f, c in tf.items():
            i = self.vocab.get(f)
            if i is not None:
                v[i] = (1 + math.log(c)) * self.idf[i]
        return v

    def lexical_scores(self, q):
        v = self.vector(q); n = np.linalg.norm(v)
        if n == 0: return np.zeros(len(self.passages), dtype=np.float32)
        return (self.X @ (v / n)).astype(np.float32)

class Encoder:
    """2-layer neural encoder trained contrastively (InfoNCE) on Riwaq passages. Pure numpy."""
    def __init__(self, d_in, d_hidden=96, d_out=64, seed=7):
        rng = np.random.default_rng(seed)
        self.W1 = (rng.standard_normal((d_in, d_hidden)) * np.sqrt(2.0 / d_in)).astype(np.float32)
        self.b1 = np.zeros(d_hidden, dtype=np.float32)
        self.W2 = (rng.standard_normal((d_hidden, d_out)) * np.sqrt(2.0 / d_hidden)).astype(np.float32)
        self.b2 = np.zeros(d_out, dtype=np.float32)
        self.params = ['W1', 'b1', 'W2', 'b2']
        self.m = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.v = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.t = 0

    def forward(self, X, train=False, drop=0.0, rng=None):
        h_pre = X @ self.W1 + self.b1
        h = np.tanh(h_pre)
        mask = None
        if train and drop > 0:
            mask = (rng.random(h.shape) > drop).astype(np.float32) / (1 - drop)
            h = h * mask
        z = h @ self.W2 + self.b2
        n = np.linalg.norm(z, axis=1, keepdims=True); n[n == 0] = 1
        e = z / n
        return e, (X, h, h_pre, mask, z, n)

    def encode(self, X):
        return self.forward(X)[0]

    def adam(self, grads, lr=2e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for k in self.params:
            g = grads[k]
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * (g * g)
            mh = self.m[k] / (1 - b1 ** self.t); vh = self.v[k] / (1 - b2 ** self.t)
            getattr(self, k)[...] -= lr * mh / (np.sqrt(vh) + eps)

    def backward(self, cache, dE, lr, l2=1e-4):
        X, h, h_pre, mask, z, n = cache
        # gradient through L2 normalisation: dZ = (dE - e*(e·dE)) / n
        e = z / n
        dZ = (dE - e * np.sum(e * dE, axis=1, keepdims=True)) / n
        gW2 = h.T @ dZ + l2 * self.W2
        gb2 = dZ.sum(0)
        dh = dZ @ self.W2.T
        if mask is not None: dh = dh * mask
        dh_pre = dh * (1 - h * h)
        gW1 = X.T @ dh_pre + l2 * self.W1
        gb1 = dh_pre.sum(0)
        self.adam({'W1': gW1, 'b1': gb1, 'W2': gW2, 'b2': gb2}, lr=lr)

def train_encoder(index, epochs=70, batch=96, seed=11, log=None):
    rng = np.random.default_rng(seed)
    random.seed(seed)
    d_in = index.X.shape[1]
    enc = Encoder(d_in)
    N = len(index.passages)
    # positive pair targets: article headline vector for its passages + neighbouring passages
    heads = np.zeros((len(index.docs), d_in), dtype=np.float32)
    for di, d in enumerate(index.docs):
        heads[di] = index.vector(d['title'] + ' ' + d.get('desc', ''))
    Index.norm_rows(heads)
    pairs = []
    by_doc = {}
    for pi, p in enumerate(index.passages):
        by_doc.setdefault(p['doc'], []).append(pi)
    for pi, p in enumerate(index.passages):
        pairs.append((pi, p['doc']))
        sib = by_doc[p['doc']]
        k = sib.index(pi)
        if k + 1 < len(sib):
            pairs.append((pi, sib[k + 1]))
    for ep in range(epochs):
        rng.shuffle(pairs)
        tot = 0.0; steps = 0
        for s in range(0, len(pairs), batch):
            b = pairs[s:s + batch]
            if len(b) < 8: continue
            ai = np.array([x[0] for x in b]); bi = np.array([x[1] for x in b])
            Xa = index.X[ai]; Xb = index.X[bi]
            ea, ca = enc.forward(Xa, train=True, drop=0.15, rng=rng)
            eb, cb = enc.forward(Xb, train=True, drop=0.15, rng=rng)
            logits = (ea @ eb.T) / 0.07
            logits -= logits.max(1, keepdims=True)
            P = np.exp(logits); P /= P.sum(1, keepdims=True)
            loss = -np.log(np.diag(P) + 1e-9).mean(); tot += float(loss); steps += 1
            dA = (P - np.eye(len(b))) / len(b) / 0.07
            enc.backward(ca, dA @ eb, lr=3e-3)
            enc.backward(cb, dA.T @ ea, lr=3e-3)
        if log and ep % 40 == 0:
            log(f'epoch {ep} loss {tot/max(steps,1):.4f}')
    return enc

class Engine:
    def __init__(self, docs, log=print, frozen=None):
        self.docs = docs
        if frozen is not None:
            idx = Index.__new__(Index)
            idx.docs = docs
            idx.passages = frozen['passages']
            idx.vocab = frozen['vocab']
            idx.idf = frozen['idf']
            idx.X = frozen['X']
            self.index = idx
            enc = Encoder(frozen['X'].shape[1])
            enc.W1 = frozen['W1']; enc.b1 = frozen['b1']
            enc.W2 = frozen['W2']; enc.b2 = frozen['b2']
            self.enc = enc
            self.P = frozen['P']
            log('loaded frozen index: %d articles, %d passages' % (len(docs), len(idx.passages)))
            return
        log(f'building index over {len(docs)} articles')
        self.index = Index(docs)
        log(f'passages: {len(self.index.passages)}, vocab: {len(self.index.vocab)}')
        log('training dense encoder (numpy, contrastive)')
        self.enc = train_encoder(self.index, log=log)
        self.P = self.enc.encode(self.index.X)
        log('encoder ready')

    def search(self, q, k=6):
        lex = self.index.lexical_scores(q)
        qv = self.index.vector(q)
        if np.linalg.norm(qv) == 0:
            dense = np.zeros(len(self.index.passages), dtype=np.float32)
        else:
            qe = self.enc.encode(qv.reshape(1, -1))[0]
            dense = self.P @ qe
        qt = set(toks(q))
        score = 0.6 * lex + 0.4 * dense
        if qt:
            for i in range(len(self.index.passages)):
                pass
            for di, d in enumerate(self.docs):
                tt = set(toks(d['title']))
                if tt:
                    bonus = 0.12 * len(qt & tt) / len(qt)
                    if bonus:
                        score[np.array([pi for pi, p in enumerate(self.index.passages) if p['doc'] == di], dtype=np.int64)] += bonus
        order = np.argsort(-score)[:k * 6]
        out, per_doc = [], {}
        for i in order:
            _d = self.index.passages[int(i)]['doc']
            if per_doc.get(_d, 0) >= 2:
                continue
            per_doc[_d] = per_doc.get(_d, 0) + 1
            p = self.index.passages[i]
            out.append({'score': float(score[i]), 'lex': float(lex[i]), 'dense': float(dense[i]),
                        'text': p['text'], 'doc': p['doc'], 'pos': p['pos']})
            if len(out) >= k * 2:
                break
        return out

    def coverage(self, q, passages):
        """IDF-weighted share of the question's content words that the retrieved passages actually contain."""
        qt = [t for t in toks(q) if not t.isdigit()]
        if not qt: return 0.0
        hay = set()
        for p in passages: hay |= set(toks(p['text']))
        maxidf = float(self.index.idf.max()) if len(self.index.idf) else 1.0
        medidf = float(np.median(self.index.idf)) if len(self.index.idf) else 1.0
        tot = hit = 0.0
        for t in qt:
            i = self.index.vocab.get(t)
            w = float(self.index.idf[i]) if i is not None else medidf
            tot += w
            if t in hay:
                hit += w
            elif any(len(t) >= 5 and len(h) >= 5 and (h.startswith(t[:5]) or t.startswith(h[:5])) for h in hay):
                hit += w
        return hit / tot if tot else 0.0


    def site_intent(self, q):
        """Questions about Riwaq itself are answered from the site's own data, not the model."""
        t = norm(q)

        def newest(n=3):
            ds = sorted(self.docs, key=lambda d: d.get('date', ''), reverse=True)[:n]
            return [{'title': d['title'], 'url': d['url'], 'section': d.get('section', '')} for d in ds]

        if any(k in t for k in ('افضل مقال', 'احسن مقال', 'افضل مقالات', 'احسن مقالات', 'افضل مقاله')):
            ds = newest(3)
            return {'answer': 'مفيش عندي أرقام مشاهدات، بس دي أحدث ٣ مقالات في رواق: ' + ' · '.join(d['title'] for d in ds),
                    'sources': ds, 'intent': 'best_article'}
        if any(k in t for k in ('اخر مقال', 'احدث مقال', 'اخر المقالات', 'احدث المقالات', 'الجديد عندكم', 'اخر حاجه')):
            ds = newest(3)
            return {'answer': 'أحدث ٣ مقالات في رواق: ' + ' · '.join(d['title'] for d in ds), 'sources': ds, 'intent': 'latest'}
        if any(k in t for k in ('اقسام', 'مواضيعكم', 'بتنشروا', 'بتكتبوا في', 'فيه اقسام')):
            from collections import Counter
            c = Counter(d.get('section', '') for d in self.docs if d.get('section'))
            return {'answer': 'رواق فيه ٤ أقسام: ' + ' · '.join('%s (%d مقال)' % (k, v) for k, v in c.most_common()),
                    'sources': [], 'intent': 'sections'}
        if any(k in t for k in ('مين بيكتب', 'مين الكاتب', 'الفريق', 'مين بيحرر', 'مين صاحب رواق', 'مين عمل رواق', 'مين بينشر')):
            return {'answer': 'الكتابة في رواق باسم «فريق التحرير — رُواق»، وأي قارئ يقدر يبعت مقال من صفحة «اكتب مقالًا» وبيراجَع قبل النشر.',
                    'sources': [{'title': 'فريق التحرير — رُواق', 'url': SITE + '/author/team', 'section': ''}], 'intent': 'team'}
        if any(k in t for k in ('كتب', 'مكتبه', 'مكتبة')):
            return {'answer': 'عندنا مكتبة كتب جوه رواق — كتب في الملك العام تتقرأ على الموقع نفسه من غير ما تطلع بره.',
                    'sources': [{'title': 'مكتبة رُواق', 'url': SITE + '/books', 'section': ''}], 'intent': 'books'}
        if any(k in t for k in ('عن رواق', 'ايه رواق', 'رواق ايه', 'رواق عباره عن')):
            return {'answer': 'رُواق مجلة عربية للعلوم والاقتصاد والصحة وقصص النجاح — مقالات موثّقة بمصادر، وأدوات، ومكتبة.',
                    'sources': [{'title': 'عن رُواق', 'url': SITE + '/about', 'section': ''}], 'intent': 'about'}
        return None

    def ask(self, q, k=4, refuse_score=0.30, refuse_cov=0.22):
        hit = self.site_intent(q)
        if hit:
            return {'answerable': True, 'score': 1.0, 'coverage': 1.0,
                    'context': hit['answer'], 'passages': [{'title': s['title'], 'url': s['url'], 'text': hit['answer']}
                                                           for s in hit['sources'][:1]],
                    'sources': hit['sources'], 'intent': hit['intent'],
                    'direct_answer': hit['answer']}
        hits = self.search(q, k=max(k, 8))
        top = hits[:k]
        cov = self.coverage(q, top[:3])
        best = top[0]['score'] if top else 0.0
        answerable = bool(best >= refuse_score and cov >= refuse_cov)
        # best article per doc
        seen, sources = set(), []
        for h in hits:
            d = self.docs[h['doc']]
            if d['url'] in seen: continue
            seen.add(d['url'])
            sources.append({'title': d['title'], 'url': d['url'], 'section': d.get('section', ''),
                            'snippet': h['text'][:220], 'score': round(h['score'], 3)})
            if len(sources) >= 4: break
        return {
            'answerable': answerable,
            'score': round(best, 3),
            'coverage': round(cov, 3),
            'context': '\n\n'.join(f"[{i+1}] {self.docs[h['doc']]['title']} — {h['text']}" for i, h in enumerate(top)),
            'passages': [{'title': self.docs[h['doc']]['title'], 'url': self.docs[h['doc']]['url'], 'text': h['text']} for h in top],
            'sources': sources,
        }

# ============ api ============

API_KEY = os.environ.get('RIWAQ_API_KEY', '')
ALLOWED_ORIGINS = {'https://riwaq-ar.pages.dev', 'https://riwaq-admin.pages.dev'}
VERSION = '1.2.0'
SITE = 'https://riwaq-ar.pages.dev'
NEAREST_MIN = 0.42  # similarity floor for 'nearest articles' suggestions
STATE = {'engine': None, 'built_at': None, 'articles': 0, 'passages': 0, 'boot_seconds': None}


def log(msg):
    print(f'[riwaq-api] {msg}', flush=True)


HERE = os.path.dirname(os.path.abspath(__file__))


def load_frozen():
    npz = os.path.join(HERE, 'index.npz')
    meta = os.path.join(HERE, 'index_meta.json')
    if not (os.path.exists(npz) and os.path.exists(meta)):
        return None
    z = np.load(npz)
    m = json.load(open(meta, encoding='utf-8'))
    frozen = {'X': z['X'], 'idf': z['idf'], 'W1': z['W1'], 'b1': z['b1'],
              'W2': z['W2'], 'b2': z['b2'], 'P': z['P'],
              'vocab': {k: i for i, k in enumerate(m['vocab'])},
              'passages': m['passages']}
    return m['docs'], frozen


def build():
    t0 = time.time()
    frozen = load_frozen()
    if frozen is not None:
        docs, fr = frozen
        eng = Engine(docs, log=log, frozen=fr)
    else:
        docs = load_corpus(log=log)
        eng = Engine(docs, log=log)
    STATE['engine'] = eng
    STATE['articles'] = len(docs)
    STATE['passages'] = len(eng.index.passages)
    STATE['built_at'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    STATE['boot_seconds'] = round(time.time() - t0, 1)
    log('ready in %ss: %d articles, %d passages' % (STATE['boot_seconds'], len(docs), len(eng.index.passages)))


@asynccontextmanager
async def lifespan(app):
    if not API_KEY:
        log('WARNING: RIWAQ_API_KEY is not set; every authenticated call will be rejected')
    build()
    yield


app = FastAPI(title='Riwaq Neural API', version=VERSION, docs_url=None, redoc_url=None, lifespan=lifespan)


@app.middleware('http')
async def guard(request: Request, call_next):
    path = request.scope.get('path', '')
    if path.startswith('/api/index'):
        request.scope['path'] = path[len('/api/index'):] or '/'
    origin = request.headers.get('origin')
    if origin and origin not in ALLOWED_ORIGINS:
        return JSONResponse({'error': 'origin_not_allowed'}, status_code=403)
    response = await call_next(request)
    if origin:
        response.headers['Access-Control-Allow-Origin'] = origin
        response.headers['Vary'] = 'Origin'
        response.headers['Access-Control-Allow-Headers'] = 'content-type, x-api-key'
        response.headers['Access-Control-Allow-Methods'] = 'POST, GET, OPTIONS'
        response.headers['Access-Control-Max-Age'] = '86400'
    return response


@app.options('/{path:path}')
async def preflight(path: str):
    return JSONResponse({'ok': True})


def auth(x_api_key: str = Header(default='')):
    if not API_KEY or not x_api_key or not hmac.compare_digest(x_api_key, API_KEY):
        raise HTTPException(status_code=401, detail='invalid_api_key')


@app.get('/health')
def health():
    return {'ok': STATE['engine'] is not None, 'version': VERSION,
            'articles': STATE['articles'], 'passages': STATE['passages'],
            'built_at': STATE['built_at'], 'boot_seconds': STATE['boot_seconds']}


@app.get('/stats')
def stats(x_api_key: str = Header(default='')):
    auth(x_api_key)
    return {'version': VERSION, 'articles': STATE['articles'], 'passages': STATE['passages'],
            'built_at': STATE['built_at'], 'boot_seconds': STATE['boot_seconds'],
            'encoder': 'numpy MLP(tanh,96) contrastive, vocab %d' % len(STATE['engine'].index.vocab)}


@app.post('/ask')
async def ask(request: Request, x_api_key: str = Header(default='')):
    auth(x_api_key)
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail='bad_json')
    q = (body.get('question') or body.get('q') or '').strip()
    if len(q) < 3:
        raise HTTPException(status_code=400, detail='question_required')
    q = q[:500]
    k = max(1, min(int(body.get('k') or 4), 6))
    t0 = time.time()
    res = STATE['engine'].ask(q, k=k)
    res['took_ms'] = int((time.time() - t0) * 1000)
    res['question'] = q
    if not res['answerable']:
        # Only suggest articles that are actually close; a far-off suggestion reads as broken.
        near = [s for s in res['sources'][:3] if s.get('score', 0) >= NEAREST_MIN]
        res['nearest'] = [{'title': s['title'], 'url': s['url'], 'section': s['section']} for s in near]
        ds = sorted(STATE['engine'].docs, key=lambda d: d.get('date', ''), reverse=True)[:3]
        res['suggestions'] = ['إيه حكاية «%s»؟' % d['title'].split('—')[0].strip() for d in ds]
    return res


@app.post('/refresh')
def refresh(x_api_key: str = Header(default='')):
    auth(x_api_key)
    build()
    return {'ok': True, 'articles': STATE['articles'], 'built_at': STATE['built_at']}
