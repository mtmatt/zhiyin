#!/usr/bin/env python3
"""Fetch and curate open-data word lists for Zhiyin's optional domain packs.

Builds deterministic source lists under tools/pack_sources/{acg,medical,taiwan_local}.txt
from authoritative public open data (no proprietary or third-party IME lists):

  - Taiwan FDA (TFDA) Open Data dataset #36 (all licensed drugs in Taiwan,
    OGDL-1.0: https://data.fda.gov.tw/data/opendata/export/36/json)
  - Chinese Wikipedia (zh.wikipedia.org, variant=zh-tw, CC BY-SA 4.0)

Every extracted term is filtered against the engine's base lexicon and strict
Traditional Chinese + unambiguous Zhuyin reading rules (tools/build_packs.py),
avoiding high-frequency base-lexicon duplicates and 2-character homophone
collisions with common everyday words.

Usage:
  .venv/bin/python tools/fetch_pack_sources.py [--tfda-zip PATH] [--packs acg medical taiwan_local]
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "zhiyin"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import build_packs as bp  # noqa: E402
import collision_stats as cs  # noqa: E402
from engine import packs  # noqa: E402
from engine.lexicon import Lexicon  # noqa: E402
from engine.personal import PersonalModel  # noqa: E402

UA = "Zhiyin/0.8 (https://github.com/mtmatt/zhiyin; open-data-pack-builder)"
WIKI_API = "https://zh.wikipedia.org/w/api.php"
TFDA_URL = "https://data.fda.gov.tw/data/opendata/export/36/json"
SOURCES_DIR = os.path.join(ROOT, "tools", "pack_sources")

# Skip Wikipedia administrative/meta titles and non-term pages.
META_TITLE_RE = re.compile(
    r"(列表$|一覽$|模板:|分類:|專題:|維基|年表$|歷史$|大事記$|統計$|指南$|索引$|消歧義|"
    r"文化$|獎$|獎項$|人物$|相關|事件$|爭議$|系列$|目錄$|概述$|簡介$|作品集$|專輯$|單曲$|"
    r"原聲帶$|主題曲$|片頭曲$|片尾曲$|廣播劇$|舞台劇$|音樂劇$|改編|衍生|外傳$|集數|"
    r"公所$|代表會$|議會$|選舉$|選區$|縣長$|市長$|鎮長$|鄉長$|區長$|院長$|校長$|"
    r"^美國|^中國|^日本|^英國|^世界|^國際|藥品$|藥物$|論$)"
)
MAINLAND_JARGON_RE = re.compile(r"(硬件|軟件|視頻|網絡|信息|項目|激光|光盤|內存|鼠標|博客|寬帶|數字化)")
DISAMBIG_RE = re.compile(r"\s*[（(][^）)]*[）)]\s*$")
CJK_ONLY_RE = re.compile(r"^[\u3400-\u9fff]+$")

# TFDA Chinese drug name cleaning patterns.
TFDA_QUOTE_PREFIX_RE = re.compile(r'^\s*["“”〝〞『』「」\'（(][^"“”〝〞『』「」\'）)]{1,14}["“”〝〞『』「」\'）)]\s*')
TFDA_PAREN_RE = re.compile(r"[（(][^）)]*[）)]")
TFDA_DOSAGE_TAIL_RE = re.compile(
    r"(?:[\d０-９]+(?:\.[\d０-９]+)?\s*(?:毫克|公絲|微克|公克|毫升|國際單位|單位|%|％|公撮|公升|克).*|"
    r"(?:持續性藥效|持續釋放|單劑量|雙重|人工淚|酸痛|長效型|加強型|緩釋|長效|速效|加強|複方|兒童用|小兒用|外用|內服|口服|靜脈|肌肉|皮下)?(?:"
    r"膜衣錠|糖衣錠|口溶錠|咀嚼錠|發泡錠|腸溶錠|緩釋錠|持續性錠|舌下錠|裸錠|分剝錠|錠劑|錠|"
    r"軟膠囊|硬膠囊|腸溶膠囊|持續性膠囊|微粒膠囊|膠囊劑|膠囊|"
    r"注射液|注射劑|凍晶注射劑|點滴注射液|輸注液|針劑|"
    r"眼藥水|點眼液|滴眼液|滴眼|眼用凝膠|眼藥膏|耳滴劑|鼻噴液|鼻噴劑|鼻用噴液劑|吸入劑|噴霧劑|"
    r"口服液|內服液|糖漿劑|糖漿|懸液劑|懸浮液|滴劑|合劑|酏劑|溶液劑|液劑|液|"
    r"乳膏劑|乳膏|軟膏劑|軟膏|凝膠劑|凝膠|洗劑|擦劑|貼片劑|貼片|栓劑|陰道錠|"
    r"顆粒劑|顆粒|細粒劑|細粒|散劑|散|粉劑|粉末|濃縮散|濃縮顆粒|丸劑|丸|片劑|片|膠布|藥膏|"
    r"持續釋放|單劑量|人工淚|酸痛|長效型|加強型|醫用氧氣"
    r"))$"
)
TFDA_GENERIC_NOISE = frozenset({
    "生理食鹽水", "注射用水", "葡萄糖", "維生素", "維他命", "綜合維他命", "感冒糖漿",
    "止痛藥", "胃藥", "眼藥水", "咳嗽糖漿", "感冒液", "綜合感冒", "止咳糖漿",
    "消炎止痛", "感冒膠囊", "維他命丸", "鈣片", "魚肝油", "酒精", "雙氧水", "優碘",
    "生理食鹽", "氯化鈉", "碳酸氫鈉", "硫酸鎂", "碳酸鈣", "氧化鋅", "凡士林",
    "膠囊劑", "錠劑", "注射劑", "散劑", "軟膏劑", "乳膏劑", "凝膠劑", "溶液劑",
    "糖漿劑", "顆粒劑", "貼片劑", "栓劑", "噴霧劑", "吸入劑", "滴劑", "洗劑",
})
STATION_SUFFIX_RE = re.compile(r"(?:車站|高鐵站|捷運站|輕軌站|轉運站|站)$")


def http_get_json(params: dict[str, str], retries: int = 3) -> dict:
    full = {**params, "format": "json", "variant": "zh-tw"}
    url = WIKI_API + "?" + urllib.parse.urlencode(full)
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=25) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            if attempt + 1 == retries:
                raise
            time.sleep(0.8 * (attempt + 1))
    return {}


def crawl_wiki_categories(
    roots: list[tuple[str, int]],
    max_pages_per_root: int = 3500,
    skip_subcat_re: re.Pattern | None = None,
) -> dict[str, str]:
    """Crawl Wikipedia categories up to given depth. Returns {title: root_cat}."""
    titles: dict[str, str] = {}
    seen_cats: set[str] = set()

    for root_cat, max_depth in roots:
        queue = collections.deque([(root_cat, 0)])
        added = 0
        while queue and added < max_pages_per_root:
            cat, depth = queue.popleft()
            if cat in seen_cats:
                continue
            seen_cats.add(cat)
            cmcontinue = None
            while added < max_pages_per_root:
                params = {
                    "action": "query",
                    "list": "categorymembers",
                    "cmtitle": cat,
                    "cmlimit": "500",
                    "cmtype": "page|subcat" if depth < max_depth else "page",
                }
                if cmcontinue:
                    params["cmcontinue"] = cmcontinue
                try:
                    data = http_get_json(params)
                except Exception as exc:
                    print(f"  warn: {cat}: {exc}", file=sys.stderr, flush=True)
                    break
                for item in data.get("query", {}).get("categorymembers", []):
                    ns = item.get("ns")
                    title = item.get("title", "")
                    if ns == 0:
                        if title not in titles:
                            titles[title] = root_cat
                            added += 1
                    elif ns == 14 and depth < max_depth:
                        if skip_subcat_re and skip_subcat_re.search(title):
                            continue
                        if title not in seen_cats:
                            queue.append((title, depth + 1))
                cmcontinue = data.get("continue", {}).get("cmcontinue")
                if not cmcontinue:
                    break
    return titles


DECOR_PUNCT_RE = re.compile(r"[！!？?【】『』「」★☆♥♡～~：:、，,。．·・\s]+")


def clean_wiki_title(title: str) -> str:
    t = DISAMBIG_RE.sub("", title).strip()
    t = DECOR_PUNCT_RE.sub("", t)
    return t


def prefilter_raw_titles(raw_titles: dict[str, str], max_len: int = 12) -> list[str]:
    """Cheaply drop obviously unusable titles before querying Wikimedia pageviews."""
    keep = []
    for title in raw_titles:
        if META_TITLE_RE.search(title):
            continue
        cleaned = clean_wiki_title(title)
        if not (2 <= len(cleaned) <= max_len):
            continue
        if not CJK_ONLY_RE.match(cleaned):
            continue
        keep.append(title)
    return keep


def convert_titles_zhtw(titles: list[str], fetch_views: bool = True) -> dict[str, tuple[str, int]]:
    """Convert raw titles to `zh-tw` display titles and optionally fetch 60-day pageviews."""
    results: dict[str, tuple[str, int]] = {}
    batch_size = 50
    batches = [titles[i : i + batch_size] for i in range(0, len(titles), batch_size)]

    def fetch_batch(batch: list[str]) -> list[tuple[str, str, int]]:
        params = {
            "action": "query",
            "titles": "|".join(batch),
            "converttitles": "1",
            "prop": "info|pageviews" if fetch_views else "info",
        }
        if fetch_views:
            params["pvipdays"] = "60"
        try:
            data = http_get_json(params)
        except Exception:
            return [(t, t, 0) for t in batch]
        query = data.get("query", {})
        norm_map = {n["from"]: n["to"] for n in query.get("normalized", [])}
        conv_map = {c["from"]: c["to"] for c in query.get("converted", [])}
        page_views: dict[str, int] = {}
        for page in query.get("pages", {}).values():
            t = page.get("title", "")
            pv = page.get("pageviews") or {}
            total = sum(v for v in pv.values() if isinstance(v, int))
            page_views[t] = total
        out = []
        for orig in batch:
            t1 = norm_map.get(orig, orig)
            t2 = conv_map.get(t1, t1)
            out.append((orig, t2, page_views.get(t2, 0)))
        return out

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for batch_res in pool.map(fetch_batch, batches):
            for orig, zhtw, views in batch_res:
                results[orig] = (zhtw, views)
    return results


def is_clean_term(word: str, min_len: int = 2, max_len: int = 8) -> bool:
    if not (min_len <= len(word) <= max_len):
        return False
    if not CJK_ONLY_RE.match(word):
        return False
    if MAINLAND_JARGON_RE.search(word):
        return False
    if not packs.is_pack_word(word):
        return False
    if not all(map(cs.is_cjk, word)):
        return False
    if bp.SIMPLIFIED_IN_BIG5.intersection(word):
        return False
    return True


def filter_and_annotate(
    candidates: list[tuple[str, int]],
    annotator: bp.Annotator,
    base_lexicon: Lexicon,
    *,
    max_words: int,
    max_base_occ: int = 40,
    forbid_2char_common_homophone: bool = True,
) -> list[tuple[str, int]]:
    """Filter candidate (word, score) pairs to clean, unambiguous, non-colliding entries."""
    best: dict[str, int] = {}
    for w, sc in candidates:
        if w not in best or sc > best[w]:
            best[w] = sc

    ranked = sorted(best.items(), key=lambda kv: (-kv[1], kv[0]))
    accepted: list[tuple[str, int]] = []
    for word, sc in ranked:
        if len(accepted) >= max_words:
            break
        if not is_clean_term(word):
            continue
        if base_lexicon.occ.get(word, 0) >= max_base_occ:
            continue
        try:
            readings = annotator.readings(word)
        except ValueError:
            continue
        if any(syl not in annotator.syllables for r in readings for syl in r):
            continue
        if forbid_2char_common_homophone:
            if any(annotator.homophones(word, r) for r in readings):
                continue
        accepted.append((word, sc))
    return accepted


def scale_count(score: int, high_thresh: int, mid_thresh: int, base: int = 15, mid: int = 25, high: int = 35) -> int:
    if score >= high_thresh:
        return high
    if score >= mid_thresh:
        return mid
    return base


def extract_tfda_drugs(tfda_zip: str) -> list[tuple[str, int]]:
    """Extract clean Taiwan drug names from TFDA Open Data #36 (active permits)."""
    if not os.path.isfile(tfda_zip):
        print(f"Downloading TFDA Open Data #36 -> {tfda_zip} ...", flush=True)
        req = urllib.request.Request(TFDA_URL, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=45) as resp:
            raw = resp.read()
        with open(tfda_zip, "wb") as f:
            f.write(raw)

    with zipfile.ZipFile(tfda_zip) as zf:
        data = json.loads(zf.read(zf.namelist()[0]).decode("utf-8-sig"))

    counts: collections.Counter[str] = collections.Counter()
    active_presc: set[str] = set()
    for row in data:
        if row.get("註銷狀態"):
            continue
        raw_name = (row.get("中文品名") or "").strip()
        if not raw_name:
            continue
        drug_class = row.get("藥品類別") or ""
        if "製劑原料" in drug_class or "原料藥" in drug_class:
            continue
        name = TFDA_PAREN_RE.sub("", raw_name)
        name = TFDA_QUOTE_PREFIX_RE.sub("", name).strip()
        name = re.sub(r'^[\s"“”〝〞\'‧·\-－—／/]+', "", name)
        prev = None
        while prev != name:
            prev = name
            name = TFDA_DOSAGE_TAIL_RE.sub("", name).strip()
        name = re.sub(r"[牌]$", "", name).strip()
        if not name or name in TFDA_GENERIC_NOISE:
            continue
        if not is_clean_term(name, min_len=2, max_len=6):
            continue
        weight = 3 if "處方" in drug_class else (2 if "指示" in drug_class else 1)
        counts[name] += weight
        if "處方" in drug_class:
            active_presc.add(name)

    out = []
    for name, c in counts.items():
        if len(name) == 2 and c < 4:
            continue
        score = c * 100 + (50 if name in active_presc else 0)
        out.append((name, score))
    return out


def build_taiwan_local(annotator: bp.Annotator, base_lexicon: Lexicon) -> tuple[dict, list[tuple[str, int]]]:
    print("Fetching taiwan_local from Chinese Wikipedia (zh-tw)...", flush=True)
    # Surgical subcategories so zero politicians/biographies ever enter.
    roots = [
        ("Category:臺灣捷運各路線車站", 2),
        ("Category:台灣高速鐵路車站", 1),
        ("Category:台灣鐵路車站", 1),
        ("Category:臺灣市轄區", 1),
        ("Category:台灣縣轄市", 1),
        ("Category:臺灣的鄉 (行政區劃)", 1),
        ("Category:臺灣的鎮 (行政區劃)", 1),
        ("Category:台灣各地醫院", 1),
        ("Category:臺灣公立醫院", 1),
        ("Category:臺灣宗教醫院", 1),
        ("Category:中華民國大專院校附設醫療院所", 1),
        ("Category:台灣公立大專院校", 1),
        ("Category:台灣私立大專院校", 1),
        ("Category:台灣夜市", 1),
        ("Category:台灣百貨公司", 1),
        ("Category:台灣購物中心", 1),
        ("Category:台灣商圈", 1),
        ("Category:台灣老街", 1),
        ("Category:台灣國家公園", 1),
        ("Category:台灣博物館", 1),
        ("Category:台灣百岳", 1),
    ]
    skip_sub = re.compile(
        r"(列表|模板|人物|校友|教授|校長|院長|市長|鎮長|鄉長|區長|代表|議會|選舉|政治|"
        r"公所|事件|歷史|文化|已廢止|規劃中|未建成|事故|電影|電視劇|建築物|組織|館長|小吃)"
    )
    raw_titles = crawl_wiki_categories(roots, max_pages_per_root=1200, skip_subcat_re=skip_sub)
    shortlist = prefilter_raw_titles(raw_titles, max_len=12)
    print(f"  crawled {len(raw_titles)} -> {len(shortlist)} prefiltered; converting zh-tw...", flush=True)
    # All surgical Taiwan transit/district/hospital/school/landmark categories are high-value;
    # fast zh-tw conversion without slow pageviews API.
    conv_map = convert_titles_zhtw(shortlist, fetch_views=False)

    transit_roots = {
        "Category:臺灣捷運各路線車站",
        "Category:台灣高速鐵路車站",
        "Category:台灣鐵路車站",
    }
    priority_roots = transit_roots | {
        "Category:臺灣市轄區",
        "Category:台灣縣轄市",
        "Category:臺灣的鄉 (行政區劃)",
        "Category:臺灣的鎮 (行政區劃)",
        "Category:台灣夜市",
        "Category:台灣百貨公司",
        "Category:台灣購物中心",
    }
    cands: list[tuple[str, int]] = []
    for orig in shortlist:
        root_cat = raw_titles[orig]
        zhtw, _ = conv_map.get(orig, (orig, 0))
        if META_TITLE_RE.search(zhtw):
            continue
        cleaned = clean_wiki_title(zhtw)
        if not cleaned:
            continue
        score = 2000 if root_cat in priority_roots else 1000
        if root_cat in transit_roots:
            stem = STATION_SUFFIX_RE.sub("", cleaned)
            if is_clean_term(stem, 2, 7):
                cands.append((stem, score + 1000))
            if is_clean_term(stem + "站", 3, 7) and len(stem) <= 4:
                cands.append((stem + "站", score))
        else:
            variants = [cleaned]
            for prefix in ("國立", "私立", "市立", "縣立", "台灣", "臺灣"):
                if cleaned.startswith(prefix) and len(cleaned) - len(prefix) >= 3:
                    short = cleaned[len(prefix) :]
                    if short.endswith(("大學", "學院", "醫院", "博物館", "夜市", "老街", "公園", "車站", "百貨")):
                        variants.append(short)
            for v in variants:
                if is_clean_term(v, 2, 8):
                    cands.append((v, score))

    kept = filter_and_annotate(
        cands,
        annotator,
        base_lexicon,
        max_words=3000,
        max_base_occ=40,
        forbid_2char_common_homophone=True,
    )
    entries = [(w, scale_count(sc, 2500, 1500, base=18, mid=25, high=32)) for w, sc in kept]
    header = {
        "name": "台灣在地／交通／地標",
        "description": "台灣捷運、輕軌、高鐵、台鐵全線站名與各地行政區、醫院、校園、夜市、商圈及地標。",
        "version": "2.0",
        "count": "20",
        "source_note": "公開資料來源：中文維基百科（zh-tw 台灣繁體，CC BY-SA 4.0）台灣軌道車站、行政區、醫院、大專院校、夜市、百貨商圈、老街與百岳分類。",
    }
    return header, entries


def build_medical(annotator: bp.Annotator, base_lexicon: Lexicon, tfda_zip: str) -> tuple[dict, list[tuple[str, int]]]:
    print("Fetching medical from TFDA Open Data #36 + Chinese Wikipedia (zh-tw)...", flush=True)
    tfda_cands = extract_tfda_drugs(tfda_zip)
    print(f"  TFDA active clean drug candidates: {len(tfda_cands)}", flush=True)

    roots = [
        ("Category:疾病", 1),
        ("Category:傳染病", 1),
        ("Category:罕見疾病", 1),
        ("Category:神經系統疾病", 1),
        ("Category:心血管疾病", 1),
        ("Category:消化系統疾病", 1),
        ("Category:呼吸系統疾病", 1),
        ("Category:內分泌疾病", 1),
        ("Category:皮膚病", 1),
        ("Category:癌症", 1),
        ("Category:症狀", 1),
        ("Category:藥理學", 1),
        ("Category:抗生素", 1),
        ("Category:疫苗", 1),
        ("Category:外科學", 1),
        ("Category:內科學", 1),
    ]
    skip_sub = re.compile(
        r"(患者|人物|家$|醫師|醫院|公司|歷史|作品|電影|電視劇|小說|事件|文化|獎|組織|期刊|列表|模板|虛構|爆發|動物|題材)"
    )
    raw_titles = crawl_wiki_categories(roots, max_pages_per_root=1200, skip_subcat_re=skip_sub)
    shortlist = prefilter_raw_titles(raw_titles, max_len=10)
    print(f"  crawled {len(raw_titles)} -> {len(shortlist)} prefiltered medical wiki titles; converting zh-tw...", flush=True)
    conv_map = convert_titles_zhtw(shortlist, fetch_views=False)

    wiki_cands: list[tuple[str, int]] = []
    for orig in shortlist:
        zhtw, _ = conv_map.get(orig, (orig, 0))
        if META_TITLE_RE.search(zhtw):
            continue
        cleaned = clean_wiki_title(zhtw)
        if cleaned in TFDA_GENERIC_NOISE:
            continue
        if is_clean_term(cleaned, 2, 8):
            wiki_cands.append((cleaned, 500))

    tfda_kept = filter_and_annotate(
        tfda_cands, annotator, base_lexicon, max_words=2200, max_base_occ=40, forbid_2char_common_homophone=True
    )
    wiki_kept = filter_and_annotate(
        wiki_cands, annotator, base_lexicon, max_words=1500, max_base_occ=40, forbid_2char_common_homophone=True
    )
    merged: dict[str, int] = {}
    for w, _ in wiki_kept:
        merged[w] = 22
    for w, sc in tfda_kept:
        c = scale_count(sc, 1000, 350, base=15, mid=22, high=30)
        merged[w] = max(merged.get(w, 0), c)

    entries = sorted(merged.items(), key=lambda kv: (-kv[1], kv[0]))
    header = {
        "name": "醫藥／臨床",
        "description": "台灣食藥署核准藥品名稱與常見疾病、症狀、疫苗、檢查及臨床用詞。",
        "version": "2.0",
        "count": "15",
        "source_note": "公開資料來源：衛生福利部食品藥物管理署全部藥品許可證資料集（政府資料開放授權條款 OGDL-1.0）及中文維基百科（zh-tw 台灣繁體，CC BY-SA 4.0）醫學分類。",
    }
    return header, entries


def build_acg(annotator: bp.Annotator, base_lexicon: Lexicon) -> tuple[dict, list[tuple[str, int]]]:
    print("Fetching acg from Chinese Wikipedia (zh-tw)...", flush=True)
    roots = [
        ("Category:2020年代日本電視動畫", 1),
        ("Category:2010年代日本電視動畫", 1),
        ("Category:2000年代日本電視動畫", 0),
        ("Category:日本動畫電影", 1),
        ("Category:日本漫畫作品", 0),
        ("Category:日本輕小說", 0),
        ("Category:電子遊戲系列", 0),
        ("Category:角色扮演遊戲", 0),
        ("Category:動作角色扮演遊戲", 0),
        ("Category:動作冒險遊戲", 0),
        ("Category:手機遊戲", 0),
        ("Category:任天堂", 1),
        ("Category:Hololive虛擬YouTuber", 0),
        ("Category:Hololive DEV IS虛擬YouTuber", 0),
        ("Category:Holostars虛擬YouTuber", 0),
        ("Category:日本虛擬YouTuber", 0),
        ("Category:台灣虛擬YouTuber", 0),
        ("Category:彩虹社", 0),
        ("Category:漫畫角色", 0),
        ("Category:動畫角色", 0),
        ("Category:電子遊戲角色", 0),
        ("Category:日本女性配音員", 0),
        ("Category:日本男性配音員", 0),
    ]
    skip_sub = re.compile(
        r"(公司|出版社|雜誌|獎|節目|廣播|歌曲|音樂|單曲|專輯|模板|列表|小作品|爭議|事件|"
        r"作家|漫畫家|導演|製作人|歷史|年表|平台|主機|題材|家族)"
    )
    raw_titles = crawl_wiki_categories(roots, max_pages_per_root=1800, skip_subcat_re=skip_sub)
    shortlist = prefilter_raw_titles(raw_titles, max_len=10)
    print(f"  crawled {len(raw_titles)} -> {len(shortlist)} prefiltered acg titles; converting zh-tw...", flush=True)
    conv_map = convert_titles_zhtw(shortlist, fetch_views=False)

    # Tier priority so modern anime, VTubers, major games & characters rank cleanly.
    tier_score = {
        "Category:Hololive虛擬YouTuber": 3000,
        "Category:Hololive DEV IS虛擬YouTuber": 3000,
        "Category:Holostars虛擬YouTuber": 2500,
        "Category:台灣虛擬YouTuber": 2800,
        "Category:日本虛擬YouTuber": 2200,
        "Category:彩虹社": 2500,
        "Category:2020年代日本電視動畫": 2600,
        "Category:2010年代日本電視動畫": 2200,
        "Category:日本動畫電影": 2000,
        "Category:電子遊戲系列": 2400,
        "Category:角色扮演遊戲": 2000,
        "Category:動作冒險遊戲": 2000,
        "Category:漫畫角色": 2200,
        "Category:動畫角色": 2200,
        "Category:電子遊戲角色": 2200,
        "Category:日本輕小說": 1800,
        "Category:日本漫畫作品": 1600,
        "Category:2000年代日本電視動畫": 1500,
        "Category:日本女性配音員": 1400,
        "Category:日本男性配音員": 1400,
    }
    cands: list[tuple[str, int]] = []
    for orig in shortlist:
        root_cat = raw_titles[orig]
        zhtw, _ = conv_map.get(orig, (orig, 0))
        if META_TITLE_RE.search(zhtw):
            continue
        cleaned = clean_wiki_title(zhtw)
        if is_clean_term(cleaned, 2, 8):
            cands.append((cleaned, tier_score.get(root_cat, 1200)))

    kept = filter_and_annotate(
        cands,
        annotator,
        base_lexicon,
        max_words=3000,
        max_base_occ=40,
        forbid_2char_common_homophone=True,
    )
    entries = [(w, scale_count(sc, 2500, 1800, base=18, mid=25, high=32)) for w, sc in kept]
    header = {
        "name": "動漫／遊戲／VTuber",
        "description": "動漫作品、輕小說、角色、電子遊戲、虛擬主播與配音員的台灣常見譯名。",
        "version": "2.0",
        "count": "20",
        "source_note": "公開資料來源：中文維基百科（zh-tw 台灣繁體，CC BY-SA 4.0）日本動畫、漫畫、輕小說、電子遊戲、虛擬YouTuber、動漫角色與配音員分類。",
    }
    return header, entries


def write_source_list(pack_id: str, header: dict, entries: list[tuple[str, int]]) -> str:
    path = os.path.join(SOURCES_DIR, f"{pack_id}.txt")
    lines = [
        f"# {header['source_note']}",
        "# 由 tools/fetch_pack_sources.py 自公開資料自動萃取，格式見 tools/build_packs.py。",
        f"name: {header['name']}",
        f"description: {header['description']}",
        f"version: {header['version']}",
        f"count: {header['count']}",
        "",
    ]
    default_count = int(header["count"])
    for word, count in entries:
        lines.append(f"{word} {count}" if count != default_count else word)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tfda-zip", default="/tmp/tfda_36.json.zip", help="cached TFDA #36 zip path")
    ap.add_argument(
        "--packs", nargs="+", choices=["acg", "medical", "taiwan_local"], default=["taiwan_local", "medical", "acg"]
    )
    args = ap.parse_args()

    base_lexicon = Lexicon(PersonalModel(os.devnull + ".none"))
    annotator = bp.Annotator(base_lexicon)

    for pack_id in args.packs:
        t0 = time.monotonic()
        if pack_id == "taiwan_local":
            header, entries = build_taiwan_local(annotator, base_lexicon)
        elif pack_id == "medical":
            header, entries = build_medical(annotator, base_lexicon, args.tfda_zip)
        else:
            header, entries = build_acg(annotator, base_lexicon)
        path = write_source_list(pack_id, header, entries)
        dt = time.monotonic() - t0
        sample = "、".join(w for w, _ in entries[:15])
        print(f"Wrote {path}: {len(entries)} words in {dt:.1f}s | top: {sample}", flush=True)


if __name__ == "__main__":
    main()
