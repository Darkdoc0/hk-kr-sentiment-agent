"""Fetch layer. The same request list runs through Apify (default) or directly.

`direct` exists so the pipeline can be tested without spending Apify credit. Both
return raw bodies, so one set of parsers handles either.
"""
from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal

import requests
from apify_client.errors import ApifyApiError
from apify_shared.consts import ActorPermissionLevel

from .config import ACTOR_CHEERIO, ACTOR_LIHKG

log = logging.getLogger(__name__)
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/143.0 Safari/537.36"}

# Runs inside apify/cheerio-scraper: hand the raw body back with its metadata.
PAGE_FUNCTION = """async function pageFunction(context) {
    const { request, body } = context;
    return { url: request.url, meta: request.userData.meta, body: body.toString() };
}"""


def _apify():
    from apify_client import ApifyClient

    token = os.getenv("APIFY_TOKEN")
    if not token:
        raise SystemExit("APIFY_TOKEN is not set. Add it to .env, or use --backend direct.")
    return ApifyClient(token)


def _start(call, wait: float = 20, tries: int = 30):
    """Apify's free plan allows 5 runs at once. Wait for a free slot instead of losing the whole run."""
    for attempt in range(tries):
        try:
            return call()
        except ApifyApiError as e:
            if "concurrent Actor runs" not in str(e) or attempt == tries - 1:
                raise
            log.warning("Apify is at its limit of simultaneous runs; trying again in %ds", wait)
            time.sleep(wait)


def run_actor(actor: str, run_input: dict, **limits) -> list[dict]:
    client = _apify()
    # Least privilege: these scrapers never need access to the rest of the account.
    run = _start(lambda: client.actor(actor).call(
        run_input=run_input, logger=None, force_permission_level=ActorPermissionLevel.LIMITED_PERMISSIONS, **limits))
    if not run or run["status"] != "SUCCEEDED":
        raise RuntimeError(f"Apify actor {actor} did not succeed: {run and run['status']}")
    items = list(client.dataset(run["defaultDatasetId"]).iterate_items())
    log.info("apify %s run %s: %d items (%s)", actor, run["id"], len(items), run.get("statusMessage"))
    return items


def fetch_pages(jobs: list[dict], backend: str, workers: int = 8, gentle: bool = False) -> list[dict]:
    """jobs: [{"url", "meta"}] -> [{"url", "meta", "body"}]. Failed pages are dropped and counted.

    `gentle` is for sites that refuse bursts: one request at a time, keeping one address.
    """
    if not jobs:
        return []
    if backend == "apify":
        items = run_actor(ACTOR_CHEERIO, {
            "startUrls": [{"url": j["url"], "uniqueKey": j["url"], "userData": {"meta": j["meta"]}} for j in jobs],
            "pageFunction": PAGE_FUNCTION,
            "proxyConfiguration": {"useApifyProxy": True},
            "proxyRotation": "UNTIL_FAILURE" if gentle else "RECOMMENDED",
            "maxCrawlingDepth": 0,
            "maxRequestRetries": 1 if gentle else 3,
            "maxConcurrency": 1 if gentle else 10,
        })
        pages = [i for i in items if i.get("body")]
    else:
        with ThreadPoolExecutor(1 if gentle else workers) as pool:
            pages = [p for p in pool.map(_get, jobs) if p]
    if len(pages) < len(jobs):
        log.warning("%d of %d pages failed", len(jobs) - len(pages), len(jobs))
    return pages


def _get(job: dict) -> dict | None:
    for wait in job.get("waits", (2, 6, 0)):
        try:
            r = requests.get(job["url"], headers=UA, timeout=8)
            r.raise_for_status()
            time.sleep(job.get("pause", 0))
            return {**job, "body": r.content.decode("utf-8", "replace")}
        except requests.RequestException as e:
            err = e
            time.sleep(wait)
    log.warning("gave up on %s: %s", job["url"], getattr(err.response, "status_code", None) or type(err).__name__)
    return None


def fetch_lihkg_actor(keywords: list[str], days: int) -> list[dict]:
    return run_actor(ACTOR_LIHKG, {
        "mode": "search", "keywords": keywords, "order": "desc_create_time",
        "dateFrom": f"{days}d", "maxItems": 100,
    }, max_total_charge_usd=Decimal("2"))  # this actor bills per thread
