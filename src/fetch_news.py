from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote_plus
from zoneinfo import ZoneInfo
import time
import feedparser
import pandas as pd
import requests

IST_TZ = ZoneInfo("Europe/Istanbul")
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

# Hisse ve makro bazli Turkce (TR) ve Ingilizce (EN) arama sorgulari
QUERIES = {
    "BIMAS": {
        "TR": ["BİM Birleşik Mağazalar hisse", "BIMAS KAP bilanço"],
        "EN": ["BIM Birlesik Magazalar Turkey retail", "Turkish retail stocks inflation"]
    },
    "THYAO": {
        "TR": ["Türk Hava Yolları hisse", "THYAO yolcu sayısı bilanço"],
        "EN": ["Turkish Airlines earnings traffic", "global aviation fuel demand airlines"]
    },
    "TUPRS": {
        "TR": ["Tüpraş hisse rafineri", "TUPRS bilanço temettü"],
        "EN": ["Tupras refinery Turkey", "Brent crude oil refining margins"]
    },
    "AKBNK": {
        "TR": ["Akbank hisse banka", "AKBNK kredi karılık"],
        "EN": ["Akbank Turkey banking", "Turkish banks interest rates CBRT"]
    },
    "ASELS": {
        "TR": ["Aselsan savunma sözleşme", "ASELS sipariş bilanço"],
        "EN": ["Aselsan defense contract Turkey", "global defense aerospace spending"]
    },
    "KCHOL": {
        "TR": ["Koç Holding hisse", "KCHOL bilanço iştirak"],
        "EN": ["Koc Holding Turkey conglomerate", "Turkey industrial exports economy"]
    },
    "MACRO": {
        "TR": ["Borsa İstanbul BIST 100", "TCMB faiz kararı enflasyon"],
        "EN": ["Borsa Istanbul Turkey economy", "Emerging markets Fed interest rates"]
    }
}

def build_rss_url(query: str, lang: str) -> str:
    encoded = quote_plus(query)
    if lang == "TR":
        return f"https://news.google.com/rss/search?q={encoded}&hl=tr&gl=TR&ceid=TR:tr"
    return f"https://news.google.com/rss/search?q={encoded}&hl=en-US&gl=US&ceid=US:en"

def map_to_effective_date(dt_ist: datetime) -> str:
    # BIST 18:00 kapanisi sonrasi gelen haber bir sonraki gune aktarilir (Look-Ahead Bias onleme)
    effective = dt_ist.date()
    if dt_ist.hour >= 18:
        effective = effective + timedelta(days=1)
    # Hafta sonu haberlerini Pazartesiye kaydir
    while effective.weekday() >= 5:
        effective = effective + timedelta(days=1)
    return effective.isoformat()

def fetch_all_news():
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    records = []

    for symbol, lang_map in QUERIES.items():
        for lang, query_list in lang_map.items():
            for q in query_list:
                url = build_rss_url(q, lang)
                try:
                    resp = requests.get(url, headers=HEADERS, timeout=15)
                    feed = feedparser.parse(resp.content)
                    for entry in feed.entries:
                        if not hasattr(entry, "published_parsed") or entry.published_parsed is None:
                            continue
                        dt_utc = datetime(*entry.published_parsed[:6], tzinfo=timezone.utc)
                        dt_ist = dt_utc.astimezone(IST_TZ)
                        title = entry.title.rsplit(" - ", 1)[0].strip()
                        source = entry.source.title if hasattr(entry, "source") else "Unknown"

                        records.append({
                            "symbol": symbol,
                            "lang": lang,
                            "published_ist": dt_ist.strftime("%Y-%m-%d %H:%M:%S"),
                            "effective_date": map_to_effective_date(dt_ist),
                            "title": title,
                            "source": source
                        })
                    time.sleep(0.4)
                except Exception as exc:
                    print(f"Uyari ({symbol}-{lang}): {exc}")

    df = pd.DataFrame(records).drop_duplicates(subset=["symbol", "lang", "title"])
    df = df.sort_values(["effective_date", "symbol"]).reset_index(drop=True)
    df.to_csv("data/raw/news_raw.csv", index=False)

    print(f"\nToplam benzersiz haber: {len(df)}")
    print("Dil dagilimi:\n", df["lang"].value_counts().to_string())
    print("\nSembol dagilimi:\n", df["symbol"].value_counts().to_string())
    print(f"\nTarih araligi: {df['effective_date'].min()} -> {df['effective_date'].max()}")

if __name__ == "__main__":
    fetch_all_news()
