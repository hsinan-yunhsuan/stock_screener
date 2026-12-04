#!/usr/bin/env python3
"""
台股均線條件篩選 + LINE Messaging API 推播

條件（皆為「連續」，均線週期預設 MA20，可在下方 MA_N 調整）：
  A. 週線：收盤低於週均線，且乖離 <= -3%，連續 18 週
  B. 日線：收盤低於日均線，且乖離 <= -5%，連續 18 日
  C. 週線：收盤在週均線上方，連續 30 週
  D. 日線：收盤在日均線上方，連續 30 日

環境變數：
  LINE_CHANNEL_ACCESS_TOKEN  Messaging API 的 long-lived channel access token
  LINE_USER_ID               收訊者 userId（U 開頭）
  TEST_LIMIT                 (選填) 只掃前 N 檔，測試用；0 或空白代表全部
"""
import os
import time
import requests
import pandas as pd
import yfinance as yf

# ---------------- 參數 ----------------
MA_N = 20                 # 均線週期（日線 20 日、週線 20 週）
WEEK_BELOW_PCT = -0.03    # 條件 A 乖離門檻
WEEK_BELOW_N = 18
DAY_BELOW_PCT = -0.05     # 條件 B 乖離門檻
DAY_BELOW_N = 18
WEEK_ABOVE_N = 30         # 條件 C
DAY_ABOVE_N = 30          # 條件 D
CHUNK = 80                # 每批下載檔數
MAX_PER_GROUP = 15        # 每個條件最多列出幾檔
RETRIES = 3               # 下載失敗重試次數

# 依參數自動推算所需資料量
BUFFER_WEEKS = 4
NEED_WEEKS = max(WEEK_BELOW_N, WEEK_ABOVE_N) + MA_N - 1 + BUFFER_WEEKS
NEED_DAYS = max(DAY_BELOW_N, DAY_ABOVE_N) + MA_N - 1
START_DATE = (pd.Timestamp.now() - pd.Timedelta(weeks=NEED_WEEKS)).strftime("%Y-%m-%d")

LINE_TOKEN = os.environ.get("LINE_CHANNEL_ACCESS_TOKEN", "")
LINE_USER_ID = os.environ.get("LINE_USER_ID", "")
TEST_LIMIT = int(os.environ.get("TEST_LIMIT") or 0)


# ---------------- 股票清單 ----------------
def get_universe() -> dict:
    """回傳 {yahoo代號: (股票代號, 名稱)}，含上市(.TW)與上櫃(.TWO)的 4 碼普通股。"""
    uni = {}
    try:
        r = requests.get(
            "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL", timeout=30
        ).json()
        for x in r:
            code = str(x.get("Code", "")).strip()
            if len(code) == 4 and code.isdigit():
                uni[f"{code}.TW"] = (code, x.get("Name", ""))
    except Exception as e:
        print("上市清單取得失敗:", e)
    try:
        r = requests.get(
            "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes",
            timeout=30,
        ).json()
        for x in r:
            code = str(x.get("SecuritiesCompanyCode", "")).strip()
            if len(code) == 4 and code.isdigit():
                uni[f"{code}.TWO"] = (code, x.get("CompanyName", ""))
    except Exception as e:
        print("上櫃清單取得失敗:", e)
    return uni


# ---------------- 指標計算 ----------------
def deviation(close: pd.Series) -> pd.Series:
    ma = close.rolling(MA_N).mean()
    return close / ma - 1


def last_n_all(mask: pd.Series, n: int) -> bool:
    mask = mask.dropna()
    return len(mask) >= n and bool(mask.tail(n).all())


def analyze(close: pd.Series) -> list:
    """回傳符合的條件清單 [(代碼, 說明), ...]"""
    hits = []
    close = close.dropna()
    if len(close) < NEED_DAYS:
        return hits

    d_dev = deviation(close)
    weekly = close.resample("W-FRI").last().dropna()
    w_dev = deviation(weekly)

    if last_n_all(w_dev <= WEEK_BELOW_PCT, WEEK_BELOW_N):
        hits.append(("A", f"週線連{WEEK_BELOW_N}週低於週MA{MA_N}逾3%（乖離{w_dev.iloc[-1]:.1%}）"))
    if last_n_all(d_dev <= DAY_BELOW_PCT, DAY_BELOW_N):
        hits.append(("B", f"日線連{DAY_BELOW_N}日低於日MA{MA_N}逾5%（乖離{d_dev.iloc[-1]:.1%}）"))
    if last_n_all(w_dev > 0, WEEK_ABOVE_N):
        hits.append(("C", f"週線連{WEEK_ABOVE_N}週站上週MA{MA_N}（乖離{w_dev.iloc[-1]:.1%}）"))
    if last_n_all(d_dev > 0, DAY_ABOVE_N):
        hits.append(("D", f"日線連{DAY_ABOVE_N}日站上日MA{MA_N}（乖離{d_dev.iloc[-1]:.1%}）"))
    return hits


# ---------------- 下載（含重試） ----------------
def download_batch(batch: list):
    for attempt in range(1, RETRIES + 1):
        try:
            df = yf.download(
                batch, start=START_DATE, interval="1d", group_by="ticker",
                auto_adjust=False, threads=True, progress=False,
            )
            if df is not None and not df.empty:
                return df
            print(f"  第 {attempt} 次回傳空資料")
        except Exception as e:
            print(f"  第 {attempt} 次下載失敗: {e}")
        time.sleep(5 * attempt)
    return None


# ---------------- 主流程 ----------------
def screen() -> dict:
    uni = get_universe()
    tickers = list(uni.keys())
    if TEST_LIMIT > 0:
        tickers = tickers[:TEST_LIMIT]
        print(f"[測試模式] 只掃前 {TEST_LIMIT} 檔")
    print(f"股票池共 {len(tickers)} 檔，資料起始日 {START_DATE}")

    results = {"A": [], "B": [], "C": [], "D": []}
    failed = 0

    for i in range(0, len(tickers), CHUNK):
        batch = tickers[i : i + CHUNK]
        print(f"下載第 {i // CHUNK + 1} 批 ({len(batch)} 檔)")
        df = download_batch(batch)
        if df is None:
            failed += len(batch)
            continue
        for t in batch:
            try:
                close = df[t]["Close"]
            except Exception:
                continue
            hits = analyze(close)
            if not hits:
                continue
            price = float(close.dropna().iloc[-1])
            code, name = uni[t]
            for key, desc in hits:
                results[key].append((code, name, price, desc))
        time.sleep(1)

    results["_failed"] = failed
    return results


TITLES = {
    "A": "【A】週線弱勢：低於週均線3%以上，已達18週",
    "B": "【B】日線弱勢：低於日均線5%以上，已達18日",
    "C": "【C】週線強勢：連續30週在週均線上",
    "D": "【D】日線強勢：連續30日在日均線上",
}


def build_message(results: dict) -> str:
    today = pd.Timestamp.now(tz="Asia/Taipei").strftime("%Y-%m-%d")
    lines = [f"📊 台股均線篩選 {today}"]
    total = 0
    for k in "ABCD":
        items = results[k]
        total += len(items)
        lines.append(f"\n{TITLES[k]}（共{len(items)}檔）")
        for code, name, price, desc in items[:MAX_PER_GROUP]:
            lines.append(f"• {code} {name} ${price:.2f}\n  {desc}")
        if len(items) > MAX_PER_GROUP:
            lines.append(f"  …其餘 {len(items) - MAX_PER_GROUP} 檔省略")
    if total == 0:
        lines.append("\n今日無符合條件的股票。")
    if results.get("_failed"):
        lines.append(f"\n⚠️ 有 {results['_failed']} 檔下載失敗，結果可能不完整。")
    lines.append("\n※僅為技術面篩選，非投資建議。")
    return "\n".join(lines)


def push_line(text: str):
    if not LINE_TOKEN or not LINE_USER_ID:
        print("未設定 LINE 環境變數，以下為訊息內容：\n")
        print(text)
        return
    chunks = [text[i : i + 4800] for i in range(0, len(text), 4800)][:5]
    r = requests.post(
        "https://api.line.me/v2/bot/message/push",
        headers={
            "Authorization": f"Bearer {LINE_TOKEN}",
            "Content-Type": "application/json",
        },
        json={"to": LINE_USER_ID, "messages": [{"type": "text", "text": c} for c in chunks]},
        timeout=30,
    )
    print("LINE 回應:", r.status_code, r.text)
    r.raise_for_status()


if __name__ == "__main__":
    push_line(build_message(screen()))
