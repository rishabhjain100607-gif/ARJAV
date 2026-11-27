"""
Stock universes (NSE symbols, Yahoo Finance uses the ".NS" suffix).

These are best-effort snapshots of CURRENT index constituents. Using today's
members for historical tests creates survivorship bias (companies that fell out
of the index are missing), so historical results may look better than reality.
StrategyAudit reports this on the dashboard. Tickers that fail to download, or
that listed too recently to have 80% coverage, are skipped and logged.
"""

NIFTY50 = [
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK", "BAJAJ-AUTO",
    "BAJFINANCE", "BAJAJFINSV", "BEL", "BHARTIARTL", "CIPLA", "COALINDIA", "DRREDDY",
    "EICHERMOT", "ETERNAL", "GRASIM", "HCLTECH", "HDFCBANK", "HDFCLIFE", "HINDALCO",
    "HINDUNILVR", "ICICIBANK", "INDIGO", "INFY", "ITC", "JIOFIN", "JSWSTEEL",
    "KOTAKBANK", "LT", "M&M", "MARUTI", "MAXHEALTH", "NESTLEIND", "NTPC", "ONGC",
    "POWERGRID", "RELIANCE", "SBILIFE", "SBIN", "SHRIRAMFIN", "SUNPHARMA",
    "TATACONSUM", "TMPV", "TATASTEEL", "TCS", "TECHM", "TITAN", "TRENT",
    "ULTRACEMCO", "WIPRO",
]

NIFTY_NEXT50 = [
    "ABB", "ADANIENSOL", "ADANIGREEN", "ADANIPOWER", "AMBUJACEM", "BAJAJHLDNG",
    "BANKBARODA", "BOSCHLTD", "BPCL", "BRITANNIA", "CANBK", "CHOLAFIN", "DABUR",
    "DIVISLAB", "DLF", "DMART", "GAIL", "GODREJCP", "HAVELLS", "HAL", "HINDZINC",
    "ICICIGI", "ICICIPRULI", "INDHOTEL", "IOC", "IRFC", "JINDALSTEL", "JSWENERGY",
    "LICI", "LODHA", "LTIM", "MOTHERSON", "NAUKRI", "PIDILITIND", "PFC", "PNB",
    "RECLTD", "SHREECEM", "SIEMENS", "SOLARINDS", "TATAPOWER", "TORNTPHARM",
    "TVSMOTOR", "UNITDSPR", "VBL", "VEDL", "ZYDUSLIFE", "HYUNDAI", "SWIGGY",
    "CGPOWER",
]

NIFTY_MIDCAP_EXTRA = [
    "AUBANK", "ABCAPITAL", "ALKEM", "APLAPOLLO", "ASHOKLEY", "ASTRAL", "AUROPHARMA",
    "BALKRISIND", "BANDHANBNK", "BANKINDIA", "BHARATFORG", "BHEL", "BHARTIHEXA",
    "BIOCON", "COFORGE", "COLPAL", "CONCOR", "CUMMINSIND", "DIXON", "ESCORTS",
    "EXIDEIND", "FEDERALBNK", "GLENMARK", "GMRAIRPORT", "GODREJPROP", "HDFCAMC",
    "HINDPETRO", "IDEA", "IDFCFIRSTB", "INDIANB", "INDUSTOWER", "INDUSINDBK",
    "IRCTC", "IREDA", "JUBLFOOD", "KALYANKJIL", "KPITTECH", "LICHSGFIN", "LUPIN",
    "M&MFIN", "MANKIND", "MARICO", "MFSL", "MPHASIS", "MRF", "MUTHOOTFIN", "NHPC",
    "NMDC", "NYKAA", "OBEROIRLTY", "OFSS", "OIL", "PAGEIND", "PATANJALI", "PAYTM",
    "PERSISTENT", "PETRONET", "PHOENIXLTD", "POLICYBZR", "POLYCAB", "PRESTIGE",
    "SAIL", "SBICARD", "SONACOMS", "SRF", "SUNDARMFIN", "SUPREMEIND", "SUZLON",
    "TATACOMM", "TATAELXSI", "TATATECH", "TIINDIA", "TORNTPOWER", "UPL", "UNIONBANK",
    "VOLTAS", "YESBANK", "PIIND", "LTF", "MAZDOCK", "COCHINSHIP", "BDL", "IGL",
    "ACC", "APOLLOTYRE", "DALBHARAT", "JKCEMENT", "POONAWALLA", "HUDCO", "RVNL",
    "NATIONALUM", "KEI", "LAURUSLABS", "BSE", "MCX", "PREMIERENE", "WAAREEENER",
    "ABFRL", "CROMPTON", "DEEPAKNTR",
]

UNIVERSES = {
    "nifty50": NIFTY50,
    "nifty100": NIFTY50 + NIFTY_NEXT50,
    "nifty200": NIFTY50 + NIFTY_NEXT50 + NIFTY_MIDCAP_EXTRA,
}


def get_universe(name: str) -> list:
    """Return the list of NSE symbols for a universe name (case-insensitive)."""
    key = name.lower().replace(" ", "").replace("_", "")
    if key not in UNIVERSES:
        raise ValueError(
            f"Unknown universe '{name}'. Choose one of: {', '.join(UNIVERSES)}"
        )
    seen, out = set(), []
    for s in UNIVERSES[key]:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def yahoo_symbol(symbol: str) -> str:
    return symbol if symbol.startswith("^") else f"{symbol}.NS"
