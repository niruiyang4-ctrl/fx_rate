import requests
import pandas as pd

URL = "https://publicreporting.cftc.gov/resource/yw9f-hn96.json"
params = {
    "$limit": 20,
    "$where": "cftc_contract_market_code='099741' AND futonly_or_combined='FutOnly'",
}
r = requests.get(URL, params=params, timeout=60)
print("FutOnly status", r.status_code, "n", len(r.json()))
params2 = {
    "$limit": 5000,
    "$select": "futonly_or_combined,count(*)",
    "$where": "cftc_contract_market_code in ('099741','097741','096742','092741','090741','232741','112741')",
    "$group": "futonly_or_combined",
}
r2 = requests.get(URL, params=params2, timeout=60)
print(r2.status_code, r2.text[:500])
