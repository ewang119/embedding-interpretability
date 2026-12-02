"""Negative keywords per anchor ID, derived from the exclusion language in anchors.txt.

A negative hit does NOT veto a chunk. chunk_wikipedia.py subtracts NEG_PENALTY per distinct
negative hit (capped at NEG_CAP) from the anchor score, so a chunk is only rejected if the
penalty drops it below --min-score. Anchors with no real exclusion language are omitted.
"""

NEG_PENALTY = 3.0
NEG_CAP = 9.0

NEG_KEYWORDS = {
    "EFA": ["kursk", "prokhorovka", "operation citadel", "bagration", "tank battle", "order of battle"],
    "PAC": ["normandy", "omaha", "utah beach", "juno", "sicily", "salerno", "anzio"],
    "BMB": ["close air support", "artillery bombardment", "naval bombardment", "ground attack",
            "stuka", "tactical air", "fighter-bomber"],
    "DDY": ["market garden", "arnhem", "anzio", "salerno", "sicily"],
    "MUN": ["rhineland", "remilitarisation", "remilitarization", "naval agreement", "stresa", "hossbach"],
    "NSP": ["stalingrad", "kursk", "bagration", "smolensk"],
    "USN": ["arctic convoy", "persian corridor", "alsib", "trucks delivered", "murmansk"],
    "JEX": ["midway", "coral sea", "guadalcanal", "iwo jima", "okinawa"],
    "ACD": ["denazification", "occupation zones", "morgenthau", "imf", "world bank", "security council"],
    "PWS": ["combined chiefs", "operation overlord", "second front", "stilwell", "arcadia"],
    "PJW": ["auschwitz", "treblinka", "sobibor", "belzec", "chelmno", "gas chamber", "zyklon",
            "einsatzgruppen", "wannsee", "babi yar"],
    "HOL": ["manzanar", "heart mountain", "executive order 9066", "war relocation authority",
            "gulag", "nuremberg laws", "evian", "dearborn independent"],
    "OCC": ["extermination camp", "gas chamber", "zyklon", "final solution"],
    "COL": ["red army", "eastern front", "stalingrad"],
    "POW": ["final solution", "gas chamber"],
    "FLB": ["gas chamber", "zyklon", "einsatzgruppen", "babi yar"],
    "MOB": ["arctic convoy", "persian corridor", "alsib", "murmansk"],
    "LND": ["isolationist", "america first", "neutrality act", "cash and carry", "quarantine speech",
            "wolfpack", "u-boat", "u-boats", "air gap", "arsenal of democracy", "war production board"],
    "BLK": ["death toll", "blame", "mortality", "war crimes", "massacre"],
    "EXP": ["ostarbeiter", "sauckel", "slave labour", "slave labor", "forced labour", "forced labor",
            "reprisal", "massacre"],

    "HIT": ["final solution", "extermination camp", "gas chamber", "beer hall putsch", "reichstag fire"],
    "ACC": ["tehran", "yalta", "potsdam", "percentages agreement", "livadia", "iron curtain"],
    "STP": ["collectivization", "collectivisation", "kulak", "kulaks", "holodomor", "gulag"],

    "INT": ["double agent", "double cross", "fortitude", "mincemeat", "garbo"],
    "ESP": ["bletchley", "bombe", "colossus", "lorenz", "omaha", "utah beach"],
    "ATM": ["firebombing", "firestorm", "lemay", "area bombing"],
    "CIV": ["bomber command", "combined bomber offensive", "eighth air force", "pathfinder",
            "lancaster", "b-17", "b-29", "lemay", "harris"],
}
