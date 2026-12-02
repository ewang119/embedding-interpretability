"""Short IDs, scoring keywords, and draft descriptions for the WWII anchors.

anchors.txt supplies the category, name and official description. This file adds:
  - a short stable ID (used in chunk IDs)
  - keywords used to score chunks (lowercase; matched as whole words/phrases)
  - DRAFT_DESCRIPTIONS for anchors that have only a title in anchors.txt.
    Replace these with your own definitions when you have them.

Keys must match the anchor name in anchors.txt exactly (after stripping a
trailing " (K)" marker and any leading "→ ").
"""

ANCHOR_META = {
    "Eastern Front attrition and logistics": ("EFA", [
        "eastern front", "barbarossa", "rasputitsa", "mud", "winter", "frostbite", "supply line",
        "railway gauge", "casualties", "attrition", "horse", "fuel", "replacement", "urals",
        "red army", "wehrmacht", "logistics", "distance"]),
    "Siege and encirclement warfare": ("SIE", [
        "siege", "besieged", "encircle", "encirclement", "pocket", "cauldron", "surrender",
        "surrendered", "prisoners", "leningrad", "stalingrad", "kyiv", "kiev", "vyazma", "singapore",
        "tobruk", "bataan", "dunkirk", "falaise", "budapest", "sevastopol", "ruhr"]),
    "Pacific island and amphibious campaigns": ("PAC", [
        "guadalcanal", "tarawa", "iwo jima", "okinawa", "saipan", "peleliu", "kwajalein", "island-hopping",
        "island hopping", "amphibious", "marines", "landing", "atoll", "solomon", "marshall islands",
        "wake island", "leyte", "luzon", "kamikaze", "coral sea", "midway"]),
    "Battle of the Atlantic and convoy warfare": ("ATL", [
        "battle of the atlantic", "u-boat", "u-boats", "convoy", "convoys", "wolfpack", "doenitz", "dönitz",
        "merchant", "escort", "corvette", "destroyer", "air gap", "enigma", "tonnage", "pq 17",
        "hx", "sc 122", "drumbeat", "liberator"]),
    "Strategic bombing as an operational campaign": ("BMB", [
        "strategic bombing", "blitz", "bomber command", "eighth air force", "firebombing", "firestorm",
        "area bombing", "combined bomber offensive", "dresden", "hamburg", "coventry", "b-29", "b-17",
        "lancaster", "harris", "lemay", "pathfinder", "incendiary", "luftwaffe", "tokyo"]),
    "D-Day and the Normandy landings": ("DDY", [
        "normandy", "d-day", "overlord", "neptune", "omaha", "utah beach", "gold beach", "juno", "sword beach",
        "fortitude", "pas-de-calais", "calais", "mulberry", "airborne", "atlantic wall", "second front",
        "caen", "cherbourg", "eisenhower", "montgomery"]),
    # ---- Politics & Diplomacy ----
    "Appeasement of Germany in the 1930s": ("APP", [
        "appeasement", "chamberlain", "rhineland", "remilitarisation", "remilitarization", "anschluss",
        "versailles", "rearmament", "conscription", "naval agreement", "lebensraum", "hossbach",
        "stresa", "locarno", "baldwin", "halifax", "sudetenland"]),
    "Munich Agreement and Czechoslovakia": ("MUN", [
        "munich", "sudeten", "sudetenland", "czechoslovakia", "benes", "beneš", "henlein", "daladier",
        "chamberlain", "mussolini", "peace for our time", "peace in our time", "godesberg",
        "berchtesgaden", "hacha", "prague"]),
    "Nazi-Soviet Pact (Molotov-Ribbentrop Pact) and its fallout": ("NSP", [
        "molotov", "ribbentrop", "non-aggression", "nazi-soviet", "secret protocol", "baltic",
        "winter war", "finland", "eastern poland", "bessarabia", "barbarossa", "spheres of influence",
        "partition of poland"]),
    "US shift from neutrality to intervention": ("USN", [
        "neutrality act", "neutrality acts", "lend-lease", "isolationist", "isolationism", "america first",
        "cash and carry", "cash-and-carry", "destroyers for bases", "destroyers-for-bases", "quarantine speech",
        "atlantic charter", "greer", "pearl harbor", "declaration of war", "roosevelt", "congress", "neutrality"]),
    "Japanese expansionism and the road to the Pacific war": ("JEX", [
        "manchuria", "mukden", "manchukuo", "marco polo bridge", "kwantung", "indochina", "khalkhin gol",
        "greater east asia", "co-prosperity", "tripartite pact", "oil embargo", "lytton", "malaya",
        "dutch east indies", "burma", "philippines", "nanjing", "konoe", "imperial japanese"]),
    "Allied coalition diplomacy (Tehran, Yalta)": ("ACD", [
        "tehran", "yalta", "casablanca", "cairo conference", "arcadia", "grand alliance", "big three",
        "stilwell", "chiang kai-shek", "de gaulle", "free french", "combined chiefs", "unconditional surrender",
        "declaration by united nations", "percentages agreement", "second front", "livadia"]),
    "Postwar settlement planning": ("PWS", [
        "potsdam", "yalta", "bretton woods", "dumbarton oaks", "san francisco conference", "united nations",
        "security council", "occupation zones", "denazification", "demilitarisation", "demilitarization",
        "reparations", "curzon line", "morgenthau", "european advisory commission", "control council",
        "potsdam declaration", "imf", "world bank"]),
    # ---- Human Rights ----
    "Persecution of Jews before the war": ("PJW", [
        "nuremberg laws", "kristallnacht", "boycott", "antisemitism", "anti-semitism", "antisemitic",
        "aryanisation", "aryanization", "evian", "dolchstoss", "stab-in-the-back", "pogrom", "eichmann",
        "heydrich", "anschluss", "dearborn independent", "ku klux klan", "refugee", "emigration"]),
    "The Holocaust and extermination camps": ("HOL", [
        "holocaust", "final solution", "extermination camp", "auschwitz", "treblinka", "sobibor", "belzec",
        "chelmno", "majdanek", "dachau", "buchenwald", "gas chamber", "zyklon", "einsatzgruppen", "wannsee",
        "ghetto", "deportation", "mengele", "death march", "babi yar", "shoah"]),
    "Occupation policy and civilian reprisals": ("OCC", [
        "occupation", "occupied", "reprisal", "reprisals", "hostages", "collective punishment",
        "general government", "lidice", "oradour", "nanjing", "nanking", "sook ching", "comfort women",
        "star of david", "armband", "vichy", "ghetto", "massacre", "lebensraum", "albania"]),
    "Collaboration vs. resistance in occupied Europe": ("COL", [
        "collaboration", "collaborationist", "resistance", "vichy", "petain", "pétain", "laval", "de gaulle",
        "maquis", "milice", "home army", "warsaw uprising", "warsaw ghetto uprising", "partisans", "chetniks",
        "tito", "quisling", "soe", "moulin", "rejewski", "no. 303 squadron"]),
    "Treatment of prisoners of war": ("POW", [
        "prisoner of war", "prisoners of war", "pow", "pows", "geneva convention", "hague convention",
        "bataan death march", "burma railway", "katyn", "commissar order", "stalag", "red cross",
        "commando order", "captivity", "yakov", "dzhugashvili"]),
    "Forced labor": ("FLB", [
        "forced labour", "forced labor", "slave labour", "slave labor", "ostarbeiter", "sauckel", "sto",
        "service du travail obligatoire", "organisation todt", "mittelbau-dora", "volkswagen", "krupp",
        "siemens", "ig farben", "gulag", "romusha", "burma-siam", "death railway", "mitsubishi", "conscripted"]),
    "War crimes prosecution (Nuremberg, Tokyo)": ("WCP", [
        "nuremberg", "international military tribunal", "tokyo tribunal", "tokyo trial", "crimes against humanity",
        "crimes against peace", "war crimes", "victors' justice", "superior orders", "following orders",
        "doctors' trial", "belsen trial", "yamashita", "homma", "eichmann", "mengele", "tribunal", "indicted"]),
    "Mobilization of industry for war production": ("MOB", [
        "arsenal of democracy", "war production", "mobilisation", "mobilization", "war economy", "armaments",
        "production", "factories", "urals", "evacuation of industry", "spitfire", "hurricane", "liberty ship",
        "four year plan", "speer", "war production board", "rubber", "oil", "output", "industrial"]),
    "Lend-Lease and allied supply": ("LND", [
        "lend-lease", "lend lease", "arctic convoy", "persian corridor", "alsib", "studebaker", "jeep",
        "murmansk", "aid to the soviet union", "supplies", "shipments", "trucks delivered", "protocol"]),
    "Blockade and resource scarcity": ("BLK", [
        "blockade", "embargo", "scarcity", "shortage", "shortages", "raw materials", "ersatz", "synthetic",
        "rubber", "tungsten", "chromium", "iron ore", "swedish ore", "starvation", "economic warfare",
        "contraband", "navicert"]),
    "Axis exploitation of occupied economies": ("EXP", [
        "exploitation", "plunder", "requisition", "occupation costs", "looting", "confiscated", "reichskreditkassen",
        "clearing", "occupation levy", "grain", "ukraine", "hunger plan", "aryanisation", "puppet currency",
        "military yen", "co-prosperity"]),
    "Oil and fuel constraints on operations": ("OIL", [
        "oil", "petroleum", "fuel", "petrol", "synthetic fuel", "ploesti", "ploiești", "baku", "caucasus",
        "oil embargo", "tanker", "fuel shortage", "refinery", "refineries", "dutch east indies oil", "aviation fuel",
        "case blue", "fall blau"]),
    "Aircraft and shipbuilding output": ("AIR", [
        "aircraft production", "shipbuilding", "liberty ship", "victory ship", "kaiser", "tonnage launched",
        "fighter production", "bomber production", "spitfire", "mustang", "yorktown", "essex-class",
        "escort carrier", "shipyard", "assembly line", "willow run", "output"]),
    "Churchill's rhetoric and public morale": ("CHR", [
        "churchill", "blood, toil", "finest hour", "fight on the beaches", "we shall fight", "speech",
        "broadcast", "morale", "bbc", "never surrender", "iron curtain", "v for victory"]),
    "Hitler's interference in military command": ("HIT", [
        "hitler", "halt order", "stand fast", "no retreat", "oberkommando", "okw", "okh", "dismissed",
        "generals", "halder", "guderian", "paulus", "stalingrad", "führerbefehl", "fuhrer", "micromanage",
        "command", "directive"]),
    "Allied command coordination": ("ACC", [
        "combined chiefs of staff", "supreme commander", "supreme headquarters", "shaef", "eisenhower",
        "montgomery", "marshall", "alanbrooke", "arnold", "unified command", "abda", "mountbatten",
        "south east asia command", "mediterranean", "joint chiefs", "coordination"]),
    "Stalin's purges and the Red Army": ("STP", [
        "great purge", "purge", "purges", "tukhachevsky", "officer corps", "nkvd", "show trial", "commissars",
        "1937", "marshal", "red army officers", "executed", "winter war", "stalin", "terror"]),
    "Codebreaking (Enigma, Ultra)": ("COD", [
        "enigma", "ultra", "bletchley", "codebreaker", "codebreaking", "cryptanalysis", "turing", "bombe",
        "colossus", "lorenz", "purple", "magic", "midway", "signals intelligence", "sigint", "decrypt",
        "rejewski", "cipher"]),
    "Intelligence shaping operational decisions": ("INT", [
        "intelligence", "ultra", "magic", "decrypted", "intercepts", "reconnaissance", "operational decision",
        "advance warning", "convoy routing", "midway", "kursk", "photo reconnaissance", "y-service",
        "radio intercepts"]),
    "Espionage and deception operations": ("ESP", [
        "espionage", "spy", "spies", "double agent", "double cross", "operation fortitude", "mincemeat",
        "bodyguard", "garbo", "zeppelin", "deception", "soe", "oss", "abwehr", "sorge", "rote kapelle",
        "red orchestra", "ghost army"]),
    "Atomic bomb development": ("ATM", [
        "manhattan project", "atomic bomb", "nuclear", "fission", "oppenheimer", "los alamos", "trinity",
        "hiroshima", "nagasaki", "uranium", "plutonium", "oak ridge", "hanford", "fermi", "szilard",
        "tube alloys", "maud", "einstein"]),
    "Radar and air defense": ("RAD", [
        "radar", "chain home", "cavity magnetron", "dowding", "fighter command", "air defence", "air defense",
        "anti-aircraft", "flak", "kammhuber", "proximity fuze", "proximity fuse", "night fighter", "window",
        "chaff", "h2s", "battle of britain"]),
    "Rocketry and V-weapons": ("VWP", [
        "v-1", "v-2", "v1", "v2", "vergeltungswaffe", "peenemünde", "peenemunde", "von braun", "rocket",
        "flying bomb", "buzz bomb", "doodlebug", "ballistic missile", "operation crossbow", "mittelwerk",
        "antwerp", "v-weapon"]),
    "Rationing and civilian austerity": ("RAT", [
        "rationing", "ration book", "points system", "austerity", "utility clothing", "make do and mend",
        "victory garden", "dig for victory", "coupons", "scrap drive", "black market", "shortages", "ration"]),
    "Women's wartime labor": ("WOM", [
        "women", "rosie the riveter", "land girls", "women's land army", "ats", "wasp", "wrns", "munitions",
        "factory work", "female workers", "women workers", "conscription of women", "night witches",
        "female labour", "female labor"]),
    "Civilian experience of bombing and sheltering": ("CIV", [
        "air raid", "shelter", "anderson shelter", "underground", "tube", "blackout", "evacuee", "air raid warden",
        "blitz", "firestorm", "civilian casualties", "morale", "flak tower", "bunker", "sirens"]),
    "Propaganda and information control": ("PRP", [
        "propaganda", "goebbels", "ministry of information", "censorship", "office of war information",
        "posters", "newsreel", "radio", "tokyo rose", "lord haw-haw", "domei", "pravda", "sovinformburo",
        "careless talk", "press control"]),
    "Japanese American internment": ("JAI", [
        "japanese american", "internment", "executive order 9066", "relocation", "manzanar", "heart mountain",
        "442nd", "korematsu", "war relocation authority", "nikkei", "issei", "nisei", "assembly center",
        "civil liberties act"]),
    "Evacuation and refugees": ("EVR", [
        "evacuation", "evacuated", "refugees", "displaced persons", "expulsion", "expelled", "flight and expulsion",
        "dunkirk", "children evacuated", "kindertransport", "population transfer", "trek", "treks", "chongqing",
        "dp camps", "unrra"]),
}
DRAFT_DESCRIPTIONS = {
    "Lend-Lease and allied supply": "DRAFT: the chunk is substantially about the Lend-Lease program and other Allied material aid, including but not limited to American deliveries of trucks, aircraft, food and raw materials to Britain, the USSR and China, and the routes that carried them (Arctic convoys, the Persian Corridor, the Alaska-Siberia route), focusing on quantities, logistics and effect rather than the political debate over passing the Act.",
    "Blockade and resource scarcity": "DRAFT: the chunk is substantially about naval blockade, embargo and economic warfare and the resulting shortages of raw materials, food and fuel, including but not limited to the British blockade of Germany, German reliance on ersatz and synthetic substitutes, and Japan's strangulation by submarine and mine warfare.",
    "Axis exploitation of occupied economies": "DRAFT: the chunk is substantially about how Germany, Italy and Japan extracted resources, food, money and industrial output from occupied territories, including but not limited to occupation costs, requisitioning, looting, the Hunger Plan, and Japanese control of Southeast Asian resources. Forced labor as a system is covered by its own anchor.",
    "Oil and fuel constraints on operations": "DRAFT: the chunk is substantially about shortages of oil and fuel limiting military operations, including but not limited to Germany's dependence on Romanian oil and synthetic fuel, the drive toward the Caucasus, Japan's oil dependence and the 1941 embargo, and the effect of attacks on refineries on air and armoured operations.",
    "Aircraft and shipbuilding output": "DRAFT: the chunk is substantially about the production of aircraft and ships, including but not limited to American Liberty ship and escort carrier construction, Allied and Axis fighter and bomber output, and shipyard methods, with an emphasis on numbers and production capacity.",
    "Churchill's rhetoric and public morale": "DRAFT: the chunk is substantially about Winston Churchill's speeches and broadcasts and their effect on British and Allied morale, including but not limited to the 1940 speeches after becoming Prime Minister and during the fall of France and the Battle of Britain.",
    "Hitler's interference in military command": "DRAFT: the chunk is substantially about Hitler's direct control over military decisions and its consequences, including but not limited to stand-fast orders, the halt order at Dunkirk, the dismissal of generals, and his handling of Stalingrad and the Normandy reserves.",
    "Allied command coordination": "DRAFT: the chunk is substantially about the Allied command structures and how the Western Allies coordinated strategy and operations, including but not limited to the Combined Chiefs of Staff, SHAEF under Eisenhower, and theatre commands such as ABDA and South East Asia Command. Summit diplomacy is covered by the coalition-diplomacy anchor.",
    "Stalin's purges and the Red Army": "DRAFT: the chunk is substantially about the Great Purge's effect on the Red Army officer corps and military readiness, including but not limited to the execution of Tukhachevsky and other senior commanders and the consequences visible in the Winter War and the opening phase of Barbarossa.",
    "Codebreaking (Enigma, Ultra)": "DRAFT: the chunk is substantially about the breaking of Axis ciphers and the use of the resulting intelligence, including but not limited to Enigma, Ultra, Bletchley Park, Alan Turing, the Polish contribution, and the American break of Japanese codes (Magic/Purple).",
    "Intelligence shaping operational decisions": "DRAFT: the chunk is substantially about specific operational decisions that were shaped by intelligence, including but not limited to the use of Ultra and Magic in convoy routing, the Battle of Midway and the Battle of the Atlantic.",
    "Espionage and deception operations": "DRAFT: the chunk is substantially about spying, double agents and deception, including but not limited to the Double Cross System, Operation Mincemeat, Operation Bodyguard, and soviet spy networks. The Normandy-specific Fortitude deception is covered primarily by the D-Day anchor.",
    "Atomic bomb development": "DRAFT: the chunk is substantially about the scientific and organisational effort to build nuclear weapons, including but not limited to the Manhattan Project, Tube Alloys, German and Japanese programmes, and the Trinity test. The bombing of Hiroshima and Nagasaki counts where the passage concerns the weapon's development and use.",
    "Radar and air defense": "DRAFT: the chunk is substantially about radar and the systems of air defence built around it, including but not limited to Chain Home, the cavity magnetron, the Kammhuber Line, and anti-aircraft technology such as the proximity fuze.",
    "Rocketry and V-weapons": "DRAFT: the chunk is substantially about the German V-1 and V-2 programmes and rocket development, including but not limited to Peenemunde, Wernher von Braun, the launch campaigns against Britain and Antwerp, and Allied countermeasures.",
    "Rationing and civilian austerity": "DRAFT: the chunk is substantially about rationing and austerity on the home front, including but not limited to ration books and points systems, clothing and food rationing in Britain, the United States and Germany, victory gardens, and the black market.",
    "Women's wartime labor": "DRAFT: the chunk is substantially about women's work and conscription for war, including but not limited to Rosie the Riveter, the Women's Land Army, women in the auxiliary services, and female labour in Soviet and German industry.",
    "Civilian experience of bombing and sheltering": "DRAFT: the chunk is substantially about how civilians lived through air raids, including but not limited to air-raid shelters, blackouts, evacuation of children from cities, daily routines under bombing, and civilian casualties, rather than the planning of bombing campaigns.",
    "Propaganda and information control": "DRAFT: the chunk is substantially about state propaganda and control of information, including but not limited to Goebbels's Ministry of Propaganda, the British Ministry of Information, the American Office of War Information, censorship, and radio and film as propaganda tools.",
    "Japanese American internment": "DRAFT: the chunk is substantially about the forced removal and incarceration of Japanese Americans, including but not limited to Executive Order 9066, the War Relocation Authority camps, Korematsu v. United States, the 442nd Regimental Combat Team, and postwar redress.",
    "Evacuation and refugees": "DRAFT: the chunk is substantially about mass evacuations and displaced civilians, including but not limited to the evacuation of children from British cities, refugee flows in Europe and China, and postwar displaced persons and expulsions.",
}
