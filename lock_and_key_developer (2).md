# Deterministic NLP via Weighted Token Scoring and Index Fingerprinting

## What this is

A pre-LLM routing layer that collapses natural language variation into exact, deterministic outputs before anything expensive runs. Built to handle the case where you know the domain, you know the vocabulary, and you need a correct answer — not a probable one.

The core claim: 90 different ways of saying the same thing produce one canonical output, with zero probability, zero ML inference, and zero hallucination. If the phrase is in scope, it matches exactly. If it isn't, the system returns `None` and you fall through to whatever you were going to do anyway.

This slots in front of an LLM, not instead of one. The deterministic layer catches everything it can be certain about — which in a bounded domain is most things. The LLM handles the rest. The two layers don't compete.

---

## The pipeline in one paragraph

Raw input → spell correction → **two-pass normalisation** → **weighted token scoring** → if score passes threshold: **index fingerprint lookup** against a phrase corpus → returns a routing key or `None`. If `None`, falls through to regex safety net → router → destination (API call, script, whatever) → LLM fallback at the end if nothing matched.

The interesting parts are the normalisation, the scoring, and the fingerprint. Everything else is glue.

---

## Pass 1 — Pre-scoring normalisation (d1)

Before scoring, collapse surface variation that would confuse the token scorer.

```python
# Applied in order. Longer strings before shorter to prevent substring corruption.
PASS1 = [
    ("living room",  "livingroom"),   # variant → canonical token
    ("living-room",  "livingroom"),
    ("bed room",     "bedroom"),
    ("battle station","battlestation"),
    # ...
]

def d1(text):
    d = text.lower()
    d = d.replace('\u2019', "'")      # curly apostrophe → straight, before rule application
    for find, replace in PASS1:
        d = d.replace(find, replace)
    d = re.sub(r"[^\w\s]", "", d)     # strip punctuation
    return re.sub(r"\s+", " ", d).strip()
```

This pass does one thing: make the token scorer's job possible. After d1, `"Turn on the living room lights, please"` becomes `"turn on the livingroom lights please"`. The scorer can now find `livingroom` as a single unambiguous token.

Rules live in a JSON file (`Normalisations.json5`), not hardcoded. Changing the domain means changing the data, not the engine.

---

## Token scoring

After d1, score the normalised phrase using explicit weights. No training, no inference — just a lookup table you designed for your domain.

```python
STRONG_TOKENS = [
    {"token": "on",             "points": 30, "category": "state_on"        },
    {"token": "off",            "points": 30, "category": "state_off"       },
    {"token": "light",          "points": 30, "category": "lights"          },
    {"token": "livingroom",     "points": 30, "category": "livingroom"      },
    {"token": "bedroom",        "points": 30, "category": "bedroom"         },
    {"token": "battlestation",  "points": 50, "category": "battlestation"   },
    # battlestation scores 50 because its phrases have no "light" token to help
    {"token": "dim",            "points": 50, "category": "brightness_down" },
    {"token": "bright",         "points": 50, "category": "brightness_up"   },
    {"token": "dark",           "points": 50, "category": "state_on"        },
    # dark = 50 because "its too dark" implies ON — negative inference
]

WEAK_TOKENS = [
    {"token": "turn",   "points": 10},
    {"token": "make",   "points": 10},
    {"token": "kill",   "points": 15},  # "kill the lights" — kill needs weight
    {"token": "the",    "points": 5 },
    {"token": "please", "points": 5 },
    # ...
]
```

Scoring loop:

```python
score = 0
fired_cats = set()
fired_toks  = set()

for entry in STRONG_TOKENS:
    tok = entry["token"]
    if tok in d1_text and tok not in fired_toks:
        score += entry["points"]
        fired_toks.add(tok)
        fired_cats.add(entry["category"])    # category fires once per token

for entry in WEAK_TOKENS:
    if entry["token"] in d1_text:
        score += entry["points"]
```

Thresholds:

```
score >= 80  → PASS, proceed to fingerprint lookup
score 70-79  → check edge case compounds, retry
score < 70   → FAIL, return None immediately
```

**Why these numbers.** Minimum viable phrase in this domain: `"on bedroom lights"` → `on(30) + bedroom(30) + light(30) = 90`. Passes. `"turn on bedroom"` → `turn(10) + on(30) + bedroom(30) = 70` — borderline, goes to edge case check. `"bedroom"` alone → `30` — fails immediately. The threshold is tuned so that a phrase needs at least two strong tokens to pass. One strong token plus filler is ambiguous and falls through.

**Two things the weights encode:**

1. How much certainty a word contributes. `on` in a smart home context is unambiguous. `turn` alone means nothing.
2. How rare a word is in off-topic speech. `livingroom` almost never appears in sentences that aren't light commands. `the` appears everywhere — low weight.

**The category system.** Each strong token fires a category. After scoring, the category set tells you which domain file to open for the fingerprint lookup:

```python
room = next((c for c in fired_cats if c in CATEGORY_FILES), None)
# fired_cats = {"state_on", "lights", "bedroom"}
# room = "bedroom" → opens Bedroom.json5
```

This is how the system scales. Add a new domain category — medical, legal, logistics, whatever — add its tokens to `STRONG_TOKENS` with a category label, add the category to `CATEGORY_FILES`, and the scoring engine routes to it automatically. The engine doesn't know what a bedroom is. It knows that `bedroom` is a 30-point token with category `bedroom` and category `bedroom` maps to `Bedroom.json5`. The abstraction is complete.

---

## Category scoring — how the lookup stays fast at scale

When strong tokens fire during scoring, each one carries a `category` label. The category is not cosmetic — it tells the engine which file to open for the fingerprint lookup.

```python
# After scoring completes:
room = next((c for c in fired_cats if c in CATEGORY_FILES), None)
# fired_cats might be {"state_on", "lights", "bedroom"}
# room = "bedroom" → only Bedroom.json5 is opened
```

This is the property that makes the system scale in a way that ML-based NLP cannot.

**Lookup complexity is O(corpus / num_categories), not O(corpus).**

If you have 20 categories with 500 phrases each — 10,000 total phrases — a lookup searches 500 entries, not 10,000. Adding a new category with 500 phrases doesn't slow down lookups in existing categories at all. The category partitioning is hard — no phrase belongs to more than one file — which means the search space is bounded by category size, not total corpus size.

This is structurally different from how trained intent classifiers work. Rasa explicitly documents that as the number of intents grows, intent confusion increases because the model's feature space becomes crowded — similar phrases pull toward multiple intents and accuracy degrades. Their recommended mitigation is to merge intents. This system's mitigation is to add a category: the new domain is partitioned away from existing ones at the data level, before any scoring happens.

**The practical consequence:**

- ML system (Rasa/BERT/DIET): adding 100 new intents requires retraining, increases inference load across the whole model, and risks degrading accuracy on existing intents through feature overlap
- This system: adding a new category file and its tokens costs exactly zero inference overhead on existing categories, requires zero retraining, and cannot affect the accuracy of anything already in the system

The category token acts as a hard gate. `kitchen` scores and fires the `kitchen` category. Nothing in `Livingroom.json5` is ever read. The gate is set at scoring time, before the fingerprint lookup, so the cost of a large total corpus is never paid.

**Corpus scale — what this means in practice:**

A BERT-based intent classifier running on a single GPU has a practical ceiling of a few hundred intents before training time becomes unwieldy and inference accuracy starts to degrade. Rasa's own documentation warns of intent confusion at scale and recommends keeping intents semantically distinct and numerically bounded.

This system has no such ceiling because there is no model to retrain. The corpus is JSON files. Adding a category is a file write. The engine loads category files lazily on first access and caches them in memory — the only cost of a new category is one disk read on the first query that triggers it. After that, it's a memory lookup against a pre-filtered list.

At 100 categories × 500 phrases each (50,000 total phrases), each lookup reads at most ~500 entries with O(1) string comparisons. At 1,000 categories × 500 phrases (500,000 total phrases), the same. The engine doesn't know the difference because it never looks outside the matched category.

Whether "orders of magnitude" is a fair comparison depends on what you're comparing to. For lookup speed on a bounded domain corpus: yes, by a significant margin. For total addressable vocabulary in a fixed time budget: the advantage compounds with each category added. For accuracy under corpus expansion: this system's accuracy is invariant to total corpus size — adding new categories cannot corrupt existing ones.

The caveat worth stating: this only holds for a bounded domain. If your input is truly open-ended, the system returns `None` and falls through. The fast, scalable lookup only covers what you've encoded. That is the design.

---

## Pass 2 — Pre-fingerprint normalisation (d2)

After scoring identifies the domain, collapse synonym verbs before building the fingerprint. The goal is that every surface form of an intent produces the same byte string.

```python
PASS2 = [
    # CRITICAL: longer/more-specific strings before their substrings
    # "deactivate" MUST come before "activate" or you get "de" + "on" = "deon"
    # "brightened" MUST come before "brighten"
    ("deactivate",   "off"),
    ("disable",      "off"),
    ("switch off",   "off"),
    ("turn off",     "off"),
    ("kill the",     "off"),
    ("activate",     "on"),
    ("enable",       "on"),
    ("turn on",      "on"),
    ("brightening",  "bright"),
    ("brightened",   "bright"),
    ("brighter",     "bright"),
    ("brighten",     "bright"),
    ("raise",        "bright"),
    ("lights",       "light"),
    ("lamps",        "lights"),  # lamps → lights first, then lights → light
    # ...
    (" please",      ""),
    (" can you",     ""),
]
```

After d2:

```
"turn on the livingroom lights please"   →  "on the livingroom light"
"flip on the living-room lights"         →  "on the livingroom light"
"can you activate livingroom lights"     →  "on the livingroom light"
"switch on livingroom lamp please"       →  "on the livingroom light"
```

Same string. One fingerprint. One lookup.

---

## Index fingerprint

Build a deterministic fingerprint of the d2 form:

```
format: (chars per word)(total chars) | first letters | alpha values  total_alpha
```

Alpha value of a word = sum of letter positions, a=1 through z=26.

```python
def alpha(word):
    return sum(ord(c) - 96 for c in word.lower() if c.isalpha())

def build_index_code(phrase):
    ws  = phrase.strip().split()
    cc  = [len(w) for w in ws]
    av  = [alpha(w) for w in ws]
    return (
        f"{''.join(f'({c})' for c in cc)}{sum(cc)}"
        f"|{''.join(w[0] for w in ws)}"
        f"|{' '.join(str(v) for v in av)} {sum(av)}"
    )
```

Example:

```
d2 phrase:  "on bedroom light"
chars:       on=2, bedroom=7, light=5  → total 14
first letters: o, b, l
alpha:       on=29, bedroom=72, light=56  → total 157

index code: (2)(7)(5)14|obl|29 72 56 157
```

The phrase corpus (JSON5 files) stores pre-computed index codes for every known phrase. Lookup:

1. Filter entries by `first_letter` — eliminates most of the file instantly
2. Compare full `index` string — exact match only

```python
for entry in entries:
    if entry["first_letter"] != d2_text[0]:
        continue
    if entry["index"] == code:
        return entry["key"]   # e.g. "bedroom_on"
```

No fuzzy matching. No similarity scoring. Either it's there or it isn't.

---

## The collapsed regex

The fingerprint lookup returns a routing key. That key maps to a canonical command string:

```python
INTENT_COMMANDS = {
    "bedroom_on":    "Turn on bedroom lights",
    "bedroom_off":   "Turn off bedroom lights",
    "bedroom_white": "Turn bedroom lights white",
    # ...
}
```

That canonical string goes to the router. The router has one regex per canonical command:

```json5
{ "type": "regex",
  "pattern": "^Turn on bedroom lights(?:[\s.?!]*)$",
  "correct":  "Turn on bedroom lights" }
```

This is the satisfying part. The old approach — routing directly from raw input via regex — needed 4-6 regex rules per command to cover word-order variants. Multiply by 30 commands and you have 180 patterns, each getting more brittle as the domain grows.

The new approach: one regex per command, anchored, tight, matching only the exact canonical string. The variation-handling already happened upstream in normalisation and scoring. The regex is just confirmation.

```
Old: 70+ rules across 6 domains
New: 32 rules across 6 domains (one per command)
```

Every new command you add is one regex line. Not four.

---

## Scaling to a new domain

The engine is domain-agnostic. The tokens change. The JSON5 phrase files change. The engine doesn't.

To bolt this onto a different project — say, an API intent router, a CLI tool, a legal clause classifier — you need:

**1. Define your strong tokens with categories.**

```python
STRONG_TOKENS = [
    {"token": "invoice",    "points": 40, "category": "finance_docs"},
    {"token": "overdue",    "points": 35, "category": "finance_state"},
    {"token": "vendor",     "points": 30, "category": "counterparty"},
    {"token": "approve",    "points": 30, "category": "action_approve"},
    {"token": "reject",     "points": 30, "category": "action_reject"},
    # ...
]
```

**2. Build a phrase corpus for each category (JSON5 file).**

Every phrase your system will understand, with its pre-computed d2 form and index code. You only do this once per phrase. The generator script handles it:

```bash
python generate_corpus.py --domain finance --phrases phrases.txt
```

**3. Write your pass1 and pass2 normalisation rules.**

Pass1: collapse surface variants of domain-specific entities.
Pass2: collapse synonym verbs and filler.

**4. Map routing keys to destinations.**

```python
INTENT_COMMANDS = {
    "finance_docs_approve": "Approve invoice",
    "finance_docs_reject":  "Reject invoice",
    # ...
}
```

**5. Add one regex per canonical command.**

That's the whole system. The gate checks (length, first-two-words) are automatic — they derive from your corpus. The scoring thresholds may need calibration for your domain depending on average phrase length and token density, but 80 is a reasonable starting point.

---

## Where this goes — containers and weighted prompts

This is the part worth paying attention to if you're thinking about what deterministic pre-processing looks like at LLM scale.

Right now the system scores individual tokens. The natural extension is scoring **containers** — structured objects that hold multiple tokens, with the container itself having a weight derived from its contents.

```python
# Current: flat token scoring
"turn on bedroom lights" → tokens scored individually → single route

# Extended: container scoring
{
    "entity":   {"token": "bedroom",  "weight": 30},
    "action":   {"token": "on",       "weight": 30},
    "object":   {"token": "light",    "weight": 30},
    "modifier": {"token": "please",   "weight": 5 }
}
# Container score = f(entity_weight, action_weight, object_weight)
# Container category = intersection of fired categories
```

When the system handles a phrase, it doesn't just produce a routing key — it produces a **scored, structured container** that carries semantic labels and confidence values. That container is the input to the LLM layer, not raw text.

The LLM receives pre-classified, pre-scored input. It doesn't have to infer what the user meant — the deterministic layer already told it. The LLM's job shifts from classification to generation within a known context. That's a dramatically smaller and more reliable task.

**Containers influencing containers.** The more interesting extension: containers that modify each other's weights before scoring completes. An entity container (bedroom) changes the threshold for an action container (dim) because dim-bedroom is a known pattern with a known weight profile. The scoring isn't flat anymore — it's relational. This is where the system starts to look less like a router and more like a reasoning engine.

**Session memory as a container modifier.** Persistent session state — user preferences, prior interactions, environmental readings — arrives as a pre-scored container that modifies the weights of incoming phrase tokens. `"dim the lights"` scores differently at 3am than at noon. The time-of-day container increases the weight of dim-related tokens before the phrase is even evaluated. The same phrase, different context, different routing — all deterministic.

**The key insight:** this architecture is a way of externalising LLM token attention into something auditable and controllable. An LLM's internal attention weights are opaque and uneditable. This system's weights are a JSON file. That's not a limitation — that's the point.

---

## What it isn't

Not a replacement for an LLM in open-domain tasks. The system returns `None` on anything outside its corpus. That `None` is a feature — it means the deterministic layer is honest about its own scope. The LLM handles everything the deterministic layer can't, which in a well-designed system is a small and well-defined set of cases.

Not a classifier trained on examples. There's no training data, no model file, no GPU requirement. The knowledge is encoded directly in the token weights and phrase corpus by the person who knows the domain. That person could be a compliance officer, a doctor, a logistics specialist — they don't need to understand machine learning to encode their expertise into this system.

Not brittle to phrasing variation. The two-pass normalisation and scoring together mean the system handles synonym verbs, word order variants, optional politeness words, and spelling variations without needing a rule for each one. The fingerprint lookup only runs after all variation has been collapsed.

---

## The one-line summary

Build a scoring function that maps domain vocabulary to numeric certainty, collapse all surface variation before scoring, fingerprint the collapsed form, and match exactly against a pre-computed corpus. Return a routing key or `None`. Never guess.
