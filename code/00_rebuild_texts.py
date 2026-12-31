"""Rebuild the coded texts from the public Winning Arguments corpus and verify them.

Usage:  python code/00_rebuild_texts.py --corpus path/to/winning-args-corpus.zip --out out

The corpus is distributed through ConvoKit (https://convokit.cornell.edu); the file used has
SHA-256 ea9a4b14c3a7ab5216091433883c2476484d7cc251f63cefa926998be93d091e.
The script applies the text preparation of Section 4.3 (HTML entities in post titles and bodies
decoded, moderator footnote and post-hoc edits removed, delta mentions deleted from replies), builds every item shown to the coders in
Tasks A', B' and C, and checks each against the SHA-256 hash in data/item_hashes.csv.
It writes <out>/texts/ (post titles, items, a verification report and the quotation-
provenance check). These files contain Reddit text: keep them local and do not redistribute.
"""
import argparse, hashlib, html, json, os, re, zipfile
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--corpus", required=True); ap.add_argument("--out", default="out")
args = ap.parse_args()
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); DATA = os.environ.get("WEIGHTS_DATA", os.path.join(PKG, "data"))
TX = os.path.join(os.path.abspath(args.out), "texts"); os.makedirs(TX, exist_ok=True)
print("corpus SHA-256:", hashlib.sha256(open(args.corpus, "rb").read()).hexdigest())

pairs = pd.read_csv(os.path.join(DATA, "pairs.csv"))
need_utt = set(pairs.pos_first) | set(pairs.neg_first) | set(pairs.rand_first.dropna()) | set(pairs.delta_use)
need_root = set(pairs.root)
utt, conv = {}, {}
with zipfile.ZipFile(args.corpus) as z:
    with z.open("winning-args-corpus/utterances.jsonl") as fh:
        for line in fh:
            u = json.loads(line)
            if u["id"] in need_utt:
                utt[u["id"]] = u.get("text") or ""
    allc = json.load(z.open("winning-args-corpus/conversations.json"))
    conv = {k: allc[k] for k in need_root}
missing = need_utt - set(utt)
print("utterances found:", len(utt), "missing:", len(missing))

# ---- text preparation (Section 4.3; EC.2)
FOOT = re.compile(r"\n?\s*_{3,}\s*\n+\s*>?\s*\*?Hello, users of CMV!.*$", re.S | re.I)
FOOT2 = re.compile(r"\s*>?\s*\*?Hello, users of CMV!.*$", re.S | re.I)
def strip_foot(b):
    b2 = FOOT.sub("", b)
    if "Hello, users of CMV" in b2:
        b2 = FOOT2.sub("", b2)
    return b2.strip()
EDL = re.compile(r"^\W{0,6}(edit|edited|update|updated|eta)\s*\d*\s*\W{0,3}\s*[:\-–.]", re.I)
def strip_edits(b):
    lines = b.split("\n"); tot = len(b.split()); out = []; seen = 0; skipping = False
    for ln in lines:
        if EDL.match(ln.strip()):
            if seen >= 0.3 * tot:
                break
            skipping = True; continue
        if skipping:
            if ln.strip() == "":
                skipping = False
            continue
        out.append(ln); seen += len(ln.split())
    return "\n".join(out).strip()
PH = re.compile(r"(∆|Δ|#8710|view changed|delta time|awarded|changed my view\.|\bdeltas?\b.*\b(given|awarded|to u/)|thanks? (to )?(everyone|all|you all) for)", re.I)
def strip_post(b):
    b = strip_edits(b); return "\n".join(l for l in b.split("\n") if not PH.search(l)).strip()
DL = re.compile(r"(∆|Δ|#8710;|!delta|\bdelta\b)", re.I)
def mask(t):
    return "\n".join(l for l in t.split("\n") if not DL.search(l)).strip()

P = pairs.set_index("pair")
post = {}
for pr, r in P.iterrows():
    c = conv[r.root]; title = html.unescape(c["op-title"]); body = strip_post(strip_foot(html.unescape(c["op-text-body"])))
    post[pr] = (title, body)
OPH = lambda pr: f"OP TITLE: {post[pr][0].strip()}\nOP POST:\n{post[pr][1]}"
pd.DataFrame([dict(pair=k, title=v[0].strip(), words=len(v[1].split())) for k, v in post.items()]).to_csv(os.path.join(TX, "posts.csv"), index=False)

mA = pd.read_csv(os.path.join(DATA, "item_maps", "itemmap_A.csv")); mB = pd.read_csv(os.path.join(DATA, "item_maps", "itemmap_B.csv")); mC = pd.read_csv(os.path.join(DATA, "item_maps", "itemmap_C.csv"))
items = {}
for _, r in mA.iterrows():
    items[r["item"]] = OPH(r.pair) + "\n\nREPLY TO CODE (the challenger's first reply, in full):\n" + mask(utt[r.utt])
for _, r in mB.iterrows():
    items[r["item"]] = OPH(r.pair) + "\n\nOP'S DELTA COMMENT (the challenger's reply it responds to is NOT shown):\n" + utt[P.at[r.pair, "delta_use"]].strip()
for _, r in mC.iterrows():
    items[r["item"]] = OPH(r.pair)
H = pd.read_csv(os.path.join(DATA, "item_hashes.csv"))
H["rebuilt"] = H["item"].map(lambda i: hashlib.sha256(items[i].encode()).hexdigest() if i in items else None)
H["match"] = H.sha256 == H.rebuilt
H[["job", "item", "match"]].to_csv(os.path.join(TX, "verification.csv"), index=False)
print(H.groupby("job").match.agg(["sum", "count"]))
if not H["match"].all():
    raise ValueError("At least one rebuilt item differs from its archived hash.")
with open(os.path.join(TX, "items.jsonl"), "w") as fh:
    for k, v in items.items():
        fh.write(json.dumps({"item": k, "text": v}, ensure_ascii=False) + "\n")

# ---- quotation provenance: does each quotation lie in the coded segment rather than the post?
def provenance(job, marker, imap):
    df = pd.read_csv(os.path.join(DATA, "coding", job + ".csv")).rename(columns={"id": "item"})
    ok = []
    for _, r in df.iterrows():
        q = r["quote"]
        if not isinstance(q, str) or q == "null":
            continue
        t = items[r["item"]]; pos = t.find(marker)
        ok.append(q in (t[pos:] if pos >= 0 else t))
    return sum(ok) / len(ok), len(ok)
pa = provenance("cmv-a4", "REPLY TO CODE", mA); pb = provenance("cmv-b3", "OP'S DELTA COMMENT", mB)
pd.DataFrame([dict(task="A'", share_in_coded_text=pa[0], n=pa[1]), dict(task="B'", share_in_coded_text=pb[0], n=pb[1])]).to_csv(os.path.join(TX, "quote_provenance.csv"), index=False)
print("quotation provenance:", pa, pb)
