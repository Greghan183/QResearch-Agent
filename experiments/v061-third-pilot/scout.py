"""Select candidate prose passages from already indexed open papers."""
from pathlib import Path
import sys
import json
import re
import hashlib
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from qa_generation.admission import policy_index, admission_preflight
from qa_generation.quality import words
from ingestion.parser_runner import read_json,write_json
OUT = ROOT / "local-runs" / "v061-third-pilot"
OUT.mkdir(parents=True, exist_ok=True)
R=ROOT/"local-runs/v06-data-and-integration"
snapshot=R/"snapshots"/"quantumcorpus_500_open"/read_json(R/"corpus_manifest.json")["snapshot_id"]
index=policy_index(snapshot)
old=[]
for path in [ROOT/"local-runs/v061-quality-review/review_records.jsonl"]:
 old=[json.loads(l) for l in path.open(encoding="utf-8-sig") if l.strip()]
old_sources=read_json(ROOT/"local-runs/v061-quality-review/source_evidence.json")["spans"]
blocked={old_sources[s]["ref"]["work_id"] for x in old if x["cohort"] in {"round1","round2"} for s in x["source_ids"]}
reg={x["version_id"]:x for l in (R/"corpus_attributions.jsonl").open(encoding="utf-8") if (x:=json.loads(l))["counted_open"]}
pools={"definition":[],"fact":[],"method":[]}
patterns={
"definition":re.compile(r"\b(?:is defined as|are defined as|is referred to as|are referred to as|is called|are called|refers to|is a type of)\b",re.I),
"method":re.compile(r"\b(?:our (?:method|approach|decoder|algorithm|protocol)|we (?:use|apply|perform|construct|measure|introduce|propose)|the (?:decoder|protocol|algorithm) (?:uses?|applies|starts|takes|performs|combines|consists))\b",re.I),
"fact":re.compile(r"\b(?:code|decoder|verification|syndrome|stabilizer|quantum|Pauli)\b",re.I)}
for version,pages in index.pages.items():
 if version not in reg or reg[version]["work_id"] in blocked: continue
 options={}
 for page,doc in sorted(pages.items()):
  if page>12: continue
  text=doc["text"]
  matches=list(re.finditer(r"(?<=[.!?])\s+(?=[A-Z“])",text))
  starts=[0]+[m.end() for m in matches]
  ends=[m.start() for m in matches]+[len(text)]
  for j,(a,b) in enumerate(zip(starts,ends)):
   val=words(text[a:b])
   if not 75<=len(val)<=235 or not val.endswith(".") or re.search(r"[=≤≥∑⟨⟩†{}]|\d",val): continue
   if not re.search(r"(?i)\b(?:quantum|code|qubits?|stabilizer|syndrome|Pauli|decoder|logical|fidelity)\b",val): continue
   for name in ("definition","method","fact"):
    if not patterns[name].search(val): continue
    low= starts[j-1] if j and b-starts[j-1]<425 else a
    high=ends[j+1] if j+1<len(ends) and ends[j+1]-low<=600 else b
    context=index.make_ref(doc,low,high)
    if admission_preflight(index,{},[context]) or len(words(context["text"]))>600: continue
    score=10*(name!="fact")+2*(low<a)+2*(high>b)+2*(-1 if re.match(r"^(This|It|These|They|However|Thus)\b",val) else 1)
    if name=="definition" and low==a and high==b: continue
    item={"category":name,"title":reg[version]["title"],"license":reg[version]["effective_license_for_count"],
          "anchor":index.make_ref(doc,a,b),"context":context,"score":score}
    if name not in options or score>options[name]["score"]: options[name]=item
 for kind,item in options.items(): pools[kind].append(item)
for kind,items in pools.items():
 items.sort(key=lambda x:(-x["score"],hashlib.sha256(x["anchor"]["version_id"].encode()).hexdigest()))
write_json(OUT/"source_pool.json",pools)
for name,items in pools.items():
 print(name,len(items))
 for i,x in enumerate(items[:38]):
  print(i,x["anchor"]["version_id"],words(x["anchor"]["text"]))
