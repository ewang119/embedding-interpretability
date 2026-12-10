"""Build a single-file, offline review page for the A31-A40 review (one screen per passage).

Output: review_test_set/review_app.html. Open it in a browser; progress is kept in the browser's
localStorage; use Export to download decisions JSON, then run wwii_corpus.apply_review.
"""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POOL = ROOT / 'data/updated_chunks'
REVIEW = ROOT / 'review_test_set/a31_a40_needs_review.csv'
OUT = ROOT / 'review_test_set/review_app.html'
CODES = [f'A{n}' for n in range(31, 41)]
KIND = {'Claude unsure': 'unsure', 'Claude overrules both models': 'overrule',
        'random audit of accepted label': 'audit'}


def main():
    anchors = json.loads((POOL / 'anchors.json').read_text(encoding='utf-8'))['anchors'][30:]
    assert [a['code'] for a in anchors] == CODES
    review = list(csv.DictReader(open(REVIEW, encoding='utf-8-sig', newline='')))
    ids = {r['chunk_id'] for r in review}
    rows = {}
    with open(POOL / 'passages.jsonl', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if r['chunk_id'] in ids:
                rows[r['chunk_id']] = r
    passages = {}
    for r in review:
        cid = r['chunk_id']
        row = rows[cid]
        p = passages.setdefault(cid, {
            'id': cid, 'split': row['split'], 'title': row.get('source_title', ''), 'text': row['chunk_text'],
            'current': {a['code']: row['working_labels'][a['id']] for a in anchors}, 'items': {}})
        p['items'][r['anchor_code']] = {'kind': KIND[r['review_reason']], 'g5': r['gpt5mini'],
                                        'g41': r['gpt41mini'], 'c': r['claude'], 'note': r['claude_note']}
    order = {'test': 0, 'val': 1, 'train': 2}
    data = sorted(passages.values(), key=lambda p: (order[p['split']],
                                                     hashlib.sha256(p['id'].encode()).hexdigest()))
    payload = {'anchors': [{'code': a['code'], 'name': a['name'], 'definition': a['definition']} for a in anchors],
               'passages': data, 'source_sha256': hashlib.sha256(REVIEW.read_bytes()).hexdigest()}
    html = TEMPLATE.replace('__DATA__', json.dumps(payload, ensure_ascii=False).replace('</', '<\\/'))
    OUT.write_text(html, encoding='utf-8')
    print(json.dumps({'passages': len(data), 'decision_items': len(review), 'out': str(OUT)}))


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>A31–A40 review</title>
<style>
:root{--bg:#f7f7f5;--card:#fff;--ink:#1d1d1b;--mute:#6b6b66;--line:#dcdcd6;--yes:#1f6feb;--flag:#d97706;--audit:#7c3aed;--ok:#15803d}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;background:var(--bg);color:var(--ink)}
header{display:flex;gap:12px;align-items:center;padding:10px 20px;background:var(--card);border-bottom:1px solid var(--line);position:sticky;top:0}
header .grow{flex:1}.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;width:220px}.bar>div{height:100%;background:var(--ok)}
button{font:inherit;padding:6px 12px;border:1px solid var(--line);background:var(--card);border-radius:6px;cursor:pointer}button:hover{border-color:var(--mute)}
button.primary{background:var(--ink);color:#fff;border-color:var(--ink)}
main{max-width:980px;margin:20px auto;padding:0 20px}
.meta{color:var(--mute);font-size:13px;margin-bottom:6px}.tag{display:inline-block;padding:1px 8px;border-radius:10px;background:var(--line);font-size:12px;margin-right:6px}
.tag.test{background:#fde2e2}.tag.done{background:#dcfce7}
.text{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:18px 20px;font-size:18px;line-height:1.6;margin-bottom:16px}
.grid{display:grid;grid-template-columns:repeat(2,1fr);gap:8px}
.chip{display:flex;gap:10px;align-items:flex-start;background:var(--card);border:1.5px solid var(--line);border-radius:8px;padding:8px 10px;cursor:pointer;user-select:none}
.chip .box{flex:none;width:22px;height:22px;border-radius:5px;border:2px solid var(--mute);display:grid;place-items:center;font-weight:700;font-size:13px;margin-top:1px}
.chip.yes .box{background:var(--yes);border-color:var(--yes);color:#fff}.chip.unset .box{border-style:dashed;color:var(--audit)}
.chip.flag{border-color:var(--flag);border-width:2px}.chip.audit{border-color:var(--audit);border-width:2px;border-style:dashed}
.chip .key{color:var(--mute);font-size:12px;width:14px}.chip .name{font-weight:600}.chip .sub{font-size:12.5px;color:var(--mute);margin-top:2px}
.chip .sub b{color:var(--flag)}.chip.audit .sub b{color:var(--audit)}
.help{color:var(--mute);font-size:13px;margin-top:14px}.help kbd{border:1px solid var(--line);border-bottom-width:2px;border-radius:4px;padding:0 5px;background:var(--card);font-size:12px}
.msg{min-height:22px;color:#b91c1c;font-weight:600;margin-top:10px}
#defs{display:none;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 16px;margin-top:16px;font-size:13.5px}#defs p{margin:6px 0}
.legend span{margin-right:14px}.sw{display:inline-block;width:12px;height:12px;border-radius:3px;vertical-align:-1px;margin-right:4px}
</style></head><body>
<header><strong>A31–A40 review</strong><span id="pos"></span><div class="bar"><div id="fill"></div></div><span id="cnt" class="meta"></span>
<span class="grow"></span><button id="prev">← Prev</button><button id="skip">Next unreviewed</button><button id="defsBtn">Definitions (D)</button>
<button id="exp" class="primary">Export</button><button id="imp">Import</button><input type="file" id="file" accept=".json" hidden></header>
<main><div class="meta" id="meta"></div><div class="text" id="text"></div><div class="grid" id="grid"></div><div class="msg" id="msg"></div>
<div class="help"><span class="legend"><span><span class="sw" style="background:var(--yes)"></span>yes</span><span><span class="sw" style="border:2px solid var(--flag)"></span>disputed — votes shown</span><span><span class="sw" style="border:2px dashed var(--audit)"></span>audit — blind, you must pick</span></span><br>
<kbd>1</kbd>…<kbd>9</kbd> <kbd>0</kbd> toggle A31…A40 &nbsp;·&nbsp; click a topic to toggle &nbsp;·&nbsp; <kbd>Enter</kbd> confirm all 10 and go next &nbsp;·&nbsp; <kbd>←</kbd> previous &nbsp;·&nbsp; <kbd>→</kbd> next without saving &nbsp;·&nbsp; <kbd>D</kbd> definitions.
Unchecked = no. Progress saves in this browser automatically; Export when done (or any time as a backup).</div>
<div id="defs"></div></main>
<script>
const DATA=__DATA__;const A=DATA.anchors,P=DATA.passages,KEY='a31a40_review_'+DATA.source_sha256.slice(0,12);
let LS=null;try{LS=window.localStorage;LS.getItem(KEY)}catch(e){LS=null}
let store=JSON.parse((LS&&LS.getItem(KEY))||'{}');let i=0,state={};
const $=id=>document.getElementById(id);
function save(){if(LS)LS.setItem(KEY,JSON.stringify(store))}
function firstOpen(){const k=P.findIndex(p=>!store[p.id]);return k<0?P.length-1:k}
function load(k){i=Math.max(0,Math.min(P.length-1,k));const p=P[i],done=store[p.id];state={};
  for(const a of A){const it=p.items[a.code];
    state[a.code]=done?done.labels[a.code]:(it&&it.kind==='audit'?null:p.current[a.code]);}
  $('msg').textContent='';render()}
function render(){const p=P[i],done=!!store[p.id],n=Object.keys(store).length;
  $('pos').textContent=`${i+1} / ${P.length}`;$('cnt').textContent=`${n} reviewed`;$('fill').style.width=(100*n/P.length)+'%';
  $('meta').innerHTML=`<span class="tag ${p.split}">${p.split}</span>${done?'<span class="tag done">reviewed — Enter re-saves</span>':''}${esc(p.title)} · <code>${p.id}</code>`;
  $('text').textContent=p.text;const g=$('grid');g.innerHTML='';
  A.forEach((a,k)=>{const it=p.items[a.code],v=state[a.code],el=document.createElement('div');
    el.className='chip'+(v===1?' yes':'')+(v===null?' unset':'')+(it?(it.kind==='audit'?' audit':' flag'):'');el.title=a.definition;
    let sub='';if(it&&it.kind!=='audit'){const f=x=>x==='1'?'yes':x==='0'?'no':x;
      sub=`<div class="sub"><b>${it.kind==='unsure'?'Claude unsure':'Claude vs both models'}</b> · gpt-5-mini ${f(it.g5)} · gpt-4.1-mini ${f(it.g41)} · Claude ${f(it.c)}${it.note?' — '+esc(it.note):''}</div>`}
    else if(it){sub='<div class="sub"><b>Audit</b> · answer hidden — pick yes or no</div>'}
    el.innerHTML=`<span class="key">${(k+1)%10}</span><span class="box">${v===1?'✓':v===null?'?':''}</span><div><div class="name">${a.code} ${esc(a.name)}</div>${sub}</div>`;
    el.onclick=()=>toggle(a.code);g.appendChild(el)})}
function esc(s){return String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
function toggle(code){const v=state[code];state[code]=v===null?1:(v===1?0:1);$('msg').textContent='';render()}
function confirm_(){const p=P[i],un=A.filter(a=>state[a.code]===null).map(a=>a.code);
  if(un.length){$('msg').textContent='Pick yes or no for the audit topic(s): '+un.join(', ')+' (press its number once for yes, twice for no).';return}
  store[p.id]={labels:{...state},split:p.split,at:new Date().toISOString()};save();
  const nxt=P.findIndex((q,k)=>k>i&&!store[q.id]);load(nxt<0?firstOpen():nxt);
  if(Object.keys(store).length===P.length)$('msg').textContent='All passages reviewed — click Export.'}
function exportJSON(){const out={format:'a31_a40_review_v1',source_sha256:DATA.source_sha256,exported_at:new Date().toISOString(),
  total_passages:P.length,reviewed:Object.keys(store).length,decisions:store};
  const b=new Blob([JSON.stringify(out,null,1)],{type:'application/json'}),u=URL.createObjectURL(b),l=document.createElement('a');
  l.href=u;l.download='a31_a40_review_decisions.json';l.click();URL.revokeObjectURL(u)}
$('exp').onclick=exportJSON;$('imp').onclick=()=>$('file').click();
$('file').onchange=e=>{const f=e.target.files[0];if(!f)return;f.text().then(t=>{const d=JSON.parse(t);
  if(d.source_sha256!==DATA.source_sha256&&!confirm('This file was exported from a different review list. Import anyway?'))return;
  store={...store,...d.decisions};save();load(firstOpen())})};
$('prev').onclick=()=>load(i-1);$('skip').onclick=()=>load(firstOpen());
$('defs').innerHTML=A.map(a=>`<p><b>${a.code} ${esc(a.name)}:</b> ${esc(a.definition)}</p>`).join('');
$('defsBtn').onclick=()=>{const d=$('defs');d.style.display=d.style.display==='block'?'none':'block'};
document.addEventListener('keydown',e=>{if(e.target.tagName==='INPUT'||e.ctrlKey||e.metaKey||e.altKey)return;
  if(/^[0-9]$/.test(e.key)){toggle(A[(+e.key+9)%10].code);e.preventDefault()}
  else if(e.key==='Enter'){confirm_();e.preventDefault()}else if(e.key==='ArrowLeft')load(i-1);else if(e.key==='ArrowRight')load(i+1);
  else if(e.key==='d'||e.key==='D')$('defsBtn').click()});
load(firstOpen());
if(!LS)$('msg').textContent='Warning: this browser blocks local saving here. Open the file in Chrome/Edge directly, or Export often.';
</script></body></html>
"""

if __name__ == '__main__':
    main()
