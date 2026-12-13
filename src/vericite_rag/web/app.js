/* VeriCite workbench UI: S2S drawing style, wired to the live API (/health, /v1/query, /v1/ingest, /v1/eval). */
{
const $ = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const md = s => esc(s).replace(/\*\*([^*]+)\*\*/g, '$1').replace(/`([^`]+)`/g, '<code>$1</code>');
const CO = 0.8660254, f1 = v => Math.round(v * 10) / 10;
let route = 'home';

/* ---------- iso kit (ported from the S2S drawing kit) ---------- */
function Iso(ox, oy){
  const S = [];
  const p = (X,Y,Z) => [ox+(X-Y)*CO, oy+(X+Y)*0.5-(Z||0)];
  const P = q => f1(q[0])+' '+f1(q[1]);
  const poly = ps => 'M'+ps.map(P).join('L')+'Z';
  const pl = ps => 'M'+ps.map(P).join('L');
  const ell = (cx,cy,rx,ry) => `M${f1(cx-rx)} ${f1(cy)}a${f1(rx)} ${f1(ry)} 0 1 0 ${f1(2*rx)} 0a${f1(rx)} ${f1(ry)} 0 1 0 ${f1(-2*rx)} 0Z`;
  const sh = (d,o={}) => S.push(`<path d="${d}" fill="${o.fill||'none'}" stroke="${o.stroke||'none'}" stroke-width="${o.sw||0}"${o.dash?` stroke-dasharray="${o.dash}"`:''}${o.clip?` clip-path="url(#${o.clip})"`:''}${o.op!=null?` opacity="${o.op}"`:''} stroke-linejoin="round" stroke-linecap="round"/>`);
  const box = (x,y,z,a,b,h,o={}) => {
    const top=[p(x,y,z+h),p(x+a,y,z+h),p(x+a,y+b,z+h),p(x,y+b,z+h)];
    const L=[p(x,y+b,z+h),p(x+a,y+b,z+h),p(x+a,y+b,z),p(x,y+b,z)];
    const R=[p(x+a,y,z+h),p(x+a,y+b,z+h),p(x+a,y+b,z),p(x+a,y,z)];
    const dark=o.tone==='esp';
    const stroke=o.ghost?'var(--ctl)':(o.focus?'var(--rust)':'var(--ink)'), sw=o.focus?2:1.5;
    if(o.ghost){
      const id='h'+Math.random().toString(36).slice(2,7);
      const hex=[p(x,y,z+h),p(x+a,y,z+h),p(x+a,y,z),p(x+a,y+b,z),p(x,y+b,z),p(x,y+b,z+h)];
      S.push(`<clipPath id="${id}"><path d="${poly(hex)}"/></clipPath>`);
      sh(poly(L)+poly(R)+poly(top),{fill:'var(--ghost)'});
      const c=p(x+a/2,y+b/2,z+h/2);let hd='';for(let k=-160;k<160;k+=11.3)hd+=`M${f1(c[0]+k-100)} ${f1(c[1]+100)}L${f1(c[0]+k+100)} ${f1(c[1]-100)}`;
      sh(hd,{stroke:'var(--ctl)',sw:1,clip:id,op:.55});
      sh(poly(L)+poly(R)+poly(top),{stroke,sw:1.5,dash:'4 3'});
      return {top:p(x+a/2,y+b/2,z+h)};
    }
    sh(poly(L),{fill:dark?'var(--esp)':'var(--fl)',stroke,sw});
    sh(poly(R),{fill:dark?'#2e241e':'var(--fr)',stroke,sw});
    sh(poly(top),{fill:dark?'#4a3b31':'var(--ft)',stroke,sw});
    let sd='';
    if(o.sx)for(let i=1;i<o.sx;i++){const X=x+a*i/o.sx;sd+=pl([p(X,y+b,z+.5),p(X,y+b,z+h-.5)])+pl([p(X,y,z+h),p(X,y+b,z+h)]);}
    if(o.sz)for(let k=1;k<o.sz;k++){const Z=z+h*k/o.sz;sd+=pl([p(x,y+b,Z),p(x+a,y+b,Z),p(x+a,y,Z)]);}
    if(o.ty)for(let i=1;i<o.ty;i++){const Y=y+b*i/o.ty;sd+=pl([p(x,Y,z+h),p(x+a,Y,z+h)])+pl([p(x+a,Y,z+.5),p(x+a,Y,z+h-.5)]);}
    if(sd)sh(sd,{stroke:o.focus?'var(--rust)':(dark?'#6b5a4c':'var(--ctl)'),sw:1,op:o.focus?.6:1});
    if(!dark)sh(pl([p(x,y+b,z+h),p(x+a,y+b,z+h),p(x+a,y,z+h)].map(q=>[q[0],q[1]-1.3])),{stroke:'var(--hi)',sw:1});
    if(o.focus)sh(poly(L)+poly(R)+poly(top),{fill:'var(--tint)'});
    return {top:p(x+a/2,y+b/2,z+h), front:p(x+a,y+b,z)};
  };
  const cyl = (cx,cy,z,r,h,o={}) => {
    const c0=p(cx,cy,z),c1=p(cx,cy,z+h),rx=r*1.2247,ry=r*.7071;
    const body=`M${f1(c1[0]-rx)} ${f1(c1[1])}L${f1(c0[0]-rx)} ${f1(c0[1])}A${f1(rx)} ${f1(ry)} 0 0 0 ${f1(c0[0]+rx)} ${f1(c0[1])}L${f1(c1[0]+rx)} ${f1(c1[1])}A${f1(rx)} ${f1(ry)} 0 0 1 ${f1(c1[0]-rx)} ${f1(c1[1])}Z`;
    const half=`M${f1(c1[0])} ${f1(c1[1]+ry)}L${f1(c0[0])} ${f1(c0[1]+ry)}A${f1(rx)} ${f1(ry)} 0 0 0 ${f1(c0[0]+rx)} ${f1(c0[1])}L${f1(c1[0]+rx)} ${f1(c1[1])}A${f1(rx)} ${f1(ry)} 0 0 1 ${f1(c1[0])} ${f1(c1[1]+ry)}Z`;
    sh(body,{fill:'var(--fl)'});sh(half,{fill:'var(--fr)'});sh(body,{stroke:'var(--ink)',sw:1.5});
    if(o.rings){let rd='';for(let k=1;k<o.rings;k++){const cc=p(cx,cy,z+h*k/o.rings);rd+=`M${f1(cc[0]-rx)} ${f1(cc[1])}A${f1(rx)} ${f1(ry)} 0 0 0 ${f1(cc[0]+rx)} ${f1(cc[1])}`;}sh(rd,{stroke:'var(--ctl)',sw:1});}
    sh(ell(c1[0],c1[1],rx,ry),{fill:'var(--ft)',stroke:'var(--ink)',sw:1.5});
    return {top:[c1[0],c1[1]-ry]};
  };
  const plate = (x0,y0,a,b) => {
    const t=6,c=[p(x0,y0,0),p(x0+a,y0,0),p(x0+a,y0+b,0),p(x0,y0+b,0)],dn=q=>[q[0],q[1]+t];
    sh(poly([c[0],c[1],dn(c[1]),dn(c[2]),dn(c[3]),c[3]].map(q=>[q[0]+6,q[1]+6])),{fill:'var(--pshadow)'});
    sh(poly([c[3],c[2],dn(c[2]),dn(c[3])]),{fill:'var(--sand)',stroke:'var(--line)',sw:1});
    sh(poly([c[2],c[1],dn(c[1]),dn(c[2])]),{fill:'var(--line)',stroke:'var(--line)',sw:1});
    sh(poly(c),{fill:'var(--plate)',stroke:'var(--line)',sw:1});
    const m=10;sh(poly([p(x0+m,y0+m),p(x0+a-m,y0+m),p(x0+a-m,y0+b-m),p(x0+m,y0+b-m)]),{fill:'var(--paper)'});
    let gd='';for(let X=x0+40;X<x0+a-1;X+=40)gd+=pl([p(X,y0+m),p(X,y0+b-m)]);for(let Y=y0+40;Y<y0+b-1;Y+=40)gd+=pl([p(x0+m,Y),p(x0+a-m,Y)]);
    sh(gd,{stroke:'var(--sand)',sw:1});
  };
  const shadow = (X,Y,rx,ry) => {const c=p(X,Y,0);sh(ell(c[0],c[1]+3,rx,ry),{fill:'var(--contact)'});};
  return {S,p,sh,pl,box,cyl,plate,shadow};
}

function bench(I, verdict, noGhost){
  const anchors={};
  I.plate(-30, -20, 700, 130);
  // ghost (behind, Y negative)
  if(!noGhost) anchors.ghost = I.box(610, -140, 0, 66, 50, 34, {ghost:true}).top;
  // conveyor line
  I.sh(I.pl([I.p(0,45,0),I.p(660,45,0)]),{stroke:'var(--ctl)',sw:1.5,dash:'6 4'});
  // 01 corpus: 12 sheets
  I.shadow(35,45,62,24);
  let t; for(let i=0;i<12;i++) t=I.box(0,0,i*4.5,70,90,3.2,{});
  anchors.corpus=t.top;
  I.shadow(145,45,62,24);
  anchors.chunk=I.box(110,0,0,70,90,46,{sx:5}).top;
  anchors.index=(()=>{I.box(220,0,0,100,90,10,{});I.cyl(248,45,10,17,44,{rings:4});return I.cyl(292,45,10,17,44,{rings:4}).top;})();
  I.shadow(390,45,58,22);
  anchors.rrf=I.box(360,0,0,60,90,38,{ty:3}).top;
  I.shadow(500,45,70,26);
  anchors.ver=I.box(460,0,0,80,90,60,{focus:true,sz:2}).top;
  if(verdict==='answer'){ let o; for(let i=0;i<3;i++) o=I.box(585,8+i*2,i*7,52,72,4,{}); anchors.out=o.top; }
  else { anchors.out=I.box(580,4,0,60,82,30,{tone:'esp'}).top; }
  return anchors;
}

function stair(items, fs){
  const y0=Math.min(...items.map(t=>t.a[1]))-fs*4.2, step=fs*3.1;
  return items.map((t,i)=>{ const ly=t.ghost?Math.min(y0+i*step,t.a[1]-fs*3):y0+i*step, col=t.focus?'var(--rust)':t.ghost?'var(--ctl)':'var(--muted)', tc=t.focus?'var(--rust)':t.ghost?'var(--muted)':'var(--ink)';
    return `<path d="M${f1(t.a[0])} ${f1(t.a[1])}L${f1(t.a[0])} ${f1(ly+6)}" stroke="${col}" stroke-width="${t.focus?1.5:1}"${t.ghost?' stroke-dasharray="3 2"':''} fill="none"/><circle cx="${f1(t.a[0])}" cy="${f1(t.a[1])}" r="2.5" fill="${col}"/><text x="${f1(t.a[0]+6)}" y="${f1(ly)}" font-family="var(--mono)" font-size="${fs}" font-weight="500" fill="${tc}">${esc(t.l)}</text>`; }).join('');
}
function fit(svg){ try{ const bb=svg.getBBox(); if(bb.width) svg.setAttribute('viewBox',`${f1(bb.x-8)} ${f1(bb.y-8)} ${f1(bb.width+16)} ${f1(bb.height+16)}`); }catch(_){} }

/* ---------- live API ---------- */
const README_Q = [
  'What is the sign convention of SQLite FTS5 bm25() scores?',   // README.md:81
  'What is the Basel III minimum CET1 capital ratio?'            // README.md:84
];
class ApiError extends Error { constructor(msg, status){ super(msg); this.status = status; } }
async function api(path, opts = {}) {
  let res;
  try {
    res = await fetch(path, { headers: { 'Content-Type': 'application/json' }, ...opts });
  } catch (e) {
    if (e.name === 'AbortError') throw e;
    throw new ApiError('Network error: the server did not answer.', 0);
  }
  let body = null;
  try { body = await res.json(); } catch (_) { /* non-JSON */ }
  if (!res.ok) {
    let detail = body && body.detail;
    if (Array.isArray(detail)) detail = detail.map(d => `${(d.loc || []).slice(1).join('.')}: ${d.msg}`).join('; ');
    throw new ApiError(`${res.status} ${res.statusText}${detail ? ' · ' + detail : ''}`, res.status);
  }
  return body;
}
const queryApi = (payload, signal) => api('/v1/query', { method: 'POST', body: JSON.stringify(payload), signal });

/* ---------- health ---------- */
let health = { status: 'loading', data: null };
async function loadHealth() {
  try {
    health = { status: 'ok', data: await api('/health') };
    $('#health').className = 'status ok';
    $('#healthText').textContent = `${health.data.documents} docs · ${health.data.chunks} chunks · FTS5 ${health.data.fts5_ready ? 'ready' : 'off'}`;
  } catch (e) {
    health = { status: 'error', data: null, err: e.message };
    $('#health').className = 'status bad';
    $('#healthText').textContent = '/health unreachable';
  }
  if (route === 'home') drawModel();
  if (route === 'evidence') renderEvidence();
}

/* ---------- home: live verdicts ---------- */
let verdict = 'answer';
const home = { answer: { status: 'idle' }, abstain: { status: 'idle' } };
async function loadVerdict(v) {
  const slot = home[v];
  if (slot.status === 'loading' || slot.status === 'ok') return;
  home[v] = { status: 'loading' };
  if (verdict === v) { drawReadout(); drawModel(); }
  try {
    const data = await queryApi({ query: README_Q[v === 'answer' ? 0 : 1], top_k: 5, abstention_threshold: 0.32, mode: 'local' });
    home[v] = { status: 'ok', data };
  } catch (e) {
    home[v] = { status: 'error', err: e.message };
  }
  if (verdict === v && route === 'home') { drawReadout(); drawModel(); }
}
const PARTS = () => {
  const h = health.data, cur = home[verdict];
  let out = '…';
  if (cur.status === 'ok') out = cur.data.abstained ? 'ABSTAINED' : `${cur.data.claims.filter(c => c.supported).length}/${cur.data.claims.length} claims on spans`;
  else if (cur.status === 'error') out = '— · request failed';
  return [
    { n: '01', k: 'corpus', l: 'Corpus', v: h ? `${h.documents} docs · ${h.chunks} chunks` : (health.status === 'error' ? '— · /health failed' : '…') },
    { n: '02', k: 'chunk', l: 'HeadingChunker', v: '800 chars, 120 overlap' },
    { n: '03', k: 'index', l: 'HybridIndex', v: 'FTS5 BM25 + dense cosine' },
    { n: '04', k: 'rrf', l: 'RRF + reranker', v: 'k = 60, six features' },
    { n: '05', k: 'ver', l: 'CitationVerifier', v: 'abstains below 0.32', focus: true },
    { n: '06', k: 'out', l: 'Verdict', v: out },
    { n: '—', k: 'ghost', l: 'live-api synthesis', v: 'ghost · no recorded eval in repo' }
  ];
};
function drawModel() {
  const fig = $('#modelFig'); if (!fig || !fig.clientWidth) return;
  const I = Iso(250, 250), anchors = bench(I, verdict);
  const narrow = fig.clientWidth < 600, sc = Math.max(.3, fig.clientWidth / 860);
  const fs = narrow ? Math.min(30, 14 / sc) : Math.max(13, Math.min(17, 13 / sc));
  const X = [], parts = PARTS();
  const order = ['corpus', 'chunk', 'index', 'rrf', 'ver', 'out', 'ghost'];
  const y0 = Math.min(...order.map(k => anchors[k][1])) - (narrow ? 40 : 70 * fs / 13), step = narrow ? Math.max(42, fs * 1.4) : 44 * fs / 13;
  order.forEach((k, i) => {
    const pt = parts.find(q => q.k === k), a = anchors[k], gh = k === 'ghost', ly = gh ? Math.min(y0 + i * step, a[1] - (narrow ? 30 : 44 * fs / 13)) : y0 + i * step;
    const col = pt.focus ? 'var(--rust)' : gh ? 'var(--ctl)' : 'var(--muted)';
    const tc = pt.focus ? 'var(--rust)' : gh ? 'var(--muted)' : 'var(--ink)';
    X.push(`<path d="M${f1(a[0])} ${f1(a[1])}L${f1(a[0])} ${f1(ly + 6)}" stroke="${col}" stroke-width="${pt.focus ? 1.5 : 1}"${gh ? ' stroke-dasharray="3 2"' : ''} fill="none"/><circle cx="${f1(a[0])}" cy="${f1(a[1])}" r="2.5" fill="${col}"/>`);
    if (narrow) X.push(`<text x="${f1(a[0])}" y="${f1(ly)}" text-anchor="middle" font-family="var(--mono)" font-size="${f1(fs)}" font-weight="500" fill="${tc}">${pt.n}</text>`);
    else X.push(`<text x="${f1(a[0] + 6)}" y="${f1(ly)}" font-family="var(--mono)" font-size="${f1(fs)}" font-weight="500" fill="${tc}">${pt.n}  ${esc(pt.l)}</text><text x="${f1(a[0] + 6)}" y="${f1(ly + 18 * fs / 13)}" font-family="${gh ? 'var(--mono)' : 'var(--sans)'}" font-size="${f1((gh ? 12 : 14) * fs / 13)}" fill="var(--muted)">${esc(pt.v)}</text>`);
  });
  fig.innerHTML = `<svg viewBox="0 0 10 10" role="img" aria-label="Scale model of the VeriCite pipeline: corpus, chunker, hybrid index, rank fusion, citation verifier in focus, and the verdict. A dashed ghost marks live-api synthesis, which has no recorded eval."><g class="${fig.dataset.drop ? 'drop' : ''}">${I.S.join('')}</g>${X.join('')}</svg>`;
  fit(fig.querySelector('svg'));
  fig.dataset.drop = '';
  $('#legend').innerHTML = parts.map(q => `<li class="${q.focus ? 'focus' : ''}"><b>${q.n}</b><span><strong>${esc(q.l)}</strong> <span class="muted">· ${esc(q.v)}</span></span></li>`).join('');
}
function drawReadout() {
  const cur = home[verdict], q = README_Q[verdict === 'answer' ? 0 : 1], el = $('#readout');
  if (cur.status === 'idle' || cur.status === 'loading') {
    el.innerHTML = `<div class="ro-sk"><p class="mono small muted" role="status">POST /v1/query · ${esc(q)}</p><div class="sk" style="height:36px;width:40%"></div><div class="sk" style="width:90%"></div><div class="sk" style="width:70%"></div></div>`;
    return;
  }
  if (cur.status === 'error') {
    el.innerHTML = `<div class="ro-sk"><p class="err" style="margin:0 0 10px">${esc(cur.err)}</p><button class="btn solid" type="button" id="roRetry">Retry</button></div>`;
    $('#roRetry').onclick = () => { home[verdict] = { status: 'idle' }; loadVerdict(verdict); };
    return;
  }
  const r = cur.data, c0 = r.claims.find(c => c.provenance);
  el.innerHTML = `<div class="big mono" style="font-family:var(--serif)">${r.confidence.toFixed(4)}</div>
   <dt>query</dt><dd>${esc(r.query)}</dd>
   <dt>verdict</dt><dd>${r.abstained ? '<span style="color:var(--rust)">ABSTAINED</span>' : 'ANSWERED · ' + r.claims.filter(c => c.supported).length + '/' + r.claims.length + ' claims verified'}</dd>
   <dt>${r.abstained ? 'reason' : 'first span'}</dt><dd>${r.abstained ? esc(r.abstention_reason || '') : c0 ? esc(c0.provenance.doc_id) + ' [' + c0.provenance.start_char + ':' + c0.provenance.end_char + ']' : '—'}</dd>
   <dt>source</dt><dd>live · POST /v1/query · ${esc(r.mode)} · ${r.latency_ms} ms</dd>`;
}
function setVerdict(v) {
  verdict = v;
  $('#tAns').setAttribute('aria-pressed', v === 'answer'); $('#tAbs').setAttribute('aria-pressed', v !== 'answer');
  $('#modelFig').dataset.drop = '1';
  drawModel(); drawReadout(); loadVerdict(v);
}
$('#tAns').onclick = () => setVerdict('answer'); $('#tAbs').onclick = () => setVerdict('abstain');
const roM = new ResizeObserver(() => { if (route === 'home') drawModel(); }); roM.observe($('#modelFig'));

/* ---------- evidence ---------- */
let evalRun = { status: 'idle' };
const pct = v => (v == null ? '—' : Number(v).toFixed(4));
const EV = [
  ['Recall@5', '0.9722', r => pct(r.recall_at_k), '≥ 0.85', 'README.md:48 · models.py:126 · ci.yml:38'],
  ['MRR', '1.0000', r => pct(r.mrr), '≥ 0.70', 'README.md:49 · models.py:127 · ci.yml:39'],
  ['nDCG@5', '0.9785', r => pct(r.ndcg_at_5), '≥ 0.75', 'README.md:50 · models.py:128 · ci.yml:40'],
  ['Citation precision', '0.9537', r => pct(r.citation_precision), '≥ 0.85', 'README.md:51 · models.py:129 · ci.yml:41'],
  ['Abstention accuracy', '1.0000', r => pct(r.abstention_accuracy), '≥ 0.85', 'README.md:52 · models.py:130 · ci.yml:42'],
  ['Unanswerable abstain rate', '1.0000', r => pct(r.unanswerable_abstention_rate), '—', 'README.md:53'],
  ['False abstain rate', '0.0000', r => pct(r.false_abstention_rate), '—', 'README.md:54'],
  ['Eval suite cases', '24 (18 + 6)', r => `${r.total_cases} (${r.answerable_cases} + ${r.unanswerable_cases})`, '—', 'eval_gate.py:25–176 · README.md:44'],
  ['Multi-hop Recall@5', '0.9167', r => pct(r.category_breakdown?.multi_hop?.recall_at_k), '—', 'README.md:62'],
  ['Semantic citation precision', '0.8611', r => pct(r.category_breakdown?.semantic?.citation_precision), '—', 'README.md:61'],
  ['Documents / chunks', '12 / 69', 'health', '—', 'README.md:44 · GET /health'],
  ['RRF constant k', '60', null, '—', 'index.py:363'],
  ['Candidates per retriever', 'max(20, top_k × 4)', null, '—', 'index.py:365'],
  ['Chunk window / overlap', '800 / 120 chars', null, '—', 'chunker.py:35'],
  ['Dense vector', '256 hash + ≤64 SVD', null, '—', 'embeddings.py:101'],
  ['Abstention threshold', '0.32', null, '—', 'verifier.py:336 · models.py:74'],
  ['Overall confidence', '0.55 retrieval + 0.45 support', null, '—', 'verifier.py:393'],
  ['live-api mode metrics', '—', 'ghost', '—', 'ghost · no live-api eval output committed']
];
function renderEvidence() {
  const r = evalRun.status === 'ok' ? evalRun.data : null;
  $('#evTable tbody').innerHTML = EV.map(row => {
    const [name, readme, live, gate, src] = row;
    let lv = '—', ev = 'sourced', evt = 'quoted from code';
    if (live === 'ghost') { ev = 'unknown'; evt = 'unknown · not wired'; }
    else if (live === 'health') {
      lv = health.data ? `${health.data.documents} / ${health.data.chunks}` : (health.status === 'error' ? 'failed' : '…');
      if (health.data) { ev = 'measured'; evt = lv === readme ? 'live, matches README' : 'live, differs from README'; }
    } else if (typeof live === 'function') {
      if (r) { lv = live(r); ev = 'measured'; evt = lv === readme ? 'live, matches README' : 'live, differs from README'; }
      else { evt = 'README · run the gate for live'; lv = evalRun.status === 'loading' ? '…' : '—'; }
    }
    return `<tr><td data-l="Figure">${esc(name)}</td><td class="num" data-l="README / code">${esc(readme)}</td><td class="num" data-l="Live">${esc(lv)}</td><td class="num" data-l="Gate">${esc(gate)}</td><td data-l="Evidence"><span class="ev ${ev}">${esc(evt)}</span></td><td class="srcc" data-l="Source">${esc(src)}</td></tr>`;
  }).join('');
  const note = $('#evalNote'), btn = $('#runEval');
  btn.disabled = evalRun.status === 'loading';
  btn.textContent = evalRun.status === 'error' ? 'Retry eval gate' : 'Run eval gate now';
  if (evalRun.status === 'loading') note.textContent = 'Running GET /v1/eval… (24 cases)';
  else if (evalRun.status === 'error') { note.innerHTML = `<span class="err">${esc(evalRun.err)}</span>`; }
  else if (r) note.textContent = `Gate ${r.passed ? 'PASS' : 'FAIL'} · mode ${r.mode} · ${r.total_cases} cases${r.failures.length ? ' · ' + r.failures.join('; ') : ''}`;
  else note.textContent = 'Not run yet · GET /v1/eval takes a few seconds';
}
$('#runEval').onclick = async () => {
  evalRun = { status: 'loading' }; renderEvidence();
  try { evalRun = { status: 'ok', data: await api('/v1/eval') }; }
  catch (e) { evalRun = { status: 'error', err: e.message }; }
  renderEvidence();
};

/* ---------- how it works ---------- */
const STEPS = [
  {n:'01',t:'Chunk by heading, keep the offsets',d:'HeadingChunker splits each Markdown file under its heading breadcrumb (H1 > H2 > H3) into windows of up to 800 characters with 120 characters of overlap. Every chunk stores start_char, end_char and a SHA-256 of its text, and the code guarantees source[start_char:end_char] == chunk.text.',s:'chunker.py:35 · README.md:34',draw:I=>I.box(0,0,0,70,90,46,{sx:5})},
  {n:'02',t:'Index twice: words and vectors',d:'HybridIndex writes chunks to an SQLite FTS5 table (porter unicode61) for BM25, and to dense vectors: 256 signed hashed features plus up to 64 SVD components fitted on the corpus, with no network needed.',s:'embeddings.py:101 · README.md:19–20',draw:I=>{I.box(0,0,0,100,90,10,{});I.cyl(28,45,10,17,44,{rings:4});I.cyl(72,45,10,17,44,{rings:4});}},
  {n:'03',t:'Fuse the two rankings',d:'Each side returns max(20, top_k × 4) candidates. Reciprocal Rank Fusion adds 1 / (60 + rank) from each list, so a BM25 score and a cosine never have to share a scale.',s:'index.py:363–396',draw:I=>I.box(0,0,0,60,90,38,{ty:3})},
  {n:'04',t:'Rerank on six features',d:'Final score = 0.30 RRF + 0.22 dense + 0.16 BM25 + 0.18 query coverage + 0.08 phrase match + 0.06 heading alignment. The top_k chunks survive (default 5).',s:'index.py:406–411 · models.py:73',draw:I=>I.box(0,0,0,60,90,38,{ty:6})},
  {n:'05',t:'Verify each claim, or abstain',d:'Grounding confidence = 0.40 union coverage + 0.25 top-1 coverage + 0.20 BM25 strength + 0.15 dense. Below 0.32, or with no query-term grounding, the answer is “ABSTAINED: insufficient grounded evidence”. Otherwise each sentence is aligned to a sub-span with its own offsets and SHA-256; if under half the claims hold, it abstains anyway.',s:'verifier.py:210–223, 336, 395',focus:true,draw:I=>I.box(0,0,0,80,90,60,{focus:true,sz:2})}
];
$('#steps').innerHTML = STEPS.map(s=>{const I=Iso(110,70);s.draw(I);return `<div class="step ${s.focus?'focus':''}"><svg viewBox="0 0 230 190" aria-hidden="true">${I.S.join('')}</svg><div><h3><span class="n">${s.n}</span>${esc(s.t)}</h3><p>${esc(s.d)}</p><p class="src">${esc(s.s)}</p></div></div>`}).join('');


/* ---------- catches ---------- */
const CATCH = [
  ['Abstention: “calibrated” → “threshold-based”','The README now says the grounding confidence is a fixed, hand-set blend (0.40 / 0.25 / 0.20 / 0.15) against a 0.32 cut, not statistically calibrated.','README.md:7, 28, 37 · verifier.py:210–213, 336'],
  ['Eval suite: “locked holdout” → fixed suite','The README now notes the local embedder\'s hand-written concept map shares vocabulary with some of the 24 queries, so semantic scores may be optimistic.','README.md:38, 44 · embeddings.py:32–54 · eval_gate.py:58, 65, 108'],
  ['Abstained responses: citation_precision 1.0 documented','The README now states that an abstained /v1/query response makes no claims and reports 1.0. The eval gate computes its own metric, so the gate figures are unaffected.','README.md:104 · verifier.py:353, 370 · eval_gate.py:280–287']
];
$('#catches').innerHTML = CATCH.map(c=>`<div class="catch"><h3>${esc(c[0])}</h3><p>${esc(c[1])}</p><p class="src">${esc(c[2])}</p></div>`).join('');

/* ---------- deck ---------- */
const mini = (fn,vb='0 0 300 230',ox=140,oy=80) => {const I=Iso(ox,oy);fn(I);return `<svg viewBox="${vb}" aria-hidden="true">${I.S.join('')}</svg>`;};
const SL = [
  `<div><p class="mono small muted">VeriCite RAG · 1/5</p><h2>A RAG engine that <i>shows its work.</i></h2><p class="muted">Corpus, heading chunker, hybrid index, rank fusion, then the citation verifier: the one part allowed to say no.</p><p class="cap">FIG. 3 — The full bench. Generic; not to scale. Rust: CitationVerifier.</p></div>${(()=>{const I=Iso(250,250);const a=bench(I,'answer',true);return `<svg class="fit" viewBox="0 0 10 10" role="img" aria-label="The full VeriCite bench model with the citation verifier in rust">${I.S.join('')}${stair([{a:a.corpus,l:'01 corpus'},{a:a.chunk,l:'02 chunker'},{a:a.index,l:'03 index'},{a:a.rrf,l:'04 RRF'},{a:a.ver,l:'05 verifier',focus:true},{a:a.out,l:'06 verdict'}],22)}</svg>`;})()}`,
  `<div><p class="mono small muted">The problem · 2/5</p><h2>A cited answer <i>can cite nothing.</i></h2><p class="muted">Retrieval can surface a plausible chunk that doesn't hold the claim. VeriCite aligns each sentence to a character span; a claim with no span is unsupported, and if fewer than half hold, the answer becomes ABSTAINED. <span class="src">verifier.py:381, 395</span></p><p class="cap">FIG. 4 — One answer, three claims, one ghost citation. Generic; not to scale. Rust: the claim with no span.</p></div>${(()=>{const I=Iso(200,160);I.plate(-20,-20,420,130);let o;for(let i=0;i<3;i++)o=I.box(0,10+i*2,i*7,60,72,4,{});const c1=I.box(120,0,0,50,90,30,{sz:2}).top,c2=I.box(210,0,0,50,90,30,{sz:2}).top,g=I.box(300,0,0,50,90,30,{ghost:true}).top;return `<svg class="fit" viewBox="0 0 10 10" role="img" aria-label="An answer sheet whose first two claims land on source chunks and whose third points at a hatched ghost with no span">${I.S.join('')}${stair([{a:o.top,l:'answer · 3 claims'},{a:c1,l:'claim 1 → span'},{a:c2,l:'claim 2 → span'},{a:g,l:'claim 3 → — no span',focus:true}],17)}</svg>`;})()}`,
  `<div><p class="mono small muted">Provenance · 3/5</p><h2>Every claim lands on <i>a character range.</i></h2><p class="muted">Each verified claim carries doc_id, start_char, end_char and the SHA-256 of that exact sub-span. Run any question in the Workbench to see them. <span class="src">verifier.py:163 · models.py:10–17</span></p></div><div><div class="k">0.9537</div><p class="mono small muted">citation precision on the eval suite · README.md:51</p></div>`,
  `<div class="dark-inner"><p class="mono small muted">Abstention · 4/5</p><h2>Out of corpus, <i>it says no.</i></h2><p class="muted">Out-of-corpus questions fall under the grounding guardrails and return “ABSTAINED: insufficient grounded evidence”. All 6 unanswerable eval cases abstain. <span class="src">verifier.py:218–223</span></p></div><div><div class="k">6/6</div><p class="mono small muted">unanswerable cases abstained · README.md:53</p></div>`,
  `<div><p class="mono small muted">CI gate · 5/5</p><h2>Five gates, <i>all passing.</i></h2><p class="muted">Recall@5 0.9722 · MRR 1.0000 · nDCG@5 0.9785 · citation precision 0.9537 · abstention accuracy 1.0000. <span class="src">README.md:48–52</span></p></div><div>${['Recall@5|0.9722|0.85','MRR|1.0000|0.70','nDCG@5|0.9785|0.75','Citation prec.|0.9537|0.85','Abstention acc.|1.0000|0.85'].map(r=>{const[a,v,g]=r.split('|');return `<div style="display:grid;grid-template-columns:8.5em 1fr 4em;gap:10px;align-items:center;margin:8px 0"><span class="mono small">${a}</span><span style="position:relative;height:14px;border-bottom:1px solid currentColor"><span style="position:absolute;left:0;top:0;bottom:0;width:${v*100}%;background:currentColor"></span><span style="position:absolute;left:${g*100}%;top:-4px;bottom:-4px;border-left:1.5px dashed var(--rust)"></span></span><span class="mono small">${v}</span></div>`}).join('')}<p class="mono small muted">dashed tick = gate threshold</p></div>`
];
$('#deck').innerHTML = SL.map((s,i)=>`<section class="slide ${i===3?'dark':''}" aria-label="Slide ${i+1} of 5">${s}</section>`).join('');
let slide=0; const deck=$('#deck');
const go = i => { deck.querySelectorAll('svg.fit').forEach(fit); slide=Math.max(0,Math.min(4,i)); deck.children[slide].scrollIntoView({behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'auto':'smooth',block:'nearest',inline:'start'}); $('#dn').textContent=(slide+1)+' / 5'; };
$('#dPrev').onclick=()=>go(slide-1); $('#dNext').onclick=()=>go(slide+1);
deck.addEventListener('scroll',()=>{ const i=Math.round(deck.scrollLeft/deck.clientWidth); if(i!==slide){slide=i;$('#dn').textContent=(slide+1)+' / 5';} },{passive:true});
document.addEventListener('keydown',e=>{ if(route!=='deck'||/INPUT|TEXTAREA/.test(e.target.tagName)) return; if(e.key==='ArrowRight'){e.preventDefault();go(slide+1);} if(e.key==='ArrowLeft'){e.preventDefault();go(slide-1);} });


/* ---------- workbench: real request states ---------- */
let wb = { status: 'empty' }, lastPayload = null, inflight = null, lastAnswer = null;
async function runQuery(payload) {
  lastPayload = payload;
  if (inflight) inflight.abort();
  const ctl = new AbortController(); inflight = ctl;
  wb = { status: 'loading', payload }; renderOut();
  if (innerWidth < 820) $('#out').scrollIntoView({ block: 'start', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
  try {
    const data = await queryApi(payload, ctl.signal);
    if (inflight !== ctl) return;
    wb = { status: 'populated', data }; lastAnswer = data;
  } catch (e) {
    if (e.name === 'AbortError') return;
    wb = { status: 'error', err: e.message };
  } finally {
    if (inflight === ctl) inflight = null;
  }
  renderOut();
}
function renderOut() {
  const o = $('#out');
  if (wb.status === 'empty') {
    o.innerHTML = `<h3>No query yet</h3><p class="muted">Type a question or pick a README example. The answer comes back with every claim tied to a character span, or as an abstention.</p><div class="ghostbox" style="margin-top:18px"><div class="v">—</div><p class="small mono muted" style="margin:4px 0 0">confidence · nothing measured yet</p></div>`;
    return;
  }
  if (wb.status === 'loading') {
    o.innerHTML = `<p class="mono small muted" role="status">POST /v1/query · searching FTS5 + dense, fusing, verifying…</p><div class="sk" style="width:92%"></div><div class="sk" style="width:80%"></div><div class="sk" style="width:86%"></div><div class="sk" style="height:90px;margin-top:22px"></div><div class="sk" style="height:120px"></div>`;
    return;
  }
  if (wb.status === 'error') {
    o.innerHTML = `<h3 class="err">The query didn't come back</h3><p>${esc(wb.err)}</p><button class="btn solid" type="button" id="retry">Retry</button>`;
    // Retry re-sends the form as it stands now, so a corrected value is picked up.
    $('#retry').onclick = () => ($('#q').value.trim() ? $('#qform').requestSubmit() : runQuery(lastPayload));
    $('#retry').focus();
    return;
  }
  const r = wb.data;
  const claims = r.claims.map((c, i) => `<tr><td data-l="#" class="num">${i + 1}</td><td data-l="Claim">${md(c.claim)}</td><td data-l="Verified" class="num">${c.supported ? 'yes' : '<span class="err">no</span>'} · ${c.support_score.toFixed(2)}</td><td data-l="Span" class="srcc">${c.provenance ? `${esc(c.provenance.doc_id)}<br>[${c.provenance.start_char}:${c.provenance.end_char}] · ${esc(c.provenance.sha256.slice(0, 12))}…` : '— · no span'}</td></tr>`).join('');
  const ret = r.retrieved.map((x, i) => `<tr><td data-l="Rank" class="num">${i + 1}</td><td data-l="Section">${esc(x.chunk.section.split(' > ').pop())}<br><span class="src">${esc(x.chunk.chunk_id)}</span></td><td data-l="Lex rank" class="num">${x.lexical_rank ?? '—'}</td><td data-l="Dense rank" class="num">${x.dense_rank ?? '—'}</td><td data-l="BM25" class="num">${x.bm25_score.toFixed(2)}</td><td data-l="Rerank" class="num">${x.rerank_score.toFixed(4)}</td></tr>`).join('');
  o.innerHTML = `<div class="row" style="justify-content:space-between"><span class="mono small muted">${esc(r.query)}</span><span class="stamp ${r.abstained ? 'rust' : ''}">${r.abstained ? 'ABSTAINED' : 'VERIFIED'}</span></div>
   <p class="ans">${md(r.answer)}</p>
   ${r.abstained ? `<p class="mono small">reason: ${esc(r.abstention_reason || '')}</p>` : ''}
   <p class="mono small">confidence <b id="conf">${r.confidence.toFixed(4)}</b> · ${r.claims.length ? 'citation precision ' + r.citation_precision.toFixed(4) : 'no claims made'} · ${r.latency_ms} ms · ${esc(r.mode)}</p>
   ${r.claims.length ? `<h3 style="margin-top:18px">Claims → spans</h3><div class="scroll"><table class="stack" id="claimsT"><thead><tr><th>#</th><th>Claim</th><th>Verified</th><th>Span</th></tr></thead><tbody>${claims}</tbody></table></div>` : ''}
   <h3 style="margin-top:18px">Retrieved chunks</h3>${r.retrieved.length ? `<div class="scroll"><table class="stack"><thead><tr><th>#</th><th>Section</th><th>Lex</th><th>Dense</th><th>BM25</th><th>Rerank</th></tr></thead><tbody>${ret}</tbody></table></div>` : '<p class="muted">None.</p>'}`;
}
const num = (id) => { const v = $(id).value.trim(); return v === '' ? NaN : Number(v); };
$('#qform').addEventListener('submit', e => {
  e.preventDefault();
  const q = $('#q').value.trim();
  if (!q) { $('#q').focus(); return; }
  // Values go to the API as typed: the server validates them (models.py:72-75) and its 422 becomes the error state.
  runQuery({ query: q, top_k: num('#topk'), abstention_threshold: num('#thr'), mode: $('#mode').value });
});
document.querySelectorAll('[data-p]').forEach(b => b.onclick = () => { $('#q').value = README_Q[+b.dataset.p]; $('#qform').requestSubmit(); });
$('#iform').addEventListener('submit', async e => {
  e.preventDefault();
  const out = $('#ingestOut'), btn = $('#ingestBtn');
  const doc_id = $('#docId').value.trim(), content = $('#docContent').value, title = $('#docTitle').value.trim();
  if (!doc_id || !content.trim()) { out.innerHTML = '<span class="err">Provide both doc_id and content.</span>'; return; }
  btn.disabled = true; out.textContent = 'POST /v1/ingest…';
  try {
    const d = await api('/v1/ingest', { method: 'POST', body: JSON.stringify({ doc_id, content, ...(title ? { title } : {}) }) });
    out.textContent = `Indexed ${d.chunks_indexed} chunks for “${d.doc_id}” · sha256 ${d.doc_sha256.slice(0, 12)}… · ${d.total_documents} docs / ${d.total_chunks} chunks total.`;
    loadHealth();
  } catch (err) { out.innerHTML = `<span class="err">${esc(err.message)}</span>`; }
  finally { btn.disabled = false; }
});

/* ---------- test: checked against what the API last returned ---------- */
const TASKS = [
  { q: 'On Home, switch the model to “Abstains”. What confidence does the readout show?', ok: v => home.abstain.status === 'ok' && v === home.abstain.data.confidence.toFixed(4) },
  { q: 'In the Workbench, run the README example about the FTS5 sign convention. What is the start_char of claim 1\'s span?', ok: v => !!(lastAnswer && lastAnswer.claims[0]?.provenance && v === String(lastAnswer.claims[0].provenance.start_char)) },
  { q: 'In the Workbench, set “abstain below” to 2 and run any question. The server refuses it. What is the label on the button that tries again?', ok: v => v === 'retry' },
  { q: 'On Evidence, which file and line holds the RRF constant k = 60?', ok: v => v === 'index.py:363' || v === 'index.py 363' },
  { q: 'Open the Deck and move to the last slide with the arrow keys. How many gates does its headline say are passing?', ok: v => v === '5' || v === 'five' }
];
$('#tests').innerHTML = TASKS.map((t, i) => `<div class="task"><span class="n">T${i + 1}</span><div><label for="t${i}" style="font:16px/1.5 var(--sans);margin-bottom:8px">${esc(t.q)}</label><div class="row"><input type="text" id="t${i}" autocomplete="off" style="max-width:280px"><button class="btn" type="button" data-t="${i}">Check</button></div></div><span class="res" id="r${i}" aria-live="polite">not tried</span></div>`).join('');
const passed = new Set();
document.querySelectorAll('[data-t]').forEach(b => b.onclick = () => {
  const i = +b.dataset.t, v = $('#t' + i).value.trim().toLowerCase().replace(/\s+/g, ' ');
  const ok = TASKS[i].ok(v), r = $('#r' + i);
  r.textContent = ok ? 'pass' : 'not yet'; r.className = 'res ' + (ok ? 'ok' : 'no');
  ok ? passed.add(i) : passed.delete(i);
  $('#score').textContent = passed.size + ' of 5 passed';
});
$('#tests').addEventListener('submit', e => e.preventDefault());

/* ---------- router: real links, hash routes ---------- */
const PAGES = ['home', 'how', 'evidence', 'app', 'deck', 'test'];
function nav() {
  const h = (location.hash || '#home').slice(1) || 'home';
  route = PAGES.includes(h) ? h : '404';
  document.querySelectorAll('[data-page]').forEach(s => s.hidden = s.dataset.page !== route);
  document.querySelectorAll('nav.links a').forEach(a => { if (a.getAttribute('href') === '#' + route) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current'); });
  $('#nav').classList.remove('open'); $('#menuBtn').setAttribute('aria-expanded', 'false');
  if (route === 'home') { drawModel(); drawReadout(); loadVerdict(verdict); }
  if (route === 'app') renderOut();
  if (route === 'evidence') renderEvidence();
  if (route === 'deck') setTimeout(() => go(slide), 0);
  window.scrollTo(0, 0);
}
$('#menuBtn').onclick = () => { const o = $('#nav').classList.toggle('open'); $('#menuBtn').setAttribute('aria-expanded', o); };
window.addEventListener('hashchange', nav);
document.addEventListener('click', e => {
  const a = e.target.closest('a[href^="#"]');
  if (!a || e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
  e.preventDefault();
  const h = a.getAttribute('href').slice(1);
  try { if (location.hash.slice(1) !== h) history.pushState(null, '', '#' + h); } catch (_) { /* sandboxed */ }
  nav();
  if (route !== 'home') $('#main').focus({ preventScroll: true });
});
window.addEventListener('popstate', nav);
nav();
loadHealth();
}
