import datetime
import os
import csv
import json
import argparse
import numpy as np
from pathlib import Path

# Projekt-Root: zuerst Umgebungsvariablen prüfen, sonst zwei Ebenen oberhalb dieser Datei
from pathlib import Path
import os

import importlib.resources as pkg_resources
import simulation_charging_profile_current.data.processed as data_pkg

# Package root = Ordner, in dem diese Datei liegt
PKG_ROOT = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('ROOT') or os.environ.get('PROJECT_ROOT') or Path(__file__).resolve().parent.parent).resolve()
# data liegt im Package: simulation_charging_profile_current/data
DATA_DIR = Path(os.environ.get("DATA_DIR") or (PKG_ROOT / "data"))

# raw/ und processed/ innerhalb des data-Ordners
DATA_RAW_DIR = Path(os.environ.get("DATA_RAW_DIR") or (DATA_DIR / "raw"))
DATA_PROC_DIR = Path(os.environ.get("DATA_PROC_DIR") or (DATA_DIR / "processed"))

# Falls raw/ oder processed/ nicht existieren → fallback auf data/
if not DATA_RAW_DIR.exists():
    DATA_RAW_DIR = DATA_DIR

if not DATA_PROC_DIR.exists():
    DATA_PROC_DIR = DATA_DIR

from .simulation_ramp_up import Simulation_RU
from .simulation_ramp_down import Simulation_RD
from .simulation_stagnant_old import Simulation_SP, prepare_stagnant_stats
from utils.helpers import *
from .simulation_stagnant import Simulation_SP2



def _last_vector(sample_like):
    arr = np.asarray(sample_like)
    if arr.ndim == 3 and arr.shape[-1] == 3:
        return arr[0, -1, :]
    if arr.ndim == 2 and arr.shape[-1] == 3:
        return arr[-1, :]
    if isinstance(sample_like, list) and len(sample_like) > 0:
        return _last_vector(sample_like[0])
    raise ValueError("Unsupported sample shape for boundary extraction")


def _first_vector(sample_like):
    arr = np.asarray(sample_like)
    if arr.ndim == 3 and arr.shape[-1] == 3:
        return arr[0, 0, :]
    if arr.ndim == 2 and arr.shape[-1] == 3:
        return arr[0, :]
    if isinstance(sample_like, list) and len(sample_like) > 0:
        return _first_vector(sample_like[0])
    raise ValueError("Unsupported sample shape for boundary extraction")


def _to_2d_first(sample_like):
    arr = np.asarray(sample_like)
    if arr.ndim == 3 and arr.shape[-1] == 3:
        return arr[0]
    if arr.ndim == 2 and arr.shape[-1] == 3:
        return arr
    if isinstance(sample_like, list) and len(sample_like) > 0:
        return _to_2d_first(sample_like[0])
    raise ValueError("Unsupported sample shape for 2D conversion")


def _stagnant_from_interpolated(source_path=str(DATA_RAW_DIR / 'stagnantphase_data.pkl'), target_levels=None):
    try:
        data = load_data(source_path)
        df = getattr(getattr(data, 'anaInitiator'), 'stagnant_phs').data
    except Exception as e:
        raise RuntimeError(f"Failed to read stagnant phases from {source_path}: {e}")

    target = np.asarray(target_levels).reshape(3,) if target_levels is not None else None
    best_arr = None
    best_dist = None
    for _, row in df.iterrows():
        ip = row.get('interpolated_phase_data', None)
        if ip is None:
            continue
        cols = [c for c in ip.columns if c in ('current_l1', 'current_l2', 'current_l3')]
        if len(cols) < 3:
            alt_map = {
                'current_l1': next((c for c in ip.columns if 'current' in c.lower() and 'l1' in c.lower()), None),
                'current_l2': next((c for c in ip.columns if 'current' in c.lower() and 'l2' in c.lower()), None),
                'current_l3': next((c for c in ip.columns if 'current' in c.lower() and 'l3' in c.lower()), None),
            }
            if all(alt_map.values()):
                cols = [alt_map['current_l1'], alt_map['current_l2'], alt_map['current_l3']]
            else:
                continue
        try:
            arr = ip[cols].to_numpy(dtype=float)
            if arr.shape[0] < 2:
                continue
            if target is not None:
                dist = float(np.linalg.norm(arr[0, :3] - target))
            else:
                dist = float(np.linalg.norm(arr[0, :3]))
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_arr = arr[:, :3]
        except Exception:
            continue

    if best_arr is None:
        raise RuntimeError("No suitable interpolated stagnant segment found")

    # Align first value to target for continuity by applying a constant offset
    if target is not None:
        delta = target - best_arr[0, :3]
        aligned = best_arr[:, :3] + delta
    else:
        aligned = best_arr[:, :3]
    return aligned


def _ensure_stagnant_stats():
    sp_stats_path = pkg_resources.files(data_pkg) / "simulation_stagnant_data.pkl"
    if not sp_stats_path.exists():
        print(f"Warning: could not prepare stagnant stats")


def _nearest_start_clusters(stats_by_cluster: dict, start_vec, top_k: int = 5):
    v = np.asarray(start_vec).reshape(3,)
    items = []
    for key, stats in stats_by_cluster.items():
        center = None
        try:
            if 'min_2sigma' in stats and 'max_2sigma' in stats:
                a = np.asarray(stats['min_2sigma']).reshape(3,)
                b = np.asarray(stats['max_2sigma']).reshape(3,)
                center = (a + b) / 2.0
            elif 'mean' in stats:
                center = np.asarray(stats['mean']).reshape(3,)
        except Exception:
            center = None
        if center is None:
            continue
        d = float(np.linalg.norm(center - v))
        items.append((d, key))
    items.sort(key=lambda x: x[0])
    return [k for _, k in items[:top_k]] if items else None


def _write_headers_if_needed(summary_path: str, detailed_path: str):
    if not os.path.exists(summary_path):
        with open(summary_path, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['index', 'cont_ru_sp_norm', 'cont_sp_rd_norm', 'sp_duration', 'sp_std_mean', 'sp_rel_slope_mean'])
    if not os.path.exists(detailed_path):
        with open(detailed_path, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            headers = ['index']
            headers += [f'ru_last_{i+1}' for i in range(3)]
            headers += [f'sp_first_{i+1}' for i in range(3)]
            headers += [f'sp_last_{i+1}' for i in range(3)]
            headers += [f'rd_first_{i+1}' for i in range(3)]
            w.writerow(headers)


def _append_metrics(idx: int, summary_path: str, detailed_path: str,
                    ru_last: np.ndarray, sp_first: np.ndarray, sp_last: np.ndarray,
                    rd_first: np.ndarray, sp_arr_2d: np.ndarray):
    ru_last = np.asarray(ru_last).reshape(3,)
    sp_first = np.asarray(sp_first).reshape(3,)
    sp_last = np.asarray(sp_last).reshape(3,)
    rd_first = np.asarray(rd_first).reshape(3,)
    arr = np.asarray(sp_arr_2d)
    if arr.ndim != 2 or arr.shape[1] != 3:
        arr = arr.reshape(-1, 3)
    cont_ru_sp = float(np.linalg.norm(ru_last - sp_first))
    cont_sp_rd = float(np.linalg.norm(sp_last - rd_first))
    sp_duration = int(arr.shape[0])
    sp_std_mean = float(np.nanmean(np.nanstd(arr, axis=0)))
    with np.errstate(divide='ignore', invalid='ignore'):
        rng = np.nanmax(arr, axis=0) - np.nanmin(arr, axis=0)
        scale = np.maximum(np.abs(np.nanmean(arr, axis=0)), 1.0)
        rel_slope = np.where(scale > 0, rng / scale, 0.0)
    sp_rel_slope_mean = float(np.nanmean(rel_slope))
    with open(summary_path, 'a', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow([idx, cont_ru_sp, cont_sp_rd, sp_duration, sp_std_mean, sp_rel_slope_mean])
    with open(detailed_path, 'a', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow([idx] + ru_last.tolist() + sp_first.tolist() + sp_last.tolist() + rd_first.tolist())


def _build_viewer(summary_path: str, index_html: str):
    rows = []
    try:
        with open(summary_path, newline='', encoding='utf-8') as cf:
            rdr = csv.DictReader(cf)
            rows = list(rdr)
    except Exception:
        rows = []

    safe_rows = []
    for r in rows:
        try:
            safe_rows.append({
                'index': int(r.get('index', '0')),
                'cont_ru_sp_norm': float(r.get('cont_ru_sp_norm') or '0'),
                'cont_sp_rd_norm': float(r.get('cont_sp_rd_norm') or '0'),
                'sp_duration': int(r.get('sp_duration') or '0'),
                'sp_std_mean': float(r.get('sp_std_mean') or '0'),
                'sp_rel_slope_mean': float(r.get('sp_rel_slope_mean') or '0'),
            })
        except Exception:
            continue

    os.makedirs(os.path.dirname(index_html), exist_ok=True)
    with open(index_html, 'w', encoding='utf-8') as f:
        f.write('<!doctype html>\n')
        f.write('<html lang="en">\n')
        f.write('<head>\n')
        f.write('<meta charset="utf-8">\n')
        f.write('<meta name="viewport" content="width=device-width, initial-scale=1">\n')
        f.write('<link rel="icon" href="data:,">\n')
        f.write('<title>Charging Simulation — Results</title>\n')
        f.write('''<style>
:root{--bg:#0f1115;--card:#171923;--cardAlt:#1f2230;--text:#e6e6e6;--muted:#a0a4b3;--accent:#6aa9ff;--ok:#2ecc71;--warn:#f39c12;--bad:#e74c3c;--border:#2a2f45}
html,body{height:100%}
body{margin:0;padding:24px;font-family:Segoe UI,Inter,system-ui,Arial,sans-serif;background:var(--bg);color:var(--text)}
h1{margin:0 0 16px 0;font-size:20px;font-weight:600}
.sub{color:var(--muted);margin:0 0 20px 0;font-size:13px}
.toolbar{display:flex;flex-wrap:wrap;gap:12px;align-items:center;background:var(--card);border:1px solid var(--border);padding:12px;border-radius:10px;margin-bottom:18px}
.toolbar input,.toolbar select{background:var(--cardAlt);color:var(--text);border:1px solid var(--border);padding:6px 8px;border-radius:8px;font-size:13px;outline:none}
.toolbar .range{display:flex;gap:6px;align-items:center}
.toolbar label{font-size:12px;color:var(--muted)}
.btn{background:var(--cardAlt);border:1px solid var(--border);color:var(--text);padding:6px 10px;border-radius:8px;font-size:12px;cursor:pointer}
.btn:hover{filter:brightness(1.1)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:16px}
.card{background:var(--card);border:1px solid var(--border);border-radius:12px;overflow:hidden;display:flex;flex-direction:column}
.card .hero{background:var(--cardAlt);display:block;width:100%;aspect-ratio:16/9;object-fit:contain;border-bottom:1px solid var(--border);cursor:zoom-in}
.card .content{padding:12px}
.row{display:flex;align-items:center;justify-content:space-between;margin-bottom:8px}
.row .k{color:var(--muted);font-size:12px}
.row .v{font-family:ui-monospace,Consolas,monospace;font-size:13px}
.thumbs{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;margin-top:8px}
.thumbs img{width:100%;aspect-ratio:4/3;object-fit:contain;background:var(--cardAlt);border:1px solid var(--border);border-radius:6px;cursor:zoom-in}
.bad{color:var(--bad)} .ok{color:var(--ok)} .warn{color:var(--warn)} .muted{color:var(--muted)}
.footer{margin-top:18px;color:var(--muted);font-size:12px;text-align:center}
a{color:var(--accent);text-decoration:none} a:hover{text-decoration:underline}
#count{padding:4px 8px;background:var(--cardAlt);border:1px solid var(--border);border-radius:8px;font-size:12px}
#modal{position:fixed;inset:0;background:rgba(0,0,0,.75);display:none;align-items:center;justify-content:center;z-index:99}
#modal.open{display:flex}
#modal .box{max-width:90vw;max-height:90vh;background:var(--card);border:1px solid var(--border);border-radius:10px;overflow:hidden;box-shadow:0 10px 40px rgba(0,0,0,.5)}
#modal header{display:flex;align-items:center;justify-content:space-between;padding:8px 12px;border-bottom:1px solid var(--border)}
#modal header .title{font-size:13px;color:var(--muted)}
#modal button{background:transparent;border:1px solid var(--border);color:var(--text);border-radius:6px;padding:4px 8px;cursor:pointer}
#modal .stage{background:var(--cardAlt)}
#modal img{display:block;max-width:90vw;max-height:80vh;width:auto;height:auto}
@media (prefers-color-scheme: light){:root{--bg:#f5f7fb;--card:#ffffff;--cardAlt:#f3f5fa;--text:#0e1320;--muted:#57607b;--accent:#2f6feb;--border:#e3e8f5;--ok:#1c7c4c;--warn:#9a6b05;--bad:#b2342e}}
</style>''')
        f.write('\n</head>\n')
        f.write('<body>\n')
        f.write('<h1>Charging Simulation — Results</h1>\n')
        f.write('<p class="sub">Interactive viewer for generated sequences. Use filters to focus on continuity or duration. Images hide automatically if missing.</p>\n')
        f.write('''<div class="toolbar">
    <div class="range"><label for="idx">Index</label><input id="idx" type="text" placeholder="e.g. 0,1,5 or 0-10"/></div>
    <div class="range"><label>cont_ru_sp ≤</label><input id="ruSpMax" type="number" step="0.01" placeholder="auto"/></div>
    <div class="range"><label>cont_sp_rd ≤</label><input id="spRdMax" type="number" step="0.01" placeholder="auto"/></div>
    <div class="range"><label>SP duration ≥</label><input id="spMin" type="number" step="1" placeholder="0"/></div>
    <div class="range"><label>Sort</label><select id="sort">
        <option value="index">Index</option>
        <option value="cont_ru_sp_norm">cont_ru_sp</option>
        <option value="cont_sp_rd_norm">cont_sp_rd</option>
        <option value="sp_duration">SP duration</option>
    </select></div>
    <div class="range"><label>Order</label><select id="order"><option value="asc">Asc</option><option value="desc">Desc</option></select></div>
    <div class="range"><button class="btn" id="reset">Reset</button></div>
    <div class="range"><button class="btn" id="export">Export CSV</button></div>
    <div class="range"><span id="count" class="muted"></span></div>
</div>''')
        f.write('<script>window.__DATA__ = ' + json.dumps(safe_rows) + ';</script>\n')
        f.write('<div id="grid" class="grid"></div>\n')
        f.write('<div id="modal"><div class="box"><header><span class="title"></span><div><button id="prev">◀</button> <button id="next">▶</button> <button id="close">Esc</button></div></header><div class="stage"><img alt="preview"></div></div></div>')
        f.write('<script>\n')
        f.write(r'''
const $ = (s, r=document) => r.querySelector(s);
const $$ = (s, r=document) => Array.from(r.querySelectorAll(s));
const fmt = (n) => (n===null||n===undefined||Number.isNaN(n)) ? '-' : (typeof n==='number' ? n.toFixed(n%1===0?0:3) : String(n));
const data = (window.__DATA__||[]).slice();
const kinds = ['combined','ru','sp','rd'];
let state = { sort:'index', order:'asc', ruSpMax:null, spRdMax:null, spMin:0, idx:[] };

function saveState(){ try{ localStorage.setItem('viewerState', JSON.stringify(state)); }catch(_){} }
function loadState(){ try{ const s=JSON.parse(localStorage.getItem('viewerState')||'null'); if(s) state=Object.assign(state,s);}catch(_){} }

function applyStateToInputs(){
    $('#idx').value = state.idx.join(',');
    $('#ruSpMax').value = state.ruSpMax??'';
    $('#spRdMax').value = state.spRdMax??'';
    $('#spMin').value = state.spMin||0;
    $('#sort').value = state.sort; $('#order').value = state.order;
}

function parseIdx(s){
    if(!s) return [];
    const parts = s.split(/\s*,\s*/).filter(Boolean);
    const out = new Set();
    for(const p of parts){
        if(p.includes('-')){
            const [a,b] = p.split('-').map(x=>parseInt(x,10));
            if(Number.isFinite(a)&&Number.isFinite(b)){
                const lo=Math.min(a,b), hi=Math.max(a,b);
                for(let i=lo;i<=hi;i++) out.add(i);
            }
        } else { const v=parseInt(p,10); if(Number.isFinite(v)) out.add(v); }
    }
    return Array.from(out).sort((a,b)=>a-b);
}

function meets(x){
    if(state.idx.length && !state.idx.includes(x.index)) return false;
    if(state.ruSpMax!=null && x.cont_ru_sp_norm>state.ruSpMax) return false;
    if(state.spRdMax!=null && x.cont_sp_rd_norm>state.spRdMax) return false;
    if(state.spMin && x.sp_duration < state.spMin) return false;
    return true;
}

function sortData(arr){
    const k=state.sort; const dir=state.order==='desc'?-1:1;
    return arr.slice().sort((a,b)=>{
        const av=a[k], bv=b[k];
        if(av==bv) return dir*(a.index-b.index);
        return dir*((av>bv)-(av<bv));
    });
}

function kindToSrc(kind, idx){
    return kind==='combined' ? `combined_sequence_${idx}.png` :
                 kind==='ru' ? `ramp_up_${idx}.png` :
                 kind==='sp' ? `stagnant_${idx}.png` : `ramp_down_${idx}.png`;
}

function img(kind, idx){
    const src = kindToSrc(kind, idx);
    const cls = kind==='combined' ? 'hero' : 'thumb';
    return `<img class="${cls}" data-kind="${kind}" data-index="${idx}" src="${src}" alt="${kind}_${idx}" onerror="this.onerror=null;this.style.display='none'">`;
}

function card(x){
    return `
<div class="card">${img('combined',x.index)}<div class="content">
    <div class="row"><div class="k">#</div><div class="v">${x.index}</div></div>
    <div class="row"><div class="k">cont_ru_sp</div><div title="L2 norm of RU→SP boundary" class="v ${x.cont_ru_sp_norm===0?'ok':(x.cont_ru_sp_norm<0.2?'warn':'bad')}">${fmt(x.cont_ru_sp_norm)}</div></div>
    <div class="row"><div class="k">cont_sp_rd</div><div title="L2 norm of SP→RD boundary" class="v ${x.cont_sp_rd_norm===0?'ok':(x.cont_sp_rd_norm<0.2?'warn':'bad')}">${fmt(x.cont_sp_rd_norm)}</div></div>
    <div class="row"><div class="k">SP duration</div><div class="v">${fmt(x.sp_duration)}</div></div>
    <div class="row"><div class="k">SP std mean</div><div class="v muted">${fmt(x.sp_std_mean)}</div></div>
    <div class="row"><div class="k">SP rel slope</div><div class="v muted">${fmt(x.sp_rel_slope_mean)}</div></div>
    <div class="thumbs">${img('ru',x.index)}${img('sp',x.index)}${img('rd',x.index)}</div>
</div></div>`;
}

function getFilteredSorted(){ let arr=data.filter(meets); return sortData(arr); }

function render(){
    const grid=$('#grid'); if(!grid) return;
    const arr=getFilteredSorted();
    grid.innerHTML = arr.map(card).join('');
    const count = `${arr.length} of ${data.length}`; $('#count').textContent = count;
}

function read(){
    state.idx = parseIdx($('#idx').value);
    const a=$('#ruSpMax').value.trim(); state.ruSpMax=a?parseFloat(a):null;
    const b=$('#spRdMax').value.trim(); state.spRdMax=b?parseFloat(b):null;
    const c=$('#spMin').value.trim(); state.spMin=c?parseInt(c,10):0;
    state.sort=$('#sort').value; state.order=$('#order').value;
}

function sync(){ read(); saveState(); render(); updateURL(); }

function resetFilters(){ state={ sort:'index', order:'asc', ruSpMax:null, spRdMax:null, spMin:0, idx:[] }; applyStateToInputs(); sync(); }

function exportCSV(){
    const rows=getFilteredSorted();
    const header=['index','cont_ru_sp_norm','cont_sp_rd_norm','sp_duration','sp_std_mean','sp_rel_slope_mean'];
    const lines=[header.join(',')].concat(rows.map(r=>header.map(k=>r[k]).join(',')));
    const blob=new Blob([lines.join('\n')],{type:'text/csv'});
    const a=document.createElement('a'); a.href=URL.createObjectURL(blob); a.download='filtered_summary.csv'; a.click(); URL.revokeObjectURL(a.href);
}

// Modal viewer
let modal={el:$('#modal'), img:$('#modal img'), title:$('#modal .title'), idx:null, kind:'combined'};
function openModal(idx, kind='combined'){ modal.idx=idx; modal.kind=kind; updateModal(); modal.el.classList.add('open'); }
function closeModal(){ modal.el.classList.remove('open'); }
function updateModal(){
    const src = kindToSrc(modal.kind, modal.idx);
    modal.img.src = src; modal.title.textContent = `${modal.kind} #${modal.idx}`;
}
function nextKind(dir){
    const kinds=['combined','ru','sp','rd'];
    const i=kinds.indexOf(modal.kind); const j=(i+dir+kinds.length)%kinds.length; modal.kind=kinds[j]; updateModal();
}

// URL sync
function updateURL(){
    const params=new URLSearchParams();
    if(state.idx.length) params.set('idx', state.idx.join(','));
    if(state.ruSpMax!=null) params.set('ruSpMax', state.ruSpMax);
    if(state.spRdMax!=null) params.set('spRdMax', state.spRdMax);
    if(state.spMin) params.set('spMin', state.spMin);
    if(state.sort!=='index') params.set('sort', state.sort);
    if(state.order!=='asc') params.set('order', state.order);
    const q=params.toString(); history.replaceState(null,'', q?`?${q}`:location.pathname);
}
function loadFromURL(){
    const u=new URLSearchParams(location.search);
    if(u.has('idx')) state.idx=parseIdx(u.get('idx'));
    if(u.has('ruSpMax')) state.ruSpMax=parseFloat(u.get('ruSpMax'));
    if(u.has('spRdMax')) state.spRdMax=parseFloat(u.get('spRdMax'));
    if(u.has('spMin')) state.spMin=parseInt(u.get('spMin'),10)||0;
    if(u.has('sort')) state.sort=u.get('sort');
    if(u.has('order')) state.order=u.get('order');
}

// Events
document.addEventListener('click', (e)=>{
    const t=e.target;
    if(t.matches('#export')) exportCSV();
    if(t.matches('#reset')) resetFilters();
    if(t.matches('.hero, .thumb')){
        const idx=parseInt(t.getAttribute('data-index'),10); const kind=t.getAttribute('data-kind')||'combined';
        if(Number.isFinite(idx)) openModal(idx, kind);
    }
    if(t.matches('#close')) closeModal();
    if(t===modal.el) closeModal(); // click outside
    if(t.matches('#prev')) nextKind(-1);
    if(t.matches('#next')) nextKind(1);
});

document.addEventListener('keydown',(e)=>{
    if(!$('#modal').classList.contains('open')) return;
    if(e.key==='Escape') closeModal();
    if(e.key==='ArrowLeft') nextKind(-1);
    if(e.key==='ArrowRight') nextKind(1);
});

document.querySelectorAll('.toolbar input, .toolbar select').forEach(n=>n.addEventListener('input', sync));

// Init
loadState(); loadFromURL(); applyStateToInputs(); sync();
''')
        f.write('\n</script>')
        f.write('<div class="footer">Made with love for quick offline viewing — open in your browser. Data from <code>summary.csv</code>.</div>\n')
        f.write('</body>\n')
        f.write('</html>\n')


def simulation(num_sequences: int = 1, fault_probs=None):
    print(f"DEBUG: entering simulation() with num_sequences={num_sequences}")
    if fault_probs is None:
        fault_probs = {
            0: 0.97,  # kein Fehler
            1: 0.02,  # fluctuation
            2: 0.005,  # long fluctuation
            3: 0.002,  # async1
            4: 0.002,  # async2
            5: 0.001,  # total phase loss
        }
    fault_names = {
            0: "normal",
            1: "fluctuation",
            2: "long_fluctuation",
            3: "asynchronous_1",
            4: "asynchronous_2",
        }


    # Load models
    sim_ru = Simulation_RU( str(pkg_resources.files(data_pkg) / "simulation_model_data.pkl"))
    sim_ru.summary()
    sim_ru.print_stats_final_values_by_cluster()

    # Ensure stagnant stats exist on disk, but also preload into memory to avoid repeated heavy loads
    _ensure_stagnant_stats()
    sp_stats_path = str(pkg_resources.files(data_pkg) / "processed/simulation_stagnant_data.pkl")
    sp_stats = None
    try:
        if sp_stats_path.exists():
            sp_stats = load_data(str(sp_stats_path))
        else:
            # Try to prepare from raw source and then load
            try:
                prepare_stagnant_stats(str(pkg_resources.files(data_pkg) / "stagnantphase_data.pkl"), save_to=str(sp_stats_path))
            except Exception:
                pass
            if sp_stats_path.exists():
                sp_stats = load_data(str(sp_stats_path))
    except Exception:
        sp_stats = None

    # Pass preloaded stats dict to Simulation_SP so it doesn't re-open files later
    sim_sp = Simulation_SP(stats=sp_stats, stats_path=str(sp_stats_path))
    sim_sp.summary()

    sim_rd = Simulation_RD(str(pkg_resources.files(data_pkg) / "simulation_model_data_rd.pkl"))
    sim_rd.summary()
    sim_rd.print_stats_start_values_by_cluster()

    # Initialize optional heavy stagnant generator (Simulation_SP2) once to avoid re-loading inside the loop
    # Allow skipping the heavy SP2 initialization for fast tests by setting SKIP_SP2_INIT=1
    if os.environ.get('SKIP_SP2_INIT', '').lower() in ('1', 'true', 'yes'):
        print('SKIP_SP2_INIT set — skipping Simulation_SP2 initialization')
        sp2_gen = None
    else:

        try:
            # Default to files placed in project ROOT/data/model_files/ (can be overridden via env vars)
            from pathlib import Path

            model_files_dir = pkg_resources.files(data_pkg) / "../model_files"

            def get_path(env_var, default_path):
                return Path(os.environ.get(env_var, str(default_path))).resolve()

            model_ckpt = get_path('STAGNANT_MODEL_CKPT', model_files_dir / 'marked_neural_hawkes_bias15_total.pt')
            model_cfg = get_path('STAGNANT_MODEL_CFG', model_files_dir / 'nhp_config_marked_bias15_total.json')
            seq_len_file = get_path('STAGNANT_SEQ_LENGTH_FILE', model_files_dir / 'sequence_lengths.npy')
            cluster_info_file = get_path('STAGNANT_CLUSTER_INFO_FILE', model_files_dir / 'cluster_info.pkl')


            sp2_gen = Simulation_SP2(
                model_ckpt=str(model_ckpt),
                model_cfg=str(model_cfg),
                seq_length_file=str(seq_len_file),
                cluster_info_file=str(cluster_info_file)
            )
            print("Successfully initialized Simulation_SP2 generator")
        except Exception as e:
            print(f"Skipping Simulation_SP2 initialization (will use legacy generator): {e}")
            sp2_gen = None


    # Outputs
    results_root = ROOT / 'results'
    results_root.mkdir(parents=True, exist_ok=True)
    # Per-run folder for artifacts (images + arrays)
    run_id = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    run_dir = results_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = str(run_dir / 'summary.csv')
    detailed_path = str(run_dir / 'summary_detailed.csv')
    run_summary_path = str(run_dir / 'summary.csv')
    run_detailed_path = str(run_dir / 'summary_detailed.csv')
    _write_headers_if_needed(run_summary_path, run_detailed_path)
    _write_headers_if_needed(str(results_root / 'summary.csv'), str(results_root / 'summary_detailed.csv'))

    # Generate sequences
    for i in range(max(0, int(num_sequences))):
        ramp_up = sim_ru.generate_simulated_ramp_up(n_samples=1)
        ru_last = _last_vector(ramp_up)
        fault_type = np.random.choice(
            list(fault_probs.keys()),
            p=list(fault_probs.values())
        )

        # Use pre-initialized SP2 generator if available, otherwise fallback to legacy sim_sp
        if sp2_gen is not None:
            try:
                sp2_gen.fault_type = fault_type
                print(
                    f"Sequence {i}: fault_type={fault_type}"
                )
                sample = sp2_gen.generate_continuous_sample(
                    duration_seconds=10000,
                    start_currents=ru_last,
                    block_duration_seconds=None
                )
                sample["fault_type"] = fault_type
                print(f"Successfully generated stagnant phase with Simulation_SP2 for sample #{i}")
                stagnant = np.asarray(sample.get('currents', sample.get('x_orig')))
                print(stagnant)
                sim_sp.plot_stagnant(
                    stagnant,
                    title=f"Stagnant Fault: {fault_names[fault_type]}",
                    save_path=str(
                        run_dir / f"fault_{fault_names[fault_type]}_{i}.png"
                    )
                )
                stagnant2 = np.asarray(sample.get('currents_clean', sample.get('x_orig')))

                sim_sp.plot_stagnant(
                    stagnant2,
                    title=f"Stagnant: {fault_names[fault_type]}",
                    save_path=str(
                        run_dir / f"without_fault_{fault_names[fault_type]}_{i}.png"
                    )
                )
                sim_sp.plot_stagnant(
                    stagnant2-stagnant,
                    title="FAULT DELTA",
                    save_path=str(
                        run_dir / f"fault_delta_{i}.png"
                    )
                )

            except Exception as e2:
                print(f"Simulation_SP2 failed for this sample, falling back to legacy generator: {e2}")
                stagnant = sim_sp.generate_stagnant(n_samples=1, levels=ru_last, lock_first=True)
        else:
            stagnant = sim_sp.generate_stagnant(n_samples=1, levels=ru_last, lock_first=True)

        st_last = _last_vector(stagnant)
        preferred = _nearest_start_clusters(sim_rd.stats_start_values_by_cluster, st_last, top_k=5)
        ramp_down = sim_rd.generate_simulated_ramp_down(start_values=st_last, n_samples=1, preferred_clusters=preferred, different_clusters=True)

        # Save plots
        sim_ru.plot_ramp_up(ramp_up, save_path=str(run_dir / f'ramp_up_{i}.png'))
        sim_sp.plot_stagnant(stagnant, save_path=str(run_dir / f'stagnant_{i}.png'))
        sim_rd.plot_ramp_down(ramp_down, save_path=str(run_dir / f'ramp_down_{i}.png'))

        # Combined plot
        parts = [_to_2d_first(ramp_up), _to_2d_first(stagnant), _to_2d_first(ramp_down)]
        concatenated = np.concatenate(parts, axis=0)
        sim_sp.plot_stagnant(
            concatenated,
            title=f"RampUp + Stagnant + RampDown #{i}" f"#{i} [{fault_names[fault_type]}]",
            save_path=str(run_dir / f'combined_sequence_{i}.png')
        )

        # Save arrays
        np.save(str(run_dir / f'ramp_up_{i}.npy'), np.asarray(ramp_up))
        np.save(str(run_dir / f'stagnant_{i}.npy'), np.asarray(stagnant))
        np.save(str(run_dir / f'ramp_down_{i}.npy'), np.asarray(ramp_down))
        np.save(
            str(run_dir / f'fault_type_{i}.npy'),
            np.array([fault_type])
        )

        # Metrics
        sp_first = _first_vector(stagnant)
        rd_first = _first_vector(ramp_down)
        sp_arr = _to_2d_first(stagnant)
        _append_metrics(i, str(results_root / 'summary.csv'), str(results_root / 'summary_detailed.csv'), ru_last, sp_first, st_last, rd_first, sp_arr)
        _append_metrics(i, run_summary_path, run_detailed_path, ru_last, sp_first, st_last, rd_first, sp_arr)

    # Viewer (points to latest run_dir by default using relative paths inside that folder)
    # Create a lightweight index.html inside the run folder that references shared summary.csv
    _build_viewer(run_summary_path, str(run_dir / 'index.html'))
    # Also update a top-level index.html that redirects to the latest run for convenience
    with open(str(results_root / 'index.html'), 'w', encoding='utf-8') as rf:
        rf.write(f"<meta http-equiv='refresh' content='0; url={run_id}/index.html'>")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate charging sequences (RampUp + Stagnant + RampDown)")
    parser.add_argument("-n", "--num-sequences", type=int, default=1, help="Number of sequences to generate. Use 0 to only rebuild viewer.")
    args = parser.parse_args()
    simulation(num_sequences=args.num_sequences)
