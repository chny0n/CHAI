// CHAI web tool for the IOP-Compass main model (2026-12-02). All computation happens in server_iop.py with the
// paper's own code; this page only draws what the server returns.
const $ = (id) => document.getElementById(id);
const canvas = $('raw-canvas');
const ctx = canvas.getContext('2d');
const COL = { green: '#1e9e4a', red: '#dc2828', gray: '#5a5f69', orange: '#eb8200', blue: '#2896eb',
              yellow: '#ffe11e', white: '#ffffff', black: '#000000', label: '#46eb64' };

let files = [], idx = 0, img = null, objUrl = null;
const cache = {};  // key -> {status, data|error}

const val = (name) => (document.querySelector(`input[name="${name}"]:checked`) || {}).value;
const model = () => val('model');
const key = (f) => [f.name, model(), model() === 'main' ? val('input') : '-', $('fold-select').value].join('|');

// ---------------- files ----------------
const openFiles = (list) => {
    files = Array.from(list).filter(f => /\.(png|jpe?g)$/i.test(f.name))
        .sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
    $('file-status').textContent = files.length ? `Loaded ${files.length} images.` : 'No PNG/JPG images found.';
    idx = 0;
    if (files.length) show(0);
};
$('folder-input').addEventListener('change', e => openFiles(e.target.files));
$('files-input').addEventListener('change', e => openFiles(e.target.files));

const show = (i) => {
    idx = i; const f = files[i];
    if (objUrl) URL.revokeObjectURL(objUrl);
    objUrl = URL.createObjectURL(f);
    const im = new Image();
    im.onload = () => { img = im; $('current-slice').textContent = `Image: ${i + 1}/${files.length}`;
                        $('file-name').textContent = `File: ${f.name}`; run(); };
    im.src = objUrl;
};

$('canvas-container').addEventListener('wheel', (e) => {
    if (!files.length) return;
    e.preventDefault();
    show((idx + (e.deltaY > 0 ? 1 : files.length - 1)) % files.length);
}, { passive: false });

// ---------------- server ----------------
const run = () => {
    if (!img) return;
    const f = files[idx], k = key(f);
    if (cache[k]) { render(); return; }
    cache[k] = { status: 'loading' };
    render();
    const fd = new FormData();
    fd.append('image', f); fd.append('image_name', f.name); fd.append('fold', $('fold-select').value);
    let url = '/api/main';
    if (model() === 'main') fd.append('input', val('input'));
    else { url = '/api/compare'; fd.append('model', model()); }
    fetch(url, { method: 'POST', body: fd }).then(r => r.json())
        .then(d => { cache[k] = d.success ? { status: 'done', data: d } : { status: 'error', error: d.error }; render(); })
        .catch(err => { cache[k] = { status: 'error', error: String(err) }; render(); });
};

// ---------------- drawing helpers ----------------
let S = 1;     // line/font scale for the current image
let DISP = 1;  // image pixels per on-screen pixel (the canvas is shrunk to fit the window)
const BOX_PX = 7;   // bounding-box line width ON SCREEN (user setting 2026-12-02), same for every image size;
                    // duplicates are NOT drawn thicker
const box = (b, col, w = 3, dash = null) => {
    // w = 3 -> BOX_PX screen px, whatever the image resolution
    ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = BOX_PX * w / 3 * DISP; if (dash) ctx.setLineDash(dash.map(v => v * S));
    ctx.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]); ctx.restore();
};
const tag = (x, y, txt, col, size = 30, inside = false) => {
    ctx.save(); ctx.font = `bold ${size * S}px "Segoe UI", Arial, sans-serif`;
    const w = ctx.measureText(txt).width, h = size * S, p = 4 * S;
    let ty = inside ? y + p : y - h - 2 * p;
    if (ty < 0) ty = y + p;
    ctx.fillStyle = COL.white; ctx.fillRect(x, ty, w + 2 * p, h + 2 * p);
    ctx.fillStyle = col; ctx.textBaseline = 'top'; ctx.fillText(txt, x + p, ty + p * 1.3); ctx.restore();
};
const dot = (x, y, r, fill, rim = COL.black) => {
    ctx.beginPath(); ctx.arc(x, y, r * S, 0, 2 * Math.PI); ctx.fillStyle = fill; ctx.fill();
    ctx.lineWidth = 1.5 * S; ctx.strokeStyle = rim; ctx.stroke();
};
const line = (pts, col, w = 3) => {
    ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = w * S; ctx.beginPath();
    pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.stroke(); ctx.restore();
};
const poly = (pts, fill, stroke) => {
    ctx.save(); ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    ctx.fillStyle = fill; ctx.fill(); ctx.strokeStyle = stroke; ctx.lineWidth = 2 * S; ctx.stroke(); ctx.restore();
};
const banner = (txt) => {
    // 2026-12-02: 46 -> 64 so the label stays readable in the Fig. 1 thumbnail (bottom-left, as before).
    ctx.save(); ctx.font = `bold ${64 * S}px "Segoe UI", Arial, sans-serif`;
    const w = ctx.measureText(txt).width, p = 12 * S, h = 64 * S;
    ctx.fillStyle = COL.black; ctx.fillRect(p, canvas.height - h - 3 * p, w + 2 * p, h + 2 * p);
    ctx.fillStyle = COL.label; ctx.textBaseline = 'top'; ctx.fillText(txt, 2 * p, canvas.height - h - 2 * p); ctx.restore();
};
// green = correct, red = wrong; a detection with no matching ground-truth tooth (false positive) is wrong too.
// Blue only when the image has no ground truth at all or "Color by ground truth" is off.
// AIHub labels teeth 1-6 only and misses some of them: any detection with no matching ground-truth tooth
// cannot be scored -> gray (IOP-Compass labels every tooth, so there it stays a red false positive).
const colorFor = (pred, gt, dgt) => {
    if (!$('show-gt').checked || !dgt) return COL.blue;
    if (gt !== null && gt !== undefined) return pred === gt ? COL.green : COL.red;
    return dgt.labeled_digits === 6 ? COL.gray : COL.red;
};

// ---------------- render ----------------
const render = () => {
    if (!img) return;
    canvas.width = img.naturalWidth; canvas.height = img.naturalHeight;
    S = Math.max(canvas.width, canvas.height) / 1000;
    DISP = canvas.width / Math.max(1, canvas.getBoundingClientRect().width || canvas.width);
    ctx.drawImage(img, 0, 0);
    const c = cache[key(files[idx])] || { status: 'none' };
    document.querySelectorAll('.main-only').forEach(el => { el.style.display = model() === 'main' ? '' : 'none'; });
    $('analysis-status').textContent = c.status === 'loading' ? ' Running...' : c.status === 'error' ? ' Error' : c.status === 'done' ? ' Done' : '';
    if (c.status === 'error') { $('summary').textContent = c.error; $('missing').textContent = ''; $('result-list').innerHTML = ''; return; }
    if (c.status !== 'done') { $('summary').textContent = ''; $('result-list').innerHTML = ''; return; }
    const d = c.data;
    $('run-info').textContent = `fold ${d.fold} · ${d.fold_source}` + (d.jaw ? ` · jaw ${d.jaw}` : '') + (d.jaw_gt ? ` (GT ${d.jaw_gt})` : '');
    if (model() === 'main') renderMain(d); else renderCompare(d);
};

const renderMain = (d) => {
    const viz = val('viz'), dec = val('decoder'), T = d.teeth;
    $('roi-label').textContent = `Proposed · ${d.input === 'gt' ? 'GT crops + jaw' : 'detection'} · ${viz}`;
    if (viz === 'seg') {
        d.detections.forEach((det, i) => {
            if (!det.kept && !$('show-dropped').checked) return;
            poly(det.poly, det.kept ? 'rgba(80,220,80,0.35)' : 'rgba(220,80,80,0.30)', det.kept ? '#3cd23c' : '#dc5050');
        });
    } else if (viz === 'jaw') {
        if (d.parabola && T.length) {
            const [a, b, cc] = d.parabola, xs = T.map(t => t.centroid[0]), ys = T.map(t => t.centroid[1]);
            const mx = xs.reduce((s, v) => s + v, 0) / xs.length, my = ys.reduce((s, v) => s + v, 0) / ys.length;
            line([[0, my], [canvas.width, my]], COL.blue, 1.5); dot(mx, my, 5, COL.blue, COL.blue);
            const pts = []; for (let x = 0; x <= canvas.width; x += canvas.width / 300) { const y = a * x * x + b * x + cc; if (y >= 0 && y <= canvas.height) pts.push([x, y]); }
            line(pts, COL.blue, 3);
            T.forEach(t => dot(t.centroid[0], t.centroid[1], 9, COL.yellow));
            banner(`${a > 0 ? 'UPPER' : 'LOWER'}  (a = ${a.toExponential(2).replace('e-', 'e-').replace('e+', 'e')})`);
        }
    } else if (viz === 'order') {
        const pts = d.order.map(i => T[i].centroid);
        line(pts, COL.blue, 3);
        d.order.forEach((i, r) => { dot(T[i].centroid[0], T[i].centroid[1], 8, COL.yellow); tag(T[i].centroid[0] + 8 * S, T[i].centroid[1] - 8 * S, String(r + 1), COL.black, 64); });  // 24 -> 64 for Fig. 1
    } else if (viz === 'crop') {
        T.forEach(t => box(t.crop_box, COL.yellow, 3, [10, 6]));
    } else if (viz === 'gap') {
        T.forEach(t => box(t.box, COL.gray, 5));  // 2 -> 5 for Fig. 1
        d.pairs.forEach(p => {
            const A = T[p.a].centroid, B = T[p.b].centroid, hit = p.g >= 1;
            line([A, B], hit ? COL.orange : 'rgba(200,200,200,0.8)', hit ? 6 : 2);
            if (hit) tag((A[0] + B[0]) / 2 + 8 * S, (A[1] + B[1]) / 2, `g = ${p.g === 2 ? '2+' : p.g}`, COL.orange, 64, true);  // 26 -> 64 for Fig. 1
        });
    } else {  // numbers
        const preds = T.map(t => t.pred[dec]);
        const dup = new Set(preds.filter((p, i) => preds.indexOf(p) !== i));
        T.forEach((t, i) => {
            const col = colorFor(preds[i], t.gt, d.gt);
            box(t.box, col, 3);
            tag(t.box[0], t.box[1], String(preds[i]), col, 46);  // 34 -> 46 for Fig. 1
        });
        if (d.gt && $('show-gt').checked && d.input !== 'gt') {  // ground-truth teeth with no matched detection
            const seen = new Set(T.map(t => t.gt).filter(g => g));
            d.gt.fdis.forEach((f, i) => { if (!seen.has(f)) { box(d.gt.boxes[i], COL.red, 3, [12, 8]); tag(d.gt.boxes[i][0], d.gt.boxes[i][3] + 46 * S, `${f} missed`, COL.red, 22, true); } });
        }
        if ($('show-dropped').checked) d.detections.filter(x => !x.kept).forEach(x => box(x.box, COL.gray, 2, [6, 6]));
    }
    // sidebar
    const names = { raw: 'Argmax', hung: 'Hungarian', ordered: 'Ordered', gap: `Ordered + gap (w = ${d.w})` };
    $('summary').innerHTML = d.summary
        ? Object.keys(names).map(n => `<div>${n === dec ? '<b>' : ''}${names[n]}: ${d.summary[n].correct}/${d.summary[n].n_gt}` +
            `${d.summary[n].exact ? ' · exact' : ''}${n === dec ? '</b>' : ''}</div>`).join('') + `<div>false positives: ${d.summary.n_fp}</div>`
        : (d.note || 'no ground truth for this image');
    $('missing').textContent = d.gt && d.gt.missing_1to6.length ? `MISSING (1–6): ${d.gt.missing_1to6.map(n => '#' + n).join(', ')}` : '';
    const rows = d.order.map((i, r) => {
        const t = T[i], p = t.pred[dec], cls = !d.gt ? '' : (p === t.gt ? 'ok' : 'bad');
        const probs = t.top3.map(([f, q], j) => `<span class="${j === 0 ? 'top' : ''}">${f}: ${(q * 100).toFixed(1)}%</span>`).join('');
        return `<div class="iop-row"><span class="idx">${r + 1}</span><span class="fdi ${cls}">${p}</span>` +
               `<span class="idx">GT ${t.gt ?? '–'}</span><span class="probs">${probs}</span></div>`;
    }).join('');
    const pairs = d.pairs.map(p => `<div class="iop-pair ${p.g >= 1 ? 'g1' : ''}">${T[p.a].gt ?? '?'}–${T[p.b].gt ?? '?'}: ` +
        `g=0 ${(p.probs[0] * 100).toFixed(1)}% · g=1 ${(p.probs[1] * 100).toFixed(1)}% · g=2+ ${(p.probs[2] * 100).toFixed(1)}%</div>`).join('');
    $('result-list').innerHTML = `<div class="iop-subhead">Teeth in arch order (decoder: ${names[dec]})</div>${rows}` +
                                 `<div class="iop-subhead">Pair model, consecutive teeth</div>${pairs}`;
};

const renderCompare = (d) => {
    const NAMES = { ghorbani: 'Ghorbani et al.', yoon: 'Yoon et al.', nguyen: 'Nguyen et al. (SegmentAnyTooth, re-trained)' };
    $('roi-label').textContent = `${NAMES[model()]} · fold ${d.fold}`;
    const preds = d.detections.map(x => x.fdi);
    const dup = new Set(preds.filter((p, i) => preds.indexOf(p) !== i));
    d.detections.forEach(x => { const col = colorFor(x.fdi, x.gt, d.gt); box(x.box, col, 3); tag(x.box[0], x.box[1], String(x.fdi), col, 34); });
    $('summary').innerHTML = d.summary ? `<div>${d.summary.correct}/${d.summary.n_gt}${d.summary.exact ? ' · exact' : ''}</div>` +
        `<div>false positives: ${d.summary.n_fp}</div><div>duplicated: ${d.summary.duplicated.join(', ') || 'none'}</div>` : 'no ground truth for this image';
    $('missing').textContent = '';
    $('result-list').innerHTML = d.detections.map((x, i) => `<div class="iop-row"><span class="idx">${i + 1}</span>` +
        `<span class="fdi ${!d.gt ? '' : (x.fdi === x.gt ? 'ok' : 'bad')}">${x.fdi}</span><span class="idx">${x.gt == null && d.gt ? 'false positive' : 'GT ' + (x.gt ?? '–')}</span>` +
        `<span class="probs">conf ${(x.conf * 100).toFixed(1)}%</span></div>`).join('');
};

// ---------------- controls ----------------
document.querySelectorAll('input[name="model"], input[name="input"]').forEach(r => r.addEventListener('change', run));
$('fold-select').addEventListener('change', run);
document.querySelectorAll('input[name="viz"], input[name="decoder"], #show-gt, #show-dropped').forEach(r => r.addEventListener('change', render));
window.addEventListener('resize', () => render());  // keep the on-screen line width at BOX_PX when the window changes
$('export-btn').addEventListener('click', () => {
    if (!img) return;
    const a = document.createElement('a');
    const stem = files[idx].name.replace(/\.[^.]+$/, '');
    a.download = `${stem}_${model()}_${model() === 'main' ? val('input') + '_' + val('viz') + '_' + val('decoder') : 'pred'}.png`;
    a.href = canvas.toDataURL('image/png'); a.click();
});
const applyMode = (dark) => { document.body.classList.toggle('light-mode', !dark); try { localStorage.setItem('iopDark', dark ? '1' : '0'); } catch (e) {} };
$('dark-mode').addEventListener('change', () => applyMode($('dark-mode').checked));
try { if (localStorage.getItem('iopDark') === '0') { $('dark-mode').checked = false; applyMode(false); } } catch (e) {}
