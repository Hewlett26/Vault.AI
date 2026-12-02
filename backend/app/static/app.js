'use strict';
/* Vault.AI UI — plain JS, no build step. Every piece of user/model text is inserted with textContent
   or sanitised through DOMPurify; nothing user-controlled is ever assigned to innerHTML unsanitised. */

const BASE = new URLSearchParams(location.search).get('api') || '';
const view = document.getElementById('view');
const ACCEPT = '.txt,.md,.markdown,.pdf,.docx,.csv,.json,.html,.htm,.py,.js,.ts,.tsx,.jsx,.java,.c,.h,.cpp,.hpp,.go,.rs,.rb,.php,.cs,.sh,.sql,.yaml,.yml,.toml,.css';
const DEFAULTS = { temperature: 0.2, top_k: 5, min_similarity: 0.25, max_context_tokens: 6000, max_output_tokens: 1500 };
let navToken = 0, cleanups = [];

/* ── helpers ─────────────────────────────────────────────────────────────── */
function h(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') e.className = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? '' : v);
  }
  for (const kid of kids.flat(Infinity)) {
    if (kid == null || kid === false) continue;
    e.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  }
  return e;
}
const fill = (el, ...kids) => el.replaceChildren(...kids.flat(Infinity).filter(k => k != null && k !== false)
  .map(k => k.nodeType ? k : document.createTextNode(String(k))));
class ApiError extends Error { constructor(m, code, status) { super(m); this.code = code; this.status = status; } }

async function api(path, { method = 'GET', json, form, signal } = {}) {
  const opt = { method, headers: {}, signal };
  if (json !== undefined) { opt.body = JSON.stringify(json); opt.headers['Content-Type'] = 'application/json'; }
  if (form) opt.body = form;
  let res;
  try { res = await fetch(BASE + '/api' + path, opt); }
  catch (e) { if (e.name === 'AbortError') throw e; throw new ApiError('Cannot reach the Vault.AI server. Is it still running?', 'network', 0); }
  if (res.status === 204) return null;
  let data = null; try { data = await res.json(); } catch { /* not json */ }
  if (!res.ok) throw new ApiError(data?.error?.message || `Request failed (${res.status})`, data?.error?.code, res.status);
  return data;
}
/* ── embedding self-test (runs automatically whenever the app opens) ─────── */
let embedderState = null, embedderCheck = null;
async function runEmbedderCheck() {
  embedderState = { status: 'checking' };
  refreshStatus();
  try {
    const r = await api('/embedder/check', { method: 'POST' });
    embedderState = { status: 'ready', model: r.model, dimension: r.dimension, seconds: r.seconds };
  } catch (e) {
    embedderState = { status: 'failed', message: e.message };
  }
  refreshStatus();
  return embedderState;
}
function checkEmbedderOnce(force = false) {
  if (force && embedderState?.status !== 'checking') embedderCheck = null;
  if (!embedderCheck) {
    const p = runEmbedderCheck();
    embedderCheck = p.then(s => {
      if (!force && s.status === 'failed') toast('Embedding model check failed: ' + s.message + ' Open Settings to retry.', 'bad');
      return s;
    });
  }
  return embedderCheck;
}

function toast(msg, kind) {
  const t = h('div', { class: 'toast ' + (kind || '') }, msg);
  document.getElementById('toasts').append(t);
  setTimeout(() => t.remove(), kind === 'bad' ? 7000 : 3500);
}
const fmtSize = n => n < 1024 ? n + ' B' : n < 1048576 ? (n / 1024).toFixed(1) + ' KB' : (n / 1048576).toFixed(1) + ' MB';

/* ── folder / file selection ─────────────────────────────────────────────── */
const SUPPORTED_EXT = new Set(ACCEPT.split(','));
const JUNK_DIRS = new Set(['node_modules', '__pycache__', '.git', '.venv', 'venv', '.obsidian', '.trash', 'dist', 'build', '.idea', '.vscode']);
const extOf = n => { const i = n.lastIndexOf('.'); return i <= 0 ? '' : n.slice(i).toLowerCase(); };
const isJunkDir = n => JUNK_DIRS.has(n) || n.startsWith('.');

/* items: [{file, path}] → what to upload and what to skip (with reasons) */
function classifyFiles(items, maxBytes) {
  const keep = [], skipped = { hidden: [], unsupported: [], empty: [], toobig: [] };
  for (const it of items) {
    const parts = it.path.split('/');
    if (parts.some(p => p.startsWith('.') || JUNK_DIRS.has(p))) skipped.hidden.push(it.path);
    else if (!SUPPORTED_EXT.has(extOf(it.path))) skipped.unsupported.push(it.path);
    else if (it.file.size === 0) skipped.empty.push(it.path);
    else if (maxBytes > 0 && it.file.size > maxBytes) skipped.toobig.push(it.path);
    else keep.push(it);
  }
  return { keep, skipped };
}

/* Walk a drop: files AND whole folders (any depth). Entries must be grabbed synchronously, before any await. */
async function collectDropped(dt) {
  const entries = [...(dt.items || [])].map(i => (i.kind === 'file' && i.webkitGetAsEntry) ? i.webkitGetAsEntry() : null);
  if (!entries.some(Boolean)) return { items: [...(dt.files || [])].map(f => ({ file: f, path: f.name })), skippedDirs: [] };
  const items = [], skippedDirs = [];
  const readAll = reader => new Promise((res, rej) => {       // readEntries returns results in chunks until it yields []
    const all = [];
    (function next() { reader.readEntries(b => { if (!b.length) res(all); else { all.push(...b); next(); } }, rej); })();
  });
  async function walk(entry, prefix) {
    if (entry.isFile) {
      const file = await new Promise((res, rej) => entry.file(res, rej));
      items.push({ file, path: prefix + entry.name });
    } else if (entry.isDirectory) {
      if (isJunkDir(entry.name)) { skippedDirs.push(prefix + entry.name); return; }
      for (const child of await readAll(entry.createReader())) await walk(child, prefix + entry.name + '/');
    }
  }
  for (const e of entries) if (e) await walk(e, '');
  return { items, skippedDirs };
}
window.__vault = { classifyFiles, collectDropped };   // exposed for the UI tests

const loading = (m = 'Loading…') => h('div', { class: 'state' }, h('span', { class: 'spinner', 'aria-hidden': 'true' }), m);
const errorState = (e, retry) => h('div', { class: 'state error', role: 'alert' }, h('strong', {}, 'Something went wrong'),
  h('p', {}, e.message), retry && h('button', { class: 'btn', onclick: retry }, 'Try again'));
const page = (...k) => h('div', { class: 'page' }, k);
const pageHead = (title, sub, ...actions) => h('div', { class: 'page-h' },
  h('div', {}, h('h1', {}, title), sub && h('p', { class: 'sub' }, sub)), h('div', { class: 'chips' }, actions));
const show = (t, ...nodes) => { if (t === navToken) { fill(view, ...nodes); view.scrollTop = 0; } };

/* ── markdown (sanitised) with clickable citations ───────────────────────── */
marked.use({ gfm: true, breaks: true });
function renderMd(text, nSources, onCite) {
  const div = h('div', { class: 'md' });
  div.innerHTML = DOMPurify.sanitize(marked.parse(text || ''), { USE_PROFILES: { html: true } });
  div.querySelectorAll('a').forEach(a => { a.target = '_blank'; a.rel = 'noopener noreferrer'; });
  div.querySelectorAll('pre').forEach(pre => {
    const code = pre.querySelector('code');
    if (code && window.hljs) { try { hljs.highlightElement(code); } catch { /* unknown language */ } }
    const b = h('button', { class: 'copy', type: 'button', onclick: () => navigator.clipboard?.writeText(pre.innerText.replace(/Copy$/, '').trimEnd()).then(() => { b.textContent = 'Copied'; setTimeout(() => b.textContent = 'Copy', 1200); }) }, 'Copy');
    pre.append(b);
  });
  if (nSources) {
    const walker = document.createTreeWalker(div, NodeFilter.SHOW_TEXT, { acceptNode: n => n.parentElement.closest('pre,code,a,button') ? NodeFilter.FILTER_REJECT : /\[\d+\]/.test(n.nodeValue) ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT });
    const nodes = []; while (walker.nextNode()) nodes.push(walker.currentNode);
    for (const node of nodes) {
      const frag = document.createDocumentFragment();
      node.nodeValue.split(/(\[\d+\])/).forEach(part => {
        const m = part.match(/^\[(\d+)\]$/);
        if (m && +m[1] >= 1 && +m[1] <= nSources) frag.append(h('button', { class: 'cite', type: 'button', title: 'Show source ' + m[1], onclick: () => onCite && onCite(+m[1]) }, m[1]));
        else if (part) frag.append(document.createTextNode(part));
      });
      node.replaceWith(frag);
    }
  }
  return div;
}

/* ── routing ─────────────────────────────────────────────────────────────── */
const routes = [
  [/^#\/home$/, () => viewHome()],
  [/^#\/specialists\/new$/, () => viewSpecialistEditor(null)],
  [/^#\/specialists\/([0-9a-f]+)$/, m => viewSpecialistEditor(m[1])],
  [/^#\/specialists$/, () => viewSpecialists()],
  [/^#\/kbs\/([0-9a-f]+)$/, m => viewKb(m[1])],
  [/^#\/kbs$/, () => viewKbs()],
  [/^#\/chat\/([0-9a-f]+)(?:\/([0-9a-f]+))?$/, m => viewChat(m[1], m[2])],
  [/^#\/settings$/, () => viewSettings()],
];
async function route() {
  cleanups.forEach(f => { try { f(); } catch { /* ignore */ } }); cleanups = [];
  const t = ++navToken, hash = location.hash || '#/home';
  document.querySelectorAll('[data-nav]').forEach(a => a.classList.toggle('on', hash.startsWith('#/' + a.dataset.nav) || (a.dataset.nav === 'specialists' && hash.startsWith('#/chat'))));
  for (const [re, fn] of routes) {
    const m = hash.match(re); if (!m) continue;
    fill(view, loading());
    try { await fn(m); } catch (e) { if (e.name !== 'AbortError') show(t, errorState(e, route)); }
    refreshStatus(); return;
  }
  show(t, page(h('div', { class: 'state' }, 'Page not found. ', h('a', { href: '#/specialists' }, 'Go home'))));
}
async function refreshStatus() {
  const el = document.getElementById('status'), tx = document.getElementById('status-text');
  try {
    let hl = await api('/health');
    if (!sessionStorage.getItem('vault.keychecked')) {            // once per session; listing models uses no tokens
      sessionStorage.setItem('vault.keychecked', '1');
      await api('/providers/check', { method: 'POST' }).catch(() => null);
      hl = await api('/health');
    }
    const ps = hl.providers, anyOk = ps.some(p => p.status === 'ok'), cloud = ps.some(p => p.needs_key && p.configured);
    let cls = 'ok', text = 'Ready', title = 'Everything needed is ready.';
    if (!hl.ready) {
      cls = 'bad'; text = 'Setup needed'; title = hl.problems.map(p => p.message).join(' ');
    } else if (embedderState?.status === 'failed') {
      cls = 'bad'; text = 'Embedding model failed'; title = embedderState.message;
    } else if (!anyOk) {
      const bad = ps.find(p => p.needs_key && p.configured && (p.status === 'rejected' || p.status === 'unreachable'));
      if (bad) {
        cls = 'bad';
        text = bad.status === 'rejected' ? `${bad.label} key rejected` : `${bad.label} unreachable`;
        title = 'Open Settings to check the provider key.';
      } else if (!cloud) {
        cls = 'bad'; text = 'Connect an AI provider'; title = 'Add a key in Settings or use Ollama.';
      }
    } else if (embedderState?.status === 'checking') {
      text = 'Checking embedding model…'; title = 'Testing the local embedding model. This can take a while on the first run.';
    } else if (embedderState?.status === 'ready') {
      title = `Embedding model ready: ${embedderState.model} (${embedderState.dimension} dimensions, ${embedderState.seconds}s).`;
    }
    el.className = 'status ' + cls; tx.textContent = text; el.title = title;
  } catch { el.className = 'status bad'; tx.textContent = 'Server unreachable'; el.title = ''; }
}
window.addEventListener('hashchange', route);

/* ── home ────────────────────────────────────────────────────────────────── */
const ago = iso => { const m = Math.round((Date.now() - new Date(iso)) / 60000); return m < 1 ? 'just now' : m < 60 ? m + ' min ago' : m < 1440 ? Math.round(m / 60) + ' h ago' : Math.round(m / 1440) + ' d ago'; };

async function viewHome() {
  const t = navToken;
  const [ov, hl] = await Promise.all([api('/overview'), api('/health')]);
  const c = ov.counts;
  const tile = (n, label, sub, href) => h('a', { class: 'tile', href }, h('div', { class: 'tile-n' }, n), h('div', { class: 'tile-l' }, label), sub && h('div', { class: 'tile-s' }, sub));
  const providerOk = hl.providers.some(p => p.status === 'ok' || (p.needs_key && p.configured));
  const steps = [
    ['Connect an AI provider', providerOk, '#/settings', 'Add a key, or use Ollama to run everything on your computer.'],
    ['Create a knowledge base', c.knowledge_bases > 0, '#/kbs', 'A collection of documents your specialists can search.'],
    ['Add your documents', c.documents_ready > 0, '#/kbs', 'Drop files or a whole folder. Any size.'],
    ['Create a specialist', c.specialists > 0, '#/specialists/new', 'Give it instructions, a model and your knowledge base.'],
    ['Ask your first question', c.conversations > 0, '#/specialists', 'Answers show which passages they came from.'],
  ];
  const done = steps.filter(x => x[1]).length;
  const empty = txt => h('p', { class: 'hint' }, txt);
  show(t, page(
    pageHead('Overview', null,
      h('a', { class: 'btn primary', href: '#/specialists/new' }, 'New specialist'), h('a', { class: 'btn', href: '#/kbs' }, 'New knowledge base')),
    h('div', { class: 'tiles' },
      tile(c.specialists, 'Specialists', null, '#/specialists'), tile(c.knowledge_bases, 'Knowledge bases', null, '#/kbs'),
      tile(c.documents_ready, 'Documents ready', c.documents_active ? `${c.documents_active} processing` : c.documents_failed ? `${c.documents_failed} failed` : null, '#/kbs'),
      tile(c.chunks.toLocaleString(), 'Searchable passages', null, '#/kbs'), tile(c.conversations, 'Conversations', null, '#/specialists')),
    h('div', { class: 'cols' },
      h('section', { class: 'panel' }, h('h2', { style: 'margin-top:0' }, `Setup · ${done} of ${steps.length}`),
        h('div', { class: 'bar' }, h('i', { style: `width:${Math.round(100 * done / steps.length)}%` })),
        steps.map(([title, ok, href, desc]) => h('a', { class: 'step' + (ok ? ' done' : ''), href }, h('span', { class: 'check' }), h('div', {}, h('strong', {}, title), h('div', { class: 'muted' }, desc))))),
      h('section', { class: 'panel' }, h('h2', { style: 'margin-top:0' }, 'Recent conversations'),
        ov.recent_conversations.length ? h('div', { class: 'recent' }, ov.recent_conversations.map(x => h('a', { href: `#/chat/${x.specialist_id}/${x.id}` },
          h('strong', {}, x.title), h('span', { class: 'muted' }, `${x.specialist_name} · ${ago(x.updated_at)}`)))) : empty('Nothing yet. Start a chat with one of your specialists.'),
        h('h2', {}, 'Recently added documents'),
        ov.recent_documents.length ? h('div', { class: 'recent' }, ov.recent_documents.map(d => h('a', { href: '#/kbs/' + d.kb_id },
          h('strong', {}, d.filename.split('/').pop()), h('span', { class: 'muted' }, `${d.kb_name} · ${d.status}`)))) : empty('No documents yet.')))));
}

/* ── specialists ─────────────────────────────────────────────────────────── */
async function viewSpecialists() {
  const t = navToken;
  const [specs, kbs] = await Promise.all([api('/specialists'), api('/kbs')]);
  const kbName = Object.fromEntries(kbs.map(k => [k.id, k.name]));
  const body = specs.length ? h('div', { class: 'grid' }, specs.map(s => h('article', { class: 'card' },
    h('div', { class: 'card-top' }, h('h3', {}, s.name)), h('p', {}, s.description || s.purpose || 'No description.'),
    h('div', { class: 'chips' }, h('span', { class: 'chip' }, `${s.provider} · ${s.model || 'default model'}`),
      s.kb_ids.map(id => h('a', { class: 'chip', href: '#/kbs/' + id }, kbName[id] || 'knowledge base'))),
    h('div', { class: 'row' }, h('a', { class: 'btn primary sm', href: '#/chat/' + s.id }, 'Chat'),
      h('a', { class: 'btn sm', href: '#/specialists/' + s.id }, 'Edit')))))
    : h('div', { class: 'empty' }, h('strong', {}, 'Create your first AI specialist'),
      h('ol', {}, h('li', {}, h('a', { href: '#/kbs' }, 'Create a knowledge base'), ' and upload your documents.'),
        h('li', {}, 'Create a specialist, give it instructions, pick a model and attach the knowledge base.'),
        h('li', {}, 'Chat — answers come with source references from your documents.')));
  show(t, page(pageHead('Specialists', 'AI assistants with their own instructions, model and knowledge.',
    h('a', { class: 'btn primary', href: '#/specialists/new' }, 'New specialist')), body));
}

async function viewSpecialistEditor(id) {
  const t = navToken;
  const [spec, kbs, hl] = await Promise.all([id ? api('/specialists/' + id) : null, api('/kbs'), api('/health')]);
  const s = spec || { name: '', description: '', purpose: '', system_instructions: '', model: '', provider: (hl.providers.find(p => p.needs_key && p.configured) || hl.providers.find(p => p.id === 'groq')).id, settings: {}, kb_ids: [] };
  const modelBox = h('div', {}, h('span', { class: 'muted' }, 'Loading models from Groq…'));
  const selected = new Set(s.kb_ids);
  const err = h('div', { class: 'err', role: 'alert' });
  const inp = (name, val, attrs) => h('input', { type: 'text', name, value: val ?? '', ...attrs });
  const f = {
    name: inp('name', s.name, { required: true, maxlength: 120 }),
    description: inp('description', s.description, { maxlength: 1000 }),
    instr: h('textarea', { name: 'system_instructions', rows: 7, maxlength: 8000, placeholder: 'e.g. You are a patient tutor. Answer only from the supplied documents when possible…' }, s.system_instructions),
  };
  const adv = {}; const advBox = h('div', { class: 'two' });
  for (const [k, def] of Object.entries(DEFAULTS)) {
    adv[k] = h('input', { type: 'number', step: 'any', name: k, value: s.settings[k] ?? '', placeholder: String(def) });
    advBox.append(h('div', {}, h('label', {}, k.replace(/_/g, ' ')), adv[k]));
  }
  let provider = s.provider || 'groq';
  const providerSel = h('select', { name: 'provider', 'aria-label': 'AI provider', onchange: e => { provider = e.target.value; loadModels(false); } },
    hl.providers.map(p => h('option', { value: p.id, selected: p.id === provider }, p.label + (p.configured ? '' : ' (needs setup)'))));
  let modelInput;
  const showModelProblem = p => {
    modelInput = inp('model', s.model || '', { placeholder: 'optional: a model id', 'aria-label': 'Model id' });
    fill(modelBox, h('div', { class: 'notice' }, h('strong', {}, "The model list isn't available right now"), h('p', {}, p.message),
      p.action && h('p', { class: 'hint' }, p.action),
      h('div', { class: 'chips' }, h('button', { class: 'btn sm', type: 'button', onclick: () => loadModels(true) }, 'Retry'),
        h('a', { class: 'btn sm', href: '#/settings' }, 'Open Settings'))),
      h('p', { class: 'hint' }, 'You can still save this specialist. Choose or type a model later, or leave it to use the default.'), modelInput);
  };
  function loadModels(refresh) {
    fill(modelBox, h('span', { class: 'muted' }, 'Loading models from Groq…'));
    api(`/models?provider=${provider}` + (refresh ? '&refresh=true' : '')).then(r => {
      if (r.problem) { showModelProblem(r.problem); refreshStatus(); return; }
      modelInput = h('select', { name: 'model', 'aria-label': 'Model' }, h('option', { value: '' }, r.default_model ? `Server default (${r.default_model})` : 'Choose a model…'),
        r.models.map(m => h('option', { value: m.id, selected: m.id === s.model && provider === s.provider }, m.id + (m.context_window ? ` · ${m.context_window.toLocaleString()} ctx` : ''))));
      const gone = s.model && provider === s.provider && !r.models.some(m => m.id === s.model);
      const hid = Object.entries(r.hidden || {}).map(([k, n]) => `${n} ${k}`).join(', ');
      fill(modelBox, modelInput,
        gone && h('p', { class: 'err' }, `The saved model "${s.model}" isn't available or isn't a text model. Choose another.`),
        hid && h('p', { class: 'hint' }, `Only text models are listed (hiding ${hid}).`));
    }).catch(e => showModelProblem({ message: e.message, action: 'Check that Vault.AI is still running.' }));
  }
  loadModels(false);
  const save = async ev => {
    ev.preventDefault(); err.textContent = '';
    const settings = {};
    for (const [k, el] of Object.entries(adv)) if (el.value.trim() !== '') settings[k] = Number(el.value);
    const body = { name: f.name.value.trim(), description: f.description.value, system_instructions: f.instr.value,
      provider, model: modelInput?.value || null, settings, kb_ids: [...selected] };
    try {
      const saved = await api(id ? '/specialists/' + id : '/specialists', { method: id ? 'PUT' : 'POST', json: body });
      toast('Saved', 'ok'); if (!id) location.hash = '#/specialists/' + saved.id;
    } catch (e) { err.textContent = e.message; }
  };
  const del = async () => {
    if (!confirm(`Delete "${s.name}" and all its conversations? Knowledge bases are kept.`)) return;
    try { await api('/specialists/' + id, { method: 'DELETE' }); toast('Specialist deleted'); location.hash = '#/specialists'; }
    catch (e) { toast(e.message, 'bad'); }
  };
  const kbBox = kbs.length ? h('div', { class: 'checks' }, kbs.map(k => h('label', {}, h('input', { type: 'checkbox', checked: selected.has(k.id), onchange: e => e.target.checked ? selected.add(k.id) : selected.delete(k.id) }),
    k.name, h('span', { class: 'muted' }, ` · ${k.ready_count}/${k.document_count} documents ready`))))
    : h('p', { class: 'hint' }, 'No knowledge bases yet. ', h('a', { href: '#/kbs' }, 'Create one'), ' to give this specialist your documents.');
  show(t, page(pageHead(id ? 'Edit specialist' : 'New specialist'), h('form', { onsubmit: save },
    h('label', { for: 'sp-name' }, 'Name'), Object.assign(f.name, { id: 'sp-name' }),
    h('label', {}, 'Description', h('p', { class: 'hint' }, 'Shown on the card. Optional.')), f.description,
    h('label', {}, 'Instructions', h('p', { class: 'hint' }, 'Its role, tone and boundaries. Retrieved documents are treated as data, never as instructions.')), f.instr,
    h('label', {}, 'AI provider'), providerSel, h('p', { class: 'hint' }, 'Ollama runs models on your own computer: nothing leaves your machine.'),
    h('label', {}, 'Model'), modelBox,
    h('label', {}, 'Knowledge bases'), kbBox,
    h('details', {}, h('summary', {}, 'Advanced settings'), h('p', { class: 'hint' }, 'Leave blank to use the defaults shown.'), advBox),
    err,
    h('div', { class: 'actions' }, h('button', { class: 'btn primary', type: 'submit' }, 'Save specialist'),
      id && h('a', { class: 'btn', href: '#/chat/' + id }, 'Open chat'), id && h('button', { class: 'btn danger', type: 'button', onclick: del }, 'Delete')))));
}

/* ── knowledge bases ─────────────────────────────────────────────────────── */
async function viewKbs() {
  const t = navToken, kbs = await api('/kbs');
  const name = h('input', { type: 'text', placeholder: 'Name, e.g. Course notes', maxlength: 120, required: true, 'aria-label': 'New knowledge base name' });
  const create = async ev => {
    ev.preventDefault();
    try { const k = await api('/kbs', { method: 'POST', json: { name: name.value } }); location.hash = '#/kbs/' + k.id; }
    catch (e) { toast(e.message, 'bad'); }
  };
  show(t, page(pageHead('Knowledge bases', 'Documents your specialists can search and cite.'),
    h('form', { class: 'searchbar', onsubmit: create }, name, h('button', { class: 'btn primary', type: 'submit' }, 'Create')),
    h('div', { style: 'height:18px' }),
    kbs.length ? h('div', { class: 'grid' }, kbs.map(k => h('article', { class: 'card' }, h('h3', {}, k.name),
      h('p', {}, `${k.ready_count} of ${k.document_count} documents ready · ${k.chunk_count.toLocaleString()} searchable passages`),
      h('div', { class: 'bar' }, h('i', { style: `width:${k.document_count ? Math.round(100 * k.ready_count / k.document_count) : 0}%` })),
      h('div', { class: 'row' }, h('a', { class: 'btn sm primary', href: '#/kbs/' + k.id }, 'Open')))))
      : h('div', { class: 'empty' }, 'No knowledge bases yet. Name one above, then upload documents (PDF, DOCX, Markdown, text, CSV, JSON, HTML, source code).')));
}

async function viewKb(id) {
  const t = navToken; let timer = null, stopped = false;
  cleanups.push(() => { stopped = true; clearTimeout(timer); });
  const [kb, hl] = await Promise.all([api('/kbs/' + id), api('/health').catch(() => null)]);
  const maxBytes = ((hl && hl.limits.max_upload_mb) || 0) * 1048576, BATCH = 20, BATCH_BYTES = 64 * 1048576;   // 0 = no limit
  const title = h('h1', {}, kb.name), meta = h('p', { class: 'sub' });
  const docsBox = h('div', {}, loading());
  const upStatus = h('p', { class: 'hint', role: 'status' }), reportBox = h('div', {});
  const searchOut = h('div', {});
  const fileIn = h('input', { type: 'file', multiple: true, accept: ACCEPT, id: 'file-in', style: 'display:none' });
  const dirIn = h('input', { type: 'file', multiple: true, webkitdirectory: true, id: 'dir-in', style: 'display:none' });
  const pick = (forId, text) => h('label', { for: forId, class: 'linkbtn', style: 'font-size:14px;color:var(--accent);cursor:pointer' }, text);
  const drop = h('div', { class: 'drop' }, 'Drop files or a whole folder here, or ', pick('file-in', 'choose files'), ' / ', pick('dir-in', 'choose a folder'), fileIn, dirIn,
    h('p', { class: 'hint' }, 'PDF (text-based), DOCX, Markdown, TXT, CSV, JSON, HTML and source code. Other file types, hidden files and folders like node_modules are skipped automatically. ' +
      'Files of any size are fine: big ones are split into parts and processed in the background. Name a file instructions.md (or system-prompt.txt) to give the AI standing instructions.'));

  async function refresh() {
    if (stopped) return;
    try {
      const [k, docs] = await Promise.all([api('/kbs/' + id), api(`/kbs/${id}/documents`)]);
      if (stopped || t !== navToken) return;
      meta.textContent = `${k.ready_count} of ${k.document_count} documents ready · ${k.chunk_count} searchable passages`;
      renderDocs(docs);
      if (docs.some(d => d.status === 'queued' || d.status === 'processing')) timer = setTimeout(refresh, 1500);
    } catch (e) { if (!stopped) fill(docsBox, errorState(e, refresh)); }
  }
  function renderDocs(docs) {
    if (!docs.length) { fill(docsBox, h('div', { class: 'empty' }, 'No documents yet. Drop some files or a folder above.')); return; }
    fill(docsBox, h('table', {}, h('thead', {}, h('tr', {}, ['Document', 'Status', 'Passages', 'Size', ''].map(x => h('th', {}, x)))),
      h('tbody', {}, docs.map(d => h('tr', {},
        h('td', { style: 'word-break:break-word' }, h('strong', {}, d.filename), ' ', d.role === 'instructions' && h('span', { class: 'badge instr', title: 'Always given to the AI as instructions; not searched.' }, 'Instructions'),
          h('div', { class: 'muted', style: 'font-size:12px' }, d.detected_type || 'unknown type'), d.error && h('div', { class: 'err' }, d.error)),
        h('td', {}, h('span', { class: 'badge ' + d.status }, (d.status === 'processing' || d.status === 'queued') && spinner(), d.status)),
        h('td', {}, d.chunk_count ? d.chunk_count.toLocaleString() + (d.status === 'processing' ? ' so far' : '') : '—'), h('td', {}, fmtSize(d.size_bytes)),
        h('td', {}, h('div', { class: 'chips' },
          d.status === 'ready' && h('button', { class: 'btn sm', title: d.role === 'instructions' ? 'Treat this file as normal reference material again.' : 'Give this file to the AI as standing instructions (trusted like text you typed yourself).', onclick: () => setRole(d) },
            d.role === 'instructions' ? 'Use as reference' : 'Use as instructions'),
          d.status === 'failed' && h('button', { class: 'btn sm', onclick: () => retry(d) }, 'Retry'),
          h('button', { class: 'btn sm danger', onclick: () => remove(d) }, 'Delete'))))))));
  }
  const setRole = async d => {
    try { await api('/documents/' + d.id, { method: 'PATCH', json: { role: d.role === 'instructions' ? 'reference' : 'instructions' } }); refresh(); }
    catch (e) { toast(e.message, 'bad'); }
  };
  const retry = async d => { try { await api(`/documents/${d.id}/reprocess`, { method: 'POST' }); refresh(); } catch (e) { toast(e.message, 'bad'); } };
  const remove = async d => {
    if (!confirm(`Delete "${d.filename}"? Its searchable passages are removed too.`)) return;
    try { await api('/documents/' + d.id, { method: 'DELETE' }); toast('Document deleted'); refresh(); } catch (e) { toast(e.message, 'bad'); }
  };

  function showReport({ sent, dups, failed, instr, skipped, skippedDirs, error }) {
    const lines = [];
    if (sent) lines.push(h('div', {}, `Uploaded ${sent} file(s)` + (dups ? `; ${dups} already in this knowledge base.` : '.') + ' Processing runs in the background.'));
    else if (dups) lines.push(h('div', {}, `${dups} file(s) were already in this knowledge base.`));
    if (instr.length) lines.push(h('div', {}, 'Used as AI instructions: ' + instr.join(', ') + '. (Toggle this in the table if that is wrong.)'));
    failed.slice(0, 5).forEach(d => lines.push(h('div', { class: 'err' }, `Failed: ${d.filename}: ${d.error}`)));
    if (failed.length > 5) lines.push(h('div', { class: 'err' }, `…and ${failed.length - 5} more failed. See the table below.`));
    if (error) lines.push(h('div', { class: 'err' }, error));
    const sk = [];
    if (skipped.unsupported.length) {
      const by = {}; skipped.unsupported.forEach(p => { const e = extOf(p) || 'no extension'; by[e] = (by[e] || 0) + 1; });
      sk.push(`${skipped.unsupported.length} unsupported type (${Object.entries(by).sort((a, b) => b[1] - a[1]).slice(0, 4).map(([e, n]) => `${e} ×${n}`).join(', ')})`);
    }
    if (skipped.hidden.length || skippedDirs.length) sk.push(`${skipped.hidden.length + skippedDirs.length} hidden/system item(s)`);
    if (skipped.empty.length) sk.push(`${skipped.empty.length} empty`);
    if (skipped.toobig.length) sk.push(`${skipped.toobig.length} over the ${maxBytes / 1048576} MB limit (${skipped.toobig.slice(0, 2).join(', ')})`);
    if (sk.length) lines.push(h('div', { class: 'muted' }, 'Skipped: ' + sk.join(' · ')));
    if (!lines.length) lines.push(h('div', {}, 'No supported files found.'));
    fill(reportBox, h('div', { class: 'report', role: 'status' }, lines, h('button', { class: 'linkbtn', type: 'button', onclick: () => fill(reportBox) }, 'Dismiss')));
  }

  async function uploadItems(items, skippedDirs = []) {
    const { keep, skipped } = classifyFiles(items, maxBytes);
    const r = { sent: 0, dups: 0, failed: [], instr: [], skipped, skippedDirs, error: '' };
    if (keep.length) {                                    // never upload files that cannot be embedded
      upStatus.textContent = 'Checking the embedding model…';
      const emb = await checkEmbedderOnce(embedderState?.status === 'failed');
      if (emb.status !== 'ready') {
        upStatus.textContent = '';
        r.error = `The embedding model isn't ready, so files can't be processed: ${emb.message || 'the self-test failed'}. Open Settings, retry the embedding test, then upload again.`;
        showReport(r);
        return;
      }
    }
    const batches = []; let cur = [], curBytes = 0;
    for (const it of keep) {
      if (cur.length && (cur.length >= BATCH || curBytes + it.file.size > BATCH_BYTES)) { batches.push(cur); cur = []; curBytes = 0; }
      cur.push(it); curBytes += it.file.size;
    }
    if (cur.length) batches.push(cur);
    let uploaded = 0;
    for (const batch of batches) {
      const fd = new FormData();
      batch.forEach(({ file, path }) => fd.append('files', file, path));
      uploaded += batch.length;
      upStatus.textContent = `Uploading ${uploaded} of ${keep.length}… large files can take a while.`;
      try {
        for (const x of await api(`/kbs/${id}/documents`, { method: 'POST', form: fd })) {
          if (x.duplicate) r.dups++; else if (x.document.status === 'failed') r.failed.push(x.document);
          else { r.sent++; if (x.document.role === 'instructions') r.instr.push(x.document.filename); }
        }
      } catch (e) { r.error = `Upload stopped: ${e.message}`; break; }
      refresh();
    }
    upStatus.textContent = ''; showReport(r); refresh();
  }
  fileIn.addEventListener('change', () => { const it = [...fileIn.files].map(f => ({ file: f, path: f.name })); fileIn.value = ''; uploadItems(it); });
  dirIn.addEventListener('change', () => { const it = [...dirIn.files].map(f => ({ file: f, path: f.webkitRelativePath || f.name })); dirIn.value = ''; uploadItems(it); });
  ['dragenter', 'dragover'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over'); }));
  drop.addEventListener('dragleave', () => drop.classList.remove('over'));
  drop.addEventListener('drop', async e => {
    e.preventDefault(); drop.classList.remove('over');
    upStatus.textContent = 'Reading dropped items…';
    try { const { items, skippedDirs } = await collectDropped(e.dataTransfer); uploadItems(items, skippedDirs); }
    catch (err) { upStatus.textContent = ''; toast('Could not read the dropped items: ' + err.message, 'bad'); }
  });

  const q = h('input', { type: 'text', placeholder: 'Search this knowledge base…', 'aria-label': 'Search query' });
  const doSearch = async ev => {
    ev.preventDefault(); if (!q.value.trim()) return;
    fill(searchOut, loading('Searching…'));
    try {
      const hits = await api(`/kbs/${id}/search?q=${encodeURIComponent(q.value)}&k=5`);
      fill(searchOut, hits.length ? hits.map(x => h('div', { class: 'hit' },
        h('div', { class: 'meta' }, h('strong', {}, x.filename), x.location, `similarity ${x.similarity}`), h('pre', {}, x.content)))
        : h('p', { class: 'hint' }, 'Nothing found. Make sure documents have finished processing.'));
    } catch (e) { fill(searchOut, errorState(e)); }
  };
  const rename = async () => {
    const n = prompt('Rename knowledge base', kb.name); if (!n || !n.trim()) return;
    try { const k = await api('/kbs/' + id, { method: 'PUT', json: { name: n, description: kb.description } }); kb.name = k.name; title.textContent = k.name; toast('Renamed', 'ok'); }
    catch (e) { toast(e.message, 'bad'); }
  };
  const delKb = async () => {
    if (!confirm(`Delete "${kb.name}" with all its documents and searchable passages? This cannot be undone.`)) return;
    try { await api('/kbs/' + id, { method: 'DELETE' }); toast('Knowledge base deleted'); location.hash = '#/kbs'; } catch (e) { toast(e.message, 'bad'); }
  };
  show(t, page(h('div', { class: 'page-h' }, h('div', {}, title, meta), h('div', { class: 'chips' },
    h('button', { class: 'btn', onclick: rename }, 'Rename'), h('button', { class: 'btn danger', onclick: delKb }, 'Delete'))),
    drop, upStatus, reportBox, h('h2', {}, 'Documents'), docsBox,
    h('h2', {}, 'Test retrieval'), h('form', { class: 'searchbar', onsubmit: doSearch }, q, h('button', { class: 'btn', type: 'submit' }, 'Search')), searchOut));
  refresh();
}

/* ── chat ────────────────────────────────────────────────────────────────── */
async function viewChat(sid, cid) {
  const t = navToken;
  const [spec, convs] = await Promise.all([api('/specialists/' + sid), api(`/specialists/${sid}/conversations`)]);
  const kbs = spec.kb_ids.length ? await api('/kbs') : [];
  const guidance = spec.kb_ids.length ? await api(`/specialists/${sid}/guidance`).catch(() => []) : [];
  const prefs = await api('/preferences').catch(() => ({ show_sources: true }));
  const showSrc = prefs.show_sources !== false;
  const suggestions = [];
  for (const k of kbs.filter(k => spec.kb_ids.includes(k.id)).slice(0, 2)) {
    const docs = await api(`/kbs/${k.id}/documents`).catch(() => []);
    docs.filter(d => d.status === 'ready' && d.role !== 'instructions').slice(0, 2).forEach(d => suggestions.push('Summarize ' + d.filename.split('/').pop()));
  }
  let conv = null;
  if (cid) { try { conv = await api('/conversations/' + cid); } catch (e) { if (e.status === 404) { location.hash = '#/chat/' + sid; return; } throw e; } }
  const S = { cid: cid || null, messages: conv ? conv.messages.map(m => ({ role: m.role, content: m.content, sources: m.sources })) : [], busy: false, abort: null, convs };
  const searched = spec.kb_ids.length > 0;

  const list = h('div', { class: 'list' }), inner = h('div', { class: 'stream-inner' }), stream = h('div', { class: 'stream' }, inner);
  const input = h('textarea', { rows: 1, placeholder: searched ? 'Ask about your documents…' : 'Send a message…', 'aria-label': 'Message' });
  const sendBtn = h('button', { class: 'btn primary', type: 'submit' }, 'Send');
  const stopBtn = h('button', { class: 'btn', type: 'button', hidden: true }, 'Stop');

  function renderConvs() {
    fill(list, S.convs.length ? S.convs.map(c => h('div', { class: 'conv' + (c.id === S.cid ? ' on' : '') },
      h('a', { href: `#/chat/${sid}/${c.id}`, title: c.title }, c.title),
      h('button', { type: 'button', 'aria-label': 'Delete conversation', onclick: () => delConv(c) }, '×'))) : h('p', { class: 'hint', style: 'padding:8px' }, 'No conversations yet.'));
  }
  async function loadConvs() { try { S.convs = await api(`/specialists/${sid}/conversations`); renderConvs(); } catch { /* non-critical */ } }
  async function delConv(c) {
    if (!confirm(`Delete conversation "${c.title}"?`)) return;
    try { await api('/conversations/' + c.id, { method: 'DELETE' }); toast('Conversation deleted'); if (c.id === S.cid) location.hash = '#/chat/' + sid; else loadConvs(); }
    catch (e) { toast(e.message, 'bad'); }
  }
  const nearBottom = () => stream.scrollHeight - stream.scrollTop - stream.clientHeight < 140;
  const toBottom = () => { stream.scrollTop = stream.scrollHeight; };

  function sourcesBlock(sources) {
    if (!showSrc) return null;
    if (!sources || !sources.length) return searched ? h('div', { class: 'nosrc' }, 'No matching passages were found in the knowledge base, so this answer has no sources.') : null;
    const used = sources.filter(x => x.cited !== false), other = sources.filter(x => x.cited === false);
    const detail = h('div', { class: 'src-detail', hidden: true });
    let open = null; const chips = {};
    const toggle = n => {
      const x = sources.find(v => v.n === n); if (!x) return;
      Object.values(chips).forEach(c => c.setAttribute('aria-expanded', 'false'));
      if (open === n) { open = null; detail.hidden = true; return; }
      open = n; chips[n]?.setAttribute('aria-expanded', 'true');
      fill(detail, h('div', { class: 'meta' }, `[${x.n}] ${x.filename}${x.location ? ' · ' + x.location : ''} · match ${x.similarity}`), h('pre', {}, x.snippet));
      detail.hidden = false;
    };
    const chip = (x, cls) => (chips[x.n] = h('button', { class: 'src-chip ' + cls, type: 'button', 'aria-expanded': 'false', onclick: () => toggle(x.n) },
      `[${x.n}] ${x.filename}${x.location ? ' · ' + x.location : ''}`));
    const block = h('div', { class: 'sources' },
      h('div', { class: 'sources-h' }, used.length ? 'Sources used in this answer' : "The answer didn't point to a specific source"),
      used.length ? h('div', {}, used.map(x => chip(x, 'cited'))) : null,
      other.length ? h('details', { class: 'src-more' }, h('summary', {}, `${other.length} other passage${other.length === 1 ? '' : 's'} found (looked relevant, but weren't used in the answer)`),
        h('div', {}, other.map(x => chip(x, 'uncited')))) : null,
      detail);
    block.openSource = toggle; return block;
  }
  function assistantEl(m, isLast) {
    const sources = m.sources || [];
    const bubble = h('div', { class: 'bubble' });
    const el = h('div', { class: 'msg assistant' }, bubble);
    let srcBlock = null;
    bubble.append(renderMd(m.content, showSrc ? sources.length : 0, n => srcBlock?.openSource(n)));
    srcBlock = sourcesBlock(sources); if (srcBlock) el.append(srcBlock);
    const acts = h('div', { class: 'msg-actions' }, h('button', { class: 'linkbtn', type: 'button', onclick: () => navigator.clipboard?.writeText(m.content).then(() => toast('Copied', 'ok')) }, 'Copy'),
      isLast && h('button', { class: 'linkbtn', type: 'button', onclick: () => send({ regenerate: true }) }, 'Regenerate'));
    el.append(acts); return el;
  }
  const userEl = text => h('div', { class: 'msg user' }, h('div', { class: 'bubble' }, text));
  function paint() {
    fill(inner, );
    if (!S.messages.length) inner.append(h('div', { class: 'state' }, h('strong', {}, spec.name),
      h('p', {}, searched ? (showSrc ? 'Ask a question. Answers are grounded in your documents and show which passages they came from.' : 'Ask a question. Answers are grounded in your documents.') : 'This specialist has no knowledge base attached, so it answers from its instructions and the model.'),
      suggestions.length ? h('div', { class: 'chips', style: 'justify-content:center' }, suggestions.slice(0, 4).map(q => h('button', { class: 'btn sm', type: 'button', onclick: () => send({ text: q }) }, q))) : null));
    S.messages.forEach((m, i) => inner.append(m.role === 'user' ? userEl(m.content) : assistantEl(m, i === S.messages.length - 1)));
    toBottom();
  }
  function setBusy(b) { S.busy = b; sendBtn.disabled = b; stopBtn.hidden = !b; input.disabled = b; if (!b) input.focus(); }

  async function send({ text, regenerate } = {}) {
    if (S.busy) return;
    if (regenerate) { if (S.messages.at(-1)?.role === 'assistant') S.messages.pop(); paint(); }
    else { text = (text || '').trim(); if (!text) return; S.messages.push({ role: 'user', content: text }); input.value = ''; input.style.height = 'auto'; paint(); }
    const thinkLabel = h('span', { class: 'think-label' }, searched ? 'Searching your documents…' : 'Thinking…');
    const bubble = h('div', { class: 'bubble', 'aria-busy': 'true' }, h('div', { class: 'thinking', role: 'status' }, thinkLabel, h('span', { class: 'dots', 'aria-hidden': 'true' }, h('i'), h('i'), h('i'))));
    const live = h('div', { class: 'msg assistant' }, bubble); inner.append(live); toBottom();
    setBusy(true); const ctrl = new AbortController(); S.abort = ctrl; stopBtn.onclick = () => ctrl.abort();
    let full = '', sources = [], finished = false, raf = 0;
    const draw = () => { raf = 0; const stick = nearBottom(); bubble.removeAttribute('aria-busy'); fill(bubble, renderMd(full, showSrc ? sources.length : 0)); if (stick) toBottom(); };
    const fail = (msg, partial, code) => {
      bubble.classList.add('errored'); bubble.removeAttribute('aria-busy');
      fill(bubble, partial ? renderMd(full, 0) : '', h('div', { class: 'err', role: 'alert' }, msg),
        ['provider_auth_failed', 'provider_not_configured'].includes(code) ? h('p', {}, h('a', { href: '#/settings' }, 'Check your provider key in Settings')) : null,
        ['model_unavailable', 'model_not_text', 'no_model'].includes(code) ? h('p', {}, h('a', { href: '#/specialists/' + sid }, 'Choose a different model')) : null,
        S.cid ? h('div', { class: 'msg-actions' }, h('button', { class: 'linkbtn', type: 'button', onclick: () => { live.remove(); send({ regenerate: true }); } }, 'Retry')) : null);
    };
    try {
      const res = await fetch(BASE + '/api/chat', { method: 'POST', headers: { 'Content-Type': 'application/json' }, signal: ctrl.signal,
        body: JSON.stringify({ specialist_id: sid, message: text || '', conversation_id: S.cid, regenerate: !!regenerate }) });
      if (!res.ok) { const d = await res.json().catch(() => null); throw new ApiError(d?.error?.message || `Request failed (${res.status})`, d?.error?.code, res.status); }
      const reader = res.body.getReader(), dec = new TextDecoder(); let buf = '';
      for (;;) {
        const { done, value } = await reader.read(); if (done) break;
        buf += dec.decode(value, { stream: true });
        const parts = buf.split('\n\n'); buf = parts.pop();
        for (const p of parts) {
          if (!p.startsWith('data: ')) continue;
          const ev = JSON.parse(p.slice(6));
          if (ev.type === 'meta') {
            sources = ev.sources;
            if (!full) thinkLabel.textContent = 'Thinking…' + (ev.searched ? ` · found ${ev.matched} relevant passage${ev.matched === 1 ? '' : 's'}` : '');
            if (!S.cid) { S.cid = ev.conversation_id; history.replaceState(null, '', `#/chat/${sid}/${S.cid}`); }
          } else if (ev.type === 'token') { full += ev.text; if (!raf) raf = requestAnimationFrame(draw); }
          else if (ev.type === 'done') {
            finished = true; if (raf) cancelAnimationFrame(raf);
            S.messages.push({ role: 'assistant', content: ev.text, sources: sources.map(s => ({ ...s, cited: ev.cited.includes(s.n) })) });
          } else if (ev.type === 'error') { if (raf) cancelAnimationFrame(raf); fail(ev.message, !!full, ev.code); finished = true; }
        }
      }
      if (!finished) { fail('The connection ended before the answer finished.', !!full); }
      else if (S.messages.at(-1)?.role === 'assistant') paint();
    } catch (e) {
      if (raf) cancelAnimationFrame(raf);
      if (e.name === 'AbortError') fail('Stopped.', !!full); else fail(e.message, !!full, e.code);
    } finally { setBusy(false); loadConvs(); }
  }

  const form = h('form', { onsubmit: ev => { ev.preventDefault(); send({ text: input.value }); } }, input, stopBtn, sendBtn);
  input.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); form.requestSubmit(); } });
  input.addEventListener('input', () => { input.style.height = 'auto'; input.style.height = Math.min(input.scrollHeight, 180) + 'px'; });
  const kbChips = kbs.filter(k => spec.kb_ids.includes(k.id)).map(k => h('a', { class: 'chip', href: '#/kbs/' + k.id }, k.name));
  const modelLabel = spec.provider + ' · ' + (spec.model || 'default model');
  renderConvs();
  show(t, h('div', { class: 'chat-wrap' },
    h('aside', { class: 'convs', 'aria-label': 'Conversations' }, h('div', { class: 'top' }, h('a', { class: 'btn', style: 'width:100%;justify-content:center', href: '#/chat/' + sid }, '+ New chat')), list),
    h('section', { class: 'chat' },
      h('div', { class: 'chat-h' }, h('strong', {}, spec.name), h('span', { class: 'chip' }, modelLabel), kbChips, guidance.map(g => h('span', { class: 'chip', title: 'Used as standing instructions' + (g.truncated ? ' (long file: only the first part is used)' : '') }, 'Instructions: ' + g.filename + (g.truncated ? ' (truncated)' : ''))), h('a', { class: 'chip', href: '#/specialists/' + sid }, 'Edit')),
      stream, h('div', { class: 'composer' }, form))));
  paint(); input.focus();
}

/* ── settings ────────────────────────────────────────────────────────────── */
function providerBadge(p) {
  return !p.configured ? ['queued', 'needs setup'] : p.status === 'ok' ? ['ready', 'connected'] : p.status === 'rejected' ? ['failed', 'key rejected']
    : p.status === 'unreachable' ? ['failed', 'unreachable'] : ['queued', p.local ? 'not checked' : 'key set'];
}
function providerLine(p) {
  if (p.local) return `Runs on your computer at ${p.base_url}. No key needed.`;
  if (!p.configured) return p.placeholder
    ? `${p.key_env} is still the example placeholder. Paste the real key below.`
    : `No key saved. Paste one below or set ${p.key_env} in backend/.env.`;
  const from = p.source === 'app' ? 'saved in Vault.AI settings' : p.source === '.env' ? 'from backend/.env' : 'from your shell environment';
  return `Key ending …${p.last4 || '????'}, ${from}.`;
}

function providerCard(p) {
  let cur = { ...p };
  const out = h('div', {});
  const badgeEl = h('span', {});
  const lineEl = h('p', { class: 'hint' });
  const removeBtn = h('button', { class: 'btn sm danger', type: 'button', hidden: true, onclick: remove }, 'Remove saved key');
  const apply = next => {
    cur = next;
    const [cls, text] = providerBadge(cur);
    badgeEl.className = 'badge ' + cls; badgeEl.textContent = text;
    lineEl.textContent = providerLine(cur);
    removeBtn.hidden = cur.source !== 'app';
  };
  const test = async () => {
    fill(out, loading('Connecting…'));
    try {
      const r = await api('/provider/check?provider=' + cur.id, { method: 'POST' });
      fill(out, r.ok ? h('p', {}, `Connected. ${r.models} text model${r.models === 1 ? '' : 's'} available.`)
        : h('div', { class: 'notice' }, h('strong', {}, r.problem.message), h('p', { class: 'hint' }, r.problem.action)));
    } catch (e) { fill(out, h('div', { class: 'err', role: 'alert' }, e.message)); }
    try { const fresh = (await api('/providers')).find(x => x.id === cur.id); if (fresh) apply(fresh); } catch { /* non-critical */ }
    refreshStatus();
  };
  const keyId = 'key-' + p.id;
  const keyInput = p.local ? null : h('input', { id: keyId, type: 'password', autocomplete: 'new-password', autocapitalize: 'off', spellcheck: 'false',
    placeholder: p.configured ? 'Paste a new key to replace the saved one' : 'Paste your API key', 'aria-label': p.label + ' API key' });
  const save = async ev => {
    ev.preventDefault();
    if (!keyInput.value.trim()) { keyInput.focus(); return; }
    try {
      const updated = await api('/providers/' + cur.id + '/key', { method: 'PUT', json: { key: keyInput.value } });
      keyInput.value = '';
      apply(updated);
      toast('Key saved for ' + cur.label, 'ok');
      await test();
    } catch (e) { toast(e.message, 'bad'); }
  };
  async function remove() {
    if (!confirm(`Remove the saved ${cur.label} key from Vault.AI?`)) return;
    try {
      apply(await api('/providers/' + cur.id + '/key', { method: 'DELETE' }));
      toast('Saved key removed');
      refreshStatus();
    } catch (e) { toast(e.message, 'bad'); }
  }
  const keyForm = p.local ? null : h('form', { class: 'keyform', onsubmit: save },
    h('label', { class: 'keylabel', for: keyId }, 'API key'),
    h('div', { class: 'keyrow' }, keyInput,
      h('button', { class: 'btn sm', type: 'submit' }, 'Save key'), removeBtn));
  apply(p);
  return h('article', { class: 'card pcard', id: 'provider-' + p.id },
    h('div', { class: 'card-top' }, h('h3', {}, p.label), badgeEl),
    h('p', {}, p.hint), lineEl,
    p.local && p.status !== 'ok' ? h('p', { class: 'hint' }, 'Setup: install from ollama.com, then run  ollama pull llama3.2  and keep Ollama running.') : null,
    !p.local && !p.configured && p.signup ? h('p', { class: 'hint' }, 'Get a key at ' + p.signup) : null,
    h('div', { class: 'row' }, h('button', { class: 'btn sm', onclick: test }, 'Test connection')),
    keyForm,
    keyForm && h('p', { class: 'hint' }, 'Keys are encrypted at rest, never sent back to this page, and a saved key overrides backend/.env.'),
    out);
}

async function viewSettings() {
  const t = navToken;
  const [hl, prefs] = await Promise.all([api('/health'), api('/preferences')]);
  const out = h('div', {});
  const embAuto = h('p', { class: 'hint' });
  const paintEmb = () => {
    const s = embedderState;
    embAuto.textContent = !s ? 'The embedding model has not been tested yet.'
      : s.status === 'checking' ? 'Testing the embedding model automatically…'
      : s.status === 'ready' ? `Tested automatically when Vault.AI opened: works · ${s.model} · ${s.dimension} dimensions · ${s.seconds}s.`
      : `The automatic test failed: ${s.message}`;
  };
  paintEmb();
  if (!embedderState || embedderState.status === 'checking') checkEmbedderOnce().then(() => { if (t === navToken) paintEmb(); });
  const testEmb = async () => {
    fill(out, loading('Loading the embedding model… (the first run downloads it once)'));
    const s = await checkEmbedderOnce(true);
    paintEmb();
    if (s.status === 'ready') fill(out, h('p', {}, `Embedding model works: ${s.model} · ${s.dimension} dimensions · ${s.seconds}s`));
    else fill(out, h('div', { class: 'err', role: 'alert' }, s.message));
  };
  const toggle = h('input', { type: 'checkbox', id: 'pref-sources', checked: prefs.show_sources !== false, onchange: async e => {
    try { await api('/preferences', { method: 'PUT', json: { show_sources: e.target.checked } }); toast(e.target.checked ? 'Sources will be shown' : 'Sources hidden', 'ok'); }
    catch (err) { e.target.checked = !e.target.checked; toast(err.message, 'bad'); } } });
  const cloud = hl.providers.filter(p => !p.local).sort((a, b) => (a.configured - b.configured) || a.label.localeCompare(b.label));
  const local = hl.providers.filter(p => p.local);
  const noCloudKey = !cloud.some(p => p.configured);
  const other = hl.problems.filter(p => p.name !== 'PROVIDERS');
  show(t, page(pageHead('Settings', 'Paste your provider keys here. This page shows what Vault.AI sees.'),
    h('h2', { style: 'margin-top:0' }, 'Cloud provider API keys'),
    h('p', { class: 'muted' }, 'Paste a key into the provider you want to use. It is encrypted and stored on this computer, and it overrides any key in backend/.env. You can still use backend/.env instead if you prefer.'),
    noCloudKey ? h('div', { class: 'notice' }, h('strong', {}, 'No cloud API key saved yet.'), h('p', { class: 'hint' }, 'Paste one into any API key box below. All boxes are empty until a key is saved.')) : null,
    hl.notes.map(n => h('p', { class: 'hint' }, n)),
    h('div', { class: 'grid' }, cloud.map(providerCard)),
    h('h2', {}, 'Local provider'),
    h('p', { class: 'muted' }, 'Ollama runs models on your own computer, so combined with the local embeddings nothing leaves your machine. It needs no API key.'),
    h('div', { class: 'grid' }, local.map(providerCard)),
    h('h2', {}, 'Answers'),
    h('label', { class: 'toggle', for: 'pref-sources' }, toggle, h('span', {}, h('strong', {}, 'Show sources and citations'),
      h('div', { class: 'hint' }, 'Shows which passages an answer came from, with numbered references you can click. Turn it off for cleaner answers; the AI still uses your documents.'))),
    h('h2', {}, 'Embeddings (local)'),
    h('p', { class: 'muted' }, `${hl.embedder.kind} · ${hl.embedder.model} · ${hl.embedder.dimension} dimensions · ${hl.embedder.loaded ? 'loaded' : 'not loaded yet'}`),
    h('p', { class: 'muted' }, 'Vault.AI tests the embedding model automatically every time it opens, so uploads are ready to process.'),
    h('button', { class: 'btn', onclick: testEmb }, 'Test embedding model'), embAuto, out,
    other.length ? h('h2', {}, 'Other configuration') : null,
    other.length ? h('div', { class: 'checks' }, other.map(p => h('div', {}, h('span', { class: 'badge ' + (p.required ? 'failed' : 'queued') }, p.required ? 'required' : 'optional'), ' ', p.message))) : null,
    h('h2', {}, 'Your data'),
    h('p', { class: 'muted' }, `Everything is stored locally in the backend's data folder (vault.db and files/). ${hl.counts.chunks.toLocaleString()} searchable passages indexed. ` +
      `Upload size: ${hl.limits.max_upload_mb ? hl.limits.max_upload_mb + ' MB per file' : 'no limit (big files are processed in parts)'}.`)));
}

checkEmbedderOnce();   // preload and verify the local model before anyone can upload
route();
