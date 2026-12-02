// UI smoke test: loads the real UI in jsdom against a live fake-backed server and drives real flows.
import { JSDOM } from 'jsdom';
import fs from 'fs';
const FLAG = process.argv[3];
const BASE = process.argv[2] || 'http://127.0.0.1:8765';
const sleep = ms => new Promise(r => setTimeout(r, ms));
let failures = 0;
const check = (name, ok, extra = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${ok ? '' : '  ' + extra}`); if (!ok) failures++; };
const j = async (p, o) => (await fetch(BASE + p, o)).json();

// seed through the real API
const kb = await j('/api/kbs', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name: 'Course notes' }) });
const fd = new FormData();
fd.append('files', new Blob(['# Refund policy\nCustomers may return unused products within 30 days of delivery for a full refund.\n\n# Shipping\nStandard shipping takes 3 to 5 business days.\n']), 'policy.md');
await fetch(`${BASE}/api/kbs/${kb.id}/documents`, { method: 'POST', body: fd });
for (let i = 0; i < 50; i++) { const d = await j(`/api/kbs/${kb.id}/documents`); if (d[0]?.status === 'ready') break; await sleep(100); }
const sp = await j('/api/specialists', { method: 'POST', headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ name: 'Study Buddy', description: 'Helps with notes', model: 'fake-model', kb_ids: [kb.id] }) });

const errors = [];
const dom = new JSDOM(await (await fetch(BASE + '/')).text(), {
  url: BASE + '/#/specialists', runScripts: 'dangerously', resources: 'usable', pretendToBeVisual: true,
  beforeParse(w) {
    w.fetch = (u, o) => fetch(new URL(u, BASE), o); w.AbortController = AbortController; w.TextDecoder = TextDecoder;
    w.addEventListener('error', e => errors.push(e.message));
    w.console.error = (...a) => errors.push(a.join(' '));
  } });
const w = dom.window, $ = s => w.document.querySelector(s), $$ = s => [...w.document.querySelectorAll(s)];
const waitFor = async (fn, ms = 6000) => { const t = Date.now(); while (Date.now() - t < ms) { try { const v = fn(); if (v) return v; } catch {} await sleep(50); } return null; };
const go = async hash => { w.location.hash = hash; await sleep(80); };

check('brand uses the bundled Vault logo', $('.brand img')?.getAttribute('src') === 'vendor/vault-logo.png');
check('specialists page shows the specialist card', await waitFor(() => $('.card h3')?.textContent === 'Study Buddy'));
check('nav marks Specialists active', $('[data-nav=specialists]')?.classList.contains('on'));
check('status pill turns green (config ready)', await waitFor(() => $('#status')?.classList.contains('ok')));

await go(`#/kbs`);
check('KB list shows the knowledge base', await waitFor(() => $('.card h3')?.textContent === 'Course notes'));
await go(`#/kbs/${kb.id}`);
check('KB page lists policy.md as ready', await waitFor(() => $('table')?.textContent.includes('policy.md') && $('.badge.ready')));
$('.searchbar input').value = 'refund days delivery'; $$('form.searchbar')[0].requestSubmit();
check('retrieval test returns the refund passage', await waitFor(() => $('.hit')?.textContent.includes('30 days')));

await go(`#/specialists/${sp.id}`);
check('editor loads models + preselects KB', await waitFor(() => $('select[name=model] option[value=fake-model]') && $('.checks input[type=checkbox]')?.checked));

await go(`#/chat/${sp.id}`);
const box = await waitFor(() => $('.composer textarea'));
box.value = 'refund days after delivery return products'; $('.composer form').requestSubmit();
check('chat shows user message', await waitFor(() => $('.msg.user .bubble')?.textContent.includes('refund days')));
check('assistant answer streams in with a clickable citation', await waitFor(() => $('.msg.assistant .cite')));
check('source chip names the document + section', await waitFor(() => $('.src-chip')?.textContent.includes('policy.md') && $('.src-chip').textContent.includes('Refund policy')));
$('.src-chip').click();
check('clicking a source reveals the passage text', await waitFor(() => !$('.src-detail').hidden && $('.src-detail').textContent.includes('30 days')));
check('URL gained the conversation id (persisted)', /#\/chat\/[0-9a-f]+\/[0-9a-f]+$/.test(w.location.hash));
check('conversation appears in sidebar', await waitFor(() => $('.conv a')));

await waitFor(() => !$('.composer textarea').disabled);
box.value = 'what is the capital of australia'; $('.composer form').requestSubmit();
check('unsupported question shows the "no matching passages" notice', await waitFor(() => $$('.nosrc').length === 1));
check('…and has no citation buttons in that answer', $$('.msg.assistant').at(-1).querySelectorAll('.cite').length === 0);

await waitFor(() => !$('.composer textarea').disabled);
box.value = 'XSS test'; $('.composer form').requestSubmit();
await waitFor(() => $$('.msg.assistant').length >= 3 && !$('.composer textarea').disabled);
const last = $$('.msg.assistant').at(-1);
check('XSS: no <script>/onerror/javascript: survives in rendered output', !last.querySelector('script') && !last.innerHTML.includes('onerror') && !last.innerHTML.includes('javascript:') && w.__pwned === undefined, last.innerHTML.slice(0, 200));
check('code span a[9] kept, bogus [7] citation removed', last.textContent.includes('a[9]') && !last.textContent.includes('[7]'));

// reload the conversation from the server (persistence)
const hash = w.location.hash; await go('#/settings'); await go(hash);
check('reloading the chat restores all messages', await waitFor(() => $$('.msg').length >= 6));

await go('#/settings');
check('settings page renders configuration status', await waitFor(() => $('h1')?.textContent === 'Settings' && $('.btn')));
$$('button').find(b => b.textContent.includes('Test embedding')).click();
check('embedding self-test reports success', await waitFor(() => $('main').textContent.includes('Embedding model works')));


// ───────────── bug-fix coverage ─────────────
const V = w.__vault, F = (name, size = 5) => new w.File(['x'.repeat(size)], name);
// 1) folders: classification
const cls = V.classifyFiles([{ file: F('a.md'), path: 'a.md' }, { file: F('p.png'), path: 'imgs/p.png' }, { file: F('config'), path: '.git/config' },
  { file: F('n.md'), path: 'node_modules/x/n.md' }, { file: F('e.md', 0), path: 'e.md' }, { file: F('big.pdf', 50), path: 'big.pdf' },
  { file: F('b.txt'), path: 'notes/b.txt' }], 20);
check('folder: keeps supported files only', cls.keep.map(k => k.path).join() === 'a.md,notes/b.txt', JSON.stringify(cls.keep.map(k => k.path)));
check('folder: skips png / hidden / empty / too-big with reasons', cls.skipped.unsupported.length === 1 && cls.skipped.hidden.length === 2 && cls.skipped.empty.length === 1 && cls.skipped.toobig.length === 1);
// 2) folders: recursive drop walk (readEntries returns results in chunks)
const fileEntry = (name, size = 5) => ({ isFile: true, isDirectory: false, name, file: cb => cb(F(name, size)) });
const dirEntry = (name, kids, chunk = 2) => ({ isFile: false, isDirectory: true, name, createReader() { let i = 0; return { readEntries: cb => { const part = kids.slice(i, i + chunk); i += chunk; setTimeout(() => cb(part), 0); } }; } });   // async, like real browsers
const tree = dirEntry('course', [fileEntry('a.md'), fileEntry('b.md'), fileEntry('c.md'), dirEntry('week1', [fileEntry('d.md')]), dirEntry('node_modules', [fileEntry('junk.js')])]);
const dropped = await V.collectDropped({ items: [{ kind: 'file', webkitGetAsEntry: () => tree }], files: [] });
check('folder drop: walks nested folders incl. chunked readEntries', dropped.items.map(i => i.path).sort().join() === 'course/a.md,course/b.md,course/c.md,course/week1/d.md', dropped.items.map(i => i.path).join());
check('folder drop: junk folders skipped', dropped.skippedDirs.join() === 'course/node_modules');
const plain = await V.collectDropped({ items: [{ kind: 'file', webkitGetAsEntry: () => null }], files: [F('solo.md')] });
check('plain file drop still works (no entry API)', plain.items.length === 1 && plain.items[0].path === 'solo.md');

// 3) instruction files: badge, toggle, chat chip
await go(`#/kbs/${kb.id}`);
await waitFor(() => $('table') && $('.badge.ready'));
const toInstr = $$('button').find(b => b.textContent === 'Use as instructions'); toInstr.click();
check('toggle → "Instructions" badge appears on the file', await waitFor(() => $('.badge.instr')));
check('toggle button flips to "Use as reference"', await waitFor(() => $$('button').some(b => b.textContent === 'Use as reference')));
await go(`#/chat/${sp.id}`);
check('chat header shows the instruction file chip', await waitFor(() => [...w.document.querySelectorAll('.chat-h .chip')].some(c => c.textContent.includes('policy.md'))));
await go(`#/kbs/${kb.id}`); await waitFor(() => $('.badge.instr'));
$$('button').find(b => b.textContent === 'Use as reference').click();
check('toggle back removes the badge', await waitFor(() => !$('.badge.instr')));

// 4) Groq key rejected: calm notice, still usable
fs.writeFileSync(FLAG, '1');
await fetch(BASE + '/api/models?refresh=true');
await go('#/specialists/new');
check('rejected key: calm notice instead of an error', await waitFor(() => $('.notice')?.textContent.includes('rejected')));
check('notice explains the fix and links to Settings', $('.notice').textContent.includes('backend/.env') && !!$('.notice a[href="#/settings"]'));
check('a manual model field is offered', !!$('input[name=model]'));
$('input[name=name]').value = 'Saved Without Model'; $('form').requestSubmit();
check('specialist can still be saved without the model list', await waitFor(() => /#\/specialists\/[0-9a-f]+$/.test(w.location.hash) && !w.location.hash.endsWith('/new')));
await go('#/settings');
check('settings lists every major provider', await waitFor(() => ['OpenAI', 'Anthropic', 'Google Gemini', 'Groq', 'Ollama', 'OpenRouter', 'Mistral', 'xAI', 'DeepSeek'].every(n => $$('.pcard h3').some(x => x.textContent.startsWith(n)))));
const cloudCards = () => $$('.pcard').filter(c => !c.querySelector('h3').textContent.startsWith('Ollama'));
check('every cloud provider shows a labelled API key box', cloudCards().length === 8 && cloudCards().every(c => c.querySelector('label.keylabel')?.textContent === 'API key' && c.querySelector('input[type=password]')));
const openaiCard = () => cloudCards().find(c => c.querySelector('h3').textContent === 'OpenAI');
const keyBox = openaiCard().querySelector('input[type=password]');
keyBox.value = 'sk-live-ui-smoke-9876';
openaiCard().querySelector('form.keyform').requestSubmit();
check('saving a key masks it and marks it as app-saved', await waitFor(() => openaiCard().textContent.includes('Key ending …9876, saved in Vault.AI settings')));
check('the pasted key is never sent back to the page', !w.document.body.textContent.includes('sk-live-ui-smoke-9876'));
const savedProvider = (await (await fetch(BASE + '/api/providers')).json()).find(p => p.id === 'openai');
check('server stores the app key without returning the secret', savedProvider.source === 'app' && savedProvider.last4 === '9876' && savedProvider.configured);
const removedProvider = await (await fetch(BASE + '/api/providers/openai/key', { method: 'DELETE' })).json();
check('removing the saved key returns the provider to needs-setup', !removedProvider.configured && removedProvider.source === null);
const groqCard = () => $$('.pcard').find(c => c.querySelector('h3').textContent.startsWith('Groq'));
check('a rejected key is flagged on the Groq card', await waitFor(() => groqCard()?.textContent.includes('key rejected')));
fs.unlinkSync(FLAG);
groqCard().querySelector('button').click();
check('"Test connection" reports success once the key works', await waitFor(() => groqCard().textContent.includes('Connected')));
await go('#/specialists/new');
check('model list loads again after the key is fixed', await waitFor(() => $('select[name=model] option[value=fake-model]')));


// ───────────── v3 coverage ─────────────
await go('#/home');
check('home dashboard shows five stat tiles', await waitFor(() => $$('.tile').length === 5));
check('home shows the getting-started checklist with progress', await waitFor(() => $$('.step').length === 5 && $('.step.done')));
check('home lists recent conversations', await waitFor(() => $('.recent a')));
await go('#/specialists/new');
check('editor offers all nine providers incl. local Ollama', await waitFor(() => $$('select[name=provider] option').length === 9 && [...$('select[name=provider]').options].some(o => o.textContent.includes('Ollama'))));
await go(`#/chat/${sp.id}`);
await waitFor(() => $('.composer textarea') && !$('.composer textarea').disabled);
check('chat empty state suggests questions from your documents', await waitFor(() => $$('.state .btn').some(b => b.textContent.startsWith('Summarize'))));
$('.composer textarea').value = 'SLOW refund days after delivery return products'; $('.composer form').requestSubmit();
check('"Thinking…" shows while waiting for the first words', await waitFor(() => $('.thinking')?.textContent.includes('Thinking'), 3000));
await waitFor(() => $('.msg.assistant .md') && !$('.thinking') && !$('.composer textarea').disabled, 9000);
check('thinking indicator is replaced by the answer, with no blinking cursor', !$('.thinking') && !$('.caret') && !!$('.msg.assistant .md'));
check('sources use plain words', await waitFor(() => $('.sources-h')?.textContent === 'Sources used in this answer'));
check('the confusing "not cited" wording is gone', !w.document.body.textContent.toLowerCase().includes('not cited'));
await go('#/settings');
const cb = await waitFor(() => $('#pref-sources')); cb.click(); await sleep(400);
check('Settings toggle turns sources off (saved on the server)', (await (await fetch(BASE + '/api/preferences')).json()).show_sources === false);
await go(`#/chat/${sp.id}`);
await waitFor(() => $('.composer textarea') && !$('.composer textarea').disabled);
$('.composer textarea').value = 'refund days after delivery return products'; $('.composer form').requestSubmit();
await waitFor(() => $('.msg.assistant .md') && !$('.thinking') && !$('.composer textarea').disabled, 9000);
check('with sources off: no source list, no citation buttons, no notice', !$('.sources') && !$('.cite') && !$('.nosrc'));
await go('#/settings'); (await waitFor(() => $('#pref-sources'))).click(); await sleep(400);
check('toggle back on restores sources', (await (await fetch(BASE + '/api/preferences')).json()).show_sources === true);

await go('#/nope');
check('unknown route shows a friendly page', await waitFor(() => $('main').textContent.includes('Page not found')));
check('no JavaScript errors were logged', errors.length === 0, errors.join(' | '));
console.log(failures ? `\n${failures} FAILED` : '\nall UI smoke checks passed');
process.exit(failures ? 1 : 0);
