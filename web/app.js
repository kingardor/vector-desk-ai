// Vector Desk AI web UI: the Talk view (his face) and the Lab (turns, timings, settings).
// No framework, no CDN: talks to the server over two WebSockets (/ws events, /audio mic+voice).

const $ = (id) => document.getElementById(id);
const body = document.body;
const icon = (name) => `<svg class="i"><use href="icons.svg#${name}"/></svg>`;
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const fmtS = (s) => (s == null ? '–' : `${s < 10 ? s.toFixed(2) : s.toFixed(1)} s`);
const clock = (t) => new Date(t * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });

const S = {
  timers: [], memory: [], sleeping: false, mode: null, state: 'starting', muted: false, followUntil: 0, settings: null, model: null, emotions: {},
  turns: [], ignored: [], ready: 'loading', voiceStatus: {}, sensors: null, pose: null, selected: null,
  micOn: false, liveCamera: false,
};

const STATUS = {
  starting: 'Starting up', idle: 'Waiting for his name', hearing: 'Listening…', transcribing: 'Catching that…',
  thinking: 'Thinking…', looking: 'Looking…', speaking: 'Talking', acting: 'Moving', muted: 'Muted',
  following: 'Yes? Listening for your request', sleeping: 'Sleeping · say his name to wake him',
};
const ACTION_LABEL = {
  forward: ['arrow-up', (a) => `Forward ${a || 5} cm`], back: ['arrow-down', (a) => `Back ${a || 5} cm`],
  turn_left: ['rotate-l', (a) => `Turn left ${a || 90}°`], turn_right: ['rotate-r', (a) => `Turn right ${a || 90}°`],
  head_up: ['arrow-up', () => 'Head up'], head_down: ['arrow-down', () => 'Head down'],
  lift_up: ['lift', () => 'Lift up'], lift_down: ['arrow-down', () => 'Lift down'],
  look: ['eye', () => 'Look'], dance: ['music', () => 'Dance'],
  nod: ['arrow-down', () => 'Nod'], shake_head: ['x', () => 'Shake head'], wave: ['hand', () => 'Wave'],
  spin: ['rotate-r', () => 'Spin'], look_around: ['eye', () => 'Look around'], go_home: ['zap', () => 'Back to charger'],
  sleep: ['history', () => 'Sleep'], wake_up: ['sparkles', () => 'Wake up'],
  set_timer: ['history', (a, t) => `Timer${t ? ` · ${t}` : ''}`], check_timers: ['history', () => 'Check timers'],
  cancel_timer: ['x', () => 'Cancel timer'], remember: ['heart', () => 'Remembered'], forget: ['trash', () => 'Forgot'],
  calculate: ['cpu', (a, t) => t || 'Maths'], flip_coin: ['sparkles', () => 'Coin flip'], roll_dice: ['sparkles', () => 'Dice'],
  pick_number: ['sparkles', () => 'Random number'], volume_up: ['volume', () => 'Louder'], volume_down: ['volume', () => 'Quieter'],
};
const KIND_COLOR = { pause: 'var(--k-pause)', stt: 'var(--k-stt)', llm: 'var(--k-llm)', say: 'var(--k-say)', move: 'var(--k-move)', tool: 'var(--k-tool)' };
const VOICES = [
  { id: 'omni', label: 'lfm3-omni', note: 'streamed sentence by sentence' },
  { id: 'vector', label: "Vector's own voice", note: 'the robot speaker' },
  { id: 'off', label: 'Off', note: 'captions only' },
];
const OMNI_VOICES = ['male-american-english', 'male-british-english', 'female-american-english', 'female-british-english'];

// ── Events socket ─────────────────────────────────────────────────────────
let ws;
function connect() {
  ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`);
  ws.onmessage = (e) => handle(JSON.parse(e.data));
  ws.onclose = () => { setSub('reconnecting…'); setTimeout(connect, 1500); };
}
const send = (cmd, data = {}) => ws?.readyState === 1 && ws.send(JSON.stringify({ cmd, ...data }));

function handle(ev) {
  switch (ev.type) {
    case 'snapshot':
      Object.assign(S, { mode: ev.mode, settings: ev.settings, model: ev.model, emotions: ev.emotions, turns: ev.turns,
        ignored: ev.ignored, ready: ev.ready, voiceStatus: ev.voice_status, sensors: ev.sensors, pose: ev.pose,
        muted: ev.muted, followUntil: ev.follow_until, liveCamera: ev.live_camera,
        timers: ev.timers || [], memory: ev.memory || [], sleeping: ev.sleeping });
      renderTimers(); renderMemory();
      body.classList.toggle('sim', ev.mode === 'sim');
      setState(ev.state);
      renderAll();
      setTab(body.dataset.tab);
      if (S.turns.length) {
        const t = S.turns.at(-1);
        showReply({ emotion: t.final?.emotion, say: t.final?.say, you: t.text, actions: t.final?.actions || [], looked: t.looked }, false);
        const lastLook = [...S.turns].reverse().find((x) => x.looked);
        if (lastLook) showLook(lastLook.id, lastLook.at);
      }
      break;
    case 'state': S.followUntil = ev.follow_until; S.muted = ev.muted; setState(ev.state); break;
    case 'turn_start': clearLook(); break;
    case 'reply': showReply(ev, true); addHistory(ev); break;
    case 'look': showLook(ev.turn); break;
    case 'action': markAction(ev); break;
    case 'turn':
      S.turns.push(ev.turn); S.turns = S.turns.slice(-60); S.model = ev.model;
      renderTurns(); renderModel();
      if (S.selected == null || S.selected === S.turns.at(-2)?.id) selectTurn(ev.turn.id);
      break;
    case 'ignored': S.ignored = ev.ignored; renderIgnored(); break;
    case 'ready': S.ready = ev.ready; S.model = ev.model; renderReady(); renderModel(); break;
    case 'settings': Object.assign(S, { settings: ev.settings, voiceStatus: ev.voice_status }); renderSettings(); break;
    case 'robot': if (ev.pose) S.pose = ev.pose; if (ev.sensors) S.sensors = ev.sensors; renderDesk(); renderBattery(); break;
    case 'sensors': S.sensors = ev.sensors; renderBattery(); renderDesk(); renderSimControls(); break;
    case 'mute': S.muted = ev.muted; body.classList.toggle('muted', S.muted); renderMic(); break;
    case 'reset': $('history').innerHTML = ''; toast('Vector forgot the conversation.'); break;
    case 'error': toast(ev.message); break;
    case 'timers': S.timers = ev.timers; renderTimers(); break;
    case 'memory': S.memory = ev.memory; renderMemory(); break;
    case 'sleep': S.sleeping = ev.sleeping; break;
    case 'volume': if (S.settings) { S.settings.volume = ev.volume; renderSettings(); } break;
    case 'stopped': toast('Stopped.'); break;
  }
}

// ── State, face, captions ─────────────────────────────────────────────────
function setState(state) {
  S.state = state;
  body.dataset.state = state;
  $('status').textContent = STATUS[state] || state;
  $('stop').hidden = !['thinking', 'looking', 'speaking', 'acting', 'transcribing'].includes(state);
  if (['idle', 'muted', 'sleeping'].includes(state)) setFace(state === 'sleeping' ? 'sleepy' : null);
}
function setFace(emotion) {
  const e = emotion && S.emotions[emotion];
  body.dataset.face = e ? e.face : 'neutral';
  const hue = e ? e.hue : 0.85, sat = e ? e.sat : 1;
  document.documentElement.style.setProperty('--hue', Math.round(hue * 360));
  document.documentElement.style.setProperty('--sat', `${Math.round(Math.max(sat, 0.35) * 100)}%`);
}
function showReply(ev, fresh) {
  if (!ev.say && !ev.emotion) return;
  setFace(ev.emotion);
  const you = $('you');
  you.hidden = !ev.you;
  if (ev.you) you.innerHTML = `<b>You</b> · ${esc(ev.you)}`;
  const say = $('say');
  say.textContent = ev.say || '…';
  say.classList.remove('fresh'); if (fresh) { void say.offsetWidth; say.classList.add('fresh'); }
  const chips = [];
  if (ev.emotion && S.emotions[ev.emotion]) chips.push(`<span class="chip emo">${esc(S.emotions[ev.emotion].label)}</span>`);
  if (ev.looked) chips.push(`<span class="chip">${icon('eye')}Looked</span>`);
  (ev.tools || []).forEach((a) => {
    const [ic] = ACTION_LABEL[a.do] || ['zap'];
    const shown = (a.result || a.do).replace(/^remembered: /, 'remembered · ').replace(/^forgot: /, 'forgot · ');
    chips.push(`<span class="chip tool" title="${esc(a.do)}">${icon(ic)}${esc(shown.length > 48 ? shown.slice(0, 46) + '…' : shown)}</span>`);
  });
  (ev.actions || []).forEach((a, i) => {
    const [ic, label] = ACTION_LABEL[a.do] || ['zap', () => a.do];
    chips.push(`<span class="chip" data-i="${i}" data-do="${a.do}">${icon(ic)}${esc(label(a.amount, a.text))}</span>`);
  });
  $('chips').innerHTML = chips.join('');
}
function markAction(ev) {
  const chip = [...$('chips').querySelectorAll('.chip[data-do]')].find((c) => c.dataset.do === ev.action.do && !c.classList.contains('done'));
  if (!chip) return;
  chip.classList.add('done', ev.skipped ? 'skip' : 'now');
  if (ev.skipped) chip.title = `Skipped: ${ev.skipped}`;
}
function showLook(turnId, at) {
  $('look-img').src = `/look/${turnId}.jpg`;
  $('look-cap').textContent = `What he saw · ${(at ? new Date(at * 1000) : new Date()).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`;
  $('look').hidden = false;
}
function clearLook() { /* keep the last look visible until a new one replaces it */ }
function addHistory(ev) {
  const ol = $('history');
  if (ev.you) ol.insertAdjacentHTML('beforeend', `<li class="you"><b>You</b> · ${esc(ev.you)}</li>`);
  const label = S.emotions[ev.emotion]?.label || ev.emotion || '';
  ol.insertAdjacentHTML('beforeend', `<li class="vec"><em>${esc(label)}</em>${esc(ev.say)}</li>`);
  ol.scrollTop = ol.scrollHeight;
}

// ── Header bits ───────────────────────────────────────────────────────────
function setSub(text) { $('sub').textContent = text; }
function renderSub() {
  setSub(`${S.mode === 'sim' ? 'simulated' : 'on your desk'} · ${S.model?.id || 'lfm3-omni'}`);
}
function renderBattery() {
  const b = S.sensors?.battery;
  const el = $('battery');
  if (b == null) return;
  el.style.setProperty('--b', b);
  el.lastElementChild.textContent = `${Math.round(b * 100)}%${S.sensors.charging ? ' · charging' : ''}`;
  el.classList.toggle('low', b < 0.2);
}
function renderReady() {
  const loading = S.ready === 'loading', failed = typeof S.ready === 'string' && S.ready.startsWith('error');
  $('warm').hidden = !loading && !failed;
  $('warm').lastElementChild.textContent = failed ? 'Model unavailable: is Ollama running?' : 'Loading lfm3-omni';
}

// ── Desk (simulator) ──────────────────────────────────────────────────────
function renderDesk() {
  const p = S.pose; if (!p) return;
  $('bot').setAttribute('transform', `translate(${p.x.toFixed(1)} ${(-p.y).toFixed(1)}) rotate(${p.heading.toFixed(1)})`);
  $('bot-lift').setAttribute('y', -52 - p.lift * 14);
  $('bot-lift').classList.toggle('up', p.lift > 0.5);
  const eye = `hsl(${Math.round(p.eye_hue * 360)} ${Math.round(Math.max(p.eye_sat, .35) * 100)}% 62%)`;
  $('bot-eye-l').style.fill = eye; $('bot-eye-r').style.fill = eye;
  $('desk').classList.toggle('cliff', !!S.sensors?.cliff);
  const anim = p.animation ? ` · ${p.animation}` : '';
  $('desk-cap').textContent = `head ${Math.round(p.head)}° · arm ${p.lift > 0.5 ? 'up' : p.lift > 0.05 ? 'mid' : 'down'}${S.sensors?.cliff ? ' · edge!' : ''}${anim}`;
}

// ── Lab: turns ────────────────────────────────────────────────────────────
function renderTurns() {
  const list = $('turn-list');
  $('turn-count').textContent = S.turns.length;
  $('turns-empty').hidden = S.turns.length > 0;
  list.innerHTML = [...S.turns].reverse().map((t) => `
    <li><button data-id="${t.id}" aria-current="${t.id === S.selected}">
      <p>${esc(t.text)}</p><span class="ms ${t.total_s > 3 ? 'slow' : ''}">${fmtS(t.total_s)}</span>
      <small>${t.source} · ${clock(t.at)}${t.looked ? ' · camera' : ''}</small></button></li>`).join('');
}
$('turn-list').addEventListener('click', (e) => { const b = e.target.closest('button[data-id]'); if (b) selectTurn(+b.dataset.id); });

function renderIgnored() {
  $('ignored').innerHTML = [...S.ignored].reverse().map((i) =>
    `<li><b>“${esc(i.text)}”</b>${i.near >= 0.6 ? `<span class="near" title="closest to a wake word: ${i.near}">near ${i.near}</span>` : ''}</li>`).join('')
    || '<li>nothing yet</li>';
}

function jsonHtml(raw) {
  let obj; try { obj = JSON.parse(raw); } catch { return esc(raw); }
  return esc(JSON.stringify(obj, null, 2))
    .replace(/&quot;(\w+)&quot;:/g, '<span class="k">"$1"</span>:')
    .replace(/: &quot;(.*?)&quot;/g, ': <span class="s">"$1"</span>')
    .replace(/: (-?\d+(\.\d+)?)/g, ': <span class="n">$1</span>');
}

function selectTurn(id) {
  S.selected = id;
  const t = S.turns.find((x) => x.id === id);
  renderTurns();
  $('detail-empty').hidden = !!t; $('detail-body').hidden = !t;
  if (!t) return;
  const f = t.final || {};
  $('d-title').textContent = `Turn · ${clock(t.at)}`;
  $('d-meta').textContent = t.source;
  $('d-q').textContent = `You · ${t.text}`;
  $('d-a').innerHTML = `<em>${esc(f.emotion || '')}</em>${esc(f.say || '')}`;
  $('d-total').textContent = `${fmtS(t.total_s)} end to end`;

  const total = Math.max(t.total_s, ...t.stages.map((s) => s.start + s.seconds), 0.01);
  $('d-wf').innerHTML = t.stages.map((s) => `
    <div class="wf-row"><span><i class="sw" style="background:${KIND_COLOR[s.kind]}"></i>${esc(s.name)}</span>
    <span class="wf-track"><b style="left:${(s.start / total) * 100}%;width:${(s.seconds / total) * 100}%;background:${KIND_COLOR[s.kind]}"></b></span>
    <span>${fmtS(s.seconds)}</span></div>`).join('');
  const ticks = [0, total / 3, (2 * total) / 3, total].map((v) => `<span>${v === 0 ? '0' : `${v.toFixed(1)} s`}</span>`).join('');
  $('d-axis').innerHTML = `<span></span><div>${ticks}</div><span></span>`;

  $('d-valid').innerHTML = t.first?.valid ? '<span class="ok">structured · valid</span>' : '<span class="bad">off-schema, recovered</span>';
  const steps = t.first?.steps || [];
  $('d-raw').innerHTML = steps.length
    ? steps.map((st) => `<span class="step">${esc(st.name)} · ${fmtS(st.seconds)}${st.guard ? ` · <span class="bad">guard: ${esc(st.guard)}</span>` : ''}</span>\n${jsonHtml(st.raw)}`).join('\n\n')
    : jsonHtml(t.first?.raw || '');
  $('d-raw2-wrap').hidden = !t.looked;
  if (t.looked) $('d-raw2').innerHTML = jsonHtml(t.final?.raw || '');
  $('d-look-card').hidden = !t.looked;
  if (t.looked) $('d-look').src = `/look/${t.id}.jpg`;

  const sp = t.spoken || {};
  const acts = (t.actions_done || []).filter((a) => !('result' in a)).map((a) => `${a.do}${a.amount ? ` ${a.amount}` : ''}${a.skipped ? ` (skipped: ${a.skipped})` : ''}`).join(', ') || 'none';
  const toolsDone = (t.actions_done || []).filter((a) => 'result' in a).map((a) => `${a.do} → ${a.result || '(nothing)'}`).join('; ') || 'none';
  $('d-facts').innerHTML = `
    <dt>Voice</dt><dd>${esc(sp.engine || '–')}${sp.error ? ` · <span class="bad">${esc(sp.error)}</span>` : ''}</dd>
    <dt>First sound</dt><dd>${fmtS(sp.first_audio_s)} after the reply</dd>
    <dt>Audio length</dt><dd>${fmtS(sp.audio_s)}</dd>
    <dt>Tokens</dt><dd>${t.first?.tokens ?? '–'}${t.looked ? ` + ${t.final?.tokens ?? '–'}` : ''}${t.first?.load_s > 0.5 ? ` · model load ${fmtS(t.first.load_s)}` : ''}</dd>
    <dt>Body</dt><dd>${esc(acts)}</dd>
    <dt>Tools</dt><dd>${esc(toolsDone)}</dd>`;
}

// ── Lab: settings ─────────────────────────────────────────────────────────
function optionHtml({ id, label, note, warn, lat, checked, disabled }) {
  return `<button class="opt" role="radio" data-id="${esc(id)}" aria-checked="${checked}" ${disabled ? 'aria-disabled="true"' : ''}>
    <span class="radio"></span><b>${esc(label)}</b>${lat != null ? `<span class="lat">${esc(lat)}</span>` : '<span></span>'}
    <small class="${warn ? 'warn' : ''}">${esc(note)}</small></button>`;
}
function renderModel() {
  const m = S.model; if (!m) return;
  $('model-card').innerHTML = `
    <div class="mc-head"><b>${esc(m.id)}</b><span class="${m.available ? 'ok' : 'bad'}">${m.available ? (S.ready === 'ready' ? 'ready' : esc(S.ready)) : 'not pulled · ollama pull lfm3-omni'}</span></div>
    <p>Hears, thinks and speaks. One model, all local.</p>
    <dl class="facts"><dt>Turns</dt><dd>${m.turns}</dd><dt>Think (median)</dt><dd>${fmtS(m.think_s)}</dd><dt>First sound (median)</dt><dd>${fmtS(m.voice_s)}</dd></dl>`;
  renderSub();
}
function renderOptions() {
  $('voices').innerHTML = VOICES.map((v) => {
    const err = S.voiceStatus?.[v.id];
    return optionHtml({ ...v, checked: v.id === S.settings.voice, disabled: !!err, note: err || v.note, warn: !!err });
  }).join('');
  $('omni-voice').innerHTML = OMNI_VOICES.map((v) => `<option value="${v}" ${v === S.settings.omni_voice ? 'selected' : ''}>${v.replace(/-/g, ' ')}</option>`).join('');
  $('omni-voice-field').hidden = S.settings.voice !== 'omni';
}
function renderSettings() {
  const s = S.settings; if (!s) return;
  renderModel(); renderOptions();
  $('wake-tags').innerHTML = s.wake_words.map((w) => `<span>${esc(w)}<button data-w="${esc(w)}" aria-label="Remove ${esc(w)}">${icon('x')}</button></span>`).join('');
  for (const [id, key, fmt] of [['vad', 'vad_threshold', (v) => v.toFixed(2)], ['pause', 'end_pause_s', (v) => `${v.toFixed(1)} s`], ['follow', 'follow_up_s', (v) => `${Math.round(v)} s`], ['volume', 'volume', (v) => `${Math.round(v * 100)}%`]]) {
    if (document.activeElement !== $(id)) $(id).value = s[key];
    $(`${id}-v`).textContent = fmt(+s[key]);
  }
  if (document.activeElement !== $('persona')) { $('persona').value = s.persona; $('persona-save').disabled = true; }
  $('persona-reset').hidden = !s.persona_edited;
  renderSub();
}
// Timers count down locally between server updates.
function renderTimers() {
  const now = Date.now() / 1000;
  $('timers').innerHTML = (S.timers || []).map((t) => {
    const left = Math.max(0, t.ends_at - now), m = Math.floor(left / 60), sec = Math.floor(left % 60);
    const h = Math.floor(m / 60), clock = h ? `${h}:${String(m % 60).padStart(2, '0')}:${String(sec).padStart(2, '0')}` : `${m}:${String(sec).padStart(2, '0')}`;
    return `<li class="${left < 10 ? 'soon' : ''}">${icon('history')}<b>${clock}</b>${esc(t.label || 'timer')}<button data-id="${t.id}" aria-label="Cancel ${esc(t.label || 'timer')}">${icon('x')}</button></li>`;
  }).join('');
}
setInterval(() => { if (S.timers?.length) renderTimers(); }, 500);
$('timers').addEventListener('click', (e) => { const b = e.target.closest('button[data-id]'); if (b) send('cancel_timer', { id: +b.dataset.id }); });

function renderMemory() {
  const facts = S.memory || [];
  $('memory-count').textContent = facts.length || '';
  $('memory').innerHTML = facts.length
    ? facts.map((f, i) => `<li><span>${esc(f)}</span><button data-i="${i}" aria-label="Forget: ${esc(f)}">${icon('x')}</button></li>`).join('')
    : '<li class="none">Nothing yet.</li>';
}
$('memory').addEventListener('click', (e) => { const b = e.target.closest('button[data-i]'); if (b) send('forget_fact', { index: +b.dataset.i }); });

function renderSimControls() {
  if (S.mode !== 'sim' || !S.sensors) return;
  if (document.activeElement !== $('sim-batt')) $('sim-batt').value = S.sensors.battery;
  $('sim-batt-v').textContent = `${Math.round(S.sensors.battery * 100)}%`;
  document.querySelectorAll('[data-sensor]').forEach((c) => { c.checked = !!S.sensors[c.dataset.sensor]; });
}
function renderAll() { renderSettings(); renderTurns(); renderIgnored(); renderReady(); renderBattery(); renderDesk(); renderSimControls(); renderMic(); }

const patch = (p) => send('settings', { patch: p });
$('voices').addEventListener('click', (e) => { const b = e.target.closest('.opt'); if (b && b.getAttribute('aria-disabled') !== 'true') patch({ voice: b.dataset.id }); });
$('omni-voice').addEventListener('change', () => patch({ omni_voice: $('omni-voice').value }));
$('wake-tags').addEventListener('click', (e) => { const b = e.target.closest('button[data-w]'); if (b) patch({ wake_words: S.settings.wake_words.filter((w) => w !== b.dataset.w) }); });
$('wake-form').addEventListener('submit', (e) => { e.preventDefault(); const v = $('wake-input').value.trim().toLowerCase(); if (v) patch({ wake_words: [...S.settings.wake_words, v] }); $('wake-input').value = ''; });
for (const [id, key] of [['vad', 'vad_threshold'], ['pause', 'end_pause_s'], ['follow', 'follow_up_s'], ['volume', 'volume']]) {
  $(id).addEventListener('input', () => { S.settings[key] = +$(id).value; renderSettings(); });
  $(id).addEventListener('change', () => patch({ [key]: +$(id).value }));
}
$('persona').addEventListener('input', () => { $('persona-save').disabled = $('persona').value === S.settings.persona; });
$('persona-save').addEventListener('click', () => { patch({ persona: $('persona').value }); $('persona').blur(); toast('Persona saved. It applies from the next turn.'); });
$('persona-reset').addEventListener('click', () => patch({ persona: null }));
$('memory-reset').addEventListener('click', () => send('reset'));
$('sim-batt').addEventListener('change', () => send('sim', { name: 'battery', value: +$('sim-batt').value }));
document.querySelectorAll('[data-sensor]').forEach((c) => c.addEventListener('change', () => send('sim', { name: c.dataset.sensor, value: c.checked })));
$('sim-touch').addEventListener('click', () => send('touch'));
$('sim-pose').addEventListener('click', () => send('sim', { name: 'reset_pose', value: true }));

// ── Tabs, drawer, typing, stop ────────────────────────────────────────────
function setTab(tab) {
  body.dataset.tab = tab;
  $('talk').hidden = tab !== 'talk'; $('lab').hidden = tab !== 'lab';
  $('tab-talk').setAttribute('aria-selected', tab === 'talk'); $('tab-lab').setAttribute('aria-selected', tab === 'lab');
  $('cam').src = tab === 'lab' && S.mode === 'sim' ? '/camera.mjpeg' : '';
  if (tab === 'lab' && S.selected == null && S.turns.length) selectTurn(S.turns.at(-1).id);
  history.replaceState(null, '', tab === 'lab' ? '#lab' : '#');
}
$('tab-talk').onclick = () => setTab('talk');
$('tab-lab').onclick = () => setTab('lab');
$('history-btn').onclick = () => { const open = $('drawer').hidden; $('drawer').hidden = !open; $('history-btn').setAttribute('aria-expanded', open); };
$('drawer-close').onclick = () => { $('drawer').hidden = true; $('history-btn').setAttribute('aria-expanded', false); };
$('type-form').addEventListener('submit', (e) => { e.preventDefault(); const t = $('type').value.trim(); if (t) { send('text', { text: t }); $('type').value = ''; } });
$('face').onclick = () => send('touch');
$('stop').onclick = () => send('abort');

let toastTimer;
function toast(msg) { const t = $('toast'); t.textContent = msg; t.hidden = false; clearTimeout(toastTimer); toastTimer = setTimeout(() => { t.hidden = true; }, 3500); }

// ── Microphone + voice (/audio) ───────────────────────────────────────────
let audioWs, micCtx, micStream, analyser, playCtx, playGain, playAt = 0, playRate = 24000, playVolume = 0.75;
const LEVELS = 12;
$('levels').innerHTML = '<i></i>'.repeat(LEVELS);

function openAudio() {
  audioWs = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/audio`);
  audioWs.binaryType = 'arraybuffer';
  audioWs.onmessage = (e) => {
    if (typeof e.data === 'string') {
      const m = JSON.parse(e.data);
      if (m.type === 'voice_start') { playRate = m.rate; playVolume = m.volume ?? 0.75; ensurePlayer(); playAt = Math.max(playAt, playCtx.currentTime + 0.05); }
      return;
    }
    playChunk(new Int16Array(e.data));
  };
  audioWs.onclose = (e) => { if (e.code === 4000) toast('The microphone moved to another tab.'); else setTimeout(openAudio, 1500); };
}
function ensurePlayer() {
  if (!playCtx) { playCtx = new AudioContext(); playGain = playCtx.createGain(); playGain.connect(playCtx.destination); }
  if (playCtx.state === 'suspended') playCtx.resume();
  playGain.gain.value = 0.25 + playVolume;  // 0..1 setting → 0.25..1.25 gain
}
function playChunk(pcm) {
  ensurePlayer();
  const buf = playCtx.createBuffer(1, pcm.length, playRate);
  const ch = buf.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 32768;
  const src = playCtx.createBufferSource();
  src.buffer = buf; src.connect(playGain);
  playAt = Math.max(playAt, playCtx.currentTime + 0.02);
  src.start(playAt);
  playAt += buf.duration;
}

async function startMic() {
  try {
    micStream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 } });
  } catch (err) {
    toast('Microphone blocked. Allow it in the browser to talk to Vector.');
    return;
  }
  micCtx = new AudioContext({ sampleRate: 16000 });
  await micCtx.audioWorklet.addModule('mic-worklet.js');
  const src = micCtx.createMediaStreamSource(micStream);
  const node = new AudioWorkletNode(micCtx, 'mic-frames');
  node.port.onmessage = (e) => { if (audioWs?.readyState === 1) audioWs.send(e.data); };
  analyser = micCtx.createAnalyser(); analyser.fftSize = 512;
  src.connect(node); src.connect(analyser);
  S.micOn = true; ensurePlayer(); renderMic(); drawLevels();
  if (S.muted) send('mute', { muted: false });
}
function renderMic() {
  body.classList.toggle('mic-on', S.micOn);
  body.classList.toggle('muted', S.muted);
  const mic = $('mic');
  mic.setAttribute('aria-pressed', S.micOn && !S.muted);
  mic.setAttribute('aria-label', !S.micOn ? 'Turn on the microphone' : S.muted ? 'Unmute' : 'Mute (hold to talk)');
  mic.innerHTML = icon(S.micOn && S.muted ? 'mic-off' : 'mic');
  $('hint').innerHTML = !S.micOn
    ? 'Turn on the mic, then say <b>“Vector”</b>, hold <b>Space</b>, or tap his face'
    : S.muted ? 'Muted. Vector hears nothing until you unmute.'
      : `Say <b>“${esc(capital(S.settings?.wake_words?.[0] || 'vector'))}”</b>, hold <b>Space</b> or the mic, or tap his face`;
}
const capital = (w) => w.charAt(0).toUpperCase() + w.slice(1);
function drawLevels() {
  const bars = $('levels').children, data = new Uint8Array(analyser.fftSize), hist = new Array(LEVELS).fill(0);
  const tick = () => {
    analyser.getByteTimeDomainData(data);
    let sum = 0; for (const v of data) sum += ((v - 128) / 128) ** 2;
    hist.push(S.muted ? 0 : Math.min(1, Math.sqrt(sum / data.length) * 6)); hist.shift();
    for (let i = 0; i < LEVELS; i++) bars[i].style.height = `${4 + hist[i] * 22}px`;
    requestAnimationFrame(tick);
  };
  tick();
}

// Mic button: click turns the mic on, then toggles mute; press and hold = push to talk.
let holdTimer, holding = false;
$('mic').addEventListener('pointerdown', () => {
  if (!S.micOn) return;
  holdTimer = setTimeout(() => { holding = true; pttStart(); }, 250);
});
$('mic').addEventListener('pointerup', () => {
  clearTimeout(holdTimer);
  if (!S.micOn) { startMic(); return; }
  if (holding) { holding = false; pttStop(); return; }
  send('mute', { muted: !S.muted });
});
$('mic').addEventListener('pointerleave', () => { clearTimeout(holdTimer); if (holding) { holding = false; pttStop(); } });

function pttStart() { if (S.micOn && !S.muted) { body.classList.add('ptt'); audioWs?.send(JSON.stringify({ type: 'ptt', on: true })); } }
function pttStop() { body.classList.remove('ptt'); audioWs?.send(JSON.stringify({ type: 'ptt', on: false })); }
const typing = () => ['INPUT', 'TEXTAREA'].includes(document.activeElement?.tagName);
let spaceDown = false;
addEventListener('keydown', (e) => {
  if (e.key === 'Escape') { send('abort'); return; }
  if (e.code === 'Space' && !typing() && body.dataset.tab === 'talk' && !e.repeat) {
    e.preventDefault(); spaceDown = true;
    if (!S.micOn) startMic(); else pttStart();
  }
});
addEventListener('keyup', (e) => { if (e.code === 'Space' && spaceDown) { spaceDown = false; pttStop(); } });

// ── Simulator camera: the webcam, if you let it ───────────────────────────
let camTimer, camStream;
$('webcam').addEventListener('click', async () => {
  if (camStream) { stopWebcam(); return; }
  try { camStream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 360 } }); }
  catch { toast('Camera blocked.'); return; }
  const video = Object.assign(document.createElement('video'), { srcObject: camStream, muted: true, playsInline: true });
  await video.play();
  const canvas = Object.assign(document.createElement('canvas'), { width: 640, height: 360 });
  const ctx = canvas.getContext('2d');
  camTimer = setInterval(() => {
    ctx.drawImage(video, 0, 0, 640, 360);
    canvas.toBlob((b) => b && fetch('/sim/camera', { method: 'POST', body: b, headers: { 'Content-Type': 'image/jpeg' } }), 'image/jpeg', 0.75);
  }, 500);
  $('webcam').setAttribute('aria-pressed', 'true');
  $('webcam').lastChild.textContent = 'Webcam is Vector’s camera';
  $('cam-cap').textContent = 'live webcam';
});
function stopWebcam() {
  clearInterval(camTimer); camStream?.getTracks().forEach((t) => t.stop()); camStream = null;
  $('webcam').setAttribute('aria-pressed', 'false');
  $('webcam').lastChild.textContent = 'Use webcam as Vector’s camera';
  $('cam-cap').textContent = 'placeholder image';
}

// ── Go ────────────────────────────────────────────────────────────────────
connect();
openAudio();
setTab(location.hash === '#lab' ? 'lab' : 'talk');
addEventListener('hashchange', () => setTab(location.hash === '#lab' ? 'lab' : 'talk'));
