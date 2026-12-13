const $ = (id) => document.getElementById(id);
const state = { cards: [], card: null, match: null, detail: null, selection: 0, jobTimer: null, today: '', trainedAt: null };
const asText = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
})[c]);
const pct = (p) => p == null ? '—' : (p * 100).toFixed(1) + '%';
const fmt = (value, places = 2) => value == null ? '—' : Number(value).toFixed(places);
const formatDate = (d) => d ? new Date(d + 'T12:00:00Z').toLocaleDateString('en-US', {
  month: 'short', day: 'numeric', year: 'numeric', timeZone: 'UTC',
}) : '—';
const timeLabel = (d) => new Date(d).toLocaleString('en-US', {
  month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit',
  timeZone: 'America/New_York', timeZoneName: 'short',
});
const nameOf = (f) => f?.name || 'TBD';
const initials = (name) => name.trim().split(/\s+/).slice(0, 2).map((n) => n[0]).join('').toUpperCase();

async function request(path, values) {
  const options = values === undefined ? { cache: 'no-store' } : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(values),
  };
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : 'Could not load this request.');
  return result;
}

function notice(id, message, status) {
  const el = $(id);
  el.hidden = !message;
  el.textContent = message || '';
  if (status) el.className = 'notice job ' + status;
}

function showHeader(data) {
  $('history').textContent = 'Fight data through ' + formatDate(data.model.history_through);
  notice('feed-message', data.feed_error || data.model.history_note || '');
  const model = data.model;
  $('feedback').innerHTML = '<strong id="feedback-title">Saved forecast results</strong>' +
    ['ukab', 'blend'].map((k) => {
      const f = data.feedback[k];
      const name = k === 'ukab' ? 'UKAB' : '75/25';
      return f.bouts
        ? `<span>${name} · ${f.correct}/${f.bouts} correct · Brier ${fmt(f.brier, 3)} · Log loss ${fmt(f.log_loss, 3)}</span>`
        : `<span>${name} · Awaiting verified results</span>`;
    }).join('') +
    `<span title="Last date used by the XGBoost trees and calibration">Trained ${formatDate(model.trained_through)} · Calibrated ${formatDate(model.calibrated_through)}</span>`;
  jobState(data.job);
}

function preferred(cards) {
  return cards.find((c) => c.day === state.today)
    || [...cards].reverse().find((c) => c.day >= state.today)
    || cards[0];
}

async function load(refresh = true) {
  const data = await request('/api/dashboard');
  showHeader(data);
  state.cards = data.cards;
  state.today = data.today;
  state.trainedAt = data.model.trained_at;
  const select = $('event-select');
  const next = state.cards.find((c) => c.id === state.card?.id) || preferred(state.cards);
  select.innerHTML = '';
  for (const card of data.cards) {
    const option = document.createElement('option');
    option.value = card.id;
    option.textContent = `${formatDate(card.day)} · ${card.name}`;
    select.append(option);
  }
  select.disabled = !next;
  if (!next) {
    select.append(new Option('No verified UFCStats cards', ''));
    $('fights').innerHTML = '<p class="soft padded">Waiting for the UFCStats schedule.</p>';
    $('matchup').setAttribute('aria-busy', 'false');
    return;
  }
  select.value = next.id;
  if (refresh || state.card?.id !== next.id) await selectCard(next.id);
}

function eventHeader(card) {
  $('event-title').textContent = card.name;
  $('event-meta').textContent = [formatDate(card.day), card.venue].filter(Boolean).join(' · ');
  $('event-state').textContent = ({ completed: 'Completed', in_progress: 'In progress', scheduled: 'Scheduled' })[card.state] || 'UFCStats';
}

async function selectCard(id) {
  const token = ++state.selection;
  state.card = state.cards.find((c) => c.id === id);
  state.match = null;
  state.detail = null;
  eventHeader(state.card);
  $('fights').innerHTML = '<p class="soft padded">Loading matchups…</p>';
  $('details').innerHTML = '<p class="soft padded">Loading UFCStats card…</p>';
  $('matchup').setAttribute('aria-busy', 'true');
  try {
    const card = await request('/api/cards/' + id);
    if (state.selection !== token) return;
    state.card = card;
    eventHeader(card);
    const match = card.fights.find((f) => f.state === 'pre') || card.fights[0];
    if (match) await selectFight(match.id);
    else $('details').innerHTML = '<p class="soft padded">UFCStats has yet to list the matchups for this card.</p>';
  } catch (error) {
    if (state.selection !== token) return;
    $('fights').innerHTML = '<p class="soft padded">Matchups unavailable.</p>';
    $('details').innerHTML = '<p class="soft padded">' + asText(error.message) + '</p>';
  } finally {
    if (state.selection === token) $('matchup').setAttribute('aria-busy', 'false');
  }
}

function listFights() {
  const fights = state.card.fights || [];
  $('fight-count').textContent = fights.length + (fights.length === 1 ? ' bout' : ' bouts');
  $('fights').innerHTML = fights.map((f) => `<button type="button" class="fight" data-id="${asText(f.id)}" aria-pressed="${state.match?.id === f.id}">
    <span class="corners" aria-hidden="true"><i></i><i></i></span><span class="fight-text">
    <span class="fight-names">${f.fighters.map((p) => asText(p.name)).join(' vs. ')}</span>
    <span class="fight-weight">${asText(f.division)}</span></span>
    <span class="state">${f.state === 'post' ? 'Final' : f.day < state.today ? 'Pending' : 'Upcoming'}</span></button>`).join('');
}

const canForecast = (fight) => fight.state === 'pre' && fight.day >= state.today;

function needsForecast(detail) {
  return detail && canForecast(detail.fight)
    && (!detail.forecast || detail.forecast.model.trained_at !== state.trainedAt);
}

async function selectFight(id) {
  state.match = state.card.fights.find((f) => f.id === id);
  const token = ++state.selection;
  state.detail = { fight: state.match, forecast: null, result: null };
  listFights();
  renderMatch('Loading matchup…', true);
  try {
    const saved = await request(matchPath());
    if (state.selection !== token) return;
    state.detail = saved;
    renderMatch();
    if (needsForecast(saved)) await run(false);
  } catch (error) {
    if (state.selection === token) renderMatch(error.message);
  }
}

function matchPath() {
  return '/api/cards/' + state.card.id + '/fights/' + state.match.id;
}

function matchupBadge(fighter, right, record) {
  const name = asText(nameOf(fighter));
  return `<div class="fighter-badge ${right ? 'right' : ''}">
    <span class="initials" aria-hidden="true">${asText(initials(fighter.name))}</span>
    <div><h2>${name}</h2><p>${record == null ? '' : record + ' UFC bouts'}</p></div></div>`;
}

function probabilityRow(name, p, emphasis = false) {
  const a = p == null ? 0 : 100*p;
  return `<div class="prob ${emphasis ? 'blend' : ''}"><strong>${name}</strong>
    <span class="p-value a">${pct(p)}</span><span class="rail" aria-hidden="true">
    <i style="width:${a}%"></i><i style="width:${p == null ? 0 : 100 - a}%"></i></span>
    <span class="p-value b">${pct(p == null ? null : 1 - p)}</span></div>`;
}

function statsTable(stats) {
  const rows = [
    ['UFC bouts', 'ufc_bouts', (x) => x ?? '—'], ['UKAB Elo', 'elo', (x) => x ?? '—'],
    ['Sig. strikes landed / min', 'sig_landed', fmt], ['Sig. strikes absorbed / min', 'sig_absorbed', fmt],
    ['Significant strike accuracy', 'sig_accuracy', pct], ['Takedowns / 15 min', 'takedowns', fmt],
    ['Takedown defense', 'td_defense', pct], ['Reach', 'reach_cm', (x) => x == null ? '—' : fmt(x, 1) + ' cm'],
    ['Days since last fight', 'days_since_last', (x) => x ?? '—'],
  ];
  return `<h3 class="table-title">Fighter history</h3><table class="stats" aria-label="Fighter statistics">
    <tbody>${rows.map(([label, key, format]) => `<tr><th scope="row">${label}</th>
    <td>${format(stats[0][key])}</td><td>${format(stats[1][key])}</td></tr>`).join('')}</tbody></table>`;
}

function renderMatch(message = '', busy = false) {
  if (!state.detail) return;
  const { fight, forecast, result } = state.detail;
  const [a,b] = fight.fighters;
  const p = forecast?.blend_a ?? forecast?.ukab_a;
  const topPick = p == null ? '' : `<span class="pick">${asText((p >= .5 ? a : b).name)} · ${pct(Math.max(p, 1 - p))}</span>`;
  const winner = fight.fighters.find((f) => f.id === fight.winner);
  const outcome = fight.state === 'post'
    ? `<p class="outcome"><strong>${winner ? asText(winner.name) + ' won' : 'Official result'}</strong>
      ${fight.detail ? ' · ' + asText(fight.detail) : ''}</p>` : '';
  let scores = '';
  if (result) {
    const r = result.blend || result.ukab;
    scores = `<p class="small inline-note">Saved pick ${asText(r.pick)} (${pct(r.confidence)}) · ${r.correct ? 'Correct' : 'Incorrect'} · Brier ${fmt(r.brier, 3)} · Log loss ${fmt(r.log_loss, 3)}</p>`;
  }
  const disagreements = forecast?.market_a != null && (forecast.ukab_a >= .5) !== (forecast.market_a >= .5);
  let predictions = '<p class="small">Forecasts are saved when you select an upcoming matchup.</p>';
  if (forecast) {
    predictions = probabilityRow('UKAB alone', forecast.ukab_a)
      + probabilityRow('Kalshi', forecast.market_a)
      + probabilityRow('75/25 blend', forecast.blend_a, forecast.blend_a != null);
    if (disagreements) {
      predictions += `<p class="small inline-note">UKAB favors ${asText((forecast.ukab_a >= .5 ? a : b).name)}. Kalshi favors ${asText((forecast.market_a >= .5 ? a : b).name)}.</p>`;
    }
    const timings = [forecast.market ? 'Kalshi fetched ' + timeLabel(forecast.market.observed_at) : 'Forecast saved ' + timeLabel(forecast.issued_at)];
    if (!forecast.verified_pre_fight) timings.push('Same-day snapshot · start time unverified');
    predictions += `<p class="small inline-note">${timings.map(asText).join(' · ')}</p>`;
  } else if (fight.state === 'post') {
    predictions = '<p class="small">This matchup has no saved forecast.</p>';
  } else if (!canForecast(fight)) {
    predictions = '<p class="small">Awaiting the UFCStats result.</p>';
  }
  const controls = canForecast(fight) ? `<div class="match-controls">
    <button type="button" id="run-market" class="primary" ${busy ? 'disabled' : ''}>${forecast?.market ? 'Refresh Kalshi' : 'Get Kalshi odds'}</button>
  </div>` : '';
  const noticeHtml = message ? `<p class="small inline-note" role="status">${asText(message)}</p>` : '';
  $('matchup').setAttribute('aria-busy', String(busy));
  $('details').innerHTML = `<div class="match-top"><span class="match-meta">${asText(fight.division)}${fight.title ? ' · Title bout' : ''}</span>
    ${controls}</div><div class="faceoff">${matchupBadge(a,false,forecast?.stats?.[0]?.ufc_bouts)}
    <span class="vs" aria-hidden="true">VS</span>${matchupBadge(b,true,forecast?.stats?.[1]?.ufc_bouts)}</div>
    ${outcome}<div class="predictions"><div class="pred-heading"><h2>Win probabilities</h2>${topPick}</div>
    ${predictions}${scores}${noticeHtml}</div>${forecast?.stats ? statsTable(forecast.stats) : ''}`;
  $('run-market')?.addEventListener('click', () => run(true));
}

async function run(market) {
  const token = state.selection;
  renderMatch(market ? 'Fetching Kalshi odds…' : 'Running UKAB…', true);
  try {
    const prediction = await request(matchPath() + '/forecast', { market });
    if (state.selection !== token) return;
    state.detail = prediction;
    renderMatch();
  } catch (error) {
    if (state.selection === token) renderMatch(error.message);
  }
}

function jobState(job) {
  $('update').disabled = job.status === 'running';
  ['message', 'source_note'].some((key) => Boolean(job[key]))
    ? notice('update-status', [job.message, job.source_note].filter(Boolean).join(' '), job.status)
    : notice('update-status', '');
  if (job.status === 'running' && state.jobTimer == null) state.jobTimer = setTimeout(pollJob, 1800);
}

async function pollJob() {
  state.jobTimer = null;
  try {
    const result = await request('/api/model/update');
    jobState(result);
    if (result.status !== 'running') await refreshCard();
  } catch (e) {
    jobState({ status: 'error', message: e.message });
  }
}

async function refreshCard() {
  const token = state.selection;
  if (document.hidden || $('matchup').getAttribute('aria-busy') === 'true') return;
  await load(false);
  if (!state.match || token !== state.selection) return;
  const id = state.card.id;
  const matchup = state.match.id;
  const card = await request('/api/cards/' + id);
  if (token !== state.selection) return;
  state.card = card;
  eventHeader(card);
  const current = card.fights.find((f) => f.id === matchup);
  if (current && (current.state !== state.detail?.fight.state || current.winner !== state.detail?.fight.winner)) {
    await selectFight(matchup);
  } else {
    listFights();
    if (current && needsForecast(state.detail)) await run(false);
  }
}

$('event-select').addEventListener('change', (event) => selectCard(event.target.value));
$('fights').addEventListener('click', (event) => {
  const control = event.target.closest('button[data-id]');
  if (control) selectFight(control.dataset.id);
});
$('update').addEventListener('click', async () => {
  $('update').disabled = true;
  try {
    jobState(await request('/api/model/update', { refresh: true }));
  } catch (error) {
    jobState({ status: 'error', message: error.message });
  }
});
load().catch((error) => {
  notice('feed-message', error.message);
  $('matchup').setAttribute('aria-busy', 'false');
});
setInterval(() => refreshCard().catch(() => {}), 60000);
