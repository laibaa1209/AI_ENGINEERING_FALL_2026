const $ = (s) => document.querySelector(s);
const COLUMNS = [
  ['model', 'Model'], ['kind', 'Type'], ['modes', 'Mode'], ['runs', 'Runs'],
  ['success_rate_pct', 'Success %'], ['avg_live_latency_ms', 'Avg live latency (ms)'],
  ['total_solve_time_s', 'Total solve time (s)'], ['total_moves', 'Total moves'],
  ['avg_moves_solved', 'Avg moves (solved)'], ['avg_optimality_gap', 'Optimality gap'],
  ['avg_progress', 'Progress (stickers)'], ['avg_best_progress', 'Best progress'],
  ['api_calls', 'API calls'], ['cache_hits', 'Cache hits'], ['invalid_outputs', 'Invalid outputs'],
  ['total_cost_usd', 'Cost (USD)'],
];
const QUESTIONS = {
  q1: '1. Which model has the fastest per-decision time?',
  q2: '2. Which model has the highest solve rate?',
  q3: '3. Which has the shortest solutions, and what is the gap to optimum?',
  q4: '4. Did the fastest model also have the best quality?',
  q5: '5. Recommendation: fast model, frontier LLM, or hybrid?',
};
const charts = {};
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
Chart.defaults.font.family = '"Inter", system-ui, sans-serif';
Chart.defaults.font.size = 12;

function drawBar(id, label, labels, values) {
  if (charts[id]) charts[id].destroy();
  Chart.defaults.color = css('--muted');
  Chart.defaults.borderColor = css('--line');
  charts[id] = new Chart($(`#${id}`), {
    type: 'bar',
    data: { labels, datasets: [{ label, data: values, backgroundColor: css('--accent'), borderRadius: 6, maxBarThickness: 48 }] },
    options: { responsive: true, plugins: { legend: { display: false }, title: { display: true, text: label, align: 'start', color: css('--ink'), font: { size: 14, weight: '600' } } }, scales: { y: { beginAtZero: true } } },
  });
}

function render(data) {
  const table = $('#table');
  table.innerHTML = '';
  const head = table.createTHead().insertRow();
  COLUMNS.forEach(([, title]) => { const th = document.createElement('th'); th.textContent = title; head.appendChild(th); });
  const body = table.createTBody();
  data.rows.forEach((row) => {
    const tr = body.insertRow();
    COLUMNS.forEach(([key]) => { tr.insertCell().textContent = row[key] ?? '—'; });
  });
  const names = data.rows.map((r) => r.model);
  drawBar('latency', 'Avg live latency per move (ms)', names, data.rows.map((r) => r.avg_live_latency_ms));
  drawBar('moves', 'Avg moves when solved', names, data.rows.map((r) => r.avg_moves_solved));
  const dl = $('#answers');
  dl.innerHTML = '';
  Object.entries(QUESTIONS).forEach(([key, question]) => {
    const dt = document.createElement('dt'); dt.textContent = question;
    const dd = document.createElement('dd'); dd.textContent = data.answers[key];
    const box = document.createElement('div');
    box.append(dt, dd);
    dl.append(box);
  });
}

async function load() {
  const mode = $('#mode').value;
  render(await (await fetch(`/api/stats${mode ? `?mode=${mode}` : ''}`)).json());
}

async function init() {
  const cfg = await (await fetch('/api/config')).json();
  $('#overlay').textContent = `${cfg.student.name} · Roll No. ${cfg.student.roll_no}`;
  $('#mode').addEventListener('change', load);
  load();
}

init();
