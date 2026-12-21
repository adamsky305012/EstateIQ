const form = document.getElementById('estimateForm');
const submitButton = document.getElementById('submitButton');
const toast = document.getElementById('toast');
let toastTimer;

function notify(message) {
  toast.textContent = message;
  toast.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove('show'), 3600);
}
function money(value) {
  return new Intl.NumberFormat('en-US', {style:'currency', currency:'USD', maximumFractionDigits:0}).format(value);
}
function prettyModel(name) {
  return name === 'HistGradientBoostingRegressor' ? 'Hist. Gradient Boosting' : name === 'RandomForestRegressor' ? 'Random Forest' : (name || 'Awaiting model');
}

async function checkHealth() {
  const status = document.getElementById('serviceStatus');
  try {
    const response = await fetch('/healthz');
    const data = await response.json();
    status.textContent = data.artifact_loaded ? 'Online' : 'Needs training';
    status.style.color = data.artifact_loaded ? '#4b9b75' : '#c28a4b';
  } catch {
    status.textContent = 'Offline';
    status.style.color = '#bd765e';
  }
}

async function loadMetrics() {
  try {
    const response = await fetch('/metrics');
    if (!response.ok) return;
    const data = await response.json();
    document.getElementById('datasetSize').textContent = Number(data.observations).toLocaleString('en-US');
    document.getElementById('selectedModel').textContent = prettyModel(data.selected_model);
    const selected = data.models[data.selected_model];
    if (selected) {
      document.getElementById('r2Score').textContent = selected.r2.toFixed(3);
      document.getElementById('r2Track').style.width = `${Math.max(0, Math.min(100, selected.r2 * 100))}%`;
    }
    const rows = Object.entries(data.models).map(([name, scores]) => {
      const winner = name === data.selected_model;
      return `<tr><td>${prettyModel(name)}</td><td>${scores.mae.toFixed(3)}</td><td>${scores.rmse.toFixed(3)}</td><td>${scores.r2.toFixed(3)}</td><td>${winner ? '<span class="winner-tag">SELECTED</span>' : '<span style="color:#9ba69e">Evaluated</span>'}</td></tr>`;
    }).join('');
    document.getElementById('benchmarkRows').innerHTML = rows;
    document.getElementById('modelName').textContent = prettyModel(data.selected_model);
    document.getElementById('benchmarkStatus').textContent = 'Benchmark report loaded';
    loadInsights();
  } catch (error) {
    console.info('Model metrics not available yet.', error);
  }
}

async function loadInsights() {
  try {
    const response = await fetch('/insights');
    if (!response.ok) return;
    const data = await response.json();
    const entries = Object.entries(data.feature_importance).slice(0, 8);
    const max = Math.max(...entries.map(([, value]) => Number(value)), 0.000001);
    document.getElementById('importanceBars').innerHTML = entries.map(([name, value]) => {
      const pct = Math.max(2, Number(value) / max * 100);
      const label = ({MedInc:'Median income', HouseAge:'House age', AveRooms:'Average rooms', AveBedrms:'Average bedrooms', Population:'Population', AveOccup:'Household size', Latitude:'Latitude', Longitude:'Longitude'})[name] || name;
      return `<div class="importance-row"><span>${label}</span><div class="importance-track"><i style="width:${pct}%"></i></div><b>${Number(value).toFixed(3)}</b></div>`;
    }).join('');
  } catch (error) { console.info('Feature insights not available yet.', error); }
}

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  if (!form.reportValidity()) return;
  const payload = Object.fromEntries(new FormData(form).entries());
  for (const key of Object.keys(payload)) payload[key] = Number(payload[key]);
  submitButton.disabled = true;
  submitButton.querySelector('span').textContent = 'Calculating…';
  try {
    const response = await fetch('/inference', {
      method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload)
    });
    const result = await response.json();
    if (!response.ok) {
      const detail = Array.isArray(result.detail) ? result.detail.map(item => `${item.loc?.at(-1) || 'Input'}: ${item.msg}`).join(' · ') : result.detail;
      throw new Error(detail || 'The service could not process this profile.');
    }
    document.getElementById('priceLabel').textContent = 'ESTIMATED DISTRICT MEDIAN';
    document.getElementById('priceValue').innerHTML = `${money(result.estimated_price_usd)}<span> USD</span>`;
    document.getElementById('priceSubtitle').textContent = `Model output: ${result.prediction.toFixed(2)} × $100,000`;
    document.getElementById('modelName').textContent = prettyModel(result.model);
    document.getElementById('resultCard').scrollIntoView({behavior:'smooth', block:'nearest'});
    notify('Your estimate is ready.');
  } catch (error) {
    notify(error.message || 'Could not connect to the model service.');
  } finally {
    submitButton.disabled = false;
    submitButton.querySelector('span').textContent = 'Calculate estimate';
  }
});

document.getElementById('helpButton').addEventListener('click', () => document.getElementById('helpModal').hidden = false);
document.getElementById('closeModal').addEventListener('click', () => document.getElementById('helpModal').hidden = true);
document.getElementById('helpModal').addEventListener('click', (event) => {
  if (event.target.id === 'helpModal') event.currentTarget.hidden = true;
});

checkHealth();
loadMetrics();
