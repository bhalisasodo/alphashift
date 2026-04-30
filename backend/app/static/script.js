const assetInput = document.querySelector('#asset-input');
const pulseButton = document.querySelector('#pulse-button');
const backtestButton = document.querySelector('#backtest-button');
const rawOutput = document.querySelector('#raw-output');

const pulseFields = {
  asset: document.querySelector('#pulse-asset'),
  state: document.querySelector('#pulse-state'),
  confidence: document.querySelector('#pulse-confidence'),
  transition: document.querySelector('#pulse-transition'),
  signal: document.querySelector('#pulse-signal'),
};

const backtestFields = {
  total: document.querySelector('#bt-total'),
  bh: document.querySelector('#bt-bh'),
  ann: document.querySelector('#bt-ann'),
  vol: document.querySelector('#bt-vol'),
  sharpe: document.querySelector('#bt-sharpe'),
  dd: document.querySelector('#bt-dd'),
};

const equityCanvas = document.querySelector('#equity-chart');
const stateCanvas = document.querySelector('#state-chart');
const tuningCanvas = document.querySelector('#tuning-chart');
const priceCanvas = document.querySelector('#price-chart');
let equityChart = null;
let stateChart = null;
let tuningChart = null;
let priceChart = null;
let controlButtons = [];

const signalScale = {
  strong_long: { value: 2, label: 'Strong Long', color: '#22c55e' },
  hold: { value: 1, label: 'Hold', color: '#60a5fa' },
  reduce_exposure: { value: 0, label: 'Reduce Exposure', color: '#f87171' },
  neutral: { value: 1, label: 'Neutral', color: '#94a3b8' },
};

function setRaw(message) {
  rawOutput.textContent = message;
}

function setBadge(id, state, text) {
  const badge = document.querySelector(`#${id}`);
  if (!badge) return;
  const existingSpinner = badge.querySelector('.status-spinner');
  if (existingSpinner) {
    existingSpinner.remove();
  }
  badge.textContent = text;
  badge.classList.remove('status-ready', 'status-loading', 'status-error');
  badge.classList.add(`status-${state}`);
  if (state === 'loading') {
    const spinner = document.createElement('span');
    spinner.className = 'status-spinner';
    badge.prepend(spinner);
  }
}

function setLoading(message) {
  controlButtons.forEach((button) => (button.disabled = true));
  setRaw(message);
}

function setIdle() {
  controlButtons.forEach((button) => (button.disabled = false));
}

function setPulse(data) {
  pulseFields.asset.textContent = data.asset;
  pulseFields.state.textContent = data.state;
  pulseFields.confidence.textContent = data.confidence.toFixed(2);
  pulseFields.transition.textContent = data.transition_probability.toFixed(2);
  pulseFields.signal.textContent = data.signal;
}

const priceFields = {
  last: document.querySelector('#price-last'),
  change: document.querySelector('#price-change'),
};

function setBacktest(data) {
  backtestFields.total.textContent = `${(data.metrics.total_return * 100).toFixed(2)}%`;
  backtestFields.bh.textContent = `${(data.metrics.buy_and_hold_return * 100).toFixed(2)}%`;
  backtestFields.ann.textContent = `${(data.metrics.annualized_return * 100).toFixed(2)}%`;
  backtestFields.vol.textContent = `${(data.metrics.annualized_volatility * 100).toFixed(2)}%`;
  backtestFields.sharpe.textContent = data.metrics.sharpe_ratio.toFixed(2);
  backtestFields.dd.textContent = `${(data.metrics.max_drawdown * 100).toFixed(2)}%`;
  drawEquityChart(data);
  drawStateChart(data);
}

function setPrice(data) {
  priceFields.last.textContent = `$${data.latest_price.toFixed(2)}`;
  const change = data.change_pct;
  priceFields.change.textContent = `${change >= 0 ? '+' : ''}${change.toFixed(2)}%`;
  priceFields.change.style.color = change >= 0 ? '#86efac' : '#fda4af';
  drawPriceChart(data);
}

function drawPriceChart(data) {
  const labels = data.timestamps.map((ts) => new Date(ts).toLocaleDateString());
  const chartData = {
    labels,
    datasets: [
      {
        label: 'Close Price',
        data: data.closes,
        borderColor: '#4ade80',
        backgroundColor: 'rgba(34, 197, 94, 0.16)',
        tension: 0.3,
        pointRadius: 0,
        borderWidth: 2,
      },
    ],
  };

  if (priceChart) {
    priceChart.data = chartData;
    priceChart.update();
    return;
  }

  priceChart = new Chart(priceCanvas, {
    type: 'line',
    data: chartData,
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: '#e2e8f0' } },
      },
      scales: {
        x: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148, 163, 184, 0.12)' } },
        y: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148, 163, 184, 0.12)' } },
      },
    },
  });
}

function drawEquityChart(data) {
  const labels = data.equity_curve.map((_, idx) => idx + 1);
  const chartData = {
    labels,
    datasets: [
      {
        label: 'Strategy Equity',
        data: data.equity_curve,
        borderColor: '#60a5fa',
        backgroundColor: 'rgba(96, 165, 250, 0.18)',
        tension: 0.24,
        pointRadius: 0,
        borderWidth: 2,
      },
      {
        label: 'Buy & Hold',
        data: data.buy_and_hold_curve,
        borderColor: '#fbbf24',
        backgroundColor: 'rgba(251, 191, 36, 0.14)',
        tension: 0.24,
        pointRadius: 0,
        borderWidth: 2,
      },
    ],
  };

  if (equityChart) {
    equityChart.data = chartData;
    equityChart.update();
    return;
  }

  equityChart = new Chart(equityCanvas, {
    type: 'line',
    data: chartData,
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: '#e2e8f0' } },
      },
      scales: {
        x: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148, 163, 184, 0.12)' } },
        y: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148, 163, 184, 0.12)' } },
      },
    },
  });
}

function drawStateChart(data) {
  const labels = data.signals.map((_, idx) => idx + 1);
  const values = data.signals.map((signal) => signalScale[signal]?.value ?? 1);
  const backgroundColors = data.signals.map((signal) => signalScale[signal]?.color ?? '#94a3b8');

  const chartData = {
    labels,
    datasets: [
      {
        label: 'Regime Signal',
        data: values,
        backgroundColor: backgroundColors,
        borderWidth: 0,
      },
    ],
  };

  if (stateChart) {
    stateChart.data = chartData;
    stateChart.update();
    return;
  }

  stateChart = new Chart(stateCanvas, {
    type: 'bar',
    data: chartData,
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label(context) {
              const signal = data.signals[context.dataIndex];
              return `${signal} (${context.parsed.y})`;
            },
          },
        },
      },
      scales: {
        x: { display: false, grid: { display: false } },
        y: {
          ticks: {
            callback(value) {
              if (value === 2) return 'Strong Long';
              if (value === 1) return 'Hold';
              if (value === 0) return 'Reduce Exposure';
              return value;
            },
            color: '#94a3b8',
            stepSize: 1,
          },
          min: -0.25,
          max: 2.25,
          grid: { color: 'rgba(148, 163, 184, 0.12)' },
        },
      },
    },
  });
}

async function fetchPulse(asset) {
  setBadge('pulse-status', 'loading', 'Loading');
  setLoading('Loading pulse...');
  try {
    const response = await fetch(`/api/pulse/${encodeURIComponent(asset)}`);
    if (!response.ok) {
      throw new Error(`Pulse request failed: ${response.status}`);
    }
    const data = await response.json();
    setPulse(data);
    setRaw(JSON.stringify(data, null, 2));
    setBadge('pulse-status', 'ready', 'Updated');
  } catch (error) {
    setRaw(error.message);
    setBadge('pulse-status', 'error', 'Error');
  } finally {
    setIdle();
  }
}

async function fetchBacktest(asset, components = 3) {
  setBadge('backtest-status', 'loading', 'Loading');
  setLoading('Loading backtest...');
  try {
    const response = await fetch(`/api/backtest/${encodeURIComponent(asset)}?components=${components}&limit=40&min_train_size=20`);
    if (!response.ok) {
      throw new Error(`Backtest request failed: ${response.status}`);
    }
    const data = await response.json();
    setBacktest(data);
    setRaw(JSON.stringify(data, null, 2));
    setBadge('backtest-status', 'ready', 'Updated');
  } catch (error) {
    setRaw(error.message);
    setBadge('backtest-status', 'error', 'Error');
  } finally {
    setIdle();
  }
}

async function fetchModelTune(asset, componentSizes) {
  setBadge('tuning-status', 'loading', 'Tuning');
  setLoading('Tuning model...');
  const query = `component_sizes=${componentSizes.join(',')}&limit=40&min_train_size=20`;
  try {
    const response = await fetch(`/api/model/tune/${encodeURIComponent(asset)}?${query}`);
    if (!response.ok) {
      throw new Error(`Model tuning request failed: ${response.status}`);
    }
    const data = await response.json();
    setTuningChart(data);
    document.querySelector('#tuning-message').textContent = `Compared component sizes: ${componentSizes.join(', ')}`;
    setRaw(JSON.stringify(data, null, 2));
    setBadge('tuning-status', 'ready', 'Finished');
  } catch (error) {
    setRaw(error.message);
    setBadge('tuning-status', 'error', 'Error');
  } finally {
    setIdle();
  }
}

async function fetchPrice(asset) {
  setBadge('price-status', 'loading', 'Fetching');
  setLoading('Loading live price...');
  try {
    const response = await fetch(`/api/price/${encodeURIComponent(asset)}`);
    if (!response.ok) {
      throw new Error(`Price request failed: ${response.status}`);
    }
    const data = await response.json();
    setPrice(data);
    setRaw(JSON.stringify(data, null, 2));
    setBadge('price-status', 'ready', 'Updated');
  } catch (error) {
    setRaw(error.message);
    setBadge('price-status', 'error', 'Error');
  } finally {
    setIdle();
  }
}

function setTuningChart(data) {
  const labels = data.variants.map((variant) => variant.components);
  const totalReturns = data.variants.map((variant) => variant.metrics.total_return * 100);
  const sharpes = data.variants.map((variant) => variant.metrics.sharpe_ratio);

  const chartData = {
    labels,
    datasets: [
      {
        label: 'Total Return (%)',
        data: totalReturns,
        borderColor: '#38bdf8',
        backgroundColor: 'rgba(56, 189, 248, 0.25)',
        tension: 0.3,
        yAxisID: 'y',
      },
      {
        label: 'Sharpe Ratio',
        data: sharpes,
        borderColor: '#fbbf24',
        backgroundColor: 'rgba(251, 191, 36, 0.25)',
        tension: 0.3,
        yAxisID: 'y1',
      },
    ],
  };

  if (tuningChart) {
    tuningChart.data = chartData;
    tuningChart.update();
    return;
  }

  tuningChart = new Chart(tuningCanvas, {
    type: 'line',
    data: chartData,
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: '#e2e8f0' } },
      },
      scales: {
        x: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148, 163, 184, 0.12)' } },
        y: {
          type: 'linear',
          position: 'left',
          title: { display: true, text: 'Return (%)', color: '#94a3b8' },
          ticks: { color: '#94a3b8' },
          grid: { color: 'rgba(148, 163, 184, 0.12)' },
        },
        y1: {
          type: 'linear',
          position: 'right',
          title: { display: true, text: 'Sharpe', color: '#94a3b8' },
          ticks: { color: '#94a3b8' },
          grid: { display: false },
        },
      },
    },
  });
}

pulseButton.addEventListener('click', () => {
  const asset = assetInput.value.trim() || 'BTCUSDT';
  fetchPulse(asset);
});
backtestButton.addEventListener('click', () => {
  const asset = assetInput.value.trim() || 'BTCUSDT';
  const components = Number(document.querySelector('#components-range').value);
  fetchBacktest(asset, components);
});

const compareButton = document.querySelector('#compare-button');
const componentsRange = document.querySelector('#components-range');
const componentsValue = document.querySelector('#components-value');
controlButtons = [pulseButton, backtestButton, compareButton];

componentsRange.addEventListener('input', () => {
  const value = Number(componentsRange.value);
  componentsValue.textContent = value;
  document.querySelector('#tuning-message').textContent = `Compare 2 to ${value} HMM components`;
});

compareButton.addEventListener('click', () => {
  const asset = assetInput.value.trim() || 'BTCUSDT';
  const maxComponents = Number(componentsRange.value);
  const componentSizes = Array.from({ length: maxComponents - 1 }, (_, idx) => idx + 2);
  fetchModelTune(asset, componentSizes);
});

window.addEventListener('load', () => {
  const asset = assetInput.value.trim() || 'BTCUSDT';
  componentsValue.textContent = componentsRange.value;
  document.querySelector('#tuning-message').textContent = `Compare 2 to ${componentsRange.value} HMM components`;
  fetchPulse(asset);
  fetchBacktest(asset);
  fetchModelTune(asset, [2, 3, 4]);
  fetchPrice(asset);
  setInterval(() => {
    const currentAsset = assetInput.value.trim() || 'BTCUSDT';
    fetchPrice(currentAsset);
  }, 60000);
});
