/* Plumbline Operational Workbench Script */

const URBAN_BLOCKS = [
  { key: "Bangalore East", label: "BLR East" },
  { key: "Bangalore City", label: "BLR City" },
  { key: "Bangalore North", label: "BLR North" },
  { key: "Bangalore South", label: "BLR South" },
  { key: "Yelahanka", label: "Yelahanka" },
  { key: "Anekal", label: "Anekal" },
];

const URBAN_BLOCK_SET = new Set(URBAN_BLOCKS.map((b) => b.key));

const FEATURE_LABELS = {
  precip_sum_30: "30d Rolling Precipitation (mm)",
  et0_sum_30: "30d Rolling ET0 (mm)",
  daily_range_m: "Daily Diurnal Pumping Swing (m)",
  soil_moisture_14: "14d Root-Zone Soil Moisture (m3/m3)",
};

const PRESETS = {
  deficit: { rain: -30, et0: 0, pump: 0 },
  summer: { rain: 0, et0: 25, pump: 40 },
  monsoon: { rain: 30, et0: 0, pump: 0 },
  reset: { rain: 0, et0: 0, pump: 0 },
};

const BRIEFING_STORAGE_KEY = "plumbline_briefing_hidden";

const state = {
  stations: [],
  filteredStations: [],
  selectedStationId: null,
  selectedHistory: null,
  selectedBlock: "ALL",
  includeRural: false,
  hideCorrupted: false,
  simTimer: null,
};

function fmtDepth(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "--";
  return `${Number(val).toFixed(2)} m`;
}

function fmtSigned(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "--";
  const num = Number(val);
  const sign = num > 0 ? "+" : "";
  return `${sign}${num.toFixed(2)} m`;
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function triggerReadoutPulse() {
  const strip = document.getElementById("station-readout-strip");
  if (!strip) return;
  strip.classList.remove("pulse-update");
  void strip.offsetWidth;
  strip.classList.add("pulse-update");
}

function initBriefingToggle() {
  const panel = document.getElementById("briefing-panel");
  const btn = document.getElementById("briefing-toggle");
  if (!panel || !btn) return;

  const applyState = (collapsed) => {
    panel.classList.toggle("is-collapsed", collapsed);
    btn.textContent = collapsed ? "Show Guide" : "Hide Guide";
    btn.setAttribute("aria-expanded", String(!collapsed));
  };

  let isCollapsed = false;
  try {
    isCollapsed = window.localStorage.getItem(BRIEFING_STORAGE_KEY) === "1";
  } catch (_err) {
    isCollapsed = false;
  }
  applyState(isCollapsed);

  btn.addEventListener("click", () => {
    const next = !panel.classList.contains("is-collapsed");
    applyState(next);
    try {
      window.localStorage.setItem(BRIEFING_STORAGE_KEY, next ? "1" : "0");
    } catch (_err) {
      // Ignore storage errors in restricted contexts
    }
  });
}

function renderBlockFilterButtons() {
  const strip = document.getElementById("block-filter-strip");
  if (!strip) return;

  strip.classList.toggle("has-rural", state.includeRural);

  const buttons = [
    { key: "ALL", label: state.includeRural ? "All Bengaluru" : "All Urban Blocks", isAll: true },
  ];

  if (state.includeRural) {
    buttons.push({ key: "RURAL", label: "Rural Buffer", isAll: false });
  }

  for (const b of URBAN_BLOCKS) {
    buttons.push({ key: b.key, label: b.label, isAll: false });
  }

  if (!buttons.some((b) => b.key === state.selectedBlock)) {
    state.selectedBlock = "ALL";
  }

  strip.innerHTML = buttons
    .map((b) => {
      const active = state.selectedBlock === b.key ? "active" : "";
      const allCls = b.isAll ? "filter-btn-all" : "";
      return `<button type="button" class="filter-btn ${allCls} ${active}" data-block="${escapeHtml(b.key)}">${escapeHtml(b.label)}</button>`;
    })
    .join("");

  strip.querySelectorAll(".filter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.selectedBlock = btn.dataset.block || "ALL";
      renderBlockFilterButtons();
      applyFiltersAndRenderTable();
    });
  });
}

function statusBadgeHtml(status) {
  const st = String(status || "unknown").toLowerCase();
  if (st === "ok") return '<span class="badge badge-ok">OK</span>';
  if (st === "stale") return '<span class="badge badge-stale">STALE</span>';
  if (st === "corrupted") return '<span class="badge badge-corrupted">CORR</span>';
  return `<span class="badge">${escapeHtml(st.toUpperCase())}</span>`;
}

function applyFiltersAndRenderTable() {
  const tbody = document.getElementById("leaderboard-tbody");
  if (!tbody) return;

  state.filteredStations = state.stations.filter((s) => {
    if (state.hideCorrupted && s.status === "corrupted") return false;
    if (state.selectedBlock === "ALL") return true;
    if (state.selectedBlock === "RURAL") return !s.is_bengaluru_urban && !URBAN_BLOCK_SET.has(s.cgwb_block);
    return s.cgwb_block === state.selectedBlock;
  });

  if (state.filteredStations.length === 0) {
    tbody.innerHTML = '<tr><td colspan="5" class="empty-cell mono">No stations match current filter.</td></tr>';
    return;
  }

  if (!state.filteredStations.some((s) => s.station_id === state.selectedStationId)) {
    const firstActive = state.filteredStations.find((s) => s.status !== "corrupted");
    state.selectedStationId = (firstActive || state.filteredStations[0]).station_id;
  }

  tbody.innerHTML = state.filteredStations
    .map((s) => {
      const selected = s.station_id === state.selectedStationId ? "selected" : "";
      const deltaStr = fmtSigned(s.pred_delta_30d);
      const deltaCls =
        s.pred_delta_30d === null || s.pred_delta_30d === undefined
          ? ""
          : s.pred_delta_30d > 0.15
          ? "txt-crit"
          : s.pred_delta_30d < -0.15
          ? "txt-ok"
          : "";
      const blockShort = String(s.cgwb_block || "--").replace(/^Bangalore /, "BLR ");
      const originTxt = s.origin_date || "--";

      return `
        <tr class="${selected}" data-station-id="${escapeHtml(s.station_id)}">
          <td>
            <span class="st-name">${escapeHtml(s.station_id)}</span>
            <span class="st-meta mono">${escapeHtml(s.in_gres_status)}</span>
          </td>
          <td><span class="st-block">${escapeHtml(blockShort)}</span></td>
          <td>
            <div class="status-cell-stack">
              ${statusBadgeHtml(s.status)}
              <span class="st-origin mono">${escapeHtml(originTxt)}</span>
            </div>
          </td>
          <td class="num mono">${fmtDepth(s.current_depth_bgl_m)}</td>
          <td class="num mono ${deltaCls}">${deltaStr}</td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll("tr[data-station-id]").forEach((row) => {
    row.addEventListener("click", () => {
      const sid = row.dataset.stationId;
      if (sid && sid !== state.selectedStationId) {
        selectStation(sid);
      }
    });
  });

  const currentStation = state.stations.find((s) => s.station_id === state.selectedStationId);
  if (currentStation) {
    updateStationHeader(currentStation);
  }
}

function updateStationHeader(st) {
  const nameEl = document.getElementById("detail-station-name");
  const blockEl = document.getElementById("detail-block-meta");
  const coordsEl = document.getElementById("detail-coords-meta");
  const noteEl = document.getElementById("detail-iisc-note");
  const pillEl = document.getElementById("detail-status-pill");

  if (nameEl) nameEl.textContent = st.station_id;
  if (blockEl) {
    const expTxt = st.block_exploitation_pct ? ` (${st.block_exploitation_pct}% IN-GRES)` : "";
    blockEl.textContent = `${st.district} / ${st.cgwb_block}${expTxt}`;
  }
  if (coordsEl) {
    coordsEl.textContent = `${Number(st.lat).toFixed(4)} N, ${Number(st.lon).toFixed(4)} E · RL ${Number(st.rl_msl).toFixed(1)} m MSL`;
  }
  if (noteEl) {
    noteEl.textContent = st.excluded_reason ? `${st.iisc_stress_proximity} — ${st.excluded_reason}` : st.iisc_stress_proximity;
  }

  if (pillEl) {
    pillEl.className = "status-pill mono";
    if (st.status === "ok") {
      pillEl.classList.add("pill-ok");
      pillEl.innerHTML = '<span class="dot-ok-wrap" aria-hidden="true"><span class="dot-ok"></span></span>OK &middot; LIVE';
    } else if (st.status === "stale") {
      pillEl.classList.add("pill-stale");
      pillEl.textContent = "STALE (>72H LAG)";
    } else {
      pillEl.classList.add("pill-corrupted");
      pillEl.textContent = "CORRUPTED (QUARANTINED)";
    }
  }

  const curEl = document.getElementById("readout-current");
  const origEl = document.getElementById("readout-origin");
  const h7El = document.getElementById("readout-h7");
  const h14El = document.getElementById("readout-h14");
  const h30El = document.getElementById("readout-h30");
  const d30El = document.getElementById("readout-delta30");

  if (curEl) curEl.textContent = fmtDepth(st.current_depth_bgl_m);
  if (origEl) origEl.textContent = st.origin_date ? `Origin: ${st.origin_date}` : "Origin: --";
  if (h7El) h7El.textContent = fmtDepth(st.pred_depth_7d);
  if (h14El) h14El.textContent = fmtDepth(st.pred_depth_14d);
  if (h30El) h30El.textContent = fmtDepth(st.pred_depth_30d);
  if (d30El) d30El.textContent = `Delta: ${fmtSigned(st.pred_delta_30d)}`;
}

async function selectStation(stationId) {
  state.selectedStationId = stationId;

  document.querySelectorAll("#leaderboard-tbody tr[data-station-id]").forEach((tr) => {
    tr.classList.toggle("selected", tr.dataset.stationId === stationId);
  });

  const st = state.stations.find((s) => s.station_id === stationId);
  if (st) {
    updateStationHeader(st);
    triggerReadoutPulse();
  }

  try {
    const resp = await fetch(`/v1/stations/${encodeURIComponent(stationId)}/history?horizon=30`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    state.selectedHistory = await resp.json();
    renderHydrograph();
  } catch (err) {
    const chartEl = document.getElementById("hydrograph-chart");
    if (chartEl) {
      chartEl.innerHTML = `<div class="empty-cell mono">Unable to load hydrograph: ${escapeHtml(err.message)}</div>`;
    }
  }

  await runScenarioPrediction(false);
}

function renderHydrograph() {
  const chartEl = document.getElementById("hydrograph-chart");
  if (!chartEl || !window.Plotly || !state.selectedHistory) return;

  const data = state.selectedHistory;
  const obs = data.observed_180d || [];
  const bt = data.backtest_comparison || {};
  const activeFc = data.active_forecasts;

  const showLstm = Boolean(document.getElementById("trace-lstm")?.checked);
  const showLgbm = Boolean(document.getElementById("trace-lgbm")?.checked);
  const showNaive = Boolean(document.getElementById("trace-naive")?.checked);

  const traces = [];

  if (obs.length > 0) {
    traces.push({
      x: obs.map((p) => p.date),
      y: obs.map((p) => p.depth_bgl_m),
      name: "Observed Depth (m bgl)",
      type: "scatter",
      mode: "lines",
      line: { color: "#181B1D", width: 2.2 },
    });
  }

  if (showLstm && bt.lstm_torch && bt.lstm_torch.length > 0) {
    traces.push({
      x: bt.lstm_torch.map((p) => p.date),
      y: bt.lstm_torch.map((p) => p.y_pred_depth_m),
      name: "Backtest LSTM (h=30d)",
      type: "scatter",
      mode: "lines",
      line: { color: "#1D4E5F", width: 1.8, dash: "dot" },
    });
  }

  if (showLgbm && bt.lgbm_delta && bt.lgbm_delta.length > 0) {
    traces.push({
      x: bt.lgbm_delta.map((p) => p.date),
      y: bt.lgbm_delta.map((p) => p.y_pred_depth_m),
      name: "Backtest LGBM-Delta (h=30d)",
      type: "scatter",
      mode: "lines",
      line: { color: "#B36A1E", width: 1.6, dash: "dashdot" },
    });
  }

  if (showNaive && bt.seasonal_naive && bt.seasonal_naive.length > 0) {
    traces.push({
      x: bt.seasonal_naive.map((p) => p.date),
      y: bt.seasonal_naive.map((p) => p.y_pred_depth_m),
      name: "Backtest Seasonal-Naive",
      type: "scatter",
      mode: "lines",
      line: { color: "#7D8489", width: 1.4, dash: "dash" },
    });
  }

  if (activeFc && activeFc.points && activeFc.points.length > 0) {
    const fcX = [activeFc.origin_date, ...activeFc.points.map((p) => p.date)];
    const fcY = [activeFc.current_depth_bgl_m, ...activeFc.points.map((p) => p.pred_depth_m)];
    traces.push({
      x: fcX,
      y: fcY,
      name: "Active Forecast Trajectory (7d / 14d / 30d)",
      type: "scatter",
      mode: "lines+markers",
      line: { color: "#A8382B", width: 2.2, dash: "dash" },
      marker: { size: 7, color: "#A8382B" },
    });
  }

  const layout = {
    paper_bgcolor: "#FCFBF8",
    plot_bgcolor: "#FCFBF8",
    margin: { t: 16, r: 20, b: 42, l: 58 },
    font: { family: "IBM Plex Sans, sans-serif", color: "#181B1D", size: 12 },
    xaxis: {
      gridcolor: "#EDE8DC",
      linecolor: "#DDD7CA",
      zeroline: false,
    },
    yaxis: {
      title: "Depth Below Ground Level (m)",
      autorange: "reversed",
      gridcolor: "#EDE8DC",
      linecolor: "#DDD7CA",
      zeroline: false,
    },
    legend: {
      orientation: "h",
      y: -0.18,
      x: 0,
      font: { size: 11 },
    },
    hovermode: "x unified",
  };

  window.Plotly.react(chartEl, traces, layout, {
    responsive: true,
    displayModeBar: false,
  });
}

function getSliderValues() {
  return {
    rain: Number(document.getElementById("rain-slider")?.value || 0),
    et0: Number(document.getElementById("et0-slider")?.value || 0),
    pump: Number(document.getElementById("pump-slider")?.value || 0),
  };
}

function syncSliderLabels() {
  const { rain, et0, pump } = getSliderValues();
  const fmtPct = (v) => (v > 0 ? `+${v}%` : `${v}%`);
  const rEl = document.getElementById("rain-val");
  const eEl = document.getElementById("et0-val");
  const pEl = document.getElementById("pump-val");
  if (rEl) rEl.textContent = fmtPct(rain);
  if (eEl) eEl.textContent = fmtPct(et0);
  if (pEl) pEl.textContent = fmtPct(pump);
}

function applyPreset(presetKey) {
  const cfg = PRESETS[presetKey] || PRESETS.reset;
  const rSlider = document.getElementById("rain-slider");
  const eSlider = document.getElementById("et0-slider");
  const pSlider = document.getElementById("pump-slider");

  if (rSlider) rSlider.value = String(cfg.rain);
  if (eSlider) eSlider.value = String(cfg.et0);
  if (pSlider) pSlider.value = String(cfg.pump);

  document.querySelectorAll(".preset-btn[data-preset]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.preset === presetKey && presetKey !== "reset");
  });

  syncSliderLabels();
  runScenarioPrediction(true);
}

function scheduleScenarioUpdate() {
  document.querySelectorAll(".preset-btn[data-preset]").forEach((btn) => btn.classList.remove("active"));
  syncSliderLabels();
  if (state.simTimer) clearTimeout(state.simTimer);
  state.simTimer = setTimeout(() => runScenarioPrediction(true), 160);
}

function renderScenarioTable(payload) {
  const tbody = document.getElementById("sim-table-body");
  const noteEl = document.getElementById("lgbm-compare-note");
  if (!tbody) return;

  const base = payload.baseline;
  const scen = payload.scenario;
  const shift = payload.scenario_shift_m;

  const rows = [
    { label: "7 Days (Seasonal-Naive)", b: base.h7, s: scen.h7, d: shift.h7 },
    { label: "14 Days (@champion)", b: base.h14, s: scen.h14, d: shift.h14 },
    { label: "30 Days (@champion)", b: base.h30, s: scen.h30, d: shift.h30 },
  ];

  tbody.innerHTML = rows
    .map((r) => {
      const cls = r.d > 0.05 ? "txt-crit" : r.d < -0.05 ? "txt-ok" : "";
      return `
        <tr>
          <td>${escapeHtml(r.label)}</td>
          <td class="num mono">${fmtDepth(r.b)}</td>
          <td class="num mono">${fmtDepth(r.s)}</td>
          <td class="num mono ${cls}">${fmtSigned(r.d)}</td>
        </tr>
      `;
    })
    .join("");

  if (noteEl) {
    if (payload.lgbm_comparison) {
      const lBase = payload.lgbm_comparison.baseline;
      const lScen = payload.lgbm_comparison.scenario;
      noteEl.textContent =
        `Challenger LGBM-Delta 30d: baseline ${fmtDepth(lBase.h30)} -> scenario ${fmtDepth(lScen.h30)} (shift ${fmtSigned(lScen.h30 - lBase.h30)}).`;
    } else {
      noteEl.textContent = "Positive shift (+) indicates deeper drawdown below ground level.";
    }
  }
}

async function runScenarioPrediction(pulseStrip = false) {
  const st = state.stations.find((s) => s.station_id === state.selectedStationId);
  const warnBanner = document.getElementById("corrupted-sim-banner");
  const tbody = document.getElementById("sim-table-body");
  const noteEl = document.getElementById("lgbm-compare-note");

  if (!st) return;

  if (st.status === "corrupted") {
    if (warnBanner) warnBanner.classList.remove("hidden");
    if (tbody) {
      tbody.innerHTML =
        '<tr><td colspan="4" class="empty-cell mono">Simulation locked: corrupted sensor quarantined.</td></tr>';
    }
    if (noteEl) noteEl.textContent = st.excluded_reason || "Station excluded from forecasting.";
    return;
  }

  if (warnBanner) warnBanner.classList.add("hidden");

  const { rain, et0, pump } = getSliderValues();
  try {
    const resp = await fetch("/v1/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        station_id: st.station_id,
        rainfall_shock_pct: rain,
        et0_shock_pct: et0,
        pumping_shock_pct: pump,
      }),
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    renderScenarioTable(data);
    if (pulseStrip) {
      triggerReadoutPulse();
    }
  } catch (err) {
    if (tbody) {
      tbody.innerHTML = `<tr><td colspan="4" class="empty-cell mono">Scenario error: ${escapeHtml(err.message)}</td></tr>`;
    }
  }
}

async function loadStations() {
  const tbody = document.getElementById("leaderboard-tbody");
  try {
    const resp = await fetch(`/v1/stations/bengaluru?include_rural=${state.includeRural}`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const payload = await resp.json();
    state.stations = payload.stations || [];

    const footNote = document.getElementById("footer-hydro-note");
    if (footNote && payload.hydrogeological_note) {
      footNote.textContent = payload.hydrogeological_note;
    }

    renderBlockFilterButtons();
    applyFiltersAndRenderTable();

    if (state.selectedStationId) {
      await selectStation(state.selectedStationId);
    }
  } catch (err) {
    if (tbody) {
      tbody.innerHTML = `<tr><td colspan="5" class="empty-cell mono">Failed to load stations: ${escapeHtml(err.message)}</td></tr>`;
    }
  }
}

async function loadDriftSummary() {
  const metaEl = document.getElementById("drift-windows-meta");
  const psiListEl = document.getElementById("psi-bars-list");
  const rmseEl = document.getElementById("res-rmse-ratio");
  const biasEl = document.getElementById("res-bias-m");
  const wassEl = document.getElementById("res-pred-wass");
  const winEl = document.getElementById("res-window-span");
  const reasonsEl = document.getElementById("drift-reasons-list");

  try {
    const resp = await fetch("/v1/drift/summary");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const d = await resp.json();

    if (metaEl && d.current_window && d.reference_window) {
      const cw = d.current_window;
      const rwList = d.reference_window.windows || [];
      const refYears = rwList.map((w) => String(w.start || "").slice(0, 4)).filter(Boolean).join("/");
      metaEl.textContent = `Current: ${cw.start} to ${cw.end} (${cw.rows} rows) | YoY Ref (${refYears || "2023-2025"}): ${d.reference_window.rows} rows`;
    }

    const featurePsi = d.feature_psi || {};
    const featureWass = d.feature_wasserstein || {};

    if (psiListEl) {
      const entries = Object.entries(featurePsi);
      psiListEl.innerHTML = entries
        .map(([feat, rawPsi]) => {
          const psi = Number(rawPsi || 0);
          const wass = featureWass[feat] !== undefined ? Number(featureWass[feat]).toFixed(3) : "--";
          const cls = psi >= 0.25 ? "retrain" : psi >= 0.2 ? "warn" : "ok";
          const pct = Math.min(100, Math.max(2, (psi / 0.5) * 100));
          const label = FEATURE_LABELS[feat] || feat;
          return `
            <div class="psi-item">
              <div class="psi-item-head">
                <span class="psi-feat-name">${escapeHtml(label)}</span>
                <span class="psi-metrics mono">PSI ${psi.toFixed(3)} &middot; W ${wass}</span>
              </div>
              <div class="psi-bar-track" title="${escapeHtml(feat)}: PSI ${psi.toFixed(4)}">
                <span class="psi-tick psi-tick-warn" title="Warning 0.20"></span>
                <span class="psi-tick psi-tick-retrain" title="Retrain 0.25"></span>
                <div class="psi-fill ${cls}" data-target-pct="${pct.toFixed(1)}"></div>
              </div>
            </div>
          `;
        })
        .join("");

      window.requestAnimationFrame(() => {
        psiListEl.querySelectorAll(".psi-fill").forEach((bar) => {
          bar.style.width = `${bar.dataset.targetPct || 0}%`;
        });
      });
    }

    if (rmseEl) {
      rmseEl.textContent =
        d.rolling_rmse_ratio !== null && d.rolling_rmse_ratio !== undefined
          ? `${Number(d.rolling_rmse_ratio).toFixed(2)}x`
          : "--";
    }
    if (biasEl) {
      biasEl.textContent = fmtSigned(d.directional_bias_m);
    }
    if (wassEl) {
      wassEl.textContent =
        d.prediction_wasserstein !== null && d.prediction_wasserstein !== undefined
          ? Number(d.prediction_wasserstein).toFixed(4)
          : "--";
    }
    if (winEl && d.residual_window) {
      winEl.textContent = `${d.residual_window.start} to ${d.residual_window.end}`;
    }

    if (reasonsEl) {
      const reasons = Array.isArray(d.reasons) && d.reasons.length > 0 ? d.reasons : ["No drift threshold breached."];
      reasonsEl.innerHTML = reasons.map((r) => `<li>${escapeHtml(r)}</li>`).join("");
    }
  } catch (err) {
    if (psiListEl) {
      psiListEl.innerHTML = `<div class="empty-cell mono">Failed to load drift summary: ${escapeHtml(err.message)}</div>`;
    }
  }
}

function bindEvents() {
  const ruralToggle = document.getElementById("toggle-rural");
  const hideCorrToggle = document.getElementById("toggle-hide-inactive");

  if (ruralToggle) {
    ruralToggle.addEventListener("change", () => {
      state.includeRural = ruralToggle.checked;
      loadStations();
    });
  }

  if (hideCorrToggle) {
    hideCorrToggle.addEventListener("change", () => {
      state.hideCorrupted = hideCorrToggle.checked;
      applyFiltersAndRenderTable();
    });
  }

  ["trace-lstm", "trace-lgbm", "trace-naive"].forEach((id) => {
    document.getElementById(id)?.addEventListener("change", renderHydrograph);
  });

  document.querySelectorAll(".preset-btn[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
  });

  ["rain-slider", "et0-slider", "pump-slider"].forEach((id) => {
    document.getElementById(id)?.addEventListener("input", scheduleScenarioUpdate);
  });

  document.getElementById("drift-open-tab-link")?.addEventListener("click", (evt) => {
    evt.stopPropagation();
  });
}

document.addEventListener("DOMContentLoaded", () => {
  initBriefingToggle();
  bindEvents();
  syncSliderLabels();
  loadStations();
  loadDriftSummary();
});
