let currentColumns = [];
let currentPreview = [];
let selectedColumn = null;
let experiments = [];
let selectedLeaderboardModels = [];
let trainingPollTimer = null;

async function api(url, method = "GET", body = null, isForm = false) {
  const options = { method };

  if (body && !isForm) {
    options.headers = { "Content-Type": "application/json" };
    options.body = JSON.stringify(body);
  } else if (body && isForm) {
    options.body = body;
  }

  const res = await fetch(url, options);
  const data = await res.json();

  if (!res.ok) {
    throw new Error(data.detail || "Request failed");
  }

  return data;
}

function checkedValues(containerId) {
  return Array.from(document.querySelectorAll(`#${containerId} input[type="checkbox"]:checked`))
    .map(x => x.value);
}

function setActiveTab(tabId) {
  document.querySelectorAll(".nav-tab").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.tab === tabId);
  });

  document.querySelectorAll(".tab-panel").forEach(panel => {
    panel.classList.toggle("active", panel.id === tabId);
  });
}

function initTabs() {
  document.querySelectorAll(".nav-tab").forEach(btn => {
    btn.addEventListener("click", () => setActiveTab(btn.dataset.tab));
  });
}

function initCollapsibles() {
  document.querySelectorAll(".section-toggle").forEach(btn => {
    btn.addEventListener("click", () => {
      const targetId = btn.dataset.target;
      const body = document.getElementById(targetId);
      const section = btn.closest(".collapsible-section");
      const icon = btn.querySelector(".toggle-icon");

      const isHidden = body.classList.contains("hidden");
      body.classList.toggle("hidden", !isHidden);
      section.classList.toggle("is-open", isHidden);
      icon.textContent = isHidden ? "▾" : "▸";
    });
  });
}

function setTrainingStatus(job) {
  document.getElementById("trainingStatus").textContent = job?.status || "idle";
  document.getElementById("currentTrainingModel").textContent = job?.current_model || "-";
  document.getElementById("trainingMessage").textContent = job?.message || "-";
  document.getElementById("leaderboardSavedPath").textContent = job?.leaderboard_csv_path || "-";
}

function updateTestRatioLabel() {
  const ratio = Number(document.getElementById("testRatioRange").value);
  document.getElementById("testRatioValue").textContent = ratio.toFixed(2);
}

function handleSplitModeUI() {
  const splitMode = document.getElementById("splitMode").value;
  const hasTimeColumn = currentColumns.some(c => (c.properties || []).includes("Time"));
  if (splitMode === "time" && !hasTimeColumn) {
    alert("To use time split, first mark one column as TIME.");
    document.getElementById("splitMode").value = "random";
  }
}

function applyTrainingConfigToUI(trainingConfig) {
  if (!trainingConfig) return;

  document.getElementById("taskType").value = trainingConfig.task_type || "classification";
  document.getElementById("evalMetric").value = trainingConfig.eval_metric || "";
  document.getElementById("timeLimit").value = trainingConfig.time_limit || 60;
  document.getElementById("splitMode").value = trainingConfig.split_mode || "random";
  document.getElementById("testRatioRange").value = trainingConfig.test_ratio || 0.2;
  updateTestRatioLabel();

  document.querySelectorAll("#modelsBox input[type='checkbox']").forEach(cb => {
    cb.checked = (trainingConfig.selected_models || []).includes(cb.value);
  });

  document.querySelectorAll("#featureBankBox input[type='checkbox']").forEach(cb => {
    cb.checked = (trainingConfig.selected_feature_bank || []).includes(cb.value);
  });
}

function applyDatasetStateToUI(dataset) {
  document.getElementById("mlParsingCheckbox").checked = !!dataset?.ml_parsing_enabled;
}

function renderSummary(summary) {
  const shapeText = document.getElementById("dataShapeText");
  const columnTypeSummaryText = document.getElementById("columnTypeSummaryText");

  if (!summary) {
    shapeText.textContent = "-";
    columnTypeSummaryText.textContent = "-";
    return;
  }

  const rows = summary.shape?.rows ?? "-";
  const cols = summary.shape?.cols ?? "-";
  shapeText.textContent = `${rows} rows × ${cols} columns`;

  const tc = summary.type_counts || {};
  columnTypeSummaryText.textContent =
    `Numerical: ${tc.numerical ?? 0} | ` +
    `Categorical: ${tc.categorical ?? 0} | ` +
    `Time: ${tc.time ?? 0} | ` +
    `Disabled: ${tc.disabled ?? 0} | ` +
    `Preprocessed: ${tc.preprocessed ?? 0} | ` +
    `Computed: ${tc.computed ?? 0}`;
}

function setMlParsingStatus(text) {
  document.getElementById("mlParsingStatusText").textContent = text;
}

function propertyClass(prop) {
  return `prop-${prop.toLowerCase()}`;
}

function renderPreviewTable(columns, rows) {
  currentColumns = columns || [];
  currentPreview = rows || [];

  const wrap = document.getElementById("tableWrap");
  const oldScrollContainer = wrap.querySelector(".table-scroll");
  const prevScrollLeft = oldScrollContainer ? oldScrollContainer.scrollLeft : 0;
  const prevScrollTop = oldScrollContainer ? oldScrollContainer.scrollTop : 0;

  if (!columns.length || !rows.length) {
    wrap.innerHTML = "<p>No data loaded.</p>";
    renderFilterColumnOptions([]);
    return;
  }

  const headerHtml = columns.map(col => {
    const badges = (col.properties || []).map(
      p => `<span class="prop-badge ${propertyClass(p)}">${p}</span>`
    ).join("");

    return `<th data-col="${col.name}">
      <div class="header-title">${col.name}</div>
      <div class="prop-badges">${badges}</div>
      <div><small>${col.dtype || ""}</small></div>
    </th>`;
  }).join("");

  const bodyHtml = rows.map(row => {
    const tds = columns.map(col => `<td>${row[col.name] ?? ""}</td>`).join("");
    return `<tr>${tds}</tr>`;
  }).join("");

  wrap.innerHTML = `
    <div class="table-scroll">
      <table>
        <thead><tr>${headerHtml}</tr></thead>
        <tbody>${bodyHtml}</tbody>
      </table>
    </div>
  `;

  const newScrollContainer = wrap.querySelector(".table-scroll");
  if (newScrollContainer) {
    newScrollContainer.scrollLeft = prevScrollLeft;
    newScrollContainer.scrollTop = prevScrollTop;
  }

  document.querySelectorAll("th[data-col]").forEach(th => {
    th.addEventListener("contextmenu", (e) => {
      e.preventDefault();
      selectedColumn = th.dataset.col;
      showContextMenu(e.pageX, e.pageY);
    });
  });

  renderFilterColumnOptions(columns);
  handleSplitModeUI();
}

function renderFilterColumnOptions(columns) {
  const select = document.getElementById("filterColumnSelect");
  const currentValue = select.value;

  const categoricalColumns = columns.filter(c =>
    (c.properties || []).includes("Categorical") &&
    !(c.properties || []).includes("Y") &&
    !(c.properties || []).includes("Disabled") &&
    !(c.properties || []).includes("Time")
  );

  select.innerHTML = categoricalColumns.map(c =>
    `<option value="${c.name}">${c.name}</option>`
  ).join("");

  if (currentValue && categoricalColumns.some(c => c.name === currentValue)) {
    select.value = currentValue;
  }
}

function renderFilterValues(values, selected = []) {
  const box = document.getElementById("filterValuesBox");

  if (!values || !values.length) {
    box.innerHTML = "<div class='hint'>No values available.</div>";
    return;
  }

  box.innerHTML = values.map(v => `
    <div class="filter-value-item">
      <label><input type="checkbox" class="filter-value-checkbox" value="${escapeHtml(v)}" ${selected.includes(v) ? "checked" : ""}> ${escapeHtml(v)}</label>
    </div>
  `).join("");
}

function getSelectedFilterValues() {
  return Array.from(document.querySelectorAll(".filter-value-checkbox:checked")).map(x => x.value);
}

function renderActiveFilters(filters) {
  const box = document.getElementById("activeFiltersBox");
  if (!filters || !filters.length) {
    box.textContent = "None";
    return;
  }

  box.innerHTML = filters.map(f => {
    const vals = (f.values || []).join(", ");
    return `
      <div class="row-inline space-top">
        <span><strong>${escapeHtml(f.column)}</strong> in [${escapeHtml(vals)}]</span>
        <button class="remove-filter-btn" data-column="${escapeHtml(f.column)}">Remove</button>
      </div>
    `;
  }).join("");

  document.querySelectorAll(".remove-filter-btn").forEach(btn => {
    btn.addEventListener("click", async () => {
      try {
        const data = await api("/api/remove-filter", "POST", { column: btn.dataset.column });
        renderPreviewTable(data.columns, data.preview);
        renderActiveFilters(data.dataset.filters || []);
        applyDatasetStateToUI(data.dataset || {});
        renderSummary(data.summary || null);
      } catch (err) {
        alert(err.message);
      }
    });
  });
}

function renderLeaderboard(rows) {
  const wrap = document.getElementById("leaderboardWrap");

  if (!rows || !rows.length) {
    wrap.innerHTML = "<p>No leaderboard yet.</p>";
    return;
  }

  const cols = Object.keys(rows[0]);
  const head = `<th>Select</th>` + cols.map(c => `<th>${c}</th>`).join("");

  const body = rows.map((r) => {
    const modelName = r.model ?? "";
    const checked = selectedLeaderboardModels.includes(modelName) ? "checked" : "";
    const rowClass = selectedLeaderboardModels.includes(modelName) ? "selected-row" : "";

    return `
      <tr class="${rowClass}" data-model="${modelName}">
        <td><input type="checkbox" class="leaderboard-select" data-model="${modelName}" ${checked}></td>
        ${cols.map(c => `<td>${r[c] ?? ""}</td>`).join("")}
      </tr>
    `;
  }).join("");

  wrap.innerHTML = `
    <div class="table-scroll">
      <table>
        <thead><tr>${head}</tr></thead>
        <tbody>${body}</tbody>
      </table>
    </div>
  `;

  document.querySelectorAll(".leaderboard-select").forEach(cb => {
    cb.addEventListener("change", () => {
      const model = cb.dataset.model;
      if (cb.checked) {
        if (!selectedLeaderboardModels.includes(model)) {
          selectedLeaderboardModels.push(model);
        }
      } else {
        selectedLeaderboardModels = selectedLeaderboardModels.filter(x => x !== model);
      }
      renderSelectedModels();
      renderLeaderboard(rows);
    });
  });
}

function renderSelectedModels() {
  const box = document.getElementById("selectedModelsBox");
  box.textContent = selectedLeaderboardModels.length ? selectedLeaderboardModels.join(", ") : "None";
}

function renderAnalysis(rows) {
  const wrap = document.getElementById("analysisWrap");
  if (!rows || !rows.length) {
    wrap.innerHTML = "<p>No analysis results.</p>";
    return;
  }

  const cols = Object.keys(rows[0]);
  const head = cols.map(c => `<th>${c}</th>`).join("");
  const body = rows.map(r => `<tr>${cols.map(c => `<td>${r[c] ?? ""}</td>`).join("")}</tr>`).join("");

  wrap.innerHTML = `
    <div class="table-scroll">
      <table>
        <thead><tr>${head}</tr></thead>
        <tbody>${body}</tbody>
      </table>
    </div>
  `;
}

function showContextMenu(x, y) {
  const menu = document.getElementById("contextMenu");
  menu.style.left = `${x}px`;
  menu.style.top = `${y}px`;
  menu.classList.remove("hidden");
}

function hideContextMenu() {
  document.getElementById("contextMenu").classList.add("hidden");
}

function escapeHtml(s) {
  return String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

async function refreshState() {
  const state = await api("/api/state");

  if (state.status === "empty") {
    setTrainingStatus(state.training_job || {});
    await loadExperiments();
    return;
  }

  renderPreviewTable(state.columns || [], state.preview || []);
  applyTrainingConfigToUI(state.training_config || {});
  applyDatasetStateToUI(state.dataset || {});
  renderActiveFilters(state.dataset?.filters || []);
  renderSummary(state.summary || null);
  setMlParsingStatus("idle");
  setTrainingStatus(state.training_job || {});
  await loadExperiments();
}

async function loadExperiments(preferredExperimentId = null) {
  const data = await api("/api/experiments");
  experiments = data.experiments || [];

  const select = document.getElementById("experimentSelect");
  const currentVal = select.value;

  select.innerHTML = experiments.map(exp =>
    `<option value="${exp.experiment_id}">${exp.experiment_id}</option>`
  ).join("");

  if (preferredExperimentId && experiments.some(x => x.experiment_id === preferredExperimentId)) {
    select.value = preferredExperimentId;
  } else if (currentVal && experiments.some(x => x.experiment_id === currentVal)) {
    select.value = currentVal;
  } else if (experiments.length > 0) {
    select.value = experiments[experiments.length - 1].experiment_id;
  }
}

async function loadExperimentIntoAnalysis(experimentId) {
  if (!experimentId) return;

  const data = await api(`/api/experiments/${experimentId}`);
  const exp = data.experiment;

  renderLeaderboard(exp.leaderboard || []);
  document.getElementById("leaderboardSavedPath").textContent = exp.leaderboard_csv_path || "-";
  document.getElementById("trainingMessage").textContent = data.restore_message || `Loaded experiment ${exp.experiment_id}`;
  document.getElementById("trainingStatus").textContent = data.restored ? "restored" : "loaded";
  document.getElementById("currentTrainingModel").textContent = "-";

  if (data.restored) {
    renderPreviewTable(data.columns || [], data.preview || []);
    applyTrainingConfigToUI(data.training_config || {});
    applyDatasetStateToUI(data.dataset || {});
    renderActiveFilters(data.dataset?.filters || []);
    renderSummary(data.summary || null);
    setMlParsingStatus(data.dataset?.ml_parsing_enabled ? "complete" : "idle");
  }

  selectedLeaderboardModels = [];
  renderSelectedModels();
  renderAnalysis([]);
}

function collectConfigPayload() {
  return {
    task_type: document.getElementById("taskType").value,
    eval_metric: document.getElementById("evalMetric").value,
    time_limit: Number(document.getElementById("timeLimit").value),
    selected_models: checkedValues("modelsBox"),
    selected_feature_bank: checkedValues("featureBankBox"),
    split_mode: document.getElementById("splitMode").value,
    test_ratio: Number(document.getElementById("testRatioRange").value),
  };
}

async function startTrainingPolling() {
  if (trainingPollTimer) clearInterval(trainingPollTimer);

  trainingPollTimer = setInterval(async () => {
    try {
      const data = await api("/api/train/status");
      const job = data.job;
      setTrainingStatus(job);

      if (job.leaderboard_rows) renderLeaderboard(job.leaderboard_rows);

      if (job.status === "completed" || job.status === "failed") {
        clearInterval(trainingPollTimer);
        trainingPollTimer = null;

        if (job.status === "completed" && job.experiment_id) {
          await loadExperiments(job.experiment_id);
          await loadExperimentIntoAnalysis(job.experiment_id);
          setActiveTab("analysisTab");
        } else {
          await loadExperiments();
        }
      }
    } catch (err) {
      clearInterval(trainingPollTimer);
      trainingPollTimer = null;
      console.error(err);
    }
  }, 1500);
}

async function loadFilterValuesForSelectedColumn() {
  const column = document.getElementById("filterColumnSelect").value;
  if (!column) {
    renderFilterValues([]);
    return;
  }

  const data = await api(`/api/filter-values?column=${encodeURIComponent(column)}`);
  renderFilterValues(data.values || []);
}

document.getElementById("testRatioRange").addEventListener("input", updateTestRatioLabel);
document.getElementById("splitMode").addEventListener("change", handleSplitModeUI);
document.getElementById("filterColumnSelect").addEventListener("change", loadFilterValuesForSelectedColumn);
document.getElementById("loadFilterValuesBtn").addEventListener("click", loadFilterValuesForSelectedColumn);

document.getElementById("applyFilterBtn").addEventListener("click", async () => {
  try {
    const column = document.getElementById("filterColumnSelect").value;
    if (!column) {
      alert("Choose a categorical column first.");
      return;
    }
    const values = getSelectedFilterValues();
    if (!values.length) {
      alert("Choose at least one category.");
      return;
    }

    const data = await api("/api/add-filter", "POST", { column, values });
    renderPreviewTable(data.columns, data.preview);
    renderActiveFilters(data.dataset.filters || []);
    applyDatasetStateToUI(data.dataset || {});
    renderSummary(data.summary || null);
  } catch (err) {
    alert(err.message);
  }
});

document.getElementById("applyPreprocessingBtn").addEventListener("click", async () => {
  try {
    const enabled = document.getElementById("mlParsingCheckbox").checked;
    setMlParsingStatus("running");
    const data = await api("/api/set-ml-parsing", "POST", { enabled });
    renderPreviewTable(data.columns, data.preview);
    renderActiveFilters(data.dataset?.filters || []);
    applyDatasetStateToUI(data.dataset || {});
    renderSummary(data.summary || null);
    setMlParsingStatus("complete");
  } catch (err) {
    setMlParsingStatus("failed");
    alert(err.message);
  }
});

document.getElementById("loadBtn").addEventListener("click", async () => {
  try {
    const file = document.getElementById("fileInput").files[0];
    if (!file) {
      alert("Choose a file first.");
      return;
    }

    const form = new FormData();
    form.append("file", file);

    const data = await api("/api/load", "POST", form, true);
    renderPreviewTable(data.columns, data.preview);
    renderActiveFilters(data.dataset?.filters || []);
    renderSummary(data.summary || null);
    renderLeaderboard([]);
    renderAnalysis([]);
    setTrainingStatus({ status: "idle", current_model: null, message: "Dataset loaded.", leaderboard_csv_path: null });
    setMlParsingStatus("idle");
    selectedLeaderboardModels = [];
    renderSelectedModels();
    applyTrainingConfigToUI(data.training_config || {});
    applyDatasetStateToUI(data.dataset || {});
    await loadExperiments();
    setActiveTab("dataTab");
  } catch (err) {
    alert(err.message);
  }
});

document.getElementById("loadConfigBtn").addEventListener("click", async () => {
  try {
    const file = document.getElementById("configFileInput").files[0];
    if (!file) {
      alert("Choose a config file first.");
      return;
    }

    const form = new FormData();
    form.append("file", file);

    const data = await api("/api/load-data-config", "POST", form, true);
    renderPreviewTable(data.columns, data.preview);
    applyTrainingConfigToUI(data.training_config || {});
    applyDatasetStateToUI(data.dataset || {});
    renderActiveFilters(data.dataset?.filters || []);
    renderSummary(data.summary || null);
    setMlParsingStatus(data.dataset?.ml_parsing_enabled ? "complete" : "idle");
    setActiveTab("dataTab");
    alert("Config loaded.");
  } catch (err) {
    alert(err.message);
  }
});

document.getElementById("saveDataConfigBtn").addEventListener("click", async () => {
  try {
    await api("/api/configure", "POST", collectConfigPayload());
    const filename = document.getElementById("configFilename").value || "data_config.json";
    const data = await api("/api/save-data-config", "POST", { filename });
    alert(`Data config saved to: ${data.config_path}`);
  } catch (err) {
    alert(err.message);
  }
});

document.getElementById("computeFeaturesBtn").addEventListener("click", async () => {
  try {
    await api("/api/configure", "POST", collectConfigPayload());
    const data = await api("/api/compute-features", "POST", {
      selected_feature_bank: checkedValues("featureBankBox")
    });

    renderPreviewTable(data.columns, data.preview);
    renderActiveFilters(data.dataset?.filters || []);
    applyDatasetStateToUI(data.dataset || {});
    renderSummary(data.summary || null);
    setActiveTab("dataTab");
  } catch (err) {
    alert(err.message);
  }
});

document.getElementById("saveConfigBtn").addEventListener("click", async () => {
  try {
    await api("/api/configure", "POST", collectConfigPayload());
    alert("Modeling config saved.");
  } catch (err) {
    alert(err.message);
  }
});

document.getElementById("trainBtn").addEventListener("click", async () => {
  try {
    await api("/api/configure", "POST", collectConfigPayload());

    selectedLeaderboardModels = [];
    renderSelectedModels();
    renderAnalysis([]);
    renderLeaderboard([]);

    await api("/api/train/start", "POST", {});
    setActiveTab("modelingTab");
    await startTrainingPolling();
  } catch (err) {
    alert(err.message);
  }
});

document.getElementById("loadExperimentBtn").addEventListener("click", async () => {
  try {
    const experimentId = document.getElementById("experimentSelect").value;
    if (!experimentId) {
      alert("No experiment selected.");
      return;
    }

    await loadExperimentIntoAnalysis(experimentId);
    setActiveTab("analysisTab");
  } catch (err) {
    alert(err.message);
  }
});

document.getElementById("runAnalysisBtn").addEventListener("click", async () => {
  try {
    const experimentId = document.getElementById("experimentSelect").value;
    if (!experimentId) {
      alert("Select an experiment first.");
      return;
    }
    if (!selectedLeaderboardModels.length) {
      alert("Select at least one leaderboard row/model.");
      return;
    }

    const explainerType = document.getElementById("explainerType").value;
    const data = await api("/api/analyze", "POST", {
      experiment_id: experimentId,
      models: selectedLeaderboardModels,
      explainer_type: explainerType,
    });

    renderAnalysis(data.rows || []);
    setActiveTab("analysisTab");
  } catch (err) {
    alert(err.message);
  }
});

document.getElementById("ctxSetTarget").addEventListener("click", async () => {
  try {
    if (!selectedColumn) return;
    const data = await api("/api/set-target", "POST", { column: selectedColumn });
    renderPreviewTable(data.columns, data.preview);
    renderActiveFilters(data.dataset?.filters || []);
    applyDatasetStateToUI(data.dataset || {});
    renderSummary(data.summary || null);
    hideContextMenu();
  } catch (err) {
    alert(err.message);
  }
});

document.getElementById("ctxSetTime").addEventListener("click", async () => {
  try {
    if (!selectedColumn) return;
    const data = await api("/api/set-time-column", "POST", { column: selectedColumn });
    renderPreviewTable(data.columns, data.preview);
    renderActiveFilters(data.dataset?.filters || []);
    applyDatasetStateToUI(data.dataset || {});
    renderSummary(data.summary || null);
    hideContextMenu();
  } catch (err) {
    alert(err.message);
  }
});

document.getElementById("ctxDisable").addEventListener("click", async () => {
  try {
    if (!selectedColumn) return;
    const data = await api("/api/toggle-disabled", "POST", { column: selectedColumn });
    renderPreviewTable(data.columns, data.preview);
    renderActiveFilters(data.dataset?.filters || []);
    applyDatasetStateToUI(data.dataset || {});
    renderSummary(data.summary || null);
    hideContextMenu();
  } catch (err) {
    alert(err.message);
  }
});

document.getElementById("ctxSetCategorical").addEventListener("click", async () => {
  try {
    if (!selectedColumn) return;
    const data = await api("/api/set-column-type", "POST", { column: selectedColumn, override: "categorical" });
    renderPreviewTable(data.columns, data.preview);
    renderActiveFilters(data.dataset?.filters || []);
    applyDatasetStateToUI(data.dataset || {});
    renderSummary(data.summary || null);
    hideContextMenu();
  } catch (err) {
    alert(err.message);
  }
});

document.getElementById("ctxSetNumerical").addEventListener("click", async () => {
  try {
    if (!selectedColumn) return;
    const data = await api("/api/set-column-type", "POST", { column: selectedColumn, override: "numerical" });
    renderPreviewTable(data.columns, data.preview);
    renderActiveFilters(data.dataset?.filters || []);
    applyDatasetStateToUI(data.dataset || {});
    renderSummary(data.summary || null);
    hideContextMenu();
  } catch (err) {
    alert(err.message);
  }
});

document.getElementById("ctxClearType").addEventListener("click", async () => {
  try {
    if (!selectedColumn) return;
    const data = await api("/api/clear-column-type", "POST", { column: selectedColumn });
    renderPreviewTable(data.columns, data.preview);
    renderActiveFilters(data.dataset?.filters || []);
    applyDatasetStateToUI(data.dataset || {});
    renderSummary(data.summary || null);
    hideContextMenu();
  } catch (err) {
    alert(err.message);
  }
});

document.addEventListener("click", hideContextMenu);
window.addEventListener("load", () => {
  initTabs();
  initCollapsibles();
  updateTestRatioLabel();
  refreshState();
});