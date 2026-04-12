let currentColumns = [];
let currentPreview = [];
let selectedColumn = null;
let experiments = [];
let selectedLeaderboardModels = [];
let trainingPollTimer = null;
let lastCompletedExperimentId = null;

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
  const hasTimeColumn = currentColumns.some(c => c.role === "TIME");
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

function renderPreviewTable(columns, rows) {
  currentColumns = columns || [];
  currentPreview = rows || [];

  const wrap = document.getElementById("tableWrap");
  const oldScrollContainer = wrap.querySelector(".table-scroll");
  const prevScrollLeft = oldScrollContainer ? oldScrollContainer.scrollLeft : 0;
  const prevScrollTop = oldScrollContainer ? oldScrollContainer.scrollTop : 0;

  if (!columns.length || !rows.length) {
    wrap.innerHTML = "<p>No data loaded.</p>";
    return;
  }

  const headerHtml = columns.map(col => {
    let cls = "";
    if (col.color === "yellow") cls = "col-yellow";
    else if (col.color === "red") cls = "col-red";
    else if (col.color === "purple") cls = "col-purple";
    else if (col.origin === "computed") cls = "col-blue";

    return `<th class="${cls}" data-col="${col.name}">
      ${col.name}<br>
      <small>${col.role}</small><br>
      <small>${col.origin}</small>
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

  handleSplitModeUI();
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
  if (!selectedLeaderboardModels.length) {
    box.textContent = "None";
    return;
  }
  box.textContent = selectedLeaderboardModels.join(", ");
}

function renderAnalysis(rows) {
  const wrap = document.getElementById("analysisWrap");
  if (!rows || !rows.length) {
    wrap.innerHTML = "<p>No analysis results.</p>";
    return;
  }

  const cols = Object.keys(rows[0]);
  const head = cols.map(c => `<th>${c}</th>`).join("");
  const body = rows.map(r => {
    return `<tr>${cols.map(c => `<td>${r[c] ?? ""}</td>`).join("")}</tr>`;
  }).join("");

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

async function refreshState() {
  const state = await api("/api/state");

  if (state.status === "empty") {
    setTrainingStatus(state.training_job || {});
    return;
  }

  renderPreviewTable(state.columns || [], state.preview || []);
  applyTrainingConfigToUI(state.training_config || {});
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
  document.getElementById("trainingMessage").textContent = `Loaded experiment ${exp.experiment_id}`;
  document.getElementById("trainingStatus").textContent = "loaded";
  document.getElementById("currentTrainingModel").textContent = "-";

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
  if (trainingPollTimer) {
    clearInterval(trainingPollTimer);
  }

  trainingPollTimer = setInterval(async () => {
    try {
      const data = await api("/api/train/status");
      const job = data.job;
      setTrainingStatus(job);

      if (job.leaderboard_rows) {
        renderLeaderboard(job.leaderboard_rows);
      }

      if (job.status === "completed" || job.status === "failed") {
        clearInterval(trainingPollTimer);
        trainingPollTimer = null;

        if (job.status === "completed" && job.experiment_id) {
          lastCompletedExperimentId = job.experiment_id;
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

document.getElementById("testRatioRange").addEventListener("input", updateTestRatioLabel);
document.getElementById("splitMode").addEventListener("change", handleSplitModeUI);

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
    renderLeaderboard([]);
    renderAnalysis([]);
    setTrainingStatus({ status: "idle", current_model: null, message: "Dataset loaded.", leaderboard_csv_path: null });
    selectedLeaderboardModels = [];
    renderSelectedModels();
    applyTrainingConfigToUI({
      task_type: "classification",
      eval_metric: "",
      selected_models: ["GBM", "RF"],
      selected_feature_bank: [],
      time_limit: 60,
      split_mode: "random",
      test_ratio: 0.2,
    });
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
    hideContextMenu();
  } catch (err) {
    alert(err.message);
  }
});

document.addEventListener("click", hideContextMenu);
window.addEventListener("load", () => {
  initTabs();
  updateTestRatioLabel();
  refreshState();
});