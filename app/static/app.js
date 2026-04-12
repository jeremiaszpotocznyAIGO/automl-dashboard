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

function setTrainingStatus(job) {
  document.getElementById("trainingStatus").textContent = job?.status || "idle";
  document.getElementById("currentTrainingModel").textContent = job?.current_model || "-";
  document.getElementById("trainingMessage").textContent = job?.message || "-";
  document.getElementById("leaderboardSavedPath").textContent = job?.leaderboard_csv_path || "-";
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
  setTrainingStatus(state.training_job || {});
  await loadExperiments();
}

async function loadExperiments() {
  const data = await api("/api/experiments");
  experiments = data.experiments || [];

  const select = document.getElementById("experimentSelect");
  const currentVal = select.value;

  select.innerHTML = experiments.map(exp =>
    `<option value="${exp.experiment_id}">${exp.experiment_id}</option>`
  ).join("");

  if (currentVal && experiments.some(x => x.experiment_id === currentVal)) {
    select.value = currentVal;
  }
}

function collectConfigPayload() {
  return {
    task_type: document.getElementById("taskType").value,
    eval_metric: document.getElementById("evalMetric").value,
    time_limit: Number(document.getElementById("timeLimit").value),
    selected_models: checkedValues("modelsBox"),
    selected_feature_bank: checkedValues("featureBankBox"),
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
        await loadExperiments();
      }
    } catch (err) {
      clearInterval(trainingPollTimer);
      trainingPollTimer = null;
      console.error(err);
    }
  }, 1500);
}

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
    await loadExperiments();
    setActiveTab("dataTab");
  } catch (err) {
    alert(err.message);
  }
});

document.getElementById("saveConfigBtn").addEventListener("click", async () => {
  try {
    await api("/api/configure", "POST", collectConfigPayload());
    alert("Config saved.");
  } catch (err) {
    alert(err.message);
  }
});

document.getElementById("updatePreviewBtn").addEventListener("click", async () => {
  try {
    await api("/api/configure", "POST", collectConfigPayload());

    const data = await api("/api/update-preview-features", "POST", {
      selected_feature_bank: checkedValues("featureBankBox")
    });

    renderPreviewTable(data.columns, data.preview);
    setActiveTab("dataTab");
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
  refreshState();
});