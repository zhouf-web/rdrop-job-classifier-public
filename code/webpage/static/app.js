(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const ACTIVE = new Set(["queued", "validating", "running", "cancelling"]);
  const TERMINAL = new Set(["completed", "cancelled", "failed", "interrupted"]);
  const STATES = {
    queued: "排队中", validating: "校验中", running: "预测中", cancelling: "正在取消",
    completed: "已完成", cancelled: "已取消", failed: "失败", interrupted: "已中断",
  };
  const STORAGE_KEY = "function-prediction.selected-job";
  const numberFormat = new Intl.NumberFormat("zh-CN");
  const dateFormat = new Intl.DateTimeFormat("zh-CN", {
    month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", hour12: false,
  });
  const historyRows = new Map();
  const deletedIds = new Set();
  const state = {
    health: null, healthOK: false, jobsKnown: false, jobs: new Map(), selectedId: null,
    activeId: null, pendingFile: null, predicting: false, uploading: false,
    uncertainUpload: false, refreshing: false, syncPromise: null, lastSync: 0,
    pollTimer: null, pollRunning: false, pollFailures: 0, connectionError: "", pollError: "",
    predictMessage: "", predictTone: "", jobActionError: "", selectionError: "",
    cancelRequested: new Set(), cancelPending: null, deleteId: null, deleting: false,
    previewSignature: "", mutation: 0, initialized: false,
  };

  function content(element, value) {
    const next = value === null || value === undefined ? "" : String(value);
    if (element.textContent !== next) element.textContent = next;
  }

  function say(message) { content($("announcement"), message); }
  function numeric(value) {
    return typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : null;
  }
  function count(value) { return numeric(value) === null ? "—" : numberFormat.format(Math.floor(value)); }
  function probability(value) { return numeric(value) === null ? null : Math.min(1, value); }
  function percent(value) { return value === null ? "—" : `${(value * 100).toFixed(1)}%`; }
  function threshold() { return probability(state.health?.threshold) ?? 0.6; }
  function date(value) {
    const parsed = new Date(value);
    return value && !Number.isNaN(parsed.getTime()) ? dateFormat.format(parsed) : "—";
  }
  function eta(value) {
    if (numeric(value) === null) return "—";
    const seconds = Math.ceil(value);
    if (seconds < 60) return `${seconds} 秒`;
    if (seconds < 3600) return `${Math.floor(seconds / 60)} 分 ${seconds % 60} 秒`;
    return `${Math.floor(seconds / 3600)} 时 ${Math.floor((seconds % 3600) / 60)} 分`;
  }
  function fileSize(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }
  function jobPath(id) { return `/api/jobs/${encodeURIComponent(id)}`; }
  function orderedJobs() {
    return [...state.jobs.values()].sort((a, b) =>
      (Date.parse(b.created_at) || 0) - (Date.parse(a.created_at) || 0));
  }
  function selectedJob() { return state.jobs.get(state.selectedId); }
  function statusTone(jobState) {
    if (jobState === "completed") return "tone-success";
    if (jobState === "failed") return "tone-error";
    if (["cancelling", "cancelled", "interrupted"].includes(jobState)) return "tone-warning";
    return ACTIVE.has(jobState) ? "tone-active" : "";
  }
  function setBadge(element, label, tone = "") {
    content(element, label);
    element.className = `badge ${tone}`.trim();
  }
  function notice(element, message) {
    content(element, message);
    element.hidden = !message;
  }
  function rememberSelection(id) {
    try {
      if (id) localStorage.setItem(STORAGE_KEY, id);
      else localStorage.removeItem(STORAGE_KEY);
    } catch { /* Task recovery also works without browser storage. */ }
  }
  function savedSelection() {
    try { return localStorage.getItem(STORAGE_KEY); } catch { return null; }
  }

  class APIError extends Error {
    constructor(message, status = 0) { super(message); this.status = status; }
  }

  async function request(path, options = {}) {
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 20000);
    try {
      const response = await fetch(path, {
        ...options, signal: controller.signal, mode: "same-origin", credentials: "same-origin",
        redirect: "error", cache: "no-store",
      });
      let data;
      try { data = await response.json(); } catch { data = null; }
      if (!response.ok) {
        throw new APIError(typeof data?.detail === "string" ? data.detail : `请求失败（${response.status}）`, response.status);
      }
      if (data === null) throw new APIError("服务返回了无法识别的数据。");
      return data;
    } catch (error) {
      if (error instanceof APIError) throw error;
      throw new APIError(error.name === "AbortError" ? "请求超时，请刷新状态后重试。" : "无法连接本机服务，请检查服务是否运行。");
    } finally { window.clearTimeout(timeout); }
  }

  function upsert(job) {
    if (!job || typeof job.id !== "string" || !job.id || deletedIds.has(job.id)) return false;
    const previous = state.jobs.get(job.id);
    // Late poll responses must not turn a terminal job back into a running job.
    if (previous && TERMINAL.has(previous.state) && ACTIVE.has(job.state)) return false;
    if (previous && Date.parse(previous.updated_at) > Date.parse(job.updated_at)) return false;
    state.jobs.set(job.id, job);
    if (TERMINAL.has(job.state)) state.cancelRequested.delete(job.id);
    return true;
  }

  function reconcileActivity(healthId) {
    const active = orderedJobs().find((job) => ACTIVE.has(job.state));
    const hinted = typeof healthId === "string" && !deletedIds.has(healthId) ? healthId : null;
    state.activeId = active?.id || (hinted && !TERMINAL.has(state.jobs.get(hinted)?.state) ? hinted : null);
    if (!state.activeId) {
      window.clearTimeout(state.pollTimer);
      state.pollTimer = null;
      state.pollFailures = 0;
      state.pollError = "";
    }
  }

  function setTab(id, focus = false) {
    for (const tab of document.querySelectorAll('[role="tab"]')) {
      const selected = tab.id === id;
      tab.setAttribute("aria-selected", String(selected));
      tab.tabIndex = selected ? 0 : -1;
      $(tab.getAttribute("aria-controls")).hidden = !selected;
    }
    if (focus) $(id).focus();
  }

  function renderHealth() {
    const health = state.health;
    if (!state.healthOK) setBadge($("model-status"), state.refreshing ? "正在连接模型" : "服务未连接", "tone-warning");
    else setBadge($("model-status"), `${health.model_name || "模型"} · ${health.model_ready ? "已就绪" : "未就绪"}`, health.model_ready ? "tone-success" : "tone-warning");
    content($("device-status"), health ? `${health.device === "cuda" ? "GPU" : "CPU"}${health.device_name ? ` · ${health.device_name}` : ""}` : "设备待确认");
    content($("threshold"), threshold().toFixed(2));
    notice($("connection-notice"), state.connectionError || state.pollError);
  }

  function updateControls() {
    const serviceReady = state.healthOK && state.health?.model_ready === true && state.jobsKnown;
    const busy = Boolean(state.activeId) || state.uploading || state.predicting || state.uncertainUpload;
    const blocked = !serviceReady || busy;
    $("title-input").disabled = blocked;
    $("predict-button").disabled = blocked || !$("title-input").value.trim();
    $("clear-title").disabled = state.predicting || !$("title-input").value;
    $("choose-file").disabled = blocked;
    $("file-input").disabled = blocked;
    $("upload-button").disabled = blocked || !state.pendingFile;
    $("remove-file").disabled = state.uploading || !state.pendingFile;
    $("drop-zone").setAttribute("aria-disabled", String(blocked));
    $("refresh-status").disabled = state.refreshing;
    $("refresh-jobs").disabled = state.refreshing;
    content($("predict-button-text"), state.predicting ? "预测中…" : "开始预测");
    content($("upload-button-text"), state.uploading ? "上传中…" : "上传并预测");
    $("prediction-result").setAttribute("aria-busy", String(state.predicting));
    let message = state.predictMessage;
    let tone = state.predictTone;
    if (state.predicting) { message = "正在预测…"; tone = ""; }
    else if (!serviceReady && !message) message = state.refreshing ? "正在连接服务…" : "模型或任务状态未就绪，请刷新运行状态。";
    else if (state.activeId) { message = "批量任务结束后可进行单条预测。"; tone = ""; }
    else if (state.uploading) { message = "正在上传批量文件。"; tone = ""; }
    content($("predict-message"), message);
    $("predict-message").className = `inline-status ${tone}`.trim();
    $("active-notice").hidden = !state.activeId && !state.uncertainUpload;
    content($("active-notice-text"), state.activeId ? "批量任务进行中，单条预测和新上传暂不可用。" : "上传结果尚未确认，请刷新运行状态，避免重复上传。");
    $("show-active").hidden = !state.activeId;
    const job = selectedJob();
    const cancelling = job && (job.state === "cancelling" || state.cancelRequested.has(job.id) || state.cancelPending === job.id);
    $("cancel-job").disabled = !job || !ACTIVE.has(job.state) || Boolean(cancelling);
    content($("cancel-job-text"), cancelling ? "正在取消…" : "取消任务");
    $("delete-job").disabled = !job || !TERMINAL.has(job.state) || state.deleting;
    const downloadable = job?.state === "completed" && !(state.deleting && state.deleteId === job.id);
    const link = $("download-job");
    link.setAttribute("aria-disabled", String(!downloadable));
    link.tabIndex = downloadable ? 0 : -1;
    if (downloadable) {
      link.href = `${jobPath(job.id)}/download`;
      link.download = typeof job.output_name === "string" ? job.output_name : "";
    } else { link.removeAttribute("href"); link.removeAttribute("download"); }
  }

  function resetPrediction(label = "等待预测") {
    setBadge($("prediction-state"), label);
    content($("predicted-label"), "—");
    $("predicted-label").setAttribute("aria-label", "最终职能小类");
    content($("confidence"), "—");
    content($("review-status"), "—");
    content($("review-notice"), "");
    $("confidence").classList.remove("needs-review");
    $("review-status").classList.remove("needs-review");
    renderCandidates([]);
  }

  function renderCandidates(candidates) {
    document.querySelectorAll(".candidate").forEach((row, index) => {
      const candidate = candidates[index];
      const value = probability(candidate?.confidence);
      const label = typeof candidate?.label === "string" ? candidate.label : "—";
      content(row.querySelector(".candidate-label"), label);
      row.querySelector(".candidate-label").title = label;
      content(row.querySelector(".candidate-confidence"), percent(value));
      const progress = row.querySelector("progress");
      progress.value = value ?? 0;
      progress.classList.toggle("low-confidence", value !== null && value < threshold());
      progress.setAttribute("aria-label", `候选 ${index + 1}：${label}，置信度 ${percent(value)}`);
    });
  }

  function renderPrediction(result) {
    const value = probability(result.confidence);
    if (value === null || !Array.isArray(result.top3)) throw new APIError("预测结果不完整，请重试。");
    const label = typeof result.predicted_label === "string" ? result.predicted_label : "";
    const review = result.needs_review === true || value < threshold() || !label;
    content($("predicted-label"), review ? "" : label);
    $("predicted-label").setAttribute("aria-label", review ? "最终职能小类为空，需人工审核" : "最终职能小类");
    content($("confidence"), percent(value));
    content($("review-status"), review ? "需人工审核" : "无需审核");
    $("confidence").classList.toggle("needs-review", review);
    $("review-status").classList.toggle("needs-review", review);
    content($("review-notice"), review ? (value < threshold() ? `置信度低于 ${threshold().toFixed(2)}，最终标签留空，需人工审核。` : "最终标签留空，需人工审核。") : "");
    setBadge($("prediction-state"), review ? "待人工审核" : "预测完成", review ? "tone-warning" : "tone-success");
    renderCandidates(result.top3.slice(0, 3));
    say(review ? "预测完成，需人工审核，最终标签留空。" : `预测完成：${label}，置信度 ${percent(value)}。`);
  }

  async function predict(event) {
    event.preventDefault();
    if ($("predict-button").disabled) return;
    const title = $("title-input").value.trim();
    if (!title) return;
    state.predicting = true;
    state.predictMessage = "";
    state.predictTone = "";
    resetPrediction("预测中");
    updateControls();
    try {
      const result = await request("/api/predict", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ title }),
      });
      renderPrediction(result);
      state.predictMessage = "预测完成";
    } catch (error) {
      resetPrediction("预测未完成");
      state.predictMessage = error.message;
      state.predictTone = "tone-error";
      if (error.status === 409) await synchronize();
    } finally { state.predicting = false; updateControls(); }
  }

  function renderPreview(job) {
    const columns = Array.isArray(job.columns) ? job.columns : [];
    const preview = Array.isArray(job.preview) ? job.preview.slice(0, 5) : [];
    const signature = JSON.stringify([job.id, job.state, columns, preview]);
    if (signature === state.previewSignature) return;
    state.previewSignature = signature;
    $("preview-head").replaceChildren();
    $("preview-body").replaceChildren();
    const available = columns.length > 0 && preview.length > 0;
    $("preview-scroll").hidden = !available;
    $("preview-empty").hidden = available;
    content($("preview-empty"), ACTIVE.has(job.state) ? "等待文件校验" : "无可用预览");
    content($("preview-count"), `前 ${preview.length} 行 · ${columns.length} 列`);
    if (!available) return;
    const header = document.createElement("tr");
    for (const column of columns) {
      const cell = document.createElement("th");
      cell.scope = "col";
      content(cell, column);
      header.append(cell);
    }
    $("preview-head").append(header);
    for (const record of preview) {
      const row = document.createElement("tr");
      for (const column of columns) {
        const cell = document.createElement("td");
        const value = document.createElement("div");
        const item = record && Object.hasOwn(record, column) ? record[column] : "";
        content(value, item === null ? "" : typeof item === "object" ? JSON.stringify(item) : item);
        value.tabIndex = 0;
        cell.append(value);
        row.append(cell);
      }
      $("preview-body").append(row);
    }
  }

  function renderJob() {
    const job = selectedJob();
    $("job-section").hidden = !job;
    if (!job) return;
    setBadge($("job-state"), STATES[job.state] || "未知状态", statusTone(job.state));
    content($("job-filename"), job.filename || "未命名文件");
    content($("job-created"), `创建于 ${date(job.created_at)}`);
    content($("job-encoding"), job.encoding || "—");
    content($("job-batch-size"), count(job.inference_batch_size));
    content($("job-updated"), `更新于 ${date(job.updated_at)}`);
    const total = numeric(job.total_rows);
    const processed = numeric(job.processed_rows);
    const ratio = job.state === "completed" ? 100 : total > 0 ? Math.min(100, ((processed ?? 0) / total) * 100) : 0;
    content($("job-progress-text"), `${count(job.processed_rows)} / ${count(job.total_rows)} 行`);
    const indeterminate = ["queued", "validating"].includes(job.state) || (ACTIVE.has(job.state) && total === null);
    content($("job-percent"), indeterminate ? "—" : `${ratio.toFixed(1)}%`);
    if (indeterminate) $("job-progress").removeAttribute("value");
    else $("job-progress").value = ratio;
    for (const [id, field] of Object.entries({
      "metric-total": "total_rows", "metric-processed": "processed_rows", "metric-accepted": "accepted_rows",
      "metric-review": "review_rows", "metric-blank": "blank_rows",
    })) content($(id), count(job[field]));
    content($("metric-speed"), numeric(job.rows_per_second) === null ? "—" : `${numberFormat.format(Number(job.rows_per_second.toFixed(1)))} 行/秒`);
    content($("metric-eta"), ACTIVE.has(job.state) && job.state !== "cancelling" ? eta(job.eta_seconds) : "—");
    const messages = {
      queued: "任务已接收，等待处理。", validating: "正在校验文件并读取预览。", running: "正在预测。",
      cancelling: "取消请求已接收，等待当前处理结束。", completed: "任务已完成，结果可下载。",
      cancelled: "任务已取消，结果不可下载。", failed: "任务失败，结果不可下载。", interrupted: "任务已中断，结果不可下载。",
    };
    const pendingCancel = state.cancelRequested.has(job.id) && ACTIVE.has(job.state);
    content($("job-message"), pendingCancel ? "取消请求已发送，等待任务结束。" : messages[job.state] || "无法识别任务状态，请刷新。");
    $("job-message").className = `job-message ${statusTone(job.state)}`.trim();
    notice($("job-error"), state.jobActionError || state.selectionError || (typeof job.error === "string" ? job.error : ""));
    renderPreview(job);
  }

  function createHistoryRow(job) {
    const row = document.createElement("tr");
    const cells = Array.from({ length: 5 }, () => document.createElement("td"));
    const badge = document.createElement("span");
    cells[3].append(badge);
    const button = document.createElement("button");
    button.type = "button";
    button.className = "icon-button";
    if (window.lucide?.icons?.Eye) button.append(window.lucide.createElement(window.lucide.icons.Eye, { "aria-hidden": "true", focusable: "false" }));
    else content(button, "查看");
    button.addEventListener("click", () => selectJob(job.id, true));
    cells[4].append(button);
    row.append(...cells);
    return { row, cells, badge, button };
  }

  function renderHistory() {
    const jobs = orderedJobs();
    content($("history-count"), jobs.length);
    $("history-scroll").hidden = jobs.length === 0;
    if (state.jobsKnown) content($("history-message"), jobs.length ? "" : "暂无任务");
    for (const [id, item] of historyRows) {
      if (!state.jobs.has(id)) { item.row.remove(); historyRows.delete(id); }
    }
    jobs.forEach((job, index) => {
      let item = historyRows.get(job.id);
      if (!item) { item = createHistoryRow(job); historyRows.set(job.id, item); }
      content(item.cells[0], job.filename || "未命名文件");
      content(item.cells[1], date(job.created_at));
      content(item.cells[2], `${count(job.processed_rows)} / ${count(job.total_rows)}`);
      setBadge(item.badge, STATES[job.state] || "未知状态", statusTone(job.state));
      item.row.classList.toggle("is-selected", job.id === state.selectedId);
      item.button.setAttribute("aria-pressed", String(job.id === state.selectedId));
      item.button.setAttribute("aria-label", `查看任务：${job.filename || job.id}`);
      item.button.title = `查看任务：${job.filename || job.id}`;
      const current = $("history-body").children[index];
      if (current !== item.row) $("history-body").insertBefore(item.row, current || null);
    });
  }

  function render() { renderHealth(); renderJob(); renderHistory(); updateControls(); }

  async function selectJob(id, focus = false) {
    state.selectedId = id;
    rememberSelection(id);
    state.jobActionError = "";
    state.selectionError = "";
    render();
    if (focus) {
      $("job-heading").tabIndex = -1;
      $("job-heading").focus({ preventScroll: true });
      $("job-section").scrollIntoView({ block: "start", behavior: "auto" });
    }
    try {
      const job = await request(jobPath(id));
      upsert(job);
      reconcileActivity(state.activeId);
      render();
      schedulePoll();
    } catch (error) {
      if (state.selectedId === id) { state.selectionError = error.message; renderJob(); }
      if (error.status === 404) await synchronize();
    }
  }

  function schedulePoll(delay = 1000) {
    if (state.pollRunning) return;
    window.clearTimeout(state.pollTimer);
    state.pollTimer = null;
    if (state.activeId) state.pollTimer = window.setTimeout(pollActive, delay);
  }

  async function pollActive() {
    state.pollTimer = null;
    if (!state.activeId || state.pollRunning) return;
    const id = state.activeId;
    state.pollRunning = true;
    try {
      const job = await request(jobPath(id));
      upsert(job);
      state.pollFailures = 0;
      state.pollError = "";
      reconcileActivity(state.activeId);
      render();
      if (TERMINAL.has(job.state)) {
        say(`批量任务${STATES[job.state]}。`);
        await synchronize();
      }
    } catch (error) {
      state.pollFailures += 1;
      state.pollError = `${error.message} 任务状态暂未确认，将自动重试。`;
      renderHealth();
      if (error.status === 404) await synchronize();
    } finally {
      state.pollRunning = false;
      schedulePoll(state.pollFailures ? Math.min(15000, 1000 * (2 ** Math.min(state.pollFailures, 4))) : 1000);
    }
  }

  async function synchronize() {
    if (state.syncPromise) return state.syncPromise;
    state.syncPromise = (async () => {
      state.refreshing = true;
      const mutation = state.mutation;
      renderHealth();
      updateControls();
      const healthResult = await request("/api/health").then((data) => ({ data }), (error) => ({ error }));
      const jobsResult = await request("/api/jobs").then((data) => ({ data }), (error) => ({ error }));
      const errors = [];
      state.healthOK = !healthResult.error && typeof healthResult.data?.model_ready === "boolean";
      if (state.healthOK) state.health = healthResult.data;
      else errors.push(healthResult.error?.message || "运行状态返回格式不正确。");
      if (!jobsResult.error && Array.isArray(jobsResult.data?.jobs)) {
        const jobs = jobsResult.data.jobs.filter((job) => job && typeof job.id === "string");
        if (mutation === state.mutation) {
          const present = new Set(jobs.map((job) => job.id));
          for (const id of state.jobs.keys()) if (!present.has(id)) state.jobs.delete(id);
        }
        jobs.forEach(upsert);
        state.jobsKnown = true;
      } else {
        state.jobsKnown = false;
        errors.push(jobsResult.error?.message || "任务列表返回格式不正确。");
      }
      state.connectionError = [...new Set(errors)].join(" ");
      if (!errors.length) { state.uncertainUpload = false; state.pollError = ""; }
      reconcileActivity(state.healthOK ? state.health.active_job_id : state.activeId);
      if (!state.initialized || !state.jobs.has(state.selectedId)) {
        const saved = savedSelection();
        state.selectedId = state.activeId || (state.jobs.has(saved) ? saved : orderedJobs()[0]?.id) || null;
        rememberSelection(state.selectedId);
      }
      state.initialized = true;
      state.refreshing = false;
      state.lastSync = Date.now();
      render();
      if (!state.jobsKnown) content($("history-message"), "任务历史读取失败，请刷新。");
      schedulePoll();
    })();
    try { await state.syncPromise; } finally { state.syncPromise = null; }
  }

  function chooseFile(file) {
    if ($("choose-file").disabled) return;
    if (!file || !/\.csv$/i.test(file.name)) { uploadMessage("请选择 CSV 文件。", "tone-error"); return; }
    state.pendingFile = file;
    content($("file-name"), file.name);
    content($("file-size"), fileSize(file.size));
    uploadMessage("");
    $("upload-progress-area").hidden = true;
    updateControls();
  }

  function clearFile() {
    state.pendingFile = null;
    $("file-input").value = "";
    content($("file-name"), "未选择文件");
    content($("file-size"), "");
    updateControls();
  }

  function uploadMessage(message, tone = "") {
    content($("upload-message"), message);
    $("upload-message").className = `inline-status ${tone}`.trim();
  }

  function uploadFile(file) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/jobs");
      xhr.responseType = "json";
      xhr.upload.addEventListener("progress", (event) => {
        if (event.lengthComputable) {
          const value = Math.min(100, (event.loaded / event.total) * 100);
          $("upload-progress").value = value;
          content($("upload-percent"), `${value.toFixed(0)}%`);
        } else {
          $("upload-progress").removeAttribute("value");
          content($("upload-percent"), "—");
        }
      });
      xhr.upload.addEventListener("load", () => {
        $("upload-progress").value = 100;
        content($("upload-percent"), "100%");
        content($("upload-phase"), "上传完成，等待任务接收");
      });
      xhr.addEventListener("load", () => {
        if (xhr.status === 202 && typeof xhr.response?.job_id === "string" && xhr.response.job_id) resolve(xhr.response);
        else reject(new APIError(typeof xhr.response?.detail === "string" ? xhr.response.detail : "未收到有效的任务编号，请刷新状态确认上传结果。", xhr.status));
      });
      xhr.addEventListener("error", () => reject(new APIError("上传连接中断，请刷新状态确认上传结果。")));
      xhr.addEventListener("abort", () => reject(new APIError("上传已中止，请刷新状态确认上传结果。")));
      const data = new FormData();
      data.append("file", file);
      xhr.send(data);
    });
  }

  async function upload() {
    if ($("upload-button").disabled || !state.pendingFile) return;
    const file = state.pendingFile;
    state.uploading = true;
    state.jobActionError = "";
    state.selectionError = "";
    uploadMessage("");
    $("upload-progress-area").hidden = false;
    $("upload-progress").value = 0;
    content($("upload-percent"), "0%");
    content($("upload-phase"), "正在上传");
    updateControls();
    try {
      const result = await uploadFile(file);
      state.mutation += 1;
      state.activeId = result.job_id;
      state.selectedId = result.job_id;
      rememberSelection(result.job_id);
      upsert({ id: result.job_id, filename: file.name, state: "queued" });
      clearFile();
      content($("upload-phase"), "上传完成");
      uploadMessage("任务已接收。");
      say("文件上传完成，批量任务已接收。");
      try { upsert(await request(jobPath(result.job_id))); }
      catch (error) { state.pollError = error.message; }
      reconcileActivity(state.activeId);
    } catch (error) {
      uploadMessage(error.message, "tone-error");
      content($("upload-phase"), "上传未确认");
      state.uncertainUpload = !error.status || error.status >= 500 || (error.status >= 200 && error.status < 300);
      if (state.uncertainUpload || error.status === 409) await synchronize();
    } finally {
      state.uploading = false;
      render();
      schedulePoll();
    }
  }

  async function cancelJob() {
    const job = selectedJob();
    if (!job || $("cancel-job").disabled) return;
    const id = job.id;
    state.cancelPending = id;
    state.jobActionError = "";
    updateControls();
    try {
      const updated = await request(`${jobPath(id)}/cancel`, { method: "POST" });
      state.mutation += 1;
      upsert(updated);
      if (ACTIVE.has(updated.state)) state.cancelRequested.add(id);
      reconcileActivity(state.activeId);
      say(TERMINAL.has(updated.state) ? `任务${STATES[updated.state]}。` : "取消请求已发送，等待任务结束。");
      if (TERMINAL.has(updated.state)) await synchronize();
    } catch (error) {
      if (state.selectedId === id) state.jobActionError = `${error.message} 取消尚未确认。`;
      if (error.status === 409 || error.status === 404) await synchronize();
    } finally { state.cancelPending = null; render(); schedulePoll(); }
  }

  function openDelete() {
    const job = selectedJob();
    if (!job || !TERMINAL.has(job.state)) return;
    state.deleteId = job.id;
    content($("delete-filename"), job.filename || job.id);
    content($("delete-error"), "");
    $("delete-dialog").showModal();
  }

  function closeDelete() {
    if (!state.deleting) $("delete-dialog").close();
  }

  async function deleteJob() {
    const id = state.deleteId;
    if (!id || state.deleting) return;
    const job = state.jobs.get(id);
    if (!job || !TERMINAL.has(job.state)) { content($("delete-error"), "此任务当前不可清理，请关闭后刷新。"); return; }
    state.deleting = true;
    for (const button of ["confirm-delete", "keep-job", "close-delete"]) $(button).disabled = true;
    content($("confirm-delete-text"), "正在清理…");
    content($("delete-error"), "");
    updateControls();
    try {
      const result = await request(jobPath(id), { method: "DELETE" });
      if (result.deleted !== true) throw new APIError("清理结果未确认，请刷新任务列表。");
      state.mutation += 1;
      deletedIds.add(id);
      state.jobs.delete(id);
      if (state.selectedId === id) {
        state.selectedId = state.activeId || orderedJobs()[0]?.id || null;
        rememberSelection(state.selectedId);
        state.jobActionError = "";
        state.selectionError = "";
      }
      $("delete-dialog").close();
      render();
      $("history-heading").tabIndex = -1;
      $("history-heading").focus();
      say("选中任务已清理，原始源文件不受影响。");
    } catch (error) { content($("delete-error"), error.message); }
    finally {
      state.deleting = false;
      for (const button of ["confirm-delete", "keep-job", "close-delete"]) $(button).disabled = false;
      content($("confirm-delete-text"), "确认清理");
      updateControls();
    }
  }

  window.lucide?.createIcons({ attrs: { "aria-hidden": "true", focusable: "false" } });
  const tabs = [...document.querySelectorAll('[role="tab"]')];
  tabs.forEach((tab, index) => {
    tab.addEventListener("click", () => setTab(tab.id));
    tab.addEventListener("keydown", (event) => {
      let next;
      if (event.key === "ArrowRight") next = (index + 1) % tabs.length;
      if (event.key === "ArrowLeft") next = (index + tabs.length - 1) % tabs.length;
      if (event.key === "Home") next = 0;
      if (event.key === "End") next = tabs.length - 1;
      if (next !== undefined) { event.preventDefault(); setTab(tabs[next].id, true); }
    });
  });
  $("predict-form").addEventListener("submit", predict);
  $("title-input").addEventListener("input", () => {
    state.predictMessage = "";
    state.predictTone = "";
    resetPrediction();
    updateControls();
  });
  $("clear-title").addEventListener("click", () => {
    $("title-input").value = "";
    state.predictMessage = "";
    state.predictTone = "";
    resetPrediction();
    updateControls();
    if (!$("title-input").disabled) $("title-input").focus();
  });
  $("choose-file").addEventListener("click", () => $("file-input").click());
  $("file-input").addEventListener("change", (event) => {
    if (event.target.files[0]) chooseFile(event.target.files[0]);
    event.target.value = "";
  });
  $("remove-file").addEventListener("click", () => { clearFile(); uploadMessage(""); });
  $("upload-button").addEventListener("click", upload);
  let dragDepth = 0;
  $("drop-zone").addEventListener("dragenter", (event) => {
    event.preventDefault();
    dragDepth += 1;
    if (!$("choose-file").disabled) $("drop-zone").classList.add("drag-over");
  });
  $("drop-zone").addEventListener("dragover", (event) => {
    event.preventDefault();
    if (event.dataTransfer) event.dataTransfer.dropEffect = $("choose-file").disabled ? "none" : "copy";
  });
  $("drop-zone").addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (!dragDepth) $("drop-zone").classList.remove("drag-over");
  });
  $("drop-zone").addEventListener("drop", (event) => {
    event.preventDefault();
    dragDepth = 0;
    $("drop-zone").classList.remove("drag-over");
    if ($("choose-file").disabled) return;
    const files = event.dataTransfer?.files;
    if (files?.length !== 1) { uploadMessage("请一次选择一个 CSV 文件。", "tone-error"); return; }
    chooseFile(files[0]);
  });
  // A missed drop must not navigate away from an in-progress task.
  for (const name of ["dragover", "drop"]) document.addEventListener(name, (event) => {
    if ([...(event.dataTransfer?.types || [])].includes("Files")) event.preventDefault();
  });
  $("refresh-status").addEventListener("click", synchronize);
  $("refresh-jobs").addEventListener("click", synchronize);
  $("show-active").addEventListener("click", async () => {
    setTab("tab-batch");
    if (state.activeId) await selectJob(state.activeId, true);
  });
  $("cancel-job").addEventListener("click", cancelJob);
  $("delete-job").addEventListener("click", openDelete);
  $("close-delete").addEventListener("click", closeDelete);
  $("keep-job").addEventListener("click", closeDelete);
  $("confirm-delete").addEventListener("click", deleteJob);
  $("delete-dialog").addEventListener("cancel", (event) => { if (state.deleting) event.preventDefault(); });
  $("delete-dialog").addEventListener("close", () => { state.deleteId = null; });
  $("download-job").addEventListener("click", (event) => {
    if ($( "download-job").getAttribute("aria-disabled") === "true") event.preventDefault();
  });
  const refreshOnReturn = () => {
    if (!document.hidden && Date.now() - state.lastSync > 15000 && !state.uploading && !state.predicting) synchronize();
  };
  document.addEventListener("visibilitychange", refreshOnReturn);
  window.addEventListener("focus", refreshOnReturn);
  window.addEventListener("online", synchronize);
  window.addEventListener("pagehide", () => window.clearTimeout(state.pollTimer));
  window.addEventListener("pageshow", (event) => { if (event.persisted) synchronize(); });
  synchronize();
})();
