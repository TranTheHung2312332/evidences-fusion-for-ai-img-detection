(() => {
  const state = {
    capabilities: null,
    file: null,
    semanticMode: "auto",
    activeTab: "provenance",
    history: [],
  };

  const els = {
    statusPills: document.getElementById("statusPills"),
    spaiNotice: document.getElementById("spaiNotice"),
    spaiNoticeText: document.getElementById("spaiNoticeText"),
    dropzone: document.getElementById("dropzone"),
    fileInput: document.getElementById("fileInput"),
    dropzoneEmpty: document.getElementById("dropzoneEmpty"),
    previewWrap: document.getElementById("previewWrap"),
    previewImg: document.getElementById("previewImg"),
    previewMeta: document.getElementById("previewMeta"),
    clearBtn: document.getElementById("clearBtn"),
    modelGrid: document.getElementById("modelGrid"),
    semanticModeGroup: document.getElementById("semanticModeGroup"),
    workerFields: document.getElementById("workerFields"),
    manualFields: document.getElementById("manualFields"),
    thinking: document.getElementById("thinking"),
    vlmModel: document.getElementById("vlmModel"),
    semanticStreamCard: document.getElementById("semanticStreamCard"),
    semanticStreamTitle: document.getElementById("semanticStreamTitle"),
    semanticStreamText: document.getElementById("semanticStreamText"),
    manualReport: document.getElementById("manualReport"),
    fillSampleReport: document.getElementById("fillSampleReport"),
    thresholdOverride: document.getElementById("thresholdOverride"),
    useCacheMatch: document.getElementById("useCacheMatch"),
    allowZeroFFallback: document.getElementById("allowZeroFFallback"),
    enableDeltaS: document.getElementById("enableDeltaS"),
    enableDeltaP: document.getElementById("enableDeltaP"),
    semanticApiNotice: document.getElementById("semanticApiNotice"),
    semanticApiNoticeTitle: document.getElementById("semanticApiNoticeTitle"),
    semanticApiNoticeText: document.getElementById("semanticApiNoticeText"),
    analyzeBtn: document.getElementById("analyzeBtn"),
    analyzeSpinner: document.getElementById("analyzeSpinner"),
    analysisProgress: document.getElementById("analysisProgress"),
    analysisProgressTitle: document.getElementById("analysisProgressTitle"),
    analysisProgressSteps: document.getElementById("analysisProgressSteps"),
    errorBox: document.getElementById("errorBox"),
    emptyResults: document.getElementById("emptyResults"),
    resultsContent: document.getElementById("resultsContent"),
    warningsBox: document.getElementById("warningsBox"),
    verdictCard: document.getElementById("verdictCard"),
    primaryModelLabel: document.getElementById("primaryModelLabel"),
    verdictBadge: document.getElementById("verdictBadge"),
    verdictMeta: document.getElementById("verdictMeta"),
    gaugeValue: document.getElementById("gaugeValue"),
    gaugeFill: document.getElementById("gaugeFill"),
    gaugeThreshold: document.getElementById("gaugeThreshold"),
    thresholdText: document.getElementById("thresholdText"),
    rcCard: document.getElementById("rcCard"),
    rcDeltaPill: document.getElementById("rcDeltaPill"),
    rcSummaryRow: document.getElementById("rcSummaryRow"),
    rcGatesGrid: document.getElementById("rcGatesGrid"),
    tabProvenance: document.getElementById("tabProvenance"),
    tabForensic: document.getElementById("tabForensic"),
    tabSemantic: document.getElementById("tabSemantic"),
    historyCard: document.getElementById("historyCard"),
    historyList: document.getElementById("historyList"),
  };

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function pct(v) {
    return `${(Number(v) * 100).toFixed(2)}%`;
  }

  function setText(element, value) {
    if (element) element.textContent = value;
  }

  function createProgressId() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return window.crypto.randomUUID().replace(/-/g, "");
    }
    return Array.from({ length: 32 }, () =>
      Math.floor(Math.random() * 16).toString(16),
    ).join("");
  }

  function renderSemanticStream(stream) {
    if (!stream || !stream.text) {
      els.semanticStreamCard.classList.add("hidden");
      setText(els.semanticStreamText, "");
      return;
    }
    setText(
      els.semanticStreamTitle,
      stream.phase === "thinking" ? "Thinking..." : "Kết quả Semantic (LLM)",
    );
    if (els.semanticStreamText.textContent !== stream.text) {
      setText(els.semanticStreamText, stream.text);
      els.semanticStreamText.scrollTop = els.semanticStreamText.scrollHeight;
    }
    els.semanticStreamCard.classList.remove("hidden");
  }

  function renderAnalysisProgress(progress) {
    renderSemanticStream(progress.semantic_stream);
    if (!els.analysisProgress || !els.analysisProgressSteps) return;
    els.analysisProgress.classList.remove("hidden");
    const steps = Array.isArray(progress.steps) ? progress.steps : [];
    const activeStep = [...steps]
      .reverse()
      .find((step) => step.status === "active");
    const title =
      progress.status === "complete"
        ? "Hoàn tất phân tích"
        : progress.status === "failed"
          ? "Phân tích thất bại"
          : activeStep?.label || "Đang xử lý...";
    setText(els.analysisProgressTitle, title);
    els.analysisProgressSteps.replaceChildren();

    for (const step of steps) {
      const item = document.createElement("li");
      item.className = `analysis-progress-step is-${step.status}`;
      const marker = document.createElement("span");
      marker.className = "progress-marker";
      marker.textContent =
        step.status === "done" ? "✓" : step.status === "failed" ? "!" : "…";
      const label = document.createElement("span");
      label.textContent = step.label;
      item.append(marker, label);
      els.analysisProgressSteps.append(item);
    }
  }

  function delay(milliseconds) {
    return new Promise((resolve) => window.setTimeout(resolve, milliseconds));
  }

  async function pollAnalysisProgress(progressId, isRequestSettled) {
    while (true) {
      const response = await fetch(`/api/progress/${progressId}`, {
        cache: "no-store",
      });
      if (response.status === 404) {
        if (isRequestSettled()) return;
        await delay(350);
        continue;
      }
      if (!response.ok) {
        throw new Error(`Progress request failed (HTTP ${response.status}).`);
      }
      const progress = await response.json();
      renderAnalysisProgress(progress);
      if (progress.status !== "running") return;
      if (isRequestSettled()) {
        await delay(50);
        continue;
      }
      await delay(350);
    }
  }

  function hideSemanticApiNotice() {
    if (!els.semanticApiNotice) return;
    els.semanticApiNotice.classList.add("hidden");
  }

  function showSemanticApiNotice(warning) {
    if (!els.semanticApiNotice) return;
    const message = warning
      .replace(/^Semantic \(S\) skipped:\s*/, "")
      .replace(/^Semantic failed; manual report used instead:\s*/, "");
    if (els.semanticApiNoticeTitle) {
      els.semanticApiNoticeTitle.textContent = "Semantic không khả dụng";
    }
    if (els.semanticApiNoticeText) {
      els.semanticApiNoticeText.textContent = message;
    }
    els.semanticApiNotice.classList.remove("hidden");
  }

  async function loadCapabilities() {
    const resp = await fetch("/api/capabilities");
    const caps = await resp.json();
    state.capabilities = caps;
    renderStatus(caps);
    renderModels(caps);
  }

  function renderStatus(caps) {
    const fReady = caps.branches.f_spai.ready;
    const pills = [
      `<span class="pill pill-info">${caps.device === "cuda" ? "GPU: " + escapeHtml(caps.gpu_name) : "CPU Mode"}</span>`,
      `<span class="pill ${fReady ? "pill-ok" : "pill-warn"}">Forensic F (SPAI): ${fReady ? "Ready" : "Not Setup"}</span>`,
      `<span class="pill pill-ok">Provenance P: ${caps.branches.p_provenance.exiftool_available ? "ExifTool" : "Pillow + C2PA Scan"}</span>`,
    ];
    if (els.statusPills) els.statusPills.innerHTML = pills.join("");
    if (!fReady) {
      const reasons = [];
      if (!caps.branches.f_spai.weights_present)
        reasons.push("thiếu weight/spai.pth");
      if (!caps.branches.f_spai.repo_present)
        reasons.push("chưa clone spai_repo");
      const missPkgs = Object.entries(caps.branches.f_spai.deps)
        .filter(([, ok]) => !ok)
        .map(([k]) => k);
      if (missPkgs.length)
        reasons.push("thiếu package: " + missPkgs.join(", "));
      setText(
        els.spaiNoticeText,
        `Hiện tại (${reasons.join("; ")}). Mô hình RC cần SPAI (F); bạn có thể bật fallback F = 0 hoặc dùng ảnh khớp cache benchmark, hoặc cài SPAI bằng lệnh:`,
      );
      els.spaiNotice.classList.remove("hidden");
    } else {
      els.spaiNotice.classList.add("hidden");
    }
  }

  function renderModels(caps) {
    const spaiReady = caps.branches.f_spai.ready;
    els.modelGrid.innerHTML = caps.models
      .filter((m) => m.id === "rc")
      .map((m) => {
        let badge = `<span class="model-badge badge-missing">Thiếu weight</span>`;
        const checked = m.weight_exists;
        let disabled = !m.weight_exists;
        if (m.weight_exists && (!m.needs_spai || spaiReady)) {
          badge = `<span class="model-badge badge-ready">${m.val_acc ? "Val " + (m.val_acc * 100).toFixed(1) + "%" : "Ready"}</span>`;
        } else if (m.weight_exists && m.needs_spai && !spaiReady) {
          badge = `<span class="model-badge badge-partial">Cần SPAI (F) hoặc fallback</span>`;
        }
        return `
          <label class="model-card">
            <input type="checkbox" name="model" value="${escapeHtml(m.id)}" ${checked ? "checked" : ""} ${disabled ? "disabled" : ""} />
            <div class="model-card-body">
              <div class="model-card-top">
                <span class="model-name">${escapeHtml(m.name)}</span>
                ${badge}
              </div>
              <div class="model-desc">${escapeHtml(m.description)}</div>
            </div>
          </label>
        `;
      })
      .join("");
  }

  function setFile(file) {
    if (!file) return;
    hideSemanticApiNotice();
    state.file = file;
    els.dropzoneEmpty.classList.add("hidden");
    els.previewWrap.classList.remove("hidden");
    els.analyzeBtn.disabled = false;
    els.errorBox.classList.add("hidden");

    const sizeKB = (file.size / 1024).toFixed(1);
    const isDng = file.name.toLowerCase().endsWith(".dng");
    if (isDng) {
      els.previewImg.removeAttribute("src");
      els.previewImg.alt = "DNG RAW file selected";
      setText(els.previewMeta, `${file.name} · ${sizeKB} KB (RAW DNG)`);
      return;
    }

    const reader = new FileReader();
    reader.onload = (e) => {
      els.previewImg.src = e.target.result;
      els.previewImg.onload = () => {
        setText(
          els.previewMeta,
          `${file.name} · ${els.previewImg.naturalWidth}×${els.previewImg.naturalHeight} px · ${sizeKB} KB`,
        );
      };
    };
    reader.readAsDataURL(file);
  }

  function clearFile() {
    hideSemanticApiNotice();
    state.file = null;
    els.fileInput.value = "";
    els.dropzoneEmpty.classList.remove("hidden");
    els.previewWrap.classList.add("hidden");
    els.previewImg.removeAttribute("src");
    els.analyzeBtn.disabled = true;
    els.errorBox.classList.add("hidden");
    if (els.analysisProgress) els.analysisProgress.classList.add("hidden");
    if (els.analysisProgressSteps) els.analysisProgressSteps.replaceChildren();
    renderSemanticStream(null);
  }

  async function runPrediction() {
    if (!state.file) return;
    hideSemanticApiNotice();
    const selectedModels = Array.from(
      els.modelGrid.querySelectorAll('input[name="model"]:checked'),
    ).map((el) => el.value);
    if (!selectedModels.length) {
      showError("Mô hình RC chưa sẵn sàng. Kiểm tra checkpoint RC.");
      return;
    }

    els.errorBox.classList.add("hidden");
    els.analyzeBtn.disabled = true;
    els.analyzeSpinner.classList.remove("hidden");
    renderAnalysisProgress({
      status: "running",
      steps: [
        { label: "Đang gửi ảnh và bắt đầu phân tích...", status: "active" },
      ],
    });

    const form = new FormData();
    form.append("image", state.file, state.file.name);
    form.append("models", selectedModels.join(","));
    form.append("semantic_mode", state.semanticMode);
    form.append("manual_report", els.manualReport.value);
    form.append("thinking", String(els.thinking.checked));
    form.append("vlm_model", els.vlmModel.value);
    form.append("threshold_override", els.thresholdOverride.value.trim());
    form.append(
      "use_cache_if_matched",
      String(els.useCacheMatch ? els.useCacheMatch.checked : true),
    );
    form.append(
      "allow_zero_f_fallback",
      String(els.allowZeroFFallback ? els.allowZeroFFallback.checked : false),
    );
    form.append("enable_delta_s", String(els.enableDeltaS.checked));
    form.append("enable_delta_p", String(els.enableDeltaP.checked));

    const t0 = performance.now();
    const progressId = createProgressId();
    let requestSettled = false;
    let progressPollingError = null;
    const progressTask = pollAnalysisProgress(
      progressId,
      () => requestSettled,
    ).catch((err) => {
      progressPollingError = err;
    });
    if (state.semanticMode === "auto" || state.semanticMode === "manual") {
      if (els.tabSemantic) {
        els.tabSemantic.innerHTML =
          state.semanticMode === "auto"
            ? '<p class="muted-text">Đang gọi LLM để tạo kết quả Semantic...</p>'
            : '<p class="muted-text">Đang xử lý báo cáo Semantic thủ công...</p>';
      }
    }
    try {
      const resp = await fetch("/api/predict", {
        method: "POST",
        headers: { "X-Progress-ID": progressId },
        body: form,
      });
      const data = await resp.json();
      requestSettled = true;
      await progressTask;
      if (!resp.ok) {
        throw new Error(data.error || `HTTP ${resp.status}`);
      }
      if (progressPollingError) {
        showError(
          `Không thể tải tiến độ phân tích: ${progressPollingError.message}`,
        );
      }
      const elapsedSec = ((performance.now() - t0) / 1000).toFixed(2);
      renderResults(data, elapsedSec);
      const semanticApiWarning = (data.warnings || []).find(
        (warning) =>
          typeof warning === "string" &&
          (warning.startsWith("Semantic (S) skipped:") ||
            warning.startsWith("Semantic failed; manual report used instead:")),
      );
      if (semanticApiWarning) showSemanticApiNotice(semanticApiWarning);
    } catch (err) {
      requestSettled = true;
      await progressTask;
      renderAnalysisProgress({
        status: "failed",
        steps: [
          {
            label: err.message || String(err),
            status: "failed",
          },
        ],
      });
      showError(err.message || String(err));
    } finally {
      requestSettled = true;
      await progressTask;
      renderSemanticStream(null);
      els.analyzeBtn.disabled = !state.file;
      els.analyzeSpinner.classList.add("hidden");
    }
  }

  function showError(msg) {
    if (!els.errorBox) return;
    els.errorBox.textContent = msg;
    els.errorBox.classList.remove("hidden");
  }

  function pickPrimaryPrediction(preds) {
    const priority = ["rc", "rcca", "sfp", "scca", "s", "p", "f"];
    for (const id of priority) {
      if (preds[id] && preds[id].status === "ok") return preds[id];
    }
    return null;
  }

  function renderResults(data, elapsedSec) {
    els.emptyResults.classList.add("hidden");
    els.resultsContent.classList.remove("hidden");

    // Warnings
    if (data.warnings && data.warnings.length) {
      els.warningsBox.innerHTML =
        `<strong>Lưu ý pipeline:</strong><ul>` +
        data.warnings.map((w) => `<li>${escapeHtml(w)}</li>`).join("") +
        `</ul>`;
      els.warningsBox.classList.remove("hidden");
    } else {
      els.warningsBox.classList.add("hidden");
    }

    // Primary Verdict
    const primary = pickPrimaryPrediction(data.predictions);
    const modelMeta = new Map(
      (state.capabilities?.models || []).map((m) => [m.id, m]),
    );
    els.verdictCard.classList.remove("is-ai", "is-real");
    if (primary) {
      const isAi = primary.verdict === "AI-GENERATED";
      els.verdictCard.classList.add(isAi ? "is-ai" : "is-real");
      setText(
        els.primaryModelLabel,
        modelMeta.get(primary.model_id)?.name || primary.model_id.toUpperCase(),
      );
      setText(els.verdictBadge, isAi ? "AI-GENERATED" : "REAL / AUTHENTIC");

      const scorePct = primary.score * 100;
      const thPct = primary.threshold * 100;
      setText(els.gaugeValue, `${scorePct.toFixed(1)}%`);
      els.gaugeFill.style.width = `${Math.max(2, Math.min(100, scorePct))}%`;
      els.gaugeFill.style.background = isAi ? "var(--ai)" : "var(--real)";
      els.gaugeThreshold.style.left = `${thPct}%`;
      setText(els.thresholdText, `Ngưỡng: ${thPct.toFixed(1)}%`);
    } else {
      setText(els.primaryModelLabel, "NO MODEL SUCCEEDED");
      setText(els.verdictBadge, "UNAVAILABLE");
      setText(
        els.verdictMeta,
        "Kiểm tra lại thông báo lỗi hoặc thiếu điều kiện ở trên.",
      );
      setText(els.gaugeValue, "—");
      els.gaugeFill.style.width = "0%";
    }

    // Model comparison table
    const order = ["rc", "rcca", "sfp", "scca", "s", "p", "f"];
    const rowsHtml = order
      .filter((id) => id in data.predictions)
      .map((id) => {
        const p = data.predictions[id];
        const label = modelMeta.get(id)?.name || id.toUpperCase();
        if (p.status !== "ok") {
          return `
            <tr>
              <td><strong>${escapeHtml(label)}</strong></td>
              <td class="tag-na">—</td>
              <td class="tag-na">—</td>
              <td class="tag-na">${escapeHtml(p.status)}</td>
              <td class="muted-text">${escapeHtml(p.reason || "")}</td>
            </tr>
          `;
        }
        const isAi = p.verdict === "AI-GENERATED";
        const notes = [];
        if (p.active_coalitions)
          notes.push("Coalitions: " + p.active_coalitions.join(", "));
        if (p.zero_f_fallback) notes.push("Zero-F fallback");
        if (p.provenance_available === false)
          notes.push("P unavailable (neutral 0.5)");
        return `
          <tr>
            <td><strong>${escapeHtml(label)}</strong></td>
            <td>
              <div class="score-bar-cell">
                <div class="mini-bar"><div class="mini-bar-fill" style="width:${(p.score * 100).toFixed(1)}%;background:${isAi ? "var(--ai)" : "var(--real)"}"></div></div>
                <span>${pct(p.score)}</span>
              </div>
            </td>
            <td>${pct(p.threshold)}</td>
            <td class="${isAi ? "tag-ai" : "tag-real"}">${escapeHtml(p.verdict)}</td>
            <td class="muted-text">${escapeHtml(notes.join(" · ") || "—")}</td>
          </tr>
        `;
      })
      .join("");
    // RC interpretability
    const rc = data.predictions.rc;
    if (els.rcCard && els.rcDeltaPill && els.rcSummaryRow && els.rcGatesGrid) {
      if (rc && rc.status === "ok") {
        els.rcCard.classList.remove("hidden");
        const delta = rc.correction_delta * 100;
        setText(
          els.rcDeltaPill,
          `Δ RC - SFP: ${delta >= 0 ? "+" : ""}${delta.toFixed(2)} pts`,
        );
        const deltaSStatus = rc.delta_s_enabled === false ? "Tắt" : "Bật";
        const deltaPStatus = rc.delta_p_enabled === false ? "Tắt" : "Bật";
        els.rcSummaryRow.innerHTML = `
          <div class="stat-box"><div class="k">Base SFP Score</div><div class="v">${pct(rc.base_sfp_score)}</div></div>
          <div class="stat-box"><div class="k">RC Corrected Score</div><div class="v">${pct(rc.score)}</div></div>
          <div class="stat-box"><div class="k">Threshold (Raw / Ctrl)</div><div class="v">${pct(rc.thresholds.raw)} / ${pct(rc.thresholds.controlled)}</div></div>
          <div class="stat-box"><div class="k">Loại bỏ ΔS / ΔP</div><div class="v">${deltaSStatus} / ${deltaPStatus}</div></div>
        `;
        const renderBranchHeads = (title, masses, nulls, enabled) => `
          <div class="gate-branch">
            <h4>${escapeHtml(title)}</h4>
            ${
              enabled
                ? masses
                    .map(
                      (m, idx) => `
                <div class="head-row">
                  <span>H${idx}</span>
                  <div class="head-track"><div class="head-fill" style="width:${(m * 100).toFixed(1)}%"></div></div>
                  <span>${(m * 100).toFixed(0)}% (null ${(nulls[idx] * 100).toFixed(0)}%)</span>
                </div>
              `,
                    )
                    .join("")
                : '<p class="muted-text">Nhánh hiệu chỉnh đang tắt.</p>'
            }
          </div>
        `;
        els.rcGatesGrid.innerHTML =
          renderBranchHeads(
            "Semantic Correction Heads (S)",
            rc.gates.s_heads_content_mass,
            rc.gates.s_heads_null_gate,
            rc.delta_s_enabled !== false,
          ) +
          renderBranchHeads(
            "Provenance Correction Heads (P)",
            rc.gates.p_heads_content_mass,
            rc.gates.p_heads_null_gate,
            rc.delta_p_enabled !== false,
          );
      } else {
        els.rcCard.classList.add("hidden");
      }
    }

    // Evidence tabs
    if (data.evidence) {
      renderEvidence(data.evidence);
    }

    // Session history
    if (primary) {
      state.history.unshift({
        filename: data.image.filename,
        model: primary.model_id.toUpperCase(),
        score: primary.score,
        verdict: primary.verdict,
      });
      state.history = state.history.slice(0, 6);
      els.historyCard.classList.remove("hidden");
      els.historyList.innerHTML = state.history
        .map(
          (h) => `
          <div class="history-item">
            <span><strong>${escapeHtml(h.filename)}</strong> (${escapeHtml(h.model)})</span>
            <span class="${h.verdict === "AI-GENERATED" ? "tag-ai" : "tag-real"}">${pct(h.score)} · ${escapeHtml(h.verdict)}</span>
          </div>
        `,
        )
        .join("");
    }
  }

  function renderEvidence(ev) {
    const p = ev.provenance || {};
    if (els.tabProvenance) {
      if (p.available) {
        els.tabProvenance.innerHTML = `
          <div class="kv-grid">
            <div class="kv-item"><div class="k">P Branch Score</div><div class="v">${p.p_score != null ? pct(p.p_score) : "—"}</div></div>
          </div>
          <pre class="code-block">${escapeHtml(p.text || "Không có chi tiết provenance.")}</pre>
        `;
      } else {
        els.tabProvenance.innerHTML = `<p class="muted-text">${escapeHtml(p.text || "Provenance chưa khả dụng.")}</p>`;
      }
    }

    const f = ev.forensic || {};
    if (els.tabForensic) {
      if (f.available) {
        els.tabForensic.innerHTML = `
          <div class="kv-grid">
            <div class="kv-item"><div class="k">SPAI Probability</div><div class="v">${f.prob != null ? pct(f.prob) : "—"}</div></div>
          </div>
        `;
      } else {
        els.tabForensic.innerHTML = `<p class="muted-text">${escapeHtml(f.reason || "Forensic chưa khả dụng.")}</p>`;
      }
    }

    // Semantic
    const s = ev.semantic || {};
    if (!els.tabSemantic) return;
    if (s.available) {
      els.tabSemantic.innerHTML = `
        <div class="kv-grid">
          <div class="kv-item"><div class="k">VLM Model</div><div class="v">${escapeHtml(s.model_id || "—")}</div></div>
        </div>
        <div class="field-header-inline">
          <span class="muted-text" role="status" data-translation-status></span>
          <button type="button" class="btn-ghost btn-xs" data-translate>Dịch sang tiếng Việt</button>
        </div>
        <pre class="code-block">${escapeHtml(s.report)}</pre>
      `;
      bindSemanticTranslation(s.report);
    } else {
      els.tabSemantic.innerHTML = `<p class="muted-text">Chưa có báo cáo ngữ nghĩa (chọn Auto VLM API; nhập API key nếu endpoint yêu cầu, hoặc nhập báo cáo thủ công).</p>`;
    }
  }

  function bindSemanticTranslation(report) {
    const button = els.tabSemantic.querySelector("[data-translate]");
    const status = els.tabSemantic.querySelector("[data-translation-status]");
    const reportEl = els.tabSemantic.querySelector("pre.code-block");
    let translation = "";
    let showingTranslation = false;

    function showReport(translated) {
      showingTranslation = translated;
      setText(reportEl, translated ? translation : report);
      reportEl.scrollTop = 0;
      setText(button, translated ? "Xem bản gốc" : "Dịch sang tiếng Việt");
    }

    button.addEventListener("click", async () => {
      if (translation) {
        showReport(!showingTranslation);
        return;
      }
      button.disabled = true;
      setText(button, "Đang dịch...");
      setText(status, "");
      try {
        const response = await fetch("/api/translate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            report,
            vlm_model: els.vlmModel.value,
          }),
        });
        const data = await response.json();
        if (!response.ok) {
          throw new Error(data.error || `HTTP ${response.status}`);
        }
        if (typeof data.translation !== "string" || !data.translation.trim()) {
          throw new Error("Bản dịch trống.");
        }
        translation = data.translation;
        if (button.isConnected) showReport(true);
      } catch (err) {
        if (button.isConnected) {
          setText(status, `Dịch thất bại: ${err.message || String(err)}`);
          setText(button, "Dịch sang tiếng Việt");
        }
      } finally {
        button.disabled = false;
      }
    });
  }

  // Event bindings
  els.dropzone.addEventListener("click", () => els.fileInput.click());
  els.dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") els.fileInput.click();
  });
  els.fileInput.addEventListener("change", (e) => setFile(e.target.files[0]));
  els.dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    els.dropzone.classList.add("dragover");
  });
  els.dropzone.addEventListener("dragleave", () =>
    els.dropzone.classList.remove("dragover"),
  );
  els.dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    els.dropzone.classList.remove("dragover");
    if (e.dataTransfer.files.length) setFile(e.dataTransfer.files[0]);
  });
  document.addEventListener("paste", (e) => {
    if (!e.clipboardData) return;
    const imageItem = Array.from(e.clipboardData.items).find(
      (item) => item.kind === "file" && item.type.startsWith("image/"),
    );
    if (!imageItem) return;

    const imageFile = imageItem.getAsFile();
    if (!imageFile) return;
    e.preventDefault();
    const mimeType = imageFile.type || imageItem.type;
    const extension =
      { "image/jpeg": "jpg", "image/png": "png", "image/webp": "webp" }[
        mimeType
      ] || "png";
    const name = imageFile.name || `pasted-image.${extension}`;
    setFile(new File([imageFile], name, { type: mimeType }));
  });
  els.clearBtn.addEventListener("click", clearFile);
  if (els.semanticModeGroup) {
    els.semanticModeGroup.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        els.semanticModeGroup
          .querySelectorAll(".seg-btn")
          .forEach((item) => item.classList.remove("active"));
        btn.classList.add("active");
        state.semanticMode = btn.dataset.mode;
        hideSemanticApiNotice();
        if (els.workerFields) {
          els.workerFields.classList.toggle(
            "hidden",
            state.semanticMode !== "auto",
          );
        }
        if (els.manualFields) {
          els.manualFields.classList.toggle(
            "hidden",
            state.semanticMode !== "manual",
          );
        }
      });
    });
  }

  document.querySelectorAll(".chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const preset = btn.dataset.preset;
      const targets =
        preset === "best"
          ? new Set(["rc", "rcca"])
          : preset === "no-f"
            ? new Set(["rcca", "scca", "s", "p"])
            : null;
      els.modelGrid.querySelectorAll('input[name="model"]').forEach((cb) => {
        if (cb.disabled) return;
        cb.checked = targets ? targets.has(cb.value) : true;
      });
    });
  });

  if (els.fillSampleReport) {
    els.fillSampleReport.addEventListener("click", () => {
      els.manualReport.value =
        "SCENE SUMMARY\nA single subject is photographed outdoors under natural daylight against a slightly blurred background.\n\nSUSPICIOUS OBSERVATIONS\n- No specific suspicious detail is supported at the visible level of detail.\n\nOBSERVATION LIMITATIONS\n- Background regions show shallow depth of field, limiting inspection of distant textures.";
    });
  }

  els.analyzeBtn.addEventListener("click", runPrediction);

  loadCapabilities().catch((err) =>
    showError("Không tải được trạng thái server: " + err.message),
  );
})();
