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
    geminiFields: document.getElementById("geminiFields"),
    manualFields: document.getElementById("manualFields"),
    envKeyBadge: document.getElementById("envKeyBadge"),
    geminiKey: document.getElementById("geminiKey"),
    vlmModel: document.getElementById("vlmModel"),
    manualReport: document.getElementById("manualReport"),
    fillSampleReport: document.getElementById("fillSampleReport"),
    thresholdMode: document.getElementById("thresholdMode"),
    useCacheMatch: document.getElementById("useCacheMatch"),
    allowZeroFFallback: document.getElementById("allowZeroFFallback"),
    enableDeltaS: document.getElementById("enableDeltaS"),
    enableDeltaP: document.getElementById("enableDeltaP"),
    semanticApiNotice: document.getElementById("semanticApiNotice"),
    semanticApiNoticeTitle: document.getElementById("semanticApiNoticeTitle"),
    semanticApiNoticeText: document.getElementById("semanticApiNoticeText"),
    analyzeBtn: document.getElementById("analyzeBtn"),
    analyzeSpinner: document.getElementById("analyzeSpinner"),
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
    elapsedBadge: document.getElementById("elapsedBadge"),
    compareTableBody: document.querySelector("#compareTable tbody"),
    rcCard: document.getElementById("rcCard"),
    rcDeltaPill: document.getElementById("rcDeltaPill"),
    rcSummaryRow: document.getElementById("rcSummaryRow"),
    rcGatesGrid: document.getElementById("rcGatesGrid"),
    evidenceTabs: document.getElementById("evidenceTabs"),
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

  function hideSemanticApiNotice() {
    if (!els.semanticApiNotice) return;
    els.semanticApiNotice.classList.add("hidden");
  }

  function showSemanticApiNotice(warning) {
    if (!els.semanticApiNotice) return;
    const message = warning
      .replace(/^Semantic \(S\) skipped:\s*/, "")
      .replace(/^Semantic API failed; manual report used instead:\s*/, "");
    const missingKey = /No Gemini\/Google AI Studio API key provided/i.test(
      message,
    );
    if (els.semanticApiNoticeTitle) {
      els.semanticApiNoticeTitle.textContent = missingKey
        ? "Chưa có API key cho Semantic"
        : "Semantic API không khả dụng";
    }
    if (els.semanticApiNoticeText) {
      els.semanticApiNoticeText.textContent = missingKey ? message : message;
    }
    els.semanticApiNotice.classList.remove("hidden");
  }

  function showCachedSemanticNotice() {
    if (!els.semanticApiNotice) return;
    if (els.semanticApiNoticeTitle) {
      els.semanticApiNoticeTitle.textContent = "Chưa có API key cho Semantic";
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
      `<span class="pill ${caps.branches.s_vlm.env_api_key_present ? "pill-ok" : "pill-info"}">VLM Key: ${caps.branches.s_vlm.env_api_key_present ? "Env Set" : "UI Input / Optional"}</span>`,
    ];
    if (els.statusPills) els.statusPills.innerHTML = pills.join("");
    els.envKeyBadge.textContent = caps.branches.s_vlm.env_api_key_present
      ? "(Đã có từ env)"
      : "";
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
      els.spaiNoticeText.textContent = `Hiện tại (${reasons.join("; ")}). Mô hình RC cần SPAI (F); bạn có thể bật fallback F = 0 hoặc dùng ảnh khớp cache benchmark, hoặc cài SPAI bằng lệnh:`;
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
      els.previewMeta.textContent = `${file.name} · ${sizeKB} KB (RAW DNG)`;
      return;
    }

    const reader = new FileReader();
    reader.onload = (e) => {
      els.previewImg.src = e.target.result;
      els.previewImg.onload = () => {
        els.previewMeta.textContent = `${file.name} · ${els.previewImg.naturalWidth}×${els.previewImg.naturalHeight} px · ${sizeKB} KB`;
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
  }

  async function runPrediction() {
    if (!state.file) return;
    hideSemanticApiNotice();
    const selectedModels = Array.from(
      els.modelGrid.querySelectorAll('input[name="model"]:checked'),
    ).map((el) => el.value);
    if (!selectedModels.length) {
      showError("Hãy chọn ít nhất một mô hình để chạy.");
      return;
    }

    els.errorBox.classList.add("hidden");
    els.analyzeBtn.disabled = true;
    els.analyzeSpinner.classList.remove("hidden");

    const form = new FormData();
    form.append("image", state.file, state.file.name);
    form.append("models", selectedModels.join(","));
    form.append("semantic_mode", state.semanticMode);
    form.append("manual_report", els.manualReport.value);
    form.append("gemini_api_key", els.geminiKey.value);
    form.append("vlm_model", els.vlmModel.value);
    form.append("threshold_mode", els.thresholdMode.value);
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
    try {
      const resp = await fetch("/api/predict", { method: "POST", body: form });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.error || `HTTP ${resp.status}`);
      }
      const elapsedSec = ((performance.now() - t0) / 1000).toFixed(2);
      renderResults(data, elapsedSec);
      const semanticApiWarning = (data.warnings || []).find(
        (warning) =>
          typeof warning === "string" &&
          (warning.startsWith("Semantic (S) skipped:") ||
            warning.startsWith(
              "Semantic API failed; manual report used instead:",
            )),
      );
      if (semanticApiWarning) showSemanticApiNotice(semanticApiWarning);
      else if (
        state.semanticMode === "auto" &&
        !els.geminiKey.value.trim() &&
        state.capabilities &&
        !state.capabilities.branches.s_vlm.env_api_key_present &&
        data.evidence?.semantic?.source?.startsWith("benchmark:")
      ) {
        showCachedSemanticNotice();
      }
    } catch (err) {
      showError(err.message || String(err));
    } finally {
      els.analyzeBtn.disabled = !state.file;
      els.analyzeSpinner.classList.add("hidden");
    }
  }

  function showError(msg) {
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
    els.elapsedBadge.textContent = `Thời gian suy luận: ${elapsedSec}s`;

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
      els.primaryModelLabel.textContent =
        modelMeta.get(primary.model_id)?.name || primary.model_id.toUpperCase();
      els.verdictBadge.textContent = isAi ? "AI-GENERATED" : "REAL / AUTHENTIC";
      let metaParts = [`SHA-256: ${data.image.sha256.slice(0, 12)}...`];
      if (data.image.benchmark_match) {
        const bm = data.image.benchmark_match;
        metaParts.push(
          `Benchmark Match (${bm.split}): ${bm.source} / ${bm.generator || "Real"}`,
        );
      }
      els.verdictMeta.textContent = metaParts.join(" · ");

      const scorePct = primary.score * 100;
      const thPct = primary.threshold * 100;
      els.gaugeValue.textContent = `${scorePct.toFixed(1)}%`;
      els.gaugeFill.style.width = `${Math.max(2, Math.min(100, scorePct))}%`;
      els.gaugeFill.style.background = isAi ? "var(--ai)" : "var(--real)";
      els.gaugeThreshold.style.left = `${thPct}%`;
      els.thresholdText.textContent = `Ngưỡng: ${thPct.toFixed(1)}%`;
    } else {
      els.primaryModelLabel.textContent = "NO MODEL SUCCEEDED";
      els.verdictBadge.textContent = "UNAVAILABLE";
      els.verdictMeta.textContent =
        "Kiểm tra lại thông báo lỗi hoặc thiếu điều kiện ở trên.";
      els.gaugeValue.textContent = "—";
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
    els.compareTableBody.innerHTML = rowsHtml;

    // RC interpretability
    const rc = data.predictions.rc;
    if (els.rcCard && els.rcDeltaPill && els.rcSummaryRow && els.rcGatesGrid) {
      if (rc && rc.status === "ok") {
        els.rcCard.classList.remove("hidden");
        const delta = rc.correction_delta * 100;
        els.rcDeltaPill.textContent = `Δ RC - SFP: ${delta >= 0 ? "+" : ""}${delta.toFixed(2)} pts`;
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
    if (
      els.tabProvenance &&
      els.tabForensic &&
      els.tabSemantic &&
      data.evidence
    ) {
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
    // Provenance
    const p = ev.provenance;
    const exif = p.exif || {};
    const xmp = p.xmp || {};
    const c2pa = p.c2pa || {};
    els.tabProvenance.innerHTML = `
      <div class="kv-grid">
        <div class="kv-item"><div class="k">Backend</div><div class="v">${escapeHtml(p.extraction_backend)}</div></div>
        <div class="kv-item"><div class="k">P Branch Score</div><div class="v">${p.p_score != null ? pct(p.p_score) : "—"}</div></div>
        <div class="kv-item"><div class="k">Camera Make / Model</div><div class="v">${escapeHtml([exif.make_raw, exif.model_raw].filter(Boolean).join(" ") || "None")}</div></div>
        <div class="kv-item"><div class="k">Software / Creator</div><div class="v">${escapeHtml(exif.software_raw || xmp.creator_tool_raw || "None")}</div></div>
        <div class="kv-item"><div class="k">C2PA Status</div><div class="v">${escapeHtml(c2pa.parser_status || String(!!c2pa.present))}</div></div>
        <div class="kv-item"><div class="k">ISO / F / Exposure</div><div class="v">${escapeHtml([exif.iso, exif.f_number, exif.exposure_time_s].filter((x) => x != null).join(" · ") || "None")}</div></div>
      </div>
      <pre class="code-block">${escapeHtml(p.text || "")}</pre>
    `;

    // Forensic
    const f = ev.forensic;
    if (f.available) {
      const srsCards = Object.entries(f.srs || {})
        .map(
          ([k, v]) =>
            `<div class="kv-item"><div class="k">${escapeHtml(k)}</div><div class="v">${Number(v).toFixed(4)}</div></div>`,
        )
        .join("");
      els.tabForensic.innerHTML = `
        <div class="kv-grid">
          <div class="kv-item"><div class="k">Source</div><div class="v">${escapeHtml(f.source)}</div></div>
          <div class="kv-item"><div class="k">SPAI Probability</div><div class="v">${pct(f.prob)}</div></div>
          <div class="kv-item"><div class="k">SPAI Logit</div><div class="v">${Number(f.logit).toFixed(4)}</div></div>
          ${srsCards}
        </div>
        <pre class="code-block">${escapeHtml(f.text || "")}</pre>
      `;
    } else {
      els.tabForensic.innerHTML = `<p class="muted-text">${escapeHtml(f.reason || "Forensic features unavailable.")}</p>`;
    }

    // Semantic
    const s = ev.semantic;
    if (s.available) {
      els.tabSemantic.innerHTML = `
        <div class="kv-grid">
          <div class="kv-item"><div class="k">Source</div><div class="v">${escapeHtml(s.source)}</div></div>
          <div class="kv-item"><div class="k">VLM Model</div><div class="v">${escapeHtml(s.model_id || "—")}</div></div>
          <div class="kv-item"><div class="k">S Branch Score</div><div class="v">${s.s_score != null ? pct(s.s_score) : "—"}</div></div>
        </div>
        <pre class="code-block">${escapeHtml(s.report)}</pre>
      `;
    } else {
      els.tabSemantic.innerHTML = `<p class="muted-text">Chưa có báo cáo ngữ nghĩa (chọn Auto VLM API với Google AI Studio key hoặc nhập báo cáo thủ công ở cột trái).</p>`;
    }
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
  els.geminiKey.addEventListener("input", hideSemanticApiNotice);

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

  if (els.semanticModeGroup) {
    els.semanticModeGroup.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        els.semanticModeGroup
          .querySelectorAll(".seg-btn")
          .forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.semanticMode = btn.dataset.mode;
        hideSemanticApiNotice();
        els.geminiFields.classList.toggle(
          "hidden",
          state.semanticMode !== "auto",
        );
        els.manualFields.classList.toggle(
          "hidden",
          state.semanticMode !== "manual",
        );
      });
    });
  }

  if (els.fillSampleReport) {
    els.fillSampleReport.addEventListener("click", () => {
      els.manualReport.value =
        "SCENE SUMMARY\nA single subject is photographed outdoors under natural daylight against a slightly blurred background.\n\nSUSPICIOUS OBSERVATIONS\n- No specific suspicious detail is supported at the visible level of detail.\n\nOBSERVATION LIMITATIONS\n- Background regions show shallow depth of field, limiting inspection of distant textures.";
    });
  }

  if (els.evidenceTabs) {
    els.evidenceTabs.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        els.evidenceTabs
          .querySelectorAll(".tab-btn")
          .forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const tab = btn.dataset.tab;
        els.tabProvenance.classList.toggle("hidden", tab !== "provenance");
        els.tabForensic.classList.toggle("hidden", tab !== "forensic");
        els.tabSemantic.classList.toggle("hidden", tab !== "semantic");
      });
    });
  }

  els.analyzeBtn.addEventListener("click", runPrediction);

  loadCapabilities().catch((err) =>
    showError("Không tải được trạng thái server: " + err.message),
  );
})();
