/**
 * app.js — LeafScan AI Benchmark Frontend
 * Runs all classifiers via POST /benchmark and renders a compact comparison grid.
 */

// ─── Constants ────────────────────────────────────────────────────
const VIT_MODELS  = new Set(["vit_b_16"]);

// ─── State ────────────────────────────────────────────────────────
let selectedFile  = null;
let selectedPhase = "phase2_pv";

// ─── DOM ──────────────────────────────────────────────────────────
const uploadZone   = document.getElementById("upload-zone");
const fileInput    = document.getElementById("file-input");
const previewImg   = document.getElementById("preview-img");
const analyzeBtn   = document.getElementById("analyze-btn");
const resultsPanel = document.getElementById("results-panel");


// ──────────────────────────────────────────────────────────────────
// 1.  Model availability
// ──────────────────────────────────────────────────────────────────
async function fetchModelAvailability() {
  try {
    const res  = await fetch("/models");
    const data = await res.json();

    // Grey-out unavailable segmentation cards
    document.querySelectorAll(".seg-inline-card").forEach(card => {
      const key = card.dataset.model;
      if (key === "none") return;
      const avail = data.segmenters?.[key]?.available;
      if (avail === false) {
        card.classList.add("unavailable");
        const tag = card.querySelector(".unavail-tag");
        if (tag) tag.style.display = "inline-block";
      } else {
        card.classList.remove("unavailable");
        const tag = card.querySelector(".unavail-tag");
        if (tag) tag.style.display = "none";
      }
    });
  } catch (e) {
    console.warn("Could not fetch model list:", e);
  }
}


// ──────────────────────────────────────────────────────────────────
// 2.  Upload / drag-drop
// ──────────────────────────────────────────────────────────────────
uploadZone.addEventListener("dragenter", e => { e.preventDefault(); uploadZone.classList.add("drag-over"); });
uploadZone.addEventListener("dragover",  e => { e.preventDefault(); uploadZone.classList.add("drag-over"); });
uploadZone.addEventListener("dragleave", () => uploadZone.classList.remove("drag-over"));

uploadZone.addEventListener("drop", e => {
  e.preventDefault();
  uploadZone.classList.remove("drag-over");
  const file = e.dataTransfer?.files?.[0];
  if (file && file.type.startsWith("image/")) setFile(file);
  else showToast("Please drop a valid image file (JPG, PNG, WEBP).");
});

uploadZone.addEventListener("click", e => {
  if (e.target.closest(".upload-btn") || e.target.closest(".change-img-btn")) return;
  if (!uploadZone.classList.contains("has-image")) fileInput.click();
});

document.getElementById("browse-btn").addEventListener("click", () => fileInput.click());
document.getElementById("change-btn").addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => { if (fileInput.files?.[0]) setFile(fileInput.files[0]); });

function setFile(file) {
  selectedFile = file;
  const reader = new FileReader();
  reader.onload = ev => {
    previewImg.src = ev.target.result;
    uploadZone.classList.add("has-image");
  };
  reader.readAsDataURL(file);
  analyzeBtn.disabled = false;
}


// ──────────────────────────────────────────────────────────────────
// 3.  Segmentation card selection
// ──────────────────────────────────────────────────────────────────
document.querySelectorAll(".seg-inline-card").forEach(card => {
  card.addEventListener("click", () => {
    if (card.classList.contains("unavailable")) return;
    document.querySelectorAll(".seg-inline-card").forEach(c => c.classList.remove("selected"));
    card.classList.add("selected");
    const radio = card.querySelector("input[type=radio]");
    if (radio) radio.checked = true;
  });
});

// Phase toggle
document.querySelectorAll(".phase-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".phase-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    selectedPhase = btn.dataset.phase;
  });
});


// ──────────────────────────────────────────────────────────────────
// 4.  Run benchmark
// ──────────────────────────────────────────────────────────────────
analyzeBtn.addEventListener("click", runBenchmark);

async function runBenchmark() {
  if (!selectedFile) { showToast("Please upload an image first."); return; }

  const segCard  = document.querySelector(".seg-inline-card.selected");
  const segModel = segCard?.dataset.model ?? "none";

  // Loading state
  analyzeBtn.disabled = true;
  analyzeBtn.classList.add("loading");
  hideResults();

  // Show skeleton loaders while waiting
  showSkeletons();

  const form = new FormData();
  form.append("image",     selectedFile);
  form.append("phase",     selectedPhase);
  form.append("seg_model", segModel);

  try {
    const res = await fetch("/benchmark", { method: "POST", body: form });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: "Server error" }));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    const data = await res.json();
    renderBenchmark(data);
  } catch (e) {
    showToast(`Benchmark failed: ${e.message}`);
    hideResults();
  } finally {
    analyzeBtn.disabled = false;
    analyzeBtn.classList.remove("loading");
  }
}

function showSkeletons() {
  const grid = document.getElementById("benchmark-grid");
  grid.innerHTML = Array(5).fill(0).map(() => `
    <div class="bench-card skeleton-card">
      <div class="sk sk-header"></div>
      <div class="sk sk-text"></div>
      <div class="sk sk-bar"></div>
      <div class="sk sk-thumb"></div>
    </div>
  `).join("");
  resultsPanel.classList.add("visible");
}

function hideResults() {
  resultsPanel.classList.remove("visible");
}


// ──────────────────────────────────────────────────────────────────
// 5.  Render benchmark results
// ──────────────────────────────────────────────────────────────────
function renderBenchmark(data) {
  const grid = document.getElementById("benchmark-grid");
  grid.innerHTML = "";

  const models = data.models || [];
  const count  = models.length;

  // Update meta line
  document.getElementById("results-meta").textContent =
    `${count} model${count !== 1 ? "s" : ""} compared · ${selectedPhase === "phase2_pv" ? "PlantVillage" : "PlantDoc"}`;

  // Find the best confidence to highlight winner
  const bestConf = Math.max(...models.filter(m => !m.error).map(m => m.top_confidence || 0));

  models.forEach(m => {
    const card = document.createElement("div");
    card.className = "bench-card";

    if (m.error) {
      card.innerHTML = `
        <div class="bench-card-header">
          <span class="bench-model-pill">${m.label}</span>
          <span class="bench-xai-badge error">Error</span>
        </div>
        <div class="bench-error-msg">
          <div class="bench-error-icon"><i data-lucide="circle-x"></i></div>
          <span>${m.error}</span>
        </div>`;
    } else {
      const rawClass   = m.top_class || "Unknown";
      const dispClass  = rawClass.replace(/___/g, " — ").replace(/_/g, " ");
      const conf       = m.top_confidence ?? 0;
      const confClass  = conf >= 80 ? "high" : conf >= 50 ? "mid" : "low";
      const isWinner   = conf === bestConf && count > 1;
      const xaiLabel   = m.xai_type === "attention" ? "Attention" : "Grad-CAM";
      const xaiBadge   = m.xai_type === "attention" ? "vit" : "cnn";

      if (isWinner) card.classList.add("bench-winner");

      card.innerHTML = `
        <div class="bench-card-header">
          <span class="bench-model-pill">${m.label}</span>
          <div class="bench-badges">
            ${isWinner ? `<span class="bench-winner-badge"><i data-lucide="crown" class="icon-xs"></i></span>` : ""}
            <span class="bench-xai-badge ${xaiBadge}">${xaiLabel}</span>
          </div>
        </div>

        <div class="bench-prediction">
          <div class="bench-pred-name" title="${dispClass}">${dispClass}</div>
        </div>

        <div class="bench-conf-row">
          <div class="bench-conf-bar-wrap">
            <div class="bench-conf-bar-fill ${confClass}"
                 style="width:0%"
                 data-width="${Math.min(conf, 100)}%"></div>
          </div>
          <span class="bench-conf-pill ${confClass}">${conf.toFixed(1)}%</span>
        </div>

        ${m.xai_b64
          ? `<div class="bench-thumb-wrap">
               <img class="bench-thumb"
                    src="data:image/png;base64,${m.xai_b64}"
                    alt="${xaiLabel} for ${m.label}" />
               <div class="bench-thumb-label">${xaiLabel}</div>
             </div>`
          : `<div class="bench-thumb-empty">
               <i data-lucide="eye-off"></i>
               <span>No visualization</span>
             </div>`
        }

        <details class="bench-top5">
          <summary>
            <i data-lucide="list" class="icon-xs"></i>
            Top-5 predictions
          </summary>
          <div class="bench-top5-list">
            ${(m.top5 || []).map((t, i) => `
              <div class="bench-t5-row ${i === 0 ? "top1" : ""}">
                <span class="bench-t5-rank">${i + 1}</span>
                <span class="bench-t5-label"
                      title="${t.label.replace(/___/g," — ").replace(/_/g," ")}">
                  ${t.label.replace(/___/g," — ").replace(/_/g," ")}
                </span>
                <span class="bench-t5-pct">${t.confidence.toFixed(1)}%</span>
              </div>`).join("")}
          </div>
        </details>`;
    }

    grid.appendChild(card);
  });

  // Animate confidence bars after paint
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      grid.querySelectorAll(".bench-conf-bar-fill").forEach(el => {
        el.style.width = el.dataset.width;
      });
    });
  });

  // Re-init Lucide icons inside grid
  lucide.createIcons({ nodes: [grid] });

  // Attach lightbox to every XAI thumbnail
  grid.querySelectorAll(".bench-thumb").forEach(img => {
    img.addEventListener("click", () => {
      const caption = img.closest(".bench-card")
        ?.querySelector(".bench-xai-badge")?.textContent?.trim() ?? "";
      const modelLabel = img.closest(".bench-card")
        ?.querySelector(".bench-model-pill")?.textContent?.trim() ?? "";
      openLightbox(img.src, `${modelLabel} — ${caption}`);
    });
  });

  // ── Segmentation section ─────────────────────────────────────
  const segSection = document.getElementById("seg-section");
  if (data.seg_error) {
    segSection.innerHTML = `
      <div class="glass-card" style="margin-top:20px">
        <div class="card-label">Segmentation</div>
        <div style="padding:20px;text-align:center;color:var(--warning)">
          <div class="icon-warning-wrap"><i data-lucide="triangle-alert"></i></div>
          <div>${data.seg_error}</div>
        </div>
      </div>`;
    lucide.createIcons({ nodes: [segSection] });
  } else if (data.mask_b64) {
    segSection.innerHTML = `
      <div class="glass-card" style="margin-top:20px">
        <div class="card-label">Segmentation — ${data.seg_model ?? ""}</div>
        ${data.num_instances != null ? `
          <div class="instance-badge">
            <i data-lucide="layers" class="icon-xs"></i>
            ${data.num_instances} instance${data.num_instances !== 1 ? "s" : ""} detected
          </div>` : ""}
        <div class="seg-tabs">
          <button class="seg-tab active" onclick="setSegTab(this,'seg-original')">Original</button>
          <button class="seg-tab"        onclick="setSegTab(this,'seg-mask')">Mask</button>
          <button class="seg-tab"        onclick="setSegTab(this,'seg-overlay')">Overlay</button>
        </div>
        <div id="seg-original" class="seg-view active">
          <div class="seg-img-wrap"><img src="${previewImg.src}" alt="Original" /></div>
        </div>
        <div id="seg-mask" class="seg-view">
          <div class="seg-img-wrap">
            <img src="data:image/png;base64,${data.mask_b64}" alt="Mask" />
          </div>
        </div>
        <div id="seg-overlay" class="seg-view">
          <div class="seg-img-wrap">
            <img src="data:image/png;base64,${data.overlay_b64}" alt="Overlay" />
          </div>
        </div>
      </div>`;
    lucide.createIcons({ nodes: [segSection] });
  } else {
    segSection.innerHTML = "";
  }

  // Scroll results into view
  resultsPanel.scrollIntoView({ behavior: "smooth", block: "start" });
}

// Segmentation tab switcher (global)
window.setSegTab = function(btn, viewId) {
  document.querySelectorAll(".seg-tab").forEach(t => t.classList.remove("active"));
  document.querySelectorAll(".seg-view").forEach(v => v.classList.remove("active"));
  btn.classList.add("active");
  document.getElementById(viewId)?.classList.add("active");
};


// ──────────────────────────────────────────────────────────────────
// 6.  Toast
// ──────────────────────────────────────────────────────────────────
let toastTimeout = null;
function showToast(msg) {
  let toast = document.getElementById("toast");
  if (!toast) {
    toast = document.createElement("div");
    toast.id = "toast";
    toast.className = "toast";
    document.body.appendChild(toast);
  }
  toast.classList.remove("hiding");
  toast.innerHTML = `<span class="toast-icon"><i data-lucide="triangle-alert"></i></span><span>${msg}</span>`;
  lucide.createIcons({ nodes: [toast] });
  toast.style.display = "flex";
  clearTimeout(toastTimeout);
  toastTimeout = setTimeout(() => {
    toast.classList.add("hiding");
    setTimeout(() => { toast.style.display = "none"; }, 300);
  }, 4500);
}


// ──────────────────────────────────────────────────────────────────
// Init
// ──────────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  fetchModelAvailability();
  analyzeBtn.disabled = true;
});


// ──────────────────────────────────────────────────────────────────
// 7.  Lightbox
// ──────────────────────────────────────────────────────────────────
let _lb = null;

function openLightbox(src, caption) {
  // Remove existing
  if (_lb) _lb.remove();

  _lb = document.createElement("div");
  _lb.className = "lightbox-overlay";
  _lb.innerHTML = `
    <div class="lightbox-inner">
      <button class="lightbox-close" id="lb-close" aria-label="Close">
        <i data-lucide="x"></i>
      </button>
      <img class="lightbox-img" src="${src}" alt="${caption}" />
      ${caption ? `<div class="lightbox-caption">${caption}</div>` : ""}
    </div>`;

  document.body.appendChild(_lb);
  lucide.createIcons({ nodes: [_lb] });

  // Close on backdrop click
  _lb.addEventListener("click", e => {
    if (e.target === _lb) closeLightbox();
  });

  // Close button
  _lb.querySelector("#lb-close").addEventListener("click", closeLightbox);
}

function closeLightbox() {
  if (!_lb) return;
  _lb.classList.add("closing");
  _lb.addEventListener("animationend", () => {
    _lb?.remove();
    _lb = null;
  }, { once: true });
}

// Escape key to close
document.addEventListener("keydown", e => {
  if (e.key === "Escape") closeLightbox();
});
