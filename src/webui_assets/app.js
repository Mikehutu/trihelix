"use strict";

(() => {
  const STORAGE_THREADS_KEY = "trihelix_studio_threads_v1";
  const STORAGE_THEME_KEY = "trihelix_studio_theme_v1";
  const STORAGE_ATMO_KEY = "trihelix_studio_atmo_v1";

  const DEFAULT_PORTS = {
    "serve": 9999,
    "serve-lfm3": 9999,
    "serve-inkling2": 9999,
    "serve-hymt": 9999,
    "serve-decision": 9999,
    "serve-cascade3": 9999,
    "serve-embed": 9999,
    "serve-music": 9999,
  };

  // Silicon routing profiles per engine for visual stepped split bars
  const ENGINE_ROUTING = {
    "serve": { cat: "chat", npu: 65, igpu: 20, cpu: 15, laneCls: "" },
    "serve-cascade3": { cat: "chat", npu: 30, igpu: 30, cpu: 40, laneCls: "lane-hybrid" },
    "serve-lfm3": { cat: "chat", npu: 60, igpu: 0, cpu: 40, laneCls: "" },
    "serve-inkling2": { cat: "chat", npu: 55, igpu: 15, cpu: 30, laneCls: "" },
    "serve-hymt": { cat: "translate", npu: 60, igpu: 10, cpu: 30, laneCls: "" },
    "serve-embed": { cat: "embed", npu: 0, igpu: 0, cpu: 100, laneCls: "lane-cpu-only" },
    "serve-decision": { cat: "decision", npu: 75, igpu: 0, cpu: 25, laneCls: "" },
    "serve-music": { cat: "music", npu: 45, igpu: 15, cpu: 40, laneCls: "lane-hybrid" },
  };

  const state = {
    system: null,
    catalog: [],
    models: [],
    jobs: [],
    logs: [],
    serverHealth: null,
    threads: [],
    activeThreadId: null,
    chatHistory: [],
    chatAbort: null,
    activeView: "playground",
    catalogCategory: "all",
    logLevelFilter: "all",
    interopTab: "hermes",
    liveModelMeta: null,
    liveModelKey: "",
    musicVocalLang: "auto",
    pollTimer: null,
  };

  const $ = (id) => document.getElementById(id);

  function el(tag, attrs = {}, children = []) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v === undefined || v === null) continue;
      if (k === "className") node.className = v;
      else if (k === "textContent") node.textContent = v;
      else if (k === "hidden") node.hidden = Boolean(v);
      else if (k === "disabled") node.disabled = Boolean(v);
      else if (k.startsWith("on") && typeof v === "function") {
        node.addEventListener(k.slice(2).toLowerCase(), v);
      } else {
        node.setAttribute(k, String(v));
      }
    }
    for (const ch of children) {
      if (ch === null || ch === undefined) continue;
      node.appendChild(typeof ch === "string" ? document.createTextNode(ch) : ch);
    }
    return node;
  }

  function formatBytes(n) {
    if (typeof n !== "number" || !Number.isFinite(n) || n < 0) return "—";
    if (n < 1024) return `${n} B`;
    const units = ["KiB", "MiB", "GiB", "TiB"];
    let val = n;
    let idx = -1;
    while (val >= 1024 && idx < units.length - 1) {
      val /= 1024;
      idx += 1;
    }
    return `${val.toFixed(val >= 100 ? 0 : val >= 10 ? 1 : 2)} ${units[idx]}`;
  }

  function humanizeError(rawMsg) {
    const raw = String(rawMsg || "Unknown error");
    const RULES = [
      ["PortInUse", "That port is already in use by another app. Leave Port at its default for automatic selection, or enter a different port."],
      ["ServerAlreadyRunning", "A model server is already running. Stop it first before starting another."],
      ["UnknownCatalogModel", "That model ID is not in the built-in catalog. Pick a model from the Model Hub."],
      ["NpuRequired", "This model needs the AMD XDNA 2 NPU and a valid kernels folder. Check Hardware & Logs or pick a CPU-compatible model."],
      ["MissingDitPath", "ACE Music DiT file is missing. Use the ACE Music Studio preset or fill in the DiT .xdna path."],
      ["MissingVaePath", "ACE Music Audio VAE file is missing. Use the ACE Music Studio preset or fill in the VAE .xdna path."],
      ["MissingAuxPath", "Helper model file (Engram / DSpark) is missing. Use a preset or set Helper Model to 'none'."],
      ["PathOutsideModelsDir", "That file path is outside your TriHelix models folder. Move the file into your models folder first."],
      ["FileNotFound", "The selected model file could not be found on disk. Click Refresh in My Models."],
      ["generation_in_progress", "A music track is already generating. Wait for it to finish before starting another."],
      ["music_not_running", "ACE Music Studio is not running yet. Launch ACE Music Studio from the Launcher first."],
      ["server_not_running", "No model is running right now. Launch a model first."],
      ["PathTraversal", "Invalid path: '..' segments are not allowed."],
      ["InvalidRepoId", "Invalid Hugging Face repo ID. Use owner/repo format (for example: hutubros-lab/EmbeddingGemma-2-XDNA2)."],
      ["UnsupportedUrlScheme", "Invalid download URL. Use an http:// or https:// link."],
      ["InvalidUrl", "Invalid download URL. Enter a complete http:// or https:// link."],
      ["MissingModelPath", "Pick a model preset or enter a valid .xdna model path."],
      ["UnknownServeCommand", "Unsupported engine selected."],
    ];
    for (const [code, friendly] of RULES) {
      if (raw.includes(code)) return { friendly, raw };
    }
    return { friendly: raw, raw: "" };
  }

  function showError(msg) {
    const banner = $("banner-error");
    const txt = $("banner-error-text");
    const details = $("banner-error-details");
    const rawPre = $("banner-error-raw");
    if (!banner || !txt) return;
    const { friendly, raw } = humanizeError(msg);
    txt.textContent = friendly;
    if (details && rawPre) {
      if (raw && raw !== friendly) {
        rawPre.textContent = raw;
        details.open = false;
        details.hidden = false;
      } else {
        rawPre.textContent = "";
        details.open = false;
        details.hidden = true;
      }
    }
    banner.hidden = false;
  }

  function clearError() {
    const banner = $("banner-error");
    if (banner) banner.hidden = true;
    if ($("banner-error-details")) {
      $("banner-error-details").open = false;
      $("banner-error-details").hidden = true;
    }
  }

  function showToast(msg) {
    const region = $("toast-region");
    if (!region) return;
    const toast = el("div", { className: "toast", textContent: msg });
    region.appendChild(toast);
    setTimeout(() => toast.remove(), 3400);
  }

  async function apiJson(url, options = {}) {
    const opts = {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    };
    const resp = await fetch(url, opts);
    const text = await resp.text();
    let data = null;
    try {
      data = text ? JSON.parse(text) : {};
    } catch {
      data = { error: text || `HTTP ${resp.status}` };
    }
    if (!resp.ok) {
      const msg = (data && (data.error?.message || data.error || data.message)) || `HTTP ${resp.status}`;
      throw new Error(String(msg));
    }
    return data;
  }

  // =========================================================================
  // 4 Curated Physical Themes (Obsidian / Hermes Teal / Carbon / Daylight)
  // =========================================================================
  function applyTheme(theme) {
    const allowed = ["obsidian", "hermes", "nordic", "ember", "carbon", "daylight"];
    const valid = allowed.includes(theme) ? theme : "obsidian";
    document.documentElement.setAttribute("data-theme", valid);
    try { localStorage.setItem(STORAGE_THEME_KEY, valid); } catch {}
    document.querySelectorAll("[data-theme-pick]").forEach((btn) => {
      btn.setAttribute("aria-pressed", btn.dataset.themePick === valid ? "true" : "false");
    });
    const labels = {
      obsidian: "Obsidian",
      hermes: "Hermes Teal",
      nordic: "Nordic Frost",
      ember: "Forge Ember",
      carbon: "Carbon",
      daylight: "Daylight",
    };
    if ($("active-theme-label")) $("active-theme-label").textContent = labels[valid];
  }

  function applyAtmosphere(mode, customLabel) {
    const allowed = ["clean", "sunny", "cloudy", "rain", "snow"];
    const valid = allowed.includes(mode) ? mode : "clean";
    document.documentElement.setAttribute("data-atmo", valid);
    try { localStorage.setItem(STORAGE_ATMO_KEY, valid); } catch {}
    document.querySelectorAll("[data-atmo-pick]").forEach((btn) => {
      btn.setAttribute("aria-pressed", btn.dataset.atmoPick === valid ? "true" : "false");
    });
    const labels = { clean: "Clean · 0% GPU", sunny: "Clear Sun", cloudy: "Cloud Mist", rain: "Soft Rain", snow: "Snowfall" };
    if ($("weather-status-label")) $("weather-status-label").textContent = customLabel || labels[valid];
    if (window.__exuviaSetActive) window.__exuviaSetActive(valid !== "clean");
  }

  function requestLiveWeather() {
    const btn = $("btn-live-weather");
    if (!navigator.geolocation) {
      showError("Browser geolocation is not available. Choose an atmosphere mode manually.");
      return;
    }
    if (btn) {
      btn.textContent = "…";
      btn.disabled = true;
    }
    navigator.geolocation.getCurrentPosition(
      async (pos) => {
        try {
          const data = await apiJson("/api/weather", {
            method: "POST",
            body: JSON.stringify({ lat: pos.coords.latitude, lon: pos.coords.longitude }),
          });
          const mode = data.weather || "clean";
          const tempStr = typeof data.temp_c === "number" ? `${Math.round(data.temp_c)}°C` : "";
          const nice = { sunny: "Sunny", cloudy: "Cloudy", rain: "Rain", snow: "Snow", clean: "Clean" }[mode] || "Live";
          applyAtmosphere(mode, tempStr ? `${nice} · ${tempStr}` : nice);
          if (btn) { btn.setAttribute("aria-pressed", "true"); btn.textContent = "Live"; btn.disabled = false; }
          showToast(`Atmosphere synced to local weather (${nice}${tempStr ? ` ${tempStr}` : ""})`);
        } catch (err) {
          if (btn) { btn.setAttribute("aria-pressed", "false"); btn.textContent = "Live"; btn.disabled = false; }
          showError(`Live weather unavailable: ${err.message}`);
        }
      },
      () => {
        if (btn) { btn.setAttribute("aria-pressed", "false"); btn.textContent = "Live"; btn.disabled = false; }
        showToast("Location permission declined — staying in manual atmosphere mode.");
      },
      { enableHighAccuracy: false, timeout: 8000, maximumAge: 600000 }
    );
  }

  function initTheme() {
    let saved = "obsidian";
    let savedAtmo = "clean";
    try { saved = localStorage.getItem(STORAGE_THEME_KEY) || "obsidian"; } catch {}
    try { savedAtmo = localStorage.getItem(STORAGE_ATMO_KEY) || "clean"; } catch {}
    if (savedAtmo === "prism") savedAtmo = "clean";
    applyTheme(saved);
    applyAtmosphere(savedAtmo);
    document.querySelectorAll("[data-theme-pick]").forEach((btn) => {
      btn.addEventListener("click", () => applyTheme(btn.dataset.themePick));
    });
    document.querySelectorAll("[data-atmo-pick]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if ($("btn-live-weather")) $("btn-live-weather").setAttribute("aria-pressed", "false");
        applyAtmosphere(btn.dataset.atmoPick);
      });
    });
    $("btn-live-weather")?.addEventListener("click", () => {
      const btn = $("btn-live-weather");
      if (btn && btn.getAttribute("aria-pressed") === "true") {
        btn.setAttribute("aria-pressed", "false");
        applyAtmosphere("clean");
        showToast("Live weather sync off");
      } else {
        requestLiveWeather();
      }
    });
  }

  // =========================================================================
  // Safe Zero-Dependency Markdown + <think> Reasoning Renderer
  // =========================================================================
  const RE_MD_INLINE = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*)/g;
  const RE_MD_HEADING = /^(#{1,4})\s+([\s\S]*)$/;
  const RE_MD_UL = /^\s*[-*]\s+/;
  const RE_MD_OL = /^\s*\d+\.\s+/;
  const RE_THINK_OPEN = /<think>/i;
  const RE_THINK_CLOSE = /<\/think>/gi;
  const RE_THINK_CLOSE_ONCE = /<\/think>/i;

  function appendInlineMarkdown(parent, text) {
    if (!text) return;
    if (text.indexOf("`") === -1 && text.indexOf("*") === -1) {
      parent.appendChild(document.createTextNode(text));
      return;
    }
    RE_MD_INLINE.lastIndex = 0;
    let last = 0;
    let m;
    while ((m = RE_MD_INLINE.exec(text)) !== null) {
      if (m.index > last) parent.appendChild(document.createTextNode(text.slice(last, m.index)));
      const tok = m[0];
      if (tok.startsWith("`")) parent.appendChild(el("code", { textContent: tok.slice(1, -1) }));
      else if (tok.startsWith("**")) parent.appendChild(el("strong", { textContent: tok.slice(2, -2) }));
      else if (tok.startsWith("*")) parent.appendChild(el("em", { textContent: tok.slice(1, -1) }));
      last = m.index + tok.length;
    }
    if (last < text.length) parent.appendChild(document.createTextNode(text.slice(last)));
  }

  function buildCodeBlockNode(lang, codeStr) {
    const codeEl = el("code", { textContent: codeStr });
    const copyBtn = el("button", {
      type: "button",
      className: "md-copy-btn",
      textContent: "Copy",
      onclick: async () => {
        try {
          await navigator.clipboard.writeText(codeEl.textContent || "");
          copyBtn.textContent = "Copied";
          setTimeout(() => { copyBtn.textContent = "Copy"; }, 1400);
        } catch {}
      },
    });
    const langEl = el("span", { textContent: lang });
    const wrap = el("div", { className: "md-code-wrap" }, [
      el("div", { className: "md-code-head" }, [langEl, copyBtn]),
      el("pre", { className: "md-code-pre" }, [codeEl]),
    ]);
    return { wrap, langEl, codeEl };
  }

  function appendMarkdownBlocks(target, text) {
    if (!text) return;
    const lines = text.split("\n");
    let i = 0;
    while (i < lines.length) {
      const prevI = i;
      const line = lines[i];
      const trimmed = line.trim();
      if (trimmed.startsWith("```")) {
        const lang = trimmed.slice(3).trim() || "text";
        const codeLines = [];
        i += 1;
        while (i < lines.length && !lines[i].trim().startsWith("```")) {
          codeLines.push(lines[i]);
          i += 1;
        }
        if (i < lines.length) i += 1;
        target.appendChild(buildCodeBlockNode(lang, codeLines.join("\n")).wrap);
        continue;
      }
      const hMatch = RE_MD_HEADING.exec(line);
      if (hMatch) {
        const h = el(`h${hMatch[1].length}`);
        appendInlineMarkdown(h, hMatch[2]);
        target.appendChild(h);
        i += 1;
        continue;
      }
      if (RE_MD_UL.test(line)) {
        const ul = el("ul");
        while (i < lines.length && RE_MD_UL.test(lines[i])) {
          const li = el("li");
          appendInlineMarkdown(li, lines[i].replace(RE_MD_UL, ""));
          ul.appendChild(li);
          i += 1;
        }
        target.appendChild(ul);
        continue;
      }
      if (RE_MD_OL.test(line)) {
        const ol = el("ol");
        while (i < lines.length && RE_MD_OL.test(lines[i])) {
          const li = el("li");
          appendInlineMarkdown(li, lines[i].replace(RE_MD_OL, ""));
          ol.appendChild(li);
          i += 1;
        }
        target.appendChild(ol);
        continue;
      }
      if (trimmed.startsWith(">")) {
        const bq = el("blockquote");
        const qLines = [];
        while (i < lines.length && lines[i].trim().startsWith(">")) {
          qLines.push(lines[i].replace(/^\s*>\s?/, ""));
          i += 1;
        }
        appendInlineMarkdown(bq, qLines.join("\n"));
        target.appendChild(bq);
        continue;
      }
      if (!trimmed) { i += 1; continue; }
      const pLines = [];
      while (
        i < lines.length &&
        lines[i].trim() &&
        !lines[i].trim().startsWith("```") &&
        !RE_MD_HEADING.test(lines[i]) &&
        !RE_MD_UL.test(lines[i]) &&
        !RE_MD_OL.test(lines[i]) &&
        !lines[i].trim().startsWith(">")
      ) {
        pLines.push(lines[i]);
        i += 1;
      }
      // Guarantee strict monotonic progress on any malformed or edge-case line
      if (i === prevI) {
        pLines.push(lines[i]);
        i += 1;
      }
      const p = el("p");
      appendInlineMarkdown(p, pLines.join("\n"));
      target.appendChild(p);
    }
  }

  function renderMarkdownInto(container, rawText) {
    container.replaceChildren();
    container.classList.add("md-body");
    const raw = String(rawText || "");
    const normalized = raw.indexOf("\r") === -1 ? raw : raw.replace(/\r\n/g, "\n");
    appendMarkdownBlocks(container, normalized);
  }

  function findSafeMarkdownBoundary(norm, startPos) {
    let inFence = false;
    let lastSafe = startPos;
    let prevKind = "";
    let pos = startPos;
    while (pos < norm.length) {
      const nl = norm.indexOf("\n", pos);
      if (nl === -1) break;
      const line = norm.slice(pos, nl);
      const trimmed = line.trim();
      if (inFence) {
        if (trimmed.startsWith("```")) {
          inFence = false;
          lastSafe = nl + 1;
          prevKind = "";
        }
      } else if (trimmed.startsWith("```")) {
        if (pos > lastSafe) lastSafe = pos;
        inFence = true;
        prevKind = "";
      } else if (!trimmed) {
        lastSafe = nl + 1;
        prevKind = "";
      } else if (RE_MD_HEADING.test(line)) {
        lastSafe = nl + 1;
        prevKind = "";
      } else {
        const kind = RE_MD_UL.test(line)
          ? "ul"
          : (RE_MD_OL.test(line) ? "ol" : (trimmed.startsWith(">") ? "bq" : "p"));
        if (prevKind && kind !== prevKind) {
          lastSafe = pos;
        }
        prevKind = kind;
      }
      pos = nl + 1;
    }
    return lastSafe;
  }

  function createMarkdownStreamRenderer(container) {
    let initialized = false;
    let fullTrackingValid = true;
    let committedLen = 0;
    let committedPrefix = "";
    let lastFullNorm = null;
    let tailBuffer = "";
    let tailNodes = [];
    let activeCodeBlock = null;

    function clearTail() {
      for (let k = tailNodes.length - 1; k >= 0; k -= 1) {
        const node = tailNodes[k];
        if (node.parentNode === container) container.removeChild(node);
        else if (typeof node.remove === "function") node.remove();
      }
      tailNodes = [];
      activeCodeBlock = null;
    }

    function reset() {
      container.replaceChildren();
      container.classList.add("md-body");
      initialized = true;
      fullTrackingValid = true;
      committedLen = 0;
      committedPrefix = "";
      lastFullNorm = null;
      tailBuffer = "";
      tailNodes = [];
      activeCodeBlock = null;
    }

    function renderTailState() {
      const lastSafe = findSafeMarkdownBoundary(tailBuffer, 0);
      if (lastSafe > 0) {
        clearTail();
        const committedChunk = tailBuffer.slice(0, lastSafe);
        if (typeof document.createDocumentFragment === "function") {
          const frag = document.createDocumentFragment();
          appendMarkdownBlocks(frag, committedChunk);
          container.appendChild(frag);
        } else {
          appendMarkdownBlocks(container, committedChunk);
        }
        tailBuffer = tailBuffer.slice(lastSafe);
      }

      if (!tailBuffer) {
        clearTail();
        return;
      }

      // Fast path for an active open fenced code block: mutate <code> text in place
      // without recreating the code wrapper or flickering its Copy button.
      const firstNl = tailBuffer.indexOf("\n");
      const firstLine = (firstNl === -1 ? tailBuffer : tailBuffer.slice(0, firstNl)).trim();
      if (firstLine.startsWith("```")) {
        const body = firstNl === -1 ? "" : tailBuffer.slice(firstNl + 1);
        const lastNl = body.lastIndexOf("\n");
        const lastLine = (lastNl === -1 ? body : body.slice(lastNl + 1)).trim();
        if (firstNl === -1 || !lastLine.startsWith("```")) {
          const lang = firstLine.slice(3).trim() || "text";
          if (activeCodeBlock) {
            if (activeCodeBlock.langEl.textContent !== lang) activeCodeBlock.langEl.textContent = lang;
            if (activeCodeBlock.codeEl.textContent !== body) activeCodeBlock.codeEl.textContent = body;
            return;
          }
          clearTail();
          activeCodeBlock = buildCodeBlockNode(lang, body);
          container.appendChild(activeCodeBlock.wrap);
          tailNodes = [activeCodeBlock.wrap];
          return;
        }
      }

      clearTail();
      const tailFrag = typeof document.createDocumentFragment === "function"
        ? document.createDocumentFragment()
        : null;
      const sink = {
        appendChild(node) {
          tailNodes.push(node);
          (tailFrag || container).appendChild(node);
          return node;
        },
      };
      appendMarkdownBlocks(sink, tailBuffer);
      if (tailFrag && tailNodes.length > 0) container.appendChild(tailFrag);
    }

    function append(delta) {
      const str = String(delta || "");
      if (!initialized) reset();
      if (!str) return;
      const chunk = str.indexOf("\r") === -1 ? str : str.replace(/\r\n/g, "\n");
      if (tailBuffer.endsWith("\r") && chunk.startsWith("\n")) {
        tailBuffer = tailBuffer.slice(0, -1) + chunk;
      } else {
        tailBuffer += chunk;
      }
      fullTrackingValid = false;
      renderTailState();
    }

    function update(rawText) {
      const raw = String(rawText || "");
      const norm = raw.indexOf("\r") === -1 ? raw : raw.replace(/\r\n/g, "\n");
      if (initialized && fullTrackingValid && norm === lastFullNorm) return;
      if (
        !initialized ||
        !fullTrackingValid ||
        (committedLen > 0 && (norm.length < committedLen || !norm.startsWith(committedPrefix)))
      ) {
        reset();
      }
      lastFullNorm = norm;
      tailBuffer = norm.slice(committedLen);
      const prevTailLen = tailBuffer.length;
      renderTailState();
      const newlyCommitted = prevTailLen - tailBuffer.length;
      if (newlyCommitted > 0) {
        committedLen += newlyCommitted;
        committedPrefix = norm.slice(0, committedLen);
      }
    }

    return { append, update, reset };
  }

  function createThinkStreamSplitter() {
    let mode = "plain"; // "plain" | "in_think" | "after_think"
    let fullContent = "";
    let explicitReasoning = "";
    let thinkReasoning = null;
    let thinkRaw = "";
    let tailOverlap = "";
    let answerStarted = false;
    let pendingWs = "";

    function computeFullReasoning() {
      if (mode === "plain" || thinkReasoning === null) return explicitReasoning;
      return explicitReasoning ? `${explicitReasoning}\n${thinkReasoning}` : thinkReasoning;
    }

    function applyAfterThinkRaw(rawAnswer) {
      const leadTrimmed = rawAnswer.replace(/^\s+/, "");
      if (!leadTrimmed) {
        answerStarted = false;
        pendingWs = "";
        return "";
      }
      const trimmed = leadTrimmed.trimEnd();
      answerStarted = true;
      pendingWs = leadTrimmed.slice(trimmed.length);
      return trimmed;
    }

    return {
      push(contentDelta = "", reasoningDelta = "") {
        const cDelta = String(contentDelta || "");
        const rDelta = String(reasoningDelta || "");
        let reasoningChanged = false;
        if (rDelta) {
          explicitReasoning += rDelta;
          reasoningChanged = true;
        }
        if (!cDelta) {
          return {
            answerReset: false,
            answerDelta: "",
            hasAnswer: answerStarted || (mode === "plain" && fullContent.length > 0),
            reasoningChanged,
            reasoning: computeFullReasoning(),
          };
        }

        fullContent += cDelta;

        if (mode === "after_think") {
          let answerDelta = "";
          if (!answerStarted) {
            answerDelta = applyAfterThinkRaw(cDelta);
          } else {
            const combined = pendingWs + cDelta;
            const trimmed = combined.trimEnd();
            if (trimmed.length > 0) {
              answerDelta = trimmed;
              pendingWs = combined.slice(trimmed.length);
            } else {
              pendingWs = combined;
            }
          }
          return {
            answerReset: false,
            answerDelta,
            hasAnswer: answerStarted,
            reasoningChanged,
            reasoning: computeFullReasoning(),
          };
        }

        const win = tailOverlap + cDelta;
        if (mode === "plain") {
          const mayHaveTag = win.indexOf("<") !== -1;
          if (!mayHaveTag || (!RE_THINK_OPEN.test(win) && !RE_THINK_CLOSE_ONCE.test(win))) {
            tailOverlap = win.slice(-8);
            return {
              answerReset: false,
              answerDelta: cDelta,
              hasAnswer: fullContent.length > 0,
              reasoningChanged,
              reasoning: computeFullReasoning(),
            };
          }
          const openMatch = RE_THINK_OPEN.exec(fullContent);
          if (openMatch) {
            const afterOpen = openMatch.index + openMatch[0].length;
            RE_THINK_CLOSE.lastIndex = afterOpen;
            const closeMatch = RE_THINK_CLOSE.exec(fullContent);
            if (closeMatch) {
              mode = "after_think";
              thinkReasoning = fullContent.slice(afterOpen, closeMatch.index).trim();
              const rawAns = fullContent.slice(0, openMatch.index) + fullContent.slice(closeMatch.index + closeMatch[0].length);
              const initialAns = applyAfterThinkRaw(rawAns);
              return {
                answerReset: true,
                answerDelta: initialAns,
                hasAnswer: answerStarted,
                reasoningChanged: true,
                reasoning: computeFullReasoning(),
              };
            }
            mode = "in_think";
            tailOverlap = fullContent.slice(-8);
            thinkRaw = fullContent.slice(afterOpen);
            thinkReasoning = thinkRaw.trim();
            const preAns = fullContent.slice(0, openMatch.index).trim();
            answerStarted = preAns.length > 0;
            return {
              answerReset: true,
              answerDelta: preAns,
              hasAnswer: answerStarted,
              reasoningChanged: true,
              reasoning: computeFullReasoning(),
            };
          }
          const closeMatch = RE_THINK_CLOSE_ONCE.exec(fullContent);
          mode = "after_think";
          const pre = fullContent.slice(0, closeMatch.index).trim();
          thinkReasoning = pre || null;
          const initialAns = applyAfterThinkRaw(fullContent.slice(closeMatch.index + closeMatch[0].length));
          return {
            answerReset: true,
            answerDelta: initialAns,
            hasAnswer: answerStarted,
            reasoningChanged: true,
            reasoning: computeFullReasoning(),
          };
        }

        // mode === "in_think"
        if (win.indexOf("<") !== -1 && RE_THINK_CLOSE_ONCE.test(win)) {
          const openMatch = RE_THINK_OPEN.exec(fullContent);
          const afterOpen = openMatch.index + openMatch[0].length;
          RE_THINK_CLOSE.lastIndex = afterOpen;
          const closeMatch = RE_THINK_CLOSE.exec(fullContent);
          mode = "after_think";
          thinkRaw = "";
          thinkReasoning = fullContent.slice(afterOpen, closeMatch.index).trim();
          const rawAns = fullContent.slice(0, openMatch.index) + fullContent.slice(closeMatch.index + closeMatch[0].length);
          const initialAns = applyAfterThinkRaw(rawAns);
          return {
            answerReset: true,
            answerDelta: initialAns,
            hasAnswer: answerStarted,
            reasoningChanged: true,
            reasoning: computeFullReasoning(),
          };
        }

        tailOverlap = win.slice(-8);
        thinkRaw += cDelta;
        thinkReasoning = thinkRaw.trim();
        return {
          answerReset: false,
          answerDelta: "",
          hasAnswer: answerStarted,
          reasoningChanged: true,
          reasoning: computeFullReasoning(),
        };
      },
    };
  }

  function createStreamFrameScheduler(flushFn) {
    let rafId = 0;
    let dirty = false;
    const scheduleRaf = typeof requestAnimationFrame === "function"
      ? requestAnimationFrame
      : (cb) => setTimeout(() => cb(performance.now()), 16);
    const cancelRaf = typeof cancelAnimationFrame === "function"
      ? cancelAnimationFrame
      : clearTimeout;

    function runFrame() {
      rafId = 0;
      if (!dirty) return;
      dirty = false;
      flushFn();
    }

    return {
      schedule() {
        dirty = true;
        if (!rafId) rafId = scheduleRaf(runFrame);
      },
      flush() {
        if (rafId) {
          cancelRaf(rafId);
          rafId = 0;
        }
        if (dirty) {
          dirty = false;
          flushFn();
        }
      },
      cancel() {
        if (rafId) {
          cancelRaf(rafId);
          rafId = 0;
        }
        dirty = false;
      },
    };
  }

  function isNearBottom(box, thresholdPx = 64) {
    if (!box) return true;
    if (typeof box.clientHeight !== "number" || box.clientHeight <= 0) return true;
    return (box.scrollHeight - box.scrollTop - box.clientHeight) <= thresholdPx;
  }

  function splitThinkTags(text, explicitReasoning = "") {
    let reasoning = explicitReasoning || "";
    let answer = String(text || "");
    if (answer.indexOf("<") === -1) {
      return { reasoning, answer };
    }
    const openMatch = RE_THINK_OPEN.exec(answer);
    if (openMatch) {
      const afterOpen = openMatch.index + openMatch[0].length;
      RE_THINK_CLOSE.lastIndex = afterOpen;
      const closeMatch = RE_THINK_CLOSE.exec(answer);
      const thinkContent = (closeMatch
        ? answer.slice(afterOpen, closeMatch.index)
        : answer.slice(afterOpen)).trim();
      reasoning = reasoning ? `${reasoning}\n${thinkContent}` : thinkContent;
      answer = (closeMatch
        ? answer.slice(0, openMatch.index) + answer.slice(closeMatch.index + closeMatch[0].length)
        : answer.slice(0, openMatch.index)).trim();
    } else {
      // Handle models like Cascade-3 whose prompt opens <think> implicitly and only emits </think>
      const closeMatch = RE_THINK_CLOSE_ONCE.exec(answer);
      if (closeMatch) {
        const pre = answer.slice(0, closeMatch.index).trim();
        if (pre) reasoning = reasoning ? `${reasoning}\n${pre}` : pre;
        answer = answer.slice(closeMatch.index + closeMatch[0].length).trim();
      }
    }
    return { reasoning, answer };
  }

  // =========================================================================
  // Persistent Multi-Thread Conversations (localStorage)
  // =========================================================================
  function loadThreads() {
    try {
      const raw = localStorage.getItem(STORAGE_THREADS_KEY);
      const parsed = raw ? JSON.parse(raw) : [];
      state.threads = Array.isArray(parsed) ? parsed : [];
    } catch {
      state.threads = [];
    }
    if (state.threads.length > 0) selectThread(state.threads[0].id, false);
    renderThreadList();
  }

  function saveThreads() {
    try { localStorage.setItem(STORAGE_THREADS_KEY, JSON.stringify(state.threads.slice(0, 40))); } catch {}
    renderThreadList();
  }

  function createNewThread(switchToChat = true) {
    state.activeThreadId = null;
    state.chatHistory = [];
    renderChatTranscript();
    renderThreadList();
    if (switchToChat) {
      switchView("playground");
      $("chat-input")?.focus();
    }
  }

  function ensureActiveThread(firstPrompt) {
    if (state.activeThreadId) {
      const existing = state.threads.find((t) => t.id === state.activeThreadId);
      if (existing) return existing;
    }
    const id = `th-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    const title = firstPrompt.replace(/\s+/g, " ").trim().slice(0, 44) || "New conversation";
    const thread = { id, title, updatedAt: Date.now(), messages: [] };
    state.threads.unshift(thread);
    state.activeThreadId = id;
    saveThreads();
    return thread;
  }

  function selectThread(id, switchToChat = true) {
    const t = state.threads.find((x) => x.id === id);
    if (!t) return;
    state.activeThreadId = t.id;
    state.chatHistory = Array.isArray(t.messages) ? t.messages.map((m) => ({ ...m })) : [];
    renderChatTranscript();
    renderThreadList();
    if (switchToChat) switchView("playground");
  }

  function deleteThread(id) {
    state.threads = state.threads.filter((t) => t.id !== id);
    if (state.activeThreadId === id) {
      state.activeThreadId = null;
      state.chatHistory = [];
      renderChatTranscript();
    }
    saveThreads();
  }

  function renderThreadList() {
    const list = $("chat-history-list");
    const cnt = $("history-count");
    if (cnt) cnt.textContent = String(state.threads.length);
    if (!list) return;
    const q = ($("chat-search")?.value || "").trim().toLowerCase();
    const filtered = q
      ? state.threads.filter((t) => (t.title || "").toLowerCase().includes(q))
      : state.threads;

    list.replaceChildren();
    if (filtered.length === 0) {
      list.appendChild(el("div", {
        className: "history-empty",
        textContent: q ? "No matching chats." : "No conversations yet.",
      }));
      return;
    }
    for (const t of filtered) {
      const isActive = t.id === state.activeThreadId;
      list.appendChild(el("div", { className: `history-item${isActive ? " active" : ""}`, role: "listitem" }, [
        el("button", {
          type: "button",
          className: "history-btn",
          textContent: t.title || "Untitled chat",
          title: t.title || "Untitled chat",
          onclick: () => selectThread(t.id, true),
        }),
        el("button", {
          type: "button",
          className: "history-del",
          textContent: "×",
          "aria-label": `Delete conversation ${t.title || "Untitled"}`,
          onclick: (ev) => {
            ev.stopPropagation();
            deleteThread(t.id);
          },
        }),
      ]));
    }
  }

  // =========================================================================
  // Tabs & Drawers
  // =========================================================================
  function switchView(view) {
    state.activeView = view;
    const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
    const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));
    for (const t of tabs) {
      const active = t.dataset.view === view;
      t.setAttribute("aria-selected", active ? "true" : "false");
      t.tabIndex = active ? 0 : -1;
    }
    for (const p of panels) {
      p.hidden = p.id !== `panel-${view}`;
    }
    closeMobileSidebar();
    closeModelSwitcher();
    if (window.__exuviaTriggerScan) window.__exuviaTriggerScan(view);
  }

  function setupTabs() {
    const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
    tabs.forEach((tab, idx) => {
      tab.addEventListener("click", () => switchView(tab.dataset.view));
      tab.addEventListener("keydown", (ev) => {
        let nextIdx = idx;
        if (ev.key === "ArrowDown" || ev.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
        else if (ev.key === "ArrowUp" || ev.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
        else if (ev.key === "Home") nextIdx = 0;
        else if (ev.key === "End") nextIdx = tabs.length - 1;
        else return;
        ev.preventDefault();
        tabs[nextIdx].focus();
        switchView(tabs[nextIdx].dataset.view);
      });
    });
  }

  function toggleSidebar() {
    const shell = $("app-shell");
    const backdrop = $("sidebar-backdrop");
    if (!shell) return;
    if (window.innerWidth <= 900) {
      const open = shell.classList.toggle("sidebar-open");
      if (backdrop) backdrop.hidden = !open;
    } else {
      shell.classList.toggle("sidebar-collapsed");
    }
    setTimeout(() => { if (window.__exuviaRefresh) window.__exuviaRefresh(); }, 180);
  }

  function closeMobileSidebar() {
    const shell = $("app-shell");
    const backdrop = $("sidebar-backdrop");
    if (shell) shell.classList.remove("sidebar-open");
    if (backdrop) backdrop.hidden = true;
  }

  function toggleParamsDrawer(forceState) {
    const drawer = $("params-drawer");
    const btn = $("btn-toggle-params");
    if (!drawer) return;
    const nextHidden = typeof forceState === "boolean" ? !forceState : !drawer.hidden;
    drawer.hidden = nextHidden;
    if (btn) btn.setAttribute("aria-expanded", String(!nextHidden));
  }

  function closeModelSwitcher() {
    const menu = $("model-switcher-menu");
    const btn = $("btn-model-switcher");
    if (menu) menu.hidden = true;
    if (btn) btn.setAttribute("aria-expanded", "false");
  }

  function toggleModelSwitcher() {
    const menu = $("model-switcher-menu");
    const btn = $("btn-model-switcher");
    if (!menu) return;
    const willOpen = menu.hidden;
    menu.hidden = !willOpen;
    if (btn) btn.setAttribute("aria-expanded", String(willOpen));
  }

  // =========================================================================
  // System, Switcher, Interop & Hardware Renderers
  // =========================================================================
  const ENGINE_LABELS = {
    "serve-cascade3": "Cascade-3 Chat",
    serve: "Qwen4 / Gemma4 Chat",
    "serve-lfm3": "LFM3-1.7B Fast",
    "serve-inkling2": "Inkling-2 Fast",
    "serve-hymt": "Hy-MT3 Translate",
    "serve-decision": "Quick Classifier",
    "serve-embed": "Search Embeddings",
    "serve-music": "ACE Music Studio",
  };

  function isSidecarModel(m) {
    const arch = (m.xdna_arch || "").toLowerCase();
    const name = (m.name || "").toLowerCase();
    if (arch.includes("engram") || arch.includes("dflash") || arch.includes("mtp_overlay")) return true;
    if (arch === "ace_dit_v1" || arch === "ace_ear_vae2" || arch === "ace_music_dspark_v1") return true;
    if (name.includes("dflash") || name.includes("engram") || name.includes("mtp-v1")) return true;
    if (name.includes("ace-dit") || name.includes("ace-vae") || name.includes("ace-dspark")) return true;
    return false;
  }

  function inferServeCmdFromModel(m) {
    const arch = (m.xdna_arch || "").toLowerCase();
    const name = (m.name || "").toLowerCase();
    const hay = `${arch} ${name}`;
    if (hay.includes("embed")) return "serve-embed";
    if (hay.includes("cascade")) return "serve-cascade3";
    if (hay.includes("lfm3")) return "serve-lfm3";
    if (hay.includes("inkling")) return "serve-inkling2";
    if (hay.includes("hymt") || hay.includes("hy-mt") || hay.includes("hy_mt") || hay.includes("hunyuan")) return "serve-hymt";
    if (hay.includes("clef") || hay.includes("kev") || hay.includes("decision")) return "serve-decision";
    if (hay.includes("ace_music_lm") || hay.includes("ace-lm")) return "serve-music";
    if (hay.includes("gemma4") || hay.includes("medgemma") || hay.includes("qwen3")) return "cli-only";
    if (hay.includes("qwen4")) return "serve";
    return "serve-cascade3";
  }

  function pickQwen4Dflash(candidates) {
    const lowerName = (x) => (x.name || "").toLowerCase();
    return candidates.find((x) => lowerName(x).includes("qwen4-dflash2-hutubro-k8"))
      || candidates.find((x) => lowerName(x).endsWith("qwen4-dflash2.xdna"))
      || candidates.find((x) => (x.xdna_arch || "").toLowerCase() === "qwen4_dflash2" && !lowerName(x).includes("k16"))
      || candidates.find((x) => lowerName(x).includes("dflash") && !lowerName(x).includes("k16"));
  }

  function pickQwen4Engram(candidates) {
    const lowerName = (x) => (x.name || "").toLowerCase();
    return candidates.find((x) => lowerName(x).includes("engram-q4.xdna"))
      || candidates.find((x) => lowerName(x).includes("engram-q8.xdna"))
      || candidates.find((x) => lowerName(x).includes("engram"));
  }

  function findSiblingSidecars(m) {
    const sepIdx = Math.max(m.path.lastIndexOf("/"), m.path.lastIndexOf("\\"));
    const dir = sepIdx >= 0 ? m.path.slice(0, sepIdx) : "";
    const inSameDir = state.models.filter((x) => {
      if (x.path === m.path) return false;
      const si = Math.max(x.path.lastIndexOf("/"), x.path.lastIndexOf("\\"));
      return (si >= 0 ? x.path.slice(0, si) : "") === dir;
    });
    const cmd = inferServeCmdFromModel(m);
    const out = { cmd, port: DEFAULT_PORTS[cmd] || 9999, aux: "none", dflash: "", head: "", dit: "", vae: "", notes: [] };
    if (cmd === "serve-cascade3") {
      out.notes.push("12T Zen 5 + Vulkan prefill (DFlash2/NPU opt-in)");
    } else if (cmd === "serve") {
      const df = pickQwen4Dflash(inSameDir);
      const eng = pickQwen4Engram(inSameDir);
      if (eng) { out.aux = eng.path; out.notes.push(`Engram: ${eng.name.split("/").pop()}`); }
      if (df) { out.dflash = df.path; out.notes.push(`DFlash2: ${df.name.split("/").pop()}`); }
    } else if (cmd === "serve-lfm3") {
      const df = inSameDir.find((x) => (x.xdna_arch || "").toLowerCase().includes("dflash") || (x.name || "").toLowerCase().includes("dflash"));
      if (df) { out.aux = df.path; out.dflash = df.path; out.notes.push(`DFlash2: ${df.name.split("/").pop()}`); }
    } else if (cmd === "serve-inkling2") {
      const df = inSameDir.find((x) => (x.xdna_arch || "").toLowerCase().includes("dflash") || (x.name || "").toLowerCase().includes("dflash"));
      if (df) { out.aux = df.path; out.notes.push(`DFlash2: ${df.name.split("/").pop()}`); }
    } else if (cmd === "serve-music") {
      const dspark = inSameDir.find((x) => (x.name || "").toLowerCase().includes("dspark"));
      const dit = inSameDir.find((x) => (x.name || "").toLowerCase().includes("dit"));
      const vae = inSameDir.find((x) => (x.name || "").toLowerCase().includes("vae"));
      if (dspark) { out.aux = dspark.path; out.notes.push("DSpark linked"); }
      if (dit) { out.dit = dit.path; out.notes.push("DiT linked"); }
      if (vae) { out.vae = vae.path; out.notes.push("VAE linked"); }
    } else if (cmd === "cli-only") {
      out.notes.push("CLI-only model (no serve daemon)");
    }
    return out;
  }

  function applyAutoDetectForModel(m) {
    if (!m) return;
    const sc = findSiblingSidecars(m);
    state.autoDflashPath = sc.dflash || "";
    if ($("srv-model")) $("srv-model").value = m.path;
    if ($("srv-cmd") && sc.cmd !== "cli-only") $("srv-cmd").value = sc.cmd;
    if ($("srv-port")) {
      delete $("srv-port").dataset.userEdited;
      $("srv-port").value = String(sc.port);
    }
    if ($("srv-aux")) $("srv-aux").value = sc.aux;
    if ($("srv-head")) $("srv-head").value = sc.head;
    if ($("srv-dit")) $("srv-dit").value = sc.dit;
    if ($("srv-vae")) $("srv-vae").value = sc.vae;
    if ($("srv-kernels")) {
      delete $("srv-kernels").dataset.userEdited;
      $("srv-kernels").value = sc.cmd === "serve-decision"
        ? (state.system?.kernels_b16_dir || "cpu")
        : (state.system?.kernels_dir || "cpu");
    }
    if ($("srv-auto-summary")) {
      const lbl = ENGINE_LABELS[sc.cmd] || sc.cmd;
      const extras = sc.notes.length > 0 ? ` · ${sc.notes.join(" · ")}` : "";
      $("srv-auto-summary").textContent = `Auto-detected: ${lbl} · port ${sc.port}${extras}`;
    }
    updateServerFormFields();
  }

  function currentBaseUrl() {
    const srv = state.system?.server || {};
    const srvState = srv.state || "stopped";
    const activePort = srv.port && srvState !== "stopped" ? srv.port : (Number($("srv-port")?.value) || 9999);
    const displayHost = (!srv.host || srv.host === "0.0.0.0" || srv.host === "::" || srv.host === "*") ? "127.0.0.1" : srv.host;
    return `http://${displayHost}:${activePort}/v1`;
  }

  function currentLiveModelId() {
    const first = state.liveModelMeta?.data?.[0];
    if (first?.id) return first.id;
    const srv = state.system?.server || {};
    const cmd = srv.cmd || "";
    if (cmd === "serve-cascade3") return "nemotron-cascade-3-30b-a3b";
    if (cmd === "serve") return "qwen4-35b-a3b";
    if (cmd === "serve-lfm3") return "lfm3-1.7b";
    if (cmd === "serve-inkling2") return "inkling-2-mini";
    if (cmd === "serve-hymt") return "hy-mt3-1.8b";
    if (cmd === "serve-embed") return "embeddinggemma-2";
    if (cmd === "serve-decision") return "clef-flash";
    if (cmd === "serve-music") return "trihelix-music";
    return "trihelix-local";
  }

  function renderCapabilitiesStrip() {
    const box = $("server-caps-box");
    if (!box) return;
    const first = state.liveModelMeta?.data?.[0];
    const th = first?.trihelix;
    if (!first || !th) {
      box.hidden = true;
      box.replaceChildren();
      return;
    }
    const pills = [];
    if (th.engine) pills.push(el("span", { className: "chip chip-soft", textContent: `Engine: ${th.engine}` }));
    if (th.recommended_role) pills.push(el("span", { className: "chip chip-soft", textContent: `Role: ${th.recommended_role}` }));
    if (first.context_window) pills.push(el("span", { className: "chip chip-soft", textContent: `Ctx: ${String(first.context_window)}` }));
    if (th.dflash2) pills.push(el("span", { className: "chip chip-soft", textContent: "DFlash2" }));
    if (Array.isArray(th.capabilities)) {
      for (const c of th.capabilities) pills.push(el("span", { className: "chip", textContent: String(c) }));
    }
    box.hidden = pills.length === 0;
    box.replaceChildren(...pills);
  }

  async function refreshLiveModelMeta(srv) {
    const key = srv && srv.state === "ready" ? `${srv.pid || 0}:${srv.port || 0}:${srv.cmd || ""}` : "";
    if (!key) {
      if (state.liveModelMeta !== null) {
        state.liveModelMeta = null;
        state.liveModelKey = "";
        renderCapabilitiesStrip();
        renderInteropSnippet();
      }
      return;
    }
    if (key === state.liveModelKey && state.liveModelMeta) return;
    state.liveModelKey = key;
    try {
      const data = await apiJson("/api/server/models");
      state.liveModelMeta = data;
      renderCapabilitiesStrip();
      renderInteropSnippet();
    } catch {
      // Server may still be warming up
      state.liveModelKey = "";
    }
  }

  function renderInteropSnippet() {
    const pre = $("srv-curl-example");
    if (!pre) return;
    const baseUrl = currentBaseUrl();
    const originUrl = baseUrl.replace(/\/v1$/, "");
    const modelId = currentLiveModelId();
    const srv = state.system?.server || {};
    const activeCmd = (srv.state && srv.state !== "stopped" && srv.cmd) ? srv.cmd : ($("srv-cmd")?.value || "serve-cascade3");

    if (activeCmd === "serve-music") {
      if (state.interopTab === "python") {
        pre.textContent = `import requests\n\n# TriHelix Music Studio runs at ${originUrl}/ (not OpenAI /v1/chat/completions)\nr = requests.post("${originUrl}/api/generate", json={\n    "caption": "Upbeat retro synthwave, 118 BPM",\n    "instrumental": True,\n    "duration": 20,\n    "sampler": "ab3",\n    "creativity": 60,\n})\nprint(r.json())\nprint(requests.get("${originUrl}/api/status").json())`;
      } else if (state.interopTab === "curl") {
        pre.textContent = `# Start a track on TriHelix Music Studio (${originUrl}/)\ncurl -s -X POST ${originUrl}/api/generate \\\n  -H "Content-Type: application/json" \\\n  -d '{"caption":"Upbeat retro synthwave, 118 BPM","instrumental":true,"duration":20}'\n\n# Poll live generation progress\ncurl -s ${originUrl}/api/status`;
      } else if (state.interopTab === "claude") {
        pre.textContent = `# TriHelix Music Studio uses its own music REST endpoints (not chat completions)\n# Studio UI : ${originUrl}/\n# Status    : GET ${originUrl}/api/status\n# Generate  : POST ${originUrl}/api/generate`;
      } else {
        pre.textContent = `TriHelix Music Studio is active at ${originUrl}/\nPOST ${originUrl}/api/generate  (start track)\nGET  ${originUrl}/api/status    (live progress)\nGET  ${originUrl}/api/audio     (48 kHz WAV)`;
      }
      return;
    }

    if (activeCmd === "serve-embed") {
      if (state.interopTab === "python") {
        pre.textContent = `from openai import OpenAI\nclient = OpenAI(base_url="${baseUrl}", api_key="trihelix-local")\nres = client.embeddings.create(model="${modelId}", input="Local semantic search")\nprint(len(res.data[0].embedding))`;
      } else if (state.interopTab === "curl") {
        pre.textContent = `curl -s -X POST ${baseUrl}/embeddings \\\n  -H "Content-Type: application/json" \\\n  -d '{"model":"${modelId}","input":"Local semantic search"}'`;
      } else if (state.interopTab === "claude") {
        pre.textContent = `# Embeddings endpoint (bash / macOS / Linux)\nexport OPENAI_BASE_URL="${baseUrl}"\nexport OPENAI_API_KEY="trihelix-local"\n\n# Windows PowerShell\n$env:OPENAI_BASE_URL="${baseUrl}"\n$env:OPENAI_API_KEY="trihelix-local"\n# Endpoint: POST ${baseUrl}/embeddings`;
      } else {
        pre.textContent = `Embeddings Engine (${modelId})\nPOST ${baseUrl}/embeddings\nBase URL : ${baseUrl}\nAPI Key  : trihelix-local`;
      }
      return;
    }

    if (activeCmd === "serve-decision") {
      if (state.interopTab === "python") {
        pre.textContent = `import requests\n\nres = requests.post("${baseUrl}/systemone", json={\n    "instructions": "Evaluate whether the statement is grounded.",\n    "questions": [{"id": "q1", "type": "yesno", "prompt": "Is the claim supported?"}],\n})\nprint(res.json())`;
      } else if (state.interopTab === "curl") {
        pre.textContent = `curl -s -X POST ${baseUrl}/systemone \\\n  -H "Content-Type: application/json" \\\n  -d '{"instructions":"Evaluate groundedness.","questions":[{"id":"q1","type":"yesno","prompt":"Supported?"}]}'`;
      } else if (state.interopTab === "claude") {
        pre.textContent = `# Single-pass Decision Classifier endpoint (no chat tokens)\n# bash\nexport OPENAI_BASE_URL="${baseUrl}"\n# PowerShell\n$env:OPENAI_BASE_URL="${baseUrl}"\n# Endpoint: POST ${baseUrl}/systemone`;
      } else {
        pre.textContent = `Decision Classifier (${modelId})\nPOST ${baseUrl}/systemone\nBase URL : ${baseUrl}`;
      }
      return;
    }

    if (state.interopTab === "hermes") {
      pre.textContent = `# One-shot or interactive Hermes session on local TriHelix\nhermes chat --provider custom --base-url ${baseUrl} --model ${modelId}`;
    } else if (state.interopTab === "factory") {
      pre.textContent = `# .factory/config.json — route bounded implementor slices to TriHelix\n# (keep coordinator/architect on your frontier or Spark DeepSeek server)\n{\n  "builder": {\n    "type": "openai",\n    "base_url": "${baseUrl}",\n    "model": "${modelId}",\n    "api_key_env": "TRIHELIX_LOCAL_KEY"\n  }\n}`;
    } else if (state.interopTab === "gnomon") {
      pre.textContent = `# .gnomon/config.json — local implementor / verifier lane\n{\n  "provider": {\n    "baseUrl": "${baseUrl}",\n    "model": "${modelId}",\n    "apiKeyEnv": "TRIHELIX_LOCAL_KEY"\n  }\n}`;
    } else if (state.interopTab === "claude") {
      pre.textContent = `# OPENCODE / OPENAI CLI — macOS / Linux (bash/zsh)\nexport OPENAI_BASE_URL="${baseUrl}"\nexport OPENAI_API_KEY="trihelix-local"\n# Model ID: ${modelId}\n\n# Windows PowerShell\n$env:OPENAI_BASE_URL="${baseUrl}"\n$env:OPENAI_API_KEY="trihelix-local"\n# Optional LiteLLM proxy if your external CLI requires Anthropic format`;
    } else if (state.interopTab === "openwebui") {
      pre.textContent = `Open WebUI -> Settings -> Connections -> OpenAI API\nBase URL : ${baseUrl}\nAPI Key  : trihelix-local`;
    } else if (state.interopTab === "python") {
      pre.textContent = `from openai import OpenAI\nclient = OpenAI(base_url="${baseUrl}", api_key="trihelix-local")\nprint(client.models.list())`;
    } else {
      pre.textContent = `curl -s ${baseUrl}/models`;
    }
  }

  function buildInstalledPresets() {
    const xdna = state.models.filter((m) => m.kind === "xdna");
    const byArch = (needle) => xdna.filter((m) => (m.xdna_arch || "").toLowerCase().includes(needle) || (m.name || "").toLowerCase().includes(needle));
    const presets = [];
    const used = new Set();
    const mark = (m) => { if (m) used.add(m.path); };

    // 1. ACE Music Studio (all 4 stages auto-bundled into ONE card!)
    const aceLm = xdna.find((m) => (m.name || "").toLowerCase().includes("ace-lm-dual8"))
      || xdna.find((m) => (m.xdna_arch || "").toLowerCase().includes("ace_music_lm") || (m.name || "").toLowerCase().includes("ace-lm"));
    if (aceLm) {
      const dspark = xdna.find((m) => (m.xdna_arch || "").toLowerCase().includes("dspark") || (m.name || "").toLowerCase().includes("dspark"));
      const dit = xdna.find((m) => (m.xdna_arch || "").toLowerCase().includes("ace_dit") || (m.name || "").toLowerCase().includes("ace-dit"));
      const vae = xdna.find((m) => (m.xdna_arch || "").toLowerCase().includes("vae") || (m.name || "").toLowerCase().includes("ace-vae"));
      // Mark all ace-music files as covered by this single studio preset
      for (const m of xdna) {
        if ((m.name || "").toLowerCase().includes("ace-") || (m.xdna_arch || "").toLowerCase().startsWith("ace_")) mark(m);
      }
      const isDual8 = (aceLm.name || "").toLowerCase().includes("dual8");
      const useDspark = Boolean(dspark && !isDual8);
      const stages = [aceLm, useDspark ? dspark : null, dit, vae].filter(Boolean);
      const totalBytes = stages.reduce((s, x) => s + (x.size_bytes || 0), 0);
      const tags = [isDual8 ? "LM (Zen 5 AVX-512)" : "LM (XDNA 2)"];
      if (useDspark) tags.push("DSpark");
      if (dit) tags.push("DiT (Vulkan)");
      if (vae) tags.push("VAE (Vulkan)");
      presets.push({
        id: "preset-ace-music",
        title: "ACE Music Studio",
        subtitle: "Prompt-to-Music Generator · Stereo WAV",
        actionLabel: "Open Studio",
        cmd: "serve-music",
        port: 9999,
        model_path: aceLm.path,
        aux_path: useDspark ? dspark.path : "none",
        dit_path: dit ? dit.path : "",
        vae_path: vae ? vae.path : "",
        head_path: "",
        no_npu: isDual8,
        size_bytes: totalBytes,
        tags,
        ready: Boolean(aceLm && dit && vae),
        missingNote: (!dit || !vae) ? "Needs DiT & VAE files" : (isDual8 ? "Zen 5 LM (19 tok/s) + Vulkan DiT/VAE" : `${stages.length}/4 stages bundled`),
      });
    }

    // 2. Nemotron Cascade-3 (30B)
    const c3 = xdna.find((m) => (m.xdna_arch || "").toLowerCase() === "nemotron_h_cascade3" || ((m.name || "").toLowerCase().includes("cascade-3") && !isSidecarModel(m)));
    if (c3) {
      mark(c3);
      const df = xdna.find((m) => (m.xdna_arch || "").toLowerCase() === "cascade3_dflash2" || (m.name || "").toLowerCase().includes("cascade3-dflash"));
      mark(df);
      presets.push({
        id: "preset-cascade3",
        title: "Nemotron Cascade-3 (30B)",
        subtitle: "Reasoning & Long-Context Chat",
        actionLabel: "Start Chat",
        cmd: "serve-cascade3",
        port: 9999,
        model_path: c3.path,
        aux_path: "none",
        dflash_path: "",
        dit_path: "",
        vae_path: "",
        head_path: "",
        threads: 12,
        size_bytes: c3.size_bytes || 0,
        tags: ["30B Reasoning", "12T Zen 5 + Vulkan"],
        ready: true,
        missingNote: "Full-speed 12T Zen 5 + Vulkan prefill",
      });
    }

    // 3. Qwen4 35B + DFlash2 (Hutubro-K8 preferred) + Engram Q4/Q8
    const q4 = xdna.find((m) => (m.xdna_arch || "").toLowerCase() === "qwen4exp" || ((m.name || "").toLowerCase().includes("qwen4-35b-a3b-v") && !isSidecarModel(m)));
    if (q4) {
      mark(q4);
      const q4Sidecars = xdna.filter((m) => isSidecarModel(m) && (m.name || "").toLowerCase().includes("qwen4"));
      const df = pickQwen4Dflash(q4Sidecars);
      const eng = pickQwen4Engram(q4Sidecars);
      for (const m of byArch("qwen4")) {
        if (isSidecarModel(m)) mark(m);
      }
      const tags = ["35B Flagship", "0% GPU Decode"];
      if (df) tags.push((df.name || "").toLowerCase().includes("hutubro-k8") ? "DFlash2 K8+" : "DFlash2");
      if (eng) {
        const el = (eng.name || "").toLowerCase();
        tags.push(el.includes("q4") ? "Engram Q4" : "Engram Q8");
      }
      presets.push({
        id: "preset-qwen4",
        title: "Qwen4 35B",
        subtitle: "Flagship Coding & General Chat",
        actionLabel: "Start Chat",
        cmd: "serve",
        port: 9999,
        model_path: q4.path,
        aux_path: eng ? eng.path : "none",
        dflash_path: df ? df.path : "",
        dit_path: "",
        vae_path: "",
        head_path: "",
        size_bytes: (q4.size_bytes || 0) + (df?.size_bytes || 0) + (eng?.size_bytes || 0),
        tags,
        ready: true,
        missingNote: df && eng ? "DFlash2 + Engram linked" : (df ? "DFlash2 linked" : (eng ? "Engram linked" : "Base model ready")),
      });
    }

    // 4. LFM3-1.7B (+ optional N=15 DFlash2)
    for (const lfm of xdna.filter((m) => !used.has(m.path) && !isSidecarModel(m) && ((m.xdna_arch || "").toLowerCase() === "lfm3" || (m.name || "").toLowerCase().includes("lfm3")))) {
      mark(lfm);
      const df = xdna.find((m) => isSidecarModel(m) && (m.name || "").toLowerCase().includes("lfm3") && (m.name || "").toLowerCase().includes("dflash"));
      mark(df);
      presets.push({
        id: `preset-${lfm.name}`,
        title: "LFM3-1.7B",
        subtitle: "Hybrid ShortConv + GQA Edge Chat",
        actionLabel: "Start Chat",
        cmd: "serve-lfm3",
        port: 9999,
        model_path: lfm.path,
        aux_path: df ? df.path : "none",
        dflash_path: df ? df.path : "",
        dit_path: "",
        vae_path: "",
        head_path: "",
        size_bytes: (lfm.size_bytes || 0) + (df?.size_bytes || 0),
        tags: ["B=16 NPU + Zen 5", ...(df ? ["DFlash2 N=15"] : [])],
        ready: true,
        missingNote: df ? "DFlash2 N=15 linked" : "Ready on NPU/CPU",
      });
    }

    // 4b. Inkling-2-Mini (+ optional DFlash2)
    for (const ink of xdna.filter((m) => !used.has(m.path) && !isSidecarModel(m) && ((m.xdna_arch || "").toLowerCase().includes("inkling") || (m.name || "").toLowerCase().includes("inkling")))) {
      mark(ink);
      const df = xdna.find((m) => isSidecarModel(m) && (m.name || "").toLowerCase().includes("inkling") && (m.name || "").toLowerCase().includes("dflash"));
      mark(df);
      presets.push({
        id: `preset-${ink.name}`,
        title: "Inkling-2 Mini",
        subtitle: "Looped Transformer Fast Chat",
        actionLabel: "Start Chat",
        cmd: "serve-inkling2",
        port: 9999,
        model_path: ink.path,
        aux_path: df ? df.path : "none",
        dit_path: "",
        vae_path: "",
        head_path: "",
        size_bytes: (ink.size_bytes || 0) + (df?.size_bytes || 0),
        tags: ["Looped NPU", ...(df ? ["DFlash2"] : [])],
        ready: true,
        missingNote: df ? "DFlash2 linked" : "Ready on NPU/CPU",
      });
    }

    // 5. Hy-MT3 Offline Translator (B=16 NPU prefill + Zen 5 Fast Decode)
    for (const hm of xdna.filter((m) => !used.has(m.path) && ((m.xdna_arch || "").toLowerCase().includes("hunyuan") || (m.name || "").toLowerCase().includes("hy-mt")))) {
      mark(hm);
      presets.push({
        id: `preset-${hm.name}`,
        title: "Hy-MT3 Translator (1.8B)",
        subtitle: "Instant Offline Translation · B=16 NPU + Zen 5",
        actionLabel: "Start Translator",
        cmd: "serve-hymt",
        port: 9999,
        model_path: hm.path,
        aux_path: "none",
        dit_path: "",
        vae_path: "",
        head_path: "",
        hymt_fast_decode: true,
        size_bytes: hm.size_bytes || 0,
        tags: ["1.8B Fast", "B=16 NPU + Zen 5"],
        ready: true,
        missingNote: "Hybrid fast decode enabled",
      });
    }

    // 6. EmbeddingGemma-2
    for (const emb of xdna.filter((m) => !used.has(m.path) && ((m.xdna_arch || "").toLowerCase().includes("embed") || (m.name || "").toLowerCase().includes("embed")))) {
      mark(emb);
      presets.push({
        id: `preset-${emb.name}`,
        title: "EmbeddingGemma-2",
        subtitle: "Local Search & Document Vectors",
        actionLabel: "Start Search",
        cmd: "serve-embed",
        port: 9999,
        model_path: emb.path,
        aux_path: "none",
        dit_path: "",
        vae_path: "",
        head_path: "",
        size_bytes: emb.size_bytes || 0,
        tags: ["768-d Embeddings"],
        ready: true,
        missingNote: "Ready for embeddings",
      });
    }

    // 7. Decision / Classifier Models (Clef-Flash, Kev-4B, Nemotron Decision -> univ_b16)
    for (const dm of xdna.filter((m) => !used.has(m.path) && (inferServeCmdFromModel(m) === "serve-decision"))) {
      mark(dm);
      const nl = (dm.name || "").toLowerCase();
      const title = nl.includes("clef") ? "Clef-Flash Classifier"
        : (nl.includes("kev") ? "Kev-4B Classifier" : "Nemotron Decision (8B)");
      const sep = dm.path.includes("\\") ? "\\" : "/";
      const dir = dm.path.slice(0, Math.max(dm.path.lastIndexOf("/"), dm.path.lastIndexOf("\\")));
      const headGuess = nl.includes("clef") ? `${dir}${sep}hl_clef_latest.chead`
        : (nl.includes("kev") ? `${dir}${sep}hl_kev_v1.khead` : "");
      presets.push({
        id: `preset-${dm.name}`,
        title,
        subtitle: "Single-Pass Structured Grader",
        actionLabel: "Start Classifier",
        cmd: "serve-decision",
        port: 9999,
        model_path: dm.path,
        aux_path: "none",
        dit_path: "",
        vae_path: "",
        head_path: headGuess,
        kernels_dir: state.system?.kernels_b16_dir || "cpu",
        size_bytes: dm.size_bytes || 0,
        tags: ["Single-Pass", "B=16 NPU", ...(headGuess ? ["Head linked"] : [])],
        ready: true,
        missingNote: headGuess ? "Classifier head auto-linked" : "Ready",
      });
    }

    // 8. Any remaining standalone servable .xdna model (skip CLI-only MedGemma/Qwen3)
    for (const rem of xdna.filter((m) => !used.has(m.path) && !isSidecarModel(m))) {
      const cmd = inferServeCmdFromModel(rem);
      if (cmd === "cli-only") continue;
      presets.push({
        id: `preset-${rem.name}`,
        title: rem.name.split("/").pop().replace(/\.xdna$/i, ""),
        subtitle: ENGINE_LABELS[cmd] || rem.xdna_arch || "Local Model",
        actionLabel: "Start",
        cmd,
        port: DEFAULT_PORTS[cmd] || 9999,
        model_path: rem.path,
        aux_path: "none",
        dit_path: "",
        vae_path: "",
        head_path: "",
        size_bytes: rem.size_bytes || 0,
        tags: [rem.xdna_arch || "xdna"],
        ready: true,
        missingNote: "Ready",
      });
    }

    return presets;
  }

  async function launchPreset(preset) {
    clearError();
    closeModelSwitcher();
    if (!preset || !preset.ready) {
      showError(`Preset incomplete: ${preset?.missingNote || "missing files"}`);
      return;
    }
    try {
      const defaultKdir = preset.cmd === "serve-decision"
        ? (state.system?.kernels_b16_dir || "cpu")
        : (state.system?.kernels_dir || "cpu");
      await apiJson("/api/server/start", {
        method: "POST",
        body: JSON.stringify({
          serve_cmd: preset.cmd,
          model_path: preset.model_path,
          aux_path: preset.aux_path || "none",
          dflash_path: preset.dflash_path || "",
          head_path: preset.head_path || "",
          dit_path: preset.dit_path || "",
          vae_path: preset.vae_path || "",
          kernels_dir: preset.no_npu ? "cpu" : (preset.kernels_dir || defaultKdir),
          kernels_b16_dir: preset.no_npu ? "" : (state.system?.kernels_b16_dir || ""),
          hymt_fast_decode: typeof preset.hymt_fast_decode === "boolean" ? preset.hymt_fast_decode : undefined,
          threads: typeof preset.threads === "number" ? preset.threads : undefined,
          host: "127.0.0.1",
          port: preset.port,
          no_npu: Boolean(preset.no_npu),
          replace: true,
          auto_port: true,
        }),
      });
      showToast(`Starting ${preset.title}…`);
      await refreshSystem();
      await refreshLogs();
      switchView("playground");
      if (preset.cmd === "serve-music") setTimeout(() => refreshMusicStudio().catch(() => {}), 800);
    } catch (err) {
      showError(`Launch failed: ${err.message}`);
    }
  }

  async function quickLaunchModel(m) {
    const presets = buildInstalledPresets();
    const match = presets.find((p) => p.model_path === m.path);
    if (match) return launchPreset(match);
    clearError();
    closeModelSwitcher();
    const sc = findSiblingSidecars(m);
    if (sc.cmd === "cli-only") {
      showError(`${m.name} currently runs via CLI only (no web daemon yet).`);
      return;
    }
    try {
      const kdir = sc.cmd === "serve-decision"
        ? (state.system?.kernels_b16_dir || "cpu")
        : (state.system?.kernels_dir || "cpu");
      await apiJson("/api/server/start", {
        method: "POST",
        body: JSON.stringify({
          serve_cmd: sc.cmd,
          model_path: m.path,
          aux_path: sc.aux,
          dflash_path: sc.dflash || "",
          head_path: sc.head,
          dit_path: sc.dit,
          vae_path: sc.vae,
          kernels_dir: kdir,
          kernels_b16_dir: state.system?.kernels_b16_dir || "",
          hymt_fast_decode: sc.cmd === "serve-hymt" ? true : undefined,
          host: "127.0.0.1",
          port: sc.port,
          no_npu: false,
          replace: true,
          auto_port: true,
        }),
      });
      showToast(`Launching ${m.name} (${ENGINE_LABELS[sc.cmd] || sc.cmd} on :${sc.port})`);
      await refreshSystem();
      await refreshLogs();
      switchView("playground");
    } catch (err) {
      showError(`Quick launch failed: ${err.message}`);
    }
  }

  function renderPresetLauncherGrid(presets, srv, running) {
    const grid = $("preset-launch-grid");
    const cnt = $("srv-presets-count");
    if (cnt) cnt.textContent = `${presets.length} ready`;
    if (!grid) return;
    grid.replaceChildren();
    if (presets.length === 0) {
      grid.appendChild(el("div", { className: "empty-inline", textContent: "No installed models found yet. Download one from Model Hub." }));
      return;
    }
    for (const p of presets) {
      const isCurrent = running && srv.model === p.model_path;
      grid.appendChild(el("article", { className: `preset-card ${isCurrent ? "is-active" : ""}` }, [
        el("div", {}, [
          el("div", { className: "preset-head" }, [
            el("div", {}, [
              el("div", { className: "preset-title", textContent: p.title }),
              el("div", { className: "preset-sub", textContent: p.subtitle }),
            ]),
            el("span", { className: `tag ${isCurrent ? "status-ready" : ""}`, textContent: isCurrent ? "Running" : `:${p.port}` }),
          ]),
          el("div", { className: "preset-bundle-tags", style: "margin-top:8px" }, p.tags.map((t) => el("span", { className: "tag tag-npu", textContent: t }))),
        ]),
        el("div", { className: "preset-foot" }, [
          el("span", { className: "preset-size tabular", textContent: `${formatBytes(p.size_bytes)} · ${p.missingNote}` }),
          el("button", {
            type: "button",
            className: isCurrent ? "btn btn-sm" : "btn btn-sm btn-primary",
            textContent: isCurrent ? "Open" : p.actionLabel,
            onclick: () => (isCurrent ? switchView("playground") : launchPreset(p)),
          }),
        ]),
      ]));
    }
  }

  function renderModelSwitcher() {
    const list = $("switcher-list");
    const quickWrap = $("welcome-quick-models");
    const presets = buildInstalledPresets();
    const srv = state.system?.server || {};
    const running = srv.state && srv.state !== "stopped" && srv.state !== "crashed";

    renderPresetLauncherGrid(presets, srv, running);

    if (list) {
      list.replaceChildren();
      if (running) {
        const activePreset = presets.find((p) => p.model_path === srv.model);
        const activeName = activePreset ? activePreset.title : ((srv.model || "").split(/[\\/]/).pop() || srv.cmd || "Active server");
        list.appendChild(el("div", { className: "switcher-row" }, [
          el("div", { className: "switcher-row-info" }, [
            el("span", { className: "switcher-row-name", textContent: activeName }),
            el("span", { className: "switcher-row-meta", textContent: `Active · :${srv.port} · ${srv.state}` }),
          ]),
          el("button", {
            type: "button",
            className: "btn btn-sm btn-danger",
            textContent: "Stop",
            onclick: async () => { closeModelSwitcher(); await stopActiveServer(); },
          }),
        ]));
      }
      if (presets.length === 0) {
        list.appendChild(el("div", {
          className: "empty-inline",
          textContent: "No local models yet. Pull one from Model Hub.",
        }));
      } else {
        for (const p of presets) {
          const isCurrent = running && srv.model === p.model_path;
          list.appendChild(el("div", { className: "switcher-row" }, [
            el("div", { className: "switcher-row-info" }, [
              el("span", { className: "switcher-row-name", textContent: p.title }),
              el("span", { className: "switcher-row-meta", textContent: `${p.tags.join(" · ")} · ${formatBytes(p.size_bytes)}` }),
            ]),
            el("button", {
              type: "button",
              className: isCurrent ? "btn btn-sm" : "btn btn-sm btn-primary",
              textContent: isCurrent ? "Active" : p.actionLabel,
              disabled: isCurrent,
              onclick: () => launchPreset(p),
            }),
          ]));
        }
      }
    }

    if (quickWrap) {
      quickWrap.replaceChildren();
      let count = 0;
      for (const p of presets.slice(0, 6)) {
        count += 1;
        const isCurrent = running && srv.model === p.model_path;
        quickWrap.appendChild(el("div", { className: "rail-model-row", role: "listitem" }, [
          el("div", { className: "rail-model-info" }, [
            el("span", { className: "rail-model-name", textContent: p.title }),
            el("span", { className: "rail-model-meta tabular", textContent: `${p.tags.join(" · ")} · ${formatBytes(p.size_bytes)}` }),
          ]),
          el("button", {
            type: "button",
            className: isCurrent ? "btn btn-sm" : "btn btn-sm btn-primary",
            textContent: isCurrent ? "Open" : p.actionLabel,
            onclick: () => (isCurrent ? switchView("playground") : launchPreset(p)),
          }),
        ]));
      }
      if (count < 6) {
        const remaining = 6 - count;
        const sortedCat = [...state.catalog].sort((a, b) => Number(Boolean(b.prebuilt_repo || b.prebuilt_url)) - Number(Boolean(a.prebuilt_repo || a.prebuilt_url)));
        for (const item of sortedCat.slice(0, remaining)) {
          const info = CATALOG_FRIENDLY[item.id] || { title: item.name, subtitle: item.family };
          const hasDownload = Boolean(item.prebuilt_repo || item.prebuilt_url);
          quickWrap.appendChild(el("div", { className: "rail-model-row", role: "listitem" }, [
            el("div", { className: "rail-model-info" }, [
              el("span", { className: "rail-model-name", textContent: info.title }),
              el("span", { className: "rail-model-meta tabular", textContent: `${info.subtitle} · ${hasDownload ? "1-click download" : "local file"}` }),
            ]),
            el("button", {
              type: "button",
              className: hasDownload ? "btn btn-sm btn-primary" : "btn btn-sm",
              textContent: hasDownload ? "Download" : "Model Hub",
              onclick: () => (hasDownload ? triggerCatalogDownload(item, true) : switchView("catalog")),
            }),
          ]));
        }
      }
      if ($("welcome-local-summary")) {
        $("welcome-local-summary").textContent = presets.length > 0
          ? `${presets.length} ready presets on this PC`
          : `Showing ${Math.min(6, state.catalog.length)} of ${state.catalog.length} · Model Hub for all`;
      }
    }
  }

  function renderSystem() {
    const sys = state.system;
    if (!sys) return;

    const npuOk = Boolean(sys.npu && sys.npu.ok);
    const npuCount = sys.npu ? sys.npu.devices : 0;
    const cpuThreads = sys.npu?.cpu_threads ?? "—";
    if ($("pill-npu")) {
      $("pill-npu").textContent = npuOk ? `${npuCount} XDNA 2` : "fallback";
      $("pill-npu").closest(".rail-npu")?.classList.toggle("is-fallback", !npuOk);
    }
    if ($("pill-cpu")) $("pill-cpu").textContent = `${cpuThreads}T`;
    if ($("hdr-version")) $("hdr-version").textContent = `v${sys.version || "1.0.0"}`;
    if ($("bench-rev")) $("bench-rev").textContent = `REV ${sys.version || "1.0.0"}`;
    if ($("lane-os-tag")) $("lane-os-tag").textContent = `${sys.os}/${sys.arch}`;
    if ($("lane-npu-badge")) $("lane-npu-badge").textContent = npuOk ? "active" : "fallback";
    if ($("lane-npu-val")) $("lane-npu-val").textContent = npuOk ? `${npuCount} XDNA 2 Device` : "CPU / iGPU Fallback";
    if ($("lane-npu-sub")) $("lane-npu-sub").textContent = npuOk ? `HRX ABI ${sys.npu.abi || "ready"}` : (sys.npu?.hint || "No NPU device bound");
    if ($("lane-npu-bar")) $("lane-npu-bar").style.width = npuOk ? "88%" : "18%";
    if ($("lane-cpu-val")) $("lane-cpu-val").textContent = `${cpuThreads} Threads`;
    if ($("lane-cpu-bar")) $("lane-cpu-bar").style.width = "76%";

    if ($("diag-npu-val")) $("diag-npu-val").textContent = npuOk ? `${npuCount} Device Active` : "Fallback Mode";
    if ($("diag-npu-sub")) $("diag-npu-sub").textContent = npuOk ? `HRX ABI ${sys.npu.abi || "ready"}` : (sys.npu?.hint || "CPU/Vulkan available");
    if ($("diag-cpu-val")) $("diag-cpu-val").textContent = `${cpuThreads} Threads`;
    if ($("diag-cpu-sub")) $("diag-cpu-sub").textContent = `${sys.os} / ${sys.arch} · AVX-512 VNNI`;

    const srv = sys.server || {};
    const srvState = srv.state || "stopped";
    if ($("pill-server")) {
      $("pill-server").className = `status-pill status-${srvState}`;
      $("pill-server").textContent = srvState === "stopped" ? "stopped" : `${srvState} :${srv.port || 0}`;
    }

    const swDot = $("switcher-dot");
    const swLab = $("switcher-label");
    const compTag = $("composer-model-tag");
    if (swDot) swDot.className = `status-dot dot-${srvState}`;
    if (swLab) {
      if (srvState === "stopped") swLab.textContent = "Select model";
      else {
        const shortModel = (srv.model || "").split(/[\\/]/).pop() || srv.cmd || "TriHelix";
        swLab.textContent = `${shortModel} · :${srv.port || 0}`;
      }
    }
    if (compTag) {
      compTag.textContent = srvState === "stopped" ? "No engine active" : `${srv.cmd || "serve"} · :${srv.port || 0}`;
    }

    const baseUrl = currentBaseUrl();
    const activePort = srv.port && srvState !== "stopped" ? srv.port : (Number($("srv-port")?.value) || 9999);
    const displayHost = (!srv.host || srv.host === "0.0.0.0" || srv.host === "::" || srv.host === "*") ? "127.0.0.1" : srv.host;
    if ($("openai-base-url")) $("openai-base-url").textContent = baseUrl;
    if ($("bench-loopback")) $("bench-loopback").textContent = `${displayHost}:${activePort}`;
    if ($("strip-endpoint")) $("strip-endpoint").textContent = baseUrl;
    if ($("strip-engine")) $("strip-engine").textContent = srvState === "stopped" ? "stopped" : `${srv.cmd} · :${srv.port} (${srvState})`;
    if ($("strip-dir")) $("strip-dir").textContent = sys.models_dir || "—";
    if ($("sidebar-dir-stat")) {
      const shortDir = (sys.models_dir || "—").split(/[\\/]/).slice(-2).join("/");
      $("sidebar-dir-stat").textContent = shortDir || "—";
      $("sidebar-dir-stat").title = sys.models_dir || "";
    }
    renderInteropSnippet();
    renderCapabilitiesStrip();
    refreshLiveModelMeta(srv);

    if ($("tile-hw-value")) $("tile-hw-value").textContent = npuOk ? `XDNA 2 (${npuCount})` : "CPU / iGPU";
    if ($("tile-hw-sub")) {
      $("tile-hw-sub").textContent = npuOk
        ? `HRX ABI ${sys.npu.abi || "ready"} · ${sys.npu.cpu_threads || 0} threads`
        : (sys.npu?.hint || "No NPU detected — CPU/Vulkan available");
    }
    if ($("tile-server-value")) $("tile-server-value").textContent = srvState === "stopped" ? "Stopped" : `${srv.cmd} · :${srv.port}`;
    if ($("tile-server-sub")) {
      $("tile-server-sub").textContent = srvState === "ready"
        ? `/health OK · PID ${srv.pid ?? "—"}`
        : (srv.last_error || `State: ${srvState}`);
    }

    if ($("models-dir-path")) $("models-dir-path").textContent = sys.models_dir || "—";
    const srvKernels = $("srv-kernels");
    if (srvKernels && !srvKernels.dataset.userEdited) srvKernels.value = sys.kernels_dir || "cpu";
    if (typeof updateDownloadFormFields === "function") updateDownloadFormFields();

    renderModelSwitcher();
    renderServerDetail(srv);
    renderPlaygroundMode(srv);
    renderProbeTable(sys);
  }

  function renderServerDetail(srv) {
    const box = $("server-detail-box");
    const stopBtn = $("btn-server-stop");
    if (!box) return;
    const running = srv && srv.state && srv.state !== "stopped" && srv.state !== "crashed";
    if (stopBtn) stopBtn.disabled = !running;

    box.replaceChildren();
    if (!srv || srv.state === "stopped") {
      box.appendChild(el("div", { className: "empty-inline", textContent: "No managed server is running." }));
      return;
    }
    const rows = [
      ["State", srv.state],
      ["Command", srv.cmd || "—"],
      ["Model", srv.model || "—"],
      ["Endpoint", `http://${srv.host || "127.0.0.1"}:${srv.port || 0}`],
      ["PID", srv.pid != null ? String(srv.pid) : "—"],
      ["Health", srv.health_ok ? "200 OK" : "pending / degraded"],
    ];
    if (srv.last_error) rows.push(["Last Error", srv.last_error]);
    for (const [k, v] of rows) {
      box.appendChild(el("div", { className: "kv-row" }, [
        el("span", { className: "kv-key", textContent: k }),
        el("span", { className: "kv-val", textContent: String(v) }),
      ]));
    }
  }

  function renderProbeTable(sys) {
    const tbody = $("probe-tbody");
    if (!tbody) return;
    tbody.replaceChildren();
    const rows = [
      ["OS / Arch", `${sys.os} / ${sys.arch}`],
      ["NPU Ready", sys.npu?.ok ? `Yes (${sys.npu.devices} device)` : "No (CPU/Vulkan fallback)"],
      ["HRX ABI", sys.npu?.abi || "—"],
      ["NPU Hint", sys.npu?.hint || "NPU ready"],
      ["CPU Threads", String(sys.npu?.cpu_threads ?? "—")],
      ["Models Dir", sys.models_dir || "—"],
      ["Kernels Dir", sys.kernels_dir || "Not found (using cpu where allowed)"],
      ["trihelix bin", sys.trihelix_bin || "—"],
    ];
    for (const [k, v] of rows) {
      tbody.appendChild(el("tr", {}, [
        el("th", { scope: "row", textContent: k }),
        el("td", { className: "mono-sm", textContent: v }),
      ]));
    }
  }

  // Plain-English model descriptions (zero Forge / BF16 / raw CLI jargon)
  const CATALOG_FRIENDLY = {
    "embeddinggemma-2": {
      title: "EmbeddingGemma-2",
      subtitle: "Smart Search & Embeddings",
      desc: "Turns text, images, video, and audio into search vectors for local document search and RAG.",
    },
    "ace-music-v1-flash": {
      title: "ACE Music V1 Flash",
      subtitle: "AI Music Studio",
      desc: "Generates full local music tracks inside a built-in browser studio with zero cloud uploads.",
    },
    "qwen4-35b-a3b": {
      title: "Qwen4 35B",
      subtitle: "Flagship Chat & Coding",
      desc: "Fast, capable assistant for coding and everyday chat, accelerated on AMD Ryzen AI NPU.",
    },
    "nemotron-cascade-3-30b-a3b": {
      title: "Nemotron Cascade-3 (30B)",
      subtitle: "Reasoning & Long Context",
      desc: "Smooth all-round reasoning model that balances work across CPU, Radeon graphics, and NPU.",
    },
    "inkling-2-mini": {
      title: "Inkling-2 Mini",
      subtitle: "Fast Lightweight Chat",
      desc: "Compact everyday assistant built for snappy replies on NPU or CPU.",
    },
    "hy-mt3-1.8b": {
      title: "Hy-MT3 (1.8B)",
      subtitle: "Offline Translator",
      desc: "Private, instant multilingual translation that works 100% offline on NPU or CPU.",
    },
    "clef-flash": {
      title: "Clef-Flash / Kev-4B",
      subtitle: "Instant Classifier & Grader",
      desc: "Scores yes/no and multiple-choice checks in a single instant pass without waiting for text.",
    },
    "lfm3-1.7b": {
      title: "LFM3 1.7B — Fast Edge Chat",
      subtitle: "Fast Compact Chat",
      desc: "Small fast chat model for quick local replies. Runs on NPU or CPU.",
    },
  };

  // =========================================================================
  // Page 2: Simple, Plain-English Model Hub
  // =========================================================================
  function renderCatalog() {
    const loading = $("catalog-loading");
    const grid = $("catalog-grid");
    if (!grid || !loading) return;
    loading.hidden = true;
    grid.hidden = false;
    grid.replaceChildren();

    const prebuiltCount = state.catalog.filter((c) => c.prebuilt_repo || c.prebuilt_url).length;
    if ($("nav-catalog-count")) $("nav-catalog-count").textContent = String(state.catalog.length);
    if ($("kpi-cat-total")) $("kpi-cat-total").textContent = String(state.catalog.length);
    if ($("kpi-cat-prebuilt")) $("kpi-cat-prebuilt").textContent = String(prebuiltCount);
    renderModelSwitcher();

    const q = ($("catalog-search")?.value || "").trim().toLowerCase();
    const catFilter = state.catalogCategory;
    const items = state.catalog.filter((it) => {
      const route = ENGINE_ROUTING[it.serve_cmd] || { cat: "chat" };
      const info = CATALOG_FRIENDLY[it.id] || { title: it.name, subtitle: it.family, desc: it.notes };
      if (catFilter !== "all" && route.cat !== catFilter) return false;
      if (q && !`${info.title} ${info.subtitle} ${info.desc} ${it.name} ${it.family}`.toLowerCase().includes(q)) return false;
      return true;
    });

    if (items.length === 0) {
      grid.appendChild(el("div", { className: "empty-inline", textContent: "No models match your search." }));
      return;
    }

    const sortedItems = [...items].sort((a, b) => Number(Boolean(b.prebuilt_repo || b.prebuilt_url)) - Number(Boolean(a.prebuilt_repo || a.prebuilt_url)));
    let cardIdx = 0;
    for (const item of sortedItems) {
      const route = ENGINE_ROUTING[item.serve_cmd] || { npu: 50, igpu: 20, cpu: 30, laneCls: "" };
      const info = CATALOG_FRIENDLY[item.id] || { title: item.name, subtitle: item.family, desc: item.notes };
      const hasPrebuilt = Boolean(item.prebuilt_repo || item.prebuilt_url);

      // Simple, clear hardware compatibility pills (no raw CLI/kernel jargon)
      const tags = [];
      if (item.supports_npu) tags.push(el("span", { className: "tag tag-npu", textContent: item.supports_cpu ? "NPU" : "NPU Required" }));
      if (route.igpu > 0) tags.push(el("span", { className: "tag tag-port", textContent: "iGPU" }));
      if (item.supports_cpu) tags.push(el("span", { className: "tag tag-cpu", textContent: "CPU" }));

      // Stepped NPU / iGPU / CPU Visual Split Bar
      const splitSegs = [];
      const splitLeg = [];
      if (route.npu > 0) {
        const s = el("div", { className: "stacked-seg seg-npu" });
        s.style.width = `${route.npu}%`;
        splitSegs.push(s);
        splitLeg.push(el("span", { className: "legend-dot ld-npu", textContent: `NPU ${route.npu}%` }));
      }
      if (route.igpu > 0) {
        const s = el("div", { className: "stacked-seg seg-igpu" });
        s.style.width = `${route.igpu}%`;
        splitSegs.push(s);
        splitLeg.push(el("span", { className: "legend-dot ld-igpu", textContent: `iGPU ${route.igpu}%` }));
      }
      if (route.cpu > 0) {
        const s = el("div", { className: "stacked-seg seg-cpu" });
        s.style.width = `${route.cpu}%`;
        splitSegs.push(s);
        splitLeg.push(el("span", { className: "legend-dot ld-cpu", textContent: `CPU ${route.cpu}%` }));
      }

      // Simple, human actions (zero BF16 / Forge buttons!)
      const btns = [];
      if (hasPrebuilt) {
        btns.push(el("button", {
          type: "button",
          className: "btn btn-sm btn-primary",
          textContent: "Download Model",
          onclick: () => triggerCatalogDownload(item, true),
        }));
        btns.push(el("button", {
          type: "button",
          className: "btn btn-sm",
          textContent: "Open in Launcher",
          onclick: () => prefillServerFromCatalog(item),
        }));
      } else {
        btns.push(el("button", {
          type: "button",
          className: "btn btn-sm btn-primary",
          textContent: "Use Local File",
          onclick: () => prefillServerFromCatalog(item),
        }));
        btns.push(el("button", {
          type: "button",
          className: "btn btn-sm",
          textContent: "Download by Link",
          onclick: () => {
            const target = $("dl-target");
            if (target) {
              target.scrollIntoView({ behavior: "smooth", block: "center" });
              target.focus();
            }
          },
        }));
      }

      const badgeLabel = hasPrebuilt ? "Ready to Download" : "Local File";
      const lensAccent = route.laneCls === "lane-hybrid" ? "igpu" : (route.laneCls === "lane-cpu-only" ? "cpu" : "npu");
      const cardAttrs = { className: `catalog-card ${route.laneCls}`, "data-exuvia-lens": lensAccent };
      if (cardIdx < 2) cardAttrs["data-exuvia-rain"] = "1";
      cardIdx += 1;
      grid.appendChild(el("article", cardAttrs, [
        el("div", {}, [
          el("div", { className: "catalog-top-row" }, [
            el("div", {}, [
              el("div", { className: "catalog-title", textContent: info.title }),
              el("div", { className: "catalog-family", textContent: info.subtitle }),
            ]),
            el("span", { className: `tag ${hasPrebuilt ? "status-ready" : ""}`, textContent: badgeLabel }),
          ]),
          el("div", { className: "catalog-tags" }, tags),
          el("p", { className: "catalog-notes", textContent: info.desc }),
          el("div", { className: "silicon-split" }, [
            el("div", { className: "stacked-bar", role: "img", "aria-label": `Hardware split for ${info.title}` }, splitSegs),
            el("div", { className: "stacked-legend tabular" }, splitLeg),
          ]),
        ]),
        el("div", { className: "catalog-actions" }, btns),
      ]));
    }
    if (window.__exuviaRefresh) window.__exuviaRefresh();
  }

  // =========================================================================
  // Page 3: Revised Local Models & Storage Breakdown
  // =========================================================================
  function renderModels() {
    const empty = $("models-empty");
    const wrap = $("models-table-wrap");
    const tbody = $("models-tbody");
    const pick = $("srv-model-pick");
    if (!empty || !wrap || !tbody) return;

    let totalBytes = 0;
    let xdnaBytes = 0;
    let ggufBytes = 0;
    let stBytes = 0;
    for (const m of state.models) {
      const sz = m.size_bytes || 0;
      totalBytes += sz;
      if (m.kind === "xdna") xdnaBytes += sz;
      else if (m.kind === "gguf") ggufBytes += sz;
      else stBytes += sz;
    }

    if ($("nav-models-count")) $("nav-models-count").textContent = String(state.models.length);
    if ($("kpi-cat-local")) $("kpi-cat-local").textContent = String(state.models.length);
    if ($("sidebar-models-stat")) $("sidebar-models-stat").textContent = `${state.models.length} local · ${formatBytes(totalBytes)}`;
    if ($("tile-models-value")) $("tile-models-value").textContent = `${state.models.length} items`;
    if ($("tile-models-sub")) $("tile-models-sub").textContent = `${formatBytes(totalBytes)} total in workspace`;

    // Render stepped storage allocation bar
    if ($("storage-total-label")) {
      $("storage-total-label").textContent = `${formatBytes(totalBytes)} across ${state.models.length} item(s)`;
    }
    const sBar = $("storage-bar");
    const sLeg = $("storage-legend");
    if (sBar && sLeg) {
      sBar.replaceChildren();
      sLeg.replaceChildren();
      const denom = Math.max(1, totalBytes);
      const parts = [
        [xdnaBytes, "seg-npu", "ld-npu", ".xdna", true],
        [ggufBytes, "seg-igpu", "ld-igpu", ".gguf", false],
        [stBytes, "seg-cpu", "ld-cpu", "safetensors", false],
      ];
      for (const [b, cls, lcls, name, alwaysShow] of parts) {
        if (b > 0) {
          const seg = el("div", { className: `stacked-seg ${cls}` });
          seg.style.width = `${Math.max(4, (b / denom) * 100)}%`;
          sBar.appendChild(seg);
        }
        if (alwaysShow || b > 0) {
          sLeg.appendChild(el("span", { className: `legend-dot ${lcls} tabular`, textContent: `${name} ${formatBytes(b)}` }));
        }
      }
    }

    if (pick) {
      const prev = pick.value;
      pick.replaceChildren(el("option", { value: "", textContent: "-- Pick an installed model --" }));
      const launchables = state.models.filter((m) => m.kind === "xdna" && !isSidecarModel(m));
      for (const m of launchables) {
        const lbl = ENGINE_LABELS[inferServeCmdFromModel(m)] || m.xdna_arch || "xdna";
        pick.appendChild(el("option", { value: m.path, textContent: `${m.name}  ·  ${lbl} (${formatBytes(m.size_bytes)})` }));
      }
      if (prev) pick.value = prev;
    }

    renderModelSwitcher();

    if (state.models.length === 0) {
      empty.hidden = false;
      wrap.hidden = true;
      return;
    }
    empty.hidden = true;
    wrap.hidden = false;
    tbody.replaceChildren();

    for (const m of state.models) {
      const detailParts = [];
      if (m.kind === "xdna") {
        if (m.xdna_arch) detailParts.push(`arch=${m.xdna_arch}`);
        if (m.xdna_n_tensors != null) detailParts.push(`${m.xdna_n_tensors} tensors`);
        detailParts.push(m.valid ? "FNV-1a valid" : "invalid header");
      } else if (m.kind === "safetensors") {
        if (m.safetensors_model_type) detailParts.push(`type=${m.safetensors_model_type}`);
        detailParts.push(`${m.safetensors_shards} shard(s)`);
      } else {
        detailParts.push(m.valid ? "GGUF valid" : "GGUF invalid");
      }

      const acts = [];
      if (m.kind === "xdna") {
        acts.push(el("button", {
          type: "button",
          className: "btn btn-sm",
          textContent: "Inspect",
          onclick: () => openInspectDialog(m.path),
        }));
        acts.push(el("button", {
          type: "button",
          className: "btn btn-sm btn-primary",
          textContent: "Launch",
          onclick: () => prefillServerWithModel(m),
        }));
      } else {
        acts.push(el("button", {
          type: "button",
          className: "btn btn-sm",
          textContent: "Use Weight",
          onclick: () => prefillServerWithModel(m),
        }));
      }

      tbody.appendChild(el("tr", {}, [
        el("th", { scope: "row", textContent: m.name }),
        el("td", {}, [el("span", { className: `tag ${m.kind === "xdna" ? "tag-npu" : ""}`, textContent: m.kind })]),
        el("td", { className: "tabular", textContent: formatBytes(m.size_bytes) }),
        el("td", { className: "muted", textContent: detailParts.join(" · ") }),
        el("td", {}, [el("div", { className: "btn-row" }, acts)]),
      ]));
    }
  }

  function renderJobs() {
    const activeJobs = state.jobs.filter((j) => j.state === "queued" || j.state === "running");
    const activeCount = activeJobs.length;
    if ($("tile-jobs-value")) $("tile-jobs-value").textContent = String(activeCount);
    if ($("kpi-cat-jobs")) $("kpi-cat-jobs").textContent = String(activeCount);
    if ($("tile-jobs-sub")) {
      const latest = state.jobs[0];
      $("tile-jobs-sub").textContent = latest
        ? `${latest.kind}: ${latest.label} (${latest.state})`
        : "Idle — ready to pull or serve";
    }
    if ($("jobs-badge-catalog")) $("jobs-badge-catalog").textContent = String(state.jobs.length);
    if ($("jobs-badge-models")) $("jobs-badge-models").textContent = String(state.jobs.length);
    if ($("strip-queue")) $("strip-queue").textContent = activeCount > 0 ? `${activeCount} running` : "idle";

    const pill = $("sidebar-job-pill");
    const pillTxt = $("sidebar-job-text");
    if (pill && pillTxt) {
      if (activeCount > 0) {
        const j0 = activeJobs[0];
        pill.hidden = false;
        const pct = typeof j0.pct === "number" && j0.pct >= 0 ? ` ${Math.round(j0.pct)}%` : "";
        pillTxt.textContent = `${j0.kind}: ${j0.label}${pct}`;
      } else {
        pill.hidden = true;
      }
    }

    for (const targetId of ["jobs-list-catalog", "jobs-list-models"]) {
      const container = $(targetId);
      if (!container) continue;
      container.replaceChildren();
      if (state.jobs.length === 0) {
        container.appendChild(el("div", { className: "empty-inline", textContent: "No active or recent jobs." }));
        continue;
      }
      const recent = state.jobs.slice(0, 8);
      for (const j of recent) {
        const statusClass = j.state === "succeeded" ? "status-ready"
          : (j.state === "failed" ? "status-crashed" : "status-starting");
        const children = [
          el("div", { className: "job-head" }, [
            el("span", { className: "job-title", textContent: `#${j.id} [${j.kind}] ${j.label}` }),
            el("span", { className: `status-pill ${statusClass}`, textContent: j.state }),
          ]),
        ];
        if (j.state === "running" || j.state === "queued") {
          const prog = el("progress", { className: "job-progress", max: "100" });
          if (typeof j.pct === "number" && j.pct >= 0) prog.value = j.pct;
          children.push(prog);
        }
        const metaParts = [];
        if (j.detail) metaParts.push(j.detail);
        if (j.bytes_done > 0) {
          metaParts.push(j.bytes_total ? `${formatBytes(j.bytes_done)} / ${formatBytes(j.bytes_total)}` : formatBytes(j.bytes_done));
        }
        if (j.output_path) metaParts.push(`-> ${j.output_path}`);
        if (j.error) metaParts.push(`ERROR: ${j.error}`);
        if (metaParts.length > 0) {
          children.push(el("div", { className: "job-meta tabular", textContent: metaParts.join(" · ") }));
        }
        if (Array.isArray(j.logs) && j.logs.length > 0) {
          children.push(el("pre", { className: "code-block", textContent: j.logs.slice(-4).join("\n") }));
        }
        container.appendChild(el("div", { className: "job-item" }, children));
      }
    }
  }

  // =========================================================================
  // Page 5: Hermes-Inspired Severity-Classified Log Viewer
  // =========================================================================
  function classifyLogLine(line) {
    if (/\b(ERROR|FATAL|PANIC|CRITICAL|FAILED)\b/i.test(line)) return "error";
    if (/\b(WARN|WARNING|DEGRADED)\b/i.test(line)) return "warn";
    if (/\b(DEBUG|TRACE)\b/i.test(line)) return "debug";
    return "info";
  }

  function renderLogs() {
    const pre = $("server-logs-pre");
    const hpre = $("server-health-pre");
    if (hpre) {
      hpre.textContent = state.serverHealth
        ? JSON.stringify(state.serverHealth, null, 2)
        : "No active server health payload.";
    }
    const tps = $("composer-tps");
    if (tps) {
      const dec = state.serverHealth && typeof state.serverHealth.decode_tok_s === "number"
        ? state.serverHealth.decode_tok_s : null;
      if (dec !== null) {
        tps.hidden = false;
        tps.textContent = `${dec.toFixed(1)} tok/s`;
      } else {
        tps.hidden = true;
      }
    }
    if (!pre) return;
    const filter = ($("logs-filter")?.value || "").trim().toLowerCase();
    const lvl = state.logLevelFilter;
    const matched = state.logs.filter((l) => {
      if (lvl !== "all" && classifyLogLine(l) !== lvl) return false;
      if (filter && !l.toLowerCase().includes(filter)) return false;
      return true;
    });
    pre.replaceChildren();
    if (matched.length === 0) {
      pre.appendChild(el("div", { className: "log-line log-debug", textContent: "No log lines captured yet." }));
    } else {
      for (const line of matched) {
        const kind = classifyLogLine(line);
        const cls = kind === "error" ? "log-err" : (kind === "warn" ? "log-warn" : (kind === "debug" ? "log-debug" : "log-info"));
        pre.appendChild(el("div", { className: `log-line ${cls}`, textContent: line }));
      }
    }
    if ($("logs-autoscroll")?.checked) pre.scrollTop = pre.scrollHeight;
  }

  function renderPlaygroundMode(srv) {
    const stoppedEl = $("pg-stopped-empty");
    const chatEl = $("pg-chat-mode");
    const embedEl = $("pg-embed-mode");
    const decEl = $("pg-decision-mode");
    const musicEl = $("pg-music-mode");
    const descEl = $("pg-mode-desc");
    const subbar = $("studio-subbar");
    if (!stoppedEl || !chatEl || !embedEl || !decEl || !musicEl) return;

    const cmd = srv?.cmd || "";
    const srvState = srv?.state || "stopped";
    const keepMusicError = cmd === "serve-music" && (srvState === "crashed" || srvState === "degraded" || srvState === "stopped");
    const active = Boolean(srv && srvState && (srvState === "ready" || srvState === "starting" || srvState === "degraded")) || keepMusicError;
    stoppedEl.hidden = Boolean(active);
    chatEl.hidden = true;
    embedEl.hidden = true;
    decEl.hidden = true;
    musicEl.hidden = true;

    if (!active) {
      stopMusicUiState();
      if (subbar) subbar.hidden = true;
      if (descEl) descEl.textContent = "Launch a local model to start streaming.";
      return;
    }
    if (subbar) subbar.hidden = false;

    const effectiveCmd = cmd || "serve-cascade3";
    const clearBtn = $("btn-pg-clear");
    if (clearBtn) clearBtn.hidden = (effectiveCmd === "serve-music" || effectiveCmd === "serve-embed" || effectiveCmd === "serve-decision");
    if (effectiveCmd === "serve-embed") {
      embedEl.hidden = false;
      if (descEl) descEl.textContent = `EmbeddingGemma-2 (${effectiveCmd} on :${srv.port})`;
    } else if (effectiveCmd === "serve-decision") {
      decEl.hidden = false;
      if (descEl) descEl.textContent = `Single-Pass Decision Head (${effectiveCmd} on :${srv.port})`;
    } else if (effectiveCmd === "serve-music") {
      musicEl.hidden = false;
      const studioUrl = `http://${srv.host === "0.0.0.0" ? "127.0.0.1" : (srv.host || "127.0.0.1")}:${srv.port || 9999}/`;
      if ($("music-studio-link")) $("music-studio-link").href = studioUrl;
      if (descEl) descEl.textContent = `ACE Music Studio · Zen 5 LM + Vulkan DiT/VAE on :${srv.port || 9999}`;

      const genBtn = $("btn-music-generate");
      const openLogsBtn = $("btn-music-open-logs");
      const stageBadge = $("music-stage-badge");
      const stageDetail = $("music-stage-detail");
      if (srvState === "starting") {
        if (genBtn) genBtn.disabled = true;
        if (openLogsBtn) openLogsBtn.hidden = true;
        if (stageBadge) {
          stageBadge.className = "status-pill status-starting";
          stageBadge.textContent = "starting";
        }
        const curDetail = stageDetail?.textContent?.trim() || "";
        if (stageDetail && (!curDetail || curDetail === "Enter a prompt and click Create Track." || curDetail === "Ready to compose" || curDetail === "Warm-loading…")) {
          stageDetail.textContent = "Warm-loading ACE Music engines… this takes a few seconds.";
        }
      } else if (srvState === "crashed" || srvState === "stopped" || srvState === "degraded") {
        if (genBtn) genBtn.disabled = false;
        if (openLogsBtn) openLogsBtn.hidden = false;
        if (stageBadge) {
          stageBadge.className = `status-pill ${srvState === "degraded" ? "status-starting" : "status-crashed"}`;
          stageBadge.textContent = srvState;
        }
        if (stageDetail) {
          const fallbackMsg = srvState === "degraded"
            ? "Music Studio health check degraded — check Logs if generation stalls."
            : "Music Studio exited unexpectedly.";
          const { friendly } = humanizeError(srv.last_error || fallbackMsg);
          stageDetail.textContent = friendly;
        }
      } else if (srvState === "ready") {
        if (openLogsBtn) openLogsBtn.hidden = true;
        if (!musicPollTimer) refreshMusicStudio().catch(() => {});
      }
    } else {
      chatEl.hidden = false;
      const shortModel = (srv.model || "").split(/[\\/]/).pop() || effectiveCmd;
      if (descEl) descEl.textContent = `${shortModel} · ${effectiveCmd} on :${srv.port}`;
    }
  }

  function updateServerFormFields() {
    const cmd = $("srv-cmd")?.value || "serve-cascade3";
    document.querySelectorAll("[data-engine-pick]").forEach((btn) => {
      btn.setAttribute("aria-pressed", btn.dataset.enginePick === cmd ? "true" : "false");
    });
    const portInput = $("srv-port");
    if (portInput && !portInput.dataset.userEdited && DEFAULT_PORTS[cmd]) {
      portInput.value = String(DEFAULT_PORTS[cmd]);
    }
    const needsAux = (cmd === "serve" || cmd === "serve-lfm3" || cmd === "serve-inkling2" || cmd === "serve-music");
    const needsHead = (cmd === "serve-decision");
    const needsMusic = (cmd === "serve-music");
    const usesPositionalKernels = (cmd !== "serve-cascade3" && cmd !== "serve-embed");

    if ($("srv-kernels-wrap")) $("srv-kernels-wrap").hidden = !usesPositionalKernels;
    if ($("srv-aux-wrap")) $("srv-aux-wrap").hidden = !needsAux;
    if ($("srv-head-wrap")) $("srv-head-wrap").hidden = !needsHead;
    if ($("srv-music-wrap")) $("srv-music-wrap").hidden = !needsMusic;
    renderInteropSnippet();
  }

  // =========================================================================
  // Guided Actions
  // =========================================================================
  async function triggerCatalogDownload(item, preferPrebuilt) {
    clearError();
    try {
      const res = await apiJson("/api/download", {
        method: "POST",
        body: JSON.stringify({
          source: "catalog",
          id_or_repo: item.id,
          prefer_prebuilt: Boolean(preferPrebuilt),
        }),
      });
      showToast(`Started download job #${res.job_id} for ${item.name}`);
      await refreshJobs();
    } catch (err) {
      showError(`Download failed: ${err.message}`);
    }
  }

  function prefillServerFromCatalog(item) {
    if ($("srv-cmd")) $("srv-cmd").value = item.serve_cmd;
    if ($("srv-port")) {
      delete $("srv-port").dataset.userEdited;
      $("srv-port").value = String(DEFAULT_PORTS[item.serve_cmd] || 9999);
    }
    updateServerFormFields();
    switchView("server");
  }

  function prefillServerWithModel(m) {
    if ($("srv-model-pick")) $("srv-model-pick").value = m.path;
    applyAutoDetectForModel(m);
    switchView("server");
  }

  function stopMusicUiState() {
    if (musicPollTimer) {
      clearTimeout(musicPollTimer);
      musicPollTimer = null;
    }
    lastMusicGenId = 0;
    const audio = $("music-audio-player");
    if (audio) {
      try { audio.pause(); } catch {}
    }
    if ($("btn-music-generate")) $("btn-music-generate").disabled = false;
  }

  async function stopActiveServer() {
    clearError();
    stopMusicUiState();
    try {
      await apiJson("/api/server/stop", { method: "POST", body: "{}" });
      state.liveModelMeta = null;
      state.liveModelKey = "";
      renderPlaygroundMode({ state: "stopped" });
      showToast("Model stopped — ready to launch another preset");
      await refreshSystem();
      await refreshLogs();
    } catch (err) {
      showError(`Stop server failed: ${err.message}`);
    }
  }

  async function openInspectDialog(path) {
    clearError();
    try {
      const data = await apiJson("/api/inspect", {
        method: "POST",
        body: JSON.stringify({ path }),
      });
      $("inspect-path-label").textContent = data.path || path;
      const sum = $("inspect-summary");
      sum.replaceChildren(
        el("span", { className: "badge", textContent: `v${data.version} · ${data.n_tensors} tensors` }),
        el("span", { className: `badge ${data.checksum_ok ? "status-ready" : "status-crashed"}`, textContent: data.checksum_ok ? "FNV-1a OK" : "Checksum mismatch" }),
        el("span", { className: `badge ${data.all_aligned_4k ? "status-ready" : "status-crashed"}`, textContent: data.all_aligned_4k ? "4K aligned" : "Unaligned" }),
        el("span", { className: "badge tabular", textContent: `avg cos ${Number(data.avg_cos).toFixed(5)} · min ${Number(data.min_cos).toFixed(5)}` }),
        el("span", { className: "badge tabular", textContent: `max RMSE ${Number(data.max_rmse).toFixed(5)}` }),
      );

      const tbody = $("inspect-tbody");
      tbody.replaceChildren();
      const tensors = Array.isArray(data.tensors) ? data.tensors : [];
      for (const t of tensors.slice(0, 200)) {
        const dims = Array.isArray(t.dims) ? t.dims.slice(0, t.ndims || t.dims.length).join("×") : "";
        tbody.appendChild(el("tr", {}, [
          el("th", { scope: "row", className: "mono-sm", textContent: t.name }),
          el("td", { textContent: t.dtype }),
          el("td", { className: "tabular mono-sm", textContent: dims }),
          el("td", { className: "tabular", textContent: formatBytes(t.byte_len) }),
          el("td", { textContent: t.aligned_4k ? "yes" : "no" }),
          el("td", { className: "tabular", textContent: Number(t.rmse).toFixed(5) }),
          el("td", { className: "tabular", textContent: Number(t.cos).toFixed(5) }),
        ]));
      }
      const dlg = $("inspect-dialog");
      if (dlg && typeof dlg.showModal === "function") dlg.showModal();
    } catch (err) {
      showError(`Inspect failed: ${err.message}`);
    }
  }

  // =========================================================================
  // Data Refresh Loops
  // =========================================================================
  async function refreshSystem() {
    state.system = await apiJson("/api/system");
    renderSystem();
  }
  async function refreshCatalog() {
    const data = await apiJson("/api/catalog");
    state.catalog = Array.isArray(data) ? data : (data.models || []);
    renderCatalog();
  }
  async function refreshModels() {
    const loading = $("models-loading");
    if (loading && state.models.length === 0) loading.hidden = false;
    try {
      const data = await apiJson("/api/models");
      state.models = Array.isArray(data) ? data : (data.models || []);
      renderModels();
    } finally {
      if (loading) loading.hidden = true;
    }
  }
  async function refreshJobs() {
    const data = await apiJson("/api/jobs");
    const prevRunning = state.jobs.some((j) => j.state === "running" || j.state === "queued");
    state.jobs = Array.isArray(data) ? data : (data.jobs || []);
    renderJobs();
    const nowRunning = state.jobs.some((j) => j.state === "running" || j.state === "queued");
    if (prevRunning && !nowRunning) await refreshModels();
  }
  async function refreshLogs() {
    const data = await apiJson("/api/server/logs");
    state.logs = Array.isArray(data.logs) ? data.logs : [];
    state.serverHealth = data.health || null;
    renderLogs();
  }
  async function refreshAll() {
    await Promise.all([
      refreshSystem().catch((e) => showError(e.message)),
      refreshCatalog().catch((e) => showError(e.message)),
      refreshModels().catch((e) => showError(e.message)),
      refreshJobs().catch((e) => showError(e.message)),
      refreshLogs().catch(() => {}),
    ]);
  }

  // =========================================================================
  // Chat Rendering, Streaming & Regenerate
  // =========================================================================
  function buildMetricsNodes(metrics) {
    if (!metrics) return [];
    const chips = [];
    if (typeof metrics.decodeTps === "number" && metrics.decodeTps > 0) {
      chips.push(el("span", { className: "metric-chip metric-chip-speed tabular", textContent: `${metrics.decodeTps.toFixed(1)} tok/s` }));
    }
    if (typeof metrics.prefillMs === "number" && metrics.prefillMs > 0) {
      const pfTps = (typeof metrics.prefillTps === "number" && metrics.prefillTps > 0)
        ? ` (${Math.round(metrics.prefillTps)} tok/s)`
        : "";
      chips.push(el("span", { className: "metric-chip tabular", textContent: `prefill ${Math.round(metrics.prefillMs)} ms${pfTps}` }));
    } else if (typeof metrics.ttftMs === "number" && metrics.ttftMs > 0) {
      chips.push(el("span", { className: "metric-chip tabular", textContent: `TTFT ${Math.round(metrics.ttftMs)} ms` }));
    }
    if (typeof metrics.tokens === "number" && metrics.tokens > 0) {
      chips.push(el("span", { className: "metric-chip tabular", textContent: `${metrics.tokens} tok` }));
    }
    if (metrics.dflash2) {
      const acc = typeof metrics.dflashAccepted === "number" && metrics.dflashAccepted > 0 ? ` +${metrics.dflashAccepted}` : "";
      chips.push(el("span", { className: "metric-chip metric-chip-spec tabular", textContent: `DFlash2${acc}` }));
    }
    return chips;
  }

  function buildAssistantMsgNode(content, reasoning, isLast, metrics = null) {
    const parts = splitThinkTags(content, reasoning);
    const bodyNode = el("div", { className: "chat-content" });
    if (parts.answer) renderMarkdownInto(bodyNode, parts.answer);
    else bodyNode.textContent = "…";

    const reasonBody = el("div", { className: "reasoning-body", textContent: parts.reasoning });
    const reasonBox = el("details", { className: "reasoning-box", hidden: !parts.reasoning }, [
      el("summary", { textContent: "Thought process" }),
      reasonBody,
    ]);

    const actions = [
      el("button", {
        type: "button",
        className: "msg-act-btn",
        textContent: "Copy",
        onclick: async () => {
          try { await navigator.clipboard.writeText(parts.answer || content || ""); showToast("Response copied"); } catch {}
        },
      }),
    ];
    if (isLast) {
      actions.push(el("button", {
        type: "button",
        className: "msg-act-btn",
        textContent: "Regenerate",
        onclick: () => regenerateLastReply(),
      }));
    }
    const metricsBar = el("div", { className: "chat-metrics-bar" }, buildMetricsNodes(metrics));
    actions.push(metricsBar);

    const srv = state.system?.server || {};
    const modelLabel = (srv.model || "").split(/[\\/]/).pop() || srv.cmd || "TriHelix";

    const msgEl = el("div", { className: "chat-msg chat-assistant" }, [
      el("div", { className: "chat-msg-head" }, [
        el("span", { className: "chat-avatar", textContent: "TH" }),
        el("span", { className: "chat-role", textContent: modelLabel }),
      ]),
      reasonBox,
      bodyNode,
      el("div", { className: "chat-msg-actions" }, actions),
    ]);
    return { msgEl, bodyNode, reasonBox, reasonBody, metricsBar };
  }

  function appendChatBubble(role, text, reasoning = "", isLast = false, metrics = null, scrollToBottom = true) {
    const box = $("chat-messages");
    if (!box) return null;
    const empty = box.querySelector(".chat-empty-hero");
    if (empty) empty.remove();

    if (role === "user") {
      const contentNode = el("div", { className: "chat-content", textContent: text });
      const msgEl = el("div", { className: "chat-msg chat-user" }, [
        el("div", { className: "chat-role", textContent: "You" }),
        contentNode,
      ]);
      box.appendChild(msgEl);
      if (scrollToBottom) box.scrollTop = box.scrollHeight;
      return { bodyNode: contentNode };
    }

    const built = buildAssistantMsgNode(text, reasoning, isLast, metrics);
    box.appendChild(built.msgEl);
    if (scrollToBottom) box.scrollTop = box.scrollHeight;
    return built;
  }

  function renderChatTranscript(preserveScroll = false) {
    const box = $("chat-messages");
    if (!box) return;
    box.replaceChildren();
    if (state.chatHistory.length === 0) {
      const starters = [
        ["Write Zig 0.17 HTTP parser", "Write a clean, zero-allocation Zig 0.17 function to parse an HTTP header line and explain each step."],
        ["Explain Tri-Engine routing", "Compare int4 NPU matrix execution vs Zen 5 AVX-512 VNNI for MoE routing and KV cache bandwidth."],
        ["Draft release summary", "Draft a concise release summary for a local zero-Python AI runtime that runs at 0% GPU decode."],
        ["Generate JSON schema", "Return a strict JSON schema for a task tracker with id, title, priority, and due_date."],
      ];
      box.appendChild(el("div", { className: "chat-empty-hero" }, [
        el("h2", { className: "chat-empty-heading", textContent: "Ready to stream" }),
        el("p", { className: "muted", textContent: "Enter a prompt below or choose a starter to test your active TriHelix engine." }),
        el("div", { className: "prompt-starters" }, starters.map(([label, prompt]) => el("button", {
          type: "button",
          className: "prompt-chip",
          textContent: label,
          onclick: () => { if ($("chat-input")) { $("chat-input").value = prompt; $("chat-input").focus(); } },
        }))),
      ]));
      return;
    }
    state.chatHistory.forEach((m, idx) => {
      appendChatBubble(m.role, m.content, m.reasoning || "", idx === state.chatHistory.length - 1, m.metrics || null, false);
    });
    if (!preserveScroll) box.scrollTop = box.scrollHeight;
  }

  async function regenerateLastReply() {
    if (state.chatAbort || state.chatHistory.length < 2) return;
    const last = state.chatHistory[state.chatHistory.length - 1];
    if (last.role === "assistant") state.chatHistory.pop();
    const prevUser = state.chatHistory.pop();
    if (!prevUser || prevUser.role !== "user") return;
    renderChatTranscript();
    await sendPrompt(prevUser.content);
  }

  async function sendPrompt(prompt) {
    clearError();
    const clean = (prompt || "").trim();
    if (!clean) return;
    const sysPrompt = ($("chat-system")?.value || "").trim();
    const stream = Boolean($("chat-stream")?.checked);
    const temp = Number($("chat-temp")?.value || "0.2");
    const maxTokens = Number($("chat-max-tokens")?.value || "512");

    const thread = ensureActiveThread(clean);
    const messages = [];
    if (sysPrompt) messages.push({ role: "system", content: sysPrompt });
    for (const h of state.chatHistory) messages.push({ role: h.role, content: h.content });
    messages.push({ role: "user", content: clean });

    appendChatBubble("user", clean);
    const out = appendChatBubble("assistant", "", "", true);

    const abortCtrl = new AbortController();
    state.chatAbort = abortCtrl;
    $("btn-chat-abort").hidden = false;
    $("btn-chat-send").disabled = true;

    let assistantReply = "";
    let reasoningReply = "";
    const tStart = performance.now();
    let tFirstToken = 0;
    let chunkTokens = 0;
    let serverTimings = null;
    let serverUsage = null;
    const tpsBadge = $("composer-tps");
    if (tpsBadge) {
      tpsBadge.hidden = false;
      tpsBadge.textContent = "prefilling…";
    }

    const chatBox = $("chat-messages");
    let autoScroll = true;
    const onChatScroll = () => { autoScroll = isNearBottom(chatBox); };
    if (chatBox && typeof chatBox.addEventListener === "function") {
      chatBox.addEventListener("scroll", onChatScroll, { passive: true });
    }
    const streamMd = out?.bodyNode ? createMarkdownStreamRenderer(out.bodyNode) : null;
    const thinkSplitter = createThinkStreamSplitter();
    let pendingContentDeltas = [];
    let pendingReasoningDeltas = [];
    let showingPlaceholder = true;
    let lastReasoning = "";
    const flushStreamUI = () => {
      const cBatch = pendingContentDeltas.length > 0 ? pendingContentDeltas.join("") : "";
      const rBatch = pendingReasoningDeltas.length > 0 ? pendingReasoningDeltas.join("") : "";
      pendingContentDeltas = [];
      pendingReasoningDeltas = [];
      if (cBatch || rBatch) {
        const step = thinkSplitter.push(cBatch, rBatch);
        if (step.reasoning && out?.reasonBox && out?.reasonBody) {
          out.reasonBox.hidden = false;
          if (step.reasoning !== lastReasoning) {
            out.reasonBody.textContent = step.reasoning;
            lastReasoning = step.reasoning;
          }
        }
        if (streamMd) {
          if (step.answerReset) {
            if (step.hasAnswer) {
              streamMd.reset();
              streamMd.append(step.answerDelta);
              showingPlaceholder = false;
            } else {
              streamMd.update("…");
              showingPlaceholder = true;
            }
          } else if (step.answerDelta) {
            if (showingPlaceholder) {
              streamMd.reset();
              showingPlaceholder = false;
            }
            streamMd.append(step.answerDelta);
          } else if (!step.hasAnswer && showingPlaceholder) {
            streamMd.update("…");
          }
        }
      }
      if (tpsBadge && tFirstToken) {
        const elDec = Math.max(0.05, (performance.now() - tFirstToken) / 1000);
        const liveTps = chunkTokens / elDec;
        tpsBadge.textContent = `${liveTps.toFixed(1)} tok/s · TTFT ${Math.round(tFirstToken - tStart)} ms`;
      }
      if (autoScroll && chatBox) chatBox.scrollTop = chatBox.scrollHeight;
    };
    const frameScheduler = createStreamFrameScheduler(flushStreamUI);

    try {
      const resp = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: abortCtrl.signal,
        body: JSON.stringify({ messages, stream, temperature: temp, max_tokens: maxTokens }),
      });
      if (!resp.ok) {
        const errText = await resp.text();
        throw new Error(errText || `HTTP ${resp.status}`);
      }

      const ctype = (resp.headers.get("content-type") || "").toLowerCase();
      if (stream && ctype.includes("text/event-stream") && resp.body) {
        const reader = resp.body.getReader();
        const dec = new TextDecoder();
        let buf = "";
        const consumeSseLine = (rawLine) => {
          const line = rawLine.trim();
          if (!line.startsWith("data:")) return;
          const payload = line.slice(5).trim();
          if (!payload || payload === "[DONE]") return;
          try {
            const chunk = JSON.parse(payload);
            if (chunk.timings) serverTimings = chunk.timings;
            if (chunk.usage) serverUsage = chunk.usage;
            const delta = chunk.choices?.[0]?.delta;
            if (delta?.reasoning_content || delta?.content) {
              if (!tFirstToken) tFirstToken = performance.now();
              chunkTokens += 1;
              if (delta.reasoning_content) {
                reasoningReply += delta.reasoning_content;
                pendingReasoningDeltas.push(delta.reasoning_content);
              }
              if (delta.content) {
                assistantReply += delta.content;
                pendingContentDeltas.push(delta.content);
              }
              frameScheduler.schedule();
            }
          } catch {}
        };
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buf += dec.decode(value, { stream: true });
          const lines = buf.split(/\r?\n/);
          buf = lines.pop() || "";
          for (const rawLine of lines) consumeSseLine(rawLine);
        }
        buf += dec.decode();
        if (buf) consumeSseLine(buf);
        frameScheduler.flush();
      } else {
        const data = await resp.json();
        tFirstToken = performance.now();
        if (data.timings) serverTimings = data.timings;
        if (data.usage) serverUsage = data.usage;
        assistantReply = data.choices?.[0]?.message?.content || data.choices?.[0]?.text || JSON.stringify(data, null, 2);
        reasoningReply = data.choices?.[0]?.message?.reasoning_content || "";
        const parts = splitThinkTags(assistantReply, reasoningReply);
        if (parts.reasoning && out?.reasonBox && out?.reasonBody) {
          out.reasonBox.hidden = false;
          out.reasonBody.textContent = parts.reasoning;
        }
        if (out?.bodyNode) renderMarkdownInto(out.bodyNode, parts.answer);
      }

      const tEnd = performance.now();
      const ttftMs = tFirstToken ? (tFirstToken - tStart) : (tEnd - tStart);
      const clientDecSec = Math.max(0.01, (tEnd - (tFirstToken || tStart)) / 1000);
      const finalTokens = serverUsage?.completion_tokens || chunkTokens;
      const finalMetrics = {
        decodeTps: (typeof serverTimings?.predicted_per_second === "number" && serverTimings.predicted_per_second > 0)
          ? serverTimings.predicted_per_second
          : (finalTokens > 0 ? finalTokens / clientDecSec : 0),
        prefillMs: typeof serverTimings?.prompt_ms === "number" ? serverTimings.prompt_ms : ttftMs,
        prefillTps: typeof serverTimings?.prompt_per_second === "number" ? serverTimings.prompt_per_second : 0,
        ttftMs,
        tokens: finalTokens,
        dflash2: Boolean(serverTimings?.dflash2),
        dflashAccepted: serverTimings?.dflash2_accepted || 0,
      };
      if (tpsBadge && finalMetrics.decodeTps > 0) {
        tpsBadge.hidden = false;
        tpsBadge.textContent = `${finalMetrics.decodeTps.toFixed(1)} tok/s · prefill ${Math.round(finalMetrics.prefillMs)} ms`;
      }

      state.chatHistory.push({ role: "user", content: clean });
      state.chatHistory.push({ role: "assistant", content: assistantReply, reasoning: reasoningReply, metrics: finalMetrics });
      thread.messages = state.chatHistory.map((m) => ({ ...m }));
      thread.updatedAt = Date.now();
      saveThreads();
      const savedScrollTop = (!autoScroll && chatBox) ? chatBox.scrollTop : null;
      renderChatTranscript(!autoScroll);
      if (savedScrollTop !== null && chatBox) chatBox.scrollTop = savedScrollTop;
    } catch (err) {
      frameScheduler.cancel();
      if (err.name === "AbortError") {
        const abortedParts = splitThinkTags(assistantReply, reasoningReply);
        if (abortedParts.reasoning && out?.reasonBox && out?.reasonBody) {
          out.reasonBox.hidden = false;
          out.reasonBody.textContent = abortedParts.reasoning;
        }
        if (out?.bodyNode) {
          renderMarkdownInto(out.bodyNode, abortedParts.answer || "[stream stopped]");
        }
      } else {
        if (out?.bodyNode) out.bodyNode.textContent = `[error: ${err.message}]`;
        showError(`Chat request failed: ${err.message}`);
      }
    } finally {
      frameScheduler.cancel();
      if (chatBox && typeof chatBox.removeEventListener === "function") {
        chatBox.removeEventListener("scroll", onChatScroll);
      }
      state.chatAbort = null;
      $("btn-chat-abort").hidden = true;
      $("btn-chat-send").disabled = false;
    }
  }

  async function handleChatSubmit(ev) {
    ev.preventDefault();
    const input = $("chat-input");
    const prompt = (input?.value || "").trim();
    if (!prompt) return;
    input.value = "";
    await sendPrompt(prompt);
  }

  function updateDownloadFormFields() {
    const src = $("dl-source")?.value || "hf";
    const revWrap = $("dl-rev-wrap");
    const fnWrap = $("dl-filename-wrap");
    const targetInput = $("dl-target");
    const hint = $("dl-dest-hint");
    const mdir = state.system?.models_dir || "your models folder";
    if (revWrap) revWrap.hidden = src !== "hf";
    if (fnWrap) fnWrap.hidden = src !== "url";
    if (targetInput) {
      if (src === "hf") targetInput.placeholder = "e.g. hutubros-lab/EmbeddingGemma-2-XDNA2";
      else if (src === "url") targetInput.placeholder = "https://example.com/model.xdna";
      else targetInput.placeholder = "e.g. qwen4-35b-a3b";
    }
    if (hint) {
      if (src === "hf") hint.textContent = `Saved under ${mdir}/<owner>_<repo>`;
      else if (src === "url") hint.textContent = `Saved directly inside ${mdir}/`;
      else hint.textContent = `Saved into ${mdir}/ using built-in catalog source`;
    }
  }

  function generateMusicSeed() {
    try {
      const arr = new Uint32Array(1);
      crypto.getRandomValues(arr);
      return (arr[0] % 4294967295) + 1;
    } catch {
      return Math.floor(Math.random() * 4294967295) + 1;
    }
  }

  function updateCreativityUi(val) {
    const v = Math.max(0, Math.min(100, Math.round(Number(val) || 0)));
    if ($("music-creativity-range")) $("music-creativity-range").value = String(v);
    let tier = "Balanced";
    let hint = "Balanced variety and structure";
    if (v <= 25) {
      tier = "Focused";
      hint = "Safer, sticks closely to your prompt";
    } else if (v >= 76) {
      tier = "Exploratory";
      hint = "More surprising melodies and looser rhythm";
    }
    if ($("music-creativity-label")) $("music-creativity-label").textContent = `${v}% (${tier})`;
    if ($("music-creativity-hint")) $("music-creativity-hint").textContent = hint;
    return v;
  }

  function setMusicDuration(val, notifyCap = false) {
    const raw = Number(val);
    const wasOver = Number.isFinite(raw) && raw > 240;
    const clamped = Math.max(5, Math.min(240, Math.round(Number.isFinite(raw) ? raw : 20)));
    if ($("music-duration")) $("music-duration").value = String(clamped);
    if ($("music-duration-range")) $("music-duration-range").value = String(clamped);
    if ($("music-duration-label")) {
      const mins = Math.floor(clamped / 60);
      const secs = clamped % 60;
      $("music-duration-label").textContent = mins > 0 ? `${clamped}s (${mins}m ${secs ? secs + "s" : ""})`.replace(" )", ")") : `${clamped}s`;
    }
    if (wasOver && notifyCap) showToast("Duration capped at 240s");
    return clamped;
  }

  function syncMusicVocalState(isInstrumental, opts = {}) {
    const instEl = $("music-instrumental");
    const langEl = $("music-language");
    const lyricsWrap = $("music-lyrics-wrap");
    const lyricsEl = $("music-lyrics");
    const noteEl = $("music-vocal-note");

    if (isInstrumental) {
      if (langEl && langEl.value && langEl.value !== "zxx") {
        state.musicVocalLang = langEl.value;
      }
      if (instEl) instEl.checked = true;
      if (langEl) {
        langEl.value = "zxx";
        langEl.disabled = true;
      }
      if (lyricsWrap) lyricsWrap.hidden = true;
      if (noteEl && !opts.keepNote) noteEl.hidden = true;
    } else {
      const rawCand = (opts.lang && opts.lang !== "zxx")
        ? opts.lang
        : (langEl && langEl.value && langEl.value !== "zxx" ? langEl.value : (state.musicVocalLang || "auto"));
      let nextLang = rawCand && rawCand !== "zxx" ? rawCand : "auto";
      if (langEl && !Array.from(langEl.options).some((o) => o.value === nextLang)) {
        nextLang = "auto";
      }
      state.musicVocalLang = nextLang;
      if (instEl) instEl.checked = false;
      if (langEl) {
        langEl.disabled = false;
        langEl.value = nextLang;
      }
      if (lyricsWrap) lyricsWrap.hidden = false;
      if (lyricsEl && lyricsEl.value.trim() === "[Instrumental]") {
        lyricsEl.value = "";
      }
      if (noteEl && opts.showNote) {
        noteEl.textContent = "Vocal mode enabled";
        noteEl.hidden = false;
      } else if (noteEl && !opts.keepNote) {
        noteEl.hidden = true;
      }
    }
  }

  function buildTakeMetaTokens(tk) {
    return [
      `duration=${tk.duration || 20}s`,
      `bpm=${tk.bpm || "auto"}`,
      `key=${tk.key || "auto"}`,
      `ts=${tk.timesignature || "auto"}`,
      `lang=${tk.language || "auto"}`,
      `sampler=${tk.sampler || "ab3"}`,
      `seed=${tk.seed || 2026}`,
      `creativity=${typeof tk.creativity === "number" ? tk.creativity : 60}%`,
      `elapsed=${Number(tk.elapsed_s || 0).toFixed(1)}s`,
    ];
  }

  function renderMetaTokens(container, tokens) {
    if (!container) return;
    container.replaceChildren();
    if (Array.isArray(tokens)) {
      for (const tok of tokens) {
        container.appendChild(el("span", { className: "music-meta-token", textContent: tok }));
      }
    } else if (tokens) {
      container.appendChild(el("span", { className: "music-meta-token", textContent: String(tokens) }));
    }
  }

  function loadMusicTakeSettings(tk) {
    if (!tk) return;
    const normAuto = (val) => {
      const s = String(val ?? "").trim();
      const low = s.toLowerCase();
      if (!s || low === "n/a" || low === "unknown" || low === "und") return "auto";
      return s;
    };
    const setSelectSafe = (sel, val, fallback = "auto") => {
      if (!sel) return;
      const v = String(val ?? "").trim();
      const exists = Array.from(sel.options).some((o) => o.value === v);
      sel.value = exists ? v : fallback;
    };

    if ($("music-caption") && tk.caption) $("music-caption").value = tk.caption;
    const normLang = normAuto(tk.language);
    const isInst = typeof tk.instrumental === "boolean"
      ? tk.instrumental
      : (normLang === "zxx" || (tk.lyrics || "").trim() === "[Instrumental]");
    if ($("music-lyrics") && typeof tk.lyrics === "string" && tk.lyrics.trim() !== "[Instrumental]") {
      $("music-lyrics").value = tk.lyrics;
    }
    syncMusicVocalState(isInst, { lang: normLang });
    setMusicDuration(tk.duration || 20);
    if ($("music-steps") && tk.steps) {
      setSelectSafe($("music-steps"), String(tk.steps), $("music-steps").value || "15");
    }
    if ($("music-bpm")) $("music-bpm").value = normAuto(tk.bpm);
    if ($("music-key")) $("music-key").value = normAuto(tk.keyscale ?? tk.key);
    setSelectSafe($("music-timesignature"), normAuto(tk.timesignature), "auto");
    setSelectSafe($("music-sampler"), tk.sampler || "ab3", "ab3");
    const creNum = Number(tk.creativity);
    updateCreativityUi(tk.creativity !== null && tk.creativity !== undefined && Number.isFinite(creNum) ? creNum : 60);
    if (tk.seed && $("music-seed")) {
      $("music-seed").value = String(tk.seed);
      if ($("music-seed-lock")) $("music-seed-lock").checked = true;
    }
    if ($("music-controls-drawer")) $("music-controls-drawer").open = true;
    showToast(`Loaded take #${tk.id} settings & locked seed`);
  }

  // =========================================================================
  // Event Wiring
  // =========================================================================
  function wireEvents() {
    setupTabs();
    $("btn-dismiss-error")?.addEventListener("click", clearError);
    $("btn-sidebar-open")?.addEventListener("click", toggleSidebar);
    $("btn-sidebar-close")?.addEventListener("click", toggleSidebar);
    $("sidebar-backdrop")?.addEventListener("click", closeMobileSidebar);
    $("btn-toggle-params")?.addEventListener("click", () => toggleParamsDrawer());
    $("btn-close-params")?.addEventListener("click", () => toggleParamsDrawer(false));

    $("btn-new-chat")?.addEventListener("click", () => createNewThread(true));
    $("chat-search")?.addEventListener("input", renderThreadList);
    $("catalog-search")?.addEventListener("input", renderCatalog);
    $("sidebar-job-pill")?.addEventListener("click", () => switchView("models"));

    // Model Hub Category Segmented Filter
    document.querySelectorAll("[data-cat-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.catalogCategory = btn.dataset.catFilter || "all";
        document.querySelectorAll("[data-cat-filter]").forEach((b) => {
          b.setAttribute("aria-pressed", b === btn ? "true" : "false");
        });
        renderCatalog();
      });
    });

    // Engine Deck Visual Selector
    document.querySelectorAll("[data-engine-pick]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if ($("srv-cmd")) {
          $("srv-cmd").value = btn.dataset.enginePick || "serve-cascade3";
          delete $("srv-port")?.dataset.userEdited;
          updateServerFormFields();
        }
      });
    });

    // Interop Snippet Tabs + Copy
    document.querySelectorAll("[data-interop]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.interopTab = btn.dataset.interop || "curl";
        document.querySelectorAll("[data-interop]").forEach((b) => {
          b.setAttribute("aria-pressed", b === btn ? "true" : "false");
        });
        renderInteropSnippet();
      });
    });
    $("btn-copy-snippet")?.addEventListener("click", async () => {
      const txt = $("srv-curl-example")?.textContent || "";
      try { await navigator.clipboard.writeText(txt); showToast("Snippet copied"); } catch {}
    });

    // Logs Severity Filter Bar
    document.querySelectorAll("[data-log-level]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.logLevelFilter = btn.dataset.logLevel || "all";
        document.querySelectorAll("[data-log-level]").forEach((b) => {
          b.setAttribute("aria-pressed", b === btn ? "true" : "false");
        });
        renderLogs();
      });
    });

    $("btn-model-switcher")?.addEventListener("click", (ev) => { ev.stopPropagation(); toggleModelSwitcher(); });
    $("btn-switcher-hub")?.addEventListener("click", () => switchView("catalog"));
    $("btn-switcher-engine")?.addEventListener("click", () => switchView("server"));
    $("btn-welcome-hub")?.addEventListener("click", () => switchView("catalog"));

    document.querySelectorAll("[data-prompt]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if ($("chat-input")) { $("chat-input").value = btn.dataset.prompt || ""; $("chat-input").focus(); }
      });
    });

    document.addEventListener("click", (ev) => {
      const pop = $("model-switcher-menu");
      const trig = $("btn-model-switcher");
      if (pop && !pop.hidden && !pop.contains(ev.target) && trig && !trig.contains(ev.target)) closeModelSwitcher();
    });

    document.addEventListener("keydown", (ev) => {
      const tgt = ev.target;
      const tag = (tgt && tgt.tagName) ? tgt.tagName.toLowerCase() : "";
      const typing = Boolean(tgt && tgt.isContentEditable) || tag === "input" || tag === "textarea" || tag === "select";
      if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "k") {
        ev.preventDefault();
        createNewThread(true);
      } else if (ev.key === "/" && !typing && !ev.ctrlKey && !ev.metaKey && !ev.altKey) {
        let searchEl = null;
        if (state.activeView === "catalog") searchEl = $("catalog-search");
        else if (state.activeView === "logs") searchEl = $("logs-filter");
        else if (state.activeView === "playground") {
          const cs = $("chat-search");
          if (cs && cs.offsetParent !== null) searchEl = cs;
        }
        if (searchEl && !searchEl.closest("[hidden]")) {
          ev.preventDefault();
          searchEl.focus();
        }
      } else if (ev.key === "Escape") {
        const ae = document.activeElement;
        if (ae && (ae === $("catalog-search") || ae === $("logs-filter") || ae === $("chat-search"))) {
          ae.blur();
        }
        const wasPop = $("model-switcher-menu") && !$("model-switcher-menu").hidden;
        closeModelSwitcher();
        closeMobileSidebar();
        if (wasPop) $("btn-model-switcher")?.focus();
      }
    });

    $("chat-input")?.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" && !ev.shiftKey) {
        ev.preventDefault();
        if (!$("btn-chat-send")?.disabled) $("form-chat")?.requestSubmit();
      }
    });

    $("btn-copy-url")?.addEventListener("click", async () => {
      const btn = $("btn-copy-url");
      const url = $("openai-base-url")?.textContent || "";
      try {
        await navigator.clipboard.writeText(url);
        if (btn) { btn.textContent = "Copied!"; setTimeout(() => { btn.textContent = "Copy URL"; }, 1200); }
        showToast(`Copied ${url}`);
      } catch {
        showToast(`Base URL: ${url}`);
      }
    });

    $("btn-refresh-catalog")?.addEventListener("click", () => refreshCatalog().catch((e) => showError(e.message)));
    $("btn-refresh-models")?.addEventListener("click", () => refreshModels().catch((e) => showError(e.message)));
    $("btn-empty-go-catalog")?.addEventListener("click", () => switchView("catalog"));
    $("btn-pg-go-server")?.addEventListener("click", () => switchView("server"));
    $("btn-music-open-logs")?.addEventListener("click", () => switchView("logs"));
    $("btn-refresh-logs")?.addEventListener("click", () => refreshLogs().catch((e) => showError(e.message)));
    $("logs-filter")?.addEventListener("input", renderLogs);

    $("srv-cmd")?.addEventListener("change", updateServerFormFields);
    $("srv-kernels")?.addEventListener("input", (e) => { e.target.dataset.userEdited = "1"; });
    $("srv-port")?.addEventListener("input", (e) => { e.target.dataset.userEdited = "1"; renderInteropSnippet(); });
    $("srv-model-pick")?.addEventListener("change", (e) => {
      const picked = state.models.find((m) => m.path === e.target.value);
      if (picked) applyAutoDetectForModel(picked);
      else if (e.target.value && $("srv-model")) $("srv-model").value = e.target.value;
    });

    $("btn-close-inspect")?.addEventListener("click", () => $("inspect-dialog")?.close());

    $("dl-source")?.addEventListener("change", updateDownloadFormFields);
    updateDownloadFormFields();

    $("form-download")?.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      clearError();
      const source = $("dl-source").value;
      const target = $("dl-target").value.trim();
      const rev = $("dl-rev").value.trim() || "main";
      const filename = $("dl-filename").value.trim();
      if (source === "url" && filename) {
        if (filename.includes("/") || filename.includes("\\") || filename.includes("..") || filename.includes(":")) {
          showError("Invalid Save As filename: avoid '/', '\\', '..', or ':'.");
          return;
        }
      }
      try {
        let body;
        if (source === "url") {
          body = filename ? { source: "url", url: target, filename } : { source: "url", url: target };
        } else if (source === "hf") {
          body = { source: "hf", id_or_repo: target, rev };
        } else {
          body = { source: "catalog", id_or_repo: target };
        }
        const res = await apiJson("/api/download", { method: "POST", body: JSON.stringify(body) });
        showToast(`Download job #${res.job_id} queued`);
        await refreshJobs();
      } catch (err) {
        showError(`Download failed: ${err.message}`);
      }
    });

    $("form-server-start")?.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      clearError();
      try {
        const portInput = $("srv-port");
        const payload = {
          serve_cmd: $("srv-cmd").value,
          model_path: $("srv-model").value.trim(),
          aux_path: $("srv-aux").value.trim() || "none",
          dflash_path: state.autoDflashPath || "",
          head_path: $("srv-head").value.trim(),
          dit_path: $("srv-dit").value.trim(),
          vae_path: $("srv-vae").value.trim(),
          kernels_dir: $("srv-kernels").value.trim() || "cpu",
          kernels_b16_dir: state.system?.kernels_b16_dir || "",
          host: $("srv-host").value.trim() || "127.0.0.1",
          port: Number(portInput?.value) || 9999,
          no_npu: Boolean($("srv-no-npu").checked),
          replace: true,
          auto_port: !portInput?.dataset.userEdited,
        };
        await apiJson("/api/server/start", { method: "POST", body: JSON.stringify(payload) });
        showToast(`Launching ${payload.serve_cmd} on :${payload.port}`);
        await refreshSystem();
        await refreshLogs();
      } catch (err) {
        showError(`Server launch failed: ${err.message}`);
      }
    });

    $("btn-server-stop")?.addEventListener("click", stopActiveServer);
    $("btn-pg-stop")?.addEventListener("click", stopActiveServer);
    $("btn-music-stop")?.addEventListener("click", stopActiveServer);
    $("btn-pg-switch")?.addEventListener("click", (ev) => { ev.stopPropagation(); toggleModelSwitcher(); });
    $("btn-music-switch")?.addEventListener("click", (ev) => { ev.stopPropagation(); toggleModelSwitcher(); });
    $("form-chat")?.addEventListener("submit", handleChatSubmit);
    $("btn-chat-abort")?.addEventListener("click", () => state.chatAbort?.abort());

    $("btn-pg-clear")?.addEventListener("click", () => {
      state.chatHistory = [];
      if (state.activeThreadId) {
        const t = state.threads.find((x) => x.id === state.activeThreadId);
        if (t) { t.messages = []; saveThreads(); }
      }
      renderChatTranscript();
      if ($("embed-output")) $("embed-output").textContent = "Embedding output will appear here.";
      if ($("dec-output")) $("dec-output").textContent = "Decision head output will appear here.";
    });

    $("form-embed")?.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      clearError();
      try {
        const res = await apiJson("/api/chat", {
          method: "POST",
          body: JSON.stringify({
            input: $("embed-input").value,
            prompt_name: $("embed-prompt-name").value.trim() || undefined,
            dimensions: Number($("embed-dims").value) || 768,
          }),
        });
        $("embed-output").textContent = JSON.stringify(res, null, 2);
      } catch (err) {
        showError(`Embed failed: ${err.message}`);
      }
    });

    $("form-decision")?.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      clearError();
      try {
        const questions = JSON.parse($("dec-questions").value);
        const res = await apiJson("/api/chat", {
          method: "POST",
          body: JSON.stringify({ instructions: $("dec-instructions").value, questions }),
        });
        $("dec-output").textContent = JSON.stringify(res, null, 2);
      } catch (err) {
        showError(`Decision query failed: ${err.message}`);
      }
    });

    // Built-in ACE Music Studio composer events
    const MUSIC_VIBES = {
      synthwave: { caption: "Upbeat retro synthwave with warm analog bassline, shimmering neon arpeggios, punchy 80s drums, 118 BPM", inst: true },
      cinematic: { caption: "Epic cinematic orchestral hybrid score with soaring strings, deep taiko percussion, brass swells, dramatic build", inst: true },
      lofi: { caption: "Chill lo-fi hip-hop study beat, warm Rhodes electric piano chords, soft vinyl crackle, dusty boom-bap groove, 82 BPM", inst: true },
      finnish: { caption: "Atmospheric Nordic acoustic folk melody with warm fingerpicked acoustic guitar, kantele shimmer, gentle cello, melancholic beauty", inst: true },
      rock: { caption: "Energetic modern indie vocal rock with crisp electric guitars, driving bass, tight live drums, anthemic chorus", inst: false, lang: "en", lyrics: "[Verse]\nCity lights flicker on wet midnight glass\nRunning ahead of the shadows we cast\n[Chorus]\nTurn up the sound till the morning breaks free\nNothing can stop what we are meant to be" },
      ambient: { caption: "Lush deep ambient soundscape, floating analog synth pads, subtle harmonic chimes, slow meditative texture", inst: true },
    };
    document.querySelectorAll("[data-music-vibe]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const v = MUSIC_VIBES[btn.dataset.musicVibe];
        if (!v) return;
        if ($("music-caption")) $("music-caption").value = v.caption;
        if (v.lyrics && $("music-lyrics")) $("music-lyrics").value = v.lyrics;
        syncMusicVocalState(Boolean(v.inst), { lang: v.lang });
      });
    });

    $("music-duration-range")?.addEventListener("input", (ev) => setMusicDuration(ev.target.value, false));
    $("music-duration")?.addEventListener("input", (ev) => setMusicDuration(ev.target.value, true));
    $("music-duration")?.addEventListener("change", (ev) => setMusicDuration(ev.target.value, true));
    document.querySelectorAll("[data-music-dur]").forEach((btn) => {
      btn.addEventListener("click", () => setMusicDuration(btn.dataset.musicDur, false));
    });
    setMusicDuration($("music-duration")?.value || 20, false);

    $("music-instrumental")?.addEventListener("change", (ev) => {
      syncMusicVocalState(Boolean(ev.target.checked));
    });
    $("music-language")?.addEventListener("change", (ev) => {
      const val = ev.target.value;
      if (val === "zxx") syncMusicVocalState(true);
      else syncMusicVocalState(false, { lang: val });
    });
    syncMusicVocalState(Boolean($("music-instrumental")?.checked));

    document.querySelectorAll("[data-lyric-chip]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tag = btn.dataset.lyricChip || "[Verse]";
        const wasInst = Boolean($("music-instrumental")?.checked);
        syncMusicVocalState(false, { showNote: wasInst });
        const area = $("music-lyrics");
        if (!area) return;
        const start = typeof area.selectionStart === "number" ? area.selectionStart : area.value.length;
        const end = typeof area.selectionEnd === "number" ? area.selectionEnd : start;
        const before = area.value.slice(0, start);
        const after = area.value.slice(end);
        const lead = (before.length > 0 && !before.endsWith("\n")) ? "\n" : "";
        const ins = `${lead}${tag}\n`;
        area.value = before + ins + after;
        const nextPos = before.length + ins.length;
        area.focus();
        if (typeof area.setSelectionRange === "function") area.setSelectionRange(nextPos, nextPos);
      });
    });

    $("btn-music-seed-rand")?.addEventListener("click", () => {
      const s = generateMusicSeed();
      if ($("music-seed")) $("music-seed").value = String(s);
    });
    $("music-seed")?.addEventListener("input", () => {
      if ($("music-seed-lock")) $("music-seed-lock").checked = true;
    });

    $("music-creativity-range")?.addEventListener("input", (ev) => updateCreativityUi(ev.target.value));
    updateCreativityUi($("music-creativity-range")?.value ?? 60);

    $("form-music-gen")?.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      clearError();
      const caption = ($("music-caption")?.value || "").trim();
      if (!caption) return;
      const instrumental = Boolean($("music-instrumental")?.checked);
      const lyrics = instrumental ? "[Instrumental]" : (($("music-lyrics")?.value || "").trim() || "[Instrumental]");
      const duration = setMusicDuration($("music-duration")?.value || "20", true);
      const steps = Math.max(4, Math.min(50, Math.round(Number($("music-steps")?.value || "15"))));
      const bpm = ($("music-bpm")?.value || "auto").trim() || "auto";
      const keyscale = ($("music-key")?.value || "auto").trim() || "auto";
      const timesignature = $("music-timesignature")?.value || "auto";
      const language = instrumental ? "zxx" : ($("music-language")?.value || "auto");
      const sampler = $("music-sampler")?.value || "ab3";
      const creativity = updateCreativityUi($("music-creativity-range")?.value ?? 60);

      let seed;
      const locked = Boolean($("music-seed-lock")?.checked);
      if (locked) {
        const rawSeed = Math.round(Number($("music-seed")?.value || "2026"));
        seed = Math.max(1, Math.min(4294967295, Number.isFinite(rawSeed) && rawSeed >= 1 ? rawSeed : 2026));
        if ($("music-seed")) $("music-seed").value = String(seed);
      } else {
        seed = generateMusicSeed();
        if ($("music-seed")) $("music-seed").value = String(seed);
        showToast(`Seed ${seed} (tick Lock seed to repeat)`);
      }

      if ($("btn-music-generate")) $("btn-music-generate").disabled = true;
      if ($("btn-music-open-logs")) $("btn-music-open-logs").hidden = true;
      if ($("music-info")) $("music-info").textContent = "Generating…";
      try {
        await apiJson("/api/music/generate", {
          method: "POST",
          body: JSON.stringify({
            caption,
            lyrics,
            instrumental,
            duration,
            steps,
            seed,
            sampler,
            bpm,
            keyscale,
            timesignature,
            language,
            creativity,
          }),
        });
        showToast("Track generation started!");
        startMusicPollLoop();
      } catch (err) {
        if ($("btn-music-generate")) $("btn-music-generate").disabled = false;
        showError(`Music generation failed: ${err.message}`);
      }
    });
  }

  let musicPollTimer = null;
  let lastMusicGenId = 0;

  function loadMusicAudioTake(id, title, meta) {
    const wrap = $("music-player-wrap");
    const audio = $("music-audio-player");
    const dl = $("music-download-wav");
    if (!wrap || !audio) return;
    const url = id ? `/api/music/audio?id=${id}&t=${Date.now()}` : `/api/music/audio?t=${Date.now()}`;
    wrap.hidden = false;
    if ($("music-now-title")) $("music-now-title").textContent = title || `Take #${id || 1}`;
    renderMetaTokens($("music-now-sub"), meta || ["format=48kHz WAV"]);
    if (dl) {
      dl.href = url;
      dl.download = `trihelix-take-${id || "latest"}.wav`;
    }
    audio.src = url;
    audio.load();
  }

  async function refreshMusicStudio() {
    const srv = state.system?.server || {};
    if (srv.cmd !== "serve-music") return;
    if (srv.state !== "ready") {
      renderPlaygroundMode(srv);
      return;
    }
    const [st, hist] = await Promise.all([
      apiJson("/api/music/status"),
      apiJson("/api/music/history").catch(() => []),
    ]);
    if ($("music-engine-badges")) {
      $("music-engine-badges").textContent = `LM: ${st.backend_lm || "CPU"} · DiT: ${st.backend_dit || "CPU"} · VAE: ${st.backend_vae || "CPU"}`;
    }
    const isErr = st.status === "error";
    const busy = Boolean(st.status && st.status !== "idle" && st.status !== "done" && !isErr);
    if ($("music-stage-badge")) {
      $("music-stage-badge").className = `status-pill ${isErr ? "status-crashed" : (busy ? "status-starting" : "status-ready")}`;
      $("music-stage-badge").textContent = st.status || "idle";
    }
    if ($("btn-music-generate")) $("btn-music-generate").disabled = busy;
    if ($("btn-music-open-logs")) $("btn-music-open-logs").hidden = !isErr;
    if ($("music-stage-detail")) {
      if (isErr) {
        const { friendly } = humanizeError(st.stage_detail || "Music generation failed.");
        $("music-stage-detail").textContent = friendly;
      } else {
        $("music-stage-detail").textContent = st.stage_detail || "Ready to compose";
      }
    }
    if ($("music-stage-pct")) $("music-stage-pct").textContent = `${st.stage_pct || 0}%`;
    if ($("music-progress-bar")) $("music-progress-bar").value = st.stage_pct || 0;
    if ($("music-speed-pill") && typeof st.tok_per_s === "number" && st.tok_per_s > 0) {
      $("music-speed-pill").hidden = false;
      $("music-speed-pill").textContent = `${st.tok_per_s.toFixed(1)} tok/s · ${(st.elapsed_s || 0).toFixed(1)}s`;
    }
    if ($("music-info")) {
      $("music-info").textContent = st.status === "done"
        ? `Done in ${(st.elapsed_s || 0).toFixed(1)}s (${st.music_tokens || 0} music tok)`
        : (st.stage_detail || "Ready");
    }

    const takes = Array.isArray(hist) ? hist : [];
    if (st.generation_id && st.generation_id !== lastMusicGenId && st.status === "done") {
      lastMusicGenId = st.generation_id;
      const latestTake = takes.find((t) => t.id === st.generation_id);
      const tokens = latestTake ? buildTakeMetaTokens(latestTake) : [
        `elapsed=${(st.elapsed_s || 0).toFixed(1)}s`,
        `speed=${(st.tok_per_s || 0).toFixed(1)} tok/s`,
      ];
      loadMusicAudioTake(st.generation_id, `Take #${st.generation_id}`, tokens);
    }

    if ($("music-takes-count")) $("music-takes-count").textContent = String(takes.length);
    const list = $("music-takes-list");
    if (list) {
      list.replaceChildren();
      if (takes.length === 0) {
        list.appendChild(el("div", { className: "empty-inline", textContent: "Generated tracks from this session will appear here." }));
      } else {
        for (const tk of [...takes].reverse()) {
          const tokens = buildTakeMetaTokens(tk);
          const metaEl = el("div", { className: "music-take-meta tabular" });
          renderMetaTokens(metaEl, tokens);
          const rowBtns = [
            el("button", {
              type: "button",
              className: "btn btn-sm",
              textContent: "Play",
              onclick: () => loadMusicAudioTake(tk.id, `#${tk.id} · ${tk.caption || "Track"}`, tokens),
            }),
            el("button", {
              type: "button",
              className: "btn btn-sm",
              textContent: "Load settings",
              onclick: () => loadMusicTakeSettings(tk),
            }),
          ];
          if (tk.seed) {
            rowBtns.push(el("button", {
              type: "button",
              className: "btn btn-sm",
              textContent: "Lock seed",
              onclick: async () => {
                if ($("music-seed")) $("music-seed").value = String(tk.seed);
                if ($("music-seed-lock")) $("music-seed-lock").checked = true;
                try { await navigator.clipboard.writeText(String(tk.seed)); } catch {}
                showToast(`Seed ${tk.seed} locked`);
              },
            }));
          }
          list.appendChild(el("div", { className: "music-take-row" }, [
            el("div", { className: "music-take-info" }, [
              el("span", { className: "music-take-title", textContent: `#${tk.id} · ${tk.caption || "Untitled track"}` }),
              metaEl,
            ]),
            el("div", { className: "music-take-actions" }, rowBtns),
          ]));
        }
      }
    }
    return st;
  }

  function startMusicPollLoop() {
    if (musicPollTimer) clearTimeout(musicPollTimer);
    const step = async () => {
      try {
        const st = await refreshMusicStudio();
        if (st && st.status && st.status !== "idle" && st.status !== "done" && st.status !== "error") {
          musicPollTimer = setTimeout(step, 900);
          return;
        }
      } catch {}
      musicPollTimer = null;
    };
    musicPollTimer = setTimeout(step, 700);
  }

  // =========================================================================
  // 2-Pass WebGL2 Exuvia Optical Engine (zero Three.js, 100% pure WebGL2)
  // Implements MengTo/Skills (MIT):
  //   - refract-rain-glass (IOR 1.46 curved lip refraction + RGB dispersion + press dimple)
  //   - rain-on-controls   (wet rim pearls + catchlight spray on top glass tiles)
  //   - project-scan-ui    (single-clock synchronized optical laser reveal on tab switch)
  //   - align-diagonal-guides (live responsive content-edge guide rail synchronization)
  // =========================================================================
  function initOpticalAtmosphere() {
    window.__trihelix = { ready: false, webgl: false, frames: 0, fps: 0, frameMs: 0, lensCount: 0, rainCount: 0, scanReveal: 1 };
    const canvas = $("gl-atmosphere");
    if (!canvas) return;
    const gl = canvas.getContext("webgl2", { alpha: false, antialias: false, depth: false, powerPreference: "high-performance" });
    if (!gl) return;

    const SETTLE_FAST = new URLSearchParams(window.location.search).has("settle");
    const reduced = Boolean(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);

    const QUAD_VERT = `#version 300 es
      in vec2 aPos;
      out vec2 vUv;
      void main() { vUv = aPos * 0.5 + 0.5; gl_Position = vec4(aPos, 0.0, 1.0); }
    `;

    // Pass 1: Original 5-Mode Optical Atmosphere rendered to offscreen FBO (tScene)
    // Modes (uWeather): 0=Prism (default TriHelix optics), 1=Sunny, 2=Cloudy, 3=Rain, 4=Snow
    // Themes (uTheme):  0=Obsidian, 1=Hermes Teal, 2=Nordic Frost, 3=Forge Ember, 4=Carbon, 5=Daylight
    const SCENE_FRAG = `#version 300 es
      precision highp float;
      in vec2 vUv;
      out vec4 fragColor;
      uniform float uTime, uAspect, uTheme, uWeather;

      float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123); }
      float noise(vec2 p){
        vec2 i = floor(p), f = fract(p);
        f = f * f * (3.0 - 2.0 * f);
        return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
                   mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y);
      }
      float fbm(vec2 p){
        float v = 0.0, a = 0.5;
        for (int i = 0; i < 4; i++) { v += a * noise(p); p = p * 2.03 + vec2(1.7, 9.2); a *= 0.5; }
        return v;
      }
      float bokehLayer(vec2 q, float scale, vec2 drift, float threshold) {
        vec2 g = q * scale + drift;
        vec2 cell = floor(g);
        vec2 f = fract(g) - 0.5;
        float h = hash(cell);
        if (h < threshold) return 0.0;
        vec2 off = vec2(hash(cell + 19.3) - 0.5, hash(cell + 73.1) - 0.5) * 0.56;
        float r = 0.11 + 0.17 * hash(cell + 41.7);
        float d = length(f - off);
        float disc = 1.0 - smoothstep(r * 0.65, r, d);
        float ring = exp(-pow((d - r * 0.78) / max(0.018, r * 0.16), 2.0)) * 0.55;
        return (disc * 0.55 + ring) * (0.45 + 0.55 * fract(h * 17.3));
      }
      float snowFlakes(vec2 q, float scale, float speed, float wind, float thresh) {
        vec2 p = q * scale;
        p.x -= uTime * wind + sin(p.y * 0.6 + uTime * 0.9) * 0.25;
        p.y += uTime * speed;
        vec2 cell = floor(p);
        vec2 f = fract(p) - 0.5;
        float h = hash(cell);
        if (h < thresh) return 0.0;
        vec2 j = vec2(hash(cell + 11.7) - 0.5, hash(cell + 53.9) - 0.5) * 0.55;
        float d = length(f - j);
        float rad = 0.06 + 0.10 * fract(h * 29.1);
        float core = 1.0 - smoothstep(rad * 0.35, rad, d);
        float halo = exp(-pow(d / max(0.04, rad * 1.4), 2.0)) * 0.35;
        return (core + halo) * (0.45 + 0.55 * fract(h * 13.7));
      }

      void main(){
        vec2 uv = vUv;
        vec2 q = (uv - 0.5) * vec2(uAspect, 1.0);

        vec3 baseBot = vec3(0.008, 0.013, 0.028);
        vec3 baseTop = vec3(0.022, 0.038, 0.076);
        vec3 cNpu  = vec3(0.08, 0.44, 0.56);
        vec3 cIgpu = vec3(0.42, 0.24, 0.06);
        vec3 cCpu  = vec3(0.24, 0.14, 0.46);
        vec3 ribCol = vec3(0.18, 0.34, 0.44);
        if (uTheme > 0.5 && uTheme < 1.5) {
          baseBot = vec3(0.006, 0.032, 0.034);
          baseTop = vec3(0.016, 0.082, 0.086);
          cNpu  = vec3(0.09, 0.42, 0.33);
          cIgpu = vec3(0.46, 0.36, 0.22);
          cCpu  = vec3(0.14, 0.28, 0.24);
          ribCol = vec3(0.18, 0.36, 0.32);
        } else if (uTheme > 1.5 && uTheme < 2.5) {
          baseBot = vec3(0.012, 0.024, 0.042);
          baseTop = vec3(0.032, 0.064, 0.105);
          cNpu  = vec3(0.20, 0.50, 0.72);
          cIgpu = vec3(0.32, 0.46, 0.62);
          cCpu  = vec3(0.22, 0.30, 0.54);
          ribCol = vec3(0.28, 0.46, 0.62);
        } else if (uTheme > 2.5 && uTheme < 3.5) {
          baseBot = vec3(0.026, 0.012, 0.008);
          baseTop = vec3(0.062, 0.030, 0.018);
          cNpu  = vec3(0.54, 0.28, 0.08);
          cIgpu = vec3(0.62, 0.38, 0.12);
          cCpu  = vec3(0.38, 0.14, 0.12);
          ribCol = vec3(0.48, 0.26, 0.12);
        } else if (uTheme > 3.5 && uTheme < 4.5) {
          baseBot = vec3(0.010, 0.011, 0.015);
          baseTop = vec3(0.026, 0.028, 0.036);
          cNpu  = vec3(0.18, 0.24, 0.30);
          cIgpu = vec3(0.24, 0.19, 0.12);
          cCpu  = vec3(0.20, 0.18, 0.28);
          ribCol = vec3(0.22, 0.25, 0.30);
        } else if (uTheme > 4.5) {
          baseBot = vec3(0.885, 0.915, 0.952);
          baseTop = vec3(0.955, 0.968, 0.985);
          cNpu  = vec3(-0.06, 0.03, 0.08);
          cIgpu = vec3(0.06, 0.01, -0.05);
          cCpu  = vec3(0.02, -0.03, 0.07);
          ribCol = vec3(-0.08, -0.02, 0.04);
        }

        bool isLight = (uTheme > 4.5);
        vec3 col = mix(baseBot, baseTop, smoothstep(0.0, 1.0, uv.y));
        float f1 = fbm(q * 1.65 + vec2(uTime * 0.018, uTime * 0.007));
        float f2 = fbm(q * 3.10 - vec2(uTime * 0.024, 0.38));

        // Base ambient silicon glow
        col += cNpu  * (f1 * 0.40 + f2 * 0.22) * exp(-length((uv - vec2(0.76, 0.72)) * vec2(uAspect, 1.0)) * 1.18);
        col += cCpu  * (f2 * 0.44) * exp(-length((uv - vec2(0.28, 0.24)) * vec2(uAspect, 1.0)) * 1.35);
        col += cIgpu * exp(-length((uv - vec2(0.86, 0.16)) * vec2(uAspect, 1.0)) * 2.15) * 0.48;

        // Dual high-frequency optical prism ribbons (gives every liquid-glass lip rich light to bend!)
        float rib1 = exp(-pow((q.x * 0.96 - q.y * 0.56 - 0.14) * 2.55, 2.0));
        float rib2 = exp(-pow((q.x * 0.72 + q.y * 0.68 + 0.18) * 2.85, 2.0));
        float ribWave = 0.55 + 0.45 * sin(q.y * 7.2 + q.x * 3.4 + uTime * 0.16);
        float stripes = smoothstep(0.50, 1.0, noise(vec2(q.x * 34.0, q.y * 7.5 + uTime * 0.18)));
        float fineLines = 0.5 + 0.5 * sin((q.x * 26.0 - q.y * 14.0) + f1 * 4.5 + uTime * 0.22);
        col += ribCol * rib1 * ribWave * 0.48;
        col += ribCol * stripes * rib1 * 0.40;
        col += cCpu * rib2 * (0.38 + 0.34 * fineLines) * 0.30;

        // Weather-specific optical sky elements
        if (uWeather < 0.5) {
          // 0: Original TriHelix Prism Optics — drifting multi-depth bokeh pearls
          float b1 = bokehLayer(q, 4.2, vec2(uTime * 0.020, -uTime * 0.013), 0.78);
          float b2 = bokehLayer(q, 7.6, vec2(-uTime * 0.015, uTime * 0.019), 0.82);
          if (!isLight) {
            col += mix(cNpu, vec3(0.66, 0.88, 1.0), 0.52) * b1 * 0.52;
            col += mix(cIgpu, vec3(1.0, 0.86, 0.64), 0.48) * b2 * 0.42;
          }
        } else if (uWeather < 1.5) {
          // 1: Clear / Sunny — warm solar zenith halo + diagonal god-rays + golden sun motes
          vec2 sunP = (uv - vec2(0.84, 0.86)) * vec2(uAspect, 1.0);
          float sunR = length(sunP);
          float ang = atan(sunP.y, sunP.x);
          float rays = pow(0.5 + 0.5 * sin(ang * 10.0 + f1 * 2.5 - uTime * 0.08), 8.0) * exp(-sunR * 1.45);
          vec3 gold = isLight ? vec3(0.14, 0.10, -0.02) : vec3(0.88, 0.64, 0.28);
          col += gold * (exp(-sunR * 2.2) * 0.44 + rays * 0.34);
          float motes = bokehLayer(q, 9.0, vec2(uTime * 0.014, uTime * 0.018), 0.84);
          col += (isLight ? vec3(0.10, 0.08, 0.02) : vec3(1.0, 0.88, 0.60)) * motes * 0.45;
        } else if (uWeather < 2.5) {
          // 2: Cloudy / Mist — layered drifting silver-slate volumetric cloud banks
          float cA = fbm(vec2(q.x * 1.4 - uTime * 0.032, q.y * 2.6 + 1.2));
          float cB = fbm(vec2(q.x * 2.6 - uTime * 0.052, q.y * 4.2 - 0.8));
          float cloudMask = smoothstep(0.32, 0.82, cA * 0.68 + cB * 0.32);
          vec3 cloudCol = isLight ? vec3(-0.08, -0.06, -0.04) : vec3(0.24, 0.30, 0.36);
          col += cloudCol * cloudMask * 0.55;
        } else if (uWeather < 3.5) {
          // 3: Rain — cool slate storm wash + crisp slanted optical rain streaks in depth field
          vec2 rp = vec2(q.x * 24.0 + q.y * 4.2, q.y * 3.8 + uTime * 3.6);
          vec2 rcell = floor(rp);
          vec2 rf = fract(rp);
          float rh = hash(rcell);
          float streak = step(0.84, rh) * exp(-pow((rf.x - 0.5) * 14.0, 2.0)) * smoothstep(0.0, 0.35, rf.y) * (1.0 - smoothstep(0.65, 1.0, rf.y));
          col += (isLight ? vec3(-0.08, -0.04, 0.02) : vec3(0.38, 0.58, 0.74)) * streak * 0.42;
          float b1 = bokehLayer(q, 5.0, vec2(uTime * 0.012, -uTime * 0.025), 0.82);
          if (!isLight) col += vec3(0.35, 0.58, 0.72) * b1 * 0.38;
        } else {
          // 4: Snow (render-depth-snow inspired) — 3 depth planes of windblown translucent ice crystals
          float sFar  = snowFlakes(q, 16.0, 0.28, 0.16, 0.84);
          float sMid  = snowFlakes(q, 9.5,  0.46, 0.28, 0.86);
          float sNear = snowFlakes(q, 4.8,  0.72, 0.42, 0.90);
          vec3 snowCol = isLight ? vec3(-0.04, -0.01, 0.06) : vec3(0.82, 0.92, 1.0);
          col += snowCol * (sFar * 0.35 + sMid * 0.52 + sNear * 0.65);
        }

        if (!isLight) {
          col *= 1.0 - 0.34 * smoothstep(0.55, 1.38, length(q * vec2(0.88, 1.0)) * 1.25);
        }
        col += (hash(uv * 917.0 + fract(uTime) * 11.0) - 0.5) * 0.012;
        fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
      }
    `;

    // Pass 2: Fullscreen Exuvia IOR 1.46 Liquid-Glass Optical Pass + Original Rim Caustics / Weather Rim
    const POST_FRAG = `#version 300 es
      precision highp float;
      in vec2 vUv;
      out vec4 fragColor;

      uniform sampler2D tScene;
      uniform vec2 uViewport;
      uniform float uClock, uTheme, uWeather;
      uniform int uLensCount;
      uniform vec4 uLensRects[16];
      uniform vec4 uLensMeta[16];
      uniform vec4 uContact;
      uniform vec4 uRimRects[6];
      uniform vec4 uScanBox, uScanShape;

      // Exuvia refract-rain-glass (IOR 1.46 curved lip refraction + chromatic dispersion + press dimple)
      vec2 glassRay(vec2 uv, out float face, out float returnLight, out vec2 reflectedUV, out vec2 highlights, out float accentId) {
        face = 0.0; returnLight = 0.0; reflectedUV = uv; highlights = vec2(0.0); accentId = 0.0;
        float aa = max(0.16, 0.5 * fwidth(uv.y) * uViewport.y);
        vec2 px = uv * uViewport;
        for (int i = 0; i < 16; i++) {
          if (i >= uLensCount) break;
          vec4 rect = uLensRects[i];
          vec2 halfSize = rect.zw;
          vec2 local = px - rect.xy;
          if (halfSize.x < 4.0 || halfSize.y < 4.0 || any(greaterThan(abs(local), halfSize))) continue;

          float radius = clamp(uLensMeta[i].x, 6.0, min(halfSize.x, halfSize.y));
          vec2 spine = max(halfSize - vec2(radius), vec2(0.0));
          vec2 edge = local - clamp(local, -spine, spine);
          float dist = length(edge);
          float inset = radius - dist;
          if (inset <= 0.0) continue;

          float lip = clamp(radius * 0.65, 10.0, 18.0);
          float shoulder = clamp(1.0 - inset / lip, 0.0, 1.0);

          int contactIndex = i + 1;
          vec2 lightPoint = (uContact.xy * 2.0 - 1.0) * halfSize;
          vec2 delta = local - lightPoint;
          float reach = max(radius * 1.45, min(halfSize.x, halfSize.y) * 0.55);
          float nearTouch = (uContact.z == float(contactIndex)) ? exp(-dot(delta, delta) / (reach * reach)) : 0.0;
          float press = nearTouch * uContact.w;

          vec2 outward = edge / max(dist, 0.0001);
          float slope = shoulder * shoulder * (2.30 - 1.31 * shoulder);
          vec3 normal = vec3(outward * slope, sqrt(max(0.001, 1.0 - slope * slope)));
          normal.xy = normal.xy * (1.0 - 0.23 * press) - delta / max(reach, 1.0) * 0.38 * press;
          normal = normalize(normal);

          vec3 ray = refract(vec3(0.0, 0.0, -1.0), normal, 1.0 / 1.46);
          float coverage = smoothstep(0.0, 2.0 * aa, inset);
          float thickness = lip * (2.08 + 0.41 * nearTouch - 0.33 * press);
          vec2 offset = thickness * ray.xy / max(0.15, -ray.z);

          float fresnel = 0.04 + 0.96 * pow(1.0 - normal.z, 5.0);
          float band = exp(-pow(abs(inset - 1.45) / 0.92, 2.0));
          float inner = exp(-pow(abs(inset - 3.2) / 1.55, 2.0));
          vec2 light = normalize(vec2(-0.56, 0.83) + 0.34 * nearTouch * lightPoint / max(halfSize, vec2(1.0)));
          float incidence = dot(outward, light);
          float key = pow(max(0.0, incidence), 3.0);
          float reverse = pow(max(0.0, -incidence), 5.0);

          highlights = coverage * vec2(
            band * (0.016 + 0.24 * key + 0.15 * reverse + 0.16 * nearTouch) + inner * (0.044 * reverse + 0.036 * nearTouch),
            inner * (0.02 + 0.074 * key) + band * 0.045 * (1.0 - abs(incidence))
          );
          face = coverage * smoothstep(0.3, lip * 0.50, inset);
          returnLight = coverage * shoulder * (0.10 + fresnel * 0.34 + 0.078 * band);
          reflectedUV = clamp(uv + outward * (3.0 + lip * (1.0 + shoulder)) / uViewport, 0.0, 1.0);
          accentId = uLensMeta[i].y;
          return clamp(uv + offset * coverage / uViewport, 0.0, 1.0);
        }
        return uv;
      }

      // Original TriHelix Weather-Adaptive Optical Rim Finish (Prism Caustic / Solar Glint / Cloud Frost / Rain / Snow)
      void opticalRimFinish(vec2 px, inout vec3 color) {
        bool isLight = (uTheme > 4.5);
        for (int i = 0; i < 6; i++) {
          vec4 box = uRimRects[i];
          vec2 p = px - box.xy;
          if (box.w < 4.0 || abs(p.x) > box.z + 6.0 || abs(p.y - box.w) > 12.0) continue;
          float cornerR = min(20.0, box.w);
          float span = max(0.0, box.z - cornerR);
          float run = max(0.0, abs(p.x) - span);
          float topY = (box.w - cornerR) + sqrt(max(0.0, cornerR * cornerR - run * run));
          float dy = p.y - topY;
          float edgeMask = (1.0 - smoothstep(box.z - 6.0, box.z, abs(p.x))) * exp(-dy * dy * 0.55);
          float u = p.x / max(1.0, box.z);

          if (uWeather < 0.5) {
            // Prism: silent dual-wave chromatic caustic glide along machined glass lip
            float g1 = exp(-pow((u - sin(uClock * 0.36 + float(i) * 1.1) * 0.72) * 3.6, 2.0));
            float g2 = exp(-pow((u + cos(uClock * 0.27 + float(i) * 0.8) * 0.65) * 4.4, 2.0));
            vec3 cA = (uTheme > 2.5 && uTheme < 3.5) ? vec3(1.0, 0.68, 0.28) : vec3(0.42, 0.90, 1.0);
            vec3 cB = (uTheme > 0.5 && uTheme < 1.5) ? vec3(1.0, 0.90, 0.74) : vec3(0.76, 0.60, 1.0);
            color += (cA * g1 + cB * g2 * 0.7) * edgeMask * (isLight ? 0.18 : 0.42);
          } else if (uWeather < 1.5) {
            // Sunny: warm solar specular highlight gliding across curved glass lip
            float glint = exp(-pow((u - (0.35 + 0.42 * sin(uClock * 0.30 + float(i)))) * 3.0, 2.0));
            color += vec3(1.0, 0.88, 0.62) * glint * edgeMask * (isLight ? 0.24 : 0.58);
          } else if (uWeather < 2.5) {
            // Cloudy: calm silver frosted edge sheen
            float mist = 0.55 + 0.45 * sin(u * 3.2 - uClock * 0.4 + float(i));
            color += vec3(0.76, 0.84, 0.92) * mist * edgeMask * (isLight ? 0.14 : 0.30);
          } else if (uWeather < 3.5) {
            // Rain: gentle optical condensation shimmer & spaced specular beads along the wet upper lip
            float bx = fract((p.x + float(i) * 17.0) / 26.0) - 0.5;
            float bead = exp(-bx * bx * 48.0) * exp(-pow((dy - 0.8) * 1.2, 2.0));
            float pulse = 0.55 + 0.45 * sin(uClock * 2.2 + floor(p.x / 26.0) * 3.7 + float(i));
            color += vec3(0.72, 0.92, 1.0) * (edgeMask * 0.22 + bead * pulse * 0.65) * (isLight ? 0.30 : 0.72);
          } else {
            // Snow: delicate ice-crystal frost dust & twinkling crystalline glints on the top rim
            float cx = fract((p.x + float(i) * 13.0) / 14.0) - 0.5;
            float twinkle = pow(0.5 + 0.5 * sin(uClock * 2.8 + floor(p.x / 14.0) * 5.3 + float(i)), 6.0);
            float crystal = exp(-cx * cx * 64.0) * exp(-pow((dy - 0.6) * 1.4, 2.0));
            color += vec3(0.86, 0.95, 1.0) * (edgeMask * 0.34 + crystal * twinkle * 0.85) * (isLight ? 0.26 : 0.78);
          }
        }
      }

      void main(){
        vec2 uv = vUv;
        vec2 px = uv * uViewport;
        bool isLight = (uTheme > 4.5);

        float face, rim, accentId;
        vec2 reflection, light;
        vec2 q = glassRay(uv, face, rim, reflection, light, accentId);

        vec2 d = (q - uv) * 0.125;
        vec3 rgb = vec3(
          texture(tScene, clamp(q + d, 0.0, 1.0)).r,
          texture(tScene, q).g,
          texture(tScene, clamp(q - d, 0.0, 1.0)).b
        );

        vec3 rimTint = vec3(0.42, 0.78, 0.94);
        vec3 keyTint = vec3(0.84, 0.94, 1.00);
        if (uTheme > 0.5 && uTheme < 1.5) {
          rimTint = vec3(0.28, 0.82, 0.64);
          keyTint = vec3(1.00, 0.92, 0.82);
        } else if (uTheme > 1.5 && uTheme < 2.5) {
          rimTint = vec3(0.50, 0.82, 1.00);
          keyTint = vec3(0.90, 0.96, 1.00);
        } else if (uTheme > 2.5 && uTheme < 3.5) {
          rimTint = vec3(0.98, 0.64, 0.22);
          keyTint = vec3(1.00, 0.90, 0.76);
        }
        if (accentId > 0.5 && accentId < 1.5) rimTint = vec3(0.96, 0.68, 0.24);
        else if (accentId > 1.5 && accentId < 2.5) rimTint = vec3(0.66, 0.52, 0.98);

        float rimG = clamp(rim * 4.6, 0.0, 1.0);
        rgb = mix(rgb, texture(tScene, reflection).rgb, rimG);
        if (!isLight) {
          rgb *= 1.0 - light.y * 2.45;
          rgb += light.x * keyTint * 5.8;
          rgb += rimTint * pow(clamp(rim * 3.4, 0.0, 1.0), 1.6) * 0.44;
        } else {
          rgb -= light.y * vec3(0.18, 0.22, 0.28);
          rgb += light.x * vec3(1.0) * 1.4;
          rgb += rimTint * pow(clamp(rim * 2.6, 0.0, 1.0), 1.6) * 0.18;
        }

        opticalRimFinish(px, rgb);

        if (uScanShape.x > 0.001 && uScanBox.z > 10.0) {
          float top = uScanBox.y + uScanBox.w * 0.5;
          float edge = top - uScanBox.w * uScanShape.z;
          float bx = abs(px.x - uScanBox.x) / max(1.0, uScanBox.z * 0.5);
          float maskX = 1.0 - smoothstep(0.90, 1.0, bx);
          float dy = px.y - edge;
          float beam = exp(-abs(dy) * 0.42) + 0.42 * step(0.0, dy) * exp(-dy * 0.085);
          vec3 beamCol = (uTheme > 2.5 && uTheme < 3.5) ? vec3(1.0, 0.74, 0.36) : ((uTheme > 0.5 && uTheme < 1.5) ? vec3(0.45, 0.94, 0.78) : vec3(0.48, 0.84, 1.0));
          rgb += beamCol * beam * maskX * uScanShape.x * 0.78;
          float band = step(edge, px.y) * step(px.y, top);
          rgb += beamCol * 0.14 * band * maskX * uScanShape.w * 0.30;
        }

        float grain = fract(sin(dot(px, vec2(12.9898, 78.233))) * 43758.5453);
        rgb += (grain - 0.5) * 0.014;
        fragColor = vec4(clamp(rgb, 0.0, 1.0), 1.0);
      }
    `;

    const compile = (type, src) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
        window.__trihelix.error = gl.getShaderInfoLog(s) || "shader compile error";
        return null;
      }
      return s;
    };
    const link = (vsSrc, fsSrc) => {
      const vs = compile(gl.VERTEX_SHADER, vsSrc);
      const fs = compile(gl.FRAGMENT_SHADER, fsSrc);
      if (!vs || !fs) return null;
      const p = gl.createProgram();
      gl.attachShader(p, vs);
      gl.attachShader(p, fs);
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
        window.__trihelix.error = gl.getProgramInfoLog(p) || "program link error";
        return null;
      }
      return p;
    };

    const sceneProg = link(QUAD_VERT, SCENE_FRAG);
    const postProg = link(QUAD_VERT, POST_FRAG);
    if (!sceneProg || !postProg) return;

    document.body.classList.remove("no-webgl");
    window.__trihelix.webgl = true;

    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const aScene = gl.getAttribLocation(sceneProg, "aPos");
    const aPost = gl.getAttribLocation(postProg, "aPos");
    gl.enableVertexAttribArray(aScene);
    gl.vertexAttribPointer(aScene, 2, gl.FLOAT, false, 0, 0);
    if (aPost !== aScene && aPost >= 0) {
      gl.enableVertexAttribArray(aPost);
      gl.vertexAttribPointer(aPost, 2, gl.FLOAT, false, 0, 0);
    }

    // Offscreen Render Target (FBO + linear RGBA texture)
    const fbo = gl.createFramebuffer();
    const sceneTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, sceneTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    const su = {
      time: gl.getUniformLocation(sceneProg, "uTime"),
      aspect: gl.getUniformLocation(sceneProg, "uAspect"),
      theme: gl.getUniformLocation(sceneProg, "uTheme"),
      weather: gl.getUniformLocation(sceneProg, "uWeather"),
    };
    const pu = {
      tScene: gl.getUniformLocation(postProg, "tScene"),
      viewport: gl.getUniformLocation(postProg, "uViewport"),
      clock: gl.getUniformLocation(postProg, "uClock"),
      theme: gl.getUniformLocation(postProg, "uTheme"),
      weather: gl.getUniformLocation(postProg, "uWeather"),
      lensCount: gl.getUniformLocation(postProg, "uLensCount"),
      lensRects: gl.getUniformLocation(postProg, "uLensRects"),
      lensMeta: gl.getUniformLocation(postProg, "uLensMeta"),
      contact: gl.getUniformLocation(postProg, "uContact"),
      rimRects: gl.getUniformLocation(postProg, "uRimRects"),
      scanBox: gl.getUniformLocation(postProg, "uScanBox"),
      scanShape: gl.getUniformLocation(postProg, "uScanShape"),
    };

    const MAX_LENSES = 16;
    const MAX_RAIN = 6;
    const lensRectsData = new Float32Array(MAX_LENSES * 4);
    const lensMetaData = new Float32Array(MAX_LENSES * 4);
    const rainRectsData = new Float32Array(MAX_RAIN * 4);
    const contactData = new Float32Array(4);
    const scanBoxData = new Float32Array(4);
    let activeLensEls = [];
    let lensCount = 0;
    let rainCount = 0;
    let lensesDirty = true;

    // Exuvia project-scan-ui single clock (pickerPose snappy sweep on tab change)
    const ease = (v, a, b) => {
      const x = Math.min(1, Math.max(0, (v - a) / (b - a)));
      return x * x * (3 - 2 * x);
    };
    let scanElapsed = (SETTLE_FAST || reduced) ? 2.0 : 0.0;
    let scanTargetEl = null;

    const accentCodeFor = (el) => {
      const a = el.getAttribute("data-exuvia-lens") || "";
      if (a === "igpu") return 1.0;
      if (a === "cpu") return 2.0;
      if (a === "neutral") return 3.0;
      return 0.0;
    };

    const measureGuides = () => {
      const guides = $("exuvia-guides");
      const main = $("main-content");
      if (!guides || !main) return;
      const mr = main.getBoundingClientRect();
      const vw = window.innerWidth;
      const edgeL = Math.max(10, Math.round(mr.left + 10));
      const edgeR = 10;
      const activePanel = document.querySelector(".tab-panel:not([hidden])");
      const innerEl = activePanel?.querySelector(".page-wrap") || null;
      let innerL = edgeL;
      let innerR = edgeR;
      if (innerEl) {
        const ir = innerEl.getBoundingClientRect();
        innerL = Math.max(edgeL, Math.round(ir.left + 26));
        innerR = Math.max(edgeR, Math.round(vw - ir.right + 26));
      } else {
        innerL = edgeL + 26;
        innerR = edgeR + 26;
      }
      guides.style.setProperty("--edge", `${edgeL}px`);
      guides.style.setProperty("--edge-right", `${edgeR}px`);
      guides.style.setProperty("--inner-left", `${innerL}px`);
      guides.style.setProperty("--inner-right", `${innerR}px`);
      const spanL = innerL - edgeL;
      const spanR = innerR - edgeR;
      guides.classList.toggle("narrow-span", vw <= 900 || (spanL < 16 && spanR < 16));
    };

    const measureLenses = () => {
      lensesDirty = false;
      const vw = window.innerWidth;
      const vh = window.innerHeight;
      const activePanel = document.querySelector(".tab-panel:not([hidden])");
      lensRectsData.fill(0);
      lensMetaData.fill(0);
      rainRectsData.fill(0);
      activeLensEls = [];
      lensCount = 0;
      rainCount = 0;

      if (activePanel) {
        const candidates = activePanel.querySelectorAll(
          "[data-exuvia-lens], .catalog-card, .kpi-tile, .engine-tile, .diag-card, .surface-card, .launch-bay, .rail-model-row, .composer-card"
        );
        for (const node of candidates) {
          if (lensCount >= MAX_LENSES) break;
          if (node.closest("[hidden]")) continue;
          const r = node.getBoundingClientRect();
          if (r.width < 20 || r.height < 20) continue;
          if (r.bottom < 0 || r.top > vh || r.right < 0 || r.left > vw) continue;
          const cs = window.getComputedStyle(node);
          const parsedRad = parseFloat(cs.borderTopLeftRadius);
          const rad = Number.isFinite(parsedRad) ? parsedRad : 18;
          if (rad < 6) continue;
          const cx = r.left + r.width * 0.5;
          const cy = vh - (r.top + r.height * 0.5);
          const hw = r.width * 0.5;
          const hh = r.height * 0.5;
          const idx4 = lensCount * 4;
          lensRectsData[idx4] = cx;
          lensRectsData[idx4 + 1] = cy;
          lensRectsData[idx4 + 2] = hw;
          lensRectsData[idx4 + 3] = hh;
          lensMetaData[idx4] = rad;
          lensMetaData[idx4 + 1] = accentCodeFor(node);
          activeLensEls.push(node);
          if (rainCount < MAX_RAIN && node.hasAttribute("data-exuvia-rain")) {
            const r4 = rainCount * 4;
            rainRectsData[r4] = cx;
            rainRectsData[r4 + 1] = cy;
            rainRectsData[r4 + 2] = hw;
            rainRectsData[r4 + 3] = hh;
            rainCount += 1;
          }
          lensCount += 1;
        }

        const boxEl = activePanel.querySelector(".page-wrap, .bench-grid") || activePanel;
        const br = boxEl.getBoundingClientRect();
        scanBoxData[0] = br.left + br.width * 0.5;
        scanBoxData[1] = vh - (br.top + br.height * 0.5);
        scanBoxData[2] = Math.min(br.width, vw);
        scanBoxData[3] = Math.min(br.height, vh);
        scanTargetEl = boxEl;
      }

      measureGuides();
      window.__trihelix.lensCount = lensCount;
      window.__trihelix.rainCount = rainCount;
    };

    // Delegated pointer contact & press dimpling across all active Exuvia glass cards
    const mainEl = $("main-content");
    if (mainEl) {
      const updateContact = (ev, pressWeight) => {
        const hit = ev.target && ev.target.closest
          ? ev.target.closest("[data-exuvia-lens], .catalog-card, .kpi-tile, .engine-tile, .diag-card, .surface-card, .launch-bay, .rail-model-row, .composer-card")
          : null;
        if (!hit) { contactData[2] = 0; contactData[3] = 0; return; }
        const idx = activeLensEls.indexOf(hit);
        if (idx < 0) { contactData[2] = 0; contactData[3] = 0; return; }
        const r = hit.getBoundingClientRect();
        contactData[0] = Math.max(0, Math.min(1, (ev.clientX - r.left) / Math.max(1, r.width)));
        contactData[1] = Math.max(0, Math.min(1, 1 - (ev.clientY - r.top) / Math.max(1, r.height)));
        contactData[2] = idx + 1;
        contactData[3] = pressWeight;
      };
      mainEl.addEventListener("pointermove", (ev) => updateContact(ev, ev.buttons ? 1.0 : 0.0), { passive: true });
      mainEl.addEventListener("pointerdown", (ev) => updateContact(ev, 1.0), { passive: true });
      ["pointerup", "pointerleave", "pointercancel"].forEach((evt) => {
        mainEl.addEventListener(evt, () => { contactData[2] = 0; contactData[3] = 0; }, { passive: true });
      });
    }

    // Re-measure lenses cleanly on scroll across every scrollable pane
    document.querySelectorAll(".scroll-panel, .welcome-stage").forEach((sp) => {
      sp.addEventListener("scroll", () => { lensesDirty = true; }, { passive: true });
    });

    window.__exuviaRefresh = () => { lensesDirty = true; };
    window.__exuviaTriggerScan = () => {
      if (scanTargetEl) {
        scanTargetEl.classList.remove("scan-reveal-active");
        scanTargetEl.style.removeProperty("--reveal");
      }
      scanElapsed = (SETTLE_FAST || reduced) ? 2.0 : 0.0;
      lensesDirty = true;
    };

    const themeCode = () => {
      const th = document.documentElement.getAttribute("data-theme");
      if (th === "hermes") return 1.0;
      if (th === "nordic") return 2.0;
      if (th === "ember") return 3.0;
      if (th === "carbon") return 4.0;
      if (th === "daylight") return 5.0;
      return 0.0;
    };

    const weatherCode = () => {
      const m = document.documentElement.getAttribute("data-atmo");
      if (m === "sunny") return 1.0;
      if (m === "cloudy") return 2.0;
      if (m === "rain") return 3.0;
      if (m === "snow") return 4.0;
      return 0.0;
    };

    let rtW = 2;
    let rtH = 2;
    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      rtW = Math.max(2, Math.floor(window.innerWidth * dpr));
      rtH = Math.max(2, Math.floor(window.innerHeight * dpr));
      canvas.width = rtW;
      canvas.height = rtH;
      gl.bindTexture(gl.TEXTURE_2D, sceneTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, rtW, rtH, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, sceneTex, 0);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      lensesDirty = true;
    };
    window.addEventListener("resize", resize);
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => { lensesDirty = true; });
    resize();

    let t = 0;
    let last = performance.now();
    let fpsT = 0;
    let fpsN = 0;
    let rafId = 0;
    let active = document.documentElement.getAttribute("data-atmo") !== "clean";

    const draw = (now) => {
      rafId = 0;
      if (!active) return;
      const t0 = performance.now();
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      if (!reduced && !document.hidden) {
        t += dt;
        if (scanElapsed < 1.35) scanElapsed += dt;
      }
      if (lensesDirty) measureLenses();

      const th = themeCode();
      const reveal = (SETTLE_FAST || reduced) ? 1.0 : ease(scanElapsed, 0.10, 0.78);
      const beam = (SETTLE_FAST || reduced) ? 0.0 : ease(scanElapsed, 0.04, 0.18) * (1.0 - ease(scanElapsed, 0.64, 0.80));
      const scanW = (SETTLE_FAST || reduced) ? 0.0 : ease(scanElapsed, 0.04, 0.22);
      const scanAlpha = (SETTLE_FAST || reduced) ? 0.0 : ease(scanElapsed, 0.04, 0.18) * (1.0 - ease(scanElapsed, 0.72, 0.96));

      if (scanTargetEl) {
        if (reveal < 0.999) {
          scanTargetEl.classList.add("scan-reveal-active");
          scanTargetEl.style.setProperty("--reveal", reveal.toFixed(4));
        } else {
          scanTargetEl.classList.remove("scan-reveal-active");
          scanTargetEl.style.removeProperty("--reveal");
        }
      }

      // Pass 1: Render on-demand weather atmosphere to offscreen FBO
      const wm = weatherCode();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.viewport(0, 0, rtW, rtH);
      gl.useProgram(sceneProg);
      gl.bindVertexArray(vao);
      gl.uniform1f(su.time, t);
      gl.uniform1f(su.aspect, window.innerWidth / Math.max(1, window.innerHeight));
      gl.uniform1f(su.theme, th);
      gl.uniform1f(su.weather, wm);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      // Pass 2: Fullscreen Exuvia optical refraction + weather-adaptive rim finish + scan pass
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, rtW, rtH);
      gl.useProgram(postProg);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, sceneTex);
      gl.uniform1i(pu.tScene, 0);
      gl.uniform2f(pu.viewport, window.innerWidth, window.innerHeight);
      gl.uniform1f(pu.clock, t);
      gl.uniform1f(pu.theme, th);
      gl.uniform1f(pu.weather, wm);
      gl.uniform1i(pu.lensCount, lensCount);
      gl.uniform4fv(pu.lensRects, lensRectsData);
      gl.uniform4fv(pu.lensMeta, lensMetaData);
      gl.uniform4fv(pu.contact, contactData);
      gl.uniform4fv(pu.rimRects, rainRectsData);
      gl.uniform4fv(pu.scanBox, scanBoxData);
      gl.uniform4f(pu.scanShape, beam, scanW, reveal, scanAlpha);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      fpsN += 1;
      fpsT += dt;
      if (fpsT >= 1.0) {
        window.__trihelix.fps = Math.round(fpsN / fpsT);
        fpsN = 0;
        fpsT = 0;
      }
      window.__trihelix.frameMs = Math.round((window.__trihelix.frameMs || 0) * 0.85 + (performance.now() - t0) * 0.15);
      window.__trihelix.frames += 1;
      window.__trihelix.scanReveal = Number(reveal.toFixed(3));
      if (!window.__trihelix.ready && window.__trihelix.frames > 2) window.__trihelix.ready = true;

      if (!reduced && active) rafId = requestAnimationFrame(draw);
    };

    window.__exuviaSetActive = (on) => {
      active = Boolean(on);
      if (!active) {
        if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
        if (scanTargetEl) {
          scanTargetEl.classList.remove("scan-reveal-active");
          scanTargetEl.style.removeProperty("--reveal");
        }
        window.__trihelix.fps = 0;
        measureGuides();
      } else {
        lensesDirty = true;
        last = performance.now();
        if (!rafId) rafId = requestAnimationFrame(draw);
      }
    };
    window.__exuviaRefresh = () => {
      lensesDirty = true;
      if (!active) measureGuides();
    };
    window.__exuviaTriggerScan = () => {
      if (scanTargetEl) {
        scanTargetEl.classList.remove("scan-reveal-active");
        scanTargetEl.style.removeProperty("--reveal");
      }
      if (!active) { measureGuides(); return; }
      scanElapsed = (SETTLE_FAST || reduced) ? 2.0 : 0.0;
      lensesDirty = true;
    };

    measureGuides();
    window.__trihelix.ready = true;
    if (active) rafId = requestAnimationFrame(draw);
  }

  // =========================================================================
  // Physical Braided Three-Strand Helix Renderer (Idle Bench Stage)
  // =========================================================================
  function initAmbientLoom() {
    const canvas = $("ambient-loom");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let w = 0;
    let h = 0;
    let phase = 0;
    let lastTs = performance.now();
    let rafId = 0;

    const resize = () => {
      const r = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      w = Math.max(1, r.width);
      h = Math.max(1, r.height);
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      drawFrame(performance.now(), true);
    };
    window.addEventListener("resize", resize);

    const strands = [
      { key: "npu", rgb: "6, 182, 212", phaseOff: 0 },
      { key: "igpu", rgb: "245, 158, 11", phaseOff: (Math.PI * 2) / 3 },
      { key: "cpu", rgb: "139, 92, 246", phaseOff: (Math.PI * 4) / 3 },
    ];

    function drawFrame(now, forceStatic = false) {
      const dt = Math.min(0.05, (now - lastTs) / 1000);
      lastTs = now;
      if (!reduced && !forceStatic) {
        const running = state.jobs.some((j) => j.state === "running");
        phase += dt * (running ? 1.15 : 0.42);
      }
      if (w < 2 || h < 2) return;

      const th = document.documentElement.getAttribute("data-theme");
      const isLight = th === "daylight";
      const bgFill = isLight ? "#F1F4F8" : (th === "hermes" ? "#041617" : "#050914");
      const npuReady = Boolean(state.system?.npu?.ok);

      ctx.clearRect(0, 0, w, h);

      ctx.strokeStyle = isLight ? "rgba(15, 23, 42, 0.06)" : "rgba(255, 255, 255, 0.05)";
      ctx.lineWidth = 1;
      for (let gx = 44; gx < w; gx += 44) {
        ctx.beginPath();
        ctx.moveTo(gx + 0.5, 0);
        ctx.lineTo(gx + 0.5, h);
        ctx.stroke();
      }

      const cy = Math.min(58, h * 0.23);
      const ampY = Math.min(32, h * 0.13);
      const turns = 2.8;
      const segs = 120;
      const segments = [];

      for (let i = 0; i < segs; i++) {
        const t0 = i / segs;
        const t1 = (i + 1) / segs;
        const x0 = t0 * w;
        const x1 = t1 * w;
        const env = Math.sin(Math.min(1, Math.max(0, (t0 + t1) * 0.5)) * Math.PI);
        for (let s = 0; s < strands.length; s++) {
          const st = strands[s];
          const a0 = t0 * Math.PI * 2 * turns + phase + st.phaseOff;
          const a1 = t1 * Math.PI * 2 * turns + phase + st.phaseOff;
          const am = (a0 + a1) * 0.5;
          const y0 = cy + Math.sin(a0) * ampY * (0.55 + 0.45 * env);
          const y1 = cy + Math.sin(a1) * ampY * (0.55 + 0.45 * env);
          const z = Math.cos(am);
          segments.push({ x0, y0, x1, y1, z, s, dashed: st.key === "npu" && !npuReady });
        }
      }

      segments.sort((a, b) => a.z - b.z);

      for (let i = 0; i < segments.length; i++) {
        const seg = segments[i];
        const st = strands[seg.s];
        const depth01 = (seg.z + 1) * 0.5;
        const width = 2.0 + depth01 * 2.9;
        const alpha = (isLight ? 0.32 : 0.30) + depth01 * (isLight ? 0.58 : 0.66);

        if (!seg.dashed && depth01 > 0.42) {
          ctx.save();
          ctx.beginPath();
          ctx.moveTo(seg.x0, seg.y0);
          ctx.lineTo(seg.x1, seg.y1);
          ctx.strokeStyle = bgFill;
          ctx.lineWidth = width + 3.2;
          ctx.lineCap = "round";
          ctx.stroke();
          ctx.restore();
        }

        ctx.save();
        ctx.beginPath();
        ctx.moveTo(seg.x0, seg.y0);
        ctx.lineTo(seg.x1, seg.y1);
        if (seg.dashed) ctx.setLineDash([5, 5]);
        ctx.strokeStyle = `rgba(${st.rgb}, ${seg.dashed ? alpha * 0.62 : alpha})`;
        ctx.lineWidth = width;
        ctx.lineCap = "round";
        ctx.stroke();

        if (!seg.dashed && depth01 > 0.58) {
          ctx.beginPath();
          ctx.moveTo(seg.x0, seg.y0 - 0.6);
          ctx.lineTo(seg.x1, seg.y1 - 0.6);
          ctx.strokeStyle = `rgba(255, 255, 255, ${(depth01 - 0.52) * 0.88})`;
          ctx.lineWidth = 1;
          ctx.stroke();
        }
        ctx.restore();
      }
    }

    function loop(now) {
      rafId = 0;
      const engaged = $("pg-stopped-empty")?.hidden || state.activeView !== "playground";
      if (document.hidden || reduced || engaged) return;
      drawFrame(now, false);
      rafId = requestAnimationFrame(loop);
    }

    function startIfVisible() {
      if (reduced || document.hidden || rafId) return;
      if ($("pg-stopped-empty")?.hidden || state.activeView !== "playground") return;
      lastTs = performance.now();
      rafId = requestAnimationFrame(loop);
    }

    document.addEventListener("visibilitychange", () => { if (!document.hidden) startIfVisible(); });
    resize();
    if (!reduced) startIfVisible();
  }

  document.addEventListener("DOMContentLoaded", () => {
    initTheme();
    initOpticalAtmosphere();
    initAmbientLoom();
    updateServerFormFields();
    wireEvents();
    loadThreads();
    refreshAll();
    const isSettle = new URLSearchParams(window.location.search).has("settle");
    if (!isSettle) {
      const schedulePoll = () => {
        const busy = state.jobs.some((j) => j.state === "running" || j.state === "queued")
          || (state.system?.server?.state === "starting")
          || state.activeView === "logs";
        state.pollTimer = setTimeout(async () => {
          await refreshSystem().catch(() => {});
          await refreshJobs().catch(() => {});
          if (state.activeView === "logs" || state.system?.server?.state === "ready") {
            await refreshLogs().catch(() => {});
          }
          schedulePoll();
        }, busy ? 2000 : 8000);
      };
      schedulePoll();
    }
  });
})();
