"use strict";

(() => {
  const STORAGE_THREADS_KEY = "trihelix_studio_threads_v1";
  const STORAGE_THEME_KEY = "trihelix_studio_theme_v1";

  const DEFAULT_PORTS = {
    "serve": 8080,
    "serve-inkling2": 8080,
    "serve-hymt": 8082,
    "serve-decision": 8082,
    "serve-cascade3": 8085,
    "serve-embed": 8086,
    "serve-music": 8099,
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

  function showError(msg) {
    const banner = $("banner-error");
    const txt = $("banner-error-text");
    if (!banner || !txt) return;
    txt.textContent = msg;
    banner.hidden = false;
  }

  function clearError() {
    const banner = $("banner-error");
    if (banner) banner.hidden = true;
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
  // Themes (Obsidian / Carbon / Daylight)
  // =========================================================================
  function applyTheme(theme) {
    const valid = theme === "carbon" || theme === "daylight" ? theme : "obsidian";
    document.documentElement.setAttribute("data-theme", valid);
    try { localStorage.setItem(STORAGE_THEME_KEY, valid); } catch {}
    document.querySelectorAll("[data-theme-pick]").forEach((btn) => {
      btn.setAttribute("aria-pressed", btn.dataset.themePick === valid ? "true" : "false");
    });
    const labels = { obsidian: "Obsidian", carbon: "Carbon", daylight: "Daylight" };
    if ($("active-theme-label")) $("active-theme-label").textContent = labels[valid];
  }

  function initTheme() {
    let saved = "obsidian";
    try { saved = localStorage.getItem(STORAGE_THEME_KEY) || "obsidian"; } catch {}
    applyTheme(saved);
    document.querySelectorAll("[data-theme-pick]").forEach((btn) => {
      btn.addEventListener("click", () => applyTheme(btn.dataset.themePick));
    });
  }

  // =========================================================================
  // Safe Zero-Dependency Markdown + <think> Reasoning Renderer
  // =========================================================================
  function appendInlineMarkdown(parent, text) {
    const re = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*)/g;
    let last = 0;
    let m;
    while ((m = re.exec(text)) !== null) {
      if (m.index > last) parent.appendChild(document.createTextNode(text.slice(last, m.index)));
      const tok = m[0];
      if (tok.startsWith("`")) {
        parent.appendChild(el("code", { textContent: tok.slice(1, -1) }));
      } else if (tok.startsWith("**")) {
        parent.appendChild(el("strong", { textContent: tok.slice(2, -2) }));
      } else if (tok.startsWith("*")) {
        parent.appendChild(el("em", { textContent: tok.slice(1, -1) }));
      }
      last = m.index + tok.length;
    }
    if (last < text.length) parent.appendChild(document.createTextNode(text.slice(last)));
  }

  function renderMarkdownInto(container, rawText) {
    container.replaceChildren();
    container.classList.add("md-body");
    const lines = String(rawText || "").replace(/\r\n/g, "\n").split("\n");
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      if (line.trim().startsWith("```")) {
        const lang = line.trim().slice(3).trim() || "text";
        const codeLines = [];
        i += 1;
        while (i < lines.length && !lines[i].trim().startsWith("```")) {
          codeLines.push(lines[i]);
          i += 1;
        }
        if (i < lines.length) i += 1;
        const codeStr = codeLines.join("\n");
        const copyBtn = el("button", {
          type: "button",
          className: "md-copy-btn",
          textContent: "Copy",
          onclick: async () => {
            try {
              await navigator.clipboard.writeText(codeStr);
              copyBtn.textContent = "Copied";
              setTimeout(() => { copyBtn.textContent = "Copy"; }, 1600);
            } catch {
              showToast("Copy unavailable in this browser context");
            }
          },
        });
        container.appendChild(el("div", { className: "md-code-wrap" }, [
          el("div", { className: "md-code-head" }, [
            el("span", { textContent: lang }),
            copyBtn,
          ]),
          el("pre", { className: "md-code-pre" }, [el("code", { textContent: codeStr })]),
        ]));
        continue;
      }

      const hMatch = line.match(/^(#{1,4})\s+(.+)$/);
      if (hMatch) {
        const h = el(`h${hMatch[1].length}`);
        appendInlineMarkdown(h, hMatch[2]);
        container.appendChild(h);
        i += 1;
        continue;
      }

      if (/^\s*[-*]\s+/.test(line)) {
        const ul = el("ul");
        while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
          const li = el("li");
          appendInlineMarkdown(li, lines[i].replace(/^\s*[-*]\s+/, ""));
          ul.appendChild(li);
          i += 1;
        }
        container.appendChild(ul);
        continue;
      }

      if (/^\s*\d+\.\s+/.test(line)) {
        const ol = el("ol");
        while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
          const li = el("li");
          appendInlineMarkdown(li, lines[i].replace(/^\s*\d+\.\s+/, ""));
          ol.appendChild(li);
          i += 1;
        }
        container.appendChild(ol);
        continue;
      }

      if (line.trim().startsWith(">")) {
        const bq = el("blockquote");
        const qLines = [];
        while (i < lines.length && lines[i].trim().startsWith(">")) {
          qLines.push(lines[i].replace(/^\s*>\s?/, ""));
          i += 1;
        }
        appendInlineMarkdown(bq, qLines.join("\n"));
        container.appendChild(bq);
        continue;
      }

      if (!line.trim()) {
        i += 1;
        continue;
      }

      const pLines = [];
      while (
        i < lines.length &&
        lines[i].trim() &&
        !lines[i].trim().startsWith("```") &&
        !/^(#{1,4})\s+/.test(lines[i]) &&
        !/^\s*[-*]\s+/.test(lines[i]) &&
        !/^\s*\d+\.\s+/.test(lines[i]) &&
        !lines[i].trim().startsWith(">")
      ) {
        pLines.push(lines[i]);
        i += 1;
      }
      const p = el("p");
      appendInlineMarkdown(p, pLines.join("\n"));
      container.appendChild(p);
    }
  }

  function splitThinkTags(text, explicitReasoning = "") {
    let reasoning = explicitReasoning || "";
    let answer = String(text || "");
    const m = answer.match(/<think>([\s\S]*?)(?:<\/think>|$)/i);
    if (m) {
      reasoning = reasoning ? `${reasoning}\n${m[1].trim()}` : m[1].trim();
      answer = answer.replace(/<think>[\s\S]*?(?:<\/think>|$)/i, "").trim();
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
    if (state.threads.length > 0) {
      selectThread(state.threads[0].id, false);
    }
    renderThreadList();
  }

  function saveThreads() {
    try {
      localStorage.setItem(STORAGE_THREADS_KEY, JSON.stringify(state.threads.slice(0, 40)));
    } catch {}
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
        textContent: q ? "No matching chats." : "Your local conversations appear here.",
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
  // Tabs & Layout Drawers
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
    if ($("main-content")) {
      $("main-content").classList.toggle("chat-engaged", state.chatHistory.length > 0 || state.activeView !== "playground");
    }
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
    if (window.innerWidth <= 860) {
      const open = shell.classList.toggle("sidebar-open");
      if (backdrop) backdrop.hidden = !open;
    } else {
      shell.classList.toggle("sidebar-collapsed");
    }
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
  // System, Model Switcher & Hardware Renderers
  // =========================================================================
  function inferServeCmdFromModel(m) {
    const arch = (m.xdna_arch || m.name || "").toLowerCase();
    if (arch.includes("embed")) return "serve-embed";
    if (arch.includes("cascade")) return "serve-cascade3";
    if (arch.includes("inkling")) return "serve-inkling2";
    if (arch.includes("hymt") || arch.includes("hy_mt")) return "serve-hymt";
    if (arch.includes("clef") || arch.includes("kev")) return "serve-decision";
    if (arch.includes("ace")) return "serve-music";
    if (arch.includes("qwen4")) return "serve";
    return "serve-cascade3";
  }

  async function quickLaunchModel(m) {
    clearError();
    closeModelSwitcher();
    const cmd = inferServeCmdFromModel(m);
    const port = DEFAULT_PORTS[cmd] || 8085;
    try {
      await apiJson("/api/server/start", {
        method: "POST",
        body: JSON.stringify({
          serve_cmd: cmd,
          model_path: m.path,
          aux_path: "none",
          kernels_dir: state.system?.kernels_dir || "cpu",
          host: "127.0.0.1",
          port,
          no_npu: false,
        }),
      });
      showToast(`Launching ${m.name} (${cmd} on :${port})`);
      await refreshSystem();
      await refreshLogs();
      switchView("playground");
    } catch (err) {
      showError(`Quick launch failed: ${err.message}`);
    }
  }

  function renderModelSwitcher() {
    const list = $("switcher-list");
    const quickWrap = $("welcome-quick-models");
    const xdnaModels = state.models.filter((m) => m.kind === "xdna");
    const srv = state.system?.server || {};
    const running = srv.state && srv.state !== "stopped" && srv.state !== "crashed";

    if (list) {
      list.replaceChildren();
      if (running) {
        const activeName = (srv.model || "").split(/[\\/]/).pop() || srv.cmd || "Active server";
        list.appendChild(el("div", { className: "switcher-row" }, [
          el("div", { className: "switcher-row-info" }, [
            el("span", { className: "switcher-row-name", textContent: activeName }),
            el("span", { className: "switcher-row-meta", textContent: `${srv.cmd} · :${srv.port} · ${srv.state}` }),
          ]),
          el("button", {
            type: "button",
            className: "btn btn-sm btn-danger",
            textContent: "Stop",
            onclick: async () => {
              closeModelSwitcher();
              await stopActiveServer();
            },
          }),
        ]));
      }
      if (xdnaModels.length === 0) {
        list.appendChild(el("div", {
          className: "empty-inline",
          textContent: "No local .xdna checkpoints scanned yet. Pull one from Model Hub.",
        }));
      } else {
        for (const m of xdnaModels.slice(0, 8)) {
          const isCurrent = running && srv.model === m.path;
          list.appendChild(el("div", { className: "switcher-row" }, [
            el("div", { className: "switcher-row-info" }, [
              el("span", { className: "switcher-row-name", textContent: m.name }),
              el("span", { className: "switcher-row-meta", textContent: `${m.xdna_arch || "xdna"} · ${formatBytes(m.size_bytes)}` }),
            ]),
            el("button", {
              type: "button",
              className: isCurrent ? "btn btn-sm" : "btn btn-sm btn-primary",
              textContent: isCurrent ? "Active" : "Launch",
              disabled: isCurrent,
              onclick: () => quickLaunchModel(m),
            }),
          ]));
        }
      }
    }

    if (quickWrap) {
      quickWrap.replaceChildren();
      let count = 0;
      for (const m of xdnaModels.slice(0, 6)) {
        count += 1;
        quickWrap.appendChild(el("div", { className: "rail-model-row", role: "listitem" }, [
          el("div", { className: "rail-model-info" }, [
            el("span", { className: "rail-model-name", textContent: m.name }),
            el("span", { className: "rail-model-meta tabular", textContent: `${m.xdna_arch || "xdna"} · ${formatBytes(m.size_bytes)} · ready` }),
          ]),
          el("button", {
            type: "button",
            className: "btn btn-sm btn-primary",
            textContent: "Launch",
            onclick: () => quickLaunchModel(m),
          }),
        ]));
      }
      if (count < 6) {
        const remaining = 6 - count;
        for (const item of state.catalog.slice(0, remaining)) {
          quickWrap.appendChild(el("div", { className: "rail-model-row", role: "listitem" }, [
            el("div", { className: "rail-model-info" }, [
              el("span", { className: "rail-model-name", textContent: item.name }),
              el("span", { className: "rail-model-meta tabular", textContent: `${item.serve_cmd}:${item.default_port} · not local` }),
            ]),
            el("button", {
              type: "button",
              className: "btn btn-sm",
              textContent: "Pull",
              onclick: () => switchView("catalog"),
            }),
          ]));
        }
      }
      if ($("welcome-local-summary")) {
        $("welcome-local-summary").textContent = xdnaModels.length > 0
          ? `${xdnaModels.length} local .xdna ready`
          : `${state.catalog.length} catalog families · pull to begin`;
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
    }
    if ($("pill-cpu")) {
      $("pill-cpu").textContent = `${cpuThreads}T`;
    }
    if ($("hdr-version")) $("hdr-version").textContent = `v${sys.version || "1.0.0"}`;
    if ($("bench-rev")) $("bench-rev").textContent = `REV ${sys.version || "1.0.0"}`;
    if ($("lane-os-tag")) $("lane-os-tag").textContent = `${sys.os}/${sys.arch}`;
    if ($("lane-npu-badge")) $("lane-npu-badge").textContent = npuOk ? "active" : "fallback";
    if ($("lane-npu-val")) $("lane-npu-val").textContent = npuOk ? `${npuCount} XDNA 2 Device` : "CPU / iGPU Fallback";
    if ($("lane-npu-sub")) $("lane-npu-sub").textContent = npuOk ? `HRX ABI ${sys.npu.abi || "ready"}` : (sys.npu?.hint || "No NPU device bound");
    if ($("lane-npu-bar")) $("lane-npu-bar").style.width = npuOk ? "88%" : "18%";
    if ($("lane-cpu-val")) $("lane-cpu-val").textContent = `${cpuThreads} Threads`;
    if ($("lane-cpu-bar")) $("lane-cpu-bar").style.width = "76%";

    const srv = sys.server || {};
    const srvState = srv.state || "stopped";
    if ($("pill-server")) {
      $("pill-server").className = `status-pill status-${srvState}`;
      $("pill-server").textContent = srvState === "stopped"
        ? "stopped"
        : `${srvState} :${srv.port || 0}`;
    }

    const swDot = $("switcher-dot");
    const swLab = $("switcher-label");
    const compTag = $("composer-model-tag");
    if (swDot) swDot.className = `status-dot dot-${srvState}`;
    if (swLab) {
      if (srvState === "stopped") {
        swLab.textContent = "Select model";
      } else {
        const shortModel = (srv.model || "").split(/[\\/]/).pop() || srv.cmd || "TriHelix";
        swLab.textContent = `${shortModel} · :${srv.port || 0}`;
      }
    }
    if (compTag) {
      compTag.textContent = srvState === "stopped"
        ? "No engine active"
        : `${srv.cmd || "serve"} · :${srv.port || 0}`;
    }

    const activePort = srv.port && srvState !== "stopped" ? srv.port : (Number($("srv-port")?.value) || 8085);
    const displayHost = (!srv.host || srv.host === "0.0.0.0" || srv.host === "::" || srv.host === "*") ? "127.0.0.1" : srv.host;
    const baseUrl = `http://${displayHost}:${activePort}/v1`;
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
    if ($("srv-curl-example")) $("srv-curl-example").textContent = `curl -s ${baseUrl}/models`;

    if ($("tile-hw-value")) $("tile-hw-value").textContent = npuOk ? `XDNA 2 (${npuCount})` : "CPU / iGPU";
    if ($("tile-hw-sub")) {
      $("tile-hw-sub").textContent = npuOk
        ? `HRX ABI ${sys.npu.abi || "ready"} · ${sys.npu.cpu_threads || 0} threads`
        : (sys.npu?.hint || "No NPU detected — CPU/Vulkan available");
    }
    if ($("tile-server-value")) {
      $("tile-server-value").textContent = srvState === "stopped" ? "Stopped" : `${srv.cmd} · :${srv.port}`;
    }
    if ($("tile-server-sub")) {
      $("tile-server-sub").textContent = srvState === "ready"
        ? `/health OK · PID ${srv.pid ?? "—"}`
        : (srv.last_error || `State: ${srvState}`);
    }

    if ($("models-dir-path")) $("models-dir-path").textContent = sys.models_dir || "—";
    const srvKernels = $("srv-kernels");
    if (srvKernels && !srvKernels.dataset.userEdited) {
      srvKernels.value = sys.kernels_dir || "cpu";
    }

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

  function renderCatalog() {
    const loading = $("catalog-loading");
    const grid = $("catalog-grid");
    if (!grid || !loading) return;
    loading.hidden = true;
    grid.hidden = false;
    grid.replaceChildren();

    if ($("nav-catalog-count")) $("nav-catalog-count").textContent = String(state.catalog.length);
    renderModelSwitcher();
    const q = ($("catalog-search")?.value || "").trim().toLowerCase();
    const items = q
      ? state.catalog.filter((it) => `${it.name} ${it.family} ${it.notes} ${it.serve_cmd}`.toLowerCase().includes(q))
      : state.catalog;

    if (items.length === 0) {
      grid.appendChild(el("div", { className: "empty-inline", textContent: "No catalog models match your filter." }));
      return;
    }

    for (const item of items) {
      const tags = [
        el("span", { className: "tag tag-port", textContent: `${item.serve_cmd}:${item.default_port}` }),
        el("span", { className: "tag", textContent: `kernels: ${item.needs_kernels}` }),
      ];
      if (item.supports_npu) tags.push(el("span", { className: "tag tag-npu", textContent: "NPU" }));
      if (item.supports_cpu) tags.push(el("span", { className: "tag tag-cpu", textContent: "CPU" }));

      const btns = [];
      if (item.prebuilt_repo || item.prebuilt_url) {
        btns.push(el("button", {
          type: "button",
          className: "btn btn-sm btn-primary",
          textContent: "Pull Prebuilt .xdna",
          onclick: () => triggerCatalogDownload(item, true),
        }));
      }
      if (item.bf16_repo) {
        btns.push(el("button", {
          type: "button",
          className: item.prebuilt_repo ? "btn btn-sm" : "btn btn-sm btn-primary",
          textContent: "Pull BF16 Safetensors",
          onclick: () => triggerCatalogDownload(item, false),
        }));
      }
      btns.push(el("button", {
        type: "button",
        className: "btn btn-sm",
        textContent: "Prep Server",
        onclick: () => prefillServerFromCatalog(item),
      }));

      grid.appendChild(el("article", { className: "catalog-card" }, [
        el("div", {}, [
          el("div", { className: "catalog-title", textContent: item.name }),
          el("div", { className: "catalog-family", textContent: item.family }),
          el("div", { className: "catalog-tags" }, tags),
          el("p", { className: "catalog-notes", textContent: item.notes }),
        ]),
        el("div", { className: "catalog-actions" }, btns),
      ]));
    }
  }

  function renderModels() {
    const empty = $("models-empty");
    const wrap = $("models-table-wrap");
    const tbody = $("models-tbody");
    const pick = $("srv-model-pick");
    if (!empty || !wrap || !tbody) return;

    let totalBytes = 0;
    for (const m of state.models) totalBytes += (m.size_bytes || 0);

    if ($("nav-models-count")) $("nav-models-count").textContent = String(state.models.length);
    if ($("sidebar-models-stat")) $("sidebar-models-stat").textContent = `${state.models.length} local · ${formatBytes(totalBytes)}`;
    if ($("tile-models-value")) $("tile-models-value").textContent = `${state.models.length} items`;
    if ($("tile-models-sub")) $("tile-models-sub").textContent = `${formatBytes(totalBytes)} total in workspace`;

    if (pick) {
      const prev = pick.value;
      pick.replaceChildren(el("option", { value: "", textContent: "-- Choose scanned .xdna --" }));
      for (const m of state.models) {
        if (m.kind === "xdna") {
          pick.appendChild(el("option", { value: m.path, textContent: `${m.name} (${formatBytes(m.size_bytes)})` }));
        }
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
        detailParts.push(m.valid ? "valid" : "invalid header");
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
        el("td", {}, [el("span", { className: "tag", textContent: m.kind })]),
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
    if ($("tile-jobs-sub")) {
      const latest = state.jobs[0];
      $("tile-jobs-sub").textContent = latest
        ? `${latest.kind}: ${latest.label} (${latest.state})`
        : "Idle — ready to pull or serve";
    }
    if ($("jobs-badge-catalog")) $("jobs-badge-catalog").textContent = String(state.jobs.length);
    if ($("jobs-badge-models")) $("jobs-badge-models").textContent = String(state.jobs.length);
    if ($("strip-queue")) {
      $("strip-queue").textContent = activeCount > 0 ? `${activeCount} running` : "idle";
    }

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
    const lines = filter
      ? state.logs.filter((l) => l.toLowerCase().includes(filter))
      : state.logs;
    pre.textContent = lines.length > 0 ? lines.join("\n") : "No log lines captured yet.";
    if ($("logs-autoscroll")?.checked) {
      pre.scrollTop = pre.scrollHeight;
    }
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

    const active = srv && srv.state && (srv.state === "ready" || srv.state === "starting" || srv.state === "degraded");
    stoppedEl.hidden = Boolean(active);
    chatEl.hidden = true;
    embedEl.hidden = true;
    decEl.hidden = true;
    musicEl.hidden = true;

    if (!active) {
      if (subbar) subbar.hidden = true;
      if (descEl) descEl.textContent = "Launch a local model to start streaming.";
      return;
    }
    if (subbar) subbar.hidden = false;

    const cmd = srv.cmd || "serve-cascade3";
    if (cmd === "serve-embed") {
      embedEl.hidden = false;
      if (descEl) descEl.textContent = `EmbeddingGemma-2 (${cmd} on :${srv.port})`;
    } else if (cmd === "serve-decision") {
      decEl.hidden = false;
      if (descEl) descEl.textContent = `Single-Pass Decision Head (${cmd} on :${srv.port})`;
    } else if (cmd === "serve-music") {
      musicEl.hidden = false;
      const studioUrl = `http://${srv.host === "0.0.0.0" ? "127.0.0.1" : (srv.host || "127.0.0.1")}:${srv.port}/`;
      if ($("music-studio-link")) $("music-studio-link").href = studioUrl;
      if ($("music-info")) $("music-info").textContent = `ACE Music Studio URL: ${studioUrl}`;
      if (descEl) descEl.textContent = `ACE-Music-V1-Flash (${cmd} on :${srv.port})`;
    } else {
      chatEl.hidden = false;
      const shortModel = (srv.model || "").split(/[\\/]/).pop() || cmd;
      if (descEl) descEl.textContent = `${shortModel} · ${cmd} on :${srv.port}`;
    }
  }

  function updateServerFormFields() {
    const cmd = $("srv-cmd")?.value || "serve-cascade3";
    const portInput = $("srv-port");
    if (portInput && !portInput.dataset.userEdited && DEFAULT_PORTS[cmd]) {
      portInput.value = String(DEFAULT_PORTS[cmd]);
    }
    const needsAux = (cmd === "serve" || cmd === "serve-inkling2" || cmd === "serve-music");
    const needsHead = (cmd === "serve-decision");
    const needsMusic = (cmd === "serve-music");
    const usesPositionalKernels = (cmd !== "serve-cascade3" && cmd !== "serve-embed");

    if ($("srv-kernels-wrap")) $("srv-kernels-wrap").hidden = !usesPositionalKernels;
    if ($("srv-aux-wrap")) $("srv-aux-wrap").hidden = !needsAux;
    if ($("srv-head-wrap")) $("srv-head-wrap").hidden = !needsHead;
    if ($("srv-music-wrap")) $("srv-music-wrap").hidden = !needsMusic;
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
      $("srv-port").value = String(item.default_port);
    }
    updateServerFormFields();
    switchView("server");
  }

  function prefillServerWithModel(m) {
    if ($("srv-model")) $("srv-model").value = m.path;
    if ($("srv-cmd")) {
      $("srv-cmd").value = inferServeCmdFromModel(m);
      delete $("srv-port").dataset.userEdited;
    }
    updateServerFormFields();
    switchView("server");
  }

  async function stopActiveServer() {
    clearError();
    try {
      await apiJson("/api/server/stop", { method: "POST", body: "{}" });
      showToast("Server stopped");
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
    if (prevRunning && !nowRunning) {
      await refreshModels();
    }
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
  function buildAssistantMsgNode(content, reasoning, isLast) {
    const parts = splitThinkTags(content, reasoning);
    const bodyNode = el("div", { className: "chat-content" });
    if (parts.answer) {
      renderMarkdownInto(bodyNode, parts.answer);
    } else {
      bodyNode.textContent = "…";
    }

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
          try {
            await navigator.clipboard.writeText(parts.answer || content || "");
            showToast("Response copied");
          } catch {}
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
    return { msgEl, bodyNode, reasonBox, reasonBody };
  }

  function appendChatBubble(role, text, reasoning = "", isLast = false) {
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
      box.scrollTop = box.scrollHeight;
      return { bodyNode: contentNode };
    }

    const built = buildAssistantMsgNode(text, reasoning, isLast);
    box.appendChild(built.msgEl);
    box.scrollTop = box.scrollHeight;
    return built;
  }

  function renderChatTranscript() {
    const box = $("chat-messages");
    if (!box) return;
    box.replaceChildren();
    if ($("main-content")) {
      $("main-content").classList.toggle("chat-engaged", state.chatHistory.length > 0 || state.activeView !== "playground");
    }
    if (state.chatHistory.length === 0) {
      const starters = [
        ["Write Zig 0.17 parser", "Write a clean, zero-allocation Zig 0.17 function to parse an HTTP header line and explain each step."],
        ["Explain Tri-Engine routing", "Compare int4 NPU matrix execution vs Zen 5 AVX-512 VNNI for MoE routing and KV cache bandwidth."],
        ["Draft release notes", "Draft a concise release announcement for a local zero-Python AI runtime that runs at 0% GPU decode."],
        ["Generate JSON schema", "Return a strict JSON schema for a task tracker with id, title, priority, and due_date."],
      ];
      box.appendChild(el("div", { className: "chat-empty-hero" }, [
        el("p", { className: "chat-empty-kicker", textContent: "READY TO STREAM" }),
        el("h2", { className: "chat-empty-heading", textContent: "How can I help today?" }),
        el("div", { className: "prompt-starters" }, starters.map(([label, prompt]) => el("button", {
          type: "button",
          className: "prompt-chip",
          textContent: label,
          onclick: () => {
            if ($("chat-input")) {
              $("chat-input").value = prompt;
              $("chat-input").focus();
            }
          },
        }))),
      ]));
      return;
    }

    state.chatHistory.forEach((m, idx) => {
      const isLast = idx === state.chatHistory.length - 1;
      appendChatBubble(m.role, m.content, m.reasoning || "", isLast);
    });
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
    try {
      const resp = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: abortCtrl.signal,
        body: JSON.stringify({
          messages,
          stream,
          temperature: temp,
          max_tokens: maxTokens,
        }),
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
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buf += dec.decode(value, { stream: true });
          const lines = buf.split(/\r?\n/);
          buf = lines.pop() || "";
          for (const rawLine of lines) {
            const line = rawLine.trim();
            if (!line.startsWith("data:")) continue;
            const payload = line.slice(5).trim();
            if (!payload || payload === "[DONE]") continue;
            try {
              const chunk = JSON.parse(payload);
              const delta = chunk.choices?.[0]?.delta;
              if (delta?.reasoning_content) {
                reasoningReply += delta.reasoning_content;
              }
              if (delta?.content) {
                assistantReply += delta.content;
              }
              const parts = splitThinkTags(assistantReply, reasoningReply);
              if (parts.reasoning && out.reasonBox && out.reasonBody) {
                out.reasonBox.hidden = false;
                out.reasonBody.textContent = parts.reasoning;
              }
              if (out.bodyNode) {
                renderMarkdownInto(out.bodyNode, parts.answer || "…");
              }
              if ($("chat-messages")) $("chat-messages").scrollTop = $("chat-messages").scrollHeight;
            } catch {}
          }
        }
      } else {
        const data = await resp.json();
        assistantReply = data.choices?.[0]?.message?.content
          || data.choices?.[0]?.text
          || JSON.stringify(data, null, 2);
        reasoningReply = data.choices?.[0]?.message?.reasoning_content || "";
        const parts = splitThinkTags(assistantReply, reasoningReply);
        if (parts.reasoning && out.reasonBox && out.reasonBody) {
          out.reasonBox.hidden = false;
          out.reasonBody.textContent = parts.reasoning;
        }
        if (out.bodyNode) renderMarkdownInto(out.bodyNode, parts.answer);
      }

      state.chatHistory.push({ role: "user", content: clean });
      state.chatHistory.push({ role: "assistant", content: assistantReply, reasoning: reasoningReply });
      thread.messages = state.chatHistory.map((m) => ({ ...m }));
      thread.updatedAt = Date.now();
      saveThreads();
      renderChatTranscript();
    } catch (err) {
      if (err.name === "AbortError") {
        if (out.bodyNode) renderMarkdownInto(out.bodyNode, assistantReply || "[stream stopped]");
      } else {
        if (out.bodyNode) out.bodyNode.textContent = `[error: ${err.message}]`;
        showError(`Chat request failed: ${err.message}`);
      }
    } finally {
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

    $("btn-model-switcher")?.addEventListener("click", (ev) => {
      ev.stopPropagation();
      toggleModelSwitcher();
    });
    $("btn-switcher-hub")?.addEventListener("click", () => switchView("catalog"));
    $("btn-switcher-engine")?.addEventListener("click", () => switchView("server"));
    $("btn-welcome-hub")?.addEventListener("click", () => switchView("catalog"));

    document.querySelectorAll("[data-jump-view]").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.jumpView));
    });
    document.querySelectorAll("[data-prompt]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if ($("chat-input")) {
          $("chat-input").value = btn.dataset.prompt || "";
          $("chat-input").focus();
        }
      });
    });

    document.addEventListener("click", (ev) => {
      const pop = $("model-switcher-menu");
      const trig = $("btn-model-switcher");
      if (pop && !pop.hidden && !pop.contains(ev.target) && trig && !trig.contains(ev.target)) {
        closeModelSwitcher();
      }
    });

    document.addEventListener("keydown", (ev) => {
      const tag = (ev.target && ev.target.tagName) ? ev.target.tagName.toLowerCase() : "";
      const typing = tag === "input" || tag === "textarea" || tag === "select";
      if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "k") {
        ev.preventDefault();
        createNewThread(true);
      } else if (ev.key === "/" && !typing && !ev.ctrlKey && !ev.metaKey && !ev.altKey) {
        ev.preventDefault();
        $("chat-search")?.focus();
      } else if (ev.key === "Escape") {
        const wasPop = $("model-switcher-menu") && !$("model-switcher-menu").hidden;
        closeModelSwitcher();
        closeMobileSidebar();
        if (wasPop) $("btn-model-switcher")?.focus();
      }
    });

    // Enter to send, Shift+Enter for newline
    $("chat-input")?.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" && !ev.shiftKey) {
        ev.preventDefault();
        if (!$("btn-chat-send")?.disabled) {
          $("form-chat")?.requestSubmit();
        }
      }
    });

    $("btn-copy-url")?.addEventListener("click", async () => {
      const btn = $("btn-copy-url");
      const url = $("openai-base-url")?.textContent || "";
      try {
        await navigator.clipboard.writeText(url);
        if (btn) {
          btn.textContent = "COPIED";
          setTimeout(() => { btn.textContent = "COPY"; }, 1200);
        }
        showToast(`Copied ${url}`);
      } catch {
        showToast(`Base URL: ${url}`);
      }
    });

    $("btn-refresh-catalog")?.addEventListener("click", () => refreshCatalog().catch((e) => showError(e.message)));
    $("btn-refresh-models")?.addEventListener("click", () => refreshModels().catch((e) => showError(e.message)));
    $("btn-empty-go-catalog")?.addEventListener("click", () => switchView("catalog"));
    $("btn-pg-go-server")?.addEventListener("click", () => switchView("server"));
    $("btn-refresh-logs")?.addEventListener("click", () => refreshLogs().catch((e) => showError(e.message)));
    $("logs-filter")?.addEventListener("input", renderLogs);

    $("srv-cmd")?.addEventListener("change", updateServerFormFields);
    $("srv-kernels")?.addEventListener("input", (e) => { e.target.dataset.userEdited = "1"; });
    $("srv-port")?.addEventListener("input", (e) => { e.target.dataset.userEdited = "1"; });
    $("srv-model-pick")?.addEventListener("change", (e) => {
      if (e.target.value && $("srv-model")) $("srv-model").value = e.target.value;
    });

    $("btn-close-inspect")?.addEventListener("click", () => $("inspect-dialog")?.close());

    $("form-download")?.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      clearError();
      const source = $("dl-source").value;
      const target = $("dl-target").value.trim();
      const rev = $("dl-rev").value.trim() || "main";
      const filename = $("dl-filename").value.trim();
      try {
        const body = source === "url"
          ? { source: "url", url: target, filename }
          : { source, id_or_repo: target, rev };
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
        const payload = {
          serve_cmd: $("srv-cmd").value,
          model_path: $("srv-model").value.trim(),
          aux_path: $("srv-aux").value.trim() || "none",
          head_path: $("srv-head").value.trim(),
          dit_path: $("srv-dit").value.trim(),
          vae_path: $("srv-vae").value.trim(),
          kernels_dir: $("srv-kernels").value.trim() || "cpu",
          host: $("srv-host").value.trim() || "127.0.0.1",
          port: Number($("srv-port").value) || 8085,
          no_npu: Boolean($("srv-no-npu").checked),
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
    $("form-chat")?.addEventListener("submit", handleChatSubmit);
    $("btn-chat-abort")?.addEventListener("click", () => state.chatAbort?.abort());

    $("btn-pg-clear")?.addEventListener("click", () => {
      state.chatHistory = [];
      if (state.activeThreadId) {
        const t = state.threads.find((x) => x.id === state.activeThreadId);
        if (t) {
          t.messages = [];
          saveThreads();
        }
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
          body: JSON.stringify({
            instructions: $("dec-instructions").value,
            questions,
          }),
        });
        $("dec-output").textContent = JSON.stringify(res, null, 2);
      } catch (err) {
        showError(`Decision query failed: ${err.message}`);
      }
    });
  }

  // =========================================================================
  // Physical Braided Three-Strand Helix Renderer (1:1 Mapped to NPU/iGPU/CPU)
  // Real over/under crossing occlusion, 1px specular filament core, dashed fallback,
  // pauses on document.hidden / prefers-reduced-motion / active chat.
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

      const isLight = document.documentElement.getAttribute("data-theme") === "daylight";
      const bgFill = isLight ? "#F5F6F8" : "#070A12";
      const npuReady = Boolean(state.system?.npu?.ok);

      ctx.clearRect(0, 0, w, h);

      // Draw fine calibration tick grid on right half of helix bay
      ctx.strokeStyle = isLight ? "rgba(15, 23, 42, 0.06)" : "rgba(255, 255, 255, 0.045)";
      ctx.lineWidth = 1;
      for (let gx = 40; gx < w; gx += 40) {
        ctx.beginPath();
        ctx.moveTo(gx + 0.5, 0);
        ctx.lineTo(gx + 0.5, h);
        ctx.stroke();
      }

      // Physical 3-strand helix braided horizontally across upper-right stage
      const cy = h * 0.42;
      const ampY = Math.min(46, h * 0.22);
      const turns = 2.6;
      const segs = 120;
      const segments = [];

      for (let i = 0; i < segs; i++) {
        const t0 = i / segs;
        const t1 = (i + 1) / segs;
        const x0 = t0 * w;
        const x1 = t1 * w;
        const xm = (x0 + x1) * 0.5;
        const env = Math.sin(Math.min(1, Math.max(0, (t0 + t1) * 0.5)) * Math.PI);
        for (let s = 0; s < strands.length; s++) {
          const st = strands[s];
          const a0 = t0 * Math.PI * 2 * turns + phase + st.phaseOff;
          const a1 = t1 * Math.PI * 2 * turns + phase + st.phaseOff;
          const am = (a0 + a1) * 0.5;
          const y0 = cy + Math.sin(a0) * ampY * (0.55 + 0.45 * env);
          const y1 = cy + Math.sin(a1) * ampY * (0.55 + 0.45 * env);
          const z = Math.cos(am); // depth for real over/under occlusion
          segments.push({ x0, y0, x1, y1, z, s, dashed: st.key === "npu" && !npuReady, xm });
        }
      }

      // Painter's depth sort: far strands first, near strands occlude them cleanly
      segments.sort((a, b) => a.z - b.z);

      for (let i = 0; i < segments.length; i++) {
        const seg = segments[i];
        const st = strands[seg.s];
        const depth01 = (seg.z + 1) * 0.5; // 0=back, 1=front
        const width = 2.0 + depth01 * 2.8;
        const alpha = (isLight ? 0.30 : 0.28) + depth01 * (isLight ? 0.58 : 0.64);

        // Dark chassis casing border around front crossings creates crisp over/under occlusion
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

        // Metallic strand body
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(seg.x0, seg.y0);
        ctx.lineTo(seg.x1, seg.y1);
        if (seg.dashed) ctx.setLineDash([5, 5]);
        ctx.strokeStyle = `rgba(${st.rgb}, ${seg.dashed ? alpha * 0.58 : alpha})`;
        ctx.lineWidth = width;
        ctx.lineCap = "round";
        ctx.stroke();

        // 1px specular core highlight on foreground strand crests
        if (!seg.dashed && depth01 > 0.58) {
          ctx.beginPath();
          ctx.moveTo(seg.x0, seg.y0 - 0.6);
          ctx.lineTo(seg.x1, seg.y1 - 0.6);
          ctx.strokeStyle = `rgba(255, 255, 255, ${(depth01 - 0.52) * 0.85})`;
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

    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) startIfVisible();
    });

    resize();
    if (!reduced) startIfVisible();
  }

  document.addEventListener("DOMContentLoaded", () => {
    initTheme();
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
