import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, "..");
const APP_JS_PATH = path.join(REPO_ROOT, "src", "webui_assets", "app.js");

// =============================================================================
// Minimal Faithful DOM Sandbox for `src/webui_assets/app.js`
// =============================================================================

function createMockDom() {
  const stats = {
    createEl: 0,
    createText: 0,
    appendChild: 0,
    removeChild: 0,
    replaceChildren: 0,
    removedNodes: 0,
    layoutReflows: 0,
  };

  class MockClassList {
    constructor(node) {
      this._set = new Set();
      this._node = node;
    }
    add(...cls) {
      for (const c of cls) if (c) this._set.add(c);
      this._sync();
    }
    remove(...cls) {
      for (const c of cls) this._set.delete(c);
      this._sync();
    }
    contains(c) {
      return this._set.has(c);
    }
    _sync() {
      this._node._className = [...this._set].join(" ");
    }
    _setFromString(str) {
      this._set = new Set(String(str || "").split(/\s+/).filter(Boolean));
      this._node._className = [...this._set].join(" ");
    }
  }

  class MockNode {
    constructor(tag) {
      this.tag = tag;
      this.children = [];
      this.parentNode = null;
      this._textContent = "";
      this._className = "";
      this.classList = new MockClassList(this);
      this.attrs = Object.create(null);
      this.listeners = Object.create(null);
      this.hidden = false;
      this.disabled = false;
      this.value = "";
      this.checked = false;
      this.scrollTop = 0;
      this.clientHeight = 400;
      this._scrollHeight = null;
    }
    get className() {
      return this._className;
    }
    set className(v) {
      this.classList._setFromString(v);
    }
    get textContent() {
      if (this.tag === "#text" || this.children.length === 0) return this._textContent;
      return this.children.map((c) => c.textContent).join("");
    }
    set textContent(v) {
      this._textContent = String(v ?? "");
      if (this.children.length > 0) {
        stats.removedNodes += this.countSubtree();
        for (const c of this.children) c.parentNode = null;
        this.children = [];
      }
    }
    setAttribute(k, v) {
      this.attrs[k] = String(v);
    }
    getAttribute(k) {
      return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null;
    }
    addEventListener(type, fn) {
      if (!this.listeners[type]) this.listeners[type] = [];
      this.listeners[type].push(fn);
    }
    removeEventListener(type, fn) {
      if (!this.listeners[type]) return;
      this.listeners[type] = this.listeners[type].filter((f) => f !== fn);
    }
    dispatchEvent(type, ev = {}) {
      for (const fn of [...(this.listeners[type] || [])]) fn(ev);
    }
    appendChild(child) {
      if (child.tag === "#fragment") {
        const moved = [...child.children];
        child.children = [];
        for (const m of moved) this.appendChild(m);
        return child;
      }
      if (child.parentNode && child.parentNode !== this) {
        child.parentNode.removeChild(child);
      }
      stats.appendChild += 1;
      child.parentNode = this;
      this.children.push(child);
      return child;
    }
    removeChild(child) {
      const idx = this.children.indexOf(child);
      if (idx === -1) return child;
      stats.removeChild += 1;
      stats.removedNodes += 1 + child.countSubtree();
      this.children.splice(idx, 1);
      child.parentNode = null;
      return child;
    }
    remove() {
      if (this.parentNode) this.parentNode.removeChild(this);
    }
    replaceChildren(...nodes) {
      stats.replaceChildren += 1;
      stats.removedNodes += this.countSubtree();
      for (const c of this.children) c.parentNode = null;
      this.children = [];
      this._textContent = "";
      for (const n of nodes) this.appendChild(n);
    }
    querySelector(sel) {
      if (sel.startsWith(".")) {
        const cls = sel.slice(1);
        for (const c of this.children) {
          if (c.classList?.contains(cls)) return c;
          const found = c.querySelector?.(sel);
          if (found) return found;
        }
      }
      return null;
    }
    countSubtree() {
      let n = this.children.length;
      for (const c of this.children) n += c.countSubtree();
      return n;
    }
    get scrollHeight() {
      stats.layoutReflows += 1;
      return this._scrollHeight !== null ? this._scrollHeight : (this.countSubtree() + 1) * 24;
    }
  }

  const byId = Object.create(null);
  const document = {
    getElementById: (id) => byId[id] ?? null,
    querySelectorAll: () => [],
    addEventListener: () => {},
    createElement(tag) {
      stats.createEl += 1;
      return new MockNode(tag);
    },
    createTextNode(txt) {
      stats.createText += 1;
      const n = new MockNode("#text");
      n._textContent = String(txt ?? "");
      return n;
    },
    createDocumentFragment() {
      return new MockNode("#fragment");
    },
    hidden: false,
  };

  return { MockNode, byId, document, stats };
}

function serializeDom(node) {
  if (node.tag === "#text") {
    return { t: "#text", v: node._textContent };
  }
  const out = { t: node.tag };
  if (node.className) out.c = node.className;
  const attrKeys = Object.keys(node.attrs).sort();
  if (attrKeys.length > 0) {
    out.a = {};
    for (const k of attrKeys) out.a[k] = node.attrs[k];
  }
  if (node.children.length > 0) {
    out.k = node.children.map(serializeDom);
  } else if (node._textContent) {
    out.v = node._textContent;
  }
  return out;
}

function loadAppSandbox(overrides = {}) {
  const dom = createMockDom();
  const appJsSrc = fs.readFileSync(APP_JS_PATH, "utf8");
  const instrumented = appJsSrc.replace(
    /document\.addEventListener\("DOMContentLoaded",[\s\S]*?\}\);\s*\}\)\(\);\s*$/,
    `globalThis.__mdExports = {
      appendInlineMarkdown,
      renderMarkdownInto,
      findSafeMarkdownBoundary,
      createMarkdownStreamRenderer,
      createThinkStreamSplitter,
      createStreamFrameScheduler,
      isNearBottom,
      splitThinkTags,
      sendPrompt,
      state,
    };\n})();`
  );
  assert.ok(instrumented.includes("__mdExports"), "Failed to instrument app.js for unit sandbox");

  let copiedText = null;
  let rafQueue = [];
  let nextRafId = 1;
  const requestAnimationFrame = overrides.requestAnimationFrame || ((cb) => {
    const id = nextRafId++;
    rafQueue.push({ id, cb });
    return id;
  });
  const cancelAnimationFrame = overrides.cancelAnimationFrame || ((id) => {
    rafQueue = rafQueue.filter((item) => item.id !== id);
  });

  const ctx = vm.createContext({
    document: dom.document,
    window: { location: { search: "?settle=1" }, matchMedia: () => ({ matches: true }) },
    localStorage: { getItem: () => null, setItem: () => {} },
    navigator: {
      clipboard: {
        writeText: async (txt) => { copiedText = txt; },
      },
    },
    URLSearchParams,
    TextDecoder,
    TextEncoder,
    AbortController,
    setTimeout,
    clearTimeout,
    requestAnimationFrame,
    cancelAnimationFrame,
    performance: { now: () => Date.now() },
    fetch: overrides.fetch || (async () => { throw new Error("fetch not mocked"); }),
  });
  vm.runInContext(instrumented, ctx);

  return {
    dom,
    exp: ctx.__mdExports,
    getCopiedText: () => copiedText,
    flushRaf: () => {
      const pending = rafQueue;
      rafQueue = [];
      for (const item of pending) item.cb(Date.now());
      return pending.length;
    },
    pendingRafCount: () => rafQueue.length,
  };
}

// =============================================================================
// 1. Infinite Loop / V8 Heap OOM Regression Tests
// =============================================================================

test("OOM regression: partial heading tokens (# / ## / ### / #### + whitespace) terminate cleanly", () => {
  const { dom, exp } = loadAppSandbox();
  const triggers = [
    "# ",
    "## ",
    "### ",
    "#### ",
    "#\t",
    "##\t",
    "###   ",
    "# \r",
    "# \u2028",
    "# \u2029",
    "# \n## \n### \n#### ",
    "Intro line\n## \nTrailing line",
    "- \n* \n1. \n> \n> \n```",
    "##### five hashes\n###### six hashes",
    "",
    "   \n\t\n",
    null,
    undefined,
  ];

  for (const input of triggers) {
    const box = dom.document.createElement("div");
    exp.renderMarkdownInto(box, input);
    assert.ok(box.classList.contains("md-body"), "container must receive md-body class");
  }

  // Adversarial stress: 10,000 repeated partial headings must finish fast with exact count
  const hugePartial = "## \n".repeat(10000);
  const box = dom.document.createElement("div");
  const t0 = performance.now();
  exp.renderMarkdownInto(box, hugePartial);
  const elapsedMs = performance.now() - t0;
  assert.equal(box.children.length, 10000, "10,000 partial headings must emit 10,000 <h2> nodes");
  assert.equal(box.children[0].tag, "h2");
  assert.ok(elapsedMs < 2000, `10,000 partial headings took too long: ${elapsedMs.toFixed(1)}ms`);
});

// =============================================================================
// 2. Exhaustive Every-Character Prefix Parity (Incremental vs Full Render)
// =============================================================================

test("Incremental stream renderer matches full renderMarkdownInto at EVERY 1-char prefix (LF and CRLF)", () => {
  const { dom, exp } = loadAppSandbox();

  const complexDoc = [
    "# Heading One with `code`",
    "## Subheading **bold** and *italic*",
    "### Level 3",
    "#### Level 4",
    "## ",
    "Intro paragraph line 1",
    "Intro paragraph line 2 with `x = 1` and **strong**",
    "- bullet one",
    "* bullet two with *em*",
    "1. ordered one",
    "2. ordered two",
    "> quote line 1",
    "> quote line 2 with `q`",
    "Paragraph directly after quote",
    "```python",
    "def merge(a, b):",
    "    return sorted(a + b)",
    "```",
    "Direct paragraph after fence without blank line",
    "",
    "```",
    "plain text fence",
    "```",
    "",
    "   ```zig",
    "const x: u32 = 42;",
    "   ```",
    "```empty",
    "```",
    "Trailing unclosed `code and **bold and *italic",
    "```js",
    "console.log('unclosed fence at end');",
  ].join("\n");

  for (const [label, doc] of [["LF", complexDoc], ["CRLF", complexDoc.replace(/\n/g, "\r\n")]]) {
    const incBox = dom.document.createElement("div");
    incBox.textContent = "…"; // simulate initial placeholder in buildAssistantMsgNode
    const inc = exp.createMarkdownStreamRenderer(incBox);

    for (let k = 0; k <= doc.length; k += 1) {
      const prefix = doc.slice(0, k);
      inc.update(prefix);

      const refBox = dom.document.createElement("div");
      exp.renderMarkdownInto(refBox, prefix);

      assert.deepEqual(
        serializeDom(incBox),
        serializeDom(refBox),
        `${label} DOM mismatch at prefix length ${k} (tail=${JSON.stringify(prefix.slice(-24))})`
      );
    }
  }
});

// =============================================================================
// 3. Open Fenced Code Block In-Place Mutation & Copy Button Contract
// =============================================================================

test("Open fenced code block updates <code> in place without destroying wrapper or Copy button", async () => {
  const { dom, exp, getCopiedText } = loadAppSandbox();
  const box = dom.document.createElement("div");
  const inc = exp.createMarkdownStreamRenderer(box);

  inc.update("Intro\n\n```py\n");
  assert.equal(box.children.length, 2);
  const initialWrap = box.children[1];
  assert.equal(initialWrap.className, "md-code-wrap");
  const copyBtn = initialWrap.querySelector(".md-copy-btn");
  assert.ok(copyBtn, "Copy button must exist");

  const removedBefore = dom.stats.removedNodes;
  const createdBefore = dom.stats.createEl;

  let code = "Intro\n\n```py\n";
  for (let i = 0; i < 150; i += 1) {
    code += `x_${i} = ${i * 2}\n`;
    inc.update(code);
  }

  assert.equal(box.children[1], initialWrap, "md-code-wrap DOM node must be reused in place");
  assert.equal(dom.stats.removedNodes, removedBefore, "Zero DOM nodes should be destroyed during open code block stream");
  assert.equal(dom.stats.createEl, createdBefore, "Zero DOM elements should be created during open code block stream");

  // Copy button must copy the latest streamed code text
  copyBtn.dispatchEvent("click");
  await new Promise((r) => setTimeout(r, 0));
  assert.ok(getCopiedText().includes("x_149 = 298"), "Copy button must copy latest updated code text");

  // Closing the fence commits the code block with exact parity
  code += "```\nDone!";
  inc.update(code);
  const refBox = dom.document.createElement("div");
  exp.renderMarkdownInto(refBox, code);
  assert.deepEqual(serializeDom(box), serializeDom(refBox));
});

// =============================================================================
// 4. splitThinkTags Exact Parity + Cascade-3 Prefix Reset Handling
// =============================================================================

test("splitThinkTags preserves exact contract and Cascade-3 implicit </think> resets incremental DOM cleanly", () => {
  const { dom, exp } = loadAppSandbox();

  // Exact baseline reference implementation
  function baselineSplitThinkTags(text, explicitReasoning = "") {
    let reasoning = explicitReasoning || "";
    let answer = String(text || "");
    const openMatch = answer.match(/<think>([\s\S]*?)(?:<\/think>|$)/i);
    if (openMatch) {
      reasoning = reasoning ? `${reasoning}\n${openMatch[1].trim()}` : openMatch[1].trim();
      answer = answer.replace(/<think>[\s\S]*?(?:<\/think>|$)/i, "").trim();
    } else {
      const closeIdx = answer.toLowerCase().indexOf("</think>");
      if (closeIdx >= 0) {
        const pre = answer.slice(0, closeIdx).trim();
        if (pre) reasoning = reasoning ? `${reasoning}\n${pre}` : pre;
        answer = answer.slice(closeIdx + "</think>".length).trim();
      }
    }
    return { reasoning, answer };
  }

  const cases = [
    ["", ""],
    ["plain markdown without tags", ""],
    ["if (a < b && c > d) return 1;", ""],
    ["<think>plan step 1</think>\n## Result\nDone", ""],
    ["<THINK>UPPER</ThInK> answer", "prior"],
    ["<think>unclosed reasoning still streaming...", ""],
    ["pre <think>mid</think> post", ""],
    ["<think>first</think><think>second</think>tail", ""],
    ["</think><think>real</think>body", ""],
    ["implicit reasoning\n\nstep 2\n</think>\n# Final Answer", ""],
    ["   </think>trimmed", "existing"],
    ["<think>   </think>empty think", "existing"],
  ];

  for (const [text, explicit] of cases) {
    assert.deepEqual(
      { ...exp.splitThinkTags(text, explicit) },
      baselineSplitThinkTags(text, explicit),
      `splitThinkTags mismatch for ${JSON.stringify(text)}`
    );
  }

  // Cascade-3 stream: reasoning commits paragraphs BEFORE </think> appears, then </think> rewrites answer!
  const cascadeStream = "Let me analyze.\n\nStep 1: check bounds.\n\n</think>\n## Final Answer\n\nAll done.";
  const box = dom.document.createElement("div");
  const inc = exp.createMarkdownStreamRenderer(box);
  for (let k = 1; k <= cascadeStream.length; k += 1) {
    const parts = exp.splitThinkTags(cascadeStream.slice(0, k), "");
    inc.update(parts.answer || "…");
    const refBox = dom.document.createElement("div");
    exp.renderMarkdownInto(refBox, parts.answer || "…");
    assert.deepEqual(serializeDom(box), serializeDom(refBox), `Cascade-3 mismatch at k=${k}`);
  }

  // Delta-streaming createThinkStreamSplitter + streamMd.append() parity at EVERY 1-char prefix!
  const thinkStreams = [
    ["explicit-think", "<think>step 1\nstep 2</think>\n\n## Answer\n\nHello **world**!\n\n```js\nconst a = 1;\n```\n"],
    ["cascade3-implicit", cascadeStream],
    ["pre-text-think", "Prefix <think>hidden\nthought</think> suffix **ok**"],
    ["plain-with-lt", "Check `a < b` and `c > d`.\n\n## Next\n- item 1\n- item 2\n"],
    ["unclosed-think", "<think>still thinking without close tag..."],
    ["crlf-think", "<think>plan</think>\r\n## CRLF\r\nLine 1\r\nLine 2\r\n"],
  ];

  for (const [label, streamText] of thinkStreams) {
    const splitter = exp.createThinkStreamSplitter();
    const dBox = dom.document.createElement("div");
    const dMd = exp.createMarkdownStreamRenderer(dBox);
    let showingPlaceholder = true;
    for (let k = 0; k < streamText.length; k += 1) {
      const ch = streamText[k];
      const step = splitter.push(ch, "");
      if (step.answerReset) {
        if (step.hasAnswer) {
          dMd.reset();
          dMd.append(step.answerDelta);
          showingPlaceholder = false;
        } else {
          dMd.update("…");
          showingPlaceholder = true;
        }
      } else if (step.answerDelta) {
        if (showingPlaceholder) {
          dMd.reset();
          showingPlaceholder = false;
        }
        dMd.append(step.answerDelta);
      } else if (!step.hasAnswer && showingPlaceholder) {
        dMd.update("…");
      }

      const refParts = baselineSplitThinkTags(streamText.slice(0, k + 1), "");
      assert.equal(step.reasoning, refParts.reasoning, `${label} reasoning mismatch at k=${k + 1}`);
      const refBox = dom.document.createElement("div");
      exp.renderMarkdownInto(refBox, refParts.answer || "…");
      assert.deepEqual(serializeDom(dBox), serializeDom(refBox), `${label} delta DOM mismatch at k=${k + 1}`);
    }
  }
});

// =============================================================================
// 5. Frame Scheduler Coalescing, Sync Flush, and Abort Cancellation
// =============================================================================

test("createStreamFrameScheduler coalesces bursts to 1 rAF, flushes synchronously, and cancels on abort", () => {
  const { exp, flushRaf, pendingRafCount } = loadAppSandbox();
  let calls = 0;
  const sched = exp.createStreamFrameScheduler(() => { calls += 1; });

  // 200 rapid token arrivals coalesce to 1 pending rAF
  for (let i = 0; i < 200; i += 1) sched.schedule();
  assert.equal(pendingRafCount(), 1);
  assert.equal(calls, 0);

  flushRaf();
  assert.equal(calls, 1);
  assert.equal(pendingRafCount(), 0);

  // Sync flush executes immediately and cancels pending rAF
  sched.schedule();
  sched.schedule();
  assert.equal(pendingRafCount(), 1);
  sched.flush();
  assert.equal(calls, 2);
  assert.equal(pendingRafCount(), 0);

  // Cancel drops pending rAF so aborted stream never overwrites DOM
  sched.schedule();
  assert.equal(pendingRafCount(), 1);
  sched.cancel();
  assert.equal(pendingRafCount(), 0);
  flushRaf();
  assert.equal(calls, 2);
});

// =============================================================================
// 6. End-to-End sendPrompt SSE Streaming: Scroll Pinning + Dropped Stream + Abort
// =============================================================================

function makeSseResponse(chunks) {
  const enc = new TextEncoder();
  let idx = 0;
  return {
    ok: true,
    status: 200,
    headers: { get: (k) => (k.toLowerCase() === "content-type" ? "text/event-stream; charset=utf-8" : null) },
    body: {
      getReader() {
        return {
          async read() {
            if (idx >= chunks.length) return { done: true, value: undefined };
            const item = chunks[idx++];
            if (typeof item === "function") item();
            return { done: false, value: enc.encode(typeof item === "string" ? item : item.data) };
          },
        };
      },
    },
  };
}

function wireChatDom(dom) {
  const ids = [
    "chat-messages", "chat-system", "chat-stream", "chat-temp", "chat-max-tokens",
    "btn-chat-abort", "btn-chat-send", "composer-tps", "error-banner", "error-text",
    "thread-list", "toast-region",
  ];
  for (const id of ids) {
    dom.byId[id] = dom.document.createElement("div");
  }
  dom.byId["chat-stream"].checked = true;
  dom.byId["chat-temp"].value = "0.2";
  dom.byId["chat-max-tokens"].value = "512";
  dom.byId["chat-messages"].clientHeight = 400;
}

test("sendPrompt SSE: respects manual scroll-up pinning and recovers unterminated/dropped SSE streams", async () => {
  const sseData = (content) => `data: ${JSON.stringify({ choices: [{ delta: { content } }] })}\n\n`;
  let boxRef = null;
  let flushRafRef = null;

  const chunks = [
    sseData("## "), // previously caused 4GB V8 OOM!
    sseData("Title\n\nParagraph 1.\n\n"),
    {
      data: sseData("Paragraph 2.\n\n"),
      onRead: () => {
        // Flush first frame while pinned to bottom
        flushRafRef();
        // Simulate user scrolling UP manually to read earlier content
        boxRef._scrollHeight = 1200;
        boxRef.scrollTop = 100; // 1200 - 100 - 400 = 700px from bottom (> 64px)
        boxRef.dispatchEvent("scroll");
      },
    },
    sseData("```python\nprint('still streaming')\n"),
    // Dropped connection: unterminated valid SSE frame (no trailing \n) + no [DONE]!
    `data: ${JSON.stringify({ choices: [{ delta: { content: "print('recovered')" } }] })}`,
  ];

  const sandbox = loadAppSandbox({
    fetch: async () => {
      const enc = new TextEncoder();
      let i = 0;
      return {
        ok: true,
        status: 200,
        headers: { get: () => "text/event-stream" },
        body: {
          getReader() {
            return {
              async read() {
                if (i >= chunks.length) return { done: true, value: undefined };
                const c = chunks[i++];
                if (typeof c === "object" && c.onRead) c.onRead();
                const text = typeof c === "string" ? c : c.data;
                return { done: false, value: enc.encode(text) };
              },
            };
          },
        },
      };
    },
  });

  wireChatDom(sandbox.dom);
  boxRef = sandbox.dom.byId["chat-messages"];
  flushRafRef = sandbox.flushRaf;

  await sandbox.exp.sendPrompt("Test prompt");

  // User scrollTop must NOT have been yanked back to bottom when finalizing
  assert.equal(boxRef.scrollTop, 100, "Manual scroll-up position must be preserved across stream and finalization");

  // Unterminated final SSE frame must be recovered and rendered with exact parity
  const assistantMsg = sandbox.exp.state.chatHistory.find((m) => m.role === "assistant");
  assert.ok(assistantMsg, "Assistant message must be saved to history");
  assert.ok(assistantMsg.content.includes("print('recovered')"), "Unterminated trailing SSE frame must be flushed");
  assert.ok(assistantMsg.content.startsWith("## Title"), "Partial '## ' heading token must render without OOM");

  // Scroll listener must be cleaned up after stream ends
  assert.equal((boxRef.listeners.scroll || []).length, 0, "Scroll listener must be removed in finally");
});

test("sendPrompt SSE: malformed partial JSON on dropped stream does not crash", async () => {
  const sandbox = loadAppSandbox({
    fetch: async () => makeSseResponse([
      `data: ${JSON.stringify({ choices: [{ delta: { content: "<think>checking" } }] })}\n\n`,
      `data: ${JSON.stringify({ choices: [{ delta: { content: "</think>\n# OK\n\nHello" } }] })}\n\n`,
      `data: {"choices":[{"delta":{"content":"truncated json without closing brace`,
    ]),
  });
  wireChatDom(sandbox.dom);

  await sandbox.exp.sendPrompt("Dropped JSON test");
  const assistantMsg = sandbox.exp.state.chatHistory.find((m) => m.role === "assistant");
  assert.equal(assistantMsg.content, "<think>checking</think>\n# OK\n\nHello");
  assert.equal(sandbox.pendingRafCount(), 0, "No pending rAF after stream completion");
});

test("sendPrompt SSE: AbortError cancels pending rAF and renders partial answer cleanly", async () => {
  let readCalls = 0;
  const enc = new TextEncoder();
  const sandbox = loadAppSandbox({
    fetch: async () => ({
      ok: true,
      status: 200,
      headers: { get: () => "text/event-stream" },
      body: {
        getReader() {
          return {
            async read() {
              readCalls += 1;
              if (readCalls === 1) {
                return {
                  done: false,
                  value: enc.encode(`data: ${JSON.stringify({ choices: [{ delta: { content: "<think>plan</think>\n## Partial" } }] })}\n\n`),
                };
              }
              const err = new Error("Aborted");
              err.name = "AbortError";
              throw err;
            },
          };
        },
      },
    }),
  });
  wireChatDom(sandbox.dom);

  await sandbox.exp.sendPrompt("Abort mid-stream");
  assert.equal(sandbox.pendingRafCount(), 0, "Pending rAF must be cancelled on AbortError");
  const chatBox = sandbox.dom.byId["chat-messages"];
  assert.equal((chatBox.listeners.scroll || []).length, 0, "Scroll listener must be cleaned up on AbortError");
  const body = chatBox.querySelector(".md-body");
  assert.ok(body, "Partial markdown body must remain rendered after abort");
  assert.equal(body.children[0].tag, "h2");
  assert.equal(body.children[0].textContent, "Partial");
});

// =============================================================================
// 7. Huge-Stream Stress Test (15,000+ Tokens / 60+ KB)
// =============================================================================

test("Stress: 15,000-token (60+ KB) streaming response maintains O(N) DOM ops and exact final parity", () => {
  const { dom, exp } = loadAppSandbox();
  const section = `## Section Overview

Use **binary search** with \`O(log n)\` lookup and *zero* extra allocations:

- Validate input bounds before indexing into \`buffer[0..len]\`
- Maintain **invariant** \`lo <= hi\` on every step
- Return \`null\` when no key matches

\`\`\`python
def merge_intervals(intervals):
    if not intervals:
        return []
    intervals.sort(key=lambda x: x[0])
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged
\`\`\`

> Note: handles negative ranges cleanly.

`;

  const fullText = section.repeat(100); // ~64 KB, ~15,400 tokens
  const tokens = fullText.match(/\S+|\s+/g) || [];
  assert.ok(tokens.length >= 15000, `expected >= 15000 tokens, got ${tokens.length}`);
  assert.ok(fullText.length >= 60000, `expected >= 60KB, got ${fullText.length}`);

  const incBox = dom.document.createElement("div");
  const inc = exp.createMarkdownStreamRenderer(incBox);
  const splitter = exp.createThinkStreamSplitter();
  let showingPlaceholder = true;
  let pending = [];

  const t0 = performance.now();
  // Simulate 60Hz rAF coalescing at ~180 tok/s (3 tokens/frame + final flush)
  for (let i = 0; i < tokens.length; i += 1) {
    pending.push(tokens[i]);
    if (i % 3 === 2 || i === tokens.length - 1) {
      const step = splitter.push(pending.join(""), "");
      pending = [];
      if (step.answerReset) {
        if (step.hasAnswer) {
          inc.reset();
          inc.append(step.answerDelta);
          showingPlaceholder = false;
        } else {
          inc.update("…");
          showingPlaceholder = true;
        }
      } else if (step.answerDelta) {
        if (showingPlaceholder) {
          inc.reset();
          showingPlaceholder = false;
        }
        inc.append(step.answerDelta);
      }
    }
  }
  const elapsedMs = performance.now() - t0;

  const refBox = dom.document.createElement("div");
  exp.renderMarkdownInto(refBox, fullText);
  assert.deepEqual(serializeDom(incBox), serializeDom(refBox), "15,000-token incremental DOM must exactly match full render");
  assert.ok(elapsedMs < 500, `15,000-token stream took too long: ${elapsedMs.toFixed(1)}ms`);
});
