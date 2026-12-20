import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import http from "node:http";
import net from "node:net";
import vm from "node:vm";
import crypto from "node:crypto";
import { spawn, spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, "..");
const TRIHELIX_BIN = path.join(REPO_ROOT, "zig-out", "bin", "trihelix");

// =============================================================================
// Helpers: Valid `.xdna` v1 Binary Builder, Ephemeral Port, Polling
// =============================================================================

function fnv1a64(bytes, init = 0xcbf29ce484222325n) {
  let h = init;
  for (const b of bytes) {
    h ^= BigInt(b);
    h = (h * 0x100000001b3n) & 0xffffffffffffffffn;
  }
  return h;
}

function alignUp(n, align) {
  return (n + align - 1) & ~(align - 1);
}

/**
 * Builds a minimal, checksum-verified, 4096-byte-aligned `.xdna` v1 buffer
 * matching `src/xdna_format.zig`.
 */
function buildValidXdnaBuffer({ arch = "cascade3", tensorName = "blk.0.attn.iron", cos = 0.999, rmse = 0.01 } = {}) {
  const keyBuf = Buffer.from("arch", "utf8");
  const valBuf = Buffer.from(arch, "utf8");
  const kvBuf = Buffer.alloc(8 + keyBuf.length + valBuf.length);
  kvBuf.writeUInt16LE(keyBuf.length, 0);
  kvBuf.writeUInt8(2, 2); // KvType.str_val
  kvBuf.writeUInt8(0, 3);
  kvBuf.writeUInt32LE(valBuf.length, 4);
  keyBuf.copy(kvBuf, 8);
  valBuf.copy(kvBuf, 8 + keyBuf.length);

  const kvOff = 64;
  const kvLen = kvBuf.length;
  const tblOff = alignUp(kvOff + kvLen, 64);
  const tblLen = 112; // 1 XdnaTensorEntry
  const dataOff = alignUp(tblOff + tblLen, 4096);
  const payloadLen = 64;
  const totalLen = alignUp(dataOff + payloadLen, 4096);

  const out = Buffer.alloc(totalLen, 0);
  kvBuf.copy(out, kvOff);

  // XdnaTensorEntry (112 bytes)
  const nameBytes = Buffer.from(tensorName, "utf8");
  nameBytes.copy(out, tblOff, 0, Math.min(nameBytes.length, 63));
  out.writeUInt32LE(4, tblOff + 64); // DType.iron_int4_mi8
  out.writeUInt32LE(2, tblOff + 68); // ndims
  out.writeUInt32LE(8, tblOff + 72); // dims[0]
  out.writeUInt32LE(8, tblOff + 76); // dims[1]
  out.writeBigUInt64LE(BigInt(dataOff), tblOff + 88);
  out.writeBigUInt64LE(BigInt(payloadLen), tblOff + 96);
  out.writeFloatLE(rmse, tblOff + 104);
  out.writeFloatLE(cos, tblOff + 108);

  // Payload bytes
  out.fill(0x5a, dataOff, dataOff + payloadLen);

  // FNV-1a64 checksum over KV + Tensor Table
  let csum = fnv1a64(kvBuf);
  csum = fnv1a64(out.subarray(tblOff, tblOff + tblLen), csum);

  // XdnaHeader (64 bytes)
  Buffer.from("XDNAFMT1", "ascii").copy(out, 0);
  out.writeUInt32LE(1, 8); // version
  out.writeUInt32LE(1, 12); // FLAG_MSE_CALIBRATED
  out.writeUInt32LE(1, 16); // n_tensors
  out.writeUInt32LE(1, 20); // n_kv
  out.writeBigUInt64LE(BigInt(kvOff), 24);
  out.writeBigUInt64LE(BigInt(kvLen), 32);
  out.writeBigUInt64LE(BigInt(tblOff), 40);
  out.writeBigUInt64LE(BigInt(dataOff), 48);
  out.writeBigUInt64LE(csum, 56);

  return out;
}

function sha256Hex(buf) {
  return crypto.createHash("sha256").update(buf).digest("hex");
}

function getFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on("error", reject);
    srv.listen(0, "127.0.0.1", () => {
      const addr = srv.address();
      const port = typeof addr === "object" && addr ? addr.port : 0;
      srv.close((err) => (err ? reject(err) : resolve(port)));
    });
  });
}

async function waitFor(fn, { timeoutMs = 10000, intervalMs = 50, label = "condition" } = {}) {
  const deadline = Date.now() + timeoutMs;
  let lastErr = null;
  while (Date.now() < deadline) {
    try {
      const res = await fn();
      if (res) return res;
    } catch (err) {
      lastErr = err;
    }
    await new Promise((r) => setTimeout(r, intervalMs));
  }
  throw new Error(`Timed out waiting for ${label}${lastErr ? `: ${lastErr.message}` : ""}`);
}

async function stopChildCleanly(child) {
  if (!child || child.exitCode !== null || child.signalCode !== null) return;
  child.kill("SIGTERM");
  await new Promise((resolve) => {
    const timer = setTimeout(() => {
      try {
        child.kill("SIGKILL");
      } catch {
        // ignore
      }
      resolve();
    }, 3000);
    child.once("exit", () => {
      clearTimeout(timer);
      resolve();
    });
  });
}

// =============================================================================
// 1. Frontend JS / HTML / CSS / SVG Asset Integrity Tests
// =============================================================================

test("Frontend assets: app.js syntax, HTML IDs, API routes, CSS tokens, and SVG parity", () => {
  const indexHtmlPath = path.join(REPO_ROOT, "src", "webui_assets", "index.html");
  const appJsPath = path.join(REPO_ROOT, "src", "webui_assets", "app.js");
  const appCssPath = path.join(REPO_ROOT, "src", "webui_assets", "app.css");
  const webuiSvgPath = path.join(REPO_ROOT, "src", "webui_assets", "trihelix-logo.svg");
  const rootSvgPath = path.join(REPO_ROOT, "assets", "trihelix-logo.svg");
  const webuiZigPath = path.join(REPO_ROOT, "src", "webui.zig");

  const indexHtml = fs.readFileSync(indexHtmlPath, "utf8");
  const appJs = fs.readFileSync(appJsPath, "utf8");
  const appCss = fs.readFileSync(appCssPath, "utf8");
  const webuiSvg = fs.readFileSync(webuiSvgPath, "utf8");
  const rootSvg = fs.readFileSync(rootSvgPath, "utf8");
  const webuiZig = fs.readFileSync(webuiZigPath, "utf8");

  // 1a. Syntax check app.js with vm.Script AND `node --check`
  assert.doesNotThrow(() => new vm.Script(appJs, { filename: "app.js" }));
  const chk = spawnSync(process.execPath, ["--check", appJsPath], { encoding: "utf8" });
  assert.equal(chk.status, 0, `node --check failed: ${chk.stderr}`);

  // 1b. Every $("id") referenced in app.js exists in index.html
  const htmlIds = new Set();
  for (const m of indexHtml.matchAll(/\bid="([^"]+)"/g)) {
    htmlIds.add(m[1]);
  }
  const jsIds = new Set();
  for (const m of appJs.matchAll(/\$\("([^"]+)"\)/g)) {
    jsIds.add(m[1]);
  }
  assert.ok(jsIds.size >= 25, `expected >= 25 DOM IDs in app.js, found ${jsIds.size}`);
  for (const id of jsIds) {
    assert.ok(htmlIds.has(id), `DOM id "${id}" referenced in app.js is missing from index.html`);
  }

  // 1c. Every /api/* endpoint called by app.js is routed in src/webui.zig
  const apiRoutes = new Set();
  for (const m of appJs.matchAll(/["'`](\/api\/[a-z0-9/_-]+)["'`]/g)) {
    apiRoutes.add(m[1]);
  }
  assert.ok(apiRoutes.size >= 8, `expected >= 8 /api/* routes in app.js, found ${apiRoutes.size}`);
  for (const route of apiRoutes) {
    assert.ok(webuiZig.includes(`"${route}"`), `API route "${route}" in app.js not found in src/webui.zig`);
  }

  // 1d. SVG validity and exact match with assets/trihelix-logo.svg
  assert.ok(webuiSvg.trim().startsWith("<svg"), "trihelix-logo.svg must start with <svg");
  assert.ok(webuiSvg.includes("</svg>"), "trihelix-logo.svg must close </svg>");
  assert.ok(webuiSvg.includes('viewBox="0 0 760 180"'), "trihelix-logo.svg missing expected viewBox");
  assert.equal(webuiSvg, rootSvg, "src/webui_assets/trihelix-logo.svg must match assets/trihelix-logo.svg");

  // 1e. CSS theme tokens from Obsidian + 3-strand palette
  for (const token of ["--bg-void: #0B1020", "--bg-card: #111827", "--strand-npu: #06B6D4", "--strand-igpu: #F59E0B", "--strand-cpu: #8B5CF6"]) {
    assert.ok(appCss.toLowerCase().includes(token.toLowerCase()), `app.css missing theme token ${token}`);
  }

  // 1f. renderJobs newest-first ordering contract (matches GET /api/jobs descending IDs)
  const renderJobsMatch = appJs.match(/function renderJobs\(\)\s*\{[\s\S]*?\n  \}/);
  assert.ok(renderJobsMatch, "app.js missing renderJobs() function");
  const renderJobsBody = renderJobsMatch[0];
  assert.ok(renderJobsBody.includes("state.jobs[0]"), "renderJobs() must select newest job via state.jobs[0]");
  assert.ok(renderJobsBody.includes("state.jobs.slice(0, 8)"), "renderJobs() must take newest 8 jobs via state.jobs.slice(0, 8)");
  assert.ok(!renderJobsBody.includes(".reverse("), "renderJobs() must not reverse state.jobs");
  assert.ok(!renderJobsBody.includes("state.jobs.length - 1"), "renderJobs() must not select oldest job via state.jobs[state.jobs.length - 1]");
});

// =============================================================================
// 2. Real-Binary `trihelix web` End-to-End Integration Test
// =============================================================================

test("Real-binary trihelix web E2E: assets, CSRF, direct/HF downloads, inspect, serve & SSE chat", async (t) => {
  assert.ok(fs.existsSync(TRIHELIX_BIN), `Missing built binary at ${TRIHELIX_BIN}`);

  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "trihelix-e2e-web-"));
  const modelsDir = path.join(tmpRoot, "models");
  fs.mkdirSync(modelsDir, { recursive: true });

  const xdnaPayload = buildValidXdnaBuffer({ arch: "cascade3", tensorName: "blk.0.attn.iron", cos: 0.9991, rmse: 0.0085 });
  const xdnaSha = sha256Hex(xdnaPayload);
  const ggufPayload = Buffer.from("GGUF\x03\x00\x00\x00MOCK_GGUF_WEIGHTS_DATA");
  const stConfig = Buffer.from(JSON.stringify({ model_type: "nemotron_h", architectures: ["NemotronHForCausalLM"] }));
  const stTokenizer = Buffer.from(JSON.stringify({ version: "1.0", model: { type: "BPE" } }));
  const stWeights = Buffer.from("MOCK_BF16_SAFETENSORS_SHARD_CONTENT");
  const stWeightsSha = sha256Hex(stWeights);

  // Create mock `trihelix` server executable script
  const mockServerPath = path.join(tmpRoot, "mock-trihelix-srv");
  fs.writeFileSync(
    mockServerPath,
    `#!/usr/bin/env node
import http from "node:http";
const args = process.argv.slice(2);
const cmd = args[0] || "serve-cascade3";
let port = 8085;
let host = "127.0.0.1";
if (cmd === "serve-cascade3" || cmd === "serve-embed") {
  port = Number(args[2] || 8085);
  host = args[3] || "127.0.0.1";
} else if (cmd === "serve-hymt" || cmd === "serve-decision") {
  port = Number(args[3] || 8082);
  host = args[4] || "127.0.0.1";
} else if (cmd === "serve" || cmd === "serve-inkling2") {
  port = Number(args[4] || 8080);
  host = args[5] || "127.0.0.1";
}

const server = http.createServer((req, res) => {
  if (req.method === "GET" && req.url === "/health") {
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ status: "ok", cmd, decode_tok_s: 135.2, prefill_tok_s: 1080.0, connections: 1, waiting: 0 }));
    return;
  }
  if (req.method === "GET" && req.url === "/v1/models") {
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ object: "list", data: [{ id: "mock-model" }] }));
    return;
  }
  if (req.method === "POST" && req.url === "/v1/chat/completions") {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      const body = JSON.parse(Buffer.concat(chunks).toString("utf8"));
      if (body.stream) {
        res.writeHead(200, { "Content-Type": "text/event-stream; charset=utf-8", "Cache-Control": "no-cache" });
        res.write('data: {"id":"cmpl-1","choices":[{"delta":{"content":"hello "}}]}\\n\\n');
        res.write('data: {"id":"cmpl-1","choices":[{"delta":{"content":"trihelix"}}]}\\n\\n');
        res.write("data: [DONE]\\n\\n");
        res.end();
      } else {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({
          id: "cmpl-1",
          choices: [{ index: 0, message: { role: "assistant", content: "sync-reply-ok" }, finish_reason: "stop" }],
        }));
      }
    });
    return;
  }
  res.writeHead(404);
  res.end("not found");
});

server.listen(port, host, () => {
  console.log(\`[mock-trihelix] listening on http://\${host}:\${port} cmd=\${cmd}\`);
});
const shutdown = () => server.close(() => process.exit(0));
process.on("SIGTERM", shutdown);
process.on("SIGINT", shutdown);
`,
    { mode: 0o755 }
  );

  // Start local mock HuggingFace Hub + direct download HTTP server
  const hfRequests = [];
  const hfServer = http.createServer((req, res) => {
    const urlPath = (req.url || "/").split("?")[0];
    hfRequests.push(req.url || "/");

    if (urlPath === "/direct/sample.xdna") {
      res.writeHead(200, { "Content-Type": "application/octet-stream", "Content-Length": String(xdnaPayload.length) });
      res.end(xdnaPayload);
      return;
    }
    if (urlPath === "/direct/sample.gguf") {
      res.writeHead(200, { "Content-Type": "application/octet-stream", "Content-Length": String(ggufPayload.length) });
      res.end(ggufPayload);
      return;
    }
    if (urlPath === "/api/models/org/bf16-demo/revision/main") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ id: "org/bf16-demo", sha: "rev123" }));
      return;
    }
    if (urlPath === "/api/models/org/bf16-demo/tree/main") {
      const tree = [
        { type: "file", path: "config.json", size: stConfig.length },
        { type: "file", path: "tokenizer.json", size: stTokenizer.length },
        { type: "file", path: "model.safetensors", size: stWeights.length, lfs: { oid: stWeightsSha, size: stWeights.length } },
        { type: "file", path: "original/consolidated.00.pth", size: 1234 },
        { type: "file", path: "onnx/model.onnx", size: 1234 },
        { type: "file", path: "pytorch_model.bin", size: 1234 },
      ];
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify(tree));
      return;
    }
    if (urlPath === "/org/bf16-demo/resolve/rev123/config.json") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(stConfig);
      return;
    }
    if (urlPath === "/org/bf16-demo/resolve/rev123/tokenizer.json") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(stTokenizer);
      return;
    }
    if (urlPath === "/org/bf16-demo/resolve/rev123/model.safetensors") {
      res.writeHead(200, { "Content-Type": "application/octet-stream" });
      res.end(stWeights);
      return;
    }
    res.writeHead(404);
    res.end("not found");
  });

  await new Promise((resolve) => hfServer.listen(0, "127.0.0.1", resolve));
  const hfPort = hfServer.address().port;
  const hfEndpoint = `http://127.0.0.1:${hfPort}`;

  const webPort = await getFreePort();
  const infPort = await getFreePort();
  const webBase = `http://127.0.0.1:${webPort}`;

  const webStdout = [];
  const webChild = spawn(TRIHELIX_BIN, ["web", String(webPort), "127.0.0.1", "--no-open"], {
    cwd: REPO_ROOT,
    env: {
      ...process.env,
      TRIHELIX_MODELS_DIR: modelsDir,
      HF_ENDPOINT: hfEndpoint,
      TRIHELIX_HF_ENDPOINT: hfEndpoint,
      TRIHELIX_BIN: mockServerPath,
    },
    stdio: ["ignore", "pipe", "pipe"],
  });
  webChild.stdout.on("data", (d) => webStdout.push(d.toString("utf8")));
  webChild.stderr.on("data", (d) => webStdout.push(d.toString("utf8")));

  t.after(async () => {
    await stopChildCleanly(webChild);
    await new Promise((resolve) => hfServer.close(() => resolve()));
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  });

  // Wait until WebUI /health returns 200
  await waitFor(async () => {
    if (webChild.exitCode !== null) {
      throw new Error(`trihelix web exited early (${webChild.exitCode}): ${webStdout.join("")}`);
    }
    const r = await fetch(`${webBase}/health`);
    return r.ok;
  }, { label: "trihelix web /health" });

  // 2a. Static assets & GET endpoints
  for (const [route, needle] of [
    ["/", "TriHelix Workbench"],
    ["/app.css", "--bg-void: #0B1020"],
    ["/app.js", "/api/server/start"],
    ["/assets/trihelix-logo.svg", "<svg"],
    ["/health", '"engine":"trihelix-webui"'],
  ]) {
    const r = await fetch(`${webBase}${route}`);
    assert.equal(r.status, 200, `GET ${route} status`);
    const text = await r.text();
    assert.ok(text.includes(needle), `GET ${route} missing "${needle}"`);
  }

  const sysResp = await fetch(`${webBase}/api/system`);
  assert.equal(sysResp.status, 200);
  const sysJson = await sysResp.json();
  assert.equal(sysJson.models_dir, modelsDir);
  assert.equal(sysJson.trihelix_bin, mockServerPath);

  const catResp = await fetch(`${webBase}/api/catalog`);
  assert.equal(catResp.status, 200);
  const catJson = await catResp.json();
  assert.equal(catJson.length, 7);

  // 2b. Cross-origin CSRF protection returns 403
  for (const pathPost of ["/api/download", "/api/server/start"]) {
    const csrfResp = await fetch(`${webBase}${pathPost}`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Origin: "https://evil.example" },
      body: "{}",
    });
    assert.equal(csrfResp.status, 403, `Expected 403 CSRF rejection for ${pathPost}`);
  }

  // 2c. Direct `.xdna` and `.gguf` download -> appears in /api/models & passes /api/inspect
  for (const [fname, urlSuffix] of [
    ["direct-model.xdna", "/direct/sample.xdna"],
    ["direct-model.gguf", "/direct/sample.gguf"],
  ]) {
    const dlResp = await fetch(`${webBase}/api/download`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source: "url", url: `${hfEndpoint}${urlSuffix}`, filename: fname }),
    });
    assert.equal(dlResp.status, 202);
    const { job_id } = await dlResp.json();
    assert.ok(job_id > 0);

    await waitFor(async () => {
      const jr = await fetch(`${webBase}/api/jobs`);
      const jobs = await jr.json();
      const job = jobs.find((j) => j.id === job_id);
      if (job && job.state === "failed") throw new Error(`Job #${job_id} failed: ${job.error}`);
      return job && job.state === "succeeded";
    }, { label: `download job ${fname}` });
  }

  const modelsAfterDirect = await (await fetch(`${webBase}/api/models`)).json();
  const xdnaEntry = modelsAfterDirect.find((m) => m.name === "direct-model.xdna");
  const ggufEntry = modelsAfterDirect.find((m) => m.name === "direct-model.gguf");
  assert.ok(xdnaEntry && xdnaEntry.valid, "direct-model.xdna missing or invalid in /api/models");
  assert.ok(ggufEntry && ggufEntry.valid, "direct-model.gguf missing or invalid in /api/models");
  assert.equal(sha256Hex(fs.readFileSync(xdnaEntry.path)), xdnaSha);

  const inspectDirect = await fetch(`${webBase}/api/inspect`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path: xdnaEntry.path }),
  });
  assert.equal(inspectDirect.status, 200);
  const inspectDirectJson = await inspectDirect.json();
  assert.equal(inspectDirectJson.checksum_ok, true);
  assert.equal(inspectDirectJson.all_aligned_4k, true);
  assert.equal(inspectDirectJson.arch, "cascade3");

  // 2d. HF BF16 Safetensors selective download verification
  const hfDlResp = await fetch(`${webBase}/api/download`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ source: "hf", id_or_repo: "org/bf16-demo", rev: "main" }),
  });
  assert.equal(hfDlResp.status, 202);
  const { job_id: hfJobId } = await hfDlResp.json();

  const hfJob = await waitFor(async () => {
    const jobs = await (await fetch(`${webBase}/api/jobs`)).json();
    const j = jobs.find((x) => x.id === hfJobId);
    if (j && j.state === "failed") throw new Error(`HF job failed: ${j.error}`);
    return j && j.state === "succeeded" ? j : null;
  }, { label: "HF Safetensors download" });

  const hfDir = hfJob.output_path;
  assert.ok(fs.existsSync(path.join(hfDir, "config.json")));
  assert.ok(fs.existsSync(path.join(hfDir, "tokenizer.json")));
  assert.ok(fs.existsSync(path.join(hfDir, "model.safetensors")));
  assert.ok(!fs.existsSync(path.join(hfDir, "original", "consolidated.00.pth")));
  assert.ok(!fs.existsSync(path.join(hfDir, "onnx", "model.onnx")));
  assert.ok(!fs.existsSync(path.join(hfDir, "pytorch_model.bin")));
  assert.ok(!hfRequests.some((u) => u.includes("original") || u.includes("onnx") || u.includes("pytorch_model.bin")));

  const modelsAfterDl = await (await fetch(`${webBase}/api/models`)).json();
  assert.ok(modelsAfterDl.some((m) => m.name === "direct-model.xdna" && m.kind === "xdna" && m.valid));

  // Verify GET /api/jobs + live GET /app.js newest-first ordering contract across completed jobs
  const jobsAfterDlResp = await fetch(`${webBase}/api/jobs`);
  assert.equal(jobsAfterDlResp.status, 200);
  const jobsAfterDl = await jobsAfterDlResp.json();
  assert.ok(Array.isArray(jobsAfterDl) && jobsAfterDl.length >= 3, `expected >= 3 jobs in /api/jobs, got ${jobsAfterDl?.length}`);
  for (let i = 0; i + 1 < jobsAfterDl.length; i++) {
    assert.ok(
      jobsAfterDl[i].id > jobsAfterDl[i + 1].id,
      `GET /api/jobs must return strictly descending IDs: jobs[${i}].id (${jobsAfterDl[i].id}) <= jobs[${i + 1}].id (${jobsAfterDl[i + 1].id})`
    );
  }
  const liveAppJsResp = await fetch(`${webBase}/app.js`);
  assert.equal(liveAppJsResp.status, 200);
  const liveAppJs = await liveAppJsResp.text();
  assert.ok(liveAppJs.includes("state.jobs[0]"), "live GET /app.js missing state.jobs[0]");
  assert.ok(liveAppJs.includes("state.jobs.slice(0, 8)"), "live GET /app.js missing state.jobs.slice(0, 8)");

  // 2e. Launch `trihelix` server -> logs/health ready -> JSON & SSE /api/chat -> stop server
  const srvStartResp = await fetch(`${webBase}/api/server/start`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      serve_cmd: "serve-cascade3",
      model_path: xdnaEntry.path,
      host: "127.0.0.1",
      port: infPort,
      no_npu: true,
    }),
  });
  assert.equal(srvStartResp.status, 202);

  await waitFor(async () => {
    const r = await fetch(`${webBase}/api/server/logs`);
    if (!r.ok) return false;
    const data = await r.json();
    return data.state === "ready" && data.health_ok === true && data.logs.some((l) => l.includes("listening on"));
  }, { label: "managed server ready & /api/server/logs" });

  // Non-streaming JSON /api/chat
  const chatSyncResp = await fetch(`${webBase}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ messages: [{ role: "user", content: "ping" }], stream: false }),
  });
  assert.equal(chatSyncResp.status, 200);
  const chatSyncJson = await chatSyncResp.json();
  assert.equal(chatSyncJson.choices[0].message.content, "sync-reply-ok");

  // Streaming SSE /api/chat
  const chatSseResp = await fetch(`${webBase}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ messages: [{ role: "user", content: "stream" }], stream: true }),
  });
  assert.equal(chatSseResp.status, 200);
  assert.ok((chatSseResp.headers.get("content-type") || "").includes("text/event-stream"));
  const sseBody = await chatSseResp.text();
  assert.ok(sseBody.includes("hello ") && sseBody.includes("trihelix") && sseBody.includes("data: [DONE]"));

  // Stop server cleanly
  const stopResp = await fetch(`${webBase}/api/server/stop`, { method: "POST", body: "{}" });
  assert.equal(stopResp.status, 200);
  const sysAfterStop = await (await fetch(`${webBase}/api/system`)).json();
  assert.equal(sysAfterStop.server.state, "stopped");
});

// =============================================================================
// 3. Real-Binary CLI & TUI Snapshot Checks
// =============================================================================

test("Real-binary TUI --demo --snapshot renders full, compact, small-guard, and mono modes", () => {
  assert.ok(fs.existsSync(TRIHELIX_BIN), `Missing built binary at ${TRIHELIX_BIN}`);

  const runSnap = (cols, rows, extraArgs = [], extraEnv = {}) => {
    const res = spawnSync(TRIHELIX_BIN, ["tui", "--demo", "--snapshot", "-", ...extraArgs], {
      cwd: REPO_ROOT,
      encoding: "utf8",
      env: { ...process.env, COLUMNS: String(cols), LINES: String(rows), ...extraEnv },
    });
    assert.equal(res.status, 0, `tui snapshot (${cols}x${rows}) exited ${res.status}: ${res.stderr}`);
    return res.stdout;
  };

  // Full 128x36 TrueColor layout
  const full = runSnap(128, 36, ["--color", "truecolor"]);
  assert.ok(full.length > 4096, "full snapshot must not be truncated at 4096 bytes");
  assert.ok(full.includes("\u2580"), "TrueColor full layout must contain half-block emblem ▀");
  assert.ok(full.includes("TriHelix v1.0.0"));
  assert.ok(full.includes("1 Overview") && full.includes("2 Catalog") && full.includes("5 Logs"));
  assert.ok(full.includes("Dec 142") && full.includes("1,210"), "4-tile telemetry strip expected");
  assert.ok(full.includes("VRAM: \u2014"), "unavailable VRAM must render as em-dash —");
  assert.ok(full.includes("Wait 0"), "real 0 waiting count must render as 0");

  // Compact 72x23 layout
  const compact = runSnap(72, 23, ["--color", "truecolor"]);
  assert.ok(compact.includes("1 Overview") && compact.includes("[ready]"));

  // Small terminal guard <72x23
  const small = runSnap(60, 20, ["--color", "truecolor"]);
  assert.ok(small.includes("Terminal too small") && small.includes("72x23"));

  // Mono fallback: no 24-bit SGR escapes and no half-block TrueColor emblem
  const mono = runSnap(128, 36, ["--color", "mono"]);
  assert.ok(!mono.includes("\x1b[38;2;"), "mono mode must not emit 24-bit foreground escapes");
  assert.ok(!mono.includes("\u2580"), "mono mode must fall back from half-block TrueColor emblem");
  assert.ok(mono.includes("TriHelix v1.0.0"));
});

test("Real-binary CLI: trihelix models --json, info --json, and pull against mock HF server", async (t) => {
  assert.ok(fs.existsSync(TRIHELIX_BIN), `Missing built binary at ${TRIHELIX_BIN}`);

  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "trihelix-e2e-cli-"));
  const modelsDir = path.join(tmpRoot, "models");
  fs.mkdirSync(modelsDir, { recursive: true });

  const xdnaBuf = buildValidXdnaBuffer({ arch: "embeddinggemma2", tensorName: "emb.proj", cos: 0.9994, rmse: 0.0042 });
  const xdnaPath = path.join(modelsDir, "embed-test.xdna");
  fs.writeFileSync(xdnaPath, xdnaBuf);

  const hfConfig = Buffer.from(JSON.stringify({ model_type: "gemma" }));
  const hfWeight = Buffer.from("CLI_PULL_SAFETENSORS_BYTES");
  const hfWeightSha = sha256Hex(hfWeight);

  const mockHf = http.createServer((req, res) => {
    const urlPath = (req.url || "/").split("?")[0];
    if (urlPath === "/api/models/org/cli-pull-demo/revision/main") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ sha: "mainsha" }));
      return;
    }
    if (urlPath === "/api/models/org/cli-pull-demo/tree/main") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify([
        { type: "file", path: "config.json", size: hfConfig.length },
        { type: "file", path: "model.safetensors", size: hfWeight.length, lfs: { oid: hfWeightSha, size: hfWeight.length } },
        { type: "file", path: "onnx/skip.onnx", size: 512 },
      ]));
      return;
    }
    if (urlPath === "/org/cli-pull-demo/resolve/mainsha/config.json") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(hfConfig);
      return;
    }
    if (urlPath === "/org/cli-pull-demo/resolve/mainsha/model.safetensors") {
      res.writeHead(200, { "Content-Type": "application/octet-stream" });
      res.end(hfWeight);
      return;
    }
    res.writeHead(404);
    res.end("not found");
  });

  await new Promise((resolve) => mockHf.listen(0, "127.0.0.1", resolve));
  const hfPort = mockHf.address().port;
  const hfEndpoint = `http://127.0.0.1:${hfPort}`;

  t.after(async () => {
    await new Promise((resolve) => mockHf.close(() => resolve()));
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  });

function runCliAsync(args, env = {}, timeoutMs = 15000) {
  return new Promise((resolve, reject) => {
    const child = spawn(TRIHELIX_BIN, args, {
      cwd: REPO_ROOT,
      env: { ...process.env, ...env },
      stdio: ["ignore", "pipe", "pipe"],
    });
    const out = [];
    const err = [];
    child.stdout.on("data", (d) => out.push(d.toString("utf8")));
    child.stderr.on("data", (d) => err.push(d.toString("utf8")));
    const timer = setTimeout(() => {
      try {
        child.kill("SIGKILL");
      } catch {
        // ignore
      }
      reject(new Error(`Command timed out after ${timeoutMs}ms: trihelix ${args.join(" ")}`));
    }, timeoutMs);
    child.on("error", (e) => {
      clearTimeout(timer);
      reject(e);
    });
    child.on("exit", (status, signal) => {
      clearTimeout(timer);
      resolve({
        status,
        signal,
        stdout: out.join(""),
        stderr: err.join(""),
      });
    });
  });
}

// 1. `trihelix pull` against mock HF server (async spawn so mockHf event loop stays responsive)
  const pullRes = await runCliAsync(["pull", "org/cli-pull-demo", "--out", modelsDir], {
    HF_ENDPOINT: hfEndpoint,
    TRIHELIX_HF_ENDPOINT: hfEndpoint,
  });
  assert.equal(pullRes.status, 0, `trihelix pull failed: ${pullRes.stdout}\n${pullRes.stderr}`);
  assert.ok(pullRes.stdout.includes("trihelix pull: DONE"));
  assert.ok(pullRes.stdout.includes("sha256 : verified"));
  const pulledDir = path.join(modelsDir, "org_cli-pull-demo");
  assert.ok(fs.existsSync(path.join(pulledDir, "config.json")));
  assert.ok(fs.existsSync(path.join(pulledDir, "model.safetensors")));
  assert.ok(!fs.existsSync(path.join(pulledDir, "onnx", "skip.onnx")));

  // 2. `trihelix models --dir <temp_models_dir> --json`
  const modelsRes = spawnSync(TRIHELIX_BIN, ["models", "--dir", modelsDir, "--json"], {
    cwd: REPO_ROOT,
    encoding: "utf8",
  });
  assert.equal(modelsRes.status, 0, `trihelix models failed: ${modelsRes.stderr}`);
  const modelsJson = JSON.parse(modelsRes.stdout);
  assert.equal(modelsJson.count, 2);
  const scannedXdna = modelsJson.models.find((m) => m.name === "embed-test.xdna");
  const scannedSt = modelsJson.models.find((m) => m.kind === "safetensors");
  assert.ok(scannedXdna && scannedXdna.valid && scannedXdna.xdna_arch === "embeddinggemma2");
  assert.ok(scannedSt && scannedSt.safetensors_model_type === "gemma" && scannedSt.safetensors_shards === 1);

  // 3. `trihelix info <valid.xdna> --json`
  const infoRes = spawnSync(TRIHELIX_BIN, ["info", xdnaPath, "--json"], {
    cwd: REPO_ROOT,
    encoding: "utf8",
  });
  assert.equal(infoRes.status, 0, `trihelix info failed: ${infoRes.stderr}`);
  const infoJson = JSON.parse(infoRes.stdout);
  assert.equal(infoJson.version, 1);
  assert.equal(infoJson.checksum_ok, true);
  assert.equal(infoJson.all_aligned_4k, true);
  assert.equal(infoJson.arch, "embeddinggemma2");
  assert.equal(infoJson.n_tensors, 1);
  assert.equal(infoJson.tensors[0].name, "emb.proj");
});
