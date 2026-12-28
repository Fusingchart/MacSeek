import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const HTML_PATH = path.resolve(__dirname, "../web/index.html");

function extractScript(html) {
  const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map((m) => m[1]);
  assert.ok(scripts.length > 0, "Expected <script> block in web/index.html");
  return scripts[scripts.length - 1];
}

// Lightweight DOM shim with mutation tracking for testing web/index.html in Node.
class MockNode {
  constructor(nodeType, tagName = null) {
    this.nodeType = nodeType;
    this.tagName = tagName ? tagName.toUpperCase() : null;
    this.parentNode = null;
    this.childNodes = [];
    this.listeners = new Map();
  }
  get children() {
    return this.childNodes.filter((n) => n.nodeType === 1);
  }
  get firstChild() {
    return this.childNodes[0] || null;
  }
  appendChild(node) {
    if (node.nodeType === 11) {
      const moved = [...node.childNodes];
      for (const c of moved) this.appendChild(c);
      return node;
    }
    if (node.parentNode) {
      const idx = node.parentNode.childNodes.indexOf(node);
      if (idx >= 0) node.parentNode.childNodes.splice(idx, 1);
    }
    node.parentNode = this;
    this.childNodes.push(node);
    return node;
  }
  append(...nodes) {
    for (const n of nodes) this.appendChild(n);
  }
  replaceChildren(...nodes) {
    for (const c of this.childNodes) c.parentNode = null;
    this.childNodes = [];
    for (const n of nodes) this.appendChild(n);
  }
  remove() {
    if (!this.parentNode) return;
    const idx = this.parentNode.childNodes.indexOf(this);
    if (idx >= 0) this.parentNode.childNodes.splice(idx, 1);
    this.parentNode = null;
  }
  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(fn);
  }
  dispatchEvent(ev) {
    ev.target = ev.target || this;
    ev.currentTarget = this;
    const fns = this.listeners.get(ev.type) || [];
    for (const fn of fns) fn(ev);
  }
}

class MockText extends MockNode {
  constructor(data) {
    super(3);
    this.data = String(data);
    this.appendDataCount = 0;
  }
  appendData(s) {
    this.data += String(s);
    this.appendDataCount++;
  }
  get textContent() {
    return this.data;
  }
  set textContent(v) {
    this.data = String(v);
  }
}

class MockFragment extends MockNode {
  constructor() {
    super(11);
  }
}

class MockElement extends MockNode {
  constructor(tagName) {
    super(1, tagName);
    this.id = "";
    this.className = "";
    this.dataset = {};
    this.attributes = new Map();
    this.style = {};
    this.value = "";
    this.scrollTop = 0;
    this.scrollHeight = 1000;
    this.clientHeight = 1000;
    this._open = false;
    this._rawInnerHTML = null;
    this.innerHTMLWrites = 0;
    this.classList = {
      toggle: (cls, force) => {
        const set = new Set(this.className.split(/\s+/).filter(Boolean));
        const has = set.has(cls);
        const add = force === undefined ? !has : Boolean(force);
        if (add) set.add(cls);
        else set.delete(cls);
        this.className = [...set].join(" ");
      },
      remove: (...classes) => {
        const set = new Set(this.className.split(/\s+/).filter(Boolean));
        for (const cls of classes) set.delete(cls);
        this.className = [...set].join(" ");
      },
      contains: (cls) => this.className.split(/\s+/).includes(cls),
    };
  }
  get open() {
    return this._open;
  }
  set open(v) {
    this._open = Boolean(v);
  }
  setAttribute(k, v) {
    this.attributes.set(k, String(v));
    if (k === "id") this.id = String(v);
    if (k === "class") this.className = String(v);
    if (k.startsWith("data-")) this.dataset[k.slice(5)] = String(v);
  }
  getAttribute(k) {
    return this.attributes.get(k) ?? null;
  }
  removeAttribute(k) {
    this.attributes.delete(k);
    if (k === "id") this.id = "";
    if (k === "class") this.className = "";
    if (k.startsWith("data-")) delete this.dataset[k.slice(5)];
  }
  get innerHTML() {
    if (this._rawInnerHTML !== null && this.childNodes.length === 0) {
      return this._rawInnerHTML;
    }
    return this.childNodes
      .map((n) => (n.nodeType === 3 ? n.data : n.outerHTML))
      .join("");
  }
  set innerHTML(html) {
    this.innerHTMLWrites++;
    for (const c of this.childNodes) c.parentNode = null;
    this.childNodes = [];
    this._rawInnerHTML = String(html);
  }
  get outerHTML() {
    const tag = this.tagName.toLowerCase();
    const attrs = [];
    if (this.className) attrs.push(`class="${this.className}"`);
    for (const [k, v] of Object.entries(this.dataset)) {
      attrs.push(`data-${k}="${v}"`);
    }
    if (tag === "details" && this._open) attrs.push("open");
    if (this.style.width) attrs.push(`style="width:${this.style.width}"`);
    const attrStr = attrs.length ? " " + attrs.join(" ") : "";
    return `<${tag}${attrStr}>${this.innerHTML}</${tag}>`;
  }
  get textContent() {
    if (this._rawInnerHTML !== null && this.childNodes.length === 0) {
      return this._rawInnerHTML.replace(/<[^>]+>/g, "");
    }
    return this.childNodes.map((n) => n.textContent).join("");
  }
  set textContent(v) {
    this._rawInnerHTML = null;
    for (const c of this.childNodes) c.parentNode = null;
    this.childNodes = [];
    const s = String(v);
    if (s) this.appendChild(new MockText(s));
  }
  focus() {}
  click() {
    this.dispatchEvent({ type: "click", preventDefault() {} });
  }
  requestSubmit() {
    this.dispatchEvent({ type: "submit", preventDefault() {} });
  }
  matches(sel) {
    if (sel.startsWith(".")) return this.classList.contains(sel.slice(1));
    if (sel.startsWith("#")) return this.id === sel.slice(1);
    return this.tagName.toLowerCase() === sel.toLowerCase();
  }
  querySelector(sel) {
    for (const c of this.children) {
      if (c.matches(sel)) return c;
      const found = c.querySelector(sel);
      if (found) return found;
    }
    return null;
  }
  querySelectorAll(sel) {
    const out = [];
    for (const c of this.children) {
      if (c.matches(sel)) out.push(c);
      out.push(...c.querySelectorAll(sel));
    }
    return out;
  }
}

function createHarness(initialMsgs = []) {
  const byId = new Map();
  const makeEl = (id, tag = "div") => {
    const el = new MockElement(tag);
    el.id = id;
    byId.set(id, el);
    return el;
  };
  for (const id of [
    "chat", "log", "fields", "f-stop", "f-budget", "system", "tools-json", "tools-bar", "tools-status",
    "tools-format", "tools-clear", "tools-err", "composer-err",
    "schema-box", "schema-name", "schema-body", "schema-status", "schema-format",
    "resetdefaults", "greedy",
    "togglesettings", "main", "composer", "input", "attach", "file-input", "send", "hint-left",
    "attach-err", "attach-err-msg", "attach-err-close", "attach-tray", "tray-budget", "tray-tiles",
    "zoom-modal", "zoom-caption", "zoom-close", "zoom-img",
    "newchat", "dot", "phase", "model", "ctx", "ctxmax", "lastspeed",
    "e-phase", "e-prefill", "e-decode", "e-ctx", "e-req", "e-vision", "e-spec",
    "e-pressure", "e-engram", "e-memory", "e-quant",
    "d-engram-cache", "d-engram-src", "d-engram-fetch", "d-q-rgu", "d-q-rd",
    "d-q-she", "d-dense", "d-ram", "d-comp",
    "api-base", "api-curl",
    "f-temperature", "f-top_p", "f-top_k", "f-min_p", "f-presence_penalty",
    "f-frequency_penalty", "f-repetition_penalty", "f-repeat_last_n",
    "f-max_tokens", "f-seed",
  ]) {
    makeEl(id, id === "input" || id === "system" || id === "tools-json" || id === "schema-body" ? "textarea" : id === "composer" ? "form" : "div");
  }
  for (const id of ["api-base", "api-curl"]) {
    byId.get(id).appendChild(new MockElement("code"));
  }

  const storage = new Map();
  if (initialMsgs.length) {
    storage.set("macseek.chat", JSON.stringify(initialMsgs));
  }

  const rafQueue = [];
  let nextRafId = 1;
  const timers = new Map();
  let nextTimerId = 1;
  const docListeners = new Map();

  const document = {
    documentElement: new MockElement("html"),
    body: new MockElement("body"),
    execCommand: () => false,
    createElement: (tag) => new MockElement(tag),
    createTextNode: (data) => new MockText(data),
    createDocumentFragment: () => new MockFragment(),
    querySelector: (sel) => {
      if (sel.startsWith("#")) {
        const parts = sel.trim().split(/\s+/);
        let cur = byId.get(parts[0].slice(1)) || null;
        for (let i = 1; i < parts.length && cur; i++) cur = cur.querySelector(parts[i]);
        return cur;
      }
      return null;
    },
    querySelectorAll: () => [],
    addEventListener: (type, fn) => {
      if (!docListeners.has(type)) docListeners.set(type, []);
      docListeners.get(type).push(fn);
    },
    dispatchEvent: (ev) => {
      for (const fn of docListeners.get(ev.type) || []) fn(ev);
    },
  };

  let fetchImpl = async () => ({
    ok: true,
    json: async () => ({
      phase: "idle", model: "test", context_used: 0, context_max: 4096, requests: 0, last: {},
    }),
  });

  const copied = [];
  let clipboardImpl = async (t) => copied.push(t);
  const context = vm.createContext({
    document,
    location: { origin: "http://127.0.0.1:8080" },
    innerHeight: 900,
    localStorage: {
      getItem: (k) => (storage.has(k) ? storage.get(k) : null),
      setItem: (k, v) => storage.set(k, String(v)),
    },
    navigator: {
      clipboard: { writeText: (t) => clipboardImpl(t) },
    },
    matchMedia: () => ({ matches: false, addEventListener: () => {} }),
    requestAnimationFrame: (cb) => {
      const id = nextRafId++;
      rafQueue.push({ id, cb, cancelled: false });
      return id;
    },
    cancelAnimationFrame: (id) => {
      const entry = rafQueue.find((r) => r.id === id);
      if (entry) entry.cancelled = true;
    },
    setInterval: () => 1,
    clearInterval: () => {},
    setTimeout: (fn, ms) => {
      const id = nextTimerId++;
      timers.set(id, { fn, ms });
      return id;
    },
    clearTimeout: (id) => {
      timers.delete(id);
    },
    performance,
    AbortController,
    TextDecoder,
    fetch: (...args) => fetchImpl(...args),
    console,
  });

  const html = fs.readFileSync(HTML_PATH, "utf8");
  const script = extractScript(html);
  // Expose internal state helpers for testing without modifying web/index.html.
  const instrumented = `${script}\n;globalThis.__test = { getMsgs: () => msgs, setMsgs: (m) => { msgs = m; }, getBusy: () => busy, getStaged: () => staged, setStaged: (s) => { staged = s; }, getVisionEnabled: () => visionEnabled, getVisionLimits: () => visionLimits, prefs, toolDrafts, buildBody, updateCurl, md, esc, metaHtml, render, renderSoon, renderTray, loadProps, refreshStats, safeImageUrl, patchActiveMessage, finalizeActiveMessage, appendMessage, generate };`;
  vm.runInContext(instrumented, context);

  return {
    log: byId.get("log"),
    byId,
    document,
    copied,
    setClipboard: (fn) => { clipboardImpl = fn; },
    storage,
    api: context.__test,
    setFetch: (fn) => { fetchImpl = fn; },
    flushRaf: () => {
      const batch = rafQueue.splice(0);
      for (const item of batch) {
        if (!item.cancelled) item.cb();
      }
    },
    flushTimers: () => {
      const entries = [...timers.entries()];
      timers.clear();
      for (const [, t] of entries) t.fn();
    },
    pendingTimerCount: () => timers.size,
    pendingRafCount: () => rafQueue.filter((r) => !r.cancelled).length,
  };
}

function makeSseResponse(chunks) {
  const enc = new TextEncoder();
  let idx = 0;
  return {
    ok: true,
    body: {
      getReader() {
        return {
          async read() {
            if (idx >= chunks.length) return { value: undefined, done: true };
            return { value: enc.encode(chunks[idx++]), done: false };
          },
        };
      },
    },
  };
}

test("streaming frames mutate only the active .msg node and never replace #log.innerHTML", async () => {
  const history = [];
  for (let i = 0; i < 10; i++) {
    history.push({ role: "user", content: `Prompt ${i}` });
    history.push({ role: "assistant", content: `Answer **${i}**`, reasoning: `Thought ${i}` });
  }
  const h = createHarness(history);
  const initialNodes = [...h.log.children];
  assert.equal(initialNodes.length, 20);
  const initialLogInnerHTMLWrites = h.log.innerHTMLWrites;

  // Submit a new prompt and stream reasoning + content deltas.
  const sseChunks = [
    `data: ${JSON.stringify({ choices: [{ delta: { reasoning_content: "Step 1: " } }] })}\n\n`,
    `data: ${JSON.stringify({ choices: [{ delta: { reasoning_content: "analyze." } }] })}\n\n`,
    `data: ${JSON.stringify({ choices: [{ delta: { content: "Hello " } }] })}\n\n`,
    `data: ${JSON.stringify({ choices: [{ delta: { content: "**world**" } }] })}\n\n`,
    `data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: "stop" }], timings: { prompt_n: 50, cache_n: 40, prompt_per_second: 120.5, predicted_n: 4, predicted_per_second: 32.1 } })}\n\n`,
    `data: [DONE]\n\n`,
  ];

  // Controlled reader so we can flush rAF between chunks.
  const enc = new TextEncoder();
  let step = 0;
  let releaseNext = null;
  h.setFetch(async (url) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      return {
        ok: true,
        body: {
          getReader() {
            return {
              read() {
                return new Promise((resolve) => {
                  releaseNext = () => {
                    if (step >= sseChunks.length) resolve({ value: undefined, done: true });
                    else resolve({ value: enc.encode(sseChunks[step++]), done: false });
                  };
                });
              },
            };
          },
        },
      };
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });

  h.byId.get("input").value = "New question";
  h.byId.get("composer").requestSubmit();

  // User + live assistant placeholder appended without touching historical nodes.
  assert.equal(h.log.children.length, 22);
  const userNode = h.log.children[20];
  const activeNode = h.log.children[21];
  for (let i = 0; i < 20; i++) {
    assert.strictEqual(h.log.children[i], initialNodes[i], `Historical node ${i} must keep object identity`);
  }
  assert.equal(h.log.innerHTMLWrites, initialLogInnerHTMLWrites, "#log.innerHTML must NOT be written on append");

  // Stream each chunk and flush rAF.
  for (let c = 0; c <= sseChunks.length; c++) {
    await new Promise((r) => setImmediate(r));
    if (releaseNext) {
      const fn = releaseNext;
      releaseNext = null;
      fn();
    }
    await new Promise((r) => setImmediate(r));
    h.flushRaf();
    assert.equal(h.log.innerHTMLWrites, initialLogInnerHTMLWrites, "#log.innerHTML must NOT be written during streaming");
    assert.strictEqual(h.log.children[20], userNode, "Appended user node must keep identity");
    assert.strictEqual(h.log.children[21], activeNode, "Active assistant node must keep identity");
    for (let i = 0; i < 20; i++) {
      assert.strictEqual(h.log.children[i], initialNodes[i], `Historical node ${i} must keep identity on frame ${c}`);
    }
  }

  // Finalized active message has reasoning, content, meta, tools, and no cursor.
  const think = activeNode.querySelector("details");
  assert.ok(think, "Active node should have <details class='think'>");
  assert.equal(think.open, false, "Untouched thinking panel should auto-collapse on first content token");
  assert.equal(think.querySelector(".tbody").textContent, "Step 1: analyze.");
  assert.equal(think.querySelector("summary").textContent, "THINKING · 16 CH");
  assert.equal(activeNode.querySelector(".slot-content").innerHTML, "<p>Hello <b>world</b></p>");
  assert.equal(activeNode.querySelector(".slot-cursor").innerHTML, "");
  assert.ok(activeNode.querySelector(".slot-meta").innerHTML.includes("PROMPT <b>50</b> (40 CACHED)"));
  assert.ok(activeNode.querySelector(".slot-tools").innerHTML.includes('data-act="copy" data-i="21"'));
});

test("manual user toggle on <details class='think'> prevents auto-collapse on first content token", () => {
  const h = createHarness();
  const a = { role: "assistant", content: "", reasoning: "" };
  h.api.getMsgs().push(a);
  h.api.appendMessage(a, 0, true);

  // First reasoning delta opens panel by default.
  a.reasoning += "Initial thought";
  h.api.patchActiveMessage();
  const activeNode = h.log.children[0];
  const details = activeNode.querySelector("details");
  assert.ok(details);
  assert.equal(details.open, true);
  const tbodyTextNode = details.querySelector(".tbody").firstChild;

  // User manually closes then re-opens the panel before content arrives.
  details.open = false;
  details.dispatchEvent({ type: "toggle" });
  details.open = true;
  details.dispatchEvent({ type: "toggle" });

  // More reasoning appends via appendData without recreating <details> or Text node.
  a.reasoning += " continued";
  h.api.patchActiveMessage();
  assert.strictEqual(activeNode.querySelector("details"), details);
  assert.strictEqual(details.querySelector(".tbody").firstChild, tbodyTextNode);
  assert.equal(tbodyTextNode.textContent, "Initial thought continued");
  assert.equal(details.querySelector("summary").textContent, "THINKING · 25 CH");

  // First content token arrives: panel must stay open because user manually toggled it.
  a.content += "Final answer";
  h.api.patchActiveMessage();
  assert.equal(details.open, true, "Manually toggled thinking panel must stay open when content arrives");

  // Finalization also respects manual toggle.
  h.api.finalizeActiveMessage();
  assert.equal(details.open, true, "Manually toggled thinking panel must stay open after finalization");
});

test("prefill progress updates label and bar in place and clears on first token", () => {
  const h = createHarness();
  const a = { role: "assistant", content: "", reasoning: "" };
  h.api.getMsgs().push(a);
  h.api.appendMessage(a, 0, true);
  const activeNode = h.log.children[0];

  a.progress = "512 / 2,048";
  a.progressPct = 25;
  h.api.patchActiveMessage();
  const bar = activeNode.querySelector(".progress").firstChild;
  const label = activeNode.querySelector(".slot-progress").querySelector("b");
  assert.equal(label.textContent, "512 / 2,048");
  assert.equal(bar.style.width, "25%");

  // Second poll updates the same DOM elements in place.
  a.progress = "1,536 / 2,048";
  a.progressPct = 75;
  h.api.patchActiveMessage();
  assert.strictEqual(activeNode.querySelector(".progress").firstChild, bar);
  assert.strictEqual(activeNode.querySelector(".slot-progress").querySelector("b"), label);
  assert.equal(label.textContent, "1,536 / 2,048");
  assert.equal(bar.style.width, "75%");

  // First token clears progress.
  delete a.progress;
  delete a.progressPct;
  a.content = "Hi";
  h.api.patchActiveMessage();
  assert.equal(activeNode.querySelector(".slot-progress").innerHTML, "");
});

test("transcript actions (copy, del, edit, #newchat, Alt+Shift+N) keep data-i and .who .n aligned", async () => {
  const h = createHarness([
    { role: "user", content: "First" },
    { role: "assistant", content: "Second" },
    { role: "user", content: "Third" },
    { role: "assistant", content: "Fourth" },
  ]);

  // COPY
  const copyBtn = { dataset: { act: "copy", i: "1" }, textContent: "COPY", closest: () => copyBtn };
  h.log.dispatchEvent({ type: "click", target: copyBtn });
  await new Promise((r) => setImmediate(r));
  assert.deepEqual(h.copied, ["Second"]);

  // DEL index 1 -> indices re-align to 0, 1, 2
  const delBtn = { dataset: { act: "del", i: "1" }, closest: () => delBtn };
  h.log.dispatchEvent({ type: "click", target: delBtn });
  assert.equal(h.log.children.length, 3);
  assert.deepEqual(h.log.children.map((n) => n.dataset.i), ["0", "1", "2"]);
  assert.deepEqual(h.log.children.map((n) => n.querySelector(".who").innerHTML), [
    '<span class="n">01</span><span>USER</span>',
    '<span class="n">02</span><span>USER</span>',
    '<span class="n">03</span><span>MODEL</span>',
  ]);

  // EDIT index 1 -> populates #input and truncates msgs to [0]
  const editBtn = { dataset: { act: "edit", i: "1" }, closest: () => editBtn };
  h.log.dispatchEvent({ type: "click", target: editBtn });
  assert.equal(h.byId.get("input").value, "Third");
  assert.equal(h.log.children.length, 1);
  assert.equal(h.log.children[0].dataset.i, "0");

  // Alt+Shift+N -> first press arms #newchat two-step confirmation, second press clears and renders .empty
  h.document.dispatchEvent({ type: "keydown", altKey: true, shiftKey: true, key: "N", code: "KeyN", preventDefault() {} });
  assert.equal(h.byId.get("newchat").dataset.confirm, "true");
  assert.equal(h.api.getMsgs().length, 1);
  h.document.dispatchEvent({ type: "keydown", altKey: true, shiftKey: true, key: "N", code: "KeyN", preventDefault() {} });
  assert.equal(h.api.getMsgs().length, 0);
  assert.ok(h.log.innerHTML.includes('class="empty"'));
});

test("regen and Escape abort keep DOM aligned and finalize active message", async () => {
  const h = createHarness([
    { role: "user", content: "Question 1" },
    { role: "assistant", content: "Old answer" },
  ]);

  let abortSignal = null;
  h.setFetch(async (url, opts) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      abortSignal = opts.signal;
      return new Promise((_, reject) => {
        abortSignal.addEventListener("abort", () => {
          const err = new Error("Aborted");
          err.name = "AbortError";
          reject(err);
        });
      });
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });

  // Trigger REGEN on index 1
  const regenBtn = { dataset: { act: "regen", i: "1" }, closest: () => regenBtn };
  h.log.dispatchEvent({ type: "click", target: regenBtn });
  assert.equal(h.api.getBusy(), true);
  assert.equal(h.log.children.length, 2);
  assert.equal(h.log.children[0].dataset.i, "0");
  assert.equal(h.log.children[1].dataset.i, "1");
  assert.ok(h.log.children[1].querySelector(".slot-cursor").innerHTML.includes('class="cursor"'));

  // Press Escape to abort
  h.document.dispatchEvent({ type: "keydown", key: "Escape" });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  assert.equal(h.api.getBusy(), false);
  assert.equal(h.log.children[1].querySelector(".slot-cursor").innerHTML, "");
  assert.ok(h.log.children[1].querySelector(".slot-meta").innerHTML.includes("FINISH <b>STOPPED</b>"));
  assert.ok(h.log.children[1].querySelector(".slot-tools").innerHTML.includes('data-act="regen" data-i="1"'));
});

test("completed message HTML matches baseline msgHtml across all Markdown and metadata elements", () => {
  const richContent = [
    "# Heading One",
    "## Heading Two",
    "Paragraph with `inline` and **bold** and *italic* and [link](https://example.com).",
    "",
    "- bullet one",
    "- bullet two",
    "",
    "1. ordered one",
    "2. ordered two",
    "",
    "> quoted line",
    "",
    "| Col A | Col B |",
    "| --- | --- |",
    "| 1 | 2 |",
    "",
    "```js",
    "const x = a < b && c > d;",
    "```",
    "",
    "---",
  ].join("\n");

  const msgs = [
    { role: "user", content: "Hello <world>\nLine 2" },
    {
      role: "assistant",
      reasoning: "Check <tags> & quotes",
      content: richContent,
      error: "timeout <500>",
      meta: {
        ttft: 1230,
        finish: "length",
        t: { prompt_n: 100, cache_n: 20, prompt_per_second: 500.2, predicted_n: 42, predicted_per_second: 18.75 },
      },
    },
  ];
  const h = createHarness(msgs);

  // User message
  const uNode = h.log.children[0];
  assert.equal(uNode.tagName, "ARTICLE");
  assert.equal(uNode.className, "msg user");
  assert.equal(uNode.dataset.i, "0");
  assert.equal(uNode.getAttribute("aria-label"), "User message 1");
  assert.equal(
    uNode.querySelector(".body").innerHTML,
    '<p>Hello &lt;world&gt;<br>Line 2</p><div class="tools"><button type="button" data-act="edit" data-i="0" aria-label="Edit user message 1">EDIT</button><button type="button" data-act="del" data-i="0" aria-label="Delete user message 1">DELETE</button></div>'
  );

  // Assistant message slots match baseline md(), esc(), metaHtml(), and tools output.
  const aNode = h.log.children[1];
  assert.equal(aNode.tagName, "ARTICLE");
  assert.equal(aNode.className, "msg assistant");
  assert.equal(aNode.dataset.i, "1");
  assert.equal(aNode.getAttribute("aria-label"), "Model message 2");
  assert.equal(aNode.querySelector(".slot-think").querySelector("summary").textContent, "THINKING · 21 CH");
  assert.equal(aNode.querySelector(".slot-think").querySelector(".tbody").textContent, "Check <tags> & quotes");
  assert.equal(aNode.querySelector(".slot-content").innerHTML, h.api.md(richContent));
  assert.equal(aNode.querySelector(".slot-err").innerHTML, '<div class="err">ERROR · timeout &lt;500&gt;</div>');
  assert.equal(aNode.querySelector(".slot-cursor").innerHTML, "");
  assert.equal(aNode.querySelector(".slot-meta").innerHTML, h.api.metaHtml(msgs[1].meta));
  assert.equal(
    aNode.querySelector(".slot-tools").innerHTML,
    '<div class="tools"><button type="button" data-act="copy" data-i="1" aria-label="Copy model message 2">COPY</button><button type="button" data-act="regen" data-i="1" aria-label="Regenerate model message 2">REGEN</button><button type="button" data-act="del" data-i="1" aria-label="Delete model message 2">DELETE</button></div>'
  );
});

test("streamed tool_calls patch .slot-tool-calls and #newchat clears toolDrafts", () => {
  const h = createHarness();
  const a = { role: "assistant", content: "", reasoning: "Plan tool" };
  h.api.getMsgs().push(a);
  h.api.appendMessage(a, 0, true);
  const activeNode = h.log.children[0];

  a.tool_calls = [{ id: "call_1", type: "function", function: { name: "get_weather", arguments: '{"city":"SF"}' } }];
  h.api.patchActiveMessage();
  assert.equal(activeNode.querySelector("details").open, false, "Thinking panel should auto-collapse on tool_calls");
  assert.ok(activeNode.querySelector(".slot-tool-calls").innerHTML.includes("TOOL CALL · get_weather"));
  assert.ok(!activeNode.querySelector(".slot-tool-calls").innerHTML.includes("tc-form"), "Live card omits result form");

  h.api.finalizeActiveMessage();
  assert.ok(activeNode.querySelector(".slot-tool-calls").innerHTML.includes("tc-form"), "Finalized card renders result form");

  // Populate draft and clear chat via two-step #newchat
  h.api.toolDrafts["0:call_1"] = '{"temp":72}';
  h.byId.get("newchat").click();
  assert.equal(h.api.toolDrafts["0:call_1"], '{"temp":72}');
  h.byId.get("newchat").click();
  assert.equal(Object.keys(h.api.toolDrafts).length, 0);
});

test("memory pressure banner ignores pre-existing OS swap and triggers only on pressure or swap growth", async () => {
  const h = createHarness();
  const GIB = 1073741824;
  const alertEl = h.byId.get("e-pressure");

  // Pre-existing OS swap (swap_used > 0, swap_delta == 0, pressure == false) must NOT trigger banner.
  h.setFetch(async () => ({
    ok: true,
    json: async () => ({
      phase: "idle",
      model: "deepseek-v4.1-flash",
      context_used: 0,
      context_max: 200000,
      requests: 1,
      last: {},
      memory: {
        total: 64 * GIB,
        available: 14 * GIB,
        wired: 40 * GIB,
        compressed: 2 * GIB,
        swap_used: 2 * GIB,
        swap_total: 4 * GIB,
        self_footprint: 44 * GIB,
        pressure: false,
        swap_delta: 0,
        compressed_delta: 0,
      },
    }),
  }));
  await h.api.refreshStats();
  assert.equal(alertEl.hidden, true, "Pre-existing OS swap with swap_delta=0 must not trigger MEMORY PRESSURE");

  // Swap growth (swap_delta > 0) MUST trigger banner.
  h.setFetch(async () => ({
    ok: true,
    json: async () => ({
      phase: "decode",
      decode_tok_s: 12.5,
      model: "deepseek-v4.1-flash",
      context_used: 512,
      context_max: 200000,
      requests: 2,
      last: {},
      memory: {
        total: 64 * GIB,
        available: 8 * GIB,
        wired: 44 * GIB,
        compressed: 3 * GIB,
        swap_used: 2.25 * GIB,
        swap_total: 4 * GIB,
        self_footprint: 45 * GIB,
        pressure: true,
        swap_delta: 0.25 * GIB,
        compressed_delta: 0,
      },
    }),
  }));
  await h.api.refreshStats();
  assert.equal(alertEl.hidden, false, "Swap growth must display MEMORY PRESSURE banner");
  assert.ok(alertEl.textContent.includes("SWAP +0.25 GIB"));
});

test("loadProps renders both BackendCapabilities and Engram/quant telemetry", async () => {
  const h = createHarness();
  h.setFetch(async () => ({
    ok: true,
    json: async () => ({
      model: "deepseek-v4.1-flash",
      n_ctx: 200000,
      default_max_tokens: 4096,
      modalities: { vision: true },
      vision_loaded: true,
      vision_limits: { max_images_per_request: 4 },
      speculation: { enabled: true, spec_k: 4 },
      quant_profile: {
        routed_gate_up: ["IQ1_S", "IQ2_XXS"],
        routed_down: ["IQ2_S"],
        shared: ["Q6_K"],
        token_embd: "Q6_K",
        engram: "IQ4_NL",
      },
      engram: {
        external: true,
        filename: "engram.gguf",
        type: "IQ4_NL",
        cache_bytes: 512 * 1048576,
        mode: "exact",
        threads: 16,
      },
      dense_weights: {
        bytes: 6 * 1073741824,
        locked: true,
        token_embd_resident: false,
      },
    }),
  }));
  await h.api.loadProps();
  assert.equal(h.byId.get("e-vision").textContent, "ON · MAX 4 IMG");
  assert.equal(h.byId.get("e-spec").textContent, "ON · K=4");
  assert.equal(h.byId.get("e-quant").textContent, "IQ1_S+ / IQ4_NL · EXT");
  assert.equal(h.byId.get("d-engram-cache").textContent, "512 MIB · EXACT · 16T");
  assert.equal(h.byId.get("d-dense").textContent, "6.00 GIB · WIRED (MLOCK)");
});

test("vision props load from /props without overwriting #hint-left or rerendering tray on refreshStats", async () => {
  const imgA = { id: 1, name: "a.png", type: "image/png", bytes: 100, width: 1000, height: 1000, dataUrl: "data:image/png;base64,AAAA" };
  const imgB = { id: 2, name: "b.png", type: "image/png", bytes: 200, width: 2000, height: 1000, dataUrl: "data:image/png;base64,BBBB" };
  const h = createHarness([{ role: "user", content: "Look", images: [imgA] }]);

  // Load /props with vision_loaded=false -> #attach disabled, #hint-left stays READY.
  h.byId.get("hint-left").textContent = "READY";
  h.setFetch(async (url) => {
    if (String(url).endsWith("/props")) {
      return {
        ok: true,
        json: async () => ({
          model: "ds41",
          n_ctx: 8192,
          max_body_bytes: 12345678,
          vision_loaded: false,
          modalities: { vision: false },
        }),
      };
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 8192, requests: 0, last: {} }) };
  });
  await h.api.loadProps();
  assert.equal(h.api.getVisionEnabled(), false);
  assert.equal(h.api.getVisionLimits().max_body_bytes, 12345678);
  assert.equal(h.byId.get("attach").disabled, true);
  assert.equal(h.byId.get("e-vision").textContent, "OFF");
  assert.equal(h.byId.get("hint-left").textContent, "READY");

  // Load /props with vision_loaded=true and custom vision_limits.
  h.setFetch(async (url) => {
    if (String(url).endsWith("/props")) {
      return {
        ok: true,
        json: async () => ({
          model: "ds41",
          n_ctx: 8192,
          max_body_bytes: 50000000,
          vision_loaded: true,
          modalities: { vision: true },
          vision_limits: {
            max_images_per_request: 2,
            max_image_edge: 4096,
            max_image_pixels: 4000000,
            max_request_pixels: 5000000,
            max_image_bytes: 1000000,
          },
        }),
      };
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 8192, requests: 0, last: {} }) };
  });
  await h.api.loadProps();
  assert.equal(h.api.getVisionEnabled(), true);
  assert.equal(h.api.getVisionLimits().max_images_per_request, 2);
  assert.equal(h.api.getVisionLimits().max_body_bytes, 50000000);
  assert.equal(h.byId.get("attach").disabled, false);

  // Stage an image: #tray-budget shows history + staged (1 + 1 = 2 IMG, 1.0 + 2.0 = 3.0 MP).
  h.api.setStaged([imgB]);
  h.api.renderTray();
  assert.equal(h.byId.get("tray-budget").textContent, "2 / 2 IMG · 3.0 / 5.0 MP (1 CHAT + 1 STAGED)");
  const writesBefore = h.byId.get("tray-tiles").innerHTMLWrites;

  // Stage a second image exceeding max_images_per_request (1 hist + 2 staged = 3 > 2), then dismiss error banner.
  const imgC = { id: 3, name: "c.png", type: "image/png", bytes: 100, width: 1000, height: 1000, dataUrl: "data:image/png;base64,CCCC" };
  h.api.setStaged([imgB, imgC]);
  h.api.renderTray();
  assert.equal(h.byId.get("send").disabled, true);
  assert.equal(h.byId.get("attach-err").classList.contains("show"), true);
  h.byId.get("attach-err-close").click();
  assert.equal(h.byId.get("attach-err").classList.contains("show"), false);

  const tilesWritesAfterStage = h.byId.get("tray-tiles").innerHTMLWrites;
  assert.ok(tilesWritesAfterStage > writesBefore);

  // Polling refreshStats() must NOT rewrite #tray-tiles or re-open the dismissed error banner.
  await h.api.refreshStats();
  await h.api.refreshStats();
  assert.equal(h.byId.get("tray-tiles").innerHTMLWrites, tilesWritesAfterStage);
  assert.equal(h.byId.get("attach-err").classList.contains("show"), false);
});

test("image dataUrl validation rejects non-data:image URLs and escapes attribute values", () => {
  const xssUrl = 'data:image/png;base64,AA" onload="alert(1)';
  const badUrl = "javascript:alert(1)";
  const h = createHarness([
    {
      role: "user",
      content: "Check",
      images: [
        { id: 1, name: "bad.png", bytes: 10, width: 10, height: 10, dataUrl: badUrl },
        { id: 2, name: 'x"y.png', bytes: 20, width: 10, height: 10, dataUrl: xssUrl },
      ],
    },
  ]);

  assert.equal(h.api.safeImageUrl(badUrl), "");
  assert.equal(h.api.safeImageUrl("https://evil.example/x.png"), "");
  assert.equal(h.api.safeImageUrl(xssUrl), xssUrl);

  const bodyHtml = h.log.children[0].querySelector(".body").innerHTML;
  assert.ok(!bodyHtml.includes("javascript:"), "Non-data:image URL must be omitted");
  assert.ok(!bodyHtml.includes('" onload="'), "Quotes in dataUrl must be HTML-escaped");
  assert.ok(bodyHtml.includes("data:image/png;base64,AA&quot; onload=&quot;alert(1)"));

  // Tray tiles also escape dataUrl.
  h.api.setStaged([{ id: 3, name: "t.png", bytes: 10, width: 8, height: 8, dataUrl: xssUrl }]);
  h.api.renderTray();
  const trayHtml = h.byId.get("tray-tiles").innerHTML;
  assert.ok(!trayHtml.includes('" onload="'));
  assert.ok(trayHtml.includes("data:image/png;base64,AA&quot; onload=&quot;alert(1)"));

  // CSS contains no hardcoded light-mode hexes from pre-theme PR #17.
  const html = fs.readFileSync(HTML_PATH, "utf8");
  assert.ok(!html.includes("#f5f5f5"));
  assert.ok(!html.includes("#fafafa"));
});

test("drop_thinking defaults to true and includes past reasoning_content when explicitly false", () => {
  const h = createHarness([
    { role: "user", content: "First question" },
    { role: "assistant", reasoning: "Deep thought 1", content: "Answer 1" },
    { role: "user", content: "Follow-up" },
  ]);

  assert.equal(h.api.prefs.drop_thinking, true);
  const bodyDefault = h.api.buildBody();
  assert.equal(bodyDefault.chat_template_kwargs.drop_thinking, true);
  assert.equal(bodyDefault.messages[1].reasoning_content, undefined);

  h.api.prefs.drop_thinking = false;
  const bodyKeep = h.api.buildBody();
  assert.equal(bodyKeep.chat_template_kwargs.drop_thinking, false);
  assert.equal(bodyKeep.messages[1].reasoning_content, "Deep thought 1");
});

test("RESET DEFAULTS only resets sampling parameters and preserves system, mode, theme, schema, and tools", () => {
  const h = createHarness();
  h.api.prefs.temperature = 1.3;
  h.api.prefs.top_p = 0.5;
  h.api.prefs.stop = "END";
  h.api.prefs.ignore_eos = true;
  h.api.prefs.system = "Be concise.";
  h.api.prefs.mode = "chat";
  h.api.prefs.effort = "none";
  h.api.prefs.theme = "dark";
  h.api.prefs.output_format = "json_schema";
  h.api.prefs.schema_name = "answer";
  h.api.prefs.schema_body = '{"type":"object","properties":{"a":{"type":"string"}}}';
  h.api.prefs.tools = '[{"type":"function","function":{"name":"ping"}}]';

  h.byId.get("resetdefaults").click();

  assert.equal(h.api.prefs.temperature, 0.6);
  assert.equal(h.api.prefs.top_p, 0.95);
  assert.equal(h.api.prefs.stop, "");
  assert.equal(h.api.prefs.ignore_eos, false);
  assert.equal(h.api.prefs.system, "Be concise.");
  assert.equal(h.api.prefs.mode, "chat");
  assert.equal(h.api.prefs.effort, "none");
  assert.equal(h.api.prefs.theme, "dark");
  assert.equal(h.api.prefs.output_format, "json_schema");
  assert.equal(h.api.prefs.schema_name, "answer");
  assert.equal(h.api.prefs.schema_body, '{"type":"object","properties":{"a":{"type":"string"}}}');
  assert.equal(h.api.prefs.tools, '[{"type":"function","function":{"name":"ping"}}]');
});

test("updateCurl is debounced on #input typing and flushes on timer or blur", () => {
  const h = createHarness();
  const initialCurl = h.byId.get("api-curl").querySelector("code").textContent;
  assert.ok(initialCurl.includes('"content":"hi"'));

  const input = h.byId.get("input");
  input.value = "Draft typing";
  input.dispatchEvent({ type: "input" });
  // Not synchronously re-serialized on every keystroke.
  assert.equal(h.byId.get("api-curl").querySelector("code").textContent, initialCurl);
  assert.equal(h.pendingTimerCount(), 1);

  h.flushTimers();
  assert.ok(h.byId.get("api-curl").querySelector("code").textContent.includes("Draft typing"));

  input.value = "Blur update";
  input.dispatchEvent({ type: "input" });
  assert.ok(!h.byId.get("api-curl").querySelector("code").textContent.includes("Blur update"));
  input.dispatchEvent({ type: "blur" });
  assert.ok(h.byId.get("api-curl").querySelector("code").textContent.includes("Blur update"));
});

test("web/index.html uses CSS theme variables rather than hardcoded hex colors outside :root", () => {
  const html = fs.readFileSync(HTML_PATH, "utf8");
  const styleMatch = html.match(/<style>([\s\S]*?)<\/style>/);
  assert.ok(styleMatch, "Expected <style> block");
  // Strip :root theme variable blocks and check for leftover hex literals.
  const withoutThemeVars = styleMatch[1]
    .replace(/:root(?:\[data-theme="[^"]+"\])?\s*\{[^}]*\}/g, "")
    .replace(/@media\s*\(prefers-color-scheme:\s*dark\)\s*\{[\s\S]*?\}\s*\}/g, "");
  assert.equal(withoutThemeVars.match(/#[0-9a-fA-F]{3,8}\b/g), null);
});

test("copy and copy-code work while busy and fall back to execCommand when clipboard rejects", async () => {
  const h = createHarness([
    { role: "user", content: "Show code" },
    { role: "assistant", content: "```js\nconst a = 1;\n```" },
  ]);

  // Trigger a pending request so busy === true
  let abortSignal = null;
  h.setFetch(async (url, opts) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      abortSignal = opts.signal;
      return new Promise((_, reject) => {
        abortSignal.addEventListener("abort", () => {
          const err = new Error("Aborted");
          err.name = "AbortError";
          reject(err);
        });
      });
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });

  h.byId.get("input").value = "Follow up";
  h.byId.get("composer").requestSubmit();
  assert.equal(h.api.getBusy(), true);

  // Message COPY works while streaming
  const copyBtn = { dataset: { act: "copy", i: "1" }, textContent: "COPY", closest: () => copyBtn };
  h.log.dispatchEvent({ type: "click", target: copyBtn });
  await new Promise((r) => setImmediate(r));
  assert.equal(copyBtn.textContent, "COPIED");
  assert.deepEqual(h.copied, ["```js\nconst a = 1;\n```"]);

  // Code-block COPY works while streaming
  const preEl = { querySelector: (sel) => (sel === "code" ? { textContent: "const a = 1;" } : null) };
  const codeCopyBtn = {
    dataset: { act: "copy-code" },
    textContent: "COPY",
    closest: (sel) => (sel === "button[data-act]" ? codeCopyBtn : sel === "pre" ? preEl : null),
  };
  h.log.dispatchEvent({ type: "click", target: codeCopyBtn });
  await new Promise((r) => setImmediate(r));
  assert.equal(codeCopyBtn.textContent, "COPIED");
  assert.equal(h.copied[1], "const a = 1;");

  // Existing message tools exempt data-act="copy" from disabled when busy
  h.api.render();
  const assistantTools = h.log.children[1].querySelector(".slot-tools").innerHTML;
  assert.ok(assistantTools.includes('data-act="copy" data-i="1" aria-label="Copy model message 2">COPY</button>'));
  assert.ok(assistantTools.includes('data-act="regen" data-i="1" aria-label="Regenerate model message 2" disabled>REGEN</button>'));

  // Clipboard API failure falls back to document.execCommand("copy")
  let execCopied = null;
  h.setClipboard(async () => { throw new Error("insecure context"); });
  const origCreate = h.document.createElement;
  h.document.createElement = (tag) => {
    const el = origCreate(tag);
    el.select = () => {};
    el.setSelectionRange = () => {};
    return el;
  };
  h.document.execCommand = (cmd) => {
    if (cmd === "copy") {
      const ta = h.document.body.children[h.document.body.children.length - 1];
      execCopied = ta ? ta.value : null;
      return true;
    }
    return false;
  };
  const fallbackBtn = { dataset: { act: "copy", i: "0" }, textContent: "COPY", closest: () => fallbackBtn };
  h.log.dispatchEvent({ type: "click", target: fallbackBtn });
  await new Promise((r) => setImmediate(r));
  assert.equal(fallbackBtn.textContent, "COPIED");
  assert.equal(execCopied, "Show code");
  assert.equal(h.document.body.children.length, 0);

  // Clean up pending request
  h.document.dispatchEvent({ type: "keydown", key: "Escape" });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
});
