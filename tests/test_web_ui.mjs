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

function makeMockIndexedDB(opts = {}) {
  const stores = new Map();
  const pendingOpenResolvers = [];
  let putError = opts.putError || null;
  let openError = opts.openError || null;
  const deferOpen = Boolean(opts.deferOpen);
  if (opts.initialData !== undefined) {
    const m = new Map();
    m.set("active", opts.initialData);
    stores.set("transcripts", m);
  }
  const api = {
    stores,
    setPutError(err) { putError = err; },
    setOpenError(err) { openError = err; },
    flushOpen() {
      while (pendingOpenResolvers.length) pendingOpenResolvers.shift()();
    },
    indexedDB: {
      open() {
        const req = { result: null, error: null, onupgradeneeded: null, onsuccess: null, onerror: null, onblocked: null };
        const complete = () => {
          if (openError) {
            req.error = openError;
            if (req.onerror) req.onerror();
            return;
          }
          const db = {
            objectStoreNames: { contains: (n) => stores.has(n) },
            createObjectStore: (n) => { if (!stores.has(n)) stores.set(n, new Map()); },
            transaction: (storeName) => {
              const map = stores.get(storeName) || new Map();
              stores.set(storeName, map);
              const tx = { oncomplete: null, onerror: null, onabort: null, error: null };
              tx.objectStore = () => ({
                get: (key) => {
                  const greq = { result: undefined, error: null, onsuccess: null, onerror: null };
                  queueMicrotask(() => {
                    greq.result = map.get(key);
                    if (greq.onsuccess) greq.onsuccess();
                  });
                  return greq;
                },
                put: (val, key) => {
                  const preq = { error: null, onerror: null };
                  queueMicrotask(() => {
                    if (putError) {
                      preq.error = putError;
                      tx.error = putError;
                      if (preq.onerror) preq.onerror();
                      return;
                    }
                    map.set(key, JSON.parse(JSON.stringify(val)));
                    if (tx.oncomplete) tx.oncomplete();
                  });
                  return preq;
                },
              });
              return tx;
            },
          };
          req.result = db;
          if (!stores.has("transcripts") && req.onupgradeneeded) req.onupgradeneeded();
          if (req.onsuccess) req.onsuccess();
        };
        if (deferOpen) pendingOpenResolvers.push(complete);
        else queueMicrotask(complete);
        return req;
      },
    },
  };
  return api;
}

function createHarness(initialMsgs = [], opts = {}) {
  const byId = new Map();
  const makeEl = (id, tag = "div") => {
    const el = new MockElement(tag);
    el.id = id;
    byId.set(id, el);
    return el;
  };
  for (const id of [
    "log", "fields", "f-stop", "system", "tools-json", "tools-bar", "tools-status",
    "tools-format", "tools-clear", "tools-err", "resetdefaults", "greedy",
    "togglesettings", "main", "composer", "input", "send", "hint-left",
    "newchat", "dot", "phase", "model", "ctx", "ctxmax", "lastspeed",
    "e-phase", "e-prefill", "e-decode", "e-ctx", "e-req", "e-vision", "e-spec", "e-storage",
    "storage-bar", "storage-text", "export-json", "storage-warn", "storage-warn-text",
    "warn-trim", "warn-export", "warn-dismiss", "sidebar-export-json",
    "api-base", "api-curl",
    "f-temperature", "f-top_p", "f-top_k", "f-min_p", "f-presence_penalty",
    "f-frequency_penalty", "f-repetition_penalty", "f-repeat_last_n",
    "f-max_tokens", "f-seed",
  ]) {
    makeEl(id, id === "input" || id === "system" || id === "tools-json" ? "textarea" : id === "composer" ? "form" : "div");
  }
  byId.get("storage-bar").hidden = true;
  byId.get("storage-warn").hidden = true;
  for (const id of ["api-base", "api-curl"]) {
    byId.get(id).appendChild(new MockElement("code"));
  }

  const storage = new Map();
  if (initialMsgs.length) {
    storage.set("macseek.chat", JSON.stringify(initialMsgs));
  }

  const rafQueue = [];
  let nextRafId = 1;
  const docListeners = new Map();

  const document = {
    documentElement: new MockElement("html"),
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
  const context = vm.createContext({
    document,
    location: { origin: "http://127.0.0.1:8080" },
    innerHeight: 900,
    localStorage: {
      getItem: (k) => (storage.has(k) ? storage.get(k) : null),
      setItem: (k, v) => storage.set(k, String(v)),
      removeItem: (k) => storage.delete(k),
    },
    indexedDB: opts.indexedDB,
    navigator: {
      clipboard: { writeText: async (t) => copied.push(t) },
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
    setTimeout: () => 1,
    clearTimeout: () => {},
    performance,
    AbortController,
    TextDecoder,
    TextEncoder,
    fetch: (...args) => fetchImpl(...args),
    console,
  });

  const html = fs.readFileSync(HTML_PATH, "utf8");
  const script = extractScript(html);
  // Expose internal state helpers for testing without modifying web/index.html.
  const instrumented = `${script}\n;globalThis.__test = { getMsgs: () => msgs, setMsgs: (m) => { msgs = m; }, getBusy: () => busy, getStorageState: () => storageState, getPersistQueue: () => persistQueue, save, toolDrafts, md, esc, metaHtml, errHtml, render, renderSoon, patchActiveMessage, finalizeActiveMessage, appendMessage, generate };`;
  vm.runInContext(instrumented, context);

  return {
    log: byId.get("log"),
    byId,
    document,
    copied,
    storage,
    api: context.__test,
    setFetch: (fn) => { fetchImpl = fn; },
    flushRaf: () => {
      const batch = rafQueue.splice(0);
      for (const item of batch) {
        if (!item.cancelled) item.cb();
      }
    },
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
  assert.equal(
    aNode.querySelector(".slot-err").innerHTML,
    '<div class="err" role="alert"><div class="err-msg">ERROR · timeout &lt;500&gt;</div><div class="err-acts"><button type="button" class="primary" data-act="retry" data-i="1">RETRY</button><button type="button" data-act="dismiss" data-i="1">DISMISS</button></div></div>'
  );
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

test("retry and trim-retry truncate from index i onward to preserve turn order on non-final errors", async () => {
  const idb = makeMockIndexedDB();
  const h = createHarness([
    { role: "user", content: "Turn 1" },
    { role: "assistant", content: "Reply 1" },
    { role: "user", content: "Turn 2" },
    { role: "assistant", content: "", error: "prompt of 20 tokens exceeds context limit (16 tokens)", errorOverflow: true },
    { role: "user", content: "Turn 3" },
    { role: "assistant", content: "Reply 3" },
  ], { indexedDB: idb.indexedDB });

  const sentBodies = [];
  h.setFetch(async (url, opts) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      sentBodies.push(JSON.parse(opts.body));
      return makeSseResponse([
        `data: ${JSON.stringify({ choices: [{ delta: { content: "Retried" }, finish_reason: "stop" }] })}\n\n`,
        `data: [DONE]\n\n`,
      ]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });

  // Clicking RETRY on non-final error at index 3 must truncate [3, 4, 5] -> keeps [0, 1, 2] + new assistant at 3.
  const retryBtn = { dataset: { act: "retry", i: "3" }, disabled: false, closest: () => retryBtn };
  h.log.dispatchEvent({ type: "click", target: retryBtn });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  assert.equal(sentBodies.length, 1);
  assert.deepEqual(sentBodies[0].messages.map((m) => [m.role, m.content]), [
    ["user", "Turn 1"],
    ["assistant", "Reply 1"],
    ["user", "Turn 2"],
  ]);
  assert.deepEqual(Array.from(h.api.getMsgs(), (m) => [m.role, m.content]), [
    ["user", "Turn 1"],
    ["assistant", "Reply 1"],
    ["user", "Turn 2"],
    ["assistant", "Retried"],
  ]);

  // Now test TRIM OLDEST on a non-final overflow error at index 3: must truncate [3, 4, 5] AND trim [0, 1].
  h.api.setMsgs([
    { role: "user", content: "Turn 1" },
    { role: "assistant", content: "Reply 1" },
    { role: "user", content: "Turn 2" },
    { role: "assistant", content: "", error: "prompt exceeds context limit", errorOverflow: true },
    { role: "user", content: "Turn 3" },
    { role: "assistant", content: "Reply 3" },
  ]);
  h.api.render();
  const trimBtn = { dataset: { act: "trim-retry", i: "3" }, disabled: false, closest: () => trimBtn };
  h.log.dispatchEvent({ type: "click", target: trimBtn });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  assert.equal(sentBodies.length, 2);
  assert.deepEqual(sentBodies[1].messages.map((m) => [m.role, m.content]), [
    ["user", "Turn 2"],
  ]);
  assert.deepEqual(Array.from(h.api.getMsgs(), (m) => [m.role, m.content]), [
    ["user", "Turn 2"],
    ["assistant", "Retried"],
  ]);
});

test("storage-bar stays hidden when IndexedDB is healthy and reveals on fallback/quota errors", async () => {
  const idb = makeMockIndexedDB();
  const h = createHarness([{ role: "user", content: "Hello" }], { indexedDB: idb.indexedDB });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  assert.equal(h.api.getStorageState().mode, "idb");
  assert.equal(h.byId.get("storage-bar").hidden, true, "#storage-bar must stay hidden when IndexedDB is healthy");
  assert.equal(h.byId.get("storage-warn").hidden, true, "#storage-warn must stay hidden when IndexedDB is healthy");
  assert.match(h.byId.get("e-storage").textContent, /^IDB · /);

  // Trigger a QuotaExceededError on write -> reveals #storage-warn
  const qErr = new Error("QuotaExceededError: disk full");
  qErr.name = "QuotaExceededError";
  idb.setPutError(qErr);
  await h.api.save();

  assert.equal(h.api.getStorageState().mode, "fallback");
  assert.equal(h.byId.get("storage-warn").hidden, false);
  assert.equal(h.byId.get("storage-bar").hidden, true);
  assert.ok(h.byId.get("storage-warn-text").textContent.includes("QUOTA EXCEEDED"));
  assert.match(h.byId.get("e-storage").textContent, /^MEM · /);

  // Dismissing #storage-warn reveals slim #storage-bar in fallback mode
  h.byId.get("warn-dismiss").click();
  assert.equal(h.byId.get("storage-warn").hidden, true);
  assert.equal(h.byId.get("storage-bar").hidden, false);
  assert.ok(h.byId.get("storage-text").textContent.includes("IN-MEMORY ONLY"));

  // Recovering IndexedDB hides both #storage-warn and #storage-bar again
  idb.setPutError(null);
  await h.api.save();
  assert.equal(h.api.getStorageState().mode, "idb");
  assert.equal(h.byId.get("storage-bar").hidden, true);
  assert.equal(h.byId.get("storage-warn").hidden, true);
});

test("legacy localStorage macseek.chat is removed once persisted to IndexedDB even when transcriptDirty triggers during initStorage", async () => {
  const idb = makeMockIndexedDB({ deferOpen: true });
  const h = createHarness([{ role: "user", content: "Legacy turn" }], { indexedDB: idb.indexedDB });

  // Legacy data is loaded synchronously, still present in localStorage while IndexedDB open is pending.
  assert.equal(h.api.getMsgs().length, 1);
  assert.equal(h.storage.has("macseek.chat"), true);

  // Mutate transcript and call save() BEFORE initStorage() finishes idbOpen -> sets transcriptDirty = true.
  h.api.getMsgs().push({ role: "assistant", content: "Edited during init" });
  const savePromise = h.api.save();
  assert.equal(h.storage.has("macseek.chat"), true, "Must not delete legacy chat before IndexedDB write succeeds");

  // Now let IndexedDB open and complete pending transactions.
  idb.flushOpen();
  await savePromise;
  await new Promise((r) => setImmediate(r));
  await h.api.getPersistQueue();

  assert.equal(h.storage.has("macseek.chat"), false, "Legacy macseek.chat must be removed after IndexedDB persistence");
  assert.deepEqual(idb.stores.get("transcripts").get("active"), [
    { role: "user", content: "Legacy turn" },
    { role: "assistant", content: "Edited during init" },
  ]);
});

test("error responses parse JSON error.message, promote finish_reason=error, and new CSS uses theme variables", async () => {
  const html = fs.readFileSync(HTML_PATH, "utf8");
  const sbarBlock = html.slice(html.indexOf("/* ---------- storage bar ---------- */"), html.indexOf("/* ---------- transcript ---------- */"));
  assert.ok(sbarBlock.includes("var(--paper)") && sbarBlock.includes("var(--ink)"));
  assert.doesNotMatch(sbarBlock, /#[0-9a-fA-F]{3,8}|rgb\(/, "Storage bar CSS must use theme variables, not hardcoded colors");

  const idb = makeMockIndexedDB();
  const h = createHarness([{ role: "user", content: "hi" }], { indexedDB: idb.indexedDB });

  // HTTP 400 JSON error.message parsing
  h.setFetch(async (url) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      return {
        ok: false,
        status: 400,
        text: async () => JSON.stringify({ error: { message: "prompt of 20 tokens exceeds context limit (16 tokens)" } }),
      };
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });

  await h.api.generate();
  const errMsg = h.api.getMsgs()[1];
  assert.equal(errMsg.error, "prompt of 20 tokens exceeds context limit (16 tokens)");
  assert.equal(errMsg.errorOverflow, true);
  assert.ok(h.log.children[1].querySelector(".slot-err").innerHTML.includes('data-act="trim-retry"'));

  // Dismiss removes empty failed assistant message
  const dismissBtn = { dataset: { act: "dismiss", i: "1" }, disabled: false, closest: () => dismissBtn };
  h.log.dispatchEvent({ type: "click", target: dismissBtn });
  assert.equal(h.api.getMsgs().length, 1);

  // SSE finish_reason === "error" promotes into visible error state
  h.setFetch(async (url) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      return makeSseResponse([
        `data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: "error" }] })}\n\n`,
        `data: [DONE]\n\n`,
      ]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });
  await h.api.generate();
  assert.equal(h.api.getMsgs()[1].error, "Generation failed (backend returned error)");
});
