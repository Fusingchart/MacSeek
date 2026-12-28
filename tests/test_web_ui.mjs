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
    "log", "fields", "f-stop", "system", "tools-json", "tools-bar", "tools-status",
    "tools-format", "tools-clear", "tools-err", "resetdefaults", "greedy",
    "togglesettings", "main", "composer", "input", "send", "hint-left",
    "newchat", "dot", "phase", "model", "ctx", "ctxmax", "lastspeed",
    "e-phase", "e-prefill", "e-decode", "e-ctx", "e-req", "e-vision", "e-spec", "api-base", "api-curl",
    "f-temperature", "f-top_p", "f-top_k", "f-min_p", "f-presence_penalty",
    "f-frequency_penalty", "f-repetition_penalty", "f-repeat_last_n",
    "f-max_tokens", "f-seed",
  ]) {
    makeEl(id, id === "input" || id === "system" || id === "tools-json" ? "textarea" : id === "composer" ? "form" : "div");
  }
  for (const id of ["api-base", "api-curl"]) {
    byId.get(id).appendChild(new MockElement("code"));
  }

  const storage = new Map();
  if (Array.isArray(initialMsgs) ? initialMsgs.length : initialMsgs) {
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
    },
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
    fetch: (...args) => fetchImpl(...args),
    console,
  });

  const html = fs.readFileSync(HTML_PATH, "utf8");
  const script = extractScript(html);
  // Expose internal state helpers for testing without modifying web/index.html.
  const instrumented = `${script}\n;globalThis.__test = { getMsgs: () => getActivePath(), getTree: () => tree, addNode, loadTree, sanitizeNodeData, buildBody, findInlineEditor, prefs, getBusy: () => busy, toolDrafts, md, esc, metaHtml, render, renderSoon, patchActiveMessage, finalizeActiveMessage, appendMessage, generate };`;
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
  const a = h.api.addNode(null, { role: "assistant", content: "", reasoning: "" });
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
  const a = h.api.addNode(null, { role: "assistant", content: "", reasoning: "" });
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

test("transcript actions (copy, inline edit, subtree del, #newchat, Alt+Shift+N) keep data-i and .who .n aligned", async () => {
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

  // Inline EDIT on user index 2 does not overwrite #input draft
  h.byId.get("input").value = "Keep draft";
  const thirdId = h.log.children[2].dataset.id;
  const editBtn = { dataset: { act: "edit", id: thirdId, i: "2" }, closest: () => editBtn };
  h.log.dispatchEvent({ type: "click", target: editBtn });
  assert.equal(h.byId.get("input").value, "Keep draft");
  const inlineTa = h.api.findInlineEditor(thirdId);
  assert.ok(inlineTa, "Expected inline editor textarea");
  inlineTa.value = "Third edited";
  const saveEditBtn = { dataset: { act: "save-edit", id: thirdId }, closest: () => saveEditBtn };
  h.log.dispatchEvent({ type: "click", target: saveEditBtn });
  assert.equal(h.log.children.length, 3);
  assert.equal(h.api.getMsgs()[2].content, "Third edited");

  // DEL index 1 deletes subtree rooted at index 1, leaving only node 0
  const delBtn = { dataset: { act: "del", id: h.log.children[1].dataset.id, i: "1" }, closest: () => delBtn };
  h.log.dispatchEvent({ type: "click", target: delBtn });
  assert.equal(h.log.children.length, 1);
  assert.deepEqual(h.log.children.map((n) => n.dataset.i), ["0"]);
  assert.deepEqual(h.log.children.map((n) => n.querySelector(".who").innerHTML), [
    '<span class="n">01</span><span>USER</span>',
  ]);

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
  const uId = uNode.dataset.id;
  assert.equal(uNode.tagName, "ARTICLE");
  assert.equal(uNode.className, "msg user");
  assert.equal(uNode.dataset.i, "0");
  assert.equal(uNode.getAttribute("aria-label"), "User message 1");
  assert.equal(
    uNode.querySelector(".body").innerHTML,
    `<p>Hello &lt;world&gt;<br>Line 2</p><div class="tools"><div class="tool-group"><button type="button" data-act="copy" data-i="0" data-id="${uId}" aria-label="Copy user message 1">COPY</button><button type="button" data-act="edit" data-i="0" data-id="${uId}" aria-label="Edit user message 1">EDIT</button><button type="button" data-act="del" data-i="0" data-id="${uId}" aria-label="Delete user message 1">DELETE</button></div></div>`
  );

  // Assistant message slots match baseline md(), esc(), metaHtml(), and tools output.
  const aNode = h.log.children[1];
  const aId = aNode.dataset.id;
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
    `<div class="tools"><div class="tool-group"><button type="button" class="primary" data-act="continue" data-i="1" data-id="${aId}" aria-label="Continue model message 2">CONTINUE</button><button type="button" data-act="copy" data-i="1" data-id="${aId}" aria-label="Copy model message 2">COPY</button><button type="button" data-act="edit" data-i="1" data-id="${aId}" aria-label="Edit model message 2">EDIT</button><button type="button" data-act="regen" data-i="1" data-id="${aId}" aria-label="Regenerate model message 2">REGEN</button><button type="button" data-act="del" data-i="1" data-id="${aId}" aria-label="Delete model message 2">DELETE</button></div></div>`
  );
});

test("streamed tool_calls patch .slot-tool-calls and #newchat clears toolDrafts", () => {
  const h = createHarness();
  const a = h.api.addNode(null, { role: "assistant", content: "", reasoning: "Plan tool" });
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
  h.api.toolDrafts[`${a.id}:call_1`] = '{"temp":72}';
  h.byId.get("newchat").click();
  assert.equal(h.api.toolDrafts[`${a.id}:call_1`], '{"temp":72}');
  h.byId.get("newchat").click();
  assert.equal(Object.keys(h.api.toolDrafts).length, 0);
});

test("CONTINUE preserves thinking_mode and prior reasoning both mid-think and post-think", async () => {
  // 1) Mid-think continuation (!content && reasoning)
  const h1 = createHarness([
    { role: "user", content: "Solve puzzle" },
    { role: "assistant", content: "", reasoning: "Step 1...", meta: { finish: "length" } },
  ]);
  h1.api.prefs.mode = "thinking";
  let sentBody1 = null;
  h1.setFetch(async (url, opts) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      sentBody1 = JSON.parse(opts.body);
      return makeSseResponse([
        `data: ${JSON.stringify({ choices: [{ delta: { reasoning_content: " Step 2." } }] })}\n\n`,
        `data: ${JSON.stringify({ choices: [{ delta: { content: "Answer: 42" } }] })}\n\n`,
        `data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: "stop" }] })}\n\n`,
        `data: [DONE]\n\n`,
      ]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });
  const a1 = h1.api.getMsgs()[1];
  await h1.api.generate({ continueNode: a1 });
  assert.equal(sentBody1.chat_template_kwargs.thinking_mode, "thinking");
  assert.equal(sentBody1.chat_template_kwargs.add_generation_prompt, false);
  assert.equal(sentBody1.messages[1].wo_eos, true);
  assert.equal(sentBody1.messages[1].reasoning_content, "Step 1...");
  assert.equal(a1.reasoning, "Step 1... Step 2.");
  assert.equal(a1.content, "Answer: 42");

  // 2) Post-think continuation (content non-empty && reasoning present)
  const h2 = createHarness([
    { role: "user", content: "Write essay" },
    { role: "assistant", reasoning: "Outline done", content: "Part 1", meta: { finish: "length" } },
  ]);
  h2.api.prefs.mode = "thinking";
  let sentBody2 = null;
  h2.setFetch(async (url, opts) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      sentBody2 = JSON.parse(opts.body);
      return makeSseResponse([
        // Server in thinking_mode="thinking" may emit continued answer tokens on reasoning_content or content
        `data: ${JSON.stringify({ choices: [{ delta: { reasoning_content: " Part 2" } }] })}\n\n`,
        `data: ${JSON.stringify({ choices: [{ delta: { content: " Part 3" } }] })}\n\n`,
        `data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: "stop" }] })}\n\n`,
        `data: [DONE]\n\n`,
      ]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });
  const a2 = h2.api.getMsgs()[1];
  await h2.api.generate({ continueNode: a2 });
  assert.equal(sentBody2.chat_template_kwargs.thinking_mode, "thinking");
  assert.equal(sentBody2.chat_template_kwargs.add_generation_prompt, false);
  assert.equal(sentBody2.messages[1].wo_eos, true);
  assert.equal(sentBody2.messages[1].reasoning_content, "Outline done");
  assert.equal(sentBody2.messages[1].content, "Part 1");
  assert.equal(a2.reasoning, "Outline done");
  assert.equal(a2.content, "Part 1 Part 2 Part 3");
});

test("malicious node IDs from localStorage are sanitized and escaped without querySelector injection", () => {
  const badId = 'n1" onclick="alert(1)';
  const rawTree = {
    version: 2,
    nodes: {
      [badId]: { id: badId, parentId: null, role: "user", content: "Hello", children: ["a1"], lastChildId: "a1" },
      a1: { id: "a1", parentId: badId, role: "assistant", content: "Hi", children: [], lastChildId: null },
    },
    rootIds: [badId],
    activeLeafId: "a1",
  };
  const h = createHarness(rawTree);
  const path = h.api.getMsgs();
  assert.equal(path.length, 2);
  assert.notEqual(path[0].id, badId, "Unsafe node ID should be remapped on load");
  assert.match(path[0].id, /^[A-Za-z0-9_-]+$/);
  assert.equal(path[1].parentId, path[0].id);

  // Even if an ID with quotes/special chars is forced in memory, HTML attributes are escaped and editor lookup succeeds.
  const injectedId = 'x" data-evil="1';
  const node = path[0];
  const oldId = node.id;
  delete h.api.getTree().nodes[oldId];
  node.id = injectedId;
  h.api.getTree().nodes[injectedId] = node;
  h.api.getTree().rootIds[0] = injectedId;
  path[1].parentId = injectedId;
  h.api.render();
  const bodyHtml = h.log.children[0].querySelector(".body").innerHTML;
  assert.ok(!bodyHtml.includes('data-evil="1"'), "Special characters in m.id must be HTML-escaped");
  assert.ok(bodyHtml.includes(h.api.esc(injectedId)));

  const editBtn = { dataset: { act: "edit", id: injectedId }, closest: () => editBtn };
  h.log.dispatchEvent({ type: "click", target: editBtn });
  const ta = h.api.findInlineEditor(injectedId);
  assert.ok(ta, "Safe inline editor lookup must handle special characters without selector injection");
});

test("sanitizeNodeData and loadTree preserve tool_calls and tool_call_id fields and CSS uses theme variables", () => {
  const rawMsgs = [
    { role: "user", content: "Weather in SF?" },
    {
      role: "assistant",
      reasoning: "Need weather tool",
      content: "",
      tool_calls: [{ id: "call_wx", type: "function", function: { name: "get_weather", arguments: '{"city":"SF"}' } }],
    },
    { role: "tool", tool_call_id: "call_wx", content: '{"temp":68}' },
    { role: "assistant", content: "It is 68F in SF." },
  ];
  const h = createHarness(rawMsgs);
  const path = h.api.getMsgs();
  assert.equal(path.length, 4);
  assert.equal(path[1].tool_calls.length, 1);
  assert.equal(path[1].tool_calls[0].id, "call_wx");
  assert.equal(path[1].tool_calls[0].function.name, "get_weather");
  assert.equal(path[2].role, "tool");
  assert.equal(path[2].tool_call_id, "call_wx");
  assert.equal(path[2].content, '{"temp":68}');

  // Round-trip v2 tree storage
  const reloaded = h.api.loadTree(JSON.parse(h.storage.get("macseek.chat")));
  const nodes = Object.values(reloaded.tree.nodes);
  assert.equal(nodes.length, 4);
  assert.ok(nodes.some((n) => n.role === "assistant" && Array.isArray(n.tool_calls) && n.tool_calls[0].id === "call_wx"));
  assert.ok(nodes.some((n) => n.role === "tool" && n.tool_call_id === "call_wx"));

  // Check CSS theme variables (no hardcoded hex literals outside :root blocks)
  const html = fs.readFileSync(HTML_PATH, "utf8");
  const styleMatch = html.match(/<style>([\s\S]*?)<\/style>/);
  assert.ok(styleMatch, "Expected <style> block");
  const withoutThemeVars = styleMatch[1]
    .replace(/:root(?:\[data-theme="[^"]+"\])?\s*\{[^}]*\}/g, "")
    .replace(/@media\s*\(prefers-color-scheme:\s*dark\)\s*\{[\s\S]*?\}\s*\}/g, "");
  assert.equal(withoutThemeVars.match(/#[0-9a-fA-F]{3,8}\b/g), null);
});
