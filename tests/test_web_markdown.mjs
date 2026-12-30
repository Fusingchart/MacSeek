import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const htmlPath = path.resolve(__dirname, "../web/index.html");
const html = fs.readFileSync(htmlPath, "utf8");

function loadMarkdownHelpers(sourceHtml) {
  const startMarker = "// ---------- markdown";
  const endMarker = "// ---------- transcript";
  const startIdx = sourceHtml.indexOf(startMarker);
  const endIdx = sourceHtml.indexOf(endMarker);
  assert.ok(startIdx !== -1 && endIdx !== -1 && endIdx > startIdx, "Expected markdown parser section in web/index.html");
  const snippet = sourceHtml.slice(startIdx, endIdx);
  const sandbox = {};
  vm.createContext(sandbox);
  vm.runInContext(`"use strict";\n${snippet}\nglobalThis.__exports = { esc, inline, md };`, sandbox, {
    filename: "web/index.html",
  });
  return sandbox.__exports;
}

const { esc, inline, md } = loadMarkdownHelpers(html);

const tests = [];
function test(name, fn) {
  tests.push({ name, fn });
}

// 1. Inline code containing bold asterisks
test("protects bold asterisks inside inline code", () => {
  assert.equal(
    md("Use `**not bold**` and **actual bold**"),
    "<p>Use <code>**not bold**</code> and <b>actual bold</b></p>"
  );
});

// 2. Inline code containing italic / pointer asterisks
test("protects italic and pointer asterisks inside inline code", () => {
  assert.equal(
    md("C pointer `*ptr = a * b` vs *italic*"),
    "<p>C pointer <code>*ptr = a * b</code> vs <i>italic</i></p>"
  );
  assert.equal(
    md("Compare `a * b` and `c * d`"),
    "<p>Compare <code>a * b</code> and <code>c * d</code></p>"
  );
});

// 3. Inline code containing Markdown link syntax
test("protects link syntax inside inline code", () => {
  assert.equal(
    md("Literal `[docs](https://example.com)` and [live](https://example.com)"),
    '<p>Literal <code>[docs](https://example.com)</code> and <a href="https://example.com" target="_blank" rel="noopener noreferrer">live</a></p>'
  );
});

// 4. Tilde fenced code blocks
test("parses tilde fenced code blocks", () => {
  const src = "~~~python\ndef f(x):\n    return x * 2\n~~~";
  assert.equal(
    md(src),
    '<pre><div class="pre-head"><span class="lang">python</span><button type="button" data-act="copy-code">COPY</button></div><code>def f(x):\n    return x * 2</code></pre>'
  );
});

// 5. Indented fenced code blocks (up to 3 leading spaces)
test("parses indented fenced code blocks with up to 3 leading spaces", () => {
  const src = "   ```js\nconst x = 1;\n   ```";
  assert.equal(
    md(src),
    '<pre><div class="pre-head"><span class="lang">js</span><button type="button" data-act="copy-code">COPY</button></div><code>const x = 1;</code></pre>'
  );
  const srcTilde = "  ~~~sh\necho hi\n  ~~~";
  assert.equal(
    md(srcTilde),
    '<pre><div class="pre-head"><span class="lang">sh</span><button type="button" data-act="copy-code">COPY</button></div><code>echo hi</code></pre>'
  );
});

// 6. Code fence language tags containing #, ., +, -
test("preserves language tags containing #, ., +, and -", () => {
  assert.equal(
    md("```c#\nvar x = 1;\n```"),
    '<pre><div class="pre-head"><span class="lang">c#</span><button type="button" data-act="copy-code">COPY</button></div><code>var x = 1;</code></pre>'
  );
  assert.equal(
    md("```vb.net\nDim x = 1\n```"),
    '<pre><div class="pre-head"><span class="lang">vb.net</span><button type="button" data-act="copy-code">COPY</button></div><code>Dim x = 1</code></pre>'
  );
  assert.equal(
    md("```objective-c++\nint main() {}\n```"),
    '<pre><div class="pre-head"><span class="lang">objective-c++</span><button type="button" data-act="copy-code">COPY</button></div><code>int main() {}</code></pre>'
  );
});

// 7. Nested fences require matching closing character and minimum length
test("keeps nested fences intact until matching outer closing fence", () => {
  const src = [
    "````markdown",
    "```js",
    "console.log('hi');",
    "```",
    "~~~",
    "````",
  ].join("\n");
  assert.equal(
    md(src),
    '<pre><div class="pre-head"><span class="lang">markdown</span><button type="button" data-act="copy-code">COPY</button></div><code>```js\nconsole.log(&#39;hi&#39;);\n```\n~~~</code></pre>'
  );
});

// 8. H5 and H6 headings
test("renders H1 through H6 headings", () => {
  assert.equal(md("##### Level Five"), "<h5>Level Five</h5>");
  assert.equal(md("###### Level Six"), "<h6>Level Six</h6>");
  assert.equal(md("####### Seven hashes stay paragraph"), "<p>####### Seven hashes stay paragraph</p>");
});

// 9. Nested and mixed lists
test("renders nested unordered, ordered, and mixed lists", () => {
  const nestedUl = [
    "- parent",
    "  - child 1",
    "  - child 2",
    "- sibling",
  ].join("\n");
  assert.equal(
    md(nestedUl),
    "<ul><li>parent<ul><li>child 1</li><li>child 2</li></ul></li><li>sibling</li></ul>"
  );

  const mixedNested = [
    "1. first",
    "   - bullet a",
    "   - bullet b",
    "2. second",
    "   1. sub 1",
  ].join("\n");
  assert.equal(
    md(mixedNested),
    "<ol><li>first<ul><li>bullet a</li><li>bullet b</li></ul></li><li>second<ol><li>sub 1</li></ol></li></ol>"
  );

  const siblingSwitch = [
    "- bullet",
    "1. numbered",
  ].join("\n");
  assert.equal(
    md(siblingSwitch),
    "<ul><li>bullet</li></ul><ol><li>numbered</li></ol>"
  );
});

// 10. Multi-paragraph blockquotes and quoted lists
test("renders multi-paragraph blockquotes and quoted lists recursively", () => {
  const src = [
    "> First paragraph",
    ">",
    "> Second paragraph",
    "> - item 1",
    "> - item 2",
  ].join("\n");
  assert.equal(
    md(src),
    "<blockquote><p>First paragraph</p><p>Second paragraph</p><ul><li>item 1</li><li>item 2</li></ul></blockquote>"
  );
});

// 11. Pipe tables after paragraph text and wrapped in .table-wrap
test("terminates paragraphs before pipe tables and wraps tables in .table-wrap", () => {
  const src = [
    "Benchmark summary:",
    "| Metric | Value |",
    "| --- | ---: |",
    "| Prefill | `499 * 1` |",
    "| Decode | 25.7 |",
  ].join("\n");
  assert.equal(
    md(src),
    '<p>Benchmark summary:</p><div class="table-wrap"><table><thead><tr><th scope="col">Metric</th><th scope="col">Value</th></tr></thead><tbody><tr><td>Prefill</td><td><code>499 * 1</code></td></tr><tr><td>Decode</td><td>25.7</td></tr></tbody></table></div>'
  );
  const headerOnly = [
    "| A | B |",
    "| --- | --- |",
  ].join("\n");
  assert.equal(
    md(headerOnly),
    '<div class="table-wrap"><table><thead><tr><th scope="col">A</th><th scope="col">B</th></tr></thead></table></div>'
  );
});

// 12. Streaming partial/unclosed fences
test("closes unclosed streaming code fences cleanly at end of input", () => {
  assert.equal(
    md("Streaming:\n```cpp\nint x = 0;\nif (x < 1)"),
    '<p>Streaming:</p><pre><div class="pre-head"><span class="lang">cpp</span><button type="button" data-act="copy-code">COPY</button></div><code>int x = 0;\nif (x &lt; 1)</code></pre>'
  );
  assert.equal(
    md("~~~c#\nConsole.WriteLine(1);"),
    '<pre><div class="pre-head"><span class="lang">c#</span><button type="button" data-act="copy-code">COPY</button></div><code>Console.WriteLine(1);</code></pre>'
  );
});

// 13. Nested blockquotes and recursion depth cap
test("renders nested blockquotes and caps deep nesting without stack overflow", () => {
  const nested = "> Outer\n> > Inner\n> > > Deep";
  assert.equal(
    md(nested),
    "<blockquote><p>Outer</p><blockquote><p>Inner</p><blockquote><p>Deep</p></blockquote></blockquote></blockquote>"
  );

  const deep = "> ".repeat(64) + "leaf";
  const rendered = md(deep);
  assert.ok(rendered.startsWith("<blockquote>"));
  assert.ok(rendered.includes("leaf"));
  const openCount = (rendered.match(/<blockquote>/g) || []).length;
  const closeCount = (rendered.match(/<\/blockquote>/g) || []).length;
  assert.equal(openCount, closeCount);
  assert.ok(openCount <= 17, `Expected bounded blockquote depth, got ${openCount}`);
});

// 14. Paragraph termination before tilde fences, indented fences, H5/H6, and horizontal rules
test("stops paragraphs before tilde fences, indented fences, H5/H6, and horizontal rules", () => {
  assert.equal(
    md("Intro\n~~~ts\nconst a = 1;\n~~~"),
    '<p>Intro</p><pre><div class="pre-head"><span class="lang">ts</span><button type="button" data-act="copy-code">COPY</button></div><code>const a = 1;</code></pre>'
  );
  assert.equal(
    md("Intro\n  ```sh\nls\n  ```"),
    '<p>Intro</p><pre><div class="pre-head"><span class="lang">sh</span><button type="button" data-act="copy-code">COPY</button></div><code>ls</code></pre>'
  );
  assert.equal(
    md("Intro\n##### Subheading\n###### Minor"),
    "<p>Intro</p><h5>Subheading</h5><h6>Minor</h6>"
  );
  assert.equal(
    md("Above\n---\nBelow"),
    "<p>Above</p><hr><p>Below</p>"
  );
});

// 15. HTML escaping and https?: link filtering
test("escapes HTML in body and code spans and blocks non-http(s) links", () => {
  assert.equal(
    md("`<script>alert(1)</script>` and <b>raw</b>"),
    "<p><code>&lt;script&gt;alert(1)&lt;/script&gt;</code> and &lt;b&gt;raw&lt;/b&gt;</p>"
  );
  assert.equal(
    md("[click](javascript:alert(1))"),
    "<p>[click](javascript:alert(1))</p>"
  );
  assert.equal(
    inline(esc("**`code`** and [`link`](https://example.com)")),
    '<b><code>code</code></b> and <a href="https://example.com" target="_blank" rel="noopener noreferrer"><code>link</code></a>'
  );
});

// 16. Private-use Unicode sentinel collision safety and $ replacement safety
test("handles literal private-use sentinels and $ replacement patterns safely", () => {
  assert.equal(
    md("Literal \uE000C0\uE000 and `$& $1 $$`"),
    "<p>Literal \uE000C0\uE000 and <code>$&amp; $1 $$</code></p>"
  );
});

// 17. Multi-backtick inline code spans
test("supports multi-backtick inline code containing single backticks", () => {
  assert.equal(
    md("Use ``a ` b * c`` here"),
    "<p>Use <code>a ` b * c</code> here</p>"
  );
});

// 18. CSS and zero-CDN guardrails in web/index.html
test("includes h5/h6 styles, .table-wrap horizontal scroll, and zero external CDNs", () => {
  assert.match(html, /\.body h1,\s*\.body h2,\s*\.body h3,\s*\.body h4,\s*\.body h5,\s*\.body h6\s*\{/);
  assert.match(html, /\.body \.table-wrap\s*\{[^}]*overflow-x:\s*auto/);
  assert.match(html, /\.body table\s*\{[^}]*margin:\s*0\s*;/);
  assert.doesNotMatch(html, /<link\b[^>]*rel=["']stylesheet["']/i);
  assert.doesNotMatch(html, /<script\b[^>]*\bsrc=/i);
});

let passed = 0;
for (const { name, fn } of tests) {
  try {
    fn();
    passed++;
    console.log(`PASS  ${name}`);
  } catch (err) {
    console.error(`FAIL  ${name}`);
    console.error(err);
    process.exitCode = 1;
  }
}

console.log(`\n${passed}/${tests.length} tests passed`);
