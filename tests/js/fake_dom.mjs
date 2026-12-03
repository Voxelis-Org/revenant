// A tiny DOM, enough for web/viewer.js under Node: elements built by createElement or innerHTML
// (well-formed markup only), simple selectors (tag, .class, [attr], [attr="v"], descendants),
// bubbling events, focus and document.activeElement. No layout, no network, no dependencies.

const VOID = new Set(["img", "input", "br", "link", "hr", "meta"]);
const ENTITIES = { "&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": '"', "&#39;": "'" };
const decode = (s) => s.replace(/&(amp|lt|gt|quot|#39);/g, (m) => ENTITIES[m]);

export class Event {
  constructor(type, init = {}) {
    this.type = type;
    this.bubbles = Boolean(init.bubbles);
    this.defaultPrevented = false;
    this.target = null;
    this.currentTarget = null;
    this._stop = false;
    Object.assign(this, init);
  }
  preventDefault() {
    this.defaultPrevented = true;
  }
  stopPropagation() {
    this._stop = true;
  }
}

class Target {
  constructor() {
    this._listeners = new Map();
  }
  addEventListener(type, fn, opts) {
    if (!fn) return;
    const once = typeof opts === "object" && Boolean(opts?.once);
    const signal = typeof opts === "object" ? opts?.signal : undefined;
    if (signal?.aborted) return;
    const list = this._listeners.get(type) || [];
    if (list.some((l) => l.fn === fn)) return;
    const entry = { fn, once };
    list.push(entry);
    this._listeners.set(type, list);
    signal?.addEventListener("abort", () => this.removeEventListener(type, fn));
  }
  removeEventListener(type, fn) {
    const list = this._listeners.get(type);
    if (list) this._listeners.set(type, list.filter((l) => l.fn !== fn));
  }
  _fire(event) {
    event.currentTarget = this;
    for (const l of [...(this._listeners.get(event.type) || [])]) {
      if (l.once) this.removeEventListener(event.type, l.fn);
      typeof l.fn === "function" ? l.fn.call(this, event) : l.fn.handleEvent(event);
    }
  }
  dispatchEvent(event) {
    event.target = this;
    for (let node = this; node && !event._stop; node = event.bubbles ? node.parentNode : null) node._fire(event);
    return !event.defaultPrevented;
  }
}

class Node extends Target {
  constructor(doc) {
    super();
    this.ownerDocument = doc;
    this.parentNode = null;
    this.childNodes = [];
  }
  get isConnected() {
    let n = this;
    while (n.parentNode) n = n.parentNode;
    return n === this.ownerDocument;
  }
  get textContent() {
    return this.childNodes.map((c) => c.textContent).join("");
  }
  set textContent(v) {
    this.replaceChildren();
    if (v !== "" && v != null) this.appendChild(new Text(this.ownerDocument, String(v)));
  }
  contains(other) {
    for (let n = other; n; n = n.parentNode) if (n === this) return true;
    return false;
  }
  appendChild(child) {
    child.remove?.();
    child.parentNode = this;
    this.childNodes.push(child);
    return child;
  }
  insertBefore(child, ref) {
    child.remove?.();
    child.parentNode = this;
    const at = ref ? this.childNodes.indexOf(ref) : -1;
    if (at < 0) this.childNodes.push(child);
    else this.childNodes.splice(at, 0, child);
    return child;
  }
  append(...nodes) {
    for (const n of nodes) this.appendChild(typeof n === "string" ? new Text(this.ownerDocument, n) : n);
  }
  prepend(...nodes) {
    const first = this.childNodes[0] || null;
    for (const n of nodes) this.insertBefore(typeof n === "string" ? new Text(this.ownerDocument, n) : n, first);
  }
  replaceChildren(...nodes) {
    for (const c of this.childNodes) c.parentNode = null;
    this.childNodes = [];
    this.append(...nodes);
  }
  remove() {
    if (!this.parentNode) return;
    const siblings = this.parentNode.childNodes;
    siblings.splice(siblings.indexOf(this), 1);
    this.parentNode = null;
  }
  get children() {
    return this.childNodes.filter((c) => c instanceof Element);
  }
  querySelectorAll(selector) {
    const out = [];
    const walk = (n) => {
      for (const c of n.children) {
        if (matches(c, selector)) out.push(c);
        walk(c);
      }
    };
    walk(this);
    return out;
  }
  querySelector(selector) {
    return this.querySelectorAll(selector)[0] || null;
  }
}

class Text extends Node {
  constructor(doc, data) {
    super(doc);
    this.data = data;
  }
  get textContent() {
    return this.data;
  }
  set textContent(v) {
    this.data = String(v);
  }
  get children() {
    return [];
  }
}

const REFLECTED = ["id", "src", "href", "title", "type", "rel", "alt", "role"];

export class Element extends Node {
  constructor(doc, tag) {
    super(doc);
    this.tagName = tag.toUpperCase();
    this.localName = tag.toLowerCase();
    this.attributes = new Map();
    this.style = {};
    const el = this;
    this.classList = {
      _get: () => (el.getAttribute("class") || "").split(/\s+/).filter(Boolean),
      contains: (c) => el.classList._get().includes(c),
      add: (...cs) => el.setAttribute("class", [...new Set([...el.classList._get(), ...cs])].join(" ")),
      remove: (...cs) => el.setAttribute("class", el.classList._get().filter((x) => !cs.includes(x)).join(" ")),
      toggle: (c, force) => {
        const on = force === undefined ? !el.classList.contains(c) : Boolean(force);
        on ? el.classList.add(c) : el.classList.remove(c);
        return on;
      },
    };
    this.dataset = new Proxy(
      {},
      {
        get: (_, k) => (typeof k === "string" ? el.getAttribute("data-" + k.replace(/[A-Z]/g, (m) => "-" + m.toLowerCase())) ?? undefined : undefined),
        set: (_, k, v) => {
          el.setAttribute("data-" + k.replace(/[A-Z]/g, (m) => "-" + m.toLowerCase()), String(v));
          return true;
        },
      },
    );
  }
  getAttribute(name) {
    return this.attributes.has(name) ? this.attributes.get(name) : null;
  }
  setAttribute(name, value) {
    this.attributes.set(name, String(value));
  }
  hasAttribute(name) {
    return this.attributes.has(name);
  }
  removeAttribute(name) {
    this.attributes.delete(name);
  }
  get className() {
    return this.getAttribute("class") || "";
  }
  set className(v) {
    this.setAttribute("class", v);
  }
  get hidden() {
    return this.hasAttribute("hidden");
  }
  set hidden(v) {
    v ? this.setAttribute("hidden", "") : this.removeAttribute("hidden");
  }
  get disabled() {
    return this.hasAttribute("disabled");
  }
  set disabled(v) {
    v ? this.setAttribute("disabled", "") : this.removeAttribute("disabled");
  }
  get tabIndex() {
    const v = this.getAttribute("tabindex");
    return v == null ? (["button", "a", "input", "select"].includes(this.localName) ? 0 : -1) : Number(v);
  }
  set tabIndex(v) {
    this.setAttribute("tabindex", String(v));
  }
  set innerHTML(html) {
    this.replaceChildren(...parse(this.ownerDocument, html));
  }
  get innerHTML() {
    return this.childNodes.map(serialize).join("");
  }
  insertAdjacentHTML(where, html) {
    const nodes = parse(this.ownerDocument, html);
    if (where === "afterbegin") this.prepend(...nodes);
    else if (where === "beforeend") this.append(...nodes);
    else throw new Error(`fake DOM: insertAdjacentHTML ${where}`);
  }
  focus() {
    if (this.isConnected) this.ownerDocument._active = this;
  }
  blur() {
    if (this.ownerDocument._active === this) this.ownerDocument._active = null;
  }
  click() {
    if (this.disabled) return;
    this.dispatchEvent(new Event("click", { bubbles: true, detail: 1 }));
  }
  get clientWidth() {
    return 640;
  }
  get clientHeight() {
    return 480;
  }
  getBoundingClientRect() {
    return { left: 0, top: 0, width: 640, height: 480 };
  }
  setPointerCapture() {}
  /** A short label in assertion messages; printing the whole tree of a fake DOM never ends well. */
  [Symbol.for("nodejs.util.inspect.custom")]() {
    const cls = this.className ? `.${this.className.split(/\s+/).join(".")}` : "";
    return `<${this.localName}${cls}> ${JSON.stringify(this.textContent.slice(0, 40))}`;
  }
}
for (const name of REFLECTED) {
  Object.defineProperty(Element.prototype, name, {
    get() {
      return this.getAttribute(name) ?? "";
    },
    set(v) {
      this.setAttribute(name, v);
    },
  });
}

function serialize(n) {
  if (n instanceof Text) return n.data;
  const attrs = [...n.attributes].map(([k, v]) => ` ${k}="${v}"`).join("");
  return `<${n.localName}${attrs}>${VOID.has(n.localName) ? "" : n.childNodes.map(serialize).join("") + `</${n.localName}>`}`;
}

function parse(doc, html) {
  const root = new Element(doc, "template");
  let at = root;
  const tag = /<(\/?)([a-zA-Z][\w-]*)((?:\s+[^\s=>/]+(?:\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"'>]+))?)*)\s*(\/?)>/g;
  let last = 0;
  for (let m; (m = tag.exec(html)); ) {
    if (m.index > last) at.appendChild(new Text(doc, decode(html.slice(last, m.index))));
    last = tag.lastIndex;
    const [, closing, name, attrs, selfClosing] = m;
    if (closing) {
      for (let n = at; n !== root; n = n.parentNode) {
        if (n.localName === name.toLowerCase()) {
          at = n.parentNode;
          break;
        }
      }
      continue;
    }
    const el = new Element(doc, name);
    for (const a of attrs.matchAll(/([^\s=>/]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+)))?/g)) {
      el.setAttribute(a[1].toLowerCase(), decode(a[2] ?? a[3] ?? a[4] ?? ""));
    }
    at.appendChild(el);
    if (!selfClosing && !VOID.has(el.localName)) at = el;
  }
  if (last < html.length) at.appendChild(new Text(doc, decode(html.slice(last))));
  const nodes = [...root.childNodes];
  root.replaceChildren();
  return nodes;
}

function matchesCompound(el, part) {
  const re = /([a-zA-Z][\w-]*)|\.([\w-]+)|\[([\w-]+)(?:="([^"]*)")?\]/g;
  let used = 0;
  for (let m; (m = re.exec(part)); ) {
    used += m[0].length;
    if (m[1] && el.localName !== m[1].toLowerCase()) return false;
    if (m[2] && !el.classList.contains(m[2])) return false;
    if (m[3] && (!el.hasAttribute(m[3]) || (m[4] !== undefined && el.getAttribute(m[3]) !== m[4]))) return false;
  }
  if (used !== part.length) throw new Error(`fake DOM: unsupported selector part ${part}`);
  return true;
}

function matches(el, selector) {
  return selector.split(",").some((one) => {
    const parts = one.trim().split(/\s+/);
    if (!matchesCompound(el, parts.at(-1))) return false;
    let n = el.parentNode;
    for (let i = parts.length - 2; i >= 0; i--) {
      while (n && !(n instanceof Element && matchesCompound(n, parts[i]))) n = n.parentNode;
      if (!n) return false;
      n = n.parentNode;
    }
    return true;
  });
}

export class Document extends Node {
  constructor() {
    super(null);
    this.ownerDocument = this;
    this._active = null;
    this.documentElement = this.createElement("html");
    this.appendChild(this.documentElement);
    this.head = this.createElement("head");
    this.body = this.createElement("body");
    this.documentElement.append(this.head, this.body);
  }
  createElement(tag) {
    return new Element(this, tag);
  }
  createTextNode(data) {
    return new Text(this, data);
  }
  get activeElement() {
    return this._active && this._active.isConnected ? this._active : this.body;
  }
}

/** Install document, window and the browser globals web/viewer.js reads. */
export function installDom() {
  const document = new Document();
  const win = new Target();
  globalThis.document = document;
  globalThis.window = globalThis;
  for (const k of ["addEventListener", "removeEventListener", "dispatchEvent", "_fire"]) globalThis[k] = win[k].bind(win);
  globalThis._listeners = win._listeners;
  globalThis.devicePixelRatio = 1;
  globalThis.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });
  globalThis.ResizeObserver = class {
    observe() {}
    disconnect() {}
  };
  globalThis.requestAnimationFrame = () => 0;
  globalThis.cancelAnimationFrame = () => {};
  return document;
}
