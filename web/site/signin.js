// Sign-in and sign-up for the hosted site (api/site.py, docs/site.md). No inline script: the
// site's Content-Security-Policy allows only files from this origin.

const message = document.getElementById("message");
const tabs = { signin: document.getElementById("tab-signin"), signup: document.getElementById("tab-signup") };
const forms = { signin: document.getElementById("form-signin"), signup: document.getElementById("form-signup") };

/** Where to go after signing in: a path on this site only, never another origin. */
function nextPath() {
  const next = new URLSearchParams(location.search).get("next") || "/";
  return next.startsWith("/") && !next.startsWith("//") && !next.startsWith("/\\") ? next : "/";
}

function show(which) {
  for (const [name, tab] of Object.entries(tabs)) {
    const on = name === which;
    tab.setAttribute("aria-selected", String(on));
    forms[name].hidden = !on;
  }
  message.hidden = true;
  history.replaceState(null, "", (which === "signup" ? "/signup" : "/signin") + location.search);
}

function say(text) {
  message.textContent = text;
  message.hidden = false;
}

async function post(path, body) {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json", "X-Revenant": "1" },
    body: JSON.stringify(body),
    credentials: "same-origin",
  });
  let data = null;
  try {
    data = await res.json();
  } catch {
    // not JSON
  }
  if (!res.ok) throw new Error(data?.error?.message || `${res.status} ${res.statusText}`);
  return data;
}

for (const [name, form] of Object.entries(forms)) {
  tabs[name].addEventListener("click", () => show(name));
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const fields = Object.fromEntries(new FormData(form));
    if (!fields.email || !fields.password) return say("Enter your email and password.");
    const button = form.querySelector("button[type=submit]");
    button.disabled = true;
    try {
      await post(name === "signup" ? "/auth/signup" : "/auth/login", fields);
      location.assign(nextPath());
    } catch (err) {
      say(err.message);
      button.disabled = false;
    }
  });
}

async function start() {
  if (location.pathname === "/signup") show("signup");
  try {
    const res = await fetch("/auth/me", { headers: { Accept: "application/json" }, credentials: "same-origin" });
    const data = await res.json();
    if (data.account) return location.replace(nextPath());
    if (data.signup === "closed") {
      tabs.signup.hidden = true;
      show("signin");
    } else if (data.signup === "open") {
      document.getElementById("signup-note").textContent = "New accounts can upload videos right away, within a daily limit.";
    }
  } catch {
    // the form still works
  }
}

start();
