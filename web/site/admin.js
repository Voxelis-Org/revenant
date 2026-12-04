// Account creation and management for the hosted site (api/site.py).

const table = document.getElementById("accounts");
const body = table.querySelector("tbody");
const message = document.getElementById("message");
const create = document.getElementById("admin-create");
const form = create.querySelector("form");
const created = document.getElementById("created-account");
const ACTIONS = { pending: ["approved", "Approve"], approved: ["disabled", "Disable"], disabled: ["approved", "Enable"] };

function say(text) {
  message.textContent = text;
  message.hidden = !text;
}

function cell(text) {
  const td = document.createElement("td");
  td.textContent = text;
  return td;
}

async function call(path, init = {}) {
  const res = await fetch(path, { credentials: "same-origin", ...init, headers: { Accept: "application/json", ...init.headers } });
  const data = await res.json().catch(() => null);
  if (res.status === 401) location.replace("/signin?next=%2Fadmin");
  if (!res.ok) throw new Error(data?.error?.message || `${res.status} ${res.statusText}`);
  return data;
}

function write(path, payload) {
  return call(path, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Revenant": "1" },
    body: JSON.stringify(payload),
  });
}

async function setState(id, state) {
  await write(`/admin/accounts/${encodeURIComponent(id)}`, { state });
  await load();
}

async function load() {
  try {
    const { accounts } = await call("/admin/accounts");
    body.replaceChildren(
      ...accounts.map((a) => {
        const tr = document.createElement("tr");
        tr.append(cell(a.username || "—"), cell(a.email), cell(a.name || "—"), cell(a.created_at.slice(0, 10)), cell(String(a.jobs_today)), cell(a.state));
        const td = document.createElement("td");
        const action = ACTIONS[a.state];
        if (action) {
          const button = document.createElement("button");
          button.type = "button";
          button.textContent = action[1];
          button.addEventListener("click", () => setState(a.id, action[0]).catch((e) => say(e.message)));
          td.append(button);
        }
        tr.append(td);
        return tr;
      }),
    );
    table.hidden = false;
    create.hidden = false;
    say("");
  } catch (err) {
    say(err.message);
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = form.querySelector("button[type=submit]");
  button.disabled = true;
  created.hidden = true;
  say("");
  try {
    const { account } = await write("/admin/accounts", Object.fromEntries(new FormData(form)));
    form.reset();
    created.textContent = `Created ${account.username}. They can sign in with the account name and initial password.`;
    created.hidden = false;
    await load();
  } catch (err) {
    say(err.message);
  } finally {
    button.disabled = false;
  }
});

load();
