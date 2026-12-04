// Hosted sign-in. Open and approval enrollment can be enabled in site settings.
const message = document.getElementById("message");
const title = document.getElementById("auth-title");
const intro = document.getElementById("signin-intro");
const invite = document.getElementById("invite-note");
const switchLink = document.getElementById("auth-switch");
const forms = { signin: document.getElementById("form-signin"), signup: document.getElementById("form-signup") };

function destination() {
  const next = new URLSearchParams(location.search).get("next") || "/";
  if (!next.startsWith("/")) return "/";
  try {
    const url = new URL(next, location.origin);
    if (url.origin === location.origin) return url.href;
  } catch {
    // A malformed path falls back to the app home.
  }
  return "/";
}

for (const form of Object.values(forms)) {
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = form.querySelector("button[type=submit]");
    button.disabled = true;
    message.hidden = true;
    try {
      const res = await fetch(form.action, {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json", "X-Revenant": "1" },
        body: JSON.stringify(Object.fromEntries(new FormData(form))),
        credentials: "same-origin",
      });
      if (!res.ok) {
        const data = await res.json().catch(() => null);
        throw new Error(data?.error?.message || "The server couldn't complete your request. Try again.");
      }
      location.assign(destination());
    } catch (err) {
      message.textContent = err.message;
      message.hidden = false;
      button.disabled = false;
    }
  });
}

async function start() {
  try {
    const res = await fetch("/auth/me", { headers: { Accept: "application/json" }, credentials: "same-origin" });
    const data = await res.json();
    if (data.account) return location.replace(destination());
    if (!["approval", "open"].includes(data.signup)) return;

    const signingUp = location.pathname === "/signup";
    forms.signin.hidden = signingUp;
    forms.signup.hidden = !signingUp;
    invite.hidden = true;
    switchLink.hidden = false;
    switchLink.href = (signingUp ? "/signin" : "/signup") + location.search;
    switchLink.textContent = signingUp ? "Already have an account? Sign in" : "New to Revenant? Create an account";
    if (signingUp) {
      title.textContent = "Create an account";
      document.title = "Revenant · Create an account";
      intro.textContent = data.signup === "approval" ? "An admin approves your account before you can upload." : "Create an account to upload your first video.";
    } else {
      intro.textContent = "Use your account name or email and password.";
    }
  } catch {
    // The sign-in form is available even if the session check fails.
  }
}

start();
