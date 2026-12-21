import { h, icon, api, field } from "../core.js";

const portals = {
  customer: ["Customer", "user", "Get help and track your requests", "Use your customer account to view and reply to tickets."],
  agent: ["Agent", "inbox", "Respond to assigned tickets", "Use your staff account to open the support queue."],
  admin: ["Admin", "lock", "Manage your team and operations", "Use your administrator account to manage support."],
};

export function authView(root, onToken) {
  let mode = "signin", role = "customer";
  const choices = h("div", { class: "portal-choices", role: "group", "aria-label": "Choose your workspace" });
  const card = h("div", { class: "auth-card" });
  const brand = h("div", { class: "brand" }, h("span", { class: "brand-mark" }, icon("check", 22)), "SmartResolve");
  const hint = h("p", { class: "portal-hint", role: "status" });
  const aside = h("section", { class: "portal-aside" },
    h("h1", "Choose your ", h("em", "workspace.")), choices, hint);
  const shell = h("div", { class: "portal" }, brand, aside, h("section", { class: "portal-form", "aria-label": "Account access" }, card));
  delete root.dataset.role;
  delete root.dataset.compact;
  root.replaceChildren(shell);
  for (const [key, [title, symbol, detail]] of Object.entries(portals)) {
    choices.append(h("button", { type: "button", "data-portal": key, "aria-controls": "portal-login", onclick: () => {
      if (role === key && mode === "signin") return;
      role = key; mode = "signin"; draw();
    } }, h("span", { class: "stub" }, icon(symbol, 18), icon("checkCircle", 18)),
      h("span", { class: "face", "aria-hidden": "true" }, h("i"), h("i"), h("span")),
      h("b", title), h("span", { class: "sr-only" }, detail)));
  }
  card.id = "portal-login";
  const motion = matchMedia("(prefers-reduced-motion: no-preference)");
  shell.onpointermove = event => {
    if (event.pointerType !== "mouse" || !motion.matches) return;
    const box = choices.getBoundingClientRect();
    const clamp = v => Math.max(-1, Math.min(1, v));
    choices.style.setProperty("--look-x", clamp((event.clientX - box.x) / box.width * 2 - 1) * 3 + "px");
    choices.style.setProperty("--look-y", clamp((event.clientY - box.y) / box.height * 2 - 1) * 3 + "px");
  };

  function draw() {
    const signin = mode === "signin";
    const [title, symbol, , detail] = portals[role];
    const action = signin ? "Sign in as " + title : "Create account";
    document.title = action + " | SmartResolve";
    shell.dataset.role = role;
    hint.textContent = portals[role][2] + ".";
    for (const option of choices.children) option.setAttribute("aria-pressed", String(option.dataset.portal === role));
    const busy = value => {
      card.setAttribute("aria-busy", String(value));
      for (const button of shell.querySelectorAll("button")) button.disabled = value;
    };
    const err = h("div", { class: "err-text", role: "alert", hidden: true });
    const name = h("input", { class: "input", id: "au-name", autocomplete: "name", maxlength: 100 });
    const email = h("input", { class: "input", id: "au-email", type: "email", autocomplete: "username", inputmode: "email" });
    const pw = h("input", { class: "input", id: "au-pw", type: "password", autocomplete: signin ? "current-password" : "new-password", maxlength: 128 });
    const eye = h("button", { class: "icon-btn", type: "button", "aria-label": "Show password", onclick: () => {
      const show = pw.type === "password"; pw.type = show ? "text" : "password";
      eye.setAttribute("aria-label", show ? "Hide password" : "Show password"); eye.replaceChildren(icon(show ? "eyeOff" : "eye", 18));
    } }, icon("eye", 18));
    const submit = h("button", { class: "btn lg", type: "submit", style: { width: "100%", marginTop: "4px" } }, action);
    const f = h("form", { novalidate: true, onsubmit: async (e) => {
      e.preventDefault(); err.hidden = true; shell.classList.remove("invalid");
      if (!signin && name.value.trim().length < 2) { return fail("Enter your name (at least 2 letters)."); }
      if (!/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(email.value.trim())) { email.focus(); return fail("Enter a valid email address, like name@example.com."); }
      if (!pw.value) { pw.focus(); return fail("Enter your password."); }
      if (!signin && pw.value.length < 8) { pw.focus(); return fail("Choose a password with at least 8 characters."); }
      busy(true); submit.replaceChildren(h("span", { class: "spinner" }), signin ? " Signing in" : " Creating your account");
      try {
        if (!signin) await api("/auth/register", { method: "POST", body: JSON.stringify({ name: name.value.trim(), email: email.value.trim(), password: pw.value }) });
        const t = await api("/auth/login", { method: "POST", body: JSON.stringify({ email: email.value.trim(), password: pw.value }) });
        await onToken(t.access_token, role);
      } catch (ex) {
        fail(ex.status === 401 ? "That email and password do not match. Check them and try again." : ex.status === 409 ? "An account with this email already exists. Sign in instead." : ex.message);
        busy(false); submit.replaceChildren(action);
      }
      function fail(m) { shell.classList.add("invalid"); err.textContent = m; err.hidden = false; }
    } },
      signin ? null : field("Your name", name),
      field("Email", email),
      h("label", { class: "field" }, h("span", { class: "lab" }, "Password"), h("div", { class: "pw" }, pw, eye), signin ? null : h("span", { class: "hint" }, "At least 8 characters.")),
      err, submit);
    f.addEventListener("input", () => {
      shell.classList.remove("invalid");
      err.hidden = true;
    });
    card.replaceChildren(
      h("div", { class: "portal-kicker" }, icon(symbol, 17), title + " workspace", h("span", { class: "barcode", "aria-hidden": "true" })),
      h("h2", signin ? title + " sign in" : "Create your account"),
      h("p", { class: "muted" }, signin ? detail : "Register to submit requests and follow their progress."),
      f,
      role === "customer" ? h("div", { class: "signup-switch" },
        signin ? "New to SmartResolve? " : "Already registered? ",
        h("button", { class: "btn quiet", type: "button", onclick: () => {
          mode = signin ? "signup" : "signin"; draw();
          card.querySelector("input").focus();
        } }, signin ? "Create account" : "Sign in")) :
        h("p", { class: "signup-switch muted small" }, "Need access? Contact your workspace administrator."));
  }
  draw();
}
