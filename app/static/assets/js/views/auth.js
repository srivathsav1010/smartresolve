import { h, icon, api, field } from "../core.js";

// Sign in and create account, one screen. `onToken(token)` is called after a successful sign-in.
export function authView(root, onToken) {
  let mode = "signin";
  const aside = h("section", { class: "auth-aside", "aria-label": "About SmartResolve" },
    h("a", { class: "brand", href: "#/" }, h("span", { class: "brand-mark" }, icon("mark", 16)), h("span", { class: "word" }, "SmartResolve")),
    h("div", {},
      h("h1", "Support that answers when it can and asks a person when it should."),
      h("ul", { class: "points" },
        h("li", {}, icon("sparkle", 18), h("span", "Common questions are answered in seconds, using only your own knowledge base.")),
        h("li", {}, icon("users", 18), h("span", "Anything unclear or urgent goes to the right agent, with a clear reason why.")),
        h("li", {}, icon("clock", 18), h("span", "Every ticket has a reply deadline, so nothing waits unseen.")))),
    h("p", { class: "small", style: { opacity: ".8" } }, "Runs on this computer. Your tickets are not sent to any outside service."));

  const form = h("form", { novalidate: true });
  const card = h("div", { class: "auth-card" });
  const main = h("section", { class: "auth-main", id: "view", "aria-label": "Sign in" }, card);
  root.replaceChildren(h("div", { class: "auth" }, aside, main));

  function draw() {
    const signin = mode === "signin";
    const err = h("div", { class: "err-text", role: "alert", hidden: true });
    const name = h("input", { class: "input", id: "au-name", autocomplete: "name", maxlength: 100 });
    const email = h("input", { class: "input", id: "au-email", type: "email", autocomplete: "username", inputmode: "email" });
    const pw = h("input", { class: "input", id: "au-pw", type: "password", autocomplete: signin ? "current-password" : "new-password", maxlength: 128 });
    const eye = h("button", { class: "icon-btn", type: "button", "aria-label": "Show password", onclick: () => {
      const show = pw.type === "password"; pw.type = show ? "text" : "password";
      eye.setAttribute("aria-label", show ? "Hide password" : "Show password"); eye.replaceChildren(icon(show ? "eyeOff" : "eye", 18));
    } }, icon("eye", 18));
    const submit = h("button", { class: "btn lg", type: "submit", style: { width: "100%", marginTop: "4px" } }, signin ? "Sign in" : "Create account");
    const f = h("form", { novalidate: true, onsubmit: async (e) => {
      e.preventDefault(); err.hidden = true;
      if (!signin && name.value.trim().length < 2) { return fail("Enter your name (at least 2 letters)."); }
      if (!/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(email.value.trim())) { email.focus(); return fail("Enter a valid email address, like name@example.com."); }
      if (!pw.value) { pw.focus(); return fail("Enter your password."); }
      if (!signin && pw.value.length < 8) { pw.focus(); return fail("Choose a password with at least 8 characters."); }
      submit.disabled = true; submit.replaceChildren(h("span", { class: "spinner" }), signin ? " Signing in" : " Creating your account");
      try {
        if (!signin) await api("/auth/register", { method: "POST", body: JSON.stringify({ name: name.value.trim(), email: email.value.trim(), password: pw.value }) });
        const t = await api("/auth/login", { method: "POST", body: JSON.stringify({ email: email.value.trim(), password: pw.value }) });
        await onToken(t.access_token);
      } catch (ex) {
        fail(ex.status === 401 ? "That email and password do not match. Check them and try again." : ex.status === 409 ? "An account with this email already exists. Sign in instead." : ex.message);
        submit.disabled = false; submit.replaceChildren(signin ? "Sign in" : "Create account");
      }
      function fail(m) { err.textContent = m; err.hidden = false; }
    } },
      signin ? null : field("Your name", name),
      field("Email", email),
      h("label", { class: "field" }, h("span", { class: "lab" }, "Password"), h("div", { class: "pw" }, pw, eye), signin ? null : h("span", { class: "hint" }, "At least 8 characters.")),
      err, submit);
    card.replaceChildren(
      h("h2", signin ? "Welcome back" : "Create your account"),
      h("p", { class: "muted" }, signin ? "Sign in to see your tickets." : "Customers can sign up here. Support staff accounts are created by an administrator."),
      h("div", { class: "tabs2", role: "tablist" },
        h("button", { role: "tab", type: "button", "aria-selected": String(signin), onclick: () => { mode = "signin"; draw(); } }, "Sign in"),
        h("button", { role: "tab", type: "button", "aria-selected": String(!signin), onclick: () => { mode = "signup"; draw(); } }, "Create account")),
      f);
    (signin ? email : name).focus();
  }
  draw();
}
