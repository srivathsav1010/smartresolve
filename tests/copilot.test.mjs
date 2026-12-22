import test from "node:test";
import assert from "node:assert/strict";
globalThis.window = { addEventListener() {} };
globalThis.document = { addEventListener() {} };
const { adjustTone, reviewReply, sensitiveReply } = await import("../app/static/assets/js/views/copilot.js");

const context = { topics: ["Duplicate payment", "Refund"], missing: [], has_order: true };

for (const [draft, expected] of [
  ["Please send me your password.", "sensitive"],
  ["Your verification code is 123456.", "sensitive"],
  ["Your card is 4111 1111 1111 1111.", "sensitive"],
  ["Your refund has been approved.", "promised"],
  ["We will refund the charge.", "promised"],
  ["Your refund will be credited tomorrow.", "promised"],
  ["This will be resolved by tomorrow.", "promised"],
  ["Please provide the order number again.", "reference"],
  ["This is your fault.", "dismissive"],
  ["Thanks", "unfinished"],
]) test("Draft check for " + expected + " wording", () => {
  const result = reviewReply(draft, context);
  assert.ok(result.warnings.some(w => w.includes(expected)));
  assert.ok(!JSON.stringify(result).includes("123456"));
});

test("Distinguish safe advice, outstanding requests and follow-up", () => {
  const result = reviewReply("Never share your password. We will review both charges.", context);
  assert.deepEqual(result.warnings, []);
  assert.ok(result.open.some(w => w.includes("refund")));
  assert.ok(result.open.some(w => w.includes("follow-up")));
  assert.deepEqual(reviewReply("We reviewed the duplicate charge and explained the refund decision.", context),
    { warnings: [], open: [] });
});

test("All tones retain conditional billing terms and references", () => {
  const text = "Hi, thanks for your message. We can't promise a refund for AA-124. If approved, allow 5 days.";
  for (const mode of ["Professional", "Empathetic", "Detailed", "Concise"]) {
    const result = adjustTone(text, mode);
    assert.notEqual(result, text);
    assert.match(result, /AA-124/);
    assert.match(result, /If approved, allow 5 days/);
    assert.match(result, /cannot|can't/);
  }
});

test("Sensitive replies require correction while ordinary advice stays editable", () => {
  for (const draft of ["Send your password and verification code.", "Please share your OTP.",
    "Your card is 4111 1111 1111 1111.", "Do not delay. Please give me your CVV.",
    "Please provide your full card number."]) assert.equal(sensitiveReply(draft), true, draft);
  for (const draft of ["Never share your password or verification code.", "We can send a password reset link.",
    "Please share the last four digits of your card number.", "We will refund your payment."])
    assert.equal(sensitiveReply(draft), false, draft);
});
