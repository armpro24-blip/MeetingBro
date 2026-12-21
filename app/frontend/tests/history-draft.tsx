// From app/frontend: node node_modules/esbuild/bin/esbuild tests/history-draft.tsx --bundle --jsx=automatic --outfile=<temp>/test.js
// Load test.js in a blank HTML body; page title reports PASS or the error.
import { act } from "react";
import { createRoot } from "react-dom/client";
import { HistoryModal } from "../src/components/HistoryModal";

const meetings = ["Alpha", "Beta"].map(id => ({
  id, title: id, started_at: "2026-01-01", ended_at: "2026-01-02", segment_count: 1,
}));
const line = { id: "line", text: "Monday", start_time: 0, translations: {} };
let failSave = true;
let closed = false;
let discard = false;
window.confirm = () => discard;
const response = (data: unknown) => ({ ok: true, json: async () => data }) as Response;
window.fetch = async (url, init) => {
  if (init?.method === "PATCH") {
    if (failSave) return new Response(null, { status: 500 });
    return response({ ...line, original_text: line.text, ...JSON.parse(String(init.body)) });
  }
  const path = String(url);
  return response(path.includes("/meetings?") ? meetings : path.endsWith("/transcript") ? [line] : []);
};

async function click(selector: string) {
  const button = Array.from(document.querySelectorAll<HTMLElement>("button, .modal-overlay"))
    .find(el => el.matches(selector.startsWith(".") ? selector : "button") &&
      (selector.startsWith(".") || el.textContent === selector));
  if (!button) throw Error("Missing " + selector);
  await act(async () => button.click());
}

const editor = () => document.querySelector("textarea");
async function edit(text: string) {
  await click("Edit");
  Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")!.set!.call(editor(), text);
  await act(async () => { editor()!.dispatchEvent(new Event("input", { bubbles: true })); });
}

function checkActions(disabled: boolean) {
  const actions = document.querySelectorAll<HTMLButtonElement>(".history__detail-actions button");
  if (actions.length < 2 || Array.from(actions).some(button => button.disabled !== disabled)) {
    throw Error("Unexpected meeting action state");
  }
}

async function run() {
  await act(async () => createRoot(document.body.appendChild(document.createElement("main"))).render(
    <HistoryModal open onClose={() => { closed = true; }} />
  ));
  await click(".history__item");
  const search = document.querySelector<HTMLInputElement>('[role="search"] input')!;
  Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(search, "monday");
  await act(async () => { search.dispatchEvent(new Event("input", { bubbles: true })); });
  await edit("Tuesday");
  checkActions(true);
  for (const target of [".modal-overlay", ".modal__close", ".history__item", ".history__item:last-child"]) {
    await click(target);
    if (closed || editor()?.value !== "Tuesday") throw Error("Lost draft via " + target);
  }
  await click("Save");
  await click(".modal-overlay");
  if (closed || editor()?.value !== "Tuesday" || !document.querySelector('[role="alert"]')) {
    throw Error("Failed save lost draft");
  }
  failSave = false;
  await click("Save");
  const result = document.querySelector("article");
  if (editor() || !result?.textContent?.includes("Tuesday") || search.value !== "monday" ||
      result.querySelector("mark")?.textContent !== "Monday") {
    throw Error("Saved correction not found and highlighted by original wording");
  }
  await click("Clear");
  checkActions(false);
  await edit("Wednesday");
  checkActions(true);
  await click("Cancel");
  checkActions(false);
  if (!document.body.innerText.includes("Tuesday") || !document.body.innerText.includes("Monday")) {
    throw Error("Cancel did not preserve correction and original");
  }
  await click(".history__item:last-child");
  if (!document.querySelector(".selected")?.textContent?.includes("Beta")) throw Error("Navigation blocked");
  await edit("Friday");
  discard = true;
  await click(".history__item");
  if (editor()) throw Error("Confirmed discard blocked");
  discard = false;
  await click(".modal__close");
  if (!closed) throw Error("Close blocked after save");
}

run().then(() => document.title = "PASS", error => document.title = String(error));
