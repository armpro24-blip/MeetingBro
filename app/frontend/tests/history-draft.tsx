// From app/frontend: node node_modules/esbuild/bin/esbuild tests/history-draft.tsx --bundle --jsx=automatic --outfile=<temp>/test.js
// Load test.js in a blank HTML body; page title reports PASS or the error.
import "../src/App.css";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { HistoryModal } from "../src/components/HistoryModal";

Object.assign(window, { IS_REACT_ACT_ENVIRONMENT: true });
const meetings = ["Alpha", "Beta"].map(id => ({
  id, title: id, started_at: "2026-01-01", ended_at: "2026-01-02", segment_count: 1,
}));
const line = { id: "line", text: "Monday", start_time: 0, end_time: 1, translations: {} };
const row = (id: string, start_time: number, text: string) => ({
  id, start_time, end_time: start_time + 1, text, quality: "ok", translations: {},
});
const decision = "Wir haben beschlossen, am 14. Mai 50 kg zu liefern.";
const transcript = [
  line, row("duplicate", 2, "Same."), row("other", 2, "Same."),
  row("de", 3.25, "Gut! Ich prüfe den Plan."),
  ...Array.from({ length: 20 }, (_, i) => row("context" + i, 5 + i, "Context.")),
  row("date", 25, decision),
  row("zh", 26, "开始。我们决定周一发布。结束。"),
  row("head", 27, "I will send"), row("tail", 28, "the plan."),
];
const summary = {
  summary_type: "final_summary", source_segment_ids: transcript.map(s => s.id),
  content: "## Discussion excerpts\n- [0.0-1.0] Monday\n- [2.0-3.0] Same.\n- [0.0-1.0] Mon\n- [0.0-2.0] Monday",
};
const revision = {
  id: 1, is_current: true,
  content: "## Discussion excerpts\n- [0.0-1.0] Tuesday\n- [0.0-1.0] Monday",
};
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
  if (path.endsWith("/final-note-revisions") && init?.method === "POST") return response([revision]);
  if (path.endsWith("/summaries")) {
    if (path.includes("/Beta/")) return response([{ ...summary, content:
      "## Gesprächsauszüge\n- [3.2-4.2] Ich prüfe den Plan.\n\n## 可能的决策\n- [26.0-27.0] 我们决定周一发布。" +
      "\n\n## Mögliche Entscheidungen\n- [25.0-26.0] " + decision +
      "\n\n## Possible follow-ups\n- [27.0-29.0] I will send the plan.",
    }]);
    return response([summary]);
  }
  return response(path.includes("/meetings?") ? meetings : path.endsWith("/transcript") ? transcript : []);
};

async function click(selector: string) {
  const button = Array.from(document.querySelectorAll<HTMLElement>("button, .modal-overlay"))
    .find(el => el.matches(selector.startsWith(".") ? selector : "button") &&
      (selector.startsWith(".") || el.textContent === selector));
  if (!button) throw Error("Missing " + selector);
  button.focus();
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

function links(expected: string[]) {
  const buttons = Array.from(document.querySelectorAll<HTMLButtonElement>(".history__summary button"));
  if (buttons.map(b => b.textContent).join() !== expected.join()) throw Error("Unexpected links: " + buttons.map(b => b.textContent));
  return buttons;
}

async function jump(time: string, ...texts: string[]) {
  await click(time);
  const rows = Array.from(document.querySelectorAll(".excerpt-source"));
  const rect = rows[0]?.getBoundingClientRect();
  const panel = document.querySelector(".history__detail")!.getBoundingClientRect();
  if (!rect || rect.bottom < panel.top || rect.top > panel.bottom) throw Error("Offscreen source " + time);
  if (document.activeElement !== rows[0] || rows.length !== texts.length ||
      rows.some((row, i) => row.querySelector("p")?.textContent !== texts[i]) ||
      document.querySelectorAll("article").length !== transcript.length) throw Error("Wrong source " + time);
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
  if (!links(["[0.0-1.0]"])[0].disabled) throw Error("Jump enabled during edit");
  await click("[0.0-1.0]");
  if (editor()?.value !== "Tuesday" || search.value !== "monday") throw Error("Jump lost edit");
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
  if (document.activeElement !== search) throw Error("Clear lost focus");
  Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(search, "Context");
  await act(async () => { search.dispatchEvent(new Event("input", { bubbles: true })); });
  if (document.activeElement !== search) throw Error("Search lost focus");
  links([]);
  await click("Update final notes offline");
  links(["[0.0-1.0]"]);
  await jump("[0.0-1.0]", "Tuesday");
  if (search.value) throw Error("Jump left a filter active");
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
  await jump("[3.2-4.2]", "Gut! Ich prüfe den Plan.");
  await jump("[25.0-26.0]", decision);
  await jump("[26.0-27.0]", "开始。我们决定周一发布。结束。");
  await jump("[27.0-29.0]", "I will send", "the plan.");
  await jump("[27.0-29.0]", "I will send", "the plan.");
  await edit("Friday");
  discard = true;
  await click(".history__item");
  if (editor()) throw Error("Confirmed discard blocked");
  discard = false;
  await click(".modal__close");
  if (!closed) throw Error("Close blocked after save");
}

run().then(() => document.title = "PASS", error => document.title = String(error));
