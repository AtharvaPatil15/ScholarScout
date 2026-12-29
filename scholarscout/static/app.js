"use strict";

const EXAMPLES = [
  "What are the most effective recent methods for reducing hallucinations in large language models?",
  "How is retrieval-augmented generation evaluated for multi-hop question answering?",
  "Which vision-language models are used for medical images, and how well do they work?",
  "How does federated learning train models on private data without sharing it?",
];
const FOLLOWUPS = ["How is this evaluated?", "What are the limitations?", "Explain it more simply"];

const $ = (id) => document.getElementById(id);
const el = (tag, className, text) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
};

let history = []; // {role, content} pairs sent with each question
let focused = null; // the paper "Ask about this paper" points at
let running = null; // AbortController while an answer streams
let paperCount = "";

/* ---------- Papers ---------- */

function formatDate(iso) {
  const date = new Date(`${iso}T00:00:00Z`);
  return Number.isNaN(date.getTime())
    ? iso
    : date.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
}

function card(paper, number) {
  const node = $("card").content.firstElementChild.cloneNode(true);
  const find = (selector) => node.querySelector(selector);
  node.dataset.number = number;
  find(".badge").textContent = number;
  find("h3").textContent = paper.title;
  find(".authors").textContent = paper.authors;
  find(".authors").title = paper.authors;
  find(".date").textContent = formatDate(paper.published);
  find(".category").textContent = paper.category;
  find(".abstract").textContent = paper.abstract;
  find(".more").addEventListener("click", (event) => {
    const open = find(".abstract").classList.toggle("open-full");
    event.target.textContent = open ? "Less" : "More";
    event.target.setAttribute("aria-expanded", String(open));
  });
  if (paper.url.startsWith("https://")) find(".open").href = paper.url;
  if (paper.id) find(".about").addEventListener("click", () => askAbout(paper));
  else find(".about").remove();
  return node;
}

/* ---------- Sources panel ---------- */

let shownSources = null;

function showSources(sources) {
  if (shownSources !== sources) {
    shownSources = sources;
    $("source-list").replaceChildren(...sources.map((paper, i) => card(paper, i + 1)));
    $("source-count").textContent = sources.length === 1 ? "1 paper" : `${sources.length} papers found`;
    $("source-list").scrollTop = 0;
  }
  $("ask-view").classList.remove("empty");
}

function highlight(number, chip) {
  document.querySelectorAll(".cite.on").forEach((node) => node.classList.remove("on"));
  chip.classList.add("on");
  for (const node of $("source-list").children) {
    const on = node.dataset.number === String(number);
    node.classList.toggle("on", on);
    if (on) node.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }
}

/* ---------- Answer text ---------- */

// A small, safe subset of Markdown: paragraphs, lists, **bold**, *italic* and [n] citations.
function inline(parent, text, sources) {
  const pattern = /\*\*(.+?)\*\*|\*(\S[^*]*?)\*|\[(\d+(?:\s*,\s*\d+)*)\]/g;
  let last = 0;
  for (const match of text.matchAll(pattern)) {
    parent.append(text.slice(last, match.index));
    last = match.index + match[0].length;
    if (match[1] !== undefined) {
      const strong = el("strong");
      inline(strong, match[1], sources);
      parent.append(strong);
    } else if (match[2] !== undefined) {
      const em = el("em");
      inline(em, match[2], sources);
      parent.append(em);
    } else {
      for (const part of match[3].split(",")) {
        const number = Number(part);
        if (!sources || number < 1 || number > sources.length) {
          parent.append(`[${number}]`);
          continue;
        }
        const chip = el("button", "cite", String(number));
        chip.type = "button";
        chip.title = sources[number - 1].title;
        chip.setAttribute("aria-label", `Source ${number}: ${sources[number - 1].title}`);
        chip.addEventListener("click", () => {
          showSources(sources);
          $("sources").classList.add("open");
          highlight(number, chip);
        });
        parent.append(chip);
      }
    }
  }
  parent.append(text.slice(last));
}

function render(target, text, sources) {
  const blocks = [];
  let list = null;
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    const item = line.match(/^(?:[-*•]|\d+\.)\s+(.*)$/);
    if (item) {
      if (!list) blocks.push((list = el("ul")));
      const li = el("li");
      inline(li, item[1], sources);
      list.append(li);
    } else if (line) {
      list = null;
      const p = el("p");
      inline(p, line.replace(/^#+\s*/, ""), sources);
      blocks.push(p);
    }
  }
  target.replaceChildren(...blocks);
}

/* ---------- References and finding more ---------- */

function shortAuthors(authors) {
  const names = authors.split(",").map((name) => name.trim()).filter(Boolean);
  return names.length > 2 ? `${names[0]} et al.` : names.join(" and ");
}

// The list at the end of an answer: the papers it cites, or all it was given if it cites none.
function references(text, sources) {
  const cited = new Set();
  for (const match of text.matchAll(/\[(\d+(?:\s*,\s*\d+)*)\]/g)) {
    for (const part of match[1].split(",")) {
      const number = Number(part);
      if (number >= 1 && number <= sources.length) cited.add(number);
    }
  }
  const numbers = cited.size ? [...cited].sort((a, b) => a - b) : sources.map((_, i) => i + 1);
  const section = el("section", "references");
  section.append(el("h3", "", cited.size ? "Sources" : "Papers consulted"));
  const list = el("ol");
  for (const number of numbers) {
    const paper = sources[number - 1];
    const item = el("li");
    const chip = el("button", "cite", String(number));
    chip.type = "button";
    chip.setAttribute("aria-label", `Show source ${number}`);
    chip.addEventListener("click", () => {
      showSources(sources);
      $("sources").classList.add("open");
      highlight(number, chip);
    });
    const entry = el("span");
    const title = el(paper.url.startsWith("https://") ? "a" : "span", "", paper.title);
    if (title.tagName === "A") {
      title.href = paper.url;
      title.target = "_blank";
      title.rel = "noopener";
    }
    const by = [shortAuthors(paper.authors), paper.published.slice(0, 4), `arXiv:${paper.arxiv_id}`];
    entry.append(title, el("span", "by", by.filter(Boolean).join(" · ")));
    item.append(chip, entry);
    list.append(item);
  }
  section.append(list);
  return section;
}

function elsewhere(query) {
  const line = el("p", "note", "Search elsewhere: ");
  const places = [
    ["Google Scholar", "https://scholar.google.com/scholar?q="],
    ["Semantic Scholar", "https://www.semanticscholar.org/search?q="],
  ];
  for (const [name, address] of places) {
    const link = el("a", "link", name);
    link.href = address + encodeURIComponent(query);
    link.target = "_blank";
    link.rel = "noopener";
    line.append(link, " ");
  }
  return line;
}

function findOnArxiv(query) {
  ask(`Find papers on arXiv: ${query}`, null, query, true);
}

// Shown when the collection had nothing.
function offerBox(offer) {
  const box = el("div", "offer");
  if (!offer.searched) {
    const button = el("button", "button primary", "Find research papers on arXiv");
    button.type = "button";
    button.addEventListener("click", () => findOnArxiv(offer.query));
    box.append(button, el("p", "note", "Searches arxiv.org live. Your question is sent there."));
  }
  box.append(elsewhere(offer.query));
  return box;
}

/* ---------- Asking ---------- */

const ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth"];

// "Tell me more about paper 2" means the second paper in the list on screen. The model is then
// given that one paper, so the question it receives says "this paper" instead of a number.
const PAPER_REFERENCE =
  /(?:\bthe\s+)?\b(?:(?:paper|source)\s*(?:number\s*|#\s*)?\[?(\d+)\]?(?!\w)|(first|second|third|fourth|fifth|sixth)\s+(?:paper|source)\b(?!\s+(?:on|about|to)\b))|\[(\d+)\]/i;

function referenced(question) {
  const match = question.match(PAPER_REFERENCE);
  const number = match ? Number(match[1] || match[3]) || ORDINALS.indexOf(match[2].toLowerCase()) + 1 : 0;
  const paper = shownSources && shownSources[number - 1];
  return paper && paper.id ? { paper, sent: question.replace(PAPER_REFERENCE, "this paper") } : null;
}

async function* events(response) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop();
    for (const line of lines) if (line) yield JSON.parse(line);
  }
}

function setBusy(busy) {
  $("send").textContent = busy ? "Stop" : "Send";
}

function followToEnd() {
  const scroll = $("scroll");
  return scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 80;
}

async function ask(question, paper = focused, sent = question, live = false) {
  if (running) return;
  running = new AbortController();
  setBusy(true);
  $("welcome").hidden = true;
  document.querySelectorAll(".followups").forEach((node) => node.remove());

  const user = el("div", "turn-user");
  user.append(el("p", "", question));
  const answer = el("article", "answer");
  const body = el("div");
  const searching = live ? "Searching arXiv" : `Searching ${paperCount} papers`;
  const status = el("p", "status", paper ? "Reading the paper" : searching);
  answer.append(body, status);
  $("thread").append(user, answer);
  user.scrollIntoView({ block: "start" });

  let text = "";
  let sources = null;
  let failure = "";
  let offer = null;
  let finished = false;
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: sent, history: live ? [] : history.slice(-6), paper_id: paper ? paper.id : null, live }),
      signal: running.signal,
    });
    if (!response.ok) throw new Error(`The server answered ${response.status}.`);
    for await (const event of events(response)) {
      const follow = followToEnd();
      if (event.type === "sources") {
        sources = event.sources;
        showSources(sources);
        status.textContent = sources.length === 1 ? "Writing the answer" : `Reading ${sources.length} papers`;
      } else if (event.type === "token") {
        status.remove();
        text += event.text;
        render(body, text, sources);
      } else if (event.type === "offer") {
        offer = event;
      } else if (event.type === "error") {
        failure = event.text;
      } else if (event.type === "done") {
        finished = true;
      }
      if (follow) $("scroll").scrollTop = $("scroll").scrollHeight;
    }
    if (!finished && !failure) failure = "The answer was cut off. Is the server still running?";
  } catch (error) {
    if (error.name === "AbortError") answer.append(el("p", "note", "Stopped."));
    else failure = error instanceof TypeError ? "Cannot reach ScholarScout. Is it still running?" : error.message;
  }
  status.remove();
  running = null;
  setBusy(false);
  if (!answer.isConnected) return; // "New chat" was pressed: remember nothing from the old one

  if (failure) {
    const box = el("p", "error", failure);
    const retry = el("button", "link", "Try again");
    retry.type = "button";
    retry.addEventListener("click", () => {
      user.remove();
      answer.remove();
      ask(question, paper, sent, live);
    });
    box.append(retry);
    answer.append(box);
    return;
  }
  if (!text) return;
  const asked = paper ? `About the paper "${paper.title}": ${sent}` : question;
  history.push({ role: "user", content: asked }, { role: "assistant", content: text.slice(0, 7900) });
  history = history.slice(-6);
  if (offer && offer.refused) answer.append(offerBox(offer));
  if (sources) {
    const open = el("button", "button show-sources", `Sources (${sources.length})`);
    open.type = "button";
    open.addEventListener("click", () => {
      showSources(sources);
      $("sources").classList.add("open");
    });
    const followups = el("div", "followups");
    for (const suggestion of FOLLOWUPS) {
      const chip = el("button", "button", suggestion);
      chip.type = "button";
      chip.addEventListener("click", () => ask(suggestion));
      followups.append(chip);
    }
    if (offer && !offer.refused) {
      const chip = el("button", "button", "Find more on arXiv");
      chip.type = "button";
      chip.title = "Searches arxiv.org live. Your question is sent there.";
      chip.addEventListener("click", () => findOnArxiv(offer.query));
      followups.append(chip);
    }
    answer.append(references(text, sources), open, followups);
  }
}

function askAbout(paper) {
  focused = paper;
  $("focus").hidden = false;
  $("focus-title").textContent = paper.title;
  $("sources").classList.remove("open");
  showView("ask");
  $("input").placeholder = "Ask about this paper…";
  $("input").focus();
}

function clearFocus() {
  focused = null;
  $("focus").hidden = true;
  $("input").placeholder = "Ask about the research…";
}

function newChat() {
  if (running) running.abort();
  history = [];
  shownSources = null;
  clearFocus();
  $("thread").replaceChildren();
  $("source-list").replaceChildren();
  $("welcome").hidden = false;
  $("ask-view").classList.add("empty");
  $("sources").classList.remove("open");
  showView("ask");
  $("input").focus();
}

/* ---------- Views, composer, search ---------- */

function showView(name) {
  for (const view of ["ask", "browse"]) {
    $(`${view}-view`).hidden = view !== name;
    $(`tab-${view}`).toggleAttribute("aria-current", false);
  }
  $(`tab-${name}`).setAttribute("aria-current", "page");
}

function grow() {
  const input = $("input");
  input.style.height = "auto";
  input.style.height = `${input.scrollHeight}px`;
}

$("form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (running) {
    running.abort();
    return;
  }
  const question = $("input").value.trim();
  if (!question) return;
  $("input").value = "";
  grow();
  const pointed = focused ? null : referenced(question);
  if (pointed) ask(question, pointed.paper, pointed.sent);
  else ask(question);
});
$("input").addEventListener("input", grow);
$("input").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!running) $("form").requestSubmit();
  }
});

$("search-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const query = $("search-input").value.trim();
  if (!query) return;
  $("browse-note").textContent = "Searching…";
  try {
    const response = await fetch(`/api/search?q=${encodeURIComponent(query)}`);
    if (!response.ok) throw new Error();
    const { papers } = await response.json();
    $("results").replaceChildren(...papers.map((paper, i) => card(paper, i + 1)));
    $("browse-note").textContent = `${papers.length} closest papers for “${query}”`;
  } catch {
    $("results").replaceChildren();
    $("browse-note").textContent = "Search failed. Check that ScholarScout and Ollama are running.";
  }
});

$("tab-ask").addEventListener("click", () => showView("ask"));
$("tab-browse").addEventListener("click", () => {
  showView("browse");
  $("search-input").focus();
});
$("new-chat").addEventListener("click", newChat);
$("focus-clear").addEventListener("click", clearFocus);
$("sources-close").addEventListener("click", () => $("sources").classList.remove("open"));
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") $("sources").classList.remove("open");
});

for (const question of EXAMPLES) {
  const button = el("button", "example", question);
  button.type = "button";
  button.addEventListener("click", () => ask(question, null));
  $("examples").append(button);
}

fetch("/api/status")
  .then((response) => response.json())
  .then((status) => {
    paperCount = status.papers.toLocaleString("en-US");
    $("corpus").textContent = `${paperCount} arXiv papers · up to ${formatDate(status.newest)} · answered by ${status.model}`;
    $("welcome-text").textContent = `Answers come from ${paperCount} arXiv papers, with the papers beside them.`;
  })
  .catch(() => {
    $("corpus").textContent = "Server not reachable";
  });
