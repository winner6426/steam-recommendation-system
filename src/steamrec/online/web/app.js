"use strict";

// Participant page of the online interleaving study. The page never learns which model drafted a game.
const $ = (s) => document.querySelector(s);
const $$ = (s) => document.querySelectorAll(s);
const KEY = "steamrec-online";
const art = (id) => `https://cdn.akamai.steamstatic.com/steam/apps/${id}/header.jpg`;
const store = (id) => `https://store.steampowered.com/app/${id}/`;
const RATINGS = [["like", "👍 Muốn chơi/thích"], ["played", "✓ Đã chơi rồi"], ["dislike", "👎 Không hứng thú"]];

const state = { info: null, participant: null, round: null, picks: { games: new Map(), tags: new Set() }, ratings: {} };

function esc(text) {
  return String(text ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

async function api(path, body) {
  const options = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const response = await fetch(`/api/online/${path}`, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}

function showError(error) {
  const box = $("#error");
  box.textContent = error ? `Lỗi: ${error.message || error}` : "";
  box.classList.toggle("hidden", !error);
}

function show(id) {
  for (const s of ["#intro", "#pick", "#rate", "#done"]) $(s).classList.toggle("hidden", s !== id);
  window.scrollTo(0, 0);
}

function setRound(n) {
  for (const el of $$(".js-round")) el.textContent = n;
  $("#progress").textContent = n ? `Vòng ${n}/${state.info.rounds}` : "";
}

function save() {
  localStorage.setItem(KEY, JSON.stringify({ participant: state.participant, study: state.info.study }));
}

// ---------- pick ----------
function pickCount() { return state.picks.games.size + state.picks.tags.size; }

function renderPicked() {
  const chips = [...state.picks.games.entries()].map(([id, title]) =>
    `<button class="chip on" data-game="${id}" title="Bỏ chọn">${esc(title)} ✕</button>`)
    .concat([...state.picks.tags].map((t) => `<button class="chip on" data-tag="${esc(t)}" title="Bỏ chọn">#${esc(t)} ✕</button>`));
  $("#picked").innerHTML = chips.join("") || '<span class="muted">Chưa chọn gì.</span>';
  const n = pickCount();
  $("#recommend-btn").disabled = n < state.info.min_picks || n > state.info.max_picks;
  for (const el of $$("#tags .chip")) el.classList.toggle("on", state.picks.tags.has(el.dataset.tag));
}

function togglePick(kind, key, label) {
  const set = kind === "game" ? state.picks.games : state.picks.tags;
  if (set.has(key)) set.delete(key);
  else if (pickCount() >= state.info.max_picks) return showError(new Error(`Chọn tối đa ${state.info.max_picks} mục`));
  else kind === "game" ? set.set(key, label) : set.add(key);
  showError(null);
  renderPicked();
}

let searchTimer = null;
async function search() {
  const q = $("#search").value.trim();
  if (!q) { $("#results").innerHTML = ""; return; }
  const data = await api(`search?q=${encodeURIComponent(q)}&n=12`);
  $("#results").innerHTML = data.games.map((g) =>
    `<button class="result" data-game="${g.app_id}" data-title="${esc(g.title)}">
       <img src="${art(g.app_id)}" alt="" loading="lazy" onerror="this.style.visibility='hidden'">
       <span>${esc(g.title)}</span></button>`).join("") || '<span class="muted">Không tìm thấy.</span>';
}

async function startPick() {
  state.picks = { games: new Map(), tags: new Set() };
  $("#search").value = "";
  $("#results").innerHTML = "";
  renderPicked();
  show("#pick");
}

// ---------- rate ----------
function renderRound(round) {
  state.round = round;
  state.ratings = {};
  setRound(round.round_no);
  $("#cards").innerHTML = round.items.map((g) => `
    <article class="card" data-app="${g.app_id}">
      <a href="${store(g.app_id)}" target="_blank" rel="noopener"><img src="${art(g.app_id)}" alt="${esc(g.title)}" loading="lazy"
         onerror="this.replaceWith(Object.assign(document.createElement('div'),{className:'noart',textContent:this.alt}))"></a>
      <div class="card-body">
        <h3>${esc(g.title)}</h3>
        <div class="tags">${(g.tags || []).slice(0, 5).map((t) => `<span>${esc(t)}</span>`).join("")}</div>
        <div class="rating">${RATINGS.map(([v, label]) => `<button class="rate" data-value="${v}">${label}</button>`).join("")}</div>
      </div>
    </article>`).join("");
  updateRemaining();
  show("#rate");
}

function updateRemaining() {
  const left = state.round.items.length - Object.keys(state.ratings).length;
  $("#submit-btn").disabled = left > 0;
  $("#remaining").textContent = left > 0 ? `Còn ${left} game chưa đánh giá` : "";
}

// ---------- flow ----------
async function boot() {
  try {
    state.info = await api("info");
    for (const el of $$(".js-rounds")) el.textContent = state.info.rounds;
    for (const el of $$(".js-k")) el.textContent = state.info.k;
    for (const el of $$(".js-picks")) el.textContent = `${state.info.min_picks}–${state.info.max_picks}`;
    for (const el of $$(".js-tagnote")) el.classList.toggle("hidden", !state.info.allow_tags);
    $(".tags-box").classList.toggle("hidden", !state.info.allow_tags);
    if (state.info.allow_tags) {
      const tags = await api("tags");
      $("#tags").innerHTML = tags.tags.slice(0, 60).map((t) => `<button class="chip" data-tag="${esc(t.tag)}">#${esc(t.tag)}</button>`).join("");
    }
    const saved = JSON.parse(localStorage.getItem(KEY) || "null");
    if (saved && saved.study === state.info.study && saved.participant) {
      state.participant = saved.participant;
      await resume();
    }
  } catch (error) { showError(error); }
}

async function resume() {
  // A reloaded page continues where it was: the pending round unchanged, the next pick, or done.
  try {
    const where = await api("resume", { participant: state.participant });
    if (where.pending) renderRound(where.pending);
    else if (where.done) { setRound(0); show("#done"); }
    else { setRound(where.next_round); startPick(); }
  } catch (error) {
    localStorage.removeItem(KEY);  // unknown participant (e.g. a new study): start again
    state.participant = null;
  }
}

$("#consent").addEventListener("change", (e) => { $("#start-btn").disabled = !e.target.checked; });
$("#start-btn").addEventListener("click", async () => {
  try {
    const data = await api("start", { gamer_level: $("#gamer-level").value || null });
    state.participant = data.participant;
    save();
    setRound(1);
    startPick();
  } catch (error) { showError(error); }
});

$("#search").addEventListener("input", () => { clearTimeout(searchTimer); searchTimer = setTimeout(() => search().catch(showError), 250); });
$("#results").addEventListener("click", (e) => {
  const b = e.target.closest(".result");
  if (b) togglePick("game", Number(b.dataset.game), b.dataset.title);
});
$("#tags").addEventListener("click", (e) => { const b = e.target.closest(".chip"); if (b) togglePick("tag", b.dataset.tag); });
$("#picked").addEventListener("click", (e) => {
  const b = e.target.closest(".chip");
  if (!b) return;
  if (b.dataset.game) togglePick("game", Number(b.dataset.game));
  else togglePick("tag", b.dataset.tag);
});

$("#recommend-btn").addEventListener("click", async () => {
  $("#recommend-btn").disabled = true;
  try {
    const round = await api("round", { participant: state.participant, games: [...state.picks.games.keys()], tags: [...state.picks.tags] });
    showError(null);
    renderRound(round);
  } catch (error) { showError(error); renderPicked(); }
});

$("#cards").addEventListener("click", (e) => {
  const b = e.target.closest(".rate");
  if (!b) return;
  const card = b.closest(".card");
  state.ratings[card.dataset.app] = b.dataset.value;
  for (const x of card.querySelectorAll(".rate")) x.classList.toggle("on", x === b);
  card.classList.add("rated");
  updateRemaining();
});

$("#submit-btn").addEventListener("click", async () => {
  $("#submit-btn").disabled = true;
  try {
    const result = await api("feedback", { participant: state.participant, round_id: state.round.round_id, ratings: state.ratings });
    showError(null);
    if (result.done) { setRound(0); show("#done"); }
    else { setRound(result.next_round); startPick(); }
  } catch (error) { showError(error); updateRemaining(); }
});

boot();
