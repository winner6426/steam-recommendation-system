"use strict";

const state = { info: null, user: null, recs: null, picks: { games: [], tags: [] } };
const MAX_PICKS = 5;
const $ = (id) => document.getElementById(id);
const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

// Store art is loaded from the public CDN by app_id; a generated tile replaces it when missing.
const art = {
  header: (id) => `https://cdn.akamai.steamstatic.com/steam/apps/${id}/header.jpg`,
  capsule: (id) => `https://cdn.akamai.steamstatic.com/steam/apps/${id}/capsule_184x69.jpg`,
};

function hue(n) { return (Number(n) * 47) % 360; }

function placeholder(img) {
  const box = img.parentElement;
  const id = img.dataset.app || 0;
  const div = document.createElement("div");
  div.className = "ph";
  div.style.background = `linear-gradient(135deg, hsl(${hue(id)} 45% 32%), hsl(${(hue(id) + 60) % 360} 40% 18%))`;
  div.textContent = img.alt || `App ${id}`;
  box.replaceChild(div, img);
}
window.placeholder = placeholder;

function image(kind, game, extra = "") {
  return `<img src="${art[kind](game.app_id)}" alt="${esc(game.title)}" data-app="${game.app_id}"
    loading="lazy" onerror="placeholder(this)" ${extra}>`;
}

async function api(path) {
  const res = await fetch(path);
  const body = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
  if (!res.ok) throw new Error(body.error || `HTTP ${res.status}`);
  return body;
}

function toast(message) {
  const t = $("toast");
  t.textContent = message;
  t.classList.remove("hidden");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => t.classList.add("hidden"), 4000);
}

function avatar(el, userId) {
  const id = String(userId);
  el.textContent = id.slice(-2);
  el.style.background = `linear-gradient(135deg, hsl(${hue(id.slice(-4))} 55% 45%), hsl(${(hue(id.slice(-4)) + 90) % 360} 50% 25%))`;
}

function price(game) {
  if (game.price == null) return "";
  if (game.price === 0) return `<span class="price free"><span class="vals"><span class="final">Miễn phí</span></span></span>`;
  if (game.discount > 0 && game.price_original > game.price) {
    return `<span class="price"><span class="disc">-${Math.round(game.discount)}%</span><span class="vals">
      <span class="orig">$${game.price_original.toFixed(2)}</span><span class="final">$${game.price.toFixed(2)}</span></span></span>`;
  }
  return `<span class="price plain"><span class="vals"><span class="final">$${game.price.toFixed(2)}</span></span></span>`;
}

function tags(list, n = 4) {
  return `<div class="tags">${(list || []).slice(0, n).map((t) => `<span class="tag">${esc(t)}</span>`).join("")}</div>`;
}

function year(game) { return game.release ? game.release.slice(0, 4) : "—"; }

/* ---------- landing ---------- */
async function loadSamples() {
  const box = $("sample-users");
  try {
    const { users } = await api("/api/sample?n=8");
    box.innerHTML = users.map((u) => `
      <div class="sample-user" data-user="${u.user_id}">
        <div class="avatar" data-avatar="${u.user_id}"></div>
        <div><b>User ${u.user_id}</b>
        <span>Xem gợi ý</span></div>
      </div>`).join("");
    box.querySelectorAll("[data-avatar]").forEach((el) => avatar(el, el.dataset.avatar));
    box.querySelectorAll(".sample-user").forEach((el) =>
      el.addEventListener("click", () => openUser(el.dataset.user)));
  } catch (err) {
    box.innerHTML = `<div class="empty">Không tải được user mẫu: ${esc(err.message)}</div>`;
  }
}

/* ---------- user ---------- */
async function openUser(userId) {
  userId = String(userId).trim();
  if (!/^\d+$/.test(userId)) { toast("user_id phải là số nguyên"); return; }
  $("user-input").value = userId;
  document.body.classList.add("loading");
  try {
    const user = await api(`/api/user?id=${userId}`);
    state.user = user;
    history.replaceState(null, "", `?user=${userId}`);
    renderProfile(user);
    renderReviews();
    await loadRecs();
    showView("home");
    $("landing").classList.add("hidden");
    $("onboard").classList.add("hidden");
    ["profile", "recs", "reviews"].forEach((id) => $(id).classList.remove("hidden"));
    window.scrollTo({ top: 0, behavior: "smooth" });
  } catch (err) {
    toast(err.message);
  } finally {
    document.body.classList.remove("loading");
  }
}

function renderProfile(u) {
  avatar($("avatar"), u.user_id);
  $("profile-name").textContent = `User ${u.user_id}`;
  $("profile-sub").textContent = "";
  $("profile-badges").innerHTML = "";
  const stat = (v, label) => `<div class="stat"><b>${v ?? "—"}</b><span>${label}</span></div>`;
  $("profile-stats").innerHTML = stat(u.reviews_total, "review") + stat(u.products, "sản phẩm sở hữu");
}

async function loadRecs() {
  if (!state.user) return;
  const model = $("model-select").value;
  const k = $("k-select").value;
  $("recs").classList.add("loading");
  try {
    state.recs = await api(`/api/recommend?id=${state.user.user_id}&model=${encodeURIComponent(model)}&k=${k}`);
    renderRecs(state.recs);
  } catch (err) {
    toast(err.message);
  } finally {
    $("recs").classList.remove("loading");
  }
}

function renderModelInfo(r) {
  const box = $("model-info");
  box.classList.toggle("fallback", !!r.fallback);
  const lines = [];
  if (r.fallback) lines.push(`⚠ ${esc(r.fallback)}`);
  if (r.targets) lines.push(`${r.hits} / ${r.targets} game user review 👍 sau ${esc(r.cutoff)} nằm trong danh sách.`);
  box.innerHTML = lines.join("<br>");
  box.classList.toggle("hidden", !lines.length);
}

function renderRecs(r) {
  renderModelInfo(r);
  const [first, ...rest] = r.items;
  $("featured").innerHTML = first ? `
    <div class="featured-media">${image("header", first)}<span class="rank-flag">#1 GỢI Ý</span></div>
    <div class="featured-info">
      <h3>${esc(first.title)}</h3>
      ${tags(first.tags, 6)}
      <div class="meta-line">Phát hành ${esc(first.release || "—")} · ${esc(first.rating || "")}</div>
      <div class="bottom"><span></span>${price(first)}</div>
    </div>` : `<div class="empty">Không còn game nào để gợi ý.</div>`;
  $("featured").onclick = first ? () => openGame(first.app_id) : null;
  renderGrid($("rec-grid"), rest);
}

function card(g) {
  return `
    <div class="card" data-app="${g.app_id}">
      <div class="card-media">${image("header", g)}<span class="rank-flag">#${g.rank}</span></div>
      <div class="card-body">
        <div class="card-title">${esc(g.title)}</div>
        ${tags(g.tags, 3)}
        <div class="card-foot"><span class="score">${year(g)}</span>${price(g)}</div>
      </div>
    </div>`;
}

function renderGrid(box, items) {
  box.innerHTML = items.map(card).join("");
  box.querySelectorAll(".card").forEach((el) => el.addEventListener("click", () => openGame(el.dataset.app)));
}

/* ---------- new user (onboarding) ---------- */
async function loadTags() {
  try {
    const { tags: list } = await api("/api/tags");
    $("tag-list").innerHTML = list.slice(0, 40).map((t) =>
      `<button type="button" class="tag-pick" data-tag="${esc(t.tag)}" title="${t.games} game">${esc(t.tag)}</button>`).join("")
      || `<span class="muted">Không có tag nào.</span>`;
    $("tag-list").querySelectorAll(".tag-pick").forEach((el) => el.addEventListener("click", () => toggleTag(el.dataset.tag)));
  } catch (err) {
    $("tag-list").innerHTML = `<span class="muted">Không tải được tag: ${esc(err.message)}</span>`;
  }
}

function toggleTag(tag) {
  const list = state.picks.tags;
  if (list.includes(tag)) list.splice(list.indexOf(tag), 1);
  else if (list.length >= MAX_PICKS) { toast(`Chọn tối đa ${MAX_PICKS} tag`); return; }
  else list.push(tag);
  loadOnboard();
}

function pickGame(game) {
  const list = state.picks.games;
  $("game-results").classList.add("hidden");
  $("game-input").value = "";
  if (list.some((g) => g.app_id === game.app_id)) return;
  if (list.length >= MAX_PICKS) { toast(`Chọn tối đa ${MAX_PICKS} game`); return; }
  list.push(game);
  loadOnboard();
}

async function searchGames() {
  const q = $("game-input").value.trim();
  const box = $("game-results");
  if (!q) { box.classList.add("hidden"); return; }
  const mine = ++searchGames.seq;
  try {
    const { games } = await api(`/api/search?n=8&q=${encodeURIComponent(q)}`);
    if (mine !== searchGames.seq) return;  // a newer query is on its way
    box.innerHTML = games.length ? games.map((g, i) => `
      <div class="game-result" data-i="${i}">${image("capsule", g)}<span>${esc(g.title)}</span>
        <small>${year(g)}</small></div>`).join("") : `<div class="muted">Không tìm thấy game.</div>`;
    box.querySelectorAll(".game-result").forEach((el) => el.addEventListener("click", () => pickGame(games[el.dataset.i])));
    box.classList.remove("hidden");
  } catch (err) { toast(err.message); }
}
searchGames.seq = 0;

function renderPicks() {
  const { games, tags: chosen } = state.picks;
  $("picked").innerHTML = games.map((g) =>
    `<span class="chip" data-app="${g.app_id}">${esc(g.title)}<b aria-label="Bỏ chọn">×</b></span>`).join("")
    || `<span class="muted">Chưa chọn game nào.</span>`;
  $("picked").querySelectorAll(".chip").forEach((el) => el.addEventListener("click", () => {
    state.picks.games = games.filter((g) => String(g.app_id) !== el.dataset.app);
    loadOnboard();
  }));
  document.querySelectorAll(".tag-pick").forEach((el) => el.classList.toggle("on", chosen.includes(el.dataset.tag)));
}

async function loadOnboard() {
  renderPicks();
  const query = [...state.picks.games.map((g) => `game=${g.app_id}`),
                 ...state.picks.tags.map((t) => `tag=${encodeURIComponent(t)}`), `k=${state.info.top_k}`].join("&");
  const mine = ++loadOnboard.seq;
  $("onboard").classList.add("loading");
  try {
    const r = await api(`/api/onboard?${query}`);
    if (mine !== loadOnboard.seq) return;
    const skipped = r.ignored.length
      ? ` Bỏ qua: ${r.ignored.map((g) => esc(g.title)).join(", ")}.` : "";
    const picked = state.picks.games.length || state.picks.tags.length;
    $("onboard-summary").classList.remove("fallback");
    $("onboard-summary").innerHTML = (r.mode === "popularity"
      ? (picked ? "Chưa đủ dữ liệu cho lựa chọn này, hiển thị game phổ biến nhất." : "Game phổ biến nhất.")
      : "<b>Game giống với lựa chọn của bạn.</b>") + skipped;
    renderGrid($("onboard-grid"), r.items);
  } catch (err) {
    toast(err.message);
  } finally {
    if (mine === loadOnboard.seq) $("onboard").classList.remove("loading");
  }
}
loadOnboard.seq = 0;

function renderReviews() {
  const list = state.user?.reviews || [];
  const box = $("review-list");
  if (!list.length) {
    box.innerHTML = `<div class="empty">Không có review nào trong mục này.</div>`;
    return;
  }
  box.innerHTML = list.map((r) => `
    <div class="review" data-app="${r.app_id}">
      <div>${image("capsule", r)}</div>
      <div>
        <div class="review-title">${esc(r.title)}</div>
        <div class="review-meta">Đăng ngày ${esc(r.date)}${r.helpful ? ` · ${r.helpful} người thấy hữu ích` : ""}${r.funny ? ` · ${r.funny} người thấy vui` : ""}</div>
        ${tags(r.tags, 4)}
      </div>
      <div class="verdict">
        <div class="thumb ${r.recommended ? "up" : "down"}">${r.recommended ? "👍" : "👎"}</div>
        <div class="verdict-text"><b>${r.recommended ? "Recommended" : "Not Recommended"}</b>
          <span>${r.hours != null ? `${Number(r.hours).toFixed(1)} giờ đã chơi` : ""}</span></div>
      </div>
    </div>`).join("");
  box.querySelectorAll(".review").forEach((el) => el.addEventListener("click", () => openGame(el.dataset.app)));
}

/* ---------- views: home, all users, all games ---------- */
const VIEWS = ["home", "users", "games"];
const lists = {
  users: { page: 1, loaded: false, seq: 0 },
  games: { page: 1, loaded: false, seq: 0 },
};
const num = (v) => (v == null ? "—" : Number(v).toLocaleString("vi-VN"));

function showView(view) {
  VIEWS.forEach((v) => $(`view-${v}`).classList.toggle("hidden", v !== view));
  document.body.classList.toggle("wide", view !== "home");  // list tables get more width
  document.querySelectorAll(".nav-link").forEach((a) =>
    a.classList.toggle("active", view !== "home" && a.dataset.view === view));
  if (view !== "home" && !lists[view].loaded) loadList(view);
}

function route() {
  const hash = location.hash.slice(1);
  if (hash === "users" || hash === "games") { showView(hash); window.scrollTo({ top: 0 }); return; }
  showView("home");
  if (hash) document.getElementById(hash)?.scrollIntoView({ behavior: "smooth" });
}

function pager(view, total, page, size) {
  const pages = Math.max(1, Math.ceil(total / size));
  const box = $(`${view}-pager`);
  const btn = (p, label, off = false) =>
    `<button type="button" class="btn" data-page="${p}" ${off ? "disabled" : ""}>${label}</button>`;
  box.innerHTML = `${btn(1, "« Đầu", page <= 1)}${btn(page - 1, "‹ Trước", page <= 1)}
    <span class="muted">Trang <input type="number" min="1" max="${pages}" value="${page}" class="page-input"> / ${num(pages)}</span>
    ${btn(page + 1, "Sau ›", page >= pages)}${btn(pages, "Cuối »", page >= pages)}`;
  box.querySelectorAll("button[data-page]").forEach((b) => b.addEventListener("click", () => loadList(view, Number(b.dataset.page))));
  box.querySelector(".page-input").addEventListener("change", (e) => {
    const p = Math.min(pages, Math.max(1, Number(e.target.value) || 1));
    loadList(view, p);
  });
}

async function loadList(view, page = 1) {
  const st = lists[view];
  const mine = ++st.seq;
  const q = (id) => encodeURIComponent($(id).value.trim());
  const url = view === "users"
    ? `/api/users?q=${q("users-q")}&sort=${q("users-sort")}&page=${page}&size=50`
    : `/api/games?q=${q("games-q")}&tag=${q("games-tag")}&sort=${q("games-sort")}&page=${page}&size=50`;
  $(`view-${view}`).classList.add("loading");
  try {
    const r = await api(url);
    if (mine !== st.seq) return;
    st.page = page; st.loaded = true;
    $(`${view}-total`).textContent = `${num(r.total)} ${view === "users" ? "user" : "game"} khớp`;
    (view === "users" ? renderUsers : renderGames)(r);
    pager(view, r.total, r.page, r.size);
    window.scrollTo({ top: 0 });
  } catch (err) {
    toast(err.message);
  } finally {
    if (mine === st.seq) $(`view-${view}`).classList.remove("loading");
  }
}

function renderUsers(r) {
  const table = $("users-table");
  if (!r.users.length) { table.innerHTML = `<tr><td class="empty">Không có user nào khớp.</td></tr>`; return; }
  table.innerHTML = `<thead><tr>
      <th>#</th><th>User</th><th class="n">Sản phẩm</th><th class="n">Review (Steam)</th>
      <th class="n">Review trong dataset</th><th class="n">👍</th><th class="n">👎</th>
      <th class="n">Giờ chơi</th><th>Review đầu – cuối</th></tr></thead>
    <tbody>${r.users.map((u, i) => `
      <tr data-user="${u.user_id}">
        <td class="muted">${num((r.page - 1) * r.size + i + 1)}</td>
        <td><div class="who"><div class="avatar mini" data-avatar="${u.user_id}"></div><b>${u.user_id}</b></div></td>
        <td class="n">${num(u.products)}</td><td class="n">${num(u.reviews_total)}</td>
        <td class="n">${num(u.reviews)}</td><td class="n up">${num(u.positive)}</td>
        <td class="n down">${num(u.reviews - u.positive)}</td>
        <td class="n">${num(u.hours)}</td>
        <td class="muted">${u.first_review ? `${esc(u.first_review)} – ${esc(u.last_review)}` : "—"}</td>
      </tr>`).join("")}</tbody>`;
  table.querySelectorAll("[data-avatar]").forEach((el) => avatar(el, el.dataset.avatar));
  table.querySelectorAll("tr[data-user]").forEach((tr) => tr.addEventListener("click", () => {
    history.pushState(null, "", location.pathname);
    showView("home");
    openUser(tr.dataset.user);
  }));
}

function renderGames(r) {
  const table = $("games-table");
  if (!r.games.length) { table.innerHTML = `<tr><td class="empty">Không có game nào khớp.</td></tr>`; return; }
  table.innerHTML = `<thead><tr>
      <th>#</th><th>Game</th><th>app_id</th><th>Phát hành · nền tảng</th><th>Giá</th>
      <th>Đánh giá store</th><th class="n">Review (dataset)</th><th class="n">👍</th></tr></thead>
    <tbody>${r.games.map((g, i) => `
      <tr data-app="${g.app_id}">
        <td class="muted">${num((r.page - 1) * r.size + i + 1)}</td>
        <td><div class="game-cell"><div class="thumb-box">${image("capsule", g)}</div>
          <div><b>${esc(g.title)}</b>${tags(g.tags, 4)}</div></div></td>
        <td class="muted">${g.app_id}</td>
        <td class="nowrap">${esc(g.release || "—")}<br><span class="muted">${esc((g.platforms || []).join(", ") || "—")}</span></td>
        <td>${price(g) || "—"}</td>
        <td>${esc(g.rating || "—")}${g.positive_ratio != null ? `<br><span class="muted">${g.positive_ratio}% · ${num(g.user_reviews)} review</span>` : ""}</td>
        <td class="n">${num(g.reviews)}</td>
        <td class="n up">${g.reviews ? `${Math.round((100 * g.positive) / g.reviews)}%` : "—"}</td>
      </tr>`).join("")}</tbody>`;
  table.querySelectorAll("tr[data-app]").forEach((tr) => tr.addEventListener("click", () => openGame(tr.dataset.app)));
}

async function loadCatalogTags() {
  try {
    const { tags: list } = await api("/api/catalog_tags");
    $("games-tag").innerHTML = `<option value="">Tất cả tag</option>` +
      list.map((t) => `<option value="${esc(t.tag)}">${esc(t.tag)} (${num(t.games)})</option>`).join("");
  } catch (err) { toast(err.message); }
}

/* ---------- game modal ---------- */
async function openGame(appId) {
  try {
    const g = await api(`/api/game?id=${appId}`);
    $("modal-body").innerHTML = `
      <div class="modal-hero">${image("header", g)}</div>
      <div class="modal-content">
        <div><h2>${esc(g.title)}</h2>${tags(g.tags, 8)}<p>${esc(g.description || "Không có mô tả.")}</p></div>
        <div class="facts">
          <div><span>Phát hành</span>${esc(g.release || "—")}</div>
          <div><span>Giá</span>${price(g) || "—"}</div>
          <div><span>Đánh giá trên store</span>${esc(g.rating || "—")}${g.positive_ratio != null ? ` (${g.positive_ratio}% tích cực)` : ""}</div>
          <div><span>Nền tảng</span>${esc((g.platforms || []).join(", ") || "—")}</div>
          <div><span>app_id</span>${g.app_id}</div>
          ${g.reviews != null ? `
          <div><span>Review trong dataset</span>${num(g.reviews)} (${num(g.positive)} 👍)</div>` : ""}
        </div>
      </div>`;
    $("modal").classList.remove("hidden");
  } catch (err) {
    toast(err.message);
  }
}

function closeModal() { $("modal").classList.add("hidden"); }

/* ---------- boot ---------- */
async function boot() {
  try {
    state.info = await api("/api/info");
  } catch (err) {
    toast(`Không kết nối được server: ${err.message}`);
    return;
  }
  const info = state.info;
  document.querySelectorAll(".js-cutoff").forEach((el) => { el.textContent = info.cutoff; });
  $("model-select").innerHTML = info.models.map((m) =>
    `<option value="${esc(m.name)}" ${m.name === info.default_model ? "selected" : ""}>${esc(m.name)}</option>`).join("");
  $("k-select").value = String(info.top_k);
  if (![...$("k-select").options].some((o) => o.value === String(info.top_k))) $("k-select").value = "20";
  $("user-form").addEventListener("submit", (e) => { e.preventDefault(); openUser($("user-input").value); });
  $("random-btn").addEventListener("click", async () => {
    try {
      const { users } = await api("/api/sample?n=1");
      if (users.length) openUser(users[0].user_id);
    } catch (err) { toast(err.message); }
  });
  $("model-select").addEventListener("change", loadRecs);
  $("k-select").addEventListener("change", loadRecs);
  $("modal-close").addEventListener("click", closeModal);
  $("modal").addEventListener("click", (e) => { if (e.target === $("modal")) closeModal(); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeModal(); });
  let typing;
  $("game-input").addEventListener("input", () => { clearTimeout(typing); typing = setTimeout(searchGames, 200); });
  $("game-input").addEventListener("keydown", (e) => { if (e.key === "Escape") $("game-results").classList.add("hidden"); });
  document.addEventListener("click", (e) => {
    if (!e.target.closest(".game-search")) $("game-results").classList.add("hidden");
  });
  $("onboard-reset").addEventListener("click", () => { state.picks = { games: [], tags: [] }; loadOnboard(); });
  loadTags().then(loadOnboard);
  ["users", "games"].forEach((view) => {
    $(`${view}-form`).addEventListener("submit", (e) => { e.preventDefault(); loadList(view, 1); });
    $(`view-${view}`).querySelectorAll("select, input[type=checkbox]").forEach((el) =>
      el.addEventListener("change", () => loadList(view, 1)));
  });
  let listTyping;
  $("games-q").addEventListener("input", () => { clearTimeout(listTyping); listTyping = setTimeout(() => loadList("games", 1), 250); });
  loadCatalogTags();
  window.addEventListener("hashchange", route);
  window.addEventListener("popstate", route);
  route();
  const fromUrl = new URLSearchParams(location.search).get("user");
  if (fromUrl) openUser(fromUrl);
  loadSamples();
}

boot();
