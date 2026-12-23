(() => {
const MAX_PICKS = 5;
const BARS = [.45, .75, .55, 1, .65, .9, .5, .8, .6, .95, .55, .7];

const $ = (id) => document.getElementById(id);
const q = $("q"), suggest = $("suggest"), picksEl = $("picks"), emptyEl = $("picks-empty");
const goBtn = $("go"), resultsEl = $("results");

let picks = [];
let suggestions = [];
let active = -1;
let timer = null;
let searchSeq = 0;

const esc = (s) => String(s).replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

/* ---------- search & suggestions ---------- */
function closeSuggest() {
  suggest.hidden = true;
  q.setAttribute("aria-expanded", "false");
  q.removeAttribute("aria-activedescendant");
  active = -1;
}

function renderSuggest(note) {
  if (note) {
    suggest.innerHTML = `<li class="note">${esc(note)}</li>`;
  } else {
    let html = "", last = "";
    suggestions.forEach((s, i) => {
      if (s._type !== last) {
        html += `<li class="group" role="presentation">${s._type === "artist" ? "Artists" : "Songs"}</li>`;
        last = s._type;
      }
      html += s._type === "artist"
        ? `<li role="option" id="opt-${i}" data-i="${i}" aria-selected="${i === active}">
             <span class="t">${esc(s.name)}</span><span class="a">Show top songs</span></li>`
        : `<li role="option" id="opt-${i}" data-i="${i}" aria-selected="${i === active}">
             <span class="t">${esc(s.name)}</span><span class="a">${esc(s.artists)}</span></li>`;
    });
    suggest.innerHTML = html;
  }
  suggest.hidden = false;
  q.setAttribute("aria-expanded", "true");
}

async function runSearch() {
  const term = q.value.trim();
  if (term.length < 2) { closeSuggest(); return; }
  const seq = ++searchSeq;
  try {
    const res = await fetch(`/api/search?q=${encodeURIComponent(term)}&limit=8`);
    if (!res.ok) throw new Error();
    const data = await res.json();
    if (seq !== searchSeq) return; // a newer search replaced this one
    suggestions = [
      ...data.artists.map((a) => ({ ...a, _type: "artist" })),
      ...data.results.map((r) => ({ ...r, _type: "song" })),
    ];
    active = -1;
    renderSuggest(suggestions.length ? null : `No artists or songs match “${term}”. Try fewer words.`);
  } catch {
    if (seq !== searchSeq) return;
    suggestions = [];
    renderSuggest("Can’t reach the server. Check that app.py is running.");
  }
}

q.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(runSearch, 250); });

q.addEventListener("click", () => {
  if (suggest.hidden && q.value.trim().length >= 2) runSearch();
});

q.addEventListener("keydown", (e) => {
  if (suggest.hidden || !suggestions.length) return;
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault();
    const n = suggestions.length;
    active = e.key === "ArrowDown" ? (active + 1) % n : (active - 1 + n) % n;
    renderSuggest();
    q.setAttribute("aria-activedescendant", `opt-${active}`);
    $(`opt-${active}`).scrollIntoView({ block: "nearest" });
  } else if (e.key === "Enter" && active >= 0) {
    e.preventDefault();
    choose(suggestions[active]);
  } else if (e.key === "Escape") {
    closeSuggest();
  }
});

suggest.addEventListener("mousedown", (e) => {
  const li = e.target.closest("li[data-i]");
  if (li) { e.preventDefault(); choose(suggestions[+li.dataset.i]); }
});

document.addEventListener("click", (e) => { if (!e.target.closest(".search")) closeSuggest(); });

function choose(item) {
  if (item._type === "artist") showArtist(item.name);
  else addPick(item);
}

async function showArtist(name) {
  q.value = name;
  closeSuggest();
  $("results-h").textContent = `Top songs by ${name}`;
  resultsEl.innerHTML = `<p class="status">Loading songs...</p>`;
  try {
    const res = await fetch(`/api/artist/top?name=${encodeURIComponent(name)}&limit=10`);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || "Something went wrong. Try again.");
    $("results-h").textContent = `Top songs by ${data.artist}`;
    renderRows(data.results, "artist");
  } catch (err) {
    const msg = err instanceof TypeError ? "Can’t reach the server. Check that app.py is running." : err.message;
    resultsEl.innerHTML = `<p class="status error">${esc(msg)}</p>`;
  }
}

/* ---------- picks ---------- */
function addPick(track) {
  if (picks.some((p) => p.id === track.id)) {
    q.value = track.name;
    closeSuggest();
    return;
  }
  if (picks.length >= MAX_PICKS) {
    renderSuggest(`You can pick up to ${MAX_PICKS} songs. Remove one to add another.`);
    return;
  }
  picks.push(track);
  q.value = track.name;   // show the chosen song in the search bar
  closeSuggest();
  renderPicks();
  q.focus();
  q.select();             // typing again replaces it, ready for the next search
}

function removePick(id) {
  picks = picks.filter((p) => p.id !== id);
  renderPicks();
}

function renderPicks() {
  picksEl.innerHTML = picks.map((p) => `
    <li>
      <span><span class="t">${esc(p.name)}</span><span class="a">${esc(p.artists)}</span></span>
      <button class="link-btn" data-remove="${esc(p.id)}" aria-label="Remove ${esc(p.name)}">Remove</button>
    </li>`).join("");
  emptyEl.hidden = picks.length > 0;
  goBtn.disabled = picks.length === 0;
}

picksEl.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-remove]");
  if (btn) removePick(btn.dataset.remove);
});

/* ---------- recommendations ---------- */
function meter(sim, min, max, absolute) {
  // Recommendations: lit bars are relative to the best and weakest match in the list (at least 4 of 12).
  // Popularity: lit bars are the plain 0-100 score spread over 12 bars.
  const span = max - min || 1;
  const lit = absolute
    ? Math.round(sim * BARS.length)
    : 4 + Math.round(((sim - min) / span) * (BARS.length - 4));
  const bars = BARS.map((h, i) =>
    `<i class="${i < lit ? "on" : ""}" style="height:${Math.round(h * 100)}%"></i>`).join("");
  return `<span class="meter" aria-hidden="true">${bars}</span>`;
}

function renderRows(list, mode) {
  if (!list.length) {
    resultsEl.innerHTML = `<p class="status">No other songs matched. Try removing “Leave out artists I already picked”.</p>`;
    return;
  }
  const isArtist = mode === "artist";
  const score = (r) => (isArtist ? r.popularity / 100 : r.similarity);
  const sims = list.map(score);
  const min = Math.min(...sims), max = Math.max(...sims);
  const picked = new Set(picks.map((p) => p.id));

  resultsEl.innerHTML = `<ul class="rows">` + list.map((r) => `
    <li class="row">
      <div>
        <h3 class="title">${esc(r.name)}</h3>
        <p class="artist">${esc(r.artists)}</p>
        <p class="genres">${esc(r.genres.slice(0, 3).join(", "))}</p>
        <div class="actions">
          <button class="link-btn" data-play="${esc(r.id)}">▶ Play</button>
          <a href="${esc(r.spotify_url)}" target="_blank" rel="noopener">Open in Spotify</a>
          <button class="link-btn" data-add="${esc(r.id)}" ${picked.has(r.id) ? "disabled" : ""}>
            ${picked.has(r.id) ? "Added" : "Add to my songs"}</button>
        </div>
        <div class="player" data-player="${esc(r.id)}"></div>
      </div>
      <div class="match">
        <span class="lbl">${isArtist ? "Popularity" : "Match"}</span>
        <strong>${isArtist ? r.popularity : Math.round(r.similarity * 100) + "%"}</strong>
        ${isArtist ? meter(r.popularity / 100, 0, 1, 1) : meter(r.similarity, min, max)}
      </div>
    </li>`).join("") + `</ul>`;

  resultsEl.querySelectorAll("[data-play]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.dataset.play;
      const box = resultsEl.querySelector(`[data-player="${CSS.escape(id)}"]`);
      const wasOpen = box.firstChild !== null;
      // only one player at a time: close all of them first
      resultsEl.querySelectorAll("[data-player]").forEach((b) => { b.innerHTML = ""; });
      resultsEl.querySelectorAll("[data-play]").forEach((b) => { b.textContent = "▶ Play"; });
      if (wasOpen) return;                       // clicking again just closes it
      box.innerHTML = `<iframe title="Spotify player" loading="lazy"
        src="https://open.spotify.com/embed/track/${encodeURIComponent(id)}?utm_source=generator"
        width="100%" height="80" style="border:0;border-radius:12px;margin-top:8px"
        allow="autoplay; clipboard-write; encrypted-media; fullscreen; picture-in-picture"></iframe>`;
      btn.textContent = "■ Close";
    });
  });

  resultsEl.querySelectorAll("[data-add]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const track = list.find((r) => r.id === btn.dataset.add);
      if (picks.length >= MAX_PICKS) {
        resultsEl.insertAdjacentHTML("afterbegin",
          `<p class="status error">You can pick up to ${MAX_PICKS} songs. Remove one first.</p>`);
        return;
      }
      picks.push(track);
      renderPicks();
      btn.disabled = true;
      btn.textContent = "Added";
    });
  });
}

let recSeq = 0;
let hasRecommended = false;

async function recommend() {
  const seq = ++recSeq;
  goBtn.disabled = true;
  goBtn.textContent = "Finding songs...";
  $("results-h").textContent = "Recommended for you";
  resultsEl.innerHTML = `<p class="status">Comparing ${picks.length === 1 ? "your song" : "your songs"} against the catalogue...</p>`;
  try {
    const res = await fetch("/api/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        track_ids: picks.map((p) => p.id),
        top_n: +$("topn").value,
        mood: $("mood").value,
        exclude_same_artist: $("skip-artist").checked,
      }),
    });
    const data = await res.json().catch(() => ({}));
    if (seq !== recSeq) return;   // a newer request replaced this one
    if (!res.ok) throw new Error(data.error || "Something went wrong. Try again.");
    hasRecommended = true;
    renderRows(data.results, "similar");
  } catch (err) {
    if (seq !== recSeq) return;
    const msg = err instanceof TypeError
      ? "Can’t reach the server. Check that app.py is running."
      : err.message;
    resultsEl.innerHTML = `<p class="status error">${esc(msg)}</p>`;
  } finally {
    if (seq === recSeq) {
      goBtn.textContent = "Find similar songs";
      goBtn.disabled = picks.length === 0;
    }
  }
}

goBtn.addEventListener("click", recommend);

// Changing mood / count / artist filter refreshes the results once you've seen some
["mood", "topn", "skip-artist"].forEach((id) =>
  $(id).addEventListener("change", () => {
    if (hasRecommended && picks.length) recommend();
  }));
renderPicks();
})();
