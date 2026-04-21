const state = {
  searchRequestId: 0,
  activeSearchResults: [],
  activeMovieUid: null,
  loading: false,
};

const initialStats = window.__INITIAL_STATS__ || {};
const featuredMovies = window.__FEATURED_MOVIES__ || [];

const searchInput = document.getElementById("movie-search");
const recommendBtn = document.getElementById("recommend-btn");
const randomBtn = document.getElementById("random-btn");
const suggestionPanel = document.getElementById("suggestion-panel");
const suggestionList = document.getElementById("suggestion-list");
const recommendationGrid = document.getElementById("recommendations-grid");
const seedCard = document.getElementById("seed-card");
const featuredList = document.getElementById("featured-list");

const statTotal = document.getElementById("stat-total");
const statYears = document.getElementById("stat-years");
const statRating = document.getElementById("stat-rating");

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function splitValues(value) {
  return String(value ?? "")
    .split(/[|,;]/)
    .map((part) => part.trim())
    .filter(Boolean);
}

function truncate(value, length = 200) {
  const text = String(value ?? "").trim();
  if (!text || text.length <= length) return text;
  return `${text.slice(0, length - 1).trim()}...`;
}

function formatYear(year) {
  return year ? String(year) : "Classic";
}

function movieBadges(movie, maxGenres = 3) {
  const genres = splitValues(movie.genres).slice(0, maxGenres);
  return genres.map((genre, i) => {
    const cls = i === 0 ? "badge badge--accent" : "badge";
    return `<span class="${cls}">${escapeHtml(genre)}</span>`;
  }).join("");
}

function movieCard(movie) {
  const similarity = movie.similarity !== undefined 
    ? `${Math.round(Number(movie.similarity) * 100)}% Match` 
    : "Similar";
  const overview = truncate(movie.overview || "No plot details are available for this title.", 180);

  return `
    <article class="movie-card" onclick="recommendByUid('${escapeHtml(movie.movie_uid)}', '${escapeHtml(movie.title)}')">
      <div class="badge-row">
        ${movieBadges(movie)}
      </div>
      <h4 class="movie-card__title">${escapeHtml(movie.title)}</h4>
      <p class="movie-card__overview">${escapeHtml(overview)}</p>
      <div class="movie-card__footer">
        <span class="movie-card__year">${escapeHtml(formatYear(movie.year))}</span>
        <span class="movie-card__score">${escapeHtml(similarity)}</span>
      </div>
    </article>
  `;
}

function seedMarkup(movie) {
  const rating = movie.rating ? `${movie.rating}/10` : "N/A";
  const votes = movie.votes ? `${Number(movie.votes).toLocaleString()} votes` : "";
  const meta = [formatYear(movie.year), rating, votes].filter(Boolean).join(" &nbsp;•&nbsp; ");

  return `
    <div class="seed-section">
      <div class="badge-row">
        ${movieBadges(movie, 5)}
      </div>
      <h2 class="seed-title">${escapeHtml(movie.title)}</h2>
      <div class="seed-meta">${meta}</div>
      <p class="seed-overview">${escapeHtml(movie.overview || "No overview available.")}</p>
      
      <div class="seed-details">
        <div class="detail-item">
          <label>Director</label>
          <span>${escapeHtml(movie.director || "Unknown")}</span>
        </div>
        <div class="detail-item">
          <label>Cast</label>
          <span>${escapeHtml(truncate(movie.cast || "Unknown", 100))}</span>
        </div>
        <div class="detail-item">
          <label>Runtime</label>
          <span>${movie.runtime ? movie.runtime + " min" : "N/A"}</span>
        </div>
      </div>
    </div>
  `;
}

function suggestionMarkup(movie) {
  return `
    <button class="suggestion-item" type="button" onclick="recommendByUid('${escapeHtml(movie.movie_uid)}', '${escapeHtml(movie.title)}')">
      <span class="suggestion-title">${escapeHtml(movie.title)}</span>
      <span class="suggestion-meta">${escapeHtml(formatYear(movie.year))} — ${escapeHtml(truncate(movie.genres, 40))}</span>
    </button>
  `;
}

function renderStats(stats) {
  if (statTotal) statTotal.textContent = stats.total_movies ?? initialStats.total_movies ?? "0";
  if (statYears) statYears.textContent = `${stats.year_min ?? initialStats.year_min ?? "?"}—${stats.year_max ?? initialStats.year_max ?? "?"}`;
  if (statRating) statRating.textContent = stats.avg_rating ?? initialStats.avg_rating ?? "N/A";
}

function renderSeed(movie) {
  state.activeMovieUid = movie.movie_uid;
  seedCard.innerHTML = seedMarkup(movie);
}

function renderRecommendations(recommendations) {
  if (!recommendations.length) {
    recommendationGrid.innerHTML = '<p class="empty-text">Select a movie to see recommendations.</p>';
    return;
  }
  recommendationGrid.innerHTML = recommendations.map(movieCard).join("");
}

function renderSuggestions(results) {
  state.activeSearchResults = results || [];
  if (!results.length) {
    suggestionPanel.hidden = true;
    return;
  }
  suggestionList.innerHTML = results.map(suggestionMarkup).join("");
  suggestionPanel.hidden = false;
}

async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Request failed.");
  return data;
}

async function searchMovies(query) {
  const requestId = ++state.searchRequestId;
  if (!query || query.trim().length < 2) {
    renderSuggestions([]);
    return;
  }
  try {
    const data = await requestJson(`/api/search?q=${encodeURIComponent(query)}&limit=10`);
    if (requestId === state.searchRequestId) renderSuggestions(data.results);
  } catch (e) {
    console.error(e);
  }
}

async function recommendByUid(uid, title) {
  state.loading = true;
  suggestionPanel.hidden = true;
  try {
    const data = await requestJson("/api/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ movie_uid: uid, limit: 8 }),
    });
    renderSeed(data.seed);
    renderRecommendations(data.recommendations);
    searchInput.value = data.seed.title;
    window.scrollTo({ top: seedCard.offsetTop - 100, behavior: "smooth" });
  } catch (e) {
    alert(e.message);
  } finally {
    state.loading = false;
  }
}

async function recommendByTitle(title) {
  state.loading = true;
  try {
    const data = await requestJson("/api/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, limit: 8 }),
    });
    renderSeed(data.seed);
    renderRecommendations(data.recommendations);
    searchInput.value = data.seed.title;
  } catch (e) {
    alert(e.message);
  } finally {
    state.loading = false;
  }
}

async function loadRandom() {
  try {
    const data = await requestJson("/api/random");
    renderSeed(data.seed);
    renderRecommendations(data.recommendations);
    searchInput.value = data.seed.title;
  } catch (e) {
    console.error(e);
  }
}

function bindEvents() {
  let timer;
  searchInput.addEventListener("input", () => {
    clearTimeout(timer);
    timer = setTimeout(() => searchMovies(searchInput.value), 250);
  });

  searchInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      const top = state.activeSearchResults[0];
      if (top) recommendByUid(top.movie_uid, top.title);
      else if (searchInput.value.trim()) recommendByTitle(searchInput.value.trim());
    }
  });

  recommendBtn.addEventListener("click", () => {
    if (searchInput.value.trim()) recommendByTitle(searchInput.value.trim());
  });

  randomBtn.addEventListener("click", loadRandom);

  featuredList.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-movie-uid]");
    if (btn) recommendByUid(btn.dataset.movieUid, btn.dataset.title);
  });

  document.addEventListener("click", (e) => {
    if (!e.target.closest(".search-shell")) suggestionPanel.hidden = true;
  });
}

function boot() {
  renderStats(initialStats);
  bindEvents();
  loadRandom();
}

// Global exposure for inline onclicks
window.recommendByUid = recommendByUid;

document.addEventListener("DOMContentLoaded", boot);
