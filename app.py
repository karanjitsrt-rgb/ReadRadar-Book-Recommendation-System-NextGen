"""ReadRadar Streamlit app:  streamlit run app.py"""
import html
import json
import os
from urllib.parse import quote

import pandas as pd
import streamlit as st

from readradar.config import load_config, resolve
from readradar.database import connect, fetch_books, log_search
from readradar.pipeline import load_recommender, run_pipeline

st.set_page_config(
    page_title="ReadRadar",
    page_icon=str(resolve("assets/icon.png")),
    layout="wide",
)


@st.cache_resource(show_spinner="Preparing the recommendation model...")
def get_engine():
    cfg = load_config()
    try:
        return load_recommender(cfg)
    except Exception:  # first run, or artifacts built with other library versions
        run_pipeline(cfg)
        return load_recommender(cfg)


@st.cache_resource
def get_database():
    uri = os.environ.get("MONGO_URI")
    if not uri:
        try:
            uri = st.secrets.get("MONGO_URI")
        except FileNotFoundError:
            uri = None
    return connect(uri)


@st.cache_data
def load_genres() -> dict[str, list[str]]:
    """Genre labels per ISBN. The Book-Crossing data has none, so they were assigned by an AI assistant."""
    path = resolve("data/bookcrossing/genres.csv")
    if not path.exists():
        return {}
    table = pd.read_csv(path, dtype=str)
    return {isbn: names.split(";") for isbn, names in table.itertuples(index=False)}


def genre_books(engine, genres: dict, genre: str) -> list[str]:
    """Books of one genre, most popular first, one edition per title."""
    found, seen = [], set()
    for isbn in engine.popular_isbns:
        if genre not in genres.get(isbn, []):
            continue
        row = engine.meta.loc[isbn]
        key = (str(row["Book-Title"]).split(" (")[0].split(":")[0].strip().casefold(),
               str(row["Book-Author"]).casefold())
        if key not in seen:
            seen.add(key)
            found.append(isbn)
    return found


def cover_html(book: dict, size: int = 20) -> str:
    """Book cover. The title stays visible if no image can be loaded."""
    title = html.escape(str(book["Book-Title"]))
    url = str(book.get("Image-URL-L") or "")
    sources = []
    if url.startswith(("http://", "https://")):
        sources.append(url.replace("http://", "https://", 1))
    isbn = str(book.get("ISBN") or "")
    if isbn and not isbn.startswith("RR-"):
        sources.append(f"https://covers.openlibrary.org/b/isbn/{quote(isbn)}-L.jpg?default=false")
    image = ""
    if sources:
        layers = ",".join(
            "url('" + html.escape(s.replace('"', "%22").replace("'", "%27")) + "')" for s in sources)
        image = (f'<div style="position:absolute;inset:0;background-image:{layers};'
                 'background-size:cover;background-position:center"></div>')
    return (f'<div style="position:relative;aspect-ratio:2/3;background:#1F3FB0;color:#fff;'
            'display:flex;align-items:center;justify-content:center;text-align:center;'
            f'padding:12px;font:400 {size}px Georgia,serif;border-radius:3px">{title}{image}</div>')


def stars(mean: float) -> str:
    """Five-star display of a rating that is out of 10."""
    filled = int(mean / 2 + 0.5)
    return "★" * filled + "☆" * (5 - filled)


def rating_line(book: dict) -> str:
    if not book["count"]:
        return "No ratings yet"
    return f"{stars(book['mean'])} {book['mean'] / 2:.2f} · {book['count']} ratings"


def card(book: dict, note: str) -> str:
    title = html.escape(str(book["Book-Title"]))
    author = html.escape(str(book.get("Book-Author") or "Unknown author"))
    return f"""
{cover_html(book)}
<div style="font-weight:600;margin-top:8px;line-height:1.3;height:2.6em;overflow:hidden">{title}</div>
<div style="font-size:13px;opacity:.7;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">{author}</div>
<div style="font-size:13px;color:#8a5a00">{html.escape(rating_line(book))}</div>
<div style="font-size:12px;color:#1F3FB0;height:1.5em">{html.escape(note)}</div>
"""


def book_details(engine, database, isbn: str) -> dict:
    local = engine.meta.loc[isbn].to_dict()
    extra = fetch_books(database, [isbn]).get(isbn, {})
    return {**local, **{k: v for k, v in extra.items() if v}}


def open_book(isbn: str | None) -> None:
    st.session_state["book"] = isbn
    st.session_state["pick"] = isbn


def pick_genre() -> None:
    open_book(None)
    st.session_state["genre_keep"] = st.session_state["genre"]
    st.session_state["shown"] = 10


def show_more() -> None:
    st.session_state["shown"] = st.session_state.get("shown", 10) + 10


def toggle_saved(isbn: str) -> None:
    saved = st.session_state.setdefault("saved", [])
    saved.remove(isbn) if isbn in saved else saved.append(isbn)


def show_grid(engine, database, items, section: str):
    for column, (isbn, similarity) in zip(st.columns(5), items):
        if similarity is not None:
            note = f"{similarity:.0%} match"
        else:
            note = "" if section.startswith(("genre", "author")) else "Popular pick"
        with column:
            st.html(card(book_details(engine, database, isbn), note))
            st.button("View book", key=f"{section}_{isbn}", on_click=open_book, args=(isbn,),
                      width="stretch")


def book_page(engine, database, isbn: str):
    genre_line = " · ".join(load_genres().get(isbn, []))
    book = book_details(engine, database, isbn)
    left, right = st.columns([1, 3], gap="large")
    with left:
        st.html(cover_html(book, 24))
        saved = isbn in st.session_state.get("saved", [])
        st.button("✓ On your list" if saved else "Want to read", key="save",
                  type="secondary" if saved else "primary", on_click=toggle_saved,
                  args=(isbn,), width="stretch")
    with right:
        year = pd.to_numeric(book.get("Year-Of-Publication"), errors="coerce")
        facts = [str(book.get("Publisher") or ""), str(int(year)) if year and year > 0 else "",
                 f"ISBN {isbn}"]
        st.html(f"""
<div style="font:400 34px/1.2 Georgia,serif">{html.escape(str(book["Book-Title"]))}</div>
<div style="font-size:18px;margin:6px 0 14px">by {html.escape(str(book.get("Book-Author") or "Unknown author"))}</div>
<div style="font-size:20px;color:#8a5a00">{html.escape(rating_line(book))}</div>
<div style="font-size:15px;color:#1F3FB0;margin-top:14px">{html.escape(genre_line)}</div>
<div style="font-size:14px;opacity:.7;margin-top:8px">{html.escape(" · ".join(f for f in facts if f))}</div>
""")


def recommend_page(engine, database):
    options = list(engine.isbns)
    options += [i for i in engine.popular(10) if i not in engine.row]
    listed = set(options)  # books added to the catalog later have a genre but no ratings
    options += [i for i in load_genres() if i in engine.meta.index and i not in listed]
    titles = engine.meta.loc[options, ["Book-Title", "Book-Author"]].sort_values("Book-Title")
    labels = {isbn: f"{title} — {author}"
              for isbn, title, author in titles.itertuples()}

    if "pick" not in st.session_state:  # keeps the open book when switching sections
        st.session_state["pick"] = st.session_state.get("book")
    choice = st.selectbox("Search books", list(labels), index=None, key="pick",
                          format_func=lambda value: labels.get(value, value),
                          placeholder="Type a title or author...", accept_new_options=True)
    st.session_state["book"] = choice

    genres = load_genres()
    genre = None
    if genres:
        if "genre" not in st.session_state:
            st.session_state["genre"] = st.session_state.get("genre_keep")
        genre = st.pills("Or browse by genre", sorted({g for names in genres.values() for g in names}),
                         key="genre", on_change=pick_genre)

    if not choice and genre:
        books = genre_books(engine, genres, genre)
        shown = st.session_state.get("shown", 10)
        st.markdown(f"#### {genre}")
        st.caption(f"{len(books)} books, most popular first.")
        for start in range(0, min(shown, len(books)), 5):
            items = [(isbn, None) for isbn in books[start:min(start + 5, shown)]]
            show_grid(engine, database, items, f"genre{start}")
        if shown < len(books):
            st.button("Show more", on_click=show_more)
    elif not choice:
        st.markdown("#### Popular right now")
        show_grid(engine, database, [(isbn, None) for isbn in engine.popular(5)], "popular")
    else:
        result = engine.recommend(choice, 5)
        if st.session_state.get("last_query") != choice:
            log_search(database, choice, result["method"])
            st.session_state["last_query"] = choice

        if result["isbn"] is None:
            st.info("That title was not found, so here are popular books instead.")
        else:
            if genre:
                st.button(f"← Back to {genre}", on_click=open_book, args=(None,))
            book_page(engine, database, result["isbn"])
            st.divider()
        isbn = result["isbn"]
        same_author = []
        if isbn is not None and result["method"] != "knn":
            author = engine.meta.loc[isbn, "Book-Author"]
            matches = engine.books[(engine.books["Book-Author"] == author) & (engine.books["ISBN"] != isbn)]
            same_author = matches.sort_values("Book-Title")["ISBN"].head(5).tolist()

        if result["method"] == "knn":
            st.markdown("#### Readers also enjoyed")
            show_grid(engine, database, result["items"], "similar")
        elif same_author:
            st.info("This book does not have enough ratings for the model to compare it.")
            st.markdown(f"#### More by {engine.meta.loc[isbn, 'Book-Author']}")
            show_grid(engine, database, [(i, None) for i in same_author], "author")
        else:
            if isbn is not None:
                st.info("This book has too few ratings, so here are popular books instead.")
            st.markdown("#### Popular right now")
            show_grid(engine, database, result["items"], "similar")

    saved = st.session_state.get("saved", [])
    if saved:
        st.divider()
        st.markdown(f"#### Want to read ({len(saved)})")
        st.caption("Kept for this visit only.")
        for isbn in saved:
            st.button(labels.get(isbn, isbn), key=f"saved_{isbn}", on_click=open_book, args=(isbn,))


def cover_urls(book) -> list[str]:
    urls = []
    url = str(book["Image-URL-L"] or "")
    if url.startswith(("http://", "https://")):
        urls.append(url.replace("http://", "https://", 1))
    urls.append(f"https://covers.openlibrary.org/b/isbn/{quote(str(book['ISBN']))}-L.jpg?default=false")
    return urls


@st.cache_data
def shelf_html(_engine) -> str:
    """The 12 most rated books, with their recommendations, injected into the shelf."""
    table = _engine.books[_engine.books["ISBN"].isin(_engine.row)]
    shelf = []
    for _, book in table.nlargest(12, "count").iterrows():
        result = _engine.recommend(book["ISBN"], 5)
        year = pd.to_numeric(book["Year-Of-Publication"], errors="coerce")
        shelf.append({
            "id": book["ISBN"],
            "title": book["Book-Title"],
            "author": str(book["Book-Author"] or "Unknown author"),
            "publisher": str(book["Publisher"] or "Unknown publisher"),
            "year": int(year) if year and year > 0 else 2000,
            "rating": round(float(book["mean"]) / 2, 1),
            "reviews": int(book["count"]),
            "cover": cover_urls(book),
            "method": result["method"],
            "recs": [_engine.meta.loc[isbn, "Book-Title"] for isbn, _ in result["items"]],
        })
    shelf.sort(key=lambda item: item["year"])
    page = resolve("frontend/index.html").read_text(encoding="utf-8")
    data = json.dumps(shelf).replace("<", "\\u003c")
    return page.replace("/*READRADAR_DATA*/null", data, 1)


def shelf_page(engine):
    st.caption("The 12 most rated books. Click the centre book to see what the model recommends. "
               "Scroll, drag or use the arrows to browse.")
    st.iframe(shelf_html(engine), height=640)


def about_page(metrics):
    st.subheader("Model performance")
    scores = metrics["evaluation"]
    if scores.get("queries"):
        a, b, c, d = st.columns(4)
        a.metric("Precision@5", f"{scores['precision_at_5']:.1%}")
        b.metric("Hit Rate@5", f"{scores['hit_rate_at_5']:.1%}")
        c.metric("Catalog coverage", f"{scores['catalog_coverage']:.1%}")
        d.metric("P95 latency", f"{scores['latency_p95_ms']:.2f} ms")
        st.caption(
            f"{scores['queries']} held-out queries. A popularity-only baseline scores "
            f"{scores['popularity_precision_at_5']:.1%} precision and "
            f"{scores['popularity_hit_rate_at_5']:.1%} hit rate.")
    else:
        st.info("Not enough liked ratings to evaluate this dataset.")

    source = resolve("data/bookcrossing/source.json")
    if source.exists():
        raw = json.loads(source.read_text(encoding="utf-8"))
        st.subheader("Dataset: Book-Crossing")
        st.write(f"Full dataset: {raw['source_interactions']:,} interactions "
                 f"({raw['source_explicit_ratings']:,} explicit ratings), "
                 f"{raw['source_users']:,} users, {raw['source_books']:,} books. "
                 "Kept: readers with more than 200 interactions and books with at least "
                 "50 explicit ratings.")

    st.subheader("Data after filtering")
    kept = metrics["filtered"]
    a, b, c, d = st.columns(4)
    a.metric("Books", kept["books"])
    b.metric("Users", kept["users"])
    c.metric("Ratings", kept["ratings"])
    d.metric("Sparsity", f"{metrics['sparsity_after']:.1%}")
    memory = metrics["memory"]
    st.write(f"Matrix memory: {memory['dense_kb']:.1f} KB dense, {memory['csr_kb']:.1f} KB as CSR "
             f"({memory['compression']:.2f}x smaller).")
    st.write("Method: item-based collaborative filtering with cosine nearest neighbours (k = 6). "
             "Books with too few ratings fall back to a popularity ranking.")
def main():
    engine, metrics = get_engine()
    st.html("""<style>
.block-container{padding-top:4rem}
footer,#MainMenu,[data-testid="stToolbar"]{display:none!important}
[data-testid="stLayoutWrapper"]:has(> .st-key-brand){position:sticky;top:2.9rem;z-index:100;
 background:#F4F2ED}
.st-key-brand{padding:.25rem 0}
.st-key-brand [data-testid="stImage"] img{height:110px;object-fit:contain}
</style>""")
    with st.container(key="brand", horizontal=True, vertical_alignment="center"):
        st.image(str(resolve("assets/logo.png")), width=440)
    st.caption("Book recommendations from reader ratings in the Book-Crossing dataset.")
    page = st.segmented_control("Section", ["Book shelf", "Recommend", "About the model"],
                                default="Book shelf", label_visibility="collapsed")
    if page == "Recommend":
        recommend_page(engine, get_database())
    elif page == "About the model":
        about_page(metrics)
    else:
        shelf_page(engine)


main()
