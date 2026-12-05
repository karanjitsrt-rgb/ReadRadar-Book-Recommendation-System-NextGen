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

st.set_page_config(page_title="ReadRadar", page_icon="📚", layout="wide")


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


def card(book: dict, note: str) -> str:
    """Cover card. The title block stays visible if the image URL fails."""
    title = html.escape(str(book["Book-Title"]))
    author = html.escape(str(book.get("Book-Author") or "Unknown author"))
    genre = html.escape(str(book.get("Genre") or ""))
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
    return f"""
<div style="position:relative;aspect-ratio:2/3;background:#1F3FB0;color:#fff;display:flex;
     align-items:center;justify-content:center;text-align:center;padding:12px;
     font:400 20px Georgia,serif;border-radius:3px">{title}{image}</div>
<div style="font-weight:600;margin-top:8px">{title}</div>
<div style="font-size:13px;opacity:.7">{author}{' · ' + genre if genre else ''}</div>
<div style="font-size:12px;color:#1F3FB0;margin-top:2px">{html.escape(note)}</div>
"""


def show_grid(engine, database, items):
    mongo = fetch_books(database, [isbn for isbn, _ in items])
    for column, (isbn, similarity) in zip(st.columns(5), items):
        local = engine.meta.loc[isbn].to_dict()
        book = {**local, **{k: v for k, v in mongo.get(isbn, {}).items() if v}}
        if similarity is not None:
            note = f"Similarity {similarity:.0%}"
        else:
            note = f"Popular · {local['mean']:.1f}/10 from {local['count']} ratings"
        with column:
            st.html(card(book, note))


def recommend_page(engine, database):
    st.subheader("Find your next book")
    titles = engine.meta.loc[engine.isbns, ["ISBN", "Book-Title", "Book-Author"]]
    titles = titles.sort_values("Book-Title")
    labels = {isbn: f"{title} — {author}"
              for isbn, title, author in titles.itertuples(index=False)}

    choice = st.selectbox("Pick a book you enjoyed", list(labels), index=None,
                          format_func=labels.get, placeholder="Start typing a title...")
    typed = st.text_input("Or search any other title", placeholder="For books not in the list above")
    query = typed.strip() or choice

    if not query:
        st.markdown("#### Popular right now")
        show_grid(engine, database, [(isbn, None) for isbn in engine.popular(5)])
        return

    result = engine.recommend(query, 5)
    if st.session_state.get("last_query") != query:
        log_search(database, query, result["method"])
        st.session_state["last_query"] = query

    if result["method"] == "knn":
        st.markdown(f"#### Because you liked *{engine.meta.loc[result['isbn'], 'Book-Title']}*")
    else:
        reason = "That title was not found" if result["isbn"] is None else "That book has too few ratings"
        st.info(f"{reason}, so here are popular books instead.")
    show_grid(engine, database, result["items"])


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
    st.html("<style>.block-container{padding-top:2.5rem}</style>")
    st.title("ReadRadar")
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
