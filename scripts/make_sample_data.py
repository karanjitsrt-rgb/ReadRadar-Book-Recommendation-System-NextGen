"""Generate the SYNTHETIC sample dataset (invented books, users and ratings).

It only exists so the project runs out of the box. Replace the CSVs in data/raw
with a real dataset (e.g. Book-Crossing) before drawing any conclusions.
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "raw"

# (title, genre, year, synopsis). The first 12 are the books on the HTML shelf.
BOOKS = [
    ("The Silent Valley", "Drama", 1958, "A schoolteacher returns to the mountain village that exiled her father."),
    ("The Blue Hour", "Romance", 1962, "A widow and a stranger trade small lies in a harbour town."),
    ("River of Salt", "Drama", 1964, "Two brothers drag a salt barge downriver to a city that no longer wants it."),
    ("The Last Summer", "Drama", 1966, "Three friends face the summer before a dam floods their village."),
    ("The Green Road", "Mystery", 1969, "A surveyor keeps finding footprints one day ahead of him."),
    ("Noon in Ashes", "Western", 1971, "A rider crosses a white desert to settle an old debt."),
    ("The Observer", "Thriller", 1973, "A night watchman suspects the building is watching him back."),
    ("The Fallen Birds", "Drama", 1975, "The birds stop singing over a frontier town."),
    ("Light in the Storm", "Drama", 1978, "A lighthouse keeper shelters a sailor who will not give his name."),
    ("The Long Tide", "Drama", 1981, "A fisherman's wife counts the tides while his boat fails to return."),
    ("A Quiet War", "Comedy", 1985, "Two neighbours fight over a garden wall for thirty years."),
    ("Red Door", "Thriller", 1989, "A projectionist follows an unknown reel on a cinema's final night."),
    ("Letters from the Orchard", "Romance", 1959, "Unsent letters surface in an old apple orchard."),
    ("The Glass Station", "Mystery", 1963, "A passenger vanishes between two trains."),
    ("Dust Over Calder", "Western", 1967, "A sheriff guards a town that has already emptied."),
    ("Paper Lanterns", "Romance", 1970, "Two lantern makers compete for the same festival."),
    ("The Ninth Witness", "Mystery", 1972, "Eight witnesses agree and the ninth does not."),
    ("Cold Harbour File", "Thriller", 1974, "A clerk finds her own name in a sealed file."),
    ("The Mayor's Goat", "Comedy", 1976, "A goat becomes the centre of a town election."),
    ("Iron Mesa", "Western", 1977, "A water claim turns two families into rivals."),
    ("Winter Ferry", "Drama", 1979, "The last ferry of the year carries five strangers."),
    ("The Borrowed Name", "Mystery", 1980, "A man lives for years under a dead poet's name."),
    ("Spare Umbrella", "Comedy", 1982, "A lost umbrella travels through an entire city."),
    ("Signal at Midnight", "Thriller", 1984, "A radio operator hears a call from a closed outpost."),
    ("Salt and Jasmine", "Romance", 1986, "A perfumer returns to the coast she left."),
    ("The Rare Almanac", "Mystery", 1988, "A little-read almanac predicts one event too many."),
]


def main(seed: int = 42, n_users: int = 420, n_ratings: int = 2268) -> None:
    rng = np.random.default_rng(seed)
    OUT.mkdir(parents=True, exist_ok=True)

    books = pd.DataFrame(BOOKS, columns=["Book-Title", "Genre", "Year-Of-Publication", "Synopsis"])
    books.insert(0, "ISBN", [f"RR-{i:04d}" for i in range(1, len(books) + 1)])
    books["Book-Author"] = ["Leon Vasari"] * 12 + [f"Sample Author {i}" for i in range(1, len(books) - 11)]
    books["Publisher"] = "ReadRadar Sample Press"
    books["Image-URL-L"] = ""

    users = pd.DataFrame({
        "User-ID": np.arange(1, n_users + 1),
        "Age": rng.integers(18, 65, n_users),
        "Location": rng.choice(["Punjab", "Delhi", "Mumbai", "Pune", "Jaipur"], n_users),
    })

    genres = sorted(books["Genre"].unique())
    # Each reader has two favourite genres, which gives the model a pattern to find.
    favourites = {u: set(rng.choice(genres, 2, replace=False)) for u in users["User-ID"]}
    activity = rng.lognormal(0, 0.9, n_users)
    popularity = rng.uniform(0.5, 1.5, len(books))
    popularity[-2:] = 0.08  # two rarely read books, to exercise the fallback

    # Draw distinct (user, book) pairs, weighted by activity, popularity and taste.
    weights = np.outer(activity, popularity)
    for ui, user in enumerate(users["User-ID"]):
        weights[ui] *= np.where(books["Genre"].isin(favourites[user]), 3.0, 1.0)
    flat = (weights / weights.sum()).ravel()
    picks = rng.choice(flat.size, size=n_ratings, replace=False, p=flat)

    rows = []
    for pick in picks:
        ui, bi = divmod(int(pick), len(books))
        user = int(users["User-ID"].iat[ui])
        liked = books["Genre"].iat[bi] in favourites[user]
        score = int(np.clip(round(rng.normal(8.4 if liked else 5.2, 1.2)), 1, 10))
        rows.append((user, books["ISBN"].iat[bi], score))

    columns = ["ISBN", "Book-Title", "Book-Author", "Year-Of-Publication", "Publisher",
               "Image-URL-L", "Genre", "Synopsis"]
    books[columns].to_csv(OUT / "books.csv", index=False)
    users.to_csv(OUT / "users.csv", index=False)
    pd.DataFrame(rows, columns=["User-ID", "ISBN", "Book-Rating"]).sort_values(
        ["User-ID", "ISBN"]).to_csv(OUT / "ratings.csv", index=False)
    print(f"Wrote {len(books)} books, {n_users} users, {len(rows)} ratings to {OUT}")


if __name__ == "__main__":
    main()
