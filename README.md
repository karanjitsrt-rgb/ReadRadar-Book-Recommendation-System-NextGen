# ReadRadar

Book recommendation system using item-based collaborative filtering (cosine KNN on a
sparse matrix), with a Streamlit interface. CAP205 project, group D1P2515,
Lovely Professional University.

**Team:** Karanjit Singh (12522268), Garav Khurana (12514161),
Roop Raj Kumar Shrivastava (12515864), Abhiyash Thakur (12508573),
Swant Ranjan (12529031). **Supervisor:** Komal Ma'am.

The app recommends from the **Book-Crossing** dataset (Ziegler et al., 2005), reduced
to the active readers and popular books. The Book shelf section shows the 12 most rated books.
The synthetic files in `data/raw` (`config.sample.yaml`) are used only by the tests.

## Run locally (Python 3.11)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
pip install -r requirements-dev.txt
python train.py                  # builds artifacts/ and prints metrics
streamlit run app.py             # http://localhost:8501
pytest                           # tests
```

## Deploy on Streamlit Community Cloud

1. Create an empty repository on GitHub and push this folder:

```bash
   git init
   git add .
   git commit -m "ReadRadar"
   git branch -M main
   git remote add origin https://github.com/<your-username>/readradar.git
   git push -u origin main
   ```

2. Sign in at https://share.streamlit.io with GitHub and create a new app.
3. Choose your repository, branch `main`, main file `app.py`.
4. Under **Advanced settings** pick **Python 3.11**. Then deploy.

The model is trained automatically on the first start.

## Project structure

|Path|Purpose|
|-|-|
|`app.py`|Streamlit app: Recommend, Book shelf, About the model|
|`frontend/index.html`|Animated book shelf (HTML/CSS/JS)|
|`readradar/`|Ingestion, validation, transformation, training, evaluation, serving|
|`readradar/database.py`|Optional MongoDB layer|
|`config.yaml`|Paths, thresholds, model settings|
|`train.py`|Runs the pipeline; saves `model.pkl`, `book\_pivot.pkl`|
|`scripts/`|Data preparation and MongoDB loader|
|`tests/`|Pipeline and recommendation tests|

## Evaluation method

For up to 80 readers, half of the books they rated 7+ are hidden before training. The
model is queried with one other liked book. Precision@5 is the share of the five results
that are in the hidden set; Hit Rate@5 is the share of queries with at least one.
A popularity-only baseline is reported next to it.

## Data preparation

`data/bookcrossing/` was produced from the full CSVs (taken from the `data/` folder of
github.com/YashChavanWeb/Book\_recommendation\_system-Machine\_Learning) with:

```bash
python scripts/prepare\_book\_crossing.py path/to/full/csvs
```

Editions with the same title and author are merged; readers need more than 200 recorded
interactions; books need at least 50 explicit ratings in the full dataset; only 1-10
ratings are used for training. The dataset is for academic use: cite Ziegler et al.

Covers come from the dataset's image links, with Open Library as a backup and a titled
card if neither loads.

## MongoDB (optional)

The app works without it. To enable it, set `MONGO\_URI` (environment variable, or in
Streamlit Cloud's **Secrets** as `MONGO\_URI = "mongodb+srv://..."`), then load the data:

```bash
MONGO\_URI="..." python scripts/load\_mongo.py
```

MongoDB supplies book metadata and stores search logs. Never commit the URI.

## Docker

```bash
docker build -t readradar .
docker run -p 8501:8501 readradar
# or, with MongoDB:
docker compose up --build
docker compose exec app python scripts/load\_mongo.py
```

## Not included Yet

Login, user profiles, saved books and personal rating history (the dashboard screens
in the design section of the report) are not implemented.

## Notes

Cover images and fonts load from external servers; if a cover fails,
a titled card is shown. Only load `.pkl` files that you built yourself.

