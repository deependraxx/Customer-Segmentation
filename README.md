# Customer Segmentation Dashboard

Interactive **K-Means++** customer segmentation dashboard and reproducible **Python / scikit-learn** analysis pipeline built on the Mall Customers dataset (`200` records).

## What Was Fixed

- **Interactive web dashboard** (`index.html`, `styles.css`, `app.js`) — No server or build step required. Runs deterministic K-Means++ right in the browser with light/dark mode, live CSV upload/export, interactive SVG scatter plot & centroids, Elbow & Silhouette diagnostics, clickable segment persona cards, real-time customer classifier, and a searchable/sortable explorer table.
- **Fixed broken filenames** — Renamed `Mall_Customers .csv` → `Mall_Customers.csv` and `CustomerSegmentationn.ipynb` → `Customer_Segmentation.ipynb`.
- **Fixed crashing notebook cells** — Added missing `train_test_split(...)` call, `LogisticRegression` & `accuracy_score` imports, and replaced undefined `logistic_model` references with the fitted `pipeline`.
- **Removed data leakage** — Scaling (`StandardScaler`) and target thresholding now happen strictly after `train_test_split` using the training-set mean.
- **Proper clustering workflow** — Added unsupervised **K-Means** clustering with Elbow (Inertia) and Silhouette Score evaluation (`k = 2..8`) alongside the leak-free Logistic Regression baseline.

## Open the Dashboard

Open `index.html` directly in any browser (an offline fallback copy of `Mall_Customers.csv` is bundled in `data/mall_customers.js`), or serve locally:

```bash
git clone https://github.com/deependraxx/Customer-Segmentation.git
cd Customer-Segmentation
python3 -m http.server 8000
# Visit http://localhost:8000
```

You can also deploy directly to **GitHub Pages** or **Vercel** as a static site.

### Dashboard Features
- **Clusters (`K = 2..8`)** with instant Elbow Curve & Silhouette Score charts (click any `K` dot to switch)
- **Feature space toggle** between `Income + Spending Score (2D)` and `Age + Income + Score (3D)`
- **Axis switching & Gender filtering** synchronized across KPIs, scatter plot, persona cards, and table
- **Live Segment Classifier** — adjust Age, Income, and Spending Score sliders to assign a new customer to the nearest centroid
- **CSV Upload & Export** — analyze your own dataset or download segmented results

## Run the Python Pipeline

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python analysis.py
```

Or open the cleaned notebook:

```bash
jupyter notebook Customer_Segmentation.ipynb
```

## Project Structure

```text
Customer-Segmentation/
├── index.html                  # Interactive dashboard UI
├── styles.css                  # Minimalist light/dark theme tokens & layout
├── app.js                      # Deterministic K-Means++, SVG charts, CSV I/O
├── data/mall_customers.js      # Offline fallback generated from Mall_Customers.csv
├── Mall_Customers.csv          # Source dataset (200 customers)
├── Customer_Segmentation.ipynb # Fixed, leak-free analysis notebook
├── analysis.py                 # Standalone scikit-learn CLI script
├── requirements.txt
└── README.md
```

## License

MIT — see [LICENSE](LICENSE).
