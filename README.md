# 🌧️ Droplet

A Streamlit weather forecast application powered by [Open-Meteo](https://open-meteo.com/) (free, no API key required).

## Features

- **Interactive map** — click anywhere to select a location, or enter coordinates manually
- **ECMWF IFS 0.25° forecasts** — deterministic 7-day atmospheric forecast
- **Ensemble spread** — overlay ~51 ECMWF ensemble members as raw traces or p10/p50/p90 percentile bands
- **Marine forecast** — wave height, period, direction, sea surface temperature and ocean current for coastal/ocean locations
- **Exceedance probability plots** — user-defined thresholds applied across ensemble members
- **Configurable panels** — show/hide and reorder any forecast panel via the sidebar
- **Light / Dark theme**
- **HTML export** — self-contained interactive report (uses Plotly CDN)
- **PDF export** — static report with charts rendered via matplotlib + ReportLab

## Installation

```bash
git clone https://github.com/<your-username>/droplet.git
cd droplet
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running

```bash
streamlit run app.py
```

## Project Structure

```
droplet/
├── app.py            # Main Streamlit application
├── om_extract.py     # Open-Meteo API data extraction
├── export_utils.py   # HTML and PDF export utilities
├── requirements.txt  # Python dependencies
├── LICENSE
└── README.md
```

## Dependencies

| Package | Purpose |
|---|---|
| streamlit | Web application framework |
| plotly | Interactive charts |
| pandas | Data manipulation |
| folium + streamlit-folium | Interactive map |
| requests | HTTP API calls |
| numpy | Ensemble statistics |
| matplotlib | Chart rendering for PDF export |
| reportlab | PDF document generation |

## Data Sources

All forecast data is retrieved from the [Open-Meteo API](https://open-meteo.com/):

- **Atmospheric**: `https://api.open-meteo.com/v1/forecast` (ECMWF IFS 0.25°)
- **Marine**: `https://marine-api.open-meteo.com/v1/marine`
- **Ensemble**: `https://ensemble-api.open-meteo.com/v1/ensemble` (ECMWF IFS 0.25°, ~51 members)

Open-Meteo is free for non-commercial use. See their [terms of service](https://open-meteo.com/en/terms).

## License

MIT — see [LICENSE](LICENSE).
