"""
Open-Meteo API extraction functions for Droplet weather app.
Handles atmospheric and marine forecast data retrieval.

All deterministic forecasts use the ECMWF IFS 0.25° model by default.
"""

import requests
import pandas as pd
from typing import Optional


# ---------------------------------------------------------------------------
# Atmospheric forecast
# ---------------------------------------------------------------------------

# All variables that *may* be requested (superset used in the UI etc.)
ATMOSPHERIC_HOURLY_VARS = [
    "temperature_2m",
    "apparent_temperature",
    "precipitation",
    "precipitation_probability",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "relative_humidity_2m",
    "surface_pressure",
    "visibility",
    "uv_index",
    "shortwave_radiation",
    "dewpoint_2m",
    "weather_code",
]

# Subset supported by ECMWF IFS 0.25° (used in the actual API request)
ECMWF_HOURLY_VARS = [
    "temperature_2m",
    "apparent_temperature",
    "precipitation",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "relative_humidity_2m",
    "surface_pressure",
    "shortwave_radiation",
    "dewpoint_2m",
    "weather_code",
]

# Subset of ATMOSPHERIC_HOURLY_VARS that the Open-Meteo ensemble API supports.
# These are the variables for which ensemble member columns will be returned.
ENSEMBLE_VARS: list[str] = [
    "temperature_2m",
    "apparent_temperature",
    "precipitation",
    "wind_speed_10m",
    "wind_gusts_10m",
    "cloud_cover",
    "relative_humidity_2m",
    "surface_pressure",
    "shortwave_radiation",
    "uv_index",
]

ATMOSPHERIC_DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "apparent_temperature_max",
    "apparent_temperature_min",
    "precipitation_sum",
    "wind_speed_10m_max",
    "wind_gusts_10m_max",
    "wind_direction_10m_dominant",
    "uv_index_max",
    "sunrise",
    "sunset",
    "weather_code",
    "sunshine_duration",
    "precipitation_hours",
]

# Subset supported by ECMWF IFS 0.25° (used in the actual API request)
ECMWF_DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
    "wind_gusts_10m_max",
    "wind_direction_10m_dominant",
    "weather_code",
    "precipitation_hours",
]

MARINE_HOURLY_VARS = [
    "wave_height",
    "wave_direction",
    "wave_period",
    "wind_wave_height",
    "wind_wave_direction",
    "wind_wave_period",
    "swell_wave_height",
    "swell_wave_direction",
    "swell_wave_period",
    "ocean_current_velocity",
    "ocean_current_direction",
    "sea_surface_temperature",
]


def get_hourly_forecast(lat: float, lon: float, timezone: str = "UTC") -> pd.DataFrame:
    """
    Fetch hourly atmospheric forecast from Open-Meteo using ECMWF IFS 0.25°.

    Returns a DataFrame with DatetimeIndex and one column per variable.
    """
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(ECMWF_HOURLY_VARS),
        "models": "ecmwf_ifs025",
        "forecast_days": 7,
        "timezone": timezone,
    }
    try:
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        df = pd.DataFrame(data["hourly"])
        df.index = pd.to_datetime(df.pop("time"))
        df.index.name = "time"
        return df
    except Exception as e:
        raise RuntimeError(f"Failed to fetch hourly atmospheric data: {e}") from e


def get_daily_forecast(lat: float, lon: float, timezone: str = "UTC") -> pd.DataFrame:
    """
    Fetch daily atmospheric forecast from Open-Meteo using ECMWF IFS 0.25°.

    Returns a DataFrame with DatetimeIndex and one column per variable.
    """
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": ",".join(ECMWF_DAILY_VARS),
        "models": "ecmwf_ifs025",
        "forecast_days": 7,
        "timezone": timezone,
    }
    try:
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        df = pd.DataFrame(data["daily"])
        df.index = pd.to_datetime(df.pop("time"))
        df.index.name = "date"
        return df
    except Exception as e:
        raise RuntimeError(f"Failed to fetch daily atmospheric data: {e}") from e


def get_ensemble_forecast(lat: float, lon: float, timezone: str = "UTC") -> pd.DataFrame:
    """
    Fetch hourly ensemble forecast from the Open-Meteo Ensemble API (ECMWF IFS025).

    Returns a DataFrame whose columns are named like ``temperature_2m_member00``,
    ``temperature_2m_member01``, etc.  The index is a DatetimeIndex named "time".
    """
    url = "https://ensemble-api.open-meteo.com/v1/ensemble"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(ENSEMBLE_VARS),
        "models": "ecmwf_ifs025",
        "forecast_days": 7,
        "timezone": timezone,
    }
    try:
        resp = requests.get(url, params=params, timeout=45)
        resp.raise_for_status()
        data = resp.json()
        df = pd.DataFrame(data["hourly"])
        df.index = pd.to_datetime(df.pop("time"))
        df.index.name = "time"
        return df
    except Exception as e:
        raise RuntimeError(f"Failed to fetch ensemble data: {e}") from e


# ---------------------------------------------------------------------------
# Marine forecast
# ---------------------------------------------------------------------------

def is_ocean_location(lat: float, lon: float) -> bool:
    """
    Returns True if Open-Meteo marine API has data for this location
    (i.e. it is over the ocean / coastal shelf).
    """
    url = "https://marine-api.open-meteo.com/v1/marine"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "wave_height",
        "forecast_days": 1,
    }
    try:
        resp = requests.get(url, params=params, timeout=15)
        data = resp.json()
        return resp.status_code == 200 and "error" not in data
    except Exception:
        return False


def get_marine_forecast(lat: float, lon: float, timezone: str = "UTC") -> Optional[pd.DataFrame]:
    """
    Fetch hourly marine forecast from Open-Meteo Marine API.

    Returns a DataFrame on success, or None if the location has no marine data.
    """
    url = "https://marine-api.open-meteo.com/v1/marine"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(MARINE_HOURLY_VARS),
        "forecast_days": 7,
        "timezone": timezone,
    }
    try:
        resp = requests.get(url, params=params, timeout=30)
        data = resp.json()
        if resp.status_code != 200 or "error" in data:
            return None
        df = pd.DataFrame(data["hourly"])
        df.index = pd.to_datetime(df.pop("time"))
        df.index.name = "time"
        # Drop columns that are entirely NaN (not available for this location)
        df = df.dropna(axis=1, how="all")
        return df if not df.empty else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# WMO weather code description
# ---------------------------------------------------------------------------

_WMO_DESCRIPTIONS = {
    0: "Clear sky",
    1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Icy fog",
    51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
    61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
    71: "Slight snow", 73: "Moderate snow", 75: "Heavy snow",
    77: "Snow grains",
    80: "Slight showers", 81: "Moderate showers", 82: "Violent showers",
    85: "Slight snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm w/ slight hail", 99: "Thunderstorm w/ heavy hail",
}


def wmo_description(code) -> str:
    """Return a human-readable WMO weather code description."""
    try:
        return _WMO_DESCRIPTIONS.get(int(code), f"Code {int(code)}")
    except (TypeError, ValueError):
        return "Unknown"
