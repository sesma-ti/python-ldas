import requests
import pandas as pd
import numpy as np
import pycountry

def iso2_to_iso3(iso2):
    c = pycountry.countries.get(alpha_2=iso2)
    return c.alpha_3 if c else None

def get_indicator(country, indicator):
    if not country:
        return None
    try:
        url = f"https://api.worldbank.org/v2/country/{country}/indicator/{indicator}?format=json"
        r = requests.get(url, timeout=5)
        r.raise_for_status()
        data = r.json()
        if not isinstance(data, list) or len(data) < 2 or data[1] is None:
            return None
        for e in data[1]:
            if e.get("value") is not None:
                return e["value"]
    except Exception:
        return None
    return None

def fetch_gdp_history(iso3, start_year=None, end_year=None):
    base_url = "https://api.worldbank.org/v2/country"
    indicator = "NY.GDP.MKTP.CD"
    params = {"format": "json"}
    if start_year and end_year:
        params["date"] = f"{start_year}:{end_year}"

    url = f"{base_url}/{iso3}/indicator/{indicator}"
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()

    data = resp.json()
    if isinstance(data, list) and len(data) >= 2:
        series = data[1]
        # Convertimos a DataFrame
        df = pd.DataFrame(series)
        df = df[["date", "value"]]
        df.columns = ["year", "gdp"]
        df["year"] = df["year"].astype(int)
        df["gdp"] = pd.to_numeric(df["gdp"], errors="coerce")
        df.sort_values("year", inplace=True)
        return df
    return pd.DataFrame()

def get_indicator_history(iso3, indicator, start_year=None, end_year=None):
    """
    Devuelve la serie histórica de un indicador del World Bank
    """
    if not iso3 or not indicator:
        return pd.Series(dtype=float)

    base_url = "https://api.worldbank.org/v2/country"
    params = {
        "format": "json",
        "per_page": 1000
    }

    if start_year and end_year:
        params["date"] = f"{start_year}:{end_year}"

    url = f"{base_url}/{iso3}/indicator/{indicator}"

    try:
        r = requests.get(url, params=params, timeout=10)
        r.raise_for_status()
        data = r.json()

        if not isinstance(data, list) or len(data) < 2 or data[1] is None:
            return pd.Series(dtype=float)

        df = pd.DataFrame(data[1])
        df = df[["date", "value"]]
        df["date"] = df["date"].astype(int)
        df["value"] = pd.to_numeric(df["value"], errors="coerce")

        df = df.dropna().sort_values("date")

        return pd.Series(
            df["value"].values,
            index=df["date"],
            name=indicator
        )

    except Exception:
        return pd.Series(dtype=float)

import pandas as pd
import numpy as np

def build_macro_dataframe(iso3, indicators, start_year=None, end_year=None):
    """
    Devuelve un DataFrame macroeconómico con:
    year | gdp | pct_gdp | indicadores...

    Para indicadores sin datos:
    - devuelve una columna con valor 999 en todos los años
    """

    if not iso3:
        return pd.DataFrame()

    # =========================
    # GDP base (driver temporal)
    # =========================
    gdp_df = fetch_gdp_history(iso3, start_year, end_year)
    if gdp_df.empty:
        return pd.DataFrame()

    df = gdp_df.set_index("year")

    # Guardamos el índice base (años)
    years_index = df.index

    # =========================
    # Indicadores adicionales
    # =========================
    for ind in indicators:
        s = get_indicator_history(iso3, ind, start_year, end_year)

        if s.empty:
            # Serie dummy con 999
            s = pd.Series(
                data=np.nan,
                index=years_index,
                name=ind
            )
        else:
            s = s.rename(ind).reindex(years_index)

        df[ind] = s

    # =========================
    # Variación del PBI
    # =========================
    df["pct_gdp"] = df["gdp"].pct_change()

    # Eliminamos el primer año (pct_gdp = NaN)
    df = df.dropna(subset=["pct_gdp"])

    # =========================
    # Reordenamos columnas
    # =========================
    ordered_cols = ["gdp", "pct_gdp"] + indicators
    df = df[ordered_cols]

    return df.sort_index()
