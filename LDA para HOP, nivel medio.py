import requests
import pandas as pd
import numpy as np
import pycountry
import matplotlib.pyplot as plt

# =========================
# CONFIG ACTUARIAL
# =========================

VAR_LEVELS = [0.90, 0.95, 0.99]
N_SIM = 100_000

# Sensibilidad del CRI
ALPHA_SEVERITY = 1.2   # impacto en severidad
BETA_FREQUENCY = 0.8  # impacto en frecuencia

RISK_IMPACTS = {
    "last_mile": "retry_cost",
    "regulatory": "reg_penalty",
    "ecommerce": "lost_margin",
    "urban": "sla_penalty",
}

# =========================
# HELPERS API
# =========================

def iso2_to_iso3(iso2):
    c = pycountry.countries.get(alpha_2=iso2)
    return c.alpha_3 if c else None

def wb_indicator(country, indicator):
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

def safe_mean(vals):
    v = [x for x in vals if x is not None]
    return np.mean(v) if v else None

# =========================
# COUNTRY RISK INDEX (CRI)
# =========================

def country_risk_index(country):
    iso3 = iso2_to_iso3(country)

    urban = wb_indicator(iso3, "SP.URB.TOTL.IN.ZS")      # % urbano
    internet = wb_indicator(iso3, "IT.NET.USER.ZS")     # internet
    tax = wb_indicator(iso3, "IC.TAX.TOTL.CP.ZS")       # presión fiscal
    roads = wb_indicator(iso3, "IS.ROD.DNST.K2")        # densidad vial

    components = []

    if urban is not None:
        components.append(1 - urban / 100)

    if internet is not None:
        components.append(1 - internet / 100)

    if tax is not None:
        components.append(min(tax / 60, 1))

    if roads is not None:
        components.append(min(1 / (roads + 1), 1))

    if not components:
        return 0.6  # default conservador

    return np.clip(np.mean(components), 0, 1)

# =========================
# MODELO ACTUARIAL
# =========================

def actuarial_model(country, biz):
    cri = country_risk_index(country)

    risks = [
        ("last_mile", 0.25),
        ("regulatory", 0.20),
        ("ecommerce", 0.22),
        ("urban", 0.18),
    ]

    losses = np.zeros(N_SIM)

    for name, base_p in risks:
        impact_base = biz[RISK_IMPACTS[name]]

        # Ajustes por CRI
        p_adj = base_p * (1 + BETA_FREQUENCY * cri)
        p_adj = min(p_adj, 0.95)
        
        impact_adj = impact_base * (1 + ALPHA_SEVERITY * cri)

        events = np.random.binomial(
            biz["annual_volume"],
            p_adj,
            N_SIM
        )

        losses += events * impact_adj

    el = np.mean(losses)
    results = {
        "country": country,
        "CRI": cri,
        "EL": el
    }

    for lvl in VAR_LEVELS:
        q = np.quantile(losses, lvl)
        results[f"VaR_{int(lvl*100)}"] = q
        results[f"TVaR_{int(lvl*100)}"] = losses[losses >= q].mean()

    rho = biz["risk_aversion"]
    results["Capital_Economico_99"] = results["VaR_99"] - el
    results["Prima_Total"] = results["EL"] + rho * results["Capital_Economico_99"]
    results["Score_Riesgo"] = (
        rho * (results["Capital_Economico_99"] / results["EL"]) +
        (1 - rho) * results["CRI"]
    )
    return results


def run_model_with_histogram(country, biz, bins=50, show=True):
    """
    Corre el modelo actuarial y muestra el histograma de pérdidas simuladas.

    Parameters
    ----------
    country : str
        Código ISO2 del país (ej: "AR", "UY")
    biz : dict
        Inputs del negocio
    bins : int
        Cantidad de bins del histograma
    show : bool
        Si True, muestra el gráfico

    Returns
    -------
    losses : np.ndarray
        Vector de pérdidas simuladas
    results : dict
        Resultados actuariales (EL, VaR, TVaR, Prima, etc.)
    """

    cri = country_risk_index(country)

    risks = [
        ("last_mile", 0.25),
        ("regulatory", 0.20),
        ("ecommerce", 0.22),
        ("urban", 0.18),
    ]

    losses = np.zeros(N_SIM)

    for name, base_p in risks:
        impact_base = biz[RISK_IMPACTS[name]]

        # Ajuste por CRI
        p_adj = min(base_p * (1 + BETA_FREQUENCY * cri), 0.95)
        impact_adj = impact_base * (1 + ALPHA_SEVERITY * cri)

        events = np.random.binomial(
            biz["annual_volume"],
            p_adj,
            N_SIM
        )

        losses += events * impact_adj

    # =========================
    # MÉTRICAS ACTUARIALES
    # =========================

    el = np.mean(losses)
    results = {
        "country": country,
        "CRI": cri,
        "EL": el
    }

    for lvl in VAR_LEVELS:
        q = np.quantile(losses, lvl)
        results[f"VaR_{int(lvl*100)}"] = q
        results[f"TVaR_{int(lvl*100)}"] = losses[losses >= q].mean()

    rho = biz["risk_aversion"]
    results["Capital_Economico_99"] = results["VaR_99"] - el
    results["Prima_Total"] = el + rho * results["Capital_Economico_99"]
    results["Score_Riesgo"] = (
        rho * (results["Capital_Economico_99"] / el) +
        (1 - rho) * cri
    )

    # =========================
    # HISTOGRAMA
    # =========================

    if show:
        plt.figure()
        plt.hist(losses, bins=bins)
        plt.xlabel("Pérdidas anuales")
        plt.ylabel("Frecuencia")
        plt.title(f"Distribución de pérdidas – {country}")
        plt.show()

    return losses, results
