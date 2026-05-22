import numpy as np
import pandas as pd
import pycountry
import requests
from abc import ABC, abstractmethod

class RiskList(ABC):

    @abstractmethod
    def get_frequencies(self):
        pass

    @abstractmethod
    def get_severities(self):
        pass


"""
Information: 
- FF := Conjunto de todas las distribuciones de probabilidad de frecuencia
- SS := Conjunto de todas las distribuciones de probabilidad de severidad
- LL := Distribución de pérdidas agregadas

Datos:
- P := Matriz SxQ, en donde S es la cantidad de simulaciones y Q es la cantidad de frecuencias
- I := Matriz SxQ, en donde S es la cantidad de simulaciones y Q es la cantidad de severidades

(Lista de distribuciones de frecuencias, Lista de distribuciones de severidad) -> Distribución de Pérdidas Agregada
"""
class LossDistribution:

    def __init__(self, risks_list):
        self.__list = risks_list
        self.__L = None

    def build(self):
        F = np.column_stack(self.__list.get_frequencies())
        S = np.column_stack(self.__list.get_severities())
        M = F * S
        ones = np.ones((F.shape[1], 1))
        L = M @ ones

        self.__L = L

        return self
    
    def get(self):
        return self.__L
    
class ModelResults:

    def __init__(self, lda, country, var_levels = [0.90, 0.95, 0.99], risk_aversion = 0.5):
        self.__lda = lda.build().get()
        self.__var = var_levels
        self.__country = country
        self.__rho = risk_aversion

    def get_report(self):
        el = np.mean(self.__lda)
        results = {
            "country": self.__country,
            "EL": el
        }

        for lvl in self.__var:
            q = np.quantile(self.__lda, lvl)
            results[f"VaR_{int(lvl*100)}"] = q
            results[f"TVaR_{int(lvl*100)}"] = self.__lda[self.__lda >= q].mean()

        rho = self.__rho
        results["Capital_Economico_99"] = results["VaR_99"] - el
        results["Prima_Total"] = results["EL"] + rho * results["Capital_Economico_99"]
        results["Score_Riesgo"] = rho * (results["Capital_Economico_99"] / results["EL"])
        return results


"""
Riesgos con base macroeconómica del páis
Sirve porque todos los riesgos macro que modelamos están anclados al PBI
"""
class WBMacroeconomicRiskList(RiskList):

    def __init__(self, country_iso2, model_size = 100_000):
        super().__init__()

        self.iso3 = self.iso2_to_iso3(country_iso2)
        self.__model_size = model_size

        pbi = self.fetch_gdp_history(self.iso3, start_year=1990)
        log_returns = np.log(pbi["gdp"] / pbi["gdp"].shift(1))
        log_returns = log_returns.dropna()

        self.sigma_country = np.std(log_returns, ddof=1)
        self.Z = np.random.normal(0, self.sigma_country, self.__model_size)

        self.P = []
        self.I = []

    def get_frequencies(self):
        return self.P

    def get_severities(self):
        return self.I

    def add_risk(self, wb_key, lambda_f, pbi_sens, risk_impact, n_exp=1, sev_sens=0.3):
        try:
            wb_val = self.wb_indicator(self.iso3, wb_key)

            # Probabilidad estructural
            mean_p = lambda_f(wb_val)

            # Frecuencia (Binomial)
            P = self.build_binomial_frequency(
                mean_p=mean_p,
                k=pbi_sens,
                Z=self.Z,
                n=n_exp
            )

            # Severidad (Lognormal)
            I = self.build_lognormal_severity(
                mean=risk_impact,
                k=sev_sens,
                Z=self.Z
            )

            self.P.append(P)
            self.I.append(I)

            return self

        except Exception as e:
            print(f"[WARN] Risk {wb_key} skipped: {e}")
            return

    def iso2_to_iso3(self, iso2):
        c = pycountry.countries.get(alpha_2=iso2)
        return c.alpha_3 if c else None

    def wb_indicator(self, country, indicator):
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

    def fetch_gdp_history(self, iso3, start_year=None, end_year=None):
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
    
    def build_binomial_frequency(self, mean_p, k, Z, n=1):
        if mean_p is None or mean_p <= 0 or mean_p >= 1:
            return np.zeros_like(Z)

        mu = np.log(mean_p / (1 - mean_p))
        p = 1 / (1 + np.exp(-(mu + k * Z)))

        return np.random.binomial(n, p)
    
    def build_lognormal_severity(self, mean, k, Z):
        if mean is None or mean <= 0:
            return np.zeros_like(Z)

        sigma = k * self.sigma_country
        mu = np.log(mean) - 0.5 * sigma**2

        return np.exp(mu + sigma * Z)

class OperationalRiskList(RiskList):

    def __init__(self, annual_volume, model_size = 100_000):
        super().__init__()
        self.P = []
        self.I = []
        self.__vol = annual_volume
        self.size = model_size
        
    def add_risk(self, p, impact):
        freq = np.random.binomial(
            self.__vol,
            p,
            self.size
        )

        sevr = np.full(self.size, impact)

        self.P.append(freq)
        self.I.append(sevr)

        return self

    def get_frequencies(self):
        return self.P

    def get_severities(self):
        return self.I


class AggregatedRiskList(RiskList):

    def __init__(self, risks = None):
        super().__init__()
        self._risk_lists = list(risks) if risks else []

    def get_frequencies(self):
        return [
            f
            for risk_list in self._risk_lists
            for f in risk_list.get_frequencies()
        ]

    def get_severities(self):
        return [
            s
            for risk_list in self._risk_lists
            for s in risk_list.get_severities()
        ]


if __name__ == "__main__":
    """
    RIESGOS MACROECONÓMICOS
    """
    macro_risks = WBMacroeconomicRiskList("AR")
    # Riesgo de no urbanización
    macro_risks.add_risk("SP.URB.TOTL.IN.ZS", lambda x: 1 - x / 100, 0.8, 1500)
    # Riesgo de no urbanización
    macro_risks.add_risk("IT.NET.USER.ZS", lambda x: 1 - x / 100, 0.9, 1000)
    # Riesgo de no internet
    macro_risks.add_risk("IC.TAX.TOTL.CP.ZS", lambda x: np.clip((x / 35) - 1, 0, 1), 0.7, 1000)
    # Riesgo de presión fiscal
    macro_risks.add_risk("IS.ROD.DNST.K2", lambda x: np.clip(1 / x, 0, 1) if x and x > 0 else 0, 0.8, 1500)


    """
    RIESGOS DE MERCADO
    """

    # 


    """
    RIESGOS DE CREDITO
    """
    op_risks = OperationalRiskList(25000)
    op_risks.add_risk(0.25, 1000)
    op_risks.add_risk(0.20, 300)
    op_risks.add_risk(0.22, 1500)
    op_risks.add_risk(0.18, 500)

    """
    RIESGOS OPERATIVOS
    """

    #


    """
    LDA
    """ 

    lda = LossDistribution(AggregatedRiskList([
        macro_risks,
        op_risks
    ]))

    model = ModelResults(lda, "AR")

    print(model.get_report())