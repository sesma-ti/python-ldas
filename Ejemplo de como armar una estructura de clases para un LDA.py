import numpy as np
import pycountry
import requests

class Model():

    def __init__(self):
        self.__p = []
        self.__i = []
        self.__P = None
        self.__I = None
        self.__M = None

        self.L = None

    def get_s(self):
        return len(self.__p[0]) if self.__p else 0
    
    def get_q(self):
        return len(self.__p)

    def add_risk(self, p, i):
        self.__p.append(p)
        self.__i.append(i)

        return self

    def run_model(self):
        self.L = None

        lengths = [len(x) for x in self.__p + self.__i]
        if len(set(lengths)) != 1:
            raise ValueError("Todos los riesgos deben contmeplar el mismo número de escenarios")

        self.__P = np.column_stack(self.__p)
        self.__I = np.column_stack(self.__i)

        self.__M = self.__P * self.__I

        ones = np.ones((self.__P.shape[1], 1))
        self.L = (self.__M @ ones).flatten()

        return self
    
    def get_el(self):
        return self.L.mean()
    
    def get_vars(self, var_levels = [0.90, 0.95, 0.99]):
        results = {}
        for lvl in var_levels:
            q = np.quantile(self.L, lvl)
            tail = self.L[self.L >= q]

            results[f"VaR_{int(lvl*100)}"] = q
            results[f"TVaR_{int(lvl*100)}"] = tail.mean() if len(tail) > 0 else q
        
        return results
    
    def get_actuarial_results(self, risk_aversion = 0.5):
        vars = self.get_vars()
        el = self.get_el()

        results = {}

        results["Capital_Economico_99"] = vars["VaR_99"] - el
        results["Prima_Total"] = el + risk_aversion * results["Capital_Economico_99"]

        return results
    

COUNTRY = "AR"
MODEL_SIZE = 100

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

iso3 = iso2_to_iso3(COUNTRY)

# Riesgo de no urbanización
urban = wb_indicator(iso3, "SP.URB.TOTL.IN.ZS")
p_urban = np.array([1] * MODEL_SIZE)
i_urban = np.array([1 - urban / 100] * MODEL_SIZE)

# Riesgo de no internet
internet = wb_indicator(iso3, "IT.NET.USER.ZS")  
p_internet = np.array([1] * MODEL_SIZE)
i_internet = np.array([1 - internet / 100] * MODEL_SIZE)

# Riesgo de presión fiscal
tax = wb_indicator(iso3, "IC.TAX.TOTL.CP.ZS")
p_tax = np.array([1] * MODEL_SIZE)
i_tax = np.array([min(tax / 60, 1) if tax is not None else 0] * MODEL_SIZE)

# Riesgo de baja densidad vial
roads = wb_indicator(iso3, "IS.ROD.DNST.K2") 
p_roads = np.array([1] * MODEL_SIZE)
i_roads = np.array([min(1 / (roads + 1), 1) if tax is not None else 0 ] * MODEL_SIZE)


## Elaboración del modelo

model = Model()

model.add_risk(p_urban, i_urban)
model.add_risk(p_roads, i_roads)
model.add_risk(p_internet, i_internet)
model.add_risk(p_tax, i_tax)

model.run_model()

print(model.get_actuarial_results())