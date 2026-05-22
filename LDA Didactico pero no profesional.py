import numpy as np

# 1) Modelar distribuciones de probabilidad e impacto por riesgo. 
# Para valores estocásticos se usan distribuciones
# Para valores determinísticos se usan arrays

p_credito = np.random.lognormal(10, 0.3, 3)
i_credito = np.array([5] * 3)

p_fiscal = np.random.binomial(2500, 0.5, 3)
i_fiscal = np.random.normal(300, 0.4, 3)

# 2) Usar column_stack para juntar todos los datos en una matriz, 
# en donde las columnas sean los riesgos y las filas sean las simulaciones.
P = np.column_stack([p_credito, p_fiscal]) # Matriz de probabilidades
I = np.column_stack([i_credito, i_fiscal]) # Matriz de impactos

# 3) Calcular el producto Hadamard de ambas matrices
M = P * I

# 4) Crear una matriz de Qx1 para realizar el producto matricial
Q_shape = P.shape[1]
Q = np.ones((Q_shape, 1))

# 5) Realizar el producto matricial para obtener una matriz Sx1
L = M @ Q

# 6) Esa matriz corresponde a la distribución agregada de pérdidas.
# Con ella se pueden obtener los resultados princpales del modelo LDA
EL = L.mean()
VaR90 = np.quantile(L, 0.90)
TVaR90 = L[L >= VaR90].mean()
VaR95 = np.quantile(L, 0.95)
TVaR95 = L[L >= VaR95].mean()
VaR99 = np.quantile(L, 0.99)
TVaR99 = L[L >= VaR99].mean()
# También se pueden sacar medidas derivadas.
RHO = 0.5 # Tolerancia al riesgo del negocio
EC = VaR99 - EL
Premium = EL + EC * RHO
Score = RHO * (EC / EL)