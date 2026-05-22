# Cargar librerías necesarias
# La librería 'actuar' contiene funciones para distribuciones actuariales, como Pareto.
library(actuar)

# --- Parámetros del Modelo ---

# Parámetro de frecuencia (Poisson)
lambda <- 150

# Parámetros de severidad (Pareto)
alfa <- 3
theta <- 2000

# --- Parámetros de Simulación ---

# Número de simulaciones (años simulados)
n_sims <- 100000

# Fijar una semilla para reproducibilidad de los resultados
set.seed(123)

# --- Simulación Vectorizada ---

# 1. Simular el número de siniestros para cada año de una sola vez
num_claims_vec <- rpois(n_sims, lambda)

# 2. Calcular el número total de siniestros a simular en todos los años
total_claims <- sum(num_claims_vec)

# 3. Simular la severidad para todos los siniestros de una sola vez
# La función rpareto1 del paquete 'actuar' usa shape=alfa y scale=theta.
all_claims_sev <- rpareto1(total_claims, alfa, theta)

# 4. Asignar las severidades a cada año y calcular la pérdida agregada anual
# Crear un vector de índices para identificar a qué año pertenece cada siniestro
sim_indices <- rep(1:n_sims, times = num_claims_vec)

# Usar tapply para sumar las severidades por cada índice de simulación (año)
aggregate_losses_list <- tapply(all_claims_sev, sim_indices, sum)

# Inicializar el vector final de pérdidas agregadas con ceros
aggregate_losses <- numeric(n_sims)

# Rellenar el vector con los resultados de la suma. Los años sin siniestros
# (num_claims_vec[i] == 0) permanecerán con un valor de 0.
aggregate_losses[as.numeric(names(aggregate_losses_list))] <- aggregate_losses_list

# Estadísticos
mean_loss <- mean(aggregate_losses)
sd_loss <- sd(aggregate_losses)
min_loss <- min(aggregate_losses)
max_loss <- max(aggregate_losses)

# Histograma
hist(aggregate_losses,
     main = "Distribución de Pérdida Agregada Simulada",
     xlab = "Pérdida Agregada Anual",
     ylab = "Frecuencia",
     col = "lightblue",
     border = "black",
     breaks = 50)

# Definir los niveles de confianza para el cálculo
confidence_levels <- c(0.95, 0.99, 0.995)

# Calcular el VaR para cada nivel de confianza
var_values <- quantile(aggregate_losses, probs = confidence_levels)

# El TVaR se calcula como el promedio de todas las pérdidas simuladas que son mayores que el umbral del VaR.

# Calcular el TVaR para cada nivel de confianza
tvar_values <- sapply(confidence_levels, function(p) {
  var_level <- quantile(aggregate_losses, p)
  mean(aggregate_losses[aggregate_losses > var_level])
})

# Nombrar los resultados del TVaR para mayor claridad
names(tvar_values) <- paste0(confidence_levels * 100, "%")

# Mostrar los resultados
print(var_values)
print(tvar_values)
