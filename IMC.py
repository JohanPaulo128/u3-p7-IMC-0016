
# =====================================================
# EJEMPLO 1: Predicción de IMC (Índice de Masa Corporal)
# Aprendizaje Supervisado - Regresión Lineal
# =====================================================

# 1️⃣ IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
print("Johan Paulo Aros NC 0016")
# 2️⃣ CREAR LOS DATOS (simulamos 20 personas)
# Estaturas en metros y pesos en kg
np.random.seed(42)
estaturas = np.random.uniform(1.50, 1.90, 20)
pesos = np.random.uniform(45, 100, 20)

# Calcular IMC con la fórmula: peso / estatura²
imc = pesos / (estaturas ** 2)

# Crear tabla (DataFrame)
datos = pd.DataFrame({
    'Estatura_m': estaturas,
    'Peso_kg': pesos,
    'IMC': imc
})

print("📊 Primeros 5 datos:")
print(datos.head())

# 3️⃣ SEPARAR EN "ENTRENAMIENTO" Y "PRUEBA"
# X = entrada (peso y estatura), y = salida (IMC)
X = datos[['Peso_kg', 'Estatura_m']]
y = datos['IMC']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# test_size=0.2 → 80% para entrenar, 20% para probar

# 4️⃣ ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)

# 5️⃣ HACER PREDICCIONES
predicciones = modelo.predict(X_test)

# 6️⃣ EVALUAR EL MODELO
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\n🎯 Error cuadrático medio (MSE): {mse:.2f}")
print(f"📈 R² (qué tan bien ajusta, 1 es perfecto): {r2:.3f}")
print(f"📐 Fórmula aprendida: IMC = {modelo.intercept_:.2f} + {modelo.coef_[0]:.2f} * Peso + {modelo.coef_[1]:.2f} * Estatura")

# 7️⃣ PREDECIR UN CASO NUEVO
nueva_persona = np.array([[70, 1.75]])  # peso 70 kg y estatura 1.75 m
imc_predicho = modelo.predict(nueva_persona)

print(f"\n👤 Para una persona de 70 kg y 1.75 m, el IMC predicho es: {imc_predicho[0]:.2f}")

# 8️⃣ VISUALIZAR RESULTADOS
plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

# Puntos de prueba y predicciones
sns.scatterplot(x=y_test, y=predicciones,
                color='blue', s=80, label='Predicciones')

# Línea de referencia
limite_min = min(y_test.min(), predicciones.min())
limite_max = max(y_test.max(), predicciones.max())

plt.plot([limite_min, limite_max],
         [limite_min, limite_max],
         color='green', linewidth=2, label='Línea ideal')

# Punto de la predicción nueva
plt.scatter(y_test.mean(), imc_predicho[0], color='orange',
            s=150, marker='*', zorder=5, label='Nueva predicción')

plt.title('📊 Predicción del IMC', fontsize=14, fontweight='bold')
plt.xlabel('IMC real')
plt.ylabel('IMC predicho')
plt.legend()
plt.tight_layout()
plt.show()
print("Johan Paulo Aros NC 0016")
