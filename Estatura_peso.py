
# =====================================================
# EJEMPLO 2: Predicción de PESO a partir de ESTATURA Y EDAD
# Aprendizaje Supervisado - Regresión Múltiple
# =====================================================

# 1️⃣ IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 2️⃣ CREAR LOS DATOS (30 personas)
np.random.seed(7)

# Estaturas en metros y edades en años
estaturas = np.random.uniform(1.50, 1.90, 30)
edades = np.random.randint(18, 60, 30)

# Peso generado con una fórmula + ruido
pesos = 40 + 30 * estaturas + 0.3 * edades + np.random.normal(0, 3, 30)

datos = pd.DataFrame({
    'Estatura_m': estaturas,
    'Edad': edades,
    'Peso_kg': pesos
})

print("📊 Primeras 5 personas registradas:")
print(datos.head())

# 3️⃣ SEPARAR ENTRENAMIENTO Y PRUEBA
X = datos[['Estatura_m', 'Edad']]
y = datos['Peso_kg']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=7
)

# 4️⃣ ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)

# 5️⃣ PREDECIR
predicciones = modelo.predict(X_test)

# 6️⃣ EVALUAR
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\n🎯 MSE: {mse:.2f}")
print(f"📈 R²: {r2:.3f}")
print(f"📐 Fórmula: Peso = {modelo.intercept_:.2f} + {modelo.coef_[0]:.3f} * Estatura + {modelo.coef_[1]:.3f} * Edad")

# 7️⃣ PREDECIR NUEVAS PERSONAS
personas_nuevas = np.array([
    [1.65, 20],
    [1.70, 25],
    [1.75, 30],
    [1.80, 40],
    [1.60, 35]
])

pesos_predichos = modelo.predict(personas_nuevas)

print("\n🔮 Predicción del peso de nuevas personas:")
for i, peso in enumerate(pesos_predichos):
    print(f"   Persona {i+1} → {peso:.2f} kg")

# 8️⃣ VISUALIZAR
plt.figure(figsize=(11, 6))
sns.set_theme(style="whitegrid")

# Datos de prueba
sns.scatterplot(x=y_test, y=predicciones,
                color='dodgerblue', s=100, label='Predicciones')

# Línea ideal
limite_min = min(y_test.min(), predicciones.min())
limite_max = max(y_test.max(), predicciones.max())

plt.plot([limite_min, limite_max],
         [limite_min, limite_max],
         color='green', linewidth=2, label='Modelo ideal')

plt.title('⚖️ Predicción de Peso mediante Regresión Múltiple',
          fontsize=14, fontweight='bold')
plt.xlabel('Peso real (kg)')
plt.ylabel('Peso predicho (kg)')
plt.legend()
plt.tight_layout()
plt.show()
