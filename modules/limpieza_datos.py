import pandas as pd # Importamos pandas para manejar y analizar datos en forma de DataFrame
import numpy as np  # Importamos numpy para operaciones numéricas y manejo de arrays (Se usa principalmente para el valor especial np.nan (dato faltante/nulo))

# ==========================================
# 1. CARGAR EL DATASET
# ==========================================

df = pd.read_csv("supermercado.csv", encoding="utf-8")  # Cargamos el dataset desde un archivo CSV, encodificado en UTF-8 para manejar caracteres especiales como las tildes, El resultado es un DataFrame guardado en la variable df

print("========== DATOS ORIGINALES ==========")
print(df.head())    # Imprime las primeras 5 filas del DataFrame para ver cómo lucen los datos crudos 

# df.shape devuelve una tupla (filas, columnas). Con [0] obtienes el número de filas y con [1] el de columnas
print("\nFilas:", df.shape[0])  # Muestra la cantidad de filas del DataFrame Sucio
print("Columnas:", df.shape[1]) # Muestra la cantidad de columnas del DataFrame Sucio

print("\nTipos de datos:")
print(df.dtypes)                # Muestra los tipos de datos de cada columna del DataFrame Sucio, son utiles para saber que columnas necesitan conversión

# ==========================================
# 2. DETECTAR DATOS FALTANTES
# ==========================================

print("\n========== DATOS FALTANTES ==========")
print(df.isnull().sum())    # Muestra la cantidad de valores faltantes por columna (isnull() crea una tabla de True/False indicando dónde hay nulos. .sum() cuenta cuántos True hay por columna, dando el total de datos faltantes por cada campo.)


# ==========================================
# 3. ELIMINAR ESPACIOS EN TEXTOS
# ==========================================

for columna in df.select_dtypes(include="object").columns:  # Itera sobre las columnas de tipo objeto, df.select_dtypes(include="object") devuelve un DataFrame con solo las columnas de tipo objeto, y .columns obtiene los nombres de esas columnas (object es como pandas llama a los strings)
    df[columna] = df[columna].str.strip()   # Elimina los espacios en blanco al inicio y al final de cada celda de texto (por ejemplo " Arroz " se convierte en "Arroz").

# ==========================================
# 4. CONVERTIR FECHA
# ==========================================

df["fecha"] = pd.to_datetime(df["fecha"], errors="coerce")  # Detectamos las fechas invalidas para luego con errors="coerce" convertirlas en NaT (Not a Time) y poder manejarlas como datos faltantes, asi podemos filtrar o eliminar esas filas si es necesario o Convierte la columna fecha de texto a formato de fecha real (datetime). errors="coerce" hace que si algún valor no puede convertirse, se ponga como NaT (equivalente a nulo para fechas) en vez de lanzar un error

# ==========================================
# 5. ASIGNAR CATEGORÍA SEGÚN PRODUCTO
# ==========================================

mapa_categorias = { # Creamos un diccionario para mapear productos a categorías, aunque no todos los productos están en el diccionario, los que no estén se marcarán como "Desconocido"
    "Arroz": "Abarrotes",
    "Aceite": "Abarrotes",
    "Atún": "Abarrotes",
    "Azúcar": "Abarrotes",
    "Fideos": "Abarrotes",
    "Huevos": "Abarrotes",

    "Pan": "Panadería",
    "Leche": "Lácteos",
    "Gaseosa": "Bebidas",
    "Detergente": "Limpieza"
}

df["categoria"] = df["producto"].map(mapa_categorias)   # Asignamos la categoría según el producto usando el diccionario de mapeo o Crea la columna categoria buscando cada producto en el diccionario. Si el producto no está en el diccionario, el resultado es NaN/ Desconocido.

# Si el producto es desconocido,
# la categoría también será desconocida

df["producto"] = df["producto"].fillna("Desconocido")   
df["categoria"] = df["categoria"].fillna("Desconocido")

# ==========================================
# 6. CONVERTIR COLUMNAS NUMÉRICAS
# ==========================================

columnas_numericas = [  # Aquí definimos las columnas que deberían ser numéricas para convertirlas correctamente
    "cantidad",
    "precio_unitario",
    "descuento_pct",
    "satisfaccion",
    "total"
]

for columna in columnas_numericas:

    df[columna] = (df[columna].astype(str).str.replace(",", ".", regex=False))  # Por cada columna: primero la convierte a texto (astype(str)), luego reemplaza comas por puntos (por si los decimales venían como "3,5" en vez de "3.5")

    df[columna] = pd.to_numeric(df[columna], errors="coerce")   # Convertimos a numérico, y si hay errores (como texto no convertible), se reemplaza por NaN, el error="coerce" asegura que los valores no convertibles se conviertan en NaN, lo que facilita la limpieza de datos más adelante (# to_numeric convierte a tipo numérico, y si no puede convertir (como "abc"), lo pone como NaN)

# ==========================================
# 7. CORREGIR VALORES INVÁLIDOS
# ==========================================

# Cantidad debe ser positiva
df.loc[df["cantidad"] <= 0, "cantidad"] = np.nan	# df.loc[condición, columna] selecciona las filas donde se cumple la condición. Aquí: si cantidad es 0 o negativa, la reemplaza con NaN porque no tiene sentido vender 0 o menos unidades

# Precio debe ser positivo
df.loc[df["precio_unitario"] <= 0, "precio_unitario"] = np.nan	# Mismo principio: un precio de 0 o negativo es inválido, se marca como nulo

# Descuento válido entre 0 y 100
df.loc[
    (df["descuento_pct"] < 0) | (df["descuento_pct"] > 100), "descuento_pct"] = np.nan	# El descuento debe estar entre 0 y 100 (es un porcentaje). Si está fuera de ese rango, se invalida. El operador | significa "o"

# Satisfacción válida entre 1 y 5
df.loc[
    (df["satisfaccion"] < 1) | (df["satisfaccion"] > 5), "satisfaccion"] = np.nan	# La satisfacción es una escala del 1 al 5. Cualquier valor fuera de ese rango se marca como nulo.

# Total no puede ser negativo
df.loc[df["total"] < 0, "total"] = np.nan	# Un total de venta negativo no tiene sentido, se marca como nulo

# ==========================================
# 8. ELIMINAR FILAS IMPORTANTES INCOMPLETAS
# ==========================================

# Sin ID o fecha no podemos identificar
# correctamente una venta

df = df.dropna(subset=["id_venta", "fecha"])	# Elimina las filas donde id_venta o fecha sean nulos. Sin esos dos campos no se puede identificar una venta correctamente

df["id_venta"] = df["id_venta"].astype(int)	# Convierte id_venta a entero (ya que después de las operaciones anteriores pudo haber quedado como float)

# ==========================================
# 9. NORMALIZAR TEXTO
# ==========================================

# Producto:
# primera letra de cada palabra en mayúscula

df["producto"] = (
    df["producto"]
    .str.lower()
    .str.title()
)	# Primero convierte todo a minúsculas (.lower()), luego pone en mayúscula la primera letra de cada palabra (.title()). Así "arroz" o "ARROZ" quedan como "Arroz"

# Las demás columnas de texto siguientes se convierten todas a minúsculas para tener consistencia
# Categoría en minúsculas
df["categoria"] = (
    df["categoria"]
    .str.lower()
)

# Método de pago en minúsculas
df["metodo_pago"] = (
    df["metodo_pago"]
    .str.lower()
)

# Cliente frecuente en minúsculas
df["cliente_frecuente"] = (
    df["cliente_frecuente"]
    .str.lower()
)

# Opinión del usuario en minúsculas
df["opinion_usuario"] = (
    df["opinion_usuario"]
    .str.lower()
)

# ==========================================
# 10. TRATAR DATOS FALTANTES
# ==========================================

# Para cantidad y precio utilizamos la mediana

for columna in ["cantidad", "precio_unitario"]:
    df[columna] = df[columna].fillna(df[columna].median())	# Rellena los nulos de cantidad y precio_unitario con la mediana de cada columna. La mediana es más robusta que el promedio cuando hay valores extremos

# Para descuento asumimos 0 si falta

df["descuento_pct"] = (
    df["descuento_pct"]
    .fillna(0)
)	# Si falta el descuento, se asume que no hubo descuento (0%)


# Para satisfacción utilizamos la mediana

df["satisfaccion"] = (df["satisfaccion"].fillna(df["satisfaccion"].median()))	# Rellena la satisfacción faltante con la mediana de esa columna


# Datos categóricos faltantes

columnas_texto = [
    "producto",
    "categoria",
    "metodo_pago",
    "cliente_frecuente",
    "opinion_usuario"
]

for columna in columnas_texto:
    df[columna] = df[columna].fillna("desconocido")	# Rellena cualquier campo de texto que siga siendo nulo con el string "desconocido"

# ==========================================
# 11. CALCULAR / CORREGIR TOTAL
# ==========================================

# Calculamos cuánto debería valer
# cada venta

total_calculado = (
    df["cantidad"]
    * df["precio_unitario"]
    * (1 - df["descuento_pct"] / 100)
)	# Calcula el total correcto: cantidad × precio × (1 - descuento%). Por ejemplo, 2 unidades a $10 con 10% de descuento = 2 × 10 × 0.9 = 18

# Si el total está vacío,
# utilizamos el total calculado

df["total"] = df["total"].fillna(total_calculado)	# Solo reemplaza los totales que son nulos con el valor calculado. Si ya tenía un total, lo respeta

# ==========================================
# 12. ELIMINAR DUPLICADOS
# ==========================================

df = df.drop_duplicates()	# Elimina filas completamente idénticas (mismos valores en todas las columnas)

# ==========================================
# 13. CREAR NUEVAS COLUMNAS
# ==========================================

df["año"] = (
    df["fecha"].dt.year
)	# Extrae el año de la fecha (ej: 2023)

df["mes"] = (
    df["fecha"].dt.month
)	# Extrae el número del mes (ej: 1 para enero)

df["nombre_mes"] = (
    df["fecha"].dt.month_name()
)	# Extrae el nombre del mes en texto (ej: "January")

df["año_mes"] = (df["fecha"].dt.to_period("M").astype(str))	# Crea una columna con el período mensual en formato "YYYY-MM" (ej: "2023-01"), útil para agrupar ventas por mes

# ==========================================
# 14. MÉTRICAS GENERALES
# ==========================================

ventas_totales = (
    df["total"].sum()
)	# Suma todos los valores de la columna total para obtener el ingreso total

venta_promedio = (
    df["total"].mean()
)	# Calcula el promedio de las ventas individuales

cantidad_productos = (
    df["cantidad"].sum()
)	# Suma todas las cantidades vendidas

satisfaccion_promedio = (
    df["satisfaccion"].mean()
)	# Calcula la satisfacción promedio de todos los clientes

# Los cuatro print siguientes muestran esas métricas redondeadas con round()
print("\n========== MÉTRICAS GENERALES ==========")

print("Ventas totales:", round(ventas_totales, 2))

print("Venta promedio:", round(venta_promedio, 2))

print("Cantidad total de productos vendidos:", round(cantidad_productos, 0))

print("Satisfacción promedio:", round(satisfaccion_promedio, 2))

# ==========================================
# 15. PRODUCTO MÁS VENDIDO
# ==========================================

ventas_producto = (
    df.groupby("producto")["cantidad"]
    .sum()
    .sort_values(ascending=False)
)	# Agrupa el DataFrame por producto, suma las cantidades de cada uno y ordena de mayor a menor

print("\n========== PRODUCTOS MÁS VENDIDOS ==========")

print(ventas_producto)

print("\nProducto más vendido:", ventas_producto.index[0])	# Accede al nombre del producto que quedó primero (el más vendido)

print("Unidades vendidas:", ventas_producto.iloc[0])	# Accede al valor numérico (unidades vendidas) del producto en la primera posición

# ==========================================
# 16. CATEGORÍA CON MAYORES INGRESOS
# ==========================================

ventas_categoria = (
    df.groupby("categoria")["total"]
    .sum()
    .sort_values(ascending=False)
)	# Este es el mismo concepto, pero agrupando por categoria y sumando el total (ingresos). Ordena de mayor a menor

print("\n========== VENTAS POR CATEGORÍA ==========")

print(ventas_categoria)

print("\nCategoría con mayores ingresos:", ventas_categoria.index[0])

print("Ingresos:", round(ventas_categoria.iloc[0], 2))

# ==========================================
# 17. VENTAS POR MES
# ==========================================

ventas_mes = (
    df.groupby("año_mes")["total"]
    .sum()
    .sort_index()
)	# Agrupa por año_mes y suma los ingresos. .sort_index() ordena cronológicamente (por nombre del índice, que es "YYYY-MM")

print("\n========== VENTAS POR MES ==========")

print(ventas_mes)

# ==========================================
# 18. MÉTODOS DE PAGO
# ==========================================

metodos_pago = (df["metodo_pago"].value_counts())	# Cuenta cuántas veces aparece cada método de pago. value_counts() ya ordena de mayor a menor frecuencia

print("\n========== MÉTODOS DE PAGO ==========")

print(metodos_pago)

# ==========================================
# 19. CLIENTES FRECUENTES
# ==========================================

clientes = (df["cliente_frecuente"].value_counts())	# Cuenta cuántos registros hay de cada tipo de cliente (ej: "sí" vs "no")

print("\n========== CLIENTES FRECUENTES ==========")

print(clientes)

# ==========================================
# 20. COMPROBAR DATASET LIMPIO
# ==========================================

print("\n========== DATASET LIMPIO ==========")

print(df.head())	# Muestra las primeras 5 filas del DataFrame ya limpio

print("\nDatos faltantes después de limpiar:")

print(df.isnull().sum())	# Verifica que no queden valores nulos después de toda la limpieza

print("\nCantidad final de filas:", len(df))	# len(df) da el número de filas
print("\nCantidad final de columnas:", len(df.columns))	# len(df.columns) el número de columnas del dataset limpio final

# ==========================================
# 21. GUARDAR DATASET LIMPIO
# ==========================================

df.to_csv("supermercado_limpio.csv", index=False, encoding="utf-8-sig")	# Guarda el DataFrame limpio como un nuevo archivo CSV. index=False evita que pandas agregue una columna extra con el índice numérico. encoding="utf-8-sig" es compatible con Excel (incluye el BOM para que no haya problemas con tildes)

print("\n========== PROCESO TERMINADO ==========")

print("Archivo creado: supermercado_limpio.csv")	# Mensaje final confirmando que el proceso terminó y el archivo fue creado

# En resumen, el archivo es un pipeline completo de limpieza y análisis exploratorio de datos: carga el CSV crudo, lo limpia (nulos, tipos de datos, valores inválidos, duplicados), lo enriquece con columnas nuevas, calcula métricas básicas y lo guarda ya depurado