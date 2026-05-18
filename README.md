# Modelo de Crecimiento Poblacional con Recursos Limitados

**Proyecto Ecuaciones Diferenciales**  


---

## Descripción

Este proyecto analiza el comportamiento de una población bajo restricciones de recursos mediante dos modelos matemáticos formulados como Ecuaciones Diferenciales Ordinarias (EDO):

- **Modelo exponencial** (Malthus, 1798): crecimiento sin límite, `dP/dt = rP`
- **Modelo logístico** (Verhulst, 1838): crecimiento con capacidad de carga, `dP/dt = rP(1 - P/K)`

El programa resuelve ambos modelos de forma numérica (RK45) y analítica, los compara, analiza la estabilidad de los puntos de equilibrio y genera cuatro gráficas científicas con interpretación automática de resultados.

---

## Requisitos

- Python 3.8 o superior
- NumPy
- SciPy
- Matplotlib

Instalar dependencias con:

```bash
pip install numpy scipy matplotlib
```

---

## Uso

```bash
python modelo_poblacional.py
```

Al ejecutar, el programa solicita tres parámetros. Presionar Enter en cada uno usa los valores por defecto (escenario: población de conejos en un ecosistema):

```
Tasa de crecimiento r  [default = 0.4]
Capacidad de carga K   [default = 1000]
Población inicial P0   [default = 50]
```

El programa valida los parámetros antes de continuar. Si alguno es inválido (por ejemplo `K ≤ 0` o `P0 > K`), lo indica y vuelve a pedirlos.

---

## Parámetros del modelo

| Parámetro | Símbolo | Descripción | Restricción |
|-----------|---------|-------------|-------------|
| Tasa de crecimiento intrínseca | `r` | Rapidez de crecimiento en condiciones ideales | `r > 0` |
| Capacidad de carga | `K` | Máximo de individuos que el entorno puede sostener | `K > 0` |
| Población inicial | `P0` | Tamaño de la población en `t = 0` | `0 < P0 ≤ K` |

---

## Modelos matemáticos

### Modelo exponencial

```
dP/dt = r · P

Solución analítica:  P(t) = P₀ · e^(r·t)
```

Supone recursos ilimitados. La población crece indefinidamente, lo cual es biológicamente irreal.

### Modelo logístico

```
dP/dt = r · P · (1 - P/K)

Solución analítica:  P(t) = K / (1 + A · e^(-r·t))
                     donde A = (K - P₀) / P₀
```

Incorpora la limitación de recursos. La población crece rápido al inicio y se estabiliza en `K`.

### Puntos de equilibrio

Haciendo `dP/dt = 0` en el modelo logístico:

| Equilibrio | Valor | Tipo |
|------------|-------|------|
| `P* = 0` | Extinción | **Inestable** — cualquier P > 0 se aleja de cero |
| `P* = K` | Capacidad de carga | **Estable** — todas las trayectorias convergen aquí |

---

## Salida del programa

### Consola

El programa imprime en orden:

1. **Tabla comparativa** — valores de P(t) logístico, exponencial y analítico en t = 0, 5, 10, 15, 20, 30, 40, 50, 60, junto con el error absoluto numérico en cada punto.
2. **Análisis de resultados** — tiempo para alcanzar 50% y 90% de K, punto de inflexión, tasa máxima de crecimiento, error máximo del método RK45 e interpretación de las tres fases de la curva.
3. **Resumen final** — métricas consolidadas y archivos generados.

### Gráficas (archivos PNG)

| Archivo | Contenido |
|---------|-----------|
| `grafica1_exponencial_vs_logistico.png` | Comparación directa de ambos modelos y sus tasas `dP/dt` |
| `grafica2_analitica_vs_numerica.png` | Solución exacta vs RK45, con panel de error absoluto |
| `grafica3_variacion_parametros.png` | Efecto individual de r, K y P₀ sobre la curva |
| `grafica4_estabilidad.png` | Campo de dirección, trayectorias y retrato de fase |

---

## Estructura del código

```
modelo_poblacional.py
│
├── Sección 1 — Validaciones
│     validar_parametros(r, K, P0)
│
├── Sección 2 — Soluciones analíticas
│     solucion_analitica_logistica(t, r, K, P0)
│     solucion_analitica_exponencial(t, r, P0)
│
├── Sección 3 — Modelos numéricos (EDO)
│     edo_logistica(t, P, r, K)
│     edo_exponencial(t, P, r)
│     resolver_logistico(r, K, P0, ...)
│     resolver_exponencial(r, P0, ...)
│
├── Sección 4 — Error numérico
│     calcular_error(t_num, P_num, r, K, P0)
│
├── Sección 5 — Métricas
│     calcular_metricas(t, P, K)
│
├── Sección 6 — Tabla de resultados
│     imprimir_tabla(...)
│
├── Sección 7 — Interpretación automática
│     imprimir_interpretacion(...)
│
├── Sección 8 — Gráficas
│     grafica_1_exponencial_vs_logistico(r, K, P0)
│     grafica_2_analitica_vs_numerica(r, K, P0)
│     grafica_3_variacion_parametros(r, K, P0)
│     grafica_4_estabilidad(r, K, P0)
│
├── Sección 9 — Entrada de parámetros
│     obtener_parametros()
│
└── main()
```

---

## Método numérico utilizado

SciPy resuelve las EDOs con **Runge-Kutta de orden 4-5 (RK45)**, un método adaptativo que estima el error en cada paso y ajusta automáticamente el tamaño del intervalo para mantener la precisión dentro de las tolerancias `rtol=1e-8` y `atol=1e-10`.

Con los parámetros por defecto, el error máximo absoluto frente a la solución analítica es del orden de `10⁻⁵`, lo que confirma la alta precisión del método.

---

## Librerías

| Librería | Uso en el proyecto |
|----------|--------------------|
| `NumPy` | Vectores de tiempo, operaciones matemáticas, derivadas numéricas |
| `SciPy` | Resolución numérica de EDOs (`solve_ivp`, método RK45) |
| `Matplotlib` | Generación de las cuatro gráficas científicas |

---

## Referencias

- Malthus, T. R. (1798). *An Essay on the Principle of Population*.
- Verhulst, P. F. (1838). *Notice sur la loi que la population suit dans son accroissement*. Correspondance Mathématique et Physique.
- Khan Academy. *Modelos de crecimiento poblacional: Logístico y Exponencial*. https://es.khanacademy.org
- SciPy Community. *solve_ivp documentation*. https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html
- NumPy Developers. *NumPy fundamentals*. https://numpy.org/doc/stable
- Hunter, J. & Matplotlib Development Team. *Pyplot tutorial*. https://matplotlib.org