"""
================================================================================
MODELO DE CRECIMIENTO POBLACIONAL CON RECURSOS LIMITADOS
Universidad San Buenaventura — Proyecto Ecuaciones Diferenciales
================================================================================

Autores : Juan Jose Quintero, Jeronimo Posada, Samuel Ariza
Profesor: Carlos Alberto Marquez Fernandez
Fecha   : Abril 2026

Descripción:
    Este programa analiza y compara el crecimiento poblacional mediante dos
    modelos matemáticos representados como Ecuaciones Diferenciales Ordinarias:

    1. Modelo Exponencial (Malthus, 1798):
          dP/dt = r * P
       Solución analítica: P(t) = P0 * e^(r*t)

    2. Modelo Logístico (Verhulst, 1838):
          dP/dt = r * P * (1 - P/K)
       Solución analítica: P(t) = K / (1 + A * e^(-r*t))
       donde A = (K - P0) / P0

    Librerías utilizadas:
        - NumPy  : manejo de vectores y operaciones matemáticas
        - SciPy  : resolución numérica de EDOs (método RK45)
        - Matplotlib : visualización gráfica de resultados

================================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.integrate import solve_ivp
import warnings
warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN GLOBAL DE ESTILO
# ──────────────────────────────────────────────────────────────────────────────

plt.rcParams.update({
    'figure.facecolor': '#0f1117',
    'axes.facecolor':   '#1a1d27',
    'axes.edgecolor':   '#3a3d4d',
    'axes.labelcolor':  '#c8ccd8',
    'axes.titlesize':   13,
    'axes.labelsize':   11,
    'xtick.color':      '#8890a4',
    'ytick.color':      '#8890a4',
    'text.color':       '#c8ccd8',
    'grid.color':       '#2a2d3d',
    'grid.linewidth':   0.7,
    'legend.facecolor': '#1a1d27',
    'legend.edgecolor': '#3a3d4d',
    'legend.fontsize':  9,
    'font.family':      'monospace',
})

COLORES = {
    'logistico':   '#4fc3f7',   # azul claro
    'exponencial': '#ff7043',   # naranja
    'analitica':   '#a5d6a7',   # verde claro
    'K':           '#ffd54f',   # amarillo
    'r1':          '#4fc3f7',
    'r2':          '#81d4fa',
    'r3':          '#e1f5fe',
    'K1':          '#ef9a9a',
    'K2':          '#f48fb1',
    'K3':          '#ce93d8',
    'P1':          '#a5d6a7',
    'P2':          '#80cbc4',
    'P3':          '#4db6ac',
    'estable':     '#66bb6a',
    'inestable':   '#ef5350',
    'error':       '#ff8a65',
}

# ──────────────────────────────────────────────────────────────────────────────
# SECCIÓN 1: VALIDACIONES
# ──────────────────────────────────────────────────────────────────────────────

def validar_parametros(r, K, P0, nombre=""):
    """
    Verifica que los parámetros del modelo sean matemáticamente válidos.

    Parámetros:
        r  (float): tasa de crecimiento intrínseca. Debe ser > 0.
        K  (float): capacidad de carga del entorno. Debe ser > 0.
        P0 (float): población inicial. Debe ser > 0 y <= K.
        nombre (str): identificador del escenario para mensajes de error.

    Retorna:
        bool: True si los parámetros son válidos, False si no.
    """
    errores = []

    if r <= 0:
        errores.append(f"  r = {r} → La tasa de crecimiento debe ser r > 0")
    if K <= 0:
        errores.append(f"  K = {K} → La capacidad de carga debe ser K > 0")
    if P0 <= 0:
        errores.append(f"  P0 = {P0} → La población inicial debe ser P0 > 0")
    if P0 > K:
        errores.append(f"  P0 = {P0} > K = {K} → La población inicial no puede superar K")

    if errores:
        print(f"\n  [ERROR] Parámetros inválidos {f'en {nombre}' if nombre else ''}:")
        for e in errores:
            print(e)
        return False
    return True


# ──────────────────────────────────────────────────────────────────────────────
# SECCIÓN 2: SOLUCIONES ANALÍTICAS
# ──────────────────────────────────────────────────────────────────────────────

def solucion_analitica_logistica(t, r, K, P0):
    """
    Solución exacta del modelo logístico, obtenida por separación de variables:

        dP/dt = r*P*(1 - P/K)

    Separando: dP / [P*(1-P/K)] = r*dt
    Integrando por fracciones parciales:
        P(t) = K / (1 + A * e^(-r*t))
        donde A = (K - P0) / P0

    Parámetros:
        t  : vector de tiempos (numpy array)
        r  : tasa de crecimiento
        K  : capacidad de carga
        P0 : población inicial

    Retorna:
        P(t): población en cada instante t (numpy array)
    """
    A = (K - P0) / P0
    return K / (1 + A * np.exp(-r * t))


def solucion_analitica_exponencial(t, r, P0):
    """
    Solución exacta del modelo exponencial:

        dP/dt = r*P  →  P(t) = P0 * e^(r*t)

    Parámetros:
        t  : vector de tiempos (numpy array)
        r  : tasa de crecimiento
        P0 : población inicial

    Retorna:
        P(t): población en cada instante t (numpy array)
    """
    return P0 * np.exp(r * t)


# ──────────────────────────────────────────────────────────────────────────────
# SECCIÓN 3: MODELOS NUMÉRICOS (EDO)
# ──────────────────────────────────────────────────────────────────────────────

def edo_logistica(t, P, r, K):
    """
    Define la EDO del modelo logístico: dP/dt = r*P*(1 - P/K)

    El método numérico utilizado por solve_ivp es RK45 (Runge-Kutta de orden
    4-5), que estima el error en cada paso y ajusta el tamaño del intervalo
    para mantener la precisión dentro de la tolerancia especificada.

    Parámetros:
        t : tiempo actual (requerido por solve_ivp, aunque no aparezca en la EDO)
        P : población actual
        r : tasa de crecimiento
        K : capacidad de carga

    Retorna:
        dP/dt: tasa de cambio de la población
    """
    return r * P * (1 - P / K)


def edo_exponencial(t, P, r):
    """
    Define la EDO del modelo exponencial: dP/dt = r*P

    Parámetros:
        t : tiempo actual
        P : población actual
        r : tasa de crecimiento

    Retorna:
        dP/dt: tasa de cambio de la población
    """
    return r * P


def resolver_logistico(r, K, P0, t_inicio=0, t_final=60, n_puntos=600):
    """
    Resuelve numéricamente la EDO logística usando SciPy (método RK45).

    Parámetros:
        r, K, P0   : parámetros del modelo
        t_inicio   : tiempo inicial
        t_final    : tiempo final de simulación
        n_puntos   : cantidad de puntos de evaluación

    Retorna:
        t : vector de tiempos
        P : vector de población (solución numérica)
    """
    t_eval = np.linspace(t_inicio, t_final, n_puntos)
    sol = solve_ivp(
        edo_logistica,
        [t_inicio, t_final],
        [P0],
        args=(r, K),
        t_eval=t_eval,
        method='RK45',
        rtol=1e-8,
        atol=1e-10
    )
    return sol.t, sol.y[0]


def resolver_exponencial(r, P0, t_inicio=0, t_final=60, n_puntos=600):
    """
    Resuelve numéricamente la EDO exponencial usando SciPy (método RK45).

    Parámetros:
        r, P0      : parámetros del modelo
        t_inicio   : tiempo inicial
        t_final    : tiempo final de simulación
        n_puntos   : cantidad de puntos de evaluación

    Retorna:
        t : vector de tiempos
        P : vector de población (solución numérica)
    """
    t_eval = np.linspace(t_inicio, t_final, n_puntos)
    sol = solve_ivp(
        edo_exponencial,
        [t_inicio, t_final],
        [P0],
        args=(r,),
        t_eval=t_eval,
        method='RK45',
        rtol=1e-8,
        atol=1e-10
    )
    return sol.t, sol.y[0]


# ──────────────────────────────────────────────────────────────────────────────
# SECCIÓN 4: ANÁLISIS DE ERROR NUMÉRICO
# ──────────────────────────────────────────────────────────────────────────────

def calcular_error(t_num, P_num, r, K, P0):
    """
    Calcula el error absoluto entre la solución numérica y la analítica.

    Error = | P_numérica(t) - P_analítica(t) |

    Esto permite cuantificar la precisión del método RK45 frente a la
    solución exacta obtenida por separación de variables.

    Parámetros:
        t_num : vector de tiempos de la solución numérica
        P_num : vector de población numérica
        r, K, P0 : parámetros del modelo

    Retorna:
        error : vector de errores absolutos en cada instante
    """
    P_analitica = solucion_analitica_logistica(t_num, r, K, P0)
    return np.abs(P_num - P_analitica)


# ──────────────────────────────────────────────────────────────────────────────
# SECCIÓN 5: CÁLCULO DE MÉTRICAS
# ──────────────────────────────────────────────────────────────────────────────

def calcular_metricas(t, P, K):
    """
    Extrae métricas clave del comportamiento de la curva logística.

    Métricas calculadas:
        - Tiempo para alcanzar el 50% de K (semipoblación)
        - Tiempo para alcanzar el 90% de K (estabilización práctica)
        - Punto de inflexión: donde dP/dt es máxima → P = K/2
        - Tasa máxima de crecimiento en el punto de inflexión

    Parámetros:
        t : vector de tiempos
        P : vector de población
        K : capacidad de carga

    Retorna:
        dict con las métricas calculadas
    """
    # Tiempo en alcanzar 50% y 90% de K
    idx_50 = np.argmin(np.abs(P - 0.50 * K))
    idx_90 = np.argmin(np.abs(P - 0.90 * K))

    t_50 = t[idx_50]
    t_90 = t[idx_90]

    # Tasa de cambio (derivada numérica)
    dP = np.gradient(P, t)
    idx_max_tasa = np.argmax(dP)
    tasa_max = dP[idx_max_tasa]
    t_inflexion = t[idx_max_tasa]
    P_inflexion = P[idx_max_tasa]

    return {
        't_50pct': t_50,
        't_90pct': t_90,
        'tasa_max': tasa_max,
        't_inflexion': t_inflexion,
        'P_inflexion': P_inflexion,
        'P_final': P[-1]
    }


# ──────────────────────────────────────────────────────────────────────────────
# SECCIÓN 6: TABLA DE RESULTADOS
# ──────────────────────────────────────────────────────────────────────────────

def imprimir_tabla(t, P_log, P_exp, P_analitica, r, K, P0):
    """
    Imprime una tabla comparativa con los valores de cada modelo
    en intervalos de tiempo seleccionados.

    Columnas:
        Tiempo | P Logística (numérica) | P Exponencial | P Logística (analítica) | Error
    """
    tiempos_tabla = [0, 5, 10, 15, 20, 30, 40, 50, 60]
    ancho = 85

    print("\n" + "═" * ancho)
    print(f"  TABLA COMPARATIVA DE RESULTADOS")
    print(f"  Parámetros: r={r} | K={K} | P0={P0}")
    print("═" * ancho)
    print(f"  {'Tiempo':>6} | {'Logístico (num)':>16} | {'Exponencial':>12} | "
          f"{'Logístico (ana)':>16} | {'Error':>12}")
    print("─" * ancho)

    for t_val in tiempos_tabla:
        idx = np.argmin(np.abs(t - t_val))

        P_l = P_log[idx]
        P_e = P_exp[idx] if P_exp[idx] < 1e12 else float('inf')
        P_a = P_analitica[idx]
        err = abs(P_l - P_a)

        P_e_str = f"{P_e:>12.2f}" if P_e < 1e9 else f"{'→ ∞':>12}"

        print(f"  {t_val:>6} | {P_l:>16.4f} | {P_e_str} | {P_a:>16.4f} | {err:>12.2e}")

    print("═" * ancho)


# ──────────────────────────────────────────────────────────────────────────────
# SECCIÓN 7: INTERPRETACIÓN AUTOMÁTICA
# ──────────────────────────────────────────────────────────────────────────────

def imprimir_interpretacion(metricas, r, K, P0, error_max):
    """
    Imprime conclusiones científicas derivadas del análisis numérico.
    Traduce los números en interpretación biológica y matemática.
    """
    ancho = 70
    print("\n" + "═" * ancho)
    print("  ANÁLISIS DE RESULTADOS")
    print("═" * ancho)

    print(f"\n  PARÁMETROS DEL MODELO:")
    print(f"    r  = {r}   → Tasa de crecimiento intrínseca")
    print(f"    K  = {K}  → Capacidad de carga del entorno")
    print(f"    P0 = {P0}   → Población inicial")

    print(f"\n  COMPORTAMIENTO DE LA CURVA LOGÍSTICA:")
    print(f"    · La población alcanza el 50% de K en t ≈ {metricas['t_50pct']:.1f}")
    print(f"    · La población alcanza el 90% de K en t ≈ {metricas['t_90pct']:.1f}")
    print(f"    · El punto de inflexión ocurre en t ≈ {metricas['t_inflexion']:.1f}")
    print(f"      (P ≈ {metricas['P_inflexion']:.1f} ≈ K/2, donde el crecimiento es máximo)")
    print(f"    · Tasa máxima de crecimiento: {metricas['tasa_max']:.2f} ind/unidad_tiempo")
    print(f"    · Población al final de la simulación: {metricas['P_final']:.2f}")

    print(f"\n  PRECISIÓN NUMÉRICA (RK45 vs solución analítica):")
    print(f"    · Error máximo absoluto: {error_max:.2e}")
    if error_max < 1e-4:
        print(f"    · Conclusión: El método numérico es altamente preciso.")
    else:
        print(f"    · Conclusión: Existe discrepancia significativa; revisar tolerancias.")

    print(f"\n  INTERPRETACIÓN BIOLÓGICA:")
    print(f"    · Fase 1 (crecimiento acelerado): cuando P << K, los recursos")
    print(f"      son abundantes y la población crece casi exponencialmente.")
    print(f"    · Fase 2 (desaceleración): cuando P se acerca a K/2, la")
    print(f"      competencia por recursos reduce la tasa de crecimiento.")
    print(f"    · Fase 3 (saturación): la población se estabiliza en P = K.")
    print(f"      El término (1 - P/K) → 0, frenando el crecimiento.")

    print(f"\n  PUNTOS DE EQUILIBRIO:")
    print(f"    · P* = 0   → Equilibrio INESTABLE (cualquier perturbación aleja la")
    print(f"                 población de cero y crece hacia K)")
    print(f"    · P* = K = {K}  → Equilibrio ESTABLE (cualquier perturbación regresa")
    print(f"                 la población hacia K)")
    print("═" * ancho)


# ──────────────────────────────────────────────────────────────────────────────
# SECCIÓN 8: GRÁFICAS
# ──────────────────────────────────────────────────────────────────────────────

def grafica_1_exponencial_vs_logistico(r, K, P0):
    """
    Gráfica 1: Comparación directa entre el modelo exponencial y logístico.

    Muestra por qué el modelo logístico es más realista:
        - El exponencial crece sin límite (irreal con recursos finitos)
        - El logístico se estabiliza en K (comportamiento real observado)
    """
    if not validar_parametros(r, K, P0, "Gráfica 1"):
        return

    t = np.linspace(0, 50, 600)

    # Soluciones numéricas
    t_log, P_log = resolver_logistico(r, K, P0, t_final=50)
    t_exp, P_exp = resolver_exponencial(r, P0, t_final=50)

    # Soluciones analíticas
    P_log_ana = solucion_analitica_logistica(t, r, K, P0)
    P_exp_ana = solucion_analitica_exponencial(t, r, P0)

    # Limitar exponencial para que no tape la gráfica
    P_exp_plot  = np.clip(P_exp, 0, K * 3)
    P_exp_aplot = np.clip(P_exp_ana, 0, K * 3)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle(
        'GRÁFICA 1 — Exponencial vs Logístico\n'
        f'Parámetros: r={r}, K={K}, P₀={P0}',
        fontsize=14, fontweight='bold', color='#e8ecf4', y=1.01
    )

    # — Panel izquierdo: comparación de modelos —
    ax = axes[0]
    ax.plot(t_log, P_log,       color=COLORES['logistico'],   lw=2.5,
            label='Logístico (numérico)')
    ax.plot(t,     P_log_ana,   color=COLORES['analitica'],   lw=1.5,
            ls='--', label='Logístico (analítico)')
    ax.plot(t_exp, P_exp_plot,  color=COLORES['exponencial'], lw=2.5,
            label='Exponencial (numérico)')
    ax.axhline(K, color=COLORES['K'], lw=1.5, ls=':', label=f'Capacidad de carga K={K}')

    ax.set_title('Comparación de modelos')
    ax.set_xlabel('Tiempo (meses)')
    ax.set_ylabel('Población (individuos)')
    ax.legend()
    ax.grid(True, alpha=0.4)
    ax.set_ylim(0, K * 3.2)

    # Anotaciones
    ax.annotate(f'K = {K}',
                xy=(48, K), xytext=(35, K * 1.12),
                color=COLORES['K'], fontsize=9,
                arrowprops=dict(arrowstyle='->', color=COLORES['K'], lw=1.2))
    ax.annotate('Exponencial\n→ crecimiento\nsin límite',
                xy=(40, P_exp_plot[-200]), xytext=(28, K * 2.5),
                color=COLORES['exponencial'], fontsize=8,
                arrowprops=dict(arrowstyle='->', color=COLORES['exponencial'], lw=1.2))

    # — Panel derecho: tasa de cambio dP/dt —
    ax2 = axes[1]
    dP_log = np.gradient(P_log, t_log)
    dP_exp = np.gradient(P_exp_plot, t_exp)

    ax2.plot(t_log, dP_log, color=COLORES['logistico'],   lw=2.5,
             label='dP/dt Logístico')
    ax2.plot(t_exp, dP_exp, color=COLORES['exponencial'], lw=2.5,
             label='dP/dt Exponencial')

    ax2.axhline(0, color='#4a4d5d', lw=1)
    ax2.set_title('Tasa de cambio de la población (dP/dt)')
    ax2.set_xlabel('Tiempo (meses)')
    ax2.set_ylabel('dP/dt (individuos/mes)')
    ax2.legend()
    ax2.grid(True, alpha=0.4)

    # Anotar punto de inflexión
    idx_max = np.argmax(dP_log)
    ax2.annotate(f'Máxima tasa\nt ≈ {t_log[idx_max]:.1f}',
                 xy=(t_log[idx_max], dP_log[idx_max]),
                 xytext=(t_log[idx_max] + 5, dP_log[idx_max] * 0.85),
                 color='#ffffff', fontsize=8,
                 arrowprops=dict(arrowstyle='->', color='#ffffff', lw=1))

    plt.tight_layout()
    plt.savefig('grafica1_exponencial_vs_logistico.png', dpi=150,
                bbox_inches='tight', facecolor='#0f1117')
    plt.show()
    print("\n  [OK] Gráfica 1 guardada: grafica1_exponencial_vs_logistico.png")


def grafica_2_analitica_vs_numerica(r, K, P0):
    """
    Gráfica 2: Comparación entre solución analítica y numérica (RK45).

    Propósito: demostrar que el método numérico aproxima con alta precisión
    a la solución exacta obtenida por separación de variables.
    """
    if not validar_parametros(r, K, P0, "Gráfica 2"):
        return

    t = np.linspace(0, 60, 600)
    t_num, P_num = resolver_logistico(r, K, P0, t_final=60)
    P_ana        = solucion_analitica_logistica(t, r, K, P0)
    P_num_ana    = solucion_analitica_logistica(t_num, r, K, P0)
    error        = np.abs(P_num - P_num_ana)
    error_max    = np.max(error)

    fig, axes = plt.subplots(2, 1, figsize=(12, 9),
                             gridspec_kw={'height_ratios': [3, 1]})
    fig.suptitle(
        'GRÁFICA 2 — Solución Analítica vs Numérica (RK45)\n'
        f'Parámetros: r={r}, K={K}, P₀={P0}',
        fontsize=14, fontweight='bold', color='#e8ecf4'
    )

    # — Panel superior: curvas —
    ax = axes[0]
    ax.plot(t,     P_ana, color=COLORES['analitica'],  lw=3,
            label='Analítica: P(t) = K / (1 + A·e^{−rt})', zorder=3)
    ax.plot(t_num, P_num, color=COLORES['logistico'],  lw=1.8,
            ls='--', label='Numérica (RK45)', zorder=2)
    ax.axhline(K, color=COLORES['K'], lw=1.3, ls=':', label=f'K = {K}')
    ax.axhline(0, color='#4a4d5d',   lw=0.8)

    # Marcar punto de inflexión en K/2
    t_infl = t[np.argmin(np.abs(P_ana - K / 2))]
    ax.axvline(t_infl, color='#9c88ff', lw=1, ls='--', alpha=0.7)
    ax.annotate(f'Inflexión\nP = K/2\nt ≈ {t_infl:.1f}',
                xy=(t_infl, K / 2),
                xytext=(t_infl + 4, K * 0.35),
                color='#9c88ff', fontsize=8,
                arrowprops=dict(arrowstyle='->', color='#9c88ff', lw=1))

    ax.set_ylabel('Población (individuos)')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.4)
    ax.set_ylim(-30, K * 1.15)

    # — Panel inferior: error absoluto —
    ax2 = axes[1]
    ax2.fill_between(t_num, error, alpha=0.4, color=COLORES['error'])
    ax2.plot(t_num, error, color=COLORES['error'], lw=1.5)
    ax2.axhline(error_max, color='#ffcc02', lw=1, ls='--',
                label=f'Error máx = {error_max:.2e}')
    ax2.set_xlabel('Tiempo (meses)')
    ax2.set_ylabel('Error absoluto')
    ax2.set_title(f'Error numérico | Error máximo: {error_max:.2e}', fontsize=10)
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.4)

    plt.tight_layout()
    plt.savefig('grafica2_analitica_vs_numerica.png', dpi=150,
                bbox_inches='tight', facecolor='#0f1117')
    plt.show()
    print(f"\n  [OK] Gráfica 2 guardada: grafica2_analitica_vs_numerica.png")
    return error_max


def grafica_3_variacion_parametros(r, K, P0):
    """
    Gráfica 3: Análisis comparativo de escenarios con distintos parámetros.

    Demuestra el efecto individual de cada parámetro:
        - Variando r: ¿qué tan rápido se llega a K?
        - Variando K: ¿cuál es el nivel de estabilización?
        - Variando P0: ¿cómo afecta la condición inicial?

    Esta gráfica valida directamente las hipótesis del proyecto.
    """
    t = np.linspace(0, 60, 600)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(
        'GRÁFICA 3 — Análisis de Sensibilidad de Parámetros\n'
        '(Cómo cada parámetro afecta el comportamiento de la población)',
        fontsize=14, fontweight='bold', color='#e8ecf4'
    )

    # — Panel 1: variación de r —
    ax = axes[0]
    tasas = [0.1, 0.3, 0.6]
    colores_r = [COLORES['r1'], COLORES['r2'], COLORES['r3']]

    for i, ri in enumerate(tasas):
        P = solucion_analitica_logistica(t, ri, K, P0)
        ax.plot(t, P, color=colores_r[i], lw=2.5, label=f'r = {ri}')

    ax.axhline(K, color=COLORES['K'], lw=1.3, ls=':', label=f'K = {K}')
    ax.set_title('Variación de la tasa de crecimiento (r)\nK y P₀ fijos')
    ax.set_xlabel('Tiempo (meses)')
    ax.set_ylabel('Población (individuos)')
    ax.legend()
    ax.grid(True, alpha=0.4)
    ax.set_ylim(0, K * 1.15)
    ax.annotate('Mayor r → llega\namtes a K',
                xy=(15, K * 0.95), color='#e0e0e0', fontsize=8)

    # — Panel 2: variación de K —
    ax2 = axes[1]
    capacidades = [500, 1000, 2000]
    colores_K   = [COLORES['K1'], COLORES['K2'], COLORES['K3']]

    for i, Ki in enumerate(capacidades):
        P = solucion_analitica_logistica(t, r, Ki, P0)
        ax2.plot(t, P, color=colores_K[i], lw=2.5, label=f'K = {Ki}')
        ax2.axhline(Ki, color=colores_K[i], lw=0.8, ls=':')

    ax2.set_title('Variación de la capacidad de carga (K)\nr y P₀ fijos')
    ax2.set_xlabel('Tiempo (meses)')
    ax2.set_ylabel('Población (individuos)')
    ax2.legend()
    ax2.grid(True, alpha=0.4)
    ax2.annotate('Mayor K → mayor\nnivel de estabilización',
                 xy=(35, 1700), color='#e0e0e0', fontsize=8)

    # — Panel 3: variación de P0 —
    ax3 = axes[2]
    iniciales = [50, 200, 800]
    colores_P = [COLORES['P1'], COLORES['P2'], COLORES['P3']]

    for i, Pi in enumerate(iniciales):
        P = solucion_analitica_logistica(t, r, K, Pi)
        ax3.plot(t, P, color=colores_P[i], lw=2.5, label=f'P₀ = {Pi}')

    ax3.axhline(K, color=COLORES['K'], lw=1.3, ls=':', label=f'K = {K}')
    ax3.set_title('Variación de la población inicial (P₀)\nr y K fijos')
    ax3.set_xlabel('Tiempo (meses)')
    ax3.set_ylabel('Población (individuos)')
    ax3.legend()
    ax3.grid(True, alpha=0.4)
    ax3.set_ylim(0, K * 1.15)
    ax3.annotate('Todas convergen\nhacia K = 1000',
                 xy=(45, K * 0.88), color='#e0e0e0', fontsize=8)

    plt.tight_layout()
    plt.savefig('grafica3_variacion_parametros.png', dpi=150,
                bbox_inches='tight', facecolor='#0f1117')
    plt.show()
    print("\n  [OK] Gráfica 3 guardada: grafica3_variacion_parametros.png")


def grafica_4_estabilidad(r, K, P0):
    """
    Gráfica 4: Análisis de estabilidad — campo de dirección y puntos de equilibrio.

    Puntos de equilibrio de dP/dt = r*P*(1 - P/K):
        Haciendo dP/dt = 0:
            P* = 0   → equilibrio INESTABLE
            P* = K   → equilibrio ESTABLE

    El campo de dirección muestra hacia dónde "empuja" la EDO desde cada
    condición inicial, evidenciando la naturaleza de cada equilibrio.
    """
    if not validar_parametros(r, K, P0, "Gráfica 4"):
        return

    t     = np.linspace(0, 60, 600)
    t_arr = np.linspace(0, 55, 12)
    P_arr = np.linspace(-50, K * 1.25, 20)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle(
        'GRÁFICA 4 — Análisis de Estabilidad y Puntos de Equilibrio\n'
        f'Parámetros: r={r}, K={K}',
        fontsize=14, fontweight='bold', color='#e8ecf4'
    )

    # — Panel izquierdo: campo de dirección —
    ax = axes[0]

    T_mesh, P_mesh = np.meshgrid(t_arr, P_arr)
    dP_mesh = r * P_mesh * (1 - P_mesh / K)
    dT_mesh = np.ones_like(dP_mesh)

    # Normalizar vectores para visualización uniforme
    norma = np.sqrt(dT_mesh**2 + dP_mesh**2)
    norma[norma == 0] = 1
    ax.quiver(T_mesh, P_mesh, dT_mesh / norma, dP_mesh / norma,
              alpha=0.55, color='#5c6bc0', scale=22, width=0.003)

    # Trayectorias con distintos P0
    condiciones = [20, 100, 300, 600, 900, 1100, 1250]
    for p_ini in condiciones:
        if p_ini <= 0:
            continue
        P_curve = solucion_analitica_logistica(t, r, K, p_ini)
        color = COLORES['estable'] if p_ini < K else COLORES['K1']
        ax.plot(t, P_curve, color=color, lw=1.8, alpha=0.85)

    # Equilibrios
    ax.axhline(K, color=COLORES['estable'],   lw=2.5, ls='--',
               label=f'P* = K = {K}  (ESTABLE)')
    ax.axhline(0, color=COLORES['inestable'], lw=2.5, ls='--',
               label='P* = 0  (INESTABLE)')

    ax.scatter([0], [0], color=COLORES['inestable'], s=80, zorder=5,
               marker='o', edgecolors='white', linewidths=0.8)
    ax.scatter([0], [K], color=COLORES['estable'],   s=80, zorder=5,
               marker='o', edgecolors='white', linewidths=0.8)

    ax.annotate('Equilibrio ESTABLE\nTodas las curvas convergen aquí',
                xy=(5, K), xytext=(15, K * 1.1),
                color=COLORES['estable'], fontsize=8,
                arrowprops=dict(arrowstyle='->', color=COLORES['estable'], lw=1.2))
    ax.annotate('Equilibrio INESTABLE\nCualquier P>0 se aleja de aquí',
                xy=(5, 0), xytext=(15, -K * 0.22),
                color=COLORES['inestable'], fontsize=8,
                arrowprops=dict(arrowstyle='->', color=COLORES['inestable'], lw=1.2))

    ax.set_title('Campo de dirección y trayectorias')
    ax.set_xlabel('Tiempo (meses)')
    ax.set_ylabel('Población (individuos)')
    ax.legend(loc='center right', fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-K * 0.15, K * 1.4)
    ax.set_xlim(0, 58)

    # — Panel derecho: retrato de fase dP/dt vs P —
    ax2 = axes[1]
    P_fase = np.linspace(-50, K * 1.3, 400)
    dP_fase = r * P_fase * (1 - P_fase / K)

    ax2.plot(P_fase, dP_fase, color=COLORES['logistico'], lw=2.8,
             label='f(P) = r·P·(1 − P/K)')
    ax2.axhline(0, color='#aaaaaa', lw=1.2)
    ax2.axvline(0, color='#aaaaaa', lw=0.8, ls='--', alpha=0.5)

    # Puntos de equilibrio en el retrato de fase
    ax2.scatter([0, K], [0, 0], s=100, zorder=5,
                color=[COLORES['inestable'], COLORES['estable']],
                edgecolors='white', linewidths=0.8)
    ax2.annotate('P*=0\n(Inestable)', xy=(0, 0), xytext=(-30, r * K * 0.10),
                 color=COLORES['inestable'], fontsize=8,
                 arrowprops=dict(arrowstyle='->', color=COLORES['inestable'], lw=1))
    ax2.annotate(f'P*=K={K}\n(Estable)', xy=(K, 0), xytext=(K * 0.6, -r * K * 0.05),
                 color=COLORES['estable'], fontsize=8,
                 arrowprops=dict(arrowstyle='->', color=COLORES['estable'], lw=1))

    # Máximo en P = K/2
    P_max_idx = np.argmax(dP_fase)
    ax2.scatter([P_fase[P_max_idx]], [dP_fase[P_max_idx]], s=90,
                color=COLORES['K'], zorder=5, edgecolors='white', linewidths=0.8)
    ax2.annotate(f'Máx. tasa\nP = K/2 = {K//2}',
                 xy=(P_fase[P_max_idx], dP_fase[P_max_idx]),
                 xytext=(P_fase[P_max_idx] - K * 0.35, dP_fase[P_max_idx] * 0.85),
                 color=COLORES['K'], fontsize=8,
                 arrowprops=dict(arrowstyle='->', color=COLORES['K'], lw=1))

    ax2.set_title('Retrato de fase: dP/dt vs P')
    ax2.set_xlabel('Población P')
    ax2.set_ylabel('dP/dt (tasa de cambio)')
    ax2.legend()
    ax2.grid(True, alpha=0.4)

    plt.tight_layout()
    plt.savefig('grafica4_estabilidad.png', dpi=150,
                bbox_inches='tight', facecolor='#0f1117')
    plt.show()
    print("\n  [OK] Gráfica 4 guardada: grafica4_estabilidad.png")


# ──────────────────────────────────────────────────────────────────────────────
# SECCIÓN 9: ENTRADA DE PARÁMETROS
# ──────────────────────────────────────────────────────────────────────────────

def obtener_parametros():
    """
    Solicita al usuario los parámetros del modelo de forma interactiva.
    Si el usuario presiona Enter sin ingresar nada, usa los valores por defecto.

    Valores por defecto (escenario de referencia — población de conejos):
        r  = 0.4  → 40% de crecimiento mensual en condiciones ideales
        K  = 1000 → el ecosistema sostiene hasta 1000 conejos
        P0 = 50   → se inicia con 50 conejos
    """
    print("\n" + "═" * 55)
    print("  PARÁMETROS DEL MODELO (presiona Enter para defaults)")
    print("  Escenario base: población de conejos en un ecosistema")
    print("═" * 55)

    try:
        r_in  = input("  Tasa de crecimiento r  [default = 0.4]: ").strip()
        K_in  = input("  Capacidad de carga K   [default = 1000]: ").strip()
        P0_in = input("  Población inicial P0   [default = 50]: ").strip()

        r  = float(r_in)  if r_in  else 0.4
        K  = float(K_in)  if K_in  else 1000.0
        P0 = float(P0_in) if P0_in else 50.0

    except ValueError:
        print("\n  [AVISO] Entrada inválida. Usando valores por defecto.")
        r, K, P0 = 0.4, 1000.0, 50.0

    return r, K, P0


# ──────────────────────────────────────────────────────────────────────────────
# PROGRAMA PRINCIPAL
# ──────────────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "═" * 70)
    print("  MODELO DE CRECIMIENTO POBLACIONAL CON RECURSOS LIMITADOS")
    print("  Universidad San Buenaventura — Ecuaciones Diferenciales")
    print("  Logístico | Exponencial | Analítico | Numérico | Estabilidad")
    print("═" * 70)

    # 1. Obtener parámetros (con validación)
    r, K, P0 = obtener_parametros()
    while not validar_parametros(r, K, P0):
        print("\n  Intenta de nuevo.\n")
        r, K, P0 = obtener_parametros()

    print(f"\n  Parámetros aceptados → r={r}, K={K}, P0={P0}")
    print("  Generando análisis completo...\n")

    # 2. Resolver modelos para tabla y métricas
    t_log, P_log = resolver_logistico(r, K, P0, t_final=60)
    t_exp, P_exp = resolver_exponencial(r, P0, t_final=60)
    t_vec        = np.linspace(0, 60, 600)
    P_analitica  = solucion_analitica_logistica(t_vec, r, K, P0)

    # Proyectar analítica a los puntos del numérico para comparar
    P_ana_en_t_num = solucion_analitica_logistica(t_log, r, K, P0)
    error          = calcular_error(t_log, P_log, r, K, P0)
    error_max      = np.max(error)

    # 3. Tabla comparativa
    imprimir_tabla(t_log, P_log, P_exp, P_ana_en_t_num, r, K, P0)

    # 4. Métricas e interpretación
    metricas = calcular_metricas(t_log, P_log, K)
    imprimir_interpretacion(metricas, r, K, P0, error_max)

    # 5. Gráficas
    print("\n  Generando gráficas...")

    grafica_1_exponencial_vs_logistico(r, K, P0)
    error_max = grafica_2_analitica_vs_numerica(r, K, P0)
    grafica_3_variacion_parametros(r, K, P0)
    grafica_4_estabilidad(r, K, P0)

    print("\n" + "═" * 70)
    print("  RESUMEN FINAL")
    print("═" * 70)
    print(f"  · Modelo analizado : Logístico (Verhulst, 1838)")
    print(f"  · Método numérico  : Runge-Kutta RK45 (SciPy solve_ivp)")
    print(f"  · Error numérico   : {error_max:.2e} (diferencia máx. vs solución exacta)")
    print(f"  · P* estable       : K = {K}")
    print(f"  · P* inestable     : 0")
    print(f"  · Tiempo al 90% K  : t ≈ {metricas['t_90pct']:.1f} meses")
    print(f"  · Gráficas guardadas en el directorio actual.")
    print("═" * 70)


if __name__ == "__main__":
    main()