# Conway's Game of Life - Informe de Análisis de Rendimiento

## Resumen General

Este documento busca explicar las diferencias entre el **Juego de la Vida de Conway**, de manera secuencial y la paralela. 

---

## Parte 1: Análisis con `cProfile`

### Cómo se hizo
Usamos `cProfile` para medir el rendimiento con cuadrante de `256×256` y **50 pasos**.

---

### Resultados Secuenciales

**Datos generales:**
- Llamadas a funciones: `10,352`
- Tiempo total: `0.505 s`
- Tiempo promedio por paso: `~0.010 s`

**Funciones más pesadas:**
1. `base.py:83(run)` → 0.505s (100%)
2. `base.py:8(wrapper)` → 0.504s (99.8%) 
3. `base.py:67(step)` → 0.491s (97.2%)
4. `{built-in method builtins.sum}` → 0.435s (86.1%)
5. `numpy.roll()` → 0.308s (61%)

**Observaciones:**
- El 86% del tiempo se va en `sum()` contando vecinos.
- `numpy.roll()` se lleva un 61%, llamada **800 veces** (16 por paso).
- Generar vecinos (`<genexpr>`) consume un **64.8% del tiempo**.

---

### Resultados Paralelos

**Datos generales:**
- Llamadas a funciones: `39,470`
- Tiempo total: `0.638 s`
- Promedio por paso: `~0.013 s`
- Workers: `4`

**Funciones más pesadas:**
1. `base.py:83(run)` → 0.638s (100%)
2. `base.py:8(wrapper)` → 0.620s (97.2%)
3. `base.py:117(step)` → 0.620s (97.2%)
4. `threading.py:1094(join)` → 0.359s (56.3%)
5. `{built-in method builtins.sum}` → 0.324s (50.8%)

**Conclusión rápida:**
- La paralela es **más lenta**. El `join()` en threads cuesta 56.3%.
- El GIL de Python es un enemigo fuerte aquí.

---

## Parte 2: Análisis con `line_profiler`

### Secuencial

```
Total time: 1.04478 s
Line #      Hits         Time  Per Hit   % Time  Line Contents
================================================================
    27        50     968465.1  19369.3     92.7          game.step()
```

**Análisis:**
- Cada `step()` cuesta ~19,369 μs.
- 92.7% del tiempo solo en esa línea.

---

### Paralela


#### Versión Paralela
```
Total time: 1.26765 s
Line #      Hits         Time  Per Hit   % Time  Line Contents
================================================================
    44        50    1246715.8  24934.3     98.3          game.step()
```

**Análisis:**
- El 98.3% del tiempo se gasta en la línea que ejecuta `game.step()`
- Cada llamada a `step()` toma en promedio 24,934.3 microsegundos
- La versión paralela es **21% más lenta** por llamada debido al overhead

## Parte 3: Escalabilidad

### Strong Scaling (grilla fija 512×512, 30 pasos)

| Workers | Tiempo (s) | Speedup | Eficiencia |
|---------|-----------:|--------:|-----------:|
| Seq.    | 1.4916     | 1.00    | 1.00       |
| 1       | 1.5904     | 0.94    | 0.94       |
| 2       | 2.1206     | 0.70    | 0.35       |
| 4       | 1.5665     | 0.95    | 0.24       |
| 6       | 1.6055     | 0.93    | 0.15       |
| 8       | 1.7888     | 0.83    | 0.10       |
| 12      | 1.6687     | 0.89    | 0.07       |

➡ **Spoiler:** Ninguna mejora. Más workers = menos eficiencia.

---

### Weak Scaling (carga fija por worker)

| Workers | Tamaño | Tiempo (s) | Eficiencia |
|---------|-------:|-----------:|-----------:|
| 1       | 89×89  | 0.0570     | 1.00       |
| 2       | 126×126| 0.1012     | 0.56       |
| 4       | 178×178| 0.1799     | 0.32       |
| 6       | 219×219| 0.2338     | 0.24       |
| 8       | 252×252| 0.2699     | 0.21       |
| 12      | 309×309| 0.3725     | 0.15       |

➡ El tiempo debería mantenerse... pero crece. Overhead manda.

---

## Parte 4: Visualizaciones

![Scaling Analysis](scaling_analysis.png)

Lo que muestran:
- **Speedup** nunca pasa de 1.0.
- **Eficiencia** cae en picada.
- **Weak scaling**: debería ser constante, pero no.

---

## Cuellos de Botella

1. **GIL**  
   - Paralelismo en Python con threads = limitado.
2. **Overhead de threads**  
   - `join()` solo se come 56.3%.
3. **NumPy**  
   - `roll()` es carísimo (61% del tiempo).
4. **Tamaño del problema**  
   - Para grids pequeñas-medias, threading no vale la pena.

---

## ¿Qué hacer?

- **Multiprocessing**  
  ```python
  from multiprocessing import Pool
  # Evitar el GIL con procesos
1. **Global Interpreter Lock (GIL)**
   - Principal limitante del paralelismo en Python
   - Impide la ejecución simultánea de threads Python

2. **Overhead de Threading**
   - Creación y sincronización de threads consume más tiempo que el cómputo
   - `threading.join()` consume 56.3% del tiempo en la versión paralela

3. **Operaciones NumPy Intensivas**
   - `numpy.roll()` es la operación más costosa (61% del tiempo secuencial)
   - Las operaciones vectorizadas de NumPy ya están optimizadas

4. **Tamaño del Problema**
   - Para grillas pequeñas-medianas, el overhead supera los beneficios
   - El paralelismo podría ser efectivo solo para problemas muy grandes

### Impacto de la Paralelización

**Efectos Negativos Observados:**
- Aumento del 26% en el tiempo de ejecución (0.505s → 0.638s)
- Incremento de 280% en el número de llamadas a funciones
- Degradación severa de la eficiencia con más workers

**Causas Principales:**
- GIL de Python impide paralelismo real
- Overhead de sincronización de threads
- Contención por recursos compartidos

## Propuestas de Optimización

### 1. Implementación con Multiprocessing
```python
from multiprocessing import Pool
# Usar procesos en lugar de threads para evitar el GIL
```

### 2. Optimización de Algoritmo
```python
# Usar convolución 2D en lugar de múltiples rolls
from scipy.signal import convolve2d
kernel = np.array([[1,1,1],[1,0,1],[1,1,1]])
neighbors = convolve2d(state, kernel, mode='same', boundary='wrap')
```

### 3. Implementación en Cython/Numba
```python
from numba import jit
@jit(nopython=True)
def step_optimized(state):
    # Implementación compilada JIT
```

### 4. Uso de GPU (CuPy/CUDA)
```python
import cupy as cp
# Mover cómputo a GPU para paralelismo masivo
```

### 5. Algoritmos Especializados
- Implementar algoritmos como HashLife para patrones repetitivos
- Usar técnicas de sparse matrix para grillas con pocas celdas vivas

## Conclusiones

1. **La implementación actual con threading no es efectiva** debido al GIL de Python
2. **El overhead de paralelización supera los beneficios** para los tamaños de problema probados
3. **NumPy ya proporciona optimizaciones vectorizadas** que son difíciles de superar con paralelismo simple
4. **Se requieren enfoques alternativos** como multiprocessing, compilación JIT, o GPU computing
5. **El análisis de rendimiento es crucial** para identificar que el paralelismo no siempre mejora el rendimiento

### Recomendaciones

Para mejorar el rendimiento del Juego de la Vida de Conway:
1. Implementar versión con `multiprocessing` para evitar el GIL
2. Considerar optimizaciones algorítmicas antes que paralelización
3. Evaluar el uso de bibliotecas compiladas (Numba, Cython)
4. Para problemas muy grandes, considerar implementación en GPU
5. Realizar análisis de rendimiento continuo durante el desarrollo

Este análisis demuestra la importancia de medir el rendimiento real en lugar de asumir que la paralelización siempre mejora el rendimiento.
