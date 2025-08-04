# Juego de la vida de Conway - Análisis de Rendimiento



### Análisis de rendimiento completo
```bash
python profiling.py
```

Esto ejecuta:
- Análisis con cProfile (secuencial y paralelo)
- Análisis de escalabilidad fuerte y débil
- Generación de gráficas de rendimiento
- Exportación de resultados a archivos

para ejecutar el secuencial, ir a branch main.

### Análisis línea por línea
```bash
pip install line_profiler
kernprof -l -v line_profiler_script.py > line_profile_results.txt
```

## Resultados del Análisis
en Performance.md