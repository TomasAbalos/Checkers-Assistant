<div align="center">

<img src="assets/icon.png" alt="Checkers Assistant Logo" width="160" height="160" style="margin-bottom: 12px;" />

# 🏁 Checkers Assistant — Damas IA & Overlay

[![Tests](https://github.com/TomasAbalos/Checkers-Assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/TomasAbalos/Checkers-Assistant/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyQt6](https://img.shields.io/badge/GUI-PyQt6-41CD52?style=for-the-badge&logo=qt&logoColor=white)](https://riverbankcomputing.com/software/pyqt/)
[![OpenCV](https://img.shields.io/badge/Vision-OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![Engine](https://img.shields.io/badge/Engine-Alpha--Beta%20IA-0EA5E9?style=for-the-badge)](checkersbot/engine/ai.py)

**Asistente visual multi-variante para Damas con visión computacional, overlay transparente con flechas multi-salto, tablero interactivo de práctica offline y motor de IA integrado (sin descargas externas).**

</div>

---

## ⚠️ Uso Ético (Descargo de Responsabilidad)

> [!CAUTION]
> **PROYECTO CREADO CON FINES EDUCATIVOS, DE PRÁCTICA Y ANÁLISIS.**
>
> Este software fue diseñado para estudiar visión por computadora (detección de tableros N×N y clasificación adaptativa en espacio CIE Lab), búsqueda adversarial (Alpha-Beta, Zobrist, Quiescence) y desarrollo de interfaces en PyQt6.
>
> **NO debe utilizarse para hacer trampas** en partidas competitivas en línea contra jugadores reales. Úsalo para practicar en el tablero integrado, estudiar posiciones o analizar partidas offline / frente a bots.

---

## ✨ Características Principales

- 🎲 **Tablero Integrado de Práctica Offline**: Juega contra la IA o en modo 2 jugadores local, con barra de evaluación, botón **Deshacer**, **Girar tablero** y **Pistas visuales de IA** (flechas multi-tramo).
- 🎯 **Overlay Transparente *Click-Through***: Dibuja flechas (incluyendo **saltos múltiples encadenados** numerados `1, 2, ...`), casillas resaltadas y marcadores `×` sobre fichas capturadas, excluido de capturas en Windows (`WDA_EXCLUDEFROMCAPTURE`).
- 👁️ **Detección Automática 8×8 y 10×10**: Localiza automáticamente el tablero en pantalla sin configuración manual de coordenadas.
- 🎨 **Reconocimiento Adaptativo Sin Entrenamiento Previo**: Clasifica las 5 clases (`empty`, `wM`, `wK`, `bM`, `bK`) en espacio **CIE Lab** (funciona con fichas blancas/negras, rojas/negras, crema/madera, etc.) y admite opcionalmente un modelo ONNX propio.
- 🧠 **Motor de IA Propio Integrado**: Negamax + Alpha-Beta + PVS + búsqueda de Quiescence en capturas + Tabla de Transposición con hashing Zobrist + Iterative Deepening + **5 niveles de dificultad** (Principiante a Gran Maestro).

---

## 📋 Variantes de Damas Soportadas

| Variante | Tablero | Rey / Dama | Peón come atrás | Regla de Captura | Coronación en salto |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **Americanas / Inglesas** | 8×8 (12 fichas) | 1 casilla | No | Obligatoria (cualquier cadena) | Detiene el salto |
| **Españolas** | 8×8 (12 fichas) | Volador | No | Máxima cantidad + calidad (damas) | Detiene el salto |
| **Brasileñas** | 8×8 (12 fichas) | Volador | Sí | Máxima cantidad | Solo si termina en corona |
| **Internacionales** | 10×10 (20 fichas) | Volador | Sí | Máxima cantidad | Solo si termina en corona |

---

## 🚀 Instalación y Ejecución

### 1. Instalar dependencias (si aún no están en tu entorno)
```powershell
pip install -e ".[windows,dev]"
```

### 2. Iniciar la aplicación gráfica
```powershell
python run_checkers.py
```
*(En Windows también puedes hacer doble clic en `Iniciar_CheckersAssistant.bat`).*

### 3. Comandos por terminal (CLI)
```powershell
# Interfaz gráfica (Práctica + Overlay)
python -m checkersbot.cli gui

# Benchmark rápido del motor de IA
python -m checkersbot.cli bench --variant spanish --depth 6

# Modo asistente en consola
python -m checkersbot.cli overlay --variant american --difficulty 4
```

### Atajos de teclado (en la ventana principal)
- **`F6`**: Ocultar / mostrar el overlay transparente.
- **`F7`**: Forzar re-sincronización del tablero en pantalla.
- **`F8`**: Iniciar / detener el Asistente Overlay.

---

## 📦 Compilar Ejecutable (.exe con ícono en Windows)
```powershell
pip install pyinstaller
pyinstaller --noconfirm --clean CheckersAssistant.spec
```
El ejecutable con el ícono embebido (`assets/icon.ico`) se genera en `dist/CheckersAssistant.exe`.

---

## 🧪 Ejecutar Pruebas
```powershell
pytest -v
```
