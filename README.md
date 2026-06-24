🎭 Detector de Feos - Filtro de Simetría Facial (Edición Estable)

¡Bienvenido al Detector de Feos! Este es un proyecto de software interactivo desarrollado en Python que utiliza visión artificial para escanear el rostro del usuario a través de la webcam, detectar la ubicación de sus ojos y calcular un veredicto divertido basado en la simetría horizontal de su rostro.

Desarrollado como parte del proceso de aprendizaje en programación y lógica con Python, utilizando interfaces web locales y procesamiento de imágenes en tiempo real.

🚀 Características Clave

Detección en tiempo real: Captura de video directa desde la webcam mediante componentes web optimizados.

Procesamiento estable: Utiliza clasificadores avanzados nativos de OpenCV (Haar Cascades) para garantizar compatibilidad total con entornos modernos (Python 3.14+).

Interfaz Interactiva: Montado sobre una interfaz gráfica web limpia y minimalista provista por Gradio.

Arquitectura Limpia: Código modularizado, optimizado para evitar cuellos de botella y problemas de red locales.

🛠️ Tecnologías Utilizadas

Python: Lenguaje de programación principal (Versión de desarrollo: 3.14).

OpenCV (Open Source Computer Vision Library): Procesamiento digital de imágenes y de visión artificial.

Gradio: Framework rápido para la creación de interfaces web de scripts de Python.

📦 Requisitos e Instalación

Para ejecutar el proyecto localmente sigue estos pasos desde la terminal (Windows):

1. Crear y activar entorno virtual

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1    # PowerShell
# o .venv\Scripts\activate.bat   # CMD
```

2. Instalar dependencias

```powershell
pip install -r requirements.txt
```

3. Ejecutar la aplicación

```powershell
python app.py
```

🎮 Modo de Uso

Abre el enlace local que muestra Gradio en el navegador y permite el acceso a la cámara cuando el navegador lo solicite.
