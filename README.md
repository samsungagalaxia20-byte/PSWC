# PSWC AI TEST LAB

Laboratorio experimental independiente para ingestión y análisis meteorológico.

## Estado actual

Repositorio preparado para alojar la interfaz web y el conector backend. No se considera conectado al radar SMN hasta configurar un feed autorizado y verificar que entrega escaneos reales.

## Estructura
- `PSWC_AI_TEST_LAB_v0.6.html`: interfaz móvil.
- `backend/main.py`: API puente.
- `backend/requirements.txt`: dependencias.
- `backend/Dockerfile`: despliegue.
- `render.yaml`: configuración Render.

**Seguridad:** no subas tokens ni contraseñas al repositorio. Configurá secretos desde el panel del hosting.
