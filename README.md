# PVPC estimado: app para el móvil

- **En la nube (GitHub, gratis):** el programa `estimadorPVPC.py` se ejecuta solo tres veces al día. Ahí están el histórico de ESIOS, el cálculo y tu token.
- **En el móvil:** una página web instalable que solo descarga el resultado, unos 20 KB. No guarda histórico y funciona sin conexión con la última estimación.

## Ponerla en marcha (una sola vez, desde un ordenador)

1. Crea una cuenta en <https://github.com> si no la tienes y, dentro, un repositorio nuevo **público** (botón **New**), por ejemplo `pvpc`.
2. Descomprime el ZIP. En el repositorio pulsa **uploading an existing file**, arrastra **todo el contenido** de la carpeta `pvpc-app`, incluida `.github`, y pulsa **Commit changes**.
   Comprueba que aparece la carpeta `.github`. Si falta, pulsa **Add file > Create new file**, escribe como nombre `.github/workflows/actualizar.yml` y pega el contenido de ese archivo.
3. **Settings > Secrets and variables > Actions > New repository secret**: nombre `ESIOS_TOKEN` y, como valor, tu token de ESIOS. Queda cifrado y no aparece en la app.
4. **Settings > Pages > Source**: elige **GitHub Actions**.
5. **Actions > Actualizar estimación > Run workflow**. La primera vez tarda más, porque descarga todo el histórico.
6. Al terminar, la app está en `https://TU_USUARIO.github.io/pvpc/`.

## Instalarla en el móvil

- **Android (Chrome):** abre la dirección y pulsa **Instalar**, o menú ⋮ > **Añadir a pantalla de inicio**.
- **iPhone (Safari):** abre la dirección, **Compartir > Añadir a pantalla de inicio**.

Nadie más necesita cuenta, token ni Python: basta con la dirección.

## Archivos

| Archivo | Qué hace |
|---|---|
| `estimadorPVPC.py` | Tu programa, sin cambios. Para actualizar el modelo, sustituye solo este archivo |
| `generar_datos.py` | Lo ejecuta para 30 días y guarda `web/datos.json` |
| `web/` | La app |
| `.github/workflows/actualizar.yml` | Cuándo se ejecuta y cómo se publica |
| `indicadores_esios.csv` | Tu catálogo de indicadores, solo con id y nombre |

Para estimar más de 30 días, cambia `DIAS` en `generar_datos.py`.
