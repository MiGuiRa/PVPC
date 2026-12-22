// Primero la red, para tener siempre la última estimación; sin conexión, la última copia guardada.
// Cada archivo sustituye al anterior: en el móvil solo queda una versión de la app y de los datos.
const CACHE = 'pvpc';
const ARCHIVOS = ['./', 'manifest.webmanifest', 'icono-192.png', 'datos.json'];

self.addEventListener('install', e => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(ARCHIVOS)));
  self.skipWaiting();
});
self.addEventListener('activate', e => e.waitUntil(self.clients.claim()));
self.addEventListener('fetch', e => {
  if (e.request.method !== 'GET' || !e.request.url.startsWith(self.registration.scope)) return;
  e.respondWith((async () => {
    const cache = await caches.open(CACHE);
    try {
      const r = await fetch(e.request);
      if (r.ok) await cache.put(e.request, r.clone());
      return r;
    } catch {
      return (await cache.match(e.request, {ignoreSearch: true})) || Response.error();
    }
  })());
});
