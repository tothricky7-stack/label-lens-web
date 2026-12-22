// Replaces Flutter's caching service worker so phones that kept an old copy
// of the app (e.g. as a home-screen app) update themselves: on activation it
// clears every cache, unregisters itself and reloads the open pages.
// Copy over build/web/flutter_service_worker.js after `flutter build web --pwa-strategy=none`.
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (event) => {
  event.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(keys.map((k) => caches.delete(k)));
    await self.registration.unregister();
    const clients = await self.clients.matchAll({ type: 'window' });
    for (const c of clients) c.navigate(c.url);
  })());
});
