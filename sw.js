// Keeps the app shell available offline; videos and jobs always go to the server.
const CACHE = "uzdub-v2";
const SHELL = ["/", "/static/manifest.json", "/static/icon-192.png", "/static/icon-512.png"];
self.addEventListener("install", e => { e.waitUntil(caches.open(CACHE).then(c => c.addAll(SHELL))); self.skipWaiting(); });
self.addEventListener("activate", e => {
  e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== CACHE).map(k => caches.delete(k)))));
  self.clients.claim();
});
self.addEventListener("fetch", e => {
  const url = new URL(e.request.url);
  if (url.origin !== self.location.origin) return;            // YouTube player etc. go straight to the network
  if (e.request.method !== "GET" || url.pathname.startsWith("/api/") || url.pathname === "/share") return;
  e.respondWith(fetch(e.request).then(r => {
    const copy = r.clone(); caches.open(CACHE).then(c => c.put(e.request, copy)); return r;
  }).catch(() => caches.match(e.request)));
});
