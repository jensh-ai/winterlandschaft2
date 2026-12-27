// Cache-first service worker so the scene also works offline
const CACHE = 'winterland2-__BUILD__';
const CORE = ['./', 'index.html', 'three.min.js', 'world.js', 'manifest.webmanifest', 'icon-180.png', 'icon-192.png', 'icon-512.png',
	...['layout.json', 'walk.png', 'ground.png', 'objects.png', 'ground_n.webp', 'ground_s.webp', 'ground_l.webp', 'pano.jpg', 'far.webp', 'branch.webp', 'snow.webp', 'rock.webp', 'wood.webp', 'ice.webp'].map(f => 'world/' + f)];

self.addEventListener('install', e => {
	e.waitUntil(caches.open(CACHE).then(c => c.addAll(CORE)).then(() => self.skipWaiting()));
});

self.addEventListener('activate', e => {
	e.waitUntil(caches.keys()
		.then(keys => Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k))))
		.then(() => self.clients.claim()));
});

self.addEventListener('fetch', e => {
	if (e.request.method !== 'GET') return;
	e.respondWith(caches.match(e.request).then(hit => hit || fetch(e.request).then(res => {
		// also keep fonts and other assets for offline use
		if (res.ok || res.type === 'opaque') {
			const copy = res.clone();
			caches.open(CACHE).then(c => c.put(e.request, copy));
		}
		return res;
	})));
});
