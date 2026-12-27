// Photorealistic environment: light precomputed in Blender (see tools/), shaded and reflected in real time.
// Units and coordinates are those of the original app. All lighting is linear, finish() maps it to the screen.
'use strict';
const World = (() => {
	const BASE = 'world/';
	const HALF_X = 44, HALF_Z = 28, OUT_X = 135, OUT_Z = 120;
	const ICE_Y = .15;
	let data = null;

	// ---------- loading ----------
	const image = src => new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = () => no(new Error(src + ' fehlt')); i.src = BASE + src });
	// binary data travels as lossless RGB images
	async function bytes(name, n) {
		const im = await image(name + '.png'), c = document.createElement('canvas'); c.width = im.width; c.height = im.height;
		const x = c.getContext('2d', { willReadFrequently: true }); x.drawImage(im, 0, 0);
		const p = x.getImageData(0, 0, c.width, c.height).data, o = new Uint8Array(Math.ceil(p.length / 4) * 3);
		for (let i = 0, j = 0; i < p.length; i += 4) { o[j++] = p[i]; o[j++] = p[i + 1]; o[j++] = p[i + 2] }
		return n ? o.buffer.slice(0, n) : o.buffer;
	}
	async function load(progress) {
		const info = await (await fetch(BASE + 'layout.json')).json();
		const jobs = {
			walk: bytes('walk', info.nWalk), ground: bytes('ground', info.nGround), objects: bytes('objects'),
			ground_n: image('ground_n.webp'), ground_s: image('ground_s.webp'), ground_l: image('ground_l.webp'), pano: image('pano.jpg'), far: image('far.webp'),
			branch: image('branch.webp'), snow: image('snow.webp'), rock: image('rock.webp'), wood: image('wood.webp'), ice: image('ice.webp')
		};
		const out = { info }, keys = Object.keys(jobs); let done = 0;
		await Promise.all(keys.map(async k => { out[k] = await jobs[k]; progress(++done / keys.length) }));
		out.walk = new Uint16Array(out.walk); out.ground = new Float32Array(out.ground); data = out;
	}

	// height under the feet, bilinear, 12.5 cm grid
	function terrain(x, z) {
		const u = Math.min(703.999, Math.max(0, (x + 44) * 8)), v = Math.min(447.999, Math.max(0, (z + 28) * 8)), i = u | 0, j = v | 0, a = u - i, b = v - j, w = data.walk, k = j * 705 + i;
		return ((w[k] * (1 - a) + w[k + 1] * a) * (1 - b) + (w[k + 705] * (1 - a) + w[k + 706] * a) * b) / 2000 - 2;
	}

	// ---------- shared shader code ----------
	const U = {
		tPano: { value: null }, tShadow: { value: null }, tShadowDyn: { value: null }, uShadowM: { value: new THREE.Matrix4() },
		uSunDir: { value: new THREE.Vector3() }, uSun: { value: new THREE.Vector3(1, .62, .36).multiplyScalar(5.5 / Math.PI) }, uAmb: { value: new THREE.Vector3() },
		uExposure: { value: .74 }, uRaw: { value: 0 }, uEye: { value: new THREE.Vector3() }, uTime: { value: 0 }, uFine: { value: 1 }
	};
	const COMMON = `
		uniform sampler2D tPano,tShadow,tShadowDyn;uniform mat4 uShadowM;uniform vec3 uSunDir,uSun,uAmb,uEye;uniform float uExposure,uRaw,uTime,uFine;
		vec3 pano(vec3 d){float lat=degrees(asin(clamp(d.y,-1.,1.)));vec3 c=texture2D(tPano,vec2(.5+atan(d.x,-d.z)/6.2831853,(clamp(lat,-9.5,59.5)+10.)/70.)).rgb;return c*c*2.;}
		// aerial haze, dissolving into the panorama towards the edge of the modelled ground
		vec3 haze(vec3 c,vec3 wp){vec3 v=wp-uEye;float d=length(v);v/=d;c=mix(c,vec3(.62,.60,.66),1.-exp(-max(d-18.,0.)/700.));float k=smoothstep(82.,118.,length(wp.xz*vec2(1.,1.08)));if(k>0.)c=mix(c,pano(normalize(vec3(v.x,max(v.y,.035),v.z))),k);return c;}
		// same tone curve as the still images
		vec3 finish(vec3 c){if(uRaw>.5)return sqrt(clamp(c*.25,0.,1.));c*=uExposure;c=clamp(c*(2.51*c+.03)/(c*(2.43*c+.59)+.14),0.,1.);return mix(12.92*c,1.055*pow(max(c,1e-6),vec3(.41667))-.055,step(.0031308,c));}
		float unpackD(vec4 v){return dot(v,vec4(1./(256.*256.*256.),1./(256.*256.),1./256.,1.)*255./256.);}
		float cmp(sampler2D t,vec2 uv,float z){vec2 q=step(vec2(0.),uv)*step(uv,vec2(1.));return max(step(z,unpackD(texture2D(t,uv))),1.-q.x*q.y);}
		float shadow(vec3 wp,vec3 n,float dynOnly){vec3 s=(uShadowM*vec4(wp+n*.05,1.)).xyz;float z=s.z-.0008,r=0.;
			float a=6.2831853*fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));mat2 m=mat2(cos(a),sin(a),-sin(a),cos(a));vec2 px=vec2(1./4096.,1./2048.)*1.6;
			vec2 o0=m*vec2(.35,.2)*px,o1=m*vec2(-.6,.45)*px,o2=m*vec2(.25,-.95)*px,o3=m*vec2(-.75,-.6)*px;
			r=cmp(tShadowDyn,s.xy+o0,z)+cmp(tShadowDyn,s.xy+o1,z)+cmp(tShadowDyn,s.xy+o2,z)+cmp(tShadowDyn,s.xy+o3,z);r*=.25;
			if(uFine>.5){vec2 p0=m*vec2(1.25,.1)*px,p1=m*vec2(-.15,1.3)*px;r=r*.667+.1667*(cmp(tShadowDyn,s.xy+p0,z)+cmp(tShadowDyn,s.xy+p1,z));
				if(dynOnly<.5)r=min(r,.125*(cmp(tShadow,s.xy+o0,z)+cmp(tShadow,s.xy+o1,z)+cmp(tShadow,s.xy+o2,z)+cmp(tShadow,s.xy+o3,z)+cmp(tShadow,s.xy+p0,z)+cmp(tShadow,s.xy+p1,z)+cmp(tShadow,s.xy-p0,z)+cmp(tShadow,s.xy-p1,z)));return r;}
			if(dynOnly<.5)r=min(r,.25*(cmp(tShadow,s.xy+o0,z)+cmp(tShadow,s.xy+o1,z)+cmp(tShadow,s.xy+o2,z)+cmp(tShadow,s.xy+o3,z)));return r;}
		// open-air light for things without a precomputed value: blue from above, warm bounce from the snow
		vec3 ambient(vec3 n){return uAmb*mix(vec3(.80,.72,.62),vec3(1.),.5+.5*n.y);}
		float hash(vec2 p){vec3 q=fract(vec3(p.xyx)*.1031);q+=dot(q,q.yzx+33.33);return fract((q.x+q.y)*q.z);}
		// tiny mirror crystals: a sparse set of cells flashes when the viewing angle fits
		vec3 glitter(vec3 wp,vec3 v,float lit){float d=length(wp-uEye);float f=smoothstep(16.,3.,d)*uFine;if(f<=0.||lit<.02)return vec3(0.);vec2 g=wp.xz*70.,c=floor(g),q=fract(g)-.5;float h=hash(c);if(h<.965)return vec3(0.);
			vec3 m=normalize(vec3(hash(c+7.)-.5,.55,hash(c+13.)-.5));float s=pow(max(dot(m,normalize(uSunDir+v)),0.),90.);return uSun*s*f*lit*9.*smoothstep(.45,.1,length(q));}
	`;
	const mat = (o) => new THREE.ShaderMaterial(Object.assign({ extensions: { derivatives: true } }, o, { uniforms: Object.assign({}, U, o.uniforms), fragmentShader: COMMON + o.fragmentShader }));

	// the clay figures use built-in materials: give them the same sun, sky, shadow and tone curve
	const clayHook = s => {
		Object.assign(s.uniforms, U);
		s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 wPos,wNor;').replace('#include <project_vertex>', '#include <project_vertex>\nwPos=(modelMatrix*vec4(transformed,1.)).xyz;wNor=mat3(modelMatrix)*objectNormal;');
		s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nvarying vec3 wPos,wNor;' + COMMON)
			.replace(/vec3 outgoingLight = [^;]+;/, `vec3 wn=normalize(wNor)*(gl_FrontFacing?1.:-1.),alb=pow(diffuseColor.rgb,vec3(2.2)),vd=normalize(uEye-wPos);
				float nl=max(dot(wn,uSunDir),0.);float sh=nl>0.?shadow(wPos,wn,0.):0.;
				vec3 outgoingLight=alb*(ambient(wn)+uSun*nl*sh)+.04*pow(1.-max(dot(wn,vd),0.),4.)*uAmb*2.+uSun*sh*.05*pow(max(dot(wn,normalize(uSunDir+vd)),0.),30.);
				outgoingLight=finish(haze(outgoingLight,wPos));`);
	};
	THREE.MeshLambertMaterial.prototype.onBeforeCompile = clayHook;
	THREE.MeshPhongMaterial.prototype.onBeforeCompile = clayHook;

	// ---------- build ----------
	function build(R, S, C, quality) {
		const info = data.info, low = quality === 'low', aniso = Math.min(low ? 4 : 8, R.capabilities.getMaxAnisotropy()), maxT = R.capabilities.maxTextureSize;
		const tex = (im, o = {}) => {
			let src = im; const lim = Math.min(maxT, low ? (o.lim || 2048) : 8192);
			if (im.width > lim) { src = document.createElement('canvas'); src.width = lim; src.height = Math.round(im.height * lim / im.width); src.getContext('2d').drawImage(im, 0, 0, src.width, src.height) }
			const t = new THREE.Texture(src); t.generateMipmaps = !o.flat; t.minFilter = o.flat ? THREE.LinearFilter : THREE.LinearMipmapLinearFilter; t.anisotropy = o.flat ? 1 : aniso;
			if (o.wrap) t.wrapS = t.wrapT = THREE.RepeatWrapping; t.needsUpdate = true; return t;
		};
		const T = { snow: tex(data.snow, { wrap: 1 }), rock: tex(data.rock, { wrap: 1 }), wood: tex(data.wood, { wrap: 1 }), ice: tex(data.ice, { wrap: 1 }), branch: tex(data.branch, { lim: 1024 }), far: tex(data.far) };
		U.tPano.value = tex(data.pano, { flat: 1, lim: 4096 }); U.tPano.value.wrapS = THREE.RepeatWrapping;
		U.uSunDir.value.set(...info.sun).normalize(); U.uAmb.value.set(...info.amb); U.uFine.value = low ? 0 : 1;
		const env = new THREE.Group(); S.add(env); const casters = new THREE.Scene();
		const add = (g, m, order = 0) => { const o = new THREE.Mesh(g, m); o.renderOrder = order; env.add(o); return o };

		// sky
		const sky = add(new THREE.SphereGeometry(190, 48, 24), mat({ side: THREE.BackSide, depthWrite: false,
			vertexShader: 'varying vec3 d;void main(){d=position;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
			fragmentShader: 'varying vec3 d;void main(){vec3 v=normalize(d);float s=max(dot(v,uSunDir),0.);vec3 c=pano(v)+uSun*(.10*pow(s,8.)+.35*pow(s,90.)+9.*smoothstep(.99965,.99985,s));gl_FragColor=vec4(finish(c),1.);}' }), -10);
		sky.frustumCulled = false;

		// ground: warped grid, 88 % of the resolution inside the walkable map
		const nu = 385, nv = 257, warp = (u, inner, outer) => { const s = 2 * u - 1, a = Math.abs(s), f = .88, k = Math.min(1, Math.max(0, (a - f) / (1 - f))), sl = inner / f * (1 - f); return Math.sign(s) * (a < f ? a / f * inner : inner + sl * k + (outer - inner - sl) * Math.pow(k, 2.6)) };
		{
			const p = new Float32Array(nu * nv * 3), uv = new Float32Array(nu * nv * 2), ix = new Uint32Array((nu - 1) * (nv - 1) * 6); let k = 0;
			for (let j = 0; j < nv; j++)for (let i = 0; i < nu; i++) { const q = j * nu + i; p[q * 3] = warp(i / (nu - 1), HALF_X, OUT_X); p[q * 3 + 1] = data.ground[q]; p[q * 3 + 2] = warp(j / (nv - 1), HALF_Z, OUT_Z); uv[q * 2] = i / (nu - 1); uv[q * 2 + 1] = 1 - j / (nv - 1) }
			for (let j = 0; j < nv - 1; j++)for (let i = 0; i < nu - 1; i++) { const a = j * nu + i; ix.set([a, a + nu, a + 1, a + 1, a + nu, a + nu + 1], k); k += 6 }
			const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(p, 3)); g.setAttribute('uv', new THREE.BufferAttribute(uv, 2)); g.setIndex(new THREE.BufferAttribute(ix, 1));
			add(g, mat({ uniforms: { tN: { value: tex(data.ground_n) }, tS: { value: tex(data.ground_s) }, tL: { value: tex(data.ground_l) }, tSnow: { value: T.snow }, tRock: { value: T.rock } },
				vertexShader: 'varying vec2 vUv;varying vec3 wp;void main(){vUv=uv;wp=position;gl_Position=projectionMatrix*viewMatrix*vec4(position,1.);}',
				fragmentShader: `varying vec2 vUv;varying vec3 wp;uniform sampler2D tN,tS,tL,tSnow,tRock;
				void main(){vec3 m=texture2D(tN,vUv).rgb;vec2 a=m.rg*2.-1.;vec3 n=normalize(vec3(a.x,sqrt(max(1.-dot(a,a),.02)),a.y));
					float s=texture2D(tS,vUv).r;s*=s;vec3 l=texture2D(tL,vUv).rgb;l=l*l*4.;float d=length(wp-uEye);
					// rock on steep faces, sampled from three sides so cliffs do not smear
					vec3 w=pow(abs(n),vec3(4.));w/=w.x+w.y+w.z;
					vec3 rx=texture2D(tRock,wp.zy*.33).rgb,ry=texture2D(tRock,wp.xz*.33).rgb,rz=texture2D(tRock,wp.xy*.33).rgb,rk=rx*w.x+ry*w.y+rz*w.z;
					float shoreN=smoothstep(.45,1.0,wp.y);float big=texture2D(tRock,(wp.xz+wp.y*.7)*.07).r;
					float rock=1.-smoothstep(.62,.76,n.y+(rk.r-.5)*.4+(big-.5)*.45);rock*=shoreN;
					vec2 s1=texture2D(tSnow,wp.xz*.42).rg*2.-1.,s2=texture2D(tSnow,wp.zx*1.9+.3).rg*2.-1.;float nr=smoothstep(26.,2.,d);
					vec3 dn=normalize(n+vec3(s1.x,0.,s1.y)*.34+vec3(s2.y,0.,s2.x)*.30*nr);
					vec3 rn=normalize(n+(vec3(0.,rx.b*2.-1.,rx.g*2.-1.)*w.x+vec3(rz.g*2.-1.,rz.b*2.-1.,0.)*w.z+vec3(ry.g*2.-1.,0.,ry.b*2.-1.)*w.y)*1.15);
					vec3 alb=vec3(.9,.925,.95);
					// trodden path: grey slush and gravel
					float grit=texture2D(tRock,wp.xz*.8).r*.6+texture2D(tSnow,wp.xz*.9).b*.5;float path=m.b*smoothstep(.25,.75,m.b*.6+grit*.62);
					alb=mix(alb,mix(vec3(.20,.195,.195),vec3(.62,.63,.66),smoothstep(.35,.85,grit)),path*.85);dn=normalize(mix(dn,normalize(n+vec3(ry.g*2.-1.,0.,ry.b*2.-1.)*.8),path));
					alb=mix(alb,mix(vec3(.07,.068,.07),vec3(.36,.34,.32),rk.r*.75+big*.3),rock);dn=normalize(mix(dn,rn,rock));
					float n0=max(dot(n,uSunDir),.07),n1=max(dot(dn,uSunDir),0.);float dyn=s>.004?shadow(wp,n,1.):1.;float sun=s*min(n1/n0,2.2)*dyn;
					vec3 v=normalize(uEye-wp);
					vec3 c=alb*(l*(.72+.28*dot(dn,n))*mix(1.,.55+.75*rk.r,rock)+uSun*sun);
					c+=glitter(wp,v,sun*(1.-rock)*(1.-path));
					// light entering the snow softens the terminator
					c+=(1.-rock)*alb*vec3(.05,.09,.15)*s*.35;
					gl_FragColor=vec4(finish(haze(c,wp)),1.);}` }));
		}

		// merged buildings, lamps, bridge, snowman ... with light per vertex
		{
			const n = info.nv, b = data.objects; let o = 0; const next = (A, len) => { const r = new A(b.slice(o, o + len * A.BYTES_PER_ELEMENT)); o += len * A.BYTES_PER_ELEMENT; return r };
			const P = next(Int16Array, n * 3), N = next(Int8Array, n * 3), L = next(Uint8Array, n * 3), A = next(Uint8Array, n * 3), Y = next(Uint8Array, n), I = next(Int32Array, info.nt * 3);
			const pos = new Float32Array(n * 3), nor = new Int8Array(n * 4), li = new Uint8Array(n * 4), al = new Uint8Array(n * 4);
			for (let i = 0; i < n; i++) { for (let c = 0; c < 3; c++) { pos[i * 3 + c] = P[c * n + i] / info.posScale; nor[i * 4 + c] = N[c * n + i]; li[i * 4 + c] = L[c * n + i]; al[i * 4 + c] = A[c * n + i] } al[i * 4 + 3] = Y[i] }
			const idx = new Uint32Array(I.length); let s = 0; for (let i = 0; i < I.length; i++) { s += I[i]; idx[i] = s }
			const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('normal', new THREE.BufferAttribute(nor, 4, true)); g.setAttribute('li', new THREE.BufferAttribute(li, 4, true)); g.setAttribute('al', new THREE.BufferAttribute(al, 4, true)); g.setIndex(new THREE.BufferAttribute(idx, 1));
			add(g, mat({ side: THREE.DoubleSide, uniforms: { tSnow: { value: T.snow }, tRock: { value: T.rock }, tWood: { value: T.wood } },
				vertexShader: 'attribute vec4 li,al;varying vec3 wp,n,l,a;varying float ty;void main(){wp=position;n=normal;l=li.rgb;a=al.rgb;ty=al.a*255.;gl_Position=projectionMatrix*viewMatrix*vec4(position,1.);}',
				fragmentShader: `varying vec3 wp,n,l,a;varying float ty;uniform sampler2D tSnow,tRock,tWood;
				void main(){int t=int(ty+.5);vec3 alb=pow(a,vec3(2.2)),L=l*l*4.,N=normalize(n),v=normalize(uEye-wp);float d=length(wp-uEye);
					if(t==3){float k=.8+.35*texture2D(tSnow,wp.xy*.3+wp.z*.2).b;gl_FragColor=vec4(finish(haze(vec3(1.,.42,.10)*3.4*k,wp)),1.);return;}
					if(t==4){gl_FragColor=vec4(finish(vec3(1.,.46,.12)*10.),1.);return;}
					vec3 dn=N;float ao=1.,spec=.02;L=max(L,ambient(N)*(t==0?.62:.5));
					vec3 tu=normalize(vec3(N.z,0.,-N.x)+vec3(1e-4,0.,0.));if(abs(N.y)>.75)tu=vec3(1.,0.,0.);vec3 tv=cross(N,tu);vec2 q=vec2(dot(wp,tu),dot(wp,tv));
					if(t==0){vec2 s1=texture2D(tSnow,q*.6).rg*2.-1.,s2=texture2D(tSnow,q*2.3).rg*2.-1.;dn=normalize(N+(tu*s1.x+tv*s1.y)*.3+(tu*s2.x+tv*s2.y)*.22*smoothstep(20.,2.,d));}
					else if(t==1){vec3 w=texture2D(tWood,vec2(q.x*.35,q.y*1.4)).rgb;alb*=.35+1.35*w.r;dn=normalize(N+(tu*(w.g*2.-1.)*.3+tv*(w.b*2.-1.))*.7);spec=.05;}
					else if(t==2){vec3 w=texture2D(tRock,q*1.1).rgb;alb*=.55+.9*w.r;dn=normalize(N+(tu*(w.g*2.-1.)+tv*(w.b*2.-1.))*.5);spec=.04;}
					else spec=.5;
					float nl=max(dot(dn,uSunDir),0.);float sh=dot(N,uSunDir)>0.?shadow(wp,N,0.):0.;
					float fr=pow(1.-max(dot(dn,v),0.),5.);
					vec3 c=alb*(L*(.75+.25*dot(dn,N))+uSun*nl*sh)+(spec*.35+.25*fr*spec)*pano(reflect(-v,dn))+uSun*sh*spec*2.*pow(max(dot(dn,normalize(uSunDir+v)),0.),t==5?220.:24.);
					if(t==0)c+=glitter(wp,v,nl*sh);
					gl_FragColor=vec4(finish(haze(c,wp)),1.);}` }));
			const cg = new THREE.Mesh(g, new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking, side: THREE.DoubleSide })); casters.add(cg);
		}

		// ---------- spruces: photographed branch cards bent into roofs, whorl by whorl ----------
		let seed = 5; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
		function spruce() {
			const P = [], N = [], UV = [], AO = [], I = [], H = 10, lv = low ? 20 : 28, seg = 4;
			const card = (o, az, L, rise, sag, roll, v0, ao) => {
				const d = [Math.cos(az), Math.sin(az)], sd = [-d[1], d[0]], w = L * .375 * 1.08, b = P.length / 3;
				for (let i = 0; i <= seg; i++) { const t = i / seg, r = t * L, y = o + L * (rise * t - sag * t * t + .15 * t * t * t * t);
					for (let k = -1; k <= 1; k++) { const dy = -Math.abs(k) * w * roll; P.push(d[0] * r + sd[0] * k * w, y + dy, d[1] * r + sd[1] * k * w); const nx = d[0] * .55 * t + sd[0] * k * .55, nz = d[1] * .55 * t + sd[1] * k * .55, l = Math.hypot(nx, .8, nz); N.push(nx / l, .8 / l, nz / l); UV.push(t * .5, v0 + (k + 1) * .25); AO.push(ao * (.45 + .55 * t)) }
					if (i < seg) { const a = b + i * 3; for (const c of [0, 1]) I.push(a + c, a + c + 3, a + c + 1, a + c + 1, a + c + 3, a + c + 4) } } };
			// snow lying on the branches
			const pad = (o, az, L, rise, sag, ao, t0) => {
				const d = [Math.cos(az), Math.sin(az)], sd = [-d[1], d[0]], b = P.length / 3, n = 4; t0 += .12;
				for (let i = 0; i <= n; i++) { const t = t0 + (.95 - t0) * i / n, y = o + L * (rise * t - sag * t * t + .15 * t * t * t * t), e = Math.sin(Math.PI * Math.min(1, (i + .3) / (n + .35))), w = (.035 + .06 * L * (1 - t * .5)) * e * (.45 + rnd() * .95), hgt = w * .6 + .02;
					for (let k = -1; k <= 1; k++) { P.push(d[0] * t * L + sd[0] * k * w, y + (k ? -.02 - .3 * w : hgt), d[1] * t * L + sd[1] * k * w); const nx = sd[0] * k * .8 + d[0] * .15, nz = sd[1] * k * .8 + d[1] * .15, l = Math.hypot(nx, .75, nz); N.push(nx / l, .75 / l, nz / l); UV.push(-3, k); AO.push(ao * (.65 + .35 * t)) }
					if (i < n) { const a = b + i * 3; for (const c of [0, 1]) I.push(a + c, a + c + 3, a + c + 1, a + c + 1, a + c + 3, a + c + 4) } } };
			for (let i = 0; i < lv; i++) { const t = (i + .5) / lv, L0 = H * .27 * Math.pow(1 - t, .8) + .14, nb = Math.max(4, Math.round((low ? 7 : 9) - 4 * t));
				for (let k = 0; k < nb; k++) { const az = TAU * (k / nb + i * .382) + (rnd() - .5) * .4, L = L0 * (.75 + rnd() * .4), o = H * (.07 + .92 * t) + (rnd() - .5) * .12; const rise = .45 * t - .22, sag = .32 * (1 - t); card(o, az, L, rise, sag, .28 + rnd() * .4, rnd() < .5 ? 0 : .5, .7 + .3 * t);
					pad(o, az, L, rise, sag, .75 + .25 * t, 0); if (L > .7 && !low) { pad(o, az + .3 + rnd() * .12, L * .8, rise, sag, .75 + .25 * t, .25); pad(o, az - .3 - rnd() * .12, L * .8, rise, sag, .75 + .25 * t, .25) } } }
			// trunk and leader use the woody start of the card
			const tb = P.length / 3; for (let i = 0; i <= 5; i++)for (let k = 0; k <= 5; k++) { const a = k / 5 * TAU, r = .16 * (1 - i / 5) + .012; P.push(Math.cos(a) * r, H * i / 5 * 1.01, Math.sin(a) * r); N.push(Math.cos(a), 0, Math.sin(a)); UV.push(-1, 0); AO.push(.35); if (i < 5 && k < 5) { const q = tb + i * 6 + k; I.push(q, q + 6, q + 1, q + 1, q + 6, q + 7) } }
			const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(N, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(UV, 2)); g.setAttribute('ao', new THREE.Float32BufferAttribute(AO, 1)); g.setIndex(I); return g;
		}
		const TAU = Math.PI * 2;
		const treeM = mat({ side: THREE.DoubleSide, uniforms: { tB: { value: T.branch }, tSnow: { value: T.snow } },
			vertexShader: 'attribute float ao;varying vec2 vUv;varying vec3 wp,n;varying float vA;uniform float uTime;void main(){vUv=uv;vA=ao;vec4 p=instanceMatrix*vec4(position,1.);float k=length(position.xz);p.x+=sin(uTime*1.3+p.x+p.y*.8)*.012*k;p.y+=sin(uTime*1.7+p.z*1.3+position.x)*.010*k;wp=p.xyz;n=normalize(mat3(instanceMatrix)*normal);gl_Position=projectionMatrix*viewMatrix*p;}',
			fragmentShader: `varying vec2 vUv;varying vec3 wp,n;varying float vA;uniform sampler2D tB,tSnow;
			void main(){vec3 N=normalize(n),v=normalize(uEye-wp);vec3 alb=vec3(.10,.066,.046);float al=1.;bool top=gl_FrontFacing;
				if(vUv.x>-.5){vec4 t=texture2D(tB,vec2(vUv.x+(top?0.:.5),vUv.y));al=t.a*(1.+max(0.,.35*log2(max(fwidth(vUv.x)*1024.,1.))));al=clamp((al-.42)/max(fwidth(al),.02)+.5,0.,1.);if(al<.05)discard;alb=t.rgb*t.rgb;}
				bool pad=vUv.x<-2.;if(pad){vec3 q=texture2D(tSnow,wp.xz*1.7+wp.y*.9).rgb;float e=1.06-abs(vUv.y)-smoothstep(.25,.75,q.r)*.75;al=clamp(e/max(fwidth(e),.02)+.5,0.,1.);if(al<.05)discard;alb=vec3(.88,.91,.94);N=normalize(N+vec3(q.r-.5,0.,q.g-.5)*.9);top=true;}if(!top)N.y=-N.y*.4;
				float nl=max(dot(N,uSunDir)*.75+.25,0.),sh=shadow(wp,N*2.,0.);
				float back=pow(max(dot(-v,uSunDir),0.),6.)*.35;
				vec3 c=alb*(ambient(N)*vA*(pad?1.:1.9)+uSun*sh*(nl+back)*(pad?1.:1.35));
				gl_FragColor=vec4(finish(haze(c,wp)),al);}` });
		treeM.alphaToCoverage = true;
		const treeDepth = new THREE.ShaderMaterial({ side: THREE.DoubleSide, uniforms: { tB: { value: T.branch } }, vertexShader: 'varying vec2 vUv;void main(){vUv=uv;gl_Position=projectionMatrix*viewMatrix*instanceMatrix*vec4(position,1.);}', fragmentShader: '#include <packing>\nvarying vec2 vUv;uniform sampler2D tB;void main(){if(vUv.x>-.5&&texture2D(tB,vUv).a<.4)discard;gl_FragColor=packDepthToRGBA(gl_FragCoord.z);}' });
		const m4 = new THREE.Matrix4(), q4 = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0);
		const geos = [spruce(), spruce()];
		geos.forEach((g, k) => { const list = info.near.filter((t, i) => i % 2 === k), im = new THREE.InstancedMesh(g, treeM, list.length), dm = new THREE.InstancedMesh(g, treeDepth, list.length);
			list.forEach(([x, y, z, h, , ro], i) => { m4.compose(new THREE.Vector3(x, y, z), q4.setFromAxisAngle(up, ro), new THREE.Vector3(h / 10, h / 10, h / 10)); im.setMatrixAt(i, m4); dm.setMatrixAt(i, m4) }); im.frustumCulled = dm.frustumCulled = false; env.add(im); casters.add(dm) });

		// fairy lights on the marked trees
		{
			const p = [], c = []; const cols = [[1, .55, .2], [1, .55, .2], [1, .55, .2]];
			for (const [x, y, z, h, , , lit] of info.near) if (lit) for (let i = 0; i < 130; i++) { const t = (i + .5) / 130, a = i * .62, r = h * .275 * Math.pow(1 - t, .85) + .05; p.push(x + r * Math.cos(a), y + h * (.1 + .88 * t) - .1 * (1 - t), z + r * Math.sin(a)); c.push(...cols[i % 3]) }
			for (const l of info.lamps) { p.push(...l); c.push(-1, .5, .18) }
			const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(p, 3)); g.setAttribute('c', new THREE.Float32BufferAttribute(c, 3));
			const o = new THREE.Points(g, new THREE.ShaderMaterial({ transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, uniforms: { ps: World.pointScale },
				vertexShader: 'attribute vec3 c;varying vec3 k;uniform float ps;void main(){float lamp=step(c.r,0.);k=abs(c)*mix(1.,.55,lamp);vec4 m=modelViewMatrix*vec4(position,1.);gl_PointSize=clamp(ps*mix(.2,1.5,lamp)/-m.z,2.5,260.);gl_Position=projectionMatrix*m;gl_Position.z-=.0004*gl_Position.w;}',
				fragmentShader: 'varying vec3 k;void main(){float d=length(gl_PointCoord-.5)*2.;float a=pow(max(0.,1.-d),2.6)*.55+smoothstep(.34,.1,d)*step(.6,k.r)*.9;gl_FragColor=vec4(mix(k,vec3(1.,.9,.7),smoothstep(.3,.0,d)*step(.6,k.r))*a,1.);}' }));
			o.renderOrder = 8; env.add(o);
		}

		// ---------- surrounding forest: rendered spruces, eight views each ----------
		{
			const g = new THREE.PlaneGeometry(1, 1), n = info.far.length, a = new Float32Array(n * 4), b = new Float32Array(n * 2); info.far.forEach(([x, y, z, h, k, ro], i) => { a.set([x, y, z, h], i * 4); b.set([k, Math.sin(ro * 7) > 0 ? 1 : -1], i * 2) });
			const ig = new THREE.InstancedBufferGeometry(); ig.index = g.index; ig.setAttribute('position', g.attributes.position); ig.setAttribute('uv', g.attributes.uv); ig.setAttribute('t', new THREE.InstancedBufferAttribute(a, 4)); ig.setAttribute('k', new THREE.InstancedBufferAttribute(b, 2)); ig.instanceCount = n;
			const m = mat({ uniforms: { tF: { value: T.far } }, side: THREE.DoubleSide,
				vertexShader: 'attribute vec4 t;attribute vec2 k;varying vec2 vUv;varying vec3 wp;uniform vec3 uEye;void main(){vec2 d=normalize(uEye.xz-t.xz);float a=mod(floor(atan(-d.y,d.x)/.78539816+.5),8.);float s=t.w/10.;vec3 p=vec3(t.x,t.y,t.z)+vec3(d.y,0.,-d.x)*position.x*5.3*s;p.y+=((mix(.024,.98,uv.y)*10.6)-.15)*s;wp=p;vUv=vec2((a+uv.x)/8.,(1.-k.x)*.5+mix(.012,.490,uv.y));gl_Position=projectionMatrix*viewMatrix*vec4(p,1.);}',
				fragmentShader: 'varying vec2 vUv;varying vec3 wp;uniform sampler2D tF;void main(){vec4 t=texture2D(tF,vUv);float a=t.a*(1.+.25*max(0.,log2(max(fwidth(vUv.y)*1024.,1.))));a=clamp((a-.45)/max(fwidth(a),.02)+.5,0.,1.);if(a<.05)discard;gl_FragColor=vec4(finish(haze(t.rgb*t.rgb*2.,wp)),a);}' });
			m.alphaToCoverage = true; const o = new THREE.Mesh(ig, m); o.frustumCulled = false; env.add(o);
		}

		// ---------- sun shadow maps: static once, figures every frame ----------
		const sunCam = new THREE.OrthographicCamera(-52, 52, 26, -14, 1, 170); sunCam.position.copy(U.uSunDir.value).multiplyScalar(85); sunCam.lookAt(0, 0, 0); sunCam.updateMatrixWorld(); sunCam.updateProjectionMatrix();
		U.uShadowM.value.set(.5, 0, 0, .5, 0, .5, 0, .5, 0, 0, .5, .5, 0, 0, 0, 1).multiply(sunCam.projectionMatrix).multiply(sunCam.matrixWorldInverse.copy(sunCam.matrixWorld).invert());
		const rt = (w, h) => new THREE.WebGLRenderTarget(w, h, { minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, generateMipmaps: false });
		const stat = rt(low ? 2048 : 4096, low ? 1024 : 2048), dyn = rt(low ? 1024 : 2048, low ? 512 : 1024), white = new THREE.Color(1, 1, 1), old = new THREE.Color();
		U.tShadow.value = stat.texture; U.tShadowDyn.value = dyn.texture;
		const clearWhite = (t, f) => { R.getClearColor(old); const a = R.getClearAlpha(); R.setRenderTarget(t); R.setClearColor(white, 1); R.clear(); f(); R.setRenderTarget(null); R.setClearColor(old, a) };
		clearWhite(stat, () => R.render(casters, sunCam)); clearWhite(dyn, () => { });
		casters.children.forEach(o => o.material.dispose());
		const depthM = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking, side: THREE.DoubleSide }); sunCam.layers.set(1);
		const auto = R.autoClear;
		function dynamicShadows() { clearWhite(dyn, () => { S.overrideMaterial = depthM; R.autoClear = false; R.render(S, sunCam); R.autoClear = auto; S.overrideMaterial = null }) }

		// ---------- ice with a mirrored view of the scene ----------
		const mirror = new THREE.WebGLRenderTarget(low ? 512 : 1024, low ? 512 : 1024, { minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter, generateMipmaps: true }), mCam = new THREE.PerspectiveCamera(), mM = new THREE.Matrix4();
		const iceM = mat({ uniforms: { tR: { value: mirror.texture }, tI: { value: T.ice }, uM: { value: mM } }, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1,
			vertexShader: 'varying vec3 wp;varying vec4 rp;uniform mat4 uM;void main(){wp=position;rp=uM*vec4(position,1.);gl_Position=projectionMatrix*viewMatrix*vec4(position,1.);}',
			fragmentShader: `varying vec3 wp;varying vec4 rp;uniform sampler2D tR,tI;
			void main(){vec3 v=normalize(uEye-wp);vec3 i=texture2D(tI,wp.xz/24.).rgb;vec3 fine=texture2D(tI,wp.zx/7.+.37).rgb;
				float dust=smoothstep(.0,1.1,i.r*1.1+.22*(fine.r-.25))*.8;float crack=i.g;float rough=mix(.6,3.6,i.b*i.b+dust*.4);
				vec2 uv=rp.xy/rp.w+(vec2(i.b,fine.b)-.5)*.012;vec3 r=texture2D(tR,uv,rough).rgb;r=r*r*4.;
				float sh=shadow(wp,vec3(0.,1.,0.),0.),nl=uSunDir.y;float f=.035+.965*pow(1.-max(v.y,0.),5.);
				vec3 light=uAmb+uSun*nl*sh;vec3 deep=vec3(.030,.066,.085)*(.7+.6*fine.b)*light*.9;
				vec3 c=mix(deep,r,f*.92);c=mix(c,vec3(.72,.80,.86)*light,crack*.5*(1.-.5*f));
				c=mix(c,vec3(.86,.90,.94)*light+glitter(wp,v,sh*.4),dust);
				gl_FragColor=vec4(finish(haze(c,wp)),1.);}` });
		{
			const sh = new THREE.CircleGeometry(1, 96); sh.rotateX(-Math.PI / 2); sh.scale(7.5 * 1.17, 1, 6 * 1.17); sh.translate(21, ICE_Y, 6); const o = add(sh, iceM, 1);
			// the river is frozen as well
			const rv = World.river, p = [], ix = []; rv.forEach(([x, z], i) => { const a = rv[Math.max(0, i - 1)], b = rv[Math.min(rv.length - 1, i + 1)], l = Math.hypot(b[0] - a[0], b[1] - a[1]), nx = -(b[1] - a[1]) / l, nz = (b[0] - a[0]) / l; const k0 = Math.min(1, Math.max(0, (x - 6) / 6)), y = .04 + .1 * k0 * k0 * (3 - 2 * k0); for (const s of [1, -1]) p.push(x + nx * s * 1.9, y, z + nz * s * 1.9); if (i) { const k = i * 2; ix.push(k - 2, k - 1, k, k - 1, k + 1, k) } });
			const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(p, 3)); g.setIndex(ix); iceM.side = THREE.DoubleSide; const o2 = add(g, iceM, 1); World.iceMeshes = [o, o2];
		}
		const plane = new THREE.Plane(), clip = new THREE.Vector4(), qv = new THREE.Vector4(), e = new THREE.Vector3(), tgt = new THREE.Vector3(), fr = new THREE.Frustum(), pm = new THREE.Matrix4();
		const iceBox = new THREE.Box3(new THREE.Vector3(13, 0, -.5), new THREE.Vector3(29, .3, 12.5)), rivBox = new THREE.Box3(new THREE.Vector3(-28, 0, 6), new THREE.Vector3(15, .2, 27));
		function reflect() {
			C.updateMatrixWorld(); e.setFromMatrixPosition(C.matrixWorld); if (e.y < ICE_Y + .02) return;
			fr.setFromProjectionMatrix(pm.multiplyMatrices(C.projectionMatrix, C.matrixWorldInverse.copy(C.matrixWorld).invert())); const a = fr.intersectsBox(iceBox); if (!a && !fr.intersectsBox(rivBox)) return;
			const h = a ? ICE_Y : .04;
			// mirrored camera with its near plane on the ice
			mCam.position.set(e.x, 2 * h - e.y, e.z); C.getWorldDirection(tgt); tgt.y *= -1; mCam.up.set(0, 1, 0).applyQuaternion(C.quaternion); mCam.up.y *= -1; mCam.up.negate(); mCam.lookAt(tgt.add(mCam.position)); mCam.far = C.far; mCam.updateMatrixWorld(); mCam.projectionMatrix.copy(C.projectionMatrix);
			mM.set(.5, 0, 0, .5, 0, .5, 0, .5, 0, 0, .5, .5, 0, 0, 0, 1).multiply(mCam.projectionMatrix).multiply(mCam.matrixWorldInverse.copy(mCam.matrixWorld).invert());
			plane.set(up, -h + .01).applyMatrix4(mCam.matrixWorldInverse); clip.set(plane.normal.x, plane.normal.y, plane.normal.z, plane.constant); const pj = mCam.projectionMatrix.elements;
			qv.set((Math.sign(clip.x) + pj[8]) / pj[0], (Math.sign(clip.y) + pj[9]) / pj[5], -1, (1 + pj[10]) / pj[14]); clip.multiplyScalar(2 / clip.dot(qv)); pj[2] = clip.x; pj[6] = clip.y; pj[10] = clip.z + 1 - .003; pj[14] = clip.w;
			mCam.projectionMatrixInverse.copy(mCam.projectionMatrix).invert();
			World.iceMeshes.forEach(o => o.visible = false); World.hideInMirror.forEach(o => o.visible = false); U.uRaw.value = 1; const eye = U.uEye.value.clone(); U.uEye.value.copy(mCam.position);
			R.setRenderTarget(mirror); R.clear(); R.render(S, mCam); R.setRenderTarget(null);
			U.uRaw.value = 0; U.uEye.value.copy(eye); World.iceMeshes.forEach(o => o.visible = true); World.hideInMirror.forEach(o => o.visible = true);
		}
		let fcount = 0;
		return { isEnvironment: o => o === env, render(t) { U.uTime.value = t; C.updateMatrixWorld(); U.uEye.value.setFromMatrixPosition(C.matrixWorld); sky.position.copy(U.uEye.value); if (fcount % 2 === 0) dynamicShadows(); if (!low || fcount % 2 === 1) reflect(); fcount++; R.render(S, C) } };
	}
	return { load, build, terrain, pointScale: { value: 600 }, hideInMirror: [], river: [], iceMeshes: [], info: () => data.info };
})();
