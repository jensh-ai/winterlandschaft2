# Panorama, spruce impostors and branch cards. Executed inside world.py.
import OpenEXR,cv2
for o in list(sc.collection.objects):
	if o.name!='sun': o.hide_render=True
im_=sc.render.image_settings
try: im_.media_type='MULTI_LAYER_IMAGE'
except Exception: pass
im_.file_format='OPEN_EXR_MULTILAYER';im_.color_depth='32';sc.view_layers[0].use_pass_z=True
def shoot(w,h,spp,transp=True):
	cyc(spp,5);sc.cycles.use_denoising=True;sc.render.film_transparent=transp;sc.render.resolution_x=w;sc.render.resolution_y=h;sc.render.filepath='/tmp/'+STAGE+'.exr'
	bpy.ops.render.render(write_still=True);ch={n:v.pixels for p in OpenEXR.File('/tmp/'+STAGE+'.exr',separate_channels=True).parts for n,v in p.channels.items()}
	g_=lambda e:next(v for n,v in ch.items() if n.endswith(e))
	return np.stack([g_('Combined.R'),g_('Combined.G'),g_('Combined.B'),g_('Combined.A')],-1),g_('Depth.Z')
def bleed(a):    # spread colour into transparent texels so mipmaps get no dark fringe
	al=np.clip(a[...,3:4],0,1);acc=a[...,:3].copy();w_=al[...,0].copy()
	for s in(2,6,20,60):
		B1=cv2.GaussianBlur(acc,(0,0),s);W1=cv2.GaussianBlur(w_,(0,0),s);u=(w_<.4)&(W1>1e-4);acc=acc.copy();acc[u]=(B1/np.maximum(W1,1e-6)[...,None]*np.maximum(w_,.4)[...,None])[u];w_=np.where(u,.4,w_)
	return acc/np.maximum(w_,1e-3)[...,None],al
def save(fn,rgb,al,scale):
	q=np.sqrt(np.clip(rgb/scale,0,1));cv2.imwrite(fn,(np.dstack([q[...,::-1],al])*255+.5).clip(0,255).astype(np.uint8),[cv2.IMWRITE_WEBP_QUALITY,88])
cam=bpy.data.cameras.new('c');co=bpy.data.objects.new('c',cam);sc.collection.objects.link(co);sc.camera=co
sunl=sc.collection.objects['sun'];t=time.time()

def panorama():
	vis=[];r2=np.concatenate([[44.5],np.exp(np.linspace(math.log(45),math.log(420),280))]);A,Rr=np.meshgrid(np.linspace(0,2*np.pi,1200),r2);x=Rr*np.cos(A);z=Rr*np.sin(A)
	hf=lambda x,z:height(x.ravel(),z.ravel()).reshape(x.shape)+sm(90,330,np.hypot(x,z))*(16+14*fbm(x*.008,z*.008,3))
	y=hf(x,z);y[0]=-30;vis.append(add(mkmesh('pg',np.stack([x,-z,y],-1).reshape(-1,3),gridfaces(281,1200),snow)))
	A,Rr=np.meshgrid(np.linspace(0,2*np.pi,2600),np.linspace(420,1100,240));x=Rr*np.cos(A);z=Rr*np.sin(A);en=sm(420,760,Rr)*(.62+.38*np.clip(-np.sin(A)*1.3+.3,-.6,1))
	y=en*(70+165*(ridged(x*.0042+3,z*.0042+1,8,.5)-.45))-5;vis.append(add(mkmesh('alps',np.stack([x,-z,y],-1).reshape(-1,3),gridfaces(240,2600),gm)))
	n=0
	while n<1500:
		R=rng.uniform(92,330);a_=rng.uniform(0,2*np.pi);x=R*math.cos(a_);z=R*math.sin(a_)
		if perlin(np.array([x*.02]),np.array([z*.02]))[0]<-.1: n+=.3;continue
		y=float(hf(np.array([[x]]),np.array([[z]]))[0,0]);k=int(rng.integers(3));ro=rng.random()*6;hgt=rng.uniform(8,16)
		for m_ in SP[k]: vis.append(add(m_,(x,-z,y-.2),ro,hgt/10))
		n+=1
	cam.type='PANO';cam.panorama_type='EQUIRECTANGULAR';cam.latitude_min=math.radians(-10);cam.latitude_max=math.radians(60);cam.longitude_min=-math.pi;cam.longitude_max=math.pi;cam.clip_end=5000
	co.location=(0,0,6);co.rotation_euler=(math.pi/2,0,0)       # centre looks along app -z
	a,d=shoot(4096,796,96,False);sky_=d>5000;hz=np.array([.62,.60,.66]);dd=cv2.GaussianBlur(cv2.erode(np.minimum(d,900).astype(np.float32),np.ones((3,3))),(0,0),1.5)
	f=1-np.exp(-np.maximum(dd-18,0)/700);f=np.where(sky_,f*np.interp(np.linspace(60,-10,796),[0,25,60],[1,.3,0])[:,None],f)[...,None];c=a[...,:3]*(1-f)+hz*f
	cv2.imwrite('out/pano.jpg',(np.sqrt(np.clip(c/2,0,1))*255+.5).astype(np.uint8)[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,90])
	for o in vis: bpy.data.objects.remove(o)

def impostors():         # lit by the same sun, eight view directions
	pl=add(mkmesh('pl',[[-60,-60,0],[60,-60,0],[60,60,0],[-60,60,0]],[[0,1,2,3]],snow));pl.visible_camera=False
	cam.type='ORTHO';cam.ortho_scale=10.6;at_=np.zeros((1024,2048,4),np.float32)
	for k in range(2):
		T_=[add(m_,(0,0,-.1)) for m_ in SP[k]]
		for i in range(8):
			a_=i*math.pi/4;co.location=(40*math.cos(a_),40*math.sin(a_),5.15);co.rotation_euler=(math.pi/2,0,a_+math.pi/2)
			a,_=shoot(512,1024,48);at_[k*512:(k+1)*512,i*256:(i+1)*256]=cv2.resize(a,(256,512),interpolation=cv2.INTER_AREA)
		for o in T_: bpy.data.objects.remove(o)
	c,al=bleed(at_);save('out/far.webp',c,al,2);bpy.data.objects.remove(pl)

def branch(seed,L=2.55):
	r=np.random.default_rng(seed);ac=Acc();tr=[];s=np.linspace(0,1,9);p=np.stack([s*L,.05*np.sin(s*5+seed),0*s],1);v,f=tube(p,np.linspace(.03,.006,9),6);ac.add(v,f,1);tw=[(p,L)];N=36
	for j in range(N):
		u=.05+.93*(j+r.random())/N;o=np.array([np.interp(u,s,p[:,q]) for q in range(3)]);l=(.42*L*(1-u)**.8+.12)*r.uniform(.75,1.15);sg=1 if j%2 else -1;w=np.linspace(0,1,6)[:,None]
		q_=o+np.array([.68,sg*.8,0])*l*w;q_[:,2]+=-.1*l*w[:,0]**1.5;tw.append((q_,l))
		for jj in range(3): u2=.35+.2*jj;b0=o+np.array([.68,sg*.8,0])*l*u2;l2=l*.32*(1.2-u2);s2=1 if jj%2 else -1;d2=np.array([.68+.3*s2,sg*.8-.6*s2*sg,0]);tw.append((b0+d2/np.linalg.norm(d2)*l2*w,l2))
	for c,l in tw:
		n=int(l*420)+14;u=r.random(n)*(len(c)-1);iu=np.minimum(u.astype(int),len(c)-2);fr=(u-iu)[:,None];o=c[iu]*(1-fr)+c[iu+1]*fr;ax=c[iu+1]-c[iu];ax/=np.linalg.norm(ax,axis=1)[:,None]
		rd=r.normal(size=(n,3));rd-=ax*(rd*ax).sum(1)[:,None];rd/=np.linalg.norm(rd,axis=1)[:,None]+1e-6;nd_=(ax*.75+rd*.8)*r.uniform(.06,.115,n)[:,None];wd=np.cross(ax,rd)*.0042;tr.append(np.stack([o-wd,o+wd,o+nd_],1))
		if r.random()<.82 and l>.1:
			m=max(6,int(l*55));e=np.linspace(0,1,m);c=np.stack([np.interp(e,np.linspace(0,1,len(c)),c[:,q]) for q in range(3)],1);lump=np.clip(.42+1.0*fbm(e*l*9+r.random()*50,e*0+r.random()*9,4),.03,1.2)
			wv=(.017+.036*min(l,1))*np.sqrt(np.clip(e*5,.05,1))*np.clip((1.02-e)*5,.1,1)*lump;v,f=tube(c+np.stack([0*e,.012*fbm(e*l*7,e*0+3,2),0*e],1),wv,8,.6,.03);ac.add(v,f,2)
	n=np.concatenate(tr);return mkmesh('bn',n.reshape(-1,3),np.arange(len(n)*3).reshape(-1,3),needle,False),ac.mesh('bb',[needle,bark,snow])

def branches():          # seen from above and from below, evenly lit
	sunl.hide_render=True;nt_=sc.world.node_tree
	for l in list(bg.inputs[0].links): nt_.links.remove(l)
	bg.inputs[0].default_value=(1,1,1,1);bg.inputs[1].default_value=1
	at_=np.zeros((1536,2048,4),np.float32);cam.type='ORTHO';cam.sensor_fit='HORIZONTAL';cam.ortho_scale=2.7
	for k in range(2):
		T_=[add(m_) for m_ in branch(20+k)]
		for i in range(2):
			co.location=(1.35,0,5 if i==0 else -5);co.rotation_euler=(0,0,0) if i==0 else (math.pi,0,0)
			a,_=shoot(1024,768,96);at_[k*768:(k+1)*768,i*1024:(i+1)*1024]=a[::-1] if i else a      # both sides share one layout
		for o in T_: bpy.data.objects.remove(o)
	c,al=bleed(at_);save('out/branch.webp',c,al,1)

if STAGE in('assets','pano'): panorama();print('pano',time.time()-t,flush=True)
if STAGE in('assets','far'): impostors();print('impostors',time.time()-t,flush=True)
if STAGE in('assets','branch'): branches();print('branches',time.time()-t,flush=True)
