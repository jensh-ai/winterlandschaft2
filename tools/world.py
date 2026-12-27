import bpy, numpy as np, math, sys, time
from mathutils import Vector
T0=time.time()
MODE='day';STAGE=sys.argv[1]
rng=np.random.default_rng(7)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc=bpy.context.scene

# ---------- noise ----------
P=np.random.default_rng(3).permutation(512); GA=np.random.default_rng(4).random(512)*2*np.pi
def perlin(x,y):
	xi=np.floor(x).astype(int);yi=np.floor(y).astype(int);xf=x-xi;yf=y-yi
	u=xf**3*(xf*(xf*6-15)+10);v=yf**3*(yf*(yf*6-15)+10)
	def g(a,b):
		h=GA[P[(P[(xi+a)&511]+yi+b)&511]];return np.cos(h)*(xf-a)+np.sin(h)*(yf-b)
	return ((g(0,0)*(1-u)+g(1,0)*u)*(1-v)+(g(0,1)*(1-u)+g(1,1)*u)*v)*1.4
def fbm(x,y,o=5,g=.5):
	s=0;a=1
	for i in range(o): s=s+a*perlin(x+i*17.3,y-i*9.1);x=x*2.03;y=y*2.03;a*=g
	return s
def ridged(x,y,o=6,g=.5):
	s=0;a=1;w=1
	for i in range(o):
		n=(1-abs(perlin(x+i*7.7,y+i*3.3)))**2;s=s+a*n*w;w=np.clip(n*1.4,0,1);x=x*2.07;y=y*2.07;a*=g
	return s
def sm(a,b,x): t=np.clip((x-a)/(b-a),0,1);return t*t*(3-2*t)

# ---------- terrain in app coordinates (x, z) ----------
import json
from scipy.spatial import cKDTree
CV=json.load(open('curves.json'));KP=cKDTree(np.array(sum(CV['paths'],[])));KR=cKDTree(np.array(CV['river']))
MX,MZ=20,-13; PX,PZ,PRX,PRZ=21,6,7.5,6
ICE,RICE=.15,.04
FEET=[]
def footline(x0,z0,x1,z1):
	n=int(math.hypot(x1-x0,z1-z0)/.62);dx,dz=(x1-x0),(z1-z0);l=math.hypot(dx,dz);dx/=l;dz/=l
	for i in range(n):
		s=(-1)**i*.13;w=.35*math.sin(i*.35);FEET.append((x0+dx*i*.62-dz*(s+w),z0+dz*i*.62+dx*(s+w),dx,dz))
footline(12.3,14.2,11.6,-1.2);footline(-1,8,8.5,-1.5);footline(-12,2.5,-14.5,-13);footline(-27,2,-24,-9);footline(-14,16,-6,23);footline(17,14,30,12)
def height(x,z,full=False):
	x=np.asarray(x,float);z=np.asarray(z,float)
	d=np.hypot(x-MX,(z-MZ)*1.1)
	m=13.5*np.maximum(1-sm(0,11,d),0)**1.2
	r=11.5*sm(6,-14,z)*sm(26.5,33,x)
	p=5*sm(-10,-1,x)*sm(17,15.5,x)*sm(-7.4+.9*np.sin(x*.7),-11.6+.7*np.sin(x*1.1+1),z)
	h=2.6*np.exp(-((x+16)**2/150+(z+19)**2/40))
	H=np.maximum.reduce([m,r,p,h])
	wx=x+1.2*fbm(x*.25,z*.25,3);wz=z+1.2*fbm(x*.25+40,z*.25,3)
	k=sm(.8,6,m)*(m>=np.maximum(r,p)-1)
	H=H+k*((ridged(wx*.2,wz*.2,6,.4)-1.1)*2.5);st=.9;q_=H/st+.5*fbm(x*.3,z*.3,3);H=H+k*st*.55*(np.floor(q_)+sm(.55,1,q_-np.floor(q_))-q_+.3)
	c=np.maximum(sm(.2,1.2,p)*sm(5,4.2,p)*sm(-3,0,x),sm(.3,2,r)*sm(11.2,9.5,r)*sm(33,31.5,x))
	H=H+c*((ridged(wx*.4,wz*.4,5,.38)-1.1)*1.1);q_=H/.7+.5*fbm(x*.4,z*.4,3);H=H+c*.35*(np.floor(q_)+sm(.55,1,q_-np.floor(q_))-q_+.3)
	e=np.sqrt(((x-PX)/PRX)**2+((z-PZ)/PRZ)**2);shore=sm(1.0,1.25,e)
	H=H+shore*(.2*fbm(x*.16,z*.16,3)+.05*fbm(x*.9,z*.6,4)+.3)
	out=np.maximum.reduce([-z-25,-x-42,x-42,(z-28)*.6,0*x])
	H=H+13*sm(0,75,out)+sm(0,20,out)*1.6*fbm(x*.05,z*.05,4)
	ins=np.maximum(abs(x)-46,abs(z)-30)<0;P2=np.stack([x[ins],z[ins]],1);dp=np.full(x.shape,9.);dr=np.full(x.shape,9.)
	if len(P2): dp[ins]=KP.query(P2)[0];dr[ins]=KR.query(P2)[0]
	b=sm(1.9,1.05,dr+.35*fbm(x*.6,z*.6,3));H=H*(1-b)-.25*b
	pn=sm(1.13,1.0,e);H=H*(1-pn)-.15*pn
	w=sm(.95,.5,dp+.16*fbm(x*1.6,z*1.6,3))*(1-b)*(1-pn);H=H-.09*w+.04*np.exp(-((dp-1.0)/.2)**2)*(1-b)*(1-pn)
	if full:
		for fx,fz,dx,dz in FEET:
			q=(abs(x-fx)<.5)&(abs(z-fz)<.5)
			if q.any():
				a=((x[q]-fx)*dx+(z[q]-fz)*dz)/.17;b2=((x[q]-fx)*-dz+(z[q]-fz)*dx)/.085;d2=np.sqrt(a*a+b2*b2);H[q]+=-.11*sm(1.15,.75,d2)+.03*np.exp(-((d2-1.35)/.25)**2)
		return H,w
	return H
hh=lambda x,z: float(height(np.array([float(x)]),np.array([float(z)]))[0])
# warped axis: dense inside the walkable map, sparse outside; u in 0..1
def warp(u,inner,outer,frac=.88):
	s=2*u-1;a=np.abs(s);k=np.clip((a-frac)/(1-frac),0,1);sl=inner/frac*(1-frac)
	return np.sign(s)*np.where(a<frac,a/frac*inner,inner+sl*k+(outer-inner-sl)*k**2.6)
WX=lambda u:warp(u,44,135);WZ=lambda u:warp(u,28,120)
# ---------- mesh helpers ----------
def mkmesh(name,v,f,mat,smooth=True,mi=None):
	me=bpy.data.meshes.new(name);v=np.asarray(v,np.float32);f=np.asarray(f,np.int32);n=f.shape[1]
	me.vertices.add(len(v));me.vertices.foreach_set('co',v.ravel())
	me.loops.add(f.size);me.loops.foreach_set('vertex_index',f.ravel())
	me.polygons.add(len(f));me.polygons.foreach_set('loop_start',np.arange(0,f.size,n,dtype=np.int32))
	for m in (mat if isinstance(mat,list) else [mat]): me.materials.append(m)
	if mi is not None: me.polygons.foreach_set('material_index',np.asarray(mi,np.int32))
	me.update(calc_edges=True)
	me.polygons.foreach_set('use_smooth',np.full(len(f),smooth));return me
def add(me,loc=(0,0,0),rot=0,s=1,parent=None):
	o=bpy.data.objects.new(me.name,me);sc.collection.objects.link(o);o.location=loc;o.rotation_euler=(0,0,rot) if np.isscalar(rot) else rot
	o.scale=(s,)*3 if np.isscalar(s) else s
	if parent:o.parent=parent
	return o
B=lambda x,y,z:(x,-z,y)      # three.js -> Blender axes
def tube(pts,rad,k=6,flat=1.0,lift=0):
	pts=np.asarray(pts,float);n=len(pts);t=np.gradient(pts,axis=0);t/=np.linalg.norm(t,axis=1)[:,None]+1e-9
	up=np.array([0,0,1.]);s=np.cross(t,up);l=np.linalg.norm(s,axis=1)[:,None];s=np.where(l<.05,[1,0,0],s/(l+1e-9));u=np.cross(s,t)
	a=np.arange(k)/k*2*np.pi;rad=np.broadcast_to(rad,(n,))
	v=pts[:,None]+rad[:,None,None]*(s[:,None]*np.cos(a)[None,:,None]+u[:,None]*np.sin(a)[None,:,None]*flat);v[...,2]+=lift
	i=np.arange(n-1)[:,None]*k;j=np.arange(k)[None];jj=(j+1)%k
	f=np.stack([i+j,i+jj,i+k+jj,i+k+j],-1).reshape(-1,4);return v.reshape(-1,3),f
def orient(v,f):
	# make faces point outwards: by signed volume for solids, upwards for sheets
	a,b,c=v[f[:,0]],v[f[:,1]],v[f[:,2]];d=v[f[:,-1]];k=v.mean(0);n=np.cross(c-a,d-b);ar=np.linalg.norm(n,axis=1).sum()/2+1e-12
	vol=((((a+c)/2-k)*n).sum())/6
	s=vol if abs(vol)>.02*ar**1.5 else n[:,2].sum()
	return f[:,::-1] if s<0 else f
class Acc:
	def __init__(s): s.v=[];s.f=[];s.m=[];s.n=0
	def add(s,v,f,m=0): f=orient(np.asarray(v,float),f);s.v.append(v);s.f.append(f+s.n);s.m.append(np.full(len(f),m));s.n+=len(v)
	def mesh(s,name,mat,smooth=True): return mkmesh(name,np.concatenate(s.v),np.concatenate(s.f),mat,smooth,np.concatenate(s.m))
def blob(r,seg=48,nz=.03,fr=1.5,sd=0):
	a=np.linspace(0,2*np.pi,seg,endpoint=False);b=np.linspace(.001,np.pi-.001,seg//2)
	A,Bb=np.meshgrid(a,b);d=np.stack([np.sin(Bb)*np.cos(A),np.sin(Bb)*np.sin(A),np.cos(Bb)],-1)
	n=fbm(d[...,0]*fr+sd+d[...,2]*fr,d[...,1]*fr+sd*2-d[...,2]*fr*.7,5,.55);v=(d*(r*(1+nz*n))[...,None]).reshape(-1,3)
	m=seg//2;i=np.arange(m-1)[:,None]*seg;j=np.arange(seg)[None];jj=(j+1)%seg
	return v,np.stack([i+j,i+seg+j,i+seg+jj,i+jj],-1).reshape(-1,4)
def box(w,d,h,c=(0,0,0),bev=0):
	x,y,z=w/2,d/2,h/2;v=np.array([[a*x,b*y,e*z] for e in(-1,1) for b in(-1,1) for a in(-1,1)],float)+c
	f=np.array([[0,2,3,1],[4,5,7,6],[0,1,5,4],[2,6,7,3],[0,4,6,2],[1,3,7,5]]);return v[f.ravel()],np.arange(24).reshape(6,4)

# ---------- materials ----------
def mat(name):
	m=bpy.data.materials.new(name);m.use_nodes=True;nt=m.node_tree;return m,nt,nt.nodes.get('Principled BSDF') or next(n for n in nt.nodes if n.type=='BSDF_PRINCIPLED')
def nd(nt,t,inp={},**k):
	n=nt.nodes.new(t)
	for a,b in k.items(): setattr(n,a,b)
	for a,b in inp.items(): n.inputs[a].default_value=b
	return n
def simple(name,c,r=.7,noise=0,scale=20,stretch=(1,1,1),bump=0,**kw):
	m,nt,b=mat(name);b.inputs['Base Color'].default_value=(*c,1);b.inputs['Roughness'].default_value=r
	for k,v in kw.items(): b.inputs[k.replace('_',' ')].default_value=v
	if noise or bump:
		tc=nd(nt,'ShaderNodeTexCoord');mp=nd(nt,'ShaderNodeMapping',{'Scale':stretch});nt.links.new(tc.outputs['Object'],mp.inputs[0])
		n=nd(nt,'ShaderNodeTexNoise',{'Scale':scale,'Detail':8,'Roughness':.65});nt.links.new(mp.outputs[0],n.inputs['Vector'])
		if noise:
			r_=nd(nt,'ShaderNodeValToRGB');e=r_.color_ramp.elements;e[0].position=.3;e[1].position=.7
			e[0].color=(*[x*(1-noise) for x in c],1);e[1].color=(*[min(1,x*(1+noise)) for x in c],1)
			nt.links.new(n.outputs[0],r_.inputs[0]);nt.links.new(r_.outputs[0],b.inputs['Base Color'])
		if bump:
			bp=nd(nt,'ShaderNodeBump',{'Strength':bump,'Distance':.02});nt.links.new(n.outputs[0],bp.inputs['Height']);nt.links.new(bp.outputs[0],b.inputs['Normal'])
	return m
def snowify(nt,b,fine=1.):
	b.inputs['Base Color'].default_value=(.9,.925,.95,1);b.inputs['Roughness'].default_value=.55
	b.inputs['Specular IOR Level'].default_value=.35
	g=nd(nt,'ShaderNodeNewGeometry')
	n1=nd(nt,'ShaderNodeTexNoise',{'Scale':9*fine,'Detail':6,'Roughness':.7});n2=nd(nt,'ShaderNodeTexNoise',{'Scale':140*fine,'Detail':3})
	nt.links.new(g.outputs['Position'],n1.inputs['Vector']);nt.links.new(g.outputs['Position'],n2.inputs['Vector'])
	b1=nd(nt,'ShaderNodeBump',{'Strength':.35,'Distance':.05});b2=nd(nt,'ShaderNodeBump',{'Strength':.45,'Distance':.004})
	nt.links.new(n1.outputs[0],b1.inputs['Height']);nt.links.new(n2.outputs[0],b2.inputs['Height']);nt.links.new(b1.outputs[0],b2.inputs['Normal']);nt.links.new(b2.outputs[0],b.inputs['Normal'])
	return g
snow,nt,b=mat('snow');snowify(nt,b)
b.inputs['Subsurface Weight'].default_value=.0
# ground: snow with rock showing on steep faces
gm,nt,b=mat('ground');g=snowify(nt,b);out=next(n for n in nt.nodes if n.type=='OUTPUT_MATERIAL')
rk=nd(nt,'ShaderNodeBsdfPrincipled',{'Roughness':.85})
rn=nd(nt,'ShaderNodeTexNoise',{'Scale':2.6,'Detail':14,'Roughness':.7});nt.links.new(g.outputs['Position'],rn.inputs['Vector'])
cr=nd(nt,'ShaderNodeValToRGB');e=cr.color_ramp.elements;e[0].position=.32;e[0].color=(.03,.032,.037,1);e[1].position=.72;e[1].color=(.23,.22,.215,1)
nt.links.new(rn.outputs[0],cr.inputs[0]);nt.links.new(cr.outputs[0],rk.inputs['Base Color'])
rb=nd(nt,'ShaderNodeBump',{'Strength':1,'Distance':.25});nt.links.new(rn.outputs[0],rb.inputs['Height']);nt.links.new(rb.outputs[0],rk.inputs['Normal'])
sx=nd(nt,'ShaderNodeSeparateXYZ');nt.links.new(g.outputs['Normal'],sx.inputs[0])
ns=nd(nt,'ShaderNodeTexNoise',{'Scale':1.1,'Detail':9,'Roughness':.7});nt.links.new(g.outputs['Position'],ns.inputs['Vector'])
ma=nd(nt,'ShaderNodeMath',{1:.55},operation='MULTIPLY_ADD');nt.links.new(ns.outputs[0],ma.inputs[0]);nt.links.new(sx.outputs[2],ma.inputs[2])
mr=nd(nt,'ShaderNodeMapRange',{'From Min':.82,'From Max':.9});nt.links.new(ma.outputs[0],mr.inputs['Value'])
mx=nd(nt,'ShaderNodeMixShader');nt.links.new(mr.outputs[0],mx.inputs[0]);nt.links.new(rk.outputs[0],mx.inputs[1]);nt.links.new(b.outputs[0],mx.inputs[2]);nt.links.new(mx.outputs[0],out.inputs[0])
# ice: dark, reflective, dusted with snow, cracked
ice,nt,b=mat('ice');out=next(n for n in nt.nodes if n.type=='OUTPUT_MATERIAL')
b.inputs['Base Color'].default_value=(.035,.075,.095,1);b.inputs['IOR'].default_value=1.31;b.inputs['Specular IOR Level'].default_value=.9
g=nd(nt,'ShaderNodeNewGeometry')
n=nd(nt,'ShaderNodeTexNoise',{'Scale':.45,'Detail':9,'Roughness':.68,'Distortion':.6});nt.links.new(g.outputs['Position'],n.inputs['Vector'])
du=nd(nt,'ShaderNodeMapRange',{'From Min':.5,'From Max':.68,'To Max':.85});nt.links.new(n.outputs[0],du.inputs['Value'])
vo=nd(nt,'ShaderNodeTexVoronoi',{'Scale':.55},feature='DISTANCE_TO_EDGE')
dn=nd(nt,'ShaderNodeTexNoise',{'Scale':1.4,'Detail':5});nt.links.new(g.outputs['Position'],dn.inputs['Vector'])
mixv=nd(nt,'ShaderNodeVectorMath',operation='MULTIPLY_ADD');mixv.inputs[1].default_value=(.9,.9,0);nt.links.new(dn.outputs[1],mixv.inputs[0]);nt.links.new(g.outputs['Position'],mixv.inputs[2]);nt.links.new(mixv.outputs[0],vo.inputs['Vector'])
ck=nd(nt,'ShaderNodeMapRange',{'From Min':0,'From Max':.012,'To Min':.55,'To Max':0});nt.links.new(vo.outputs[0],ck.inputs['Value'])
mxx=nd(nt,'ShaderNodeMath',operation='MAXIMUM');nt.links.new(du.outputs[0],mxx.inputs[0]);nt.links.new(ck.outputs[0],mxx.inputs[1])
ro=nd(nt,'ShaderNodeMapRange',{'From Min':.3,'From Max':.7,'To Min':.04,'To Max':.22});nt.links.new(n.outputs[0],ro.inputs['Value']);nt.links.new(ro.outputs[0],b.inputs['Roughness'])
sb=nd(nt,'ShaderNodeBsdfDiffuse',{'Color':(.85,.89,.93,1)});mx=nd(nt,'ShaderNodeMixShader');nt.links.new(mxx.outputs[0],mx.inputs[0]);nt.links.new(b.outputs[0],mx.inputs[1]);nt.links.new(sb.outputs[0],mx.inputs[2]);nt.links.new(mx.outputs[0],out.inputs[0])
needle=simple('needle',(.028,.065,.03),.55,noise=.45,scale=.9)
bark=simple('bark',(.11,.07,.045),.9,noise=.5,scale=6,stretch=(1,1,.2),bump=.8)
wood=simple('logs',(.23,.115,.05),.7,noise=.55,scale=7,stretch=(.12,1,1),bump=.6)
dark=simple('darkwood',(.07,.04,.025),.75,noise=.4,scale=8,bump=.4)
stone=simple('stone',(.2,.18,.16),.9,noise=.5,scale=5,bump=1)
coal=simple('coal',(.012,.012,.013),.6,bump=.5,scale=30)
felt=simple('felt',(.02,.02,.024),.95,bump=.4,scale=90)
carrot=simple('carrot',(.75,.2,.03),.5,noise=.3,scale=14,bump=.3)
wool=simple('wool',(.45,.025,.03),.95,noise=.25,scale=60,bump=1)
icicle=simple('icicle',(.9,.96,1),.08,Transmission_Weight=1.0,IOR=1.31)
def emis(name,c,s):
	m,nt,b=mat(name);b.inputs['Base Color'].default_value=(0,0,0,1);b.inputs['Emission Color'].default_value=(*c,1);b.inputs['Emission Strength'].default_value=s;return m
NIGHT=MODE=='night'
win=emis('window',(1,.4,.09),3.4 if NIGHT else 3.6);flame=emis('flame',(1,.42,.1),12 if NIGHT else 14)
bulb=emis('bulb',(1,.45,.12),9 if NIGHT else 14);bulb.cycles.emission_sampling='NONE'

def light(name,loc,e,c=(1,.46,.15),r_=.12,parent=None):
	l=bpy.data.lights.new(name,'POINT');l.energy=e;l.color=c;l.shadow_soft_size=r_;o=bpy.data.objects.new(name,l);sc.collection.objects.link(o);o.location=loc
	if parent:o.parent=parent
E=1. if NIGHT else .9
def planks(name,c): return simple(name,c,.75,noise=.55,scale=5,stretch=(1,1,1),bump=.5)
redw=planks('redwood',(.33,.03,.025));tan=planks('tanwood',(.36,.25,.15));brown=planks('brown',(.12,.065,.035));plaster=simple('plaster',(.72,.66,.55),.9,noise=.12,scale=3,bump=.5)
blue=simple('blueroof',(.012,.05,.15),.45,noise=.4,scale=6,bump=.4);grey=simple('greyroof',(.16,.15,.15),.8,noise=.4,scale=5,bump=.5);shut=simple('shutter',(.03,.1,.36),.5,noise=.2,scale=8,bump=.2)
def house(ox,oy,rot,w,d,h,rh,wall,trim,roof,wins=(),door=None,style='h',cover=.5,thick=.3,chim=None,ice_=True,ov=.45,z0=None,glow=60):
	root=bpy.data.objects.new('house',None);sc.collection.objects.link(root);root.location=(ox,oy,(min(hh(ox+a*w/2,oy+b*d/2) for a in(-1,1) for b in(-1,1)) if z0 is None else z0)-.05);root.rotation_euler=(0,0,rot)
	ac=Acc()
	def P_(v,side):
		v=np.asarray(v,float);u,n,z=v[:,0],v[:,1],v[:,2]
		return np.stack({'f':(u,-d/2-n,z),'b':(-u,d/2+n,z),'r':(w/2+n,u,z),'l':(-w/2-n,-u,z)}[side],1)
	def bx(side,u,z,bw,bh,n=.05,m=1,n0=0.):
		v,f=box(bw,n,bh,(u,n0+n/2,z));ac.add(P_(v,side),f[:,::-1],m)
	v,f=box(w,d,h,(0,0,h/2));ac.add(v,f,0)
	for s in(-1,1):
		v=np.array([[s*w/2,-d/2,h],[s*w/2,d/2,h],[s*w/2,d/4,h+rh/2],[s*w/2,0,h+rh]]);ac.add(v,np.array([[0,1,2,3]]),0)
	L={'f':w,'b':w,'r':d,'l':d}
	for sd in 'frl':
		W_=L[sd];gab=sd in 'rl';top=h+(rh if gab else 0)
		hw=lambda z:W_/2 if (z<h or not gab) else W_/2*max(0,1-(z-h)/rh)
		if style=='h':
			z=.12
			while z<top-.15: q=hw(z+.12);bx(sd,rng.normal(0,.01),z,2*q,.215,.035+rng.uniform(0,.02),0);z+=.23
		elif style=='v':
			for u in np.arange(-W_/2+.12,W_/2,.24):
				t_=h+(rh*(1-abs(u)/(W_/2))-.1 if gab else 0);bx(sd,u,t_/2,.215,t_-rng.uniform(0,.05),.035+rng.uniform(0,.025),0)
		else:
			for z in(.1,h/2,h-.09): bx(sd,0,z,W_,.2,.07)
			for u in np.linspace(-W_/2+.1,W_/2-.1,5 if not gab else 4): bx(sd,u,h/2,.18,h,.07)
			if gab:
				bx(sd,0,h+rh*.45,.18,rh*.9,.07);bx(sd,0,h+rh*.42,W_*.55,.18,.07)
		if gab:
			for s in(-1,1):
				l=math.hypot(W_/2,rh);v,f=box(l,.09,.2,(0,.045,0));a_=math.atan2(rh,W_/2)*-s;u0=v[:,0].copy();v[:,0],v[:,2]=u0*math.cos(a_)-v[:,2]*math.sin(a_)+s*W_/4,u0*math.sin(a_)+v[:,2]*math.cos(a_)+h+rh/2-.08;ac.add(P_(v,sd),f,1)
		for s in(-1,1): bx(sd,s*(W_/2-.06),h/2,.16,h,.08)
	for sd,u,z,ww,wh in wins:
		bx(sd,u,z,ww,wh,.06,2)
		for a,b,c_,e_ in((0,wh/2,ww+.2,.12),(0,-wh/2,ww+.28,.12),(-ww/2,0,.12,wh),(ww/2,0,.12,wh),(0,0,.06,wh),(0,.1,ww,.06)): bx(sd,u+a,z+b,c_,e_,.13)
		if style=='t':
			for s in(-1,1): bx(sd,u+s*(ww*.5+.32),z,.45,wh+.1,.12,7)
		v,f=blob(1,24,.12,2,u);v=v*[ww*.62,.1,.07]+[u,.12,z-wh/2+.09];ac.add(P_(v,sd),f,4)
		o=P_(np.array([[u,.7,z]]),sd)[0]
		if glow: light('w',tuple(o),glow*E*ww*wh,r_=.35,parent=root)
	if door:
		sd,u=door;bx(sd,u,1.05,1.0,2.1,.08,1)
		for s in(-1,1): bx(sd,u+s*.55,1.08,.13,2.2,.13,1)
		bx(sd,u,2.2,1.25,.14,.13,1)
	an=math.atan2(rh,d/2);sl=math.hypot(d/2,rh)+ov
	for s in(-1,1):
		N,M=34,44;UU,TT=np.meshgrid(np.linspace(0,1,N),np.linspace(-1,1,M),indexing='ij');px=UU*sl;py=TT*(w/2+ov)
		tile=.085+.035*(1-(px/.32)%1)*-1+.02*np.abs(np.sin(py*math.pi/.3+(np.floor(px/.32)%2)*1.57))
		ed=np.clip(np.minimum((1-UU)*sl/.22,(1-abs(TT))*(w/2+ov)/.22),0,1);nn=fbm(px*.55+s*7+ox,py*.55+oy,4)
		co_=sm(-.12,.2,nn+(cover-.5)*2+.55*(.5-UU));sn_=thick*np.sqrt(1-(1-ed)**2)*(1+.3*fbm(px*.9+s*3,py*.9,3))*co_+.12*co_-.06*(1-co_)+.04;sn_=np.where(sn_>.06,.06+(sn_-.06)*sm(-.02,.16,UU),sn_)
		def pt(T): return np.stack([py,s*(px*math.cos(an)+T*math.sin(an)),h+rh+.03-px*math.sin(an)+T*math.cos(an)],-1).reshape(-1,3)
		bt=pt(0*UU);tp=pt(tile);sp=pt(sn_);f=gridfaces(N,M);f=f if s<0 else f[:,::-1]
		ac.add(bt,f,1);ac.add(tp,f,3);ac.add(sp,f,4)
		for ring in(np.arange(M)+(N-1)*M,np.arange(N)*M,np.arange(N)*M+M-1):
			m=len(ring);j=np.arange(m-1);qf=np.stack([j,j+1,j+1+m,j+m],-1);ac.add(np.concatenate([bt[ring],tp[ring]]),qf,1);ac.add(np.concatenate([tp[ring],np.maximum(sp[ring],tp[ring]-[0,0,.03])]),qf,4)
		if ice_:
			for i in range(int(w*7)):
				x_=rng.uniform(-w/2-ov+.1,w/2+ov-.1);l=rng.uniform(.1,.6)**1.3;yy=s*(sl-.03)*math.cos(an);zz=h+rh-(sl-.03)*math.sin(an)+.04
				v,f=tube([[x_,yy,zz],[x_,yy,zz-l*.5],[x_,yy,zz-l]],[.032,.018,.002],6);ac.add(v,f,5)
	v,f=tube(np.stack([np.linspace(-w/2-ov+.1,w/2+ov-.1,30),0*np.linspace(0,1,30),h+rh+.13+.05*np.sin(np.arange(30)*.9)],1),.2*thick/.3,10,.7)
	if cover>.35: ac.add(v,f,4)
	if chim is not None:
		v,f=box(.8,.8,2.2,(chim,.25*d/2,h+rh*.75+.6));ac.add(v,f,6);v,f=box(1,1,.18,(chim,.25*d/2,h+rh*.75+1.7));ac.add(v,f,6);v,f=blob(1,28,.1,2,5);ac.add(v*[.55,.55,.2]+[chim,.25*d/2,h+rh*.75+1.85],f,4)
	add(ac.mesh('house',[wall,trim,win,roof,snow,icicle,stone,shut]),parent=root);return root
def corner(p,rot,cx,cy): # centre from a known ground corner in local coordinates
	c,s=math.cos(rot),math.sin(rot);return p[0]-(c*cx-s*cy),p[1]-(s*cx+c*cy)
# ---------- spruce ----------
def spruce(seed,H=10.,dens=1.45):
	r=np.random.default_rng(seed);ac=Acc();tr=[];lv=34
	v,f=tube([[.05*math.sin(i*.7),.05*math.cos(i),H*i/12] for i in range(13)],np.linspace(.15,.015,13),8);ac.add(v,f,1)
	for i in range(lv):
		t=(i+.5)/lv;L0=H*.27*(1-t)**.8+.12;nb=max(4,int(8-4*t))
		for k in range(nb):
			az=2*np.pi*(k/nb+i*.382)+r.normal(0,.18);L=L0*r.uniform(.72,1.12);z0=H*(.07+.92*t)+r.normal(0,.05)
			d=np.array([math.cos(az),math.sin(az),0]);side=np.array([-d[1],d[0],0]);s=np.linspace(0,1,7)
			sl=.45*t-.28;zc=L*(sl*s-.32*s**2*(1-t)+.16*s**4)
			p=d*(s*L)[:,None];p[:,2]=z0+zc
			v,f=tube(p,np.linspace(.028,.006,7)*(1.3-t),4);ac.add(v,f,1)
			tw=[(p,L)]
			nt_=max(4,int(L*6.5*dens))
			for j in range(nt_):
				u=.12+.86*(j+r.random())/nt_;o=np.array([np.interp(u,s,p[:,q]) for q in range(3)])
				l=(.42*L*(1-u)**.8+.1)*r.uniform(.7,1.15);sg=1 if j%2 else -1
				w=np.linspace(0,1,5)[:,None];dr=side*sg*.8+d*.65;q_=o+dr*l*w;q_[:,2]+=-(.22*l)*w[:,0]**1.5+r.normal(0,.02);tw.append((q_,l))
			for c,l in tw:
				n=int(l*75*dens)+6;u=r.random(n)*(len(c)-1);iu=np.minimum(u.astype(int),len(c)-2);fr=(u-iu)[:,None]
				o=c[iu]*(1-fr)+c[iu+1]*fr;ax=c[iu+1]-c[iu];ax/=np.linalg.norm(ax,axis=1)[:,None]
				rd=r.normal(size=(n,3));rd[:,2]*=.6;rd-=ax*(rd*ax).sum(1)[:,None];rd/=np.linalg.norm(rd,axis=1)[:,None]+1e-6
				nd_=ax*.75+rd*.8;nd_*=r.uniform(.05,.095,n)[:,None];wd=np.cross(ax,rd)*.0085
				tr.append(np.stack([o-wd,o+wd,o+nd_],1))
				# snow load on top of the twig
				if r.random()<.74:
					m=len(c);e=np.linspace(0,1,m);wv=(.024+.036*min(l,1))*np.sqrt(np.clip(e*3,0.05,1))*np.clip((1.04-e)*3,.12,1)*r.uniform(.6,1.35,m)
					v,f=tube(c,wv,6,.55,.022);ac.add(v,f,2)
	n=np.concatenate(tr);o=len(n);nm=mkmesh(f'needles{seed}',n.reshape(-1,3),np.arange(o*3).reshape(-1,3),needle,False)
	return nm,ac.mesh(f'spruce{seed}',[needle,bark,snow])
SP=[spruce(1),spruce(2),spruce(5)]
# ---------- bare tree with snow ----------
def bare(seed):
	r=np.random.default_rng(seed);ac=Acc()
	def br(o,d,L,rad,dep):
		m=5;p=[o];dd=d.copy()
		for i in range(m-1): dd=dd+r.normal(0,.13,3)+np.array([0,0,.05]);dd/=np.linalg.norm(dd);p.append(p[-1]+dd*L/(m-1))
		p=np.array(p);v,f=tube(p,np.linspace(rad,rad*.6,m),8 if dep>3 else 5);ac.add(v,f,0)
		if abs(dd[2])<.9 and rad<.09: v,f=tube(p,np.linspace(rad,rad*.6,m)*.95+.006,5,.7,rad*.75+.004);ac.add(v,f,1)
		if dep==0: return
		for i in range(4 if dep>1 else 5):
			k=r.integers(2,m);q=dd*.7+r.normal(0,.55,3);q[2]=abs(q[2])*.7+.12;q/=np.linalg.norm(q);br(p[k],q,L*r.uniform(.55,.8),max(rad*.5,.006),dep-1)
	br(np.zeros(3),np.array([0,0,1.]),2.3,.17,4);return ac.mesh('bare',[bark,snow])
# ---------- ground ----------
root_objs=lambda:set(sc.collection.objects)
def gridfaces(n,m):
	i=np.arange(n-1)[:,None]*m;j=np.arange(m-1)[None];return np.stack([i+j,i+m+j,i+m+j+1,i+j+1],-1).reshape(-1,4)
def groundgrid(nu,nv,full):
	U_,V_=np.meshgrid(np.linspace(0,1,nu),np.linspace(0,1,nv));x=WX(U_);z=WZ(V_);H,w=height(x.ravel(),z.ravel(),True);return U_,V_,x,z,H.reshape(x.shape),w.reshape(x.shape)
if STAGE=='maps':
	import cv2
	# web mesh + height field for walking
	U_,V_,x,z,H,w=groundgrid(385,257,True);H.astype('<f4').tofile('out/ground.f32')
	gx=np.linspace(-44,44,705);gz=np.linspace(-28,28,449);X,Z=np.meshgrid(gx,gz);h=height(X.ravel(),Z.ravel()).reshape(X.shape)
	e=((X-PX)/PRX)**2+((Z-PZ)/PRZ)**2;h=np.where(e<1.06,np.maximum(h,ICE),h);dr=KR.query(np.stack([X.ravel(),Z.ravel()],1))[0].reshape(X.shape);h=np.where((dr<2)&(e>1),np.maximum(h,RICE),h)
	np.clip(np.round((h+2)*2000),0,65535).astype('<u2').tofile('out/walk.u16')
	# world-space normal map and material mask from the full-detail height field
	NU,NV=4096,2560;N_=np.zeros((NV,NU,3),np.float32);M_=np.zeros((NV,NU),np.float32)
	u=(np.arange(NU)+.5)/NU;v=(np.arange(NV)+.5)/NV;X,Z=np.meshgrid(WX(u),WZ(v));H=np.zeros_like(X);
	for i in range(0,NV,320): a,b=height(X[i:i+320].ravel(),Z[i:i+320].ravel(),True);H[i:i+320]=a.reshape(-1,NU);M_[i:i+320]=b.reshape(-1,NU)
	dx=np.gradient(H,axis=1)/np.gradient(X,axis=1);dz=np.gradient(H,axis=0)/np.gradient(Z,axis=0);l=1/np.sqrt(dx*dx+dz*dz+1)
	n=np.stack([-dx*l,-dz*l],-1);img=np.dstack([M_,.5+.5*n[...,1],.5+.5*n[...,0]]);cv2.imwrite('out/ground_n.webp',(np.clip(img,0,1)*255+.5).astype(np.uint8),[cv2.IMWRITE_WEBP_QUALITY,90])
	print('maps',time.time()-T0);sys.exit()
if STAGE in('bake','test','bakev'):
	U_,V_,x,z,H,w=groundgrid(1700,1060,True);v=np.stack([x,-z,H],-1).reshape(-1,3);f=gridfaces(1060,1700);me=mkmesh('ground',v,f,gm)
	uv=me.uv_layers.new(name='uv');uu=np.stack([U_,1-V_],-1).reshape(-1,2)[f.ravel()];uv.data.foreach_set('uv',uu.astype(np.float32).ravel());GROUND=add(me);print('ground n',me.polygons[1000].normal[:],time.time()-T0)
	t=np.linspace(0,2*np.pi,97)[:-1];v=np.concatenate([[[PX,-PZ,ICE]],np.stack([PX+PRX*1.08*np.cos(t),-PZ+PRZ*1.08*np.sin(t),0*t+ICE],1)]);add(mkmesh('ice',v,np.array([[0,i+1,(i+1)%96+1] for i in range(96)]),ice,False))
keep=set(sc.collection.objects)
E=.9
BULBS=[]
class _FX: pass
# ---------- log cabin on the plateau ----------
root=bpy.data.objects.new('cabin',None);sc.collection.objects.link(root);hx,hz=11.2,-14.6;root.location=B(hx,hh(hx,hz)-.1,hz);root.rotation_euler=(0,0,.12);root.scale=(1.15,)*3
w,d,h,rhh=4.6,3.8,2.5,1.9;ac=Acc();lr=.125
def log(a,b,r_=lr,m=0):
	p=np.linspace(a,b,6);v,f=tube(p,r_*(1+rng.normal(0,.03,6)),12);ac.add(v,f,m)
	for e,s in ((p[0],-1),(p[-1],1)):
		ax=(p[-1]-p[0])/np.linalg.norm(p[-1]-p[0]);vv,ff=tube([e,e+ax*s*.004],[r_,.001],12);ac.add(vv,ff,1)
nl=int(h/(2*lr*.93))
for i in range(nl):
	z=lr+i*2*lr*.93
	for s in(-1,1):
		log(np.array([-w/2-.25,s*d/2,z]),np.array([w/2+.25,s*d/2,z]));log(np.array([s*w/2,-d/2-.25,z+lr*.9]),np.array([s*w/2,d/2+.25,z+lr*.9]))
i=0
while True:
	z=h+i*2*lr*.93;hw=w/2*(1-(z-h)/rhh)
	if hw<.2: break
	for s in(-1,1): log(np.array([-hw,s*d/2,z]),np.array([hw,s*d/2,z]))
	i+=1
F=-d/2-lr  # front plane (towards the camera)
for cx in(-1.45,1.45):
	v,f=box(.95,.05,.95,(cx,F-.02,1.4));ac.add(v,f,2)
	for bx,bz,bw,bh in[(0,.5,1.12,.1),(0,-.5,1.2,.12),(-.5,0,.1,1.05),(.5,0,.1,1.05),(0,0,.05,.95),(0,0,.95,.05)]:
		v,f=box(bw,.12,bh,(cx+bx,F-.05,1.4+bz));ac.add(v,f,1)
	v,f=blob(1,32,.12,2,cx);ac.add(v*[.6,.1,.07]+[cx,F-.1,.99],f,4)
v,f=box(1,.1,2,(0,F-.03,1.05));ac.add(v,f,1)
v,f=box(.4,.06,.4,(0,F-.08,1.6));ac.add(v,f,2)
for bx in(-.55,.55): v,f=box(.12,.16,2.15,(bx,F-.05,1.08));ac.add(v,f,0)
v,f=box(1.22,.16,.12,(0,F-.05,2.15));ac.add(v,f,0)
v,f=box(.7,.7,2.2,(1.15,.7,h+rhh*.75));ac.add(v,f,3)
v,f=blob(1,32,.1,2,5);ac.add(v*[.44,.44,.2]+[1.15,.7,h+rhh*.75+1.12],f,4)
# roof boards and a thick rounded snow blanket
ov=.55;an=math.atan2(rhh,w/2);sl=math.hypot(w/2,rhh)+ov
for s in(-1,1):
	N,M=40,40;u=np.linspace(0,1,N);t=np.linspace(-1,1,M);UU,TT=np.meshgrid(u,t,indexing='ij')
	for th,mi in((.07,1),(0,4)):
		px=UU*sl;py=TT*(d/2+ov)
		if mi==4:
			ed=np.clip(np.minimum((1-UU)*sl/.3,(1-abs(TT))*(d/2+ov)/.3),0,1);T_=.42*np.sqrt(1-(1-ed)**2)*(1+.22*fbm(px*.8+s*5,py*.8,4))+.075;px=px+.1*sm(.8,1,UU)*(1+fbm(py*2,px*0,3))
		else: T_=0*UU+.07
		X_=s*(px*math.cos(an)+T_*math.sin(an));Z_=h+rhh+.06-px*math.sin(an)+T_*math.cos(an)
		bot=np.stack([s*(UU*sl)*math.cos(an),py,h+rhh+.06-UU*sl*math.sin(an)],-1).reshape(-1,3);top=np.stack([X_,py,Z_],-1).reshape(-1,3)
		f=gridfaces(N,M);ac.add(top,f,mi)
		if mi==1: ac.add(bot,f,mi)
		k=np.concatenate([np.arange(M)*1+(N-1)*M]);
		for ring in(k,np.arange(N)*M,np.arange(N)*M+M-1):
			m=len(ring);vv=np.concatenate([bot[ring],top[ring]]);j=np.arange(m-1);ac.add(vv,np.stack([j,j+1,j+1+m,j+m],-1),mi)
	for i in range(34):
		y0=rng.uniform(-d/2-ov+.1,d/2+ov-.1);l=rng.uniform(.08,.5)**1.2;bx=s*(sl-.03)*math.cos(an);bz=h+rhh-(sl-.03)*math.sin(an)+.05
		v,f=tube([[bx,y0,bz],[bx,y0,bz-l*.5],[bx,y0,bz-l]],[.028,.016,.002],7);ac.add(v,f,5)
add(ac.mesh('cabin',[wood,dark,win,stone,snow,icicle]),parent=root)

bm=None
# ---------- village, same places and sizes as in the app ----------
Q=-math.pi/2
def H_(x,z,ry,w,d,h,rh,*a,**k): house(x,-z,ry+Q,d,w,h,rh,*a,**k)
_hh=hh
hh=lambda x,y:_hh(x,-y)       # house() works in Blender axes
W4=lambda a,b:[('r',-a,b,.75,.85),('r',a,b,.75,.85)]
H_(-35.5,-1,.25,5,4,3.5,2.2,plaster,dark,blue,W4(1.45,1.45)+[('r',0,3.5,.75,.85),('f',0,1.5,.8,.9),('l',0,2,.8,.9)],('r',0),style='t',cover=.55,thick=.26)
H_(-27.5,-3.5,-.12,4.2,4.2,3.2,2.3,redw,dark,blue,W4(1.25,1.45)+[('r',0,3.3,.65,.7),('f',0,1.45,.8,.9)],('r',0),style='h',cover=.55,thick=.3)
H_(-30,-13,.05,4.4,3.8,4.8,2.6,brown,dark,grey,W4(1.3,1.5)+W4(1.1,3.7)+[('r',0,5.5,.6,.7),('f',0,3.6,.75,.85)],('r',0),cover=.95,thick=.35,chim=-.9)
H_(-8.6,-13,0,3.0,3.6,4.3,2.3,brown,dark,grey,[('r',-.75,3.3,.65,.8),('r',.75,3.3,.65,.8),('r',.85,1.4,.65,.8),('r',0,4.9,.5,.6)],('r',-.4),cover=.95,thick=.33,chim=-.9)
H_(-5.4,-13.4,0,3.0,3.6,4.9,2.3,brown,dark,grey,[('r',-.75,3.7,.65,.8),('r',.75,3.7,.65,.8),('r',.85,1.5,.65,.8),('r',0,5.5,.5,.6)],('r',-.4),cover=.95,thick=.33)
hh=_hh
def stall(x,z,ry,wm,rm):
	ac=Acc()
	def pl(w,d,h,c,m=0): v,f=box(w,d,h,c);ac.add(v,f,m)
	for u in np.arange(-1.2,1.21,.2): pl(.19,.06+rng.uniform(0,.02),2.2,(u,.9,1.1));pl(.19,.06+rng.uniform(0,.02),.95,(u,-.9,.48))
	for s in(-1,1):
		for q in np.arange(-.8,.81,.2): pl(.06+rng.uniform(0,.02),.19,2.2,(s*1.25,q,1.1))
		pl(.12,.12,2.35,(s*1.25,-.9,1.15),2)
	pl(2.5,.55,.07,(0,-.78,1.0),2)
	an=.15;R=lambda v,o=0:np.stack([v[:,0],v[:,1]*math.cos(an)-v[:,2]*math.sin(an),v[:,1]*math.sin(an)+v[:,2]*math.cos(an)+2.36],1)
	for u in np.arange(-1.45,1.46,.24): v,f=box(.23,2.5,.07,(u,0,0));ac.add(R(v),f,1)
	N,M=26,30;A,Bb=np.meshgrid(np.linspace(-1,1,N),np.linspace(-1,1,M),indexing='ij');ed=np.clip(np.minimum((1-abs(A))*1.55/.25,(1-abs(Bb))*1.25/.25),0,1)
	T_=.03+.24*np.sqrt(1-(1-ed)**2)*(1+.3*fbm(A*2+x,Bb*2,3));ac.add(R(np.stack([A*1.52,Bb*1.27,T_],-1).reshape(-1,3)),gridfaces(N,M),3)
	for i in range(12):
		v,f=blob(.1,10,.05,2,i);ac.add(v+[-1.0+i*.18,-.75+.1*(i%2),1.12],f,[4,5,6][i%3])
	v,f=box(.16,.16,.22,(0,-.35,1.95));ac.add(v,f,7)
	add(ac.mesh('stall',[wm,rm,dark,snow,carrot,wool,plaster,flame]),B(x,hh(x,z)-.03,z),ry);light('st',(x+.5*math.sin(ry),-(z+.5*math.cos(ry)),hh(x,z)+1.75),60)
stall(-28,9,.35,redw,redw);stall(-14,10.5,-.35,redw,redw);stall(-21,7.5,0,tan,tan)
# igloo, garden, bridge
_ig=0
# ---------- igloo with a heart sign ----------
ac=Acc();N,M=44,110;T_,F_=np.meshgrid(np.linspace(0,1,N),np.linspace(0,2*np.pi,M),indexing='ij')
row=T_*6;gr_=np.minimum(abs(row-np.round(row))*8,1)*np.minimum(abs(((F_*16/2/np.pi+.5*(np.floor(row)%2))+.5)%1-.5)*9,1);R1=2.1*(1-.035*(1-gr_)+.02*fbm(T_*9,F_*3,3));th=T_*np.pi/2
ac.add(np.stack([R1*np.cos(th)*np.cos(F_),R1*np.cos(th)*np.sin(F_),R1*np.sin(th)],-1).reshape(-1,3),gridfaces(N,M),0)
a_=np.linspace(0,np.pi,24);ring=lambda r_,y_:np.stack([r_*np.cos(a_),0*a_+y_,r_*np.sin(a_)*1.1],1)
rs=[ring(.95,-1.5),ring(.98,-2.9),ring(.68,-2.95),ring(.66,-1.6)]
for i in range(3): ac.add(np.concatenate([rs[i],rs[i+1]]),gridfaces(2,24),0)
v,f=box(.1,.1,3,(2.7,-.4,1.4));ac.add(v,f,1);v,f=box(1.5,.07,1.0,(2.7,-.47,2.6));ac.add(v,f,1);v,f=box(1.36,.03,.86,(2.7,-.52,2.6));ac.add(v,f,3)
t=np.linspace(0,2*np.pi,41)[:-1];hx=16*np.sin(t)**3;hz=13*np.cos(t)-5*np.cos(2*t)-2*np.cos(3*t)-np.cos(4*t);v=np.stack([2.7+hx*.019,0*t-.56,2.62+hz*.019],1);v=np.vstack([v,[2.7,-.56,2.6]])
ac.add(v,np.array([[40,i,(i+1)%40,(i+1)%40] for i in range(40)])[:0].reshape(0,4),2)
me=mkmesh('heart',v,np.array([[40,i,(i+1)%40] for i in range(40)]),wool)
x,zz=-15,-18;y=-zz;z=hh(x,zz);add(ac.mesh('igloo',[snow,bark,wool,plaster]),(x,y,z-.1),.5,.8);add(me,(x,y,z-.1),.5,.8);light('ig',(x+.4,y-.75,z+.5),30*E,r_=.2)


cx,cz=-19,-10.5;cy=hh(cx,cz);Rg=2.75
F_=np.linspace(0,2*np.pi,90,endpoint=False);pr=[(Rg-.3,.0),(Rg-.26,.26),(Rg-.12,.36),(Rg+.04,.34),(Rg+.16,.2),(Rg+.24,-.4)]
v=np.concatenate([np.stack([(r_+.04*fbm(F_*4,F_*0+r_,3))*np.cos(F_),(r_+.04*fbm(F_*4,F_*0+r_,3))*np.sin(F_),0*F_+z_+.04*fbm(F_*3,F_*0+9,3)],1) for r_,z_ in pr]);f=np.array([[i*90+j,i*90+(j+1)%90,(i+1)*90+(j+1)%90,(i+1)*90+j] for i in range(5) for j in range(90)])
add(mkmesh('rim',v,f,snow),B(cx,cy,cz))
ac=Acc();hb=3.2;bw=1.8;arch=lambda u:.25+.9*math.cos(u/hb*math.pi/2)
for u in np.arange(-hb,hb+.01,.2):
	v,f=box(.175,bw,.07);a_=math.atan(-.9*math.pi/2/hb*math.sin(u/hb*math.pi/2));x_=v[:,0].copy();v[:,0]=x_*math.cos(a_)-v[:,2]*math.sin(a_)+u;v[:,2]=x_*math.sin(a_)+v[:,2]*math.cos(a_)+arch(u)-.03;ac.add(v,f,0)
for s in(-1,1):
	us=np.linspace(-hb,hb,9);ys=s*(bw/2-.05)
	for i,u in enumerate(us):
		v,f=box(.1,.1,1.15,(u,ys,arch(u)+.45));ac.add(v,f,0);v,f=blob(1,14,.1,2,i);ac.add(v*[.09,.09,.06]+[u,ys,arch(u)+1.04],f,1)
		if i:
			a,b=us[i-1],u
			for z1,z2 in((.92,.92),(.1,.85) if i<5 else (.85,.1)): v,f=tube([[a,ys,arch(a)+z1],[b,ys,arch(b)+z2]],.035,6);ac.add(v,f,0)
	t=np.linspace(-hb,hb,50);v,f=tube(np.stack([t,0*t+ys,[arch(q)+.97 for q in t]],1),.05*(1+.3*fbm(t*2,t*0+s,3)),6,.8);ac.add(v,f,1)
	t=np.linspace(-hb,hb,24);v,f=tube(np.stack([t,0*t+ys*.95,[arch(q)-.13 for q in t]],1),.1,8);ac.add(v,f,0)
add(ac.mesh('bridge',[tan,snow]),(2,-12.5,.12),math.atan2(-.945,.327))
BRY=.12
# ---------- snowman ----------
sr=bpy.data.objects.new('snowman',None);sc.collection.objects.link(sr);x,z=11,-3;sr.location=B(x,hh(x,z)-.1,z);sr.rotation_euler=(0,0,.22);sr.scale=(.72,)*3
ac=Acc()
for i,(r_,y) in enumerate([(.95,.8),(.7,2.12),(.5,3.12)]): v,f=blob(r_,64,.07,2.2,i*3.1);ac.add(v+[0,0,y],f,0)
fr=lambda x_,y_,c,r_:[x_,-math.sqrt(max(r_*r_-x_*x_-(y_-c)**2,0)),y_]
for s in(-1,1): v,f=blob(.062,16,.25,2,s);ac.add(v+fr(s*.17,3.26,3.12,.5),f,1)
for i in range(6): a_=-.75+i*.3;v,f=blob(.036,12,.3,2,i);ac.add(v+fr(math.sin(a_)*.3,3.12-.05-math.cos(a_)*.2,3.12,.5),f,1)
for y in(1.8,2.15,2.48): v,f=blob(.065,16,.25,2,y);ac.add(v+fr(0,y,2.12,.7),f,1)
v,f=tube([[0,-.42,3.1],[.01,-.7,3.09],[.0,-1.02,3.05]],[.075,.05,.006],12);ac.add(v,f,2)
for p,rr in[([[0,0,3.5],[0,.0,3.55]],[.56,.56]),([[0,0,3.52],[0,0,4.1]],[.35,.38]),([[0,0,4.1],[0,0,4.101]],[.38,.001]),([[0,0,3.55],[0,0,3.551]],[.56,.3]),([[0,0,3.5],[0,0,3.499]],[.56,.3])]:
	p=np.array(p,float);v,f=tube(p,rr,40);ac.add(v,f,3)
v,f=blob(.36,40,.1,2,9);ac.add(v*[1,1,.22]+[0,0,4.12],f,0)
v,f=tube([[0,0,3.56],[0,0,3.68]],[.375,.372],40);ac.add(v,f,4)
a_=np.linspace(0,2*np.pi,60);v,f=tube(np.stack([.5*np.cos(a_),.5*np.sin(a_),2.76+.03*np.sin(a_*3)],1),.12*(1+.12*np.sin(a_*9)),12);ac.add(v,f,4)
v,f=tube([[.2,-.55,2.72],[.26,-.72,2.45],[.28,-.76,2.1],[.3,-.77,1.75]],[.11,.13,.14,.15],12,.35);ac.add(v*[1,1,1],f,4)
def twig(o,d,L,r_,dep):
	p=[np.array(o,float)];dd=np.array(d,float)
	for i in range(5): dd=dd+rng.normal(0,.12,3);dd/=np.linalg.norm(dd);p.append(p[-1]+dd*L/5)
	v,f=tube(p,np.linspace(r_,r_*.5,6),6);ac.add(v,f,5)
	if dep:
		for k in(3,4,5): twig(p[k],dd+rng.normal(0,.5,3),L*.35,r_*.5,dep-1)
twig([.6,0,2.35],[.9,-.1,.55],1.15,.032,1);twig([-.6,0,2.35],[-.9,-.15,.2],1.1,.032,1)
add(ac.mesh('snowman',[snow,coal,carrot,felt,wool,bark]),parent=sr)


# ---------- lantern posts around the pond ----------
ac=Acc()
v,f=tube([[0,0,-.3],[0.01,0,1],[0,0,2.15]],[.06,.055,.05],8);ac.add(v,f,0)
v,f=tube([[-.1,0,2.02],[.42,0,2.02]],.03,6);ac.add(v,f,0)
for a1,b1 in((-.09,-.09),(.09,-.09),(-.09,.09),(.09,.09)): v,f=box(.018,.018,.3,(.36+a1,b1,1.75));ac.add(v,f,1)
v,f=box(.24,.24,.025,(.36,0,1.59));ac.add(v,f,1);v,f=tube([[.36,0,1.9],[.36,0,2.0]],[.17,.03],4);ac.add(v,f,1)
v,f=blob(1,16,0);ac.add(v*[.03,.03,.07]+[.36,0,1.72],f,2)
v,f=blob(1,24,.15,2,2);ac.add(v*[.1,.1,.07]+[0,0,2.18],f,3);v,f=blob(1,24,.12,2,3);ac.add(v*[.15,.15,.06]+[.36,0,2.0],f,3)
lm=ac.mesh('lamp',[bark,coal,flame,snow])

LAMPS=[(13.0,8.2,0),(13.9,1.2,-.3),(20.2,-1.1,-1.4),(28.0,.2,3.5)]+[(a,b,math.atan2(-(9-b),-19-a)) for a,b in CV['lamps'][:16]]+[(a,b,-1.2) for a,b in CV['lamps'][16:]]
for x,z,ro in LAMPS:
	y=hh(x,z);add(lm,B(x,y,z),ro);c,s=math.cos(ro),math.sin(ro);light('lp',(x+.36*c,-z+.36*s,y+1.72),45*E,r_=.06)
# ---------- wooden sled in the foreground ----------
ac=Acc()
for s in(-1,1):
	v,f=tube([[-.7,s*.27,.04],[.4,s*.27,.03],[.62,s*.27,.1],[.72,s*.27,.25],[.66,s*.27,.38]],.022,8);ac.add(v,f,0)
	for x_ in(-.45,.3): v,f=box(.05,.04,.27,(x_,s*.27,.17));ac.add(v,f,0)
for i in range(5): v,f=box(1.15,.095,.025,(-.05,-.24+i*.12,.32));ac.add(v,f,0)
v,f=tube([[.66,-.27,.38],[.66,.27,.38]],.018,8);ac.add(v,f,0)
v,f=blob(1,60,.16,2.5,4);ac.add(v*[.38,.2,.06]+[-.2,.03,.34],f,1)
x,z=12.75,7.9;add(ac.mesh('sled',[simple('sledwood',(.42,.2,.075),.5,noise=.35,scale=9,stretch=(.15,1,1),bump=.3),snow]),B(x,hh(x,z)+.0,z),.55)


for x,z,sd,s in[(7.2,-6.5,12,1),(23.8,-2.6,5,.8)]: add(bare(sd),B(x,hh(x,z)-.1,z),0,s)

# ---------- trees ----------
NEAR=[]
def tree(x,z,h,lit=0): NEAR.append((x,hh(x,z)-.1,z,h,int(rng.integers(3)),float(rng.random()*6.28),lit))
for x,z,h,l in[(4.8,-4.6,6.6,0),(1.5,-1,5.2,0),(-1,-6,6.5,0),(-2.5,2.5,8.2,0),(-4.5,-2,4.6,0),(-3,-23.5,9,0),(14.5,-23,7,0),(30.6,-4.5,5.4,0),(6.4,-17.5,5.6,1),(-17,12.4,5,0),(-10.5,7.5,6,0),(-8.2,10,6.8,0),(-11.5,10.6,4.6,0),(-25,12.3,4,0),(-38,-21,9.5,0),(-31,-23,8.5,0),(-22,-23.5,10,0),(-11,-22.5,8,0),(-37,18,5.5,0),(-33,22,4.5,0),(24,20,5.5,0),(36,18,7,0),(-12,20.5,4.5,0),(28.5,14.5,5.5,0),(11.5,14.9,4.8,1),(-20.3,-10.9,3.6,1),(-17.7,-10.2,2.6,0),(39.4,-4,5,0),(-39,7,6.5,0),(-24.5,-19,6.5,0)]: tree(x,z,h,l)
FAR=[];tries=0
while len(FAR)<620 and tries<30000:
	tries+=1;x=rng.uniform(-112,112);z=rng.uniform(-100,90);o=max(-z-26,-x-43,x-43,z-29)
	sunny=max(-x-43,z-29)>max(-z-26,x-43)     # keep the low sun free
	if o<(16 if sunny else 0) or o>62: continue
	if perlin(np.array([x*.045]),np.array([z*.045]))[0]<(.02 if sunny else -.14): continue
	if any((x-a[0])**2+(z-a[2])**2<8 for a in FAR): continue
	FAR.append((x,hh(x,z)-.2,z,rng.uniform(4,7) if sunny else rng.uniform(6.5,13),int(rng.integers(2)),float(rng.random()*6.28)))
print('far',len(FAR),time.time()-T0)
# ---------- light ----------
wd=bpy.data.worlds.new('w');sc.world=wd;wd.use_nodes=True;nt=wd.node_tree;bg=next(n for n in nt.nodes if n.type=='BACKGROUND')
sky=nd(nt,'ShaderNodeTexSky')
try: sky.sky_type='MULTIPLE_SCATTERING'
except Exception as ex: print(ex)
sky.sun_disc=False;sky.sun_elevation=math.radians(-1.5 if NIGHT else 5);sky.sun_rotation=math.radians(-105);sky.altitude=900
tn=nd(nt,'ShaderNodeMix',data_type='RGBA',blend_type='MULTIPLY');tn.inputs[0].default_value=1;tn.inputs[7].default_value=(.42,.7,1.05,1) if NIGHT else (1,1,1,1)
nt.links.new(sky.outputs[0],tn.inputs[6]);nt.links.new(tn.outputs[2],bg.inputs[0]);bg.inputs[1].default_value=.42 if NIGHT else .34
if not NIGHT:
	s=bpy.data.lights.new('sun','SUN');s.energy=5.5;s.angle=math.radians(1.2);s.color=(1,.62,.36);o=bpy.data.objects.new('sun',s);sc.collection.objects.link(o)
	az=math.radians(212);el=math.radians(17);dv=Vector((math.cos(az)*math.cos(el),math.sin(az)*math.cos(el),math.sin(el)));o.rotation_euler=dv.to_track_quat('Z','Y').to_euler()


def cyc(spp,bounces=4):
	sc.render.engine='CYCLES';c=sc.cycles;c.device='CPU';c.samples=spp;c.max_bounces=bounces;c.diffuse_bounces=bounces;c.glossy_bounces=1;c.transmission_bounces=2;c.sample_clamp_indirect=3;c.caustics_reflective=False;c.caustics_refractive=False;c.use_light_tree=True;c.use_adaptive_sampling=True;c.adaptive_threshold=.03
	sc.view_settings.view_transform='Raw';sc.sequencer_colorspace_settings if 0 else None
statics=[o for o in sc.collection.objects if o not in keep and o.type=='MESH']
def spawn(L):
	for x,y,z,h,k,ro,*_ in L:
		for me in SP[k]: add(me,(x,-z,y),ro,h/10)
exec(open('assets.py' if STAGE in('assets','pano','far','branch') else 'stages.py').read())
