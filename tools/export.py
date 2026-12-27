import numpy as np,cv2,json,os,shutil
O='../site/world/';rng=np.random.default_rng(1)
def pack(name,b):       # raw bytes as lossless RGB image: loads everywhere, no special file type
	b=np.frombuffer(b,np.uint8);n=len(b);w=1024;h=-(-n//(3*w));p=np.zeros(w*h*3,np.uint8);p[:n]=b;cv2.imwrite(O+name+'.png',p.reshape(h,w,3)[...,::-1],[cv2.IMWRITE_PNG_COMPRESSION,9]);return n
info=json.load(open('layout.json'));SUN=np.array([1,.62,.36])*5.5/np.pi
info['nGround']=pack('ground',open('out/ground.f32','rb').read());info['nWalk']=pack('walk',open('out/walk.u16','rb').read())
# --- merged static objects
d=np.load('static.npz');V=d['V'];F=d['F'];M=d['M'];N=d['N'];names=list(d['names'])
rest=np.maximum(d['T']-d['S'],0)
V=np.stack([V[:,0],V[:,2],-V[:,1]],1);N=np.stack([N[:,0],N[:,2],-N[:,1]],1)
ALB={'logs':(.26,.13,.058),'darkwood':(.085,.05,.032),'window':(1,.4,.09),'stone':(.2,.18,.16),'snow':(.9,.925,.95),'icicle':(.8,.87,.93),'plaster':(.72,.66,.55),'blueroof':(.03,.1,.3),'shutter':(.03,.1,.36),'redwood':(.36,.035,.03),'brown':(.15,.082,.045),'greyroof':(.16,.15,.15),'carrot':(.75,.2,.03),'wool':(.5,.03,.035),'flame':(1,.42,.1),'tanwood':(.38,.27,.17),'bark':(.13,.085,.058),'coal':(.015,.015,.017),'felt':(.022,.022,.026),'sledwood':(.45,.22,.085)}
TYP={'snow':0,'logs':1,'darkwood':1,'redwood':1,'brown':1,'tanwood':1,'sledwood':1,'bark':1,'shutter':1,'window':3,'flame':4,'icicle':5}
vm=np.zeros(len(V),int);vm[F.ravel()]=np.repeat(M,3)
keep=np.zeros(len(V),bool);keep[F.ravel()]=1;ix=np.cumsum(keep)-1;F=ix[F];V=V[keep];N=N[keep];rest=rest[keep];vm=vm[keep]
alb=np.array([ALB[n] for n in names])[vm];typ=np.array([TYP.get(n,2) for n in names])[vm]
# order triangles by material, then vertices by first use (better compression)
F=F[np.argsort(M,kind='stable')];u,first=np.unique(F.ravel(),return_index=True);order=u[np.argsort(first)];inv=np.empty(len(V),int);inv[order]=np.arange(len(V));F=inv[F]
V,N,rest,alb,typ=[a[order] for a in(V,N,rest,alb,typ)]
# vertices below the snow are black: give them the light of their neighbours above it
wk=np.frombuffer(open('out/walk.u16','rb').read(),'<u2').reshape(449,705)/2000.-2;gi=np.clip(((V[:,0]+44)*8).round().astype(int),0,704);gj=np.clip(((V[:,2]+28)*8).round().astype(int),0,448)
bad=V[:,1]<wk[gj,gi]+.03;E_=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);E_=np.concatenate([E_,E_[:,::-1]])
for _ in range(6):
	k=bad[E_[:,0]]&~bad[E_[:,1]]
	if not k.any(): break
	a=np.zeros_like(rest);c=np.zeros(len(V));np.add.at(a,E_[k,0],rest[E_[k,1]]);np.add.at(c,E_[k,0],1);g_=c>0;rest[g_]=a[g_]/c[g_,None];bad=bad&~g_
# plank corners touching each other and roof snow edges are occluded at the vertex but not in between:
# lift them to what similarly oriented neighbours receive
rr=np.hypot(V[:,0]+19,V[:,2]+10.5);rim=(vm==names.index('snow'))&(rr>2.3)&(rr<3.2)&(V[:,1]<wk[gj,gi]+.6);N[rim]*=np.where((N[rim,1]<0),-1,1)[:,None];rest[rim]=np.maximum(rest[rim],[.25,.36,.55])
from scipy.spatial import cKDTree
lum=rest.mean(1);D_,I_=cKDTree(V).query(V,k=48,distance_upper_bound=.55,workers=-1);I_=np.where(np.isfinite(D_),I_,np.arange(len(V))[:,None])
ok=(N[I_]*N[:,None]).sum(-1)>.75;L_=np.where(ok,lum[I_],np.nan);tgt=np.nanpercentile(L_,72,axis=1);best=np.nanargmin(np.abs(L_-tgt[:,None]),1);src=I_[np.arange(len(V)),best]
up_=lum<lum[src]*.92;rest[up_]=rest[src[up_]]*.92
q=lambda a,s:np.clip(np.round(a*s),0,255).astype(np.uint8)
info['nv']=len(V);info['nt']=len(F);info['posScale']=600
pack('objects',np.round(V*600).astype('<i2').T.tobytes()+np.round(np.clip(N,-1,1)*127).astype(np.int8).T.tobytes()+q(np.sqrt(np.clip(rest/4,0,1)),255).T.tobytes()+q(alb**(1/2.2),255).T.tobytes()+typ.astype(np.uint8).tobytes()+np.diff(F.astype('<i4').ravel(),prepend=0).astype('<i4').tobytes())
print('objects',len(V),len(F),'rest med',np.median(rest,0))
# --- ground light: sky, lamps and bounce at 2k, direct sun at 4k
sg=np.load('sg.npy').astype(np.float32);S=sg@np.array([1/SUN[0],1/SUN[1],1/SUN[2]],np.float32)/3
cv2.imwrite(O+'ground_s.webp',q(np.sqrt(np.clip(S,0,1)),255),[cv2.IMWRITE_WEBP_QUALITY,88])
tg=np.load('tg.npy') if os.path.exists('tg.npy') else np.full((1280,2048,3),(.42,.44,.52),np.float32)+cv2.resize(S,(2048,1280),interpolation=cv2.INTER_AREA)[...,None]*SUN.astype(np.float32);s2=cv2.resize(S,(2048,1280),interpolation=cv2.INTER_AREA)[...,None]*SUN.astype(np.float32);r=np.maximum(tg-s2,0)
r=cv2.bilateralFilter(np.sqrt(r).astype(np.float32),0,.07,2.2)**2;r=cv2.GaussianBlur(r,(0,0),.8)
cv2.imwrite(O+'ground_l.webp',q(np.sqrt(np.clip(r/4,0,1)),255)[...,::-1],[cv2.IMWRITE_WEBP_QUALITY,92]);print('ground rest median',np.median(r.reshape(-1,3),0),'S max',S.max(),np.median(S))
info['amb']=np.median(r.reshape(-1,3),0).tolist()
shutil.copy('out/ground_n.webp',O);shutil.copy('out/far.webp',O);shutil.copy('out/branch.webp',O);shutil.copy('out/pano.jpg',O)
# --- tileable detail: periodic noise through FFT filtering
def noise(n,b,lo=1,ax=(1,1),seed=0):
	f=np.fft.fftfreq(n)*n;fy,fx=np.meshgrid(f,f,indexing='ij');k=np.hypot(fx*ax[0],fy*ax[1]);k[0,0]=1e9;a=np.fft.fft2(np.random.default_rng(seed).normal(size=(n,n)))*k**(-b)*(k>=lo);x=np.fft.ifft2(a).real;return x/x.std()
def nrm(h,s):
	gx=(np.roll(h,-1,1)-np.roll(h,1,1))*s;gy=(np.roll(h,-1,0)-np.roll(h,1,0))*s;l=1/np.sqrt(gx*gx+gy*gy+1);return -gx*l,-gy*l
n=512;hs=noise(n,1.35,3,(1,1.8),1)+.35*noise(n,.5,60,seed=2);a,b=nrm(hs,.16);cv2.imwrite(O+'snow.webp',np.dstack([q(.5+.16*noise(n,.2,30,seed=3),255),q(.5+.5*b,255),q(.5+.5*a,255)]),[cv2.IMWRITE_WEBP_QUALITY,90])
w1=noise(n,1.6,2,seed=4);w2=noise(n,1.6,2,seed=5);yy,xx=np.meshgrid(np.arange(n,dtype=np.float32),np.arange(n,dtype=np.float32),indexing='ij')
rk=noise(n,1.5,2,(.6,1.5),6).astype(np.float32);rk=cv2.remap(np.tile(rk,(3,3)),n+xx+(w1*16).astype(np.float32),n+yy+(w2*16).astype(np.float32),cv2.INTER_LINEAR);rk=-np.abs(rk)*1.3+.5*noise(n,1.2,8,seed=7);rk/=rk.std();a,b=nrm(rk,.55)
cv2.imwrite(O+'rock.webp',np.dstack([q(np.clip(.55+.2*rk+.09*noise(n,1.5,2,seed=8),0,1),255),q(.5+.5*b,255),q(.5+.5*a,255)]),[cv2.IMWRITE_WEBP_QUALITY,90])
g=noise(n,1.25,2,(3.5,.22),9);g/=g.std();a,b=nrm(g,.3);cv2.imwrite(O+'wood.webp',np.dstack([q(np.clip(.5+.17*g,0,1),255),q(.5+.5*b,255),q(.5+.5*a,255)]),[cv2.IMWRITE_WEBP_QUALITY,90])
# --- ice over 24 m: R dusting of snow, G cracks, B roughness
n=1024;du=noise(n,1.5,2,seed=11);wx=noise(n,1.9,2,seed=12);wy=noise(n,1.9,2,seed=13);L=24.;P=rng.random((230,2))*L
from scipy.spatial import cKDTree
T=cKDTree(P,boxsize=L);yy,xx=np.meshgrid(np.arange(n)/n*L,np.arange(n)/n*L,indexing='ij');c=np.zeros((n,n))
Q=np.stack([(xx+wx*.35)%L,(yy+wy*.35)%L],-1).reshape(-1,2);dd,ii=T.query(Q,2);dv=P[ii[:,1]]-P[ii[:,0]];dv-=L*np.round(dv/L);m=dd[:,1]**2-dd[:,0]**2;e=(m/(2*np.linalg.norm(dv,axis=1)+1e-6)).reshape(n,n)
ck=np.clip(1-e/.03,0,1)*(.45+.55*np.clip(.5+.4*noise(n,1.4,3,seed=14),0,1))+.18*np.clip(1-e/.16,0,1)**2
cv2.imwrite(O+'ice.webp',np.dstack([q(np.clip(.5+.2*noise(n,1.1,6,seed=15),0,1),255),q(np.clip(ck,0,1),255),q(np.clip((du-.35)*.75+.22*noise(n,.9,10,seed=16),0,1),255)]),[cv2.IMWRITE_WEBP_QUALITY,90])
json.dump(info,open(O+'layout.json','w'),separators=(',',':'))
print({f:os.path.getsize(O+f)//1024 for f in sorted(os.listdir(O))})
