const THREE=require('../site/three.min.js');const fs=require('fs');
const c=(p,cl)=>new THREE.CatmullRomCurve3(p.map(q=>new THREE.Vector3(q[0],0,q[1])),cl);const s=(k,n)=>k.getSpacedPoints(n).map(p=>[p.x,p.z]);
const BX=2,BZ=12.5,pv=[.327,.945],BL=6.4;
const loop=c([[-34,8],[-31,13],[-20,15.5],[-9,13.5],[-4,9],[-9,3.5],[-20,2.5],[-30,3.5]],true);
const b1=c([[-4.2,9],[-1,9.3],[BX-pv[0]*BL/2,BZ-pv[1]*BL/2]]),b2=c([[BX+pv[0]*BL/2,BZ+pv[1]*BL/2],[5,17.5],[9,19],[13,18.5],[16.5,15.5]]);
const river=c([[-27,25],[-15,19.8],[-5,15.2],[2,12.5],[8,10.4],[13.9,7.6]]);
const lamps=[];for(let i=0;i<16;i++){const p=loop.getPointAt(i/16),dx=-19-p.x,dz=9-p.z,l=Math.hypot(dx,dz);lamps.push([p.x+dx/l*1.1,p.z+dz/l*1.1])}
lamps.push([-2,7.8],[.5,8.2],[4.8,15.9],[7.5,17.3],[11,17.4]);
fs.writeFileSync('curves.json',JSON.stringify({paths:[s(loop,600),s(b1,80),s(b2,200)],river:s(river,500),lamps}));
