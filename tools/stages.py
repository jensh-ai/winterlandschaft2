import cv2
def merge():
	bpy.context.view_layer.update();V=[];F=[];M=[];n=0;names=[]
	for o in statics:
		me=o.data;v=np.empty(len(me.vertices)*3,np.float32);me.vertices.foreach_get('co',v);mw=np.array(o.matrix_world);v=v.reshape(-1,3)@mw[:3,:3].T+mw[:3,3]
		me.calc_loop_triangles();t=np.empty(len(me.loop_triangles)*3,np.int32);me.loop_triangles.foreach_get('vertices',t);mi=np.empty(len(me.loop_triangles),np.int32);me.loop_triangles.foreach_get('material_index',mi)
		ids=[]
		for m in me.materials:
			if m.name not in names: names.append(m.name)
			ids.append(names.index(m.name))
		if np.linalg.det(mw[:3,:3])<0: t=t.reshape(-1,3)[:,::-1].ravel()
		V.append(v);F.append(t.reshape(-1,3)+n);M.append(np.array(ids)[mi]);n+=len(v)
	V=np.concatenate(V);F=np.concatenate(F);M=np.concatenate(M)
	a=np.linalg.norm(np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]),axis=1);ok=a>1e-9;F=F[ok];M=M[ok]
	return V,F,M,names
if STAGE=='count':
	V,F,M,N=merge();print(len(V),len(F),{N[i]:int((M==i).sum()) for i in range(len(N))});sys.exit()
if STAGE in('bake','test','bakev'):
	V,F,M,names=merge()
	for o in statics: bpy.data.objects.remove(o)
	mats=[bpy.data.materials[n] for n in names];me=mkmesh('STATIC',V,F,mats,True,M);SO=add(me)
	spawn(NEAR);spawn(FAR)
	print('static',len(V),len(F),'t',time.time()-T0)
if STAGE=='test':
	cam=bpy.data.cameras.new('c');co=bpy.data.objects.new('c',cam);sc.collection.objects.link(co);sc.camera=co;cam.lens=24
	cyc(12);sc.cycles.use_denoising=True;sc.view_settings.view_transform='AgX';sc.render.resolution_x=800;sc.render.resolution_y=450
	for i,(p,t) in enumerate([((15,2.5,16.2),(15.3,4,-13)),((-39,8,20),(-12,0,2)),((-18,2.2,4),(-19,2.5,-12)),((5,3,22),(0,1,8))]):
		co.location=B(*p);co.rotation_euler=(Vector(B(*t))-co.location).to_track_quat('-Z','Y').to_euler();sc.cycles.time_limit=16
		sc.render.image_settings.file_format='JPEG';sc.render.filepath=f'/tmp/t{i}.jpg';bpy.ops.render.render(write_still=True)
	print('test',time.time()-T0)
if STAGE in('bake','bakev'):
	lamps=[o for o in sc.collection.objects if o.type=='LIGHT' and o.name!='sun'];bgn=bg
	def vb(name,spp,flt):
		cyc(spp);at=me.color_attributes.new(name,'FLOAT_COLOR','POINT');me.color_attributes.active_color=at
		bpy.ops.object.select_all(action='DESELECT');SO.select_set(True);bpy.context.view_layer.objects.active=SO
		bpy.ops.object.bake(type='DIFFUSE',pass_filter=flt,target='VERTEX_COLORS');at=me.color_attributes[name];a=np.empty(len(V)*4,np.float32);at.data.foreach_get('color',a);return a.reshape(-1,4)[:,:3]
	def ib(w,h,spp):
		cyc(spp);im=bpy.data.images.new('b',w,h,float_buffer=True,alpha=False);im.colorspace_settings.name='Non-Color';n=gm.node_tree.nodes.new('ShaderNodeTexImage');n.image=im;gm.node_tree.nodes.active=n
		bpy.ops.object.select_all(action='DESELECT');GROUND.select_set(True);bpy.context.view_layer.objects.active=GROUND
		bpy.ops.object.bake(type='DIFFUSE',pass_filter={'DIRECT','INDIRECT'} if w<3000 else {'DIRECT'},target='IMAGE_TEXTURES',margin=2);a=np.empty(w*h*4,np.float32);im.pixels.foreach_get(a);gm.node_tree.nodes.remove(n);return a.reshape(h,w,4)[::-1,:,:3].copy()
	n=np.empty(len(V)*3,np.float32);me.vertex_normals.foreach_get('vector',n)
	F=np.empty(len(me.polygons)*3,np.int32);me.loops.foreach_get('vertex_index',F);mi=np.empty(len(me.polygons),np.int32);me.polygons.foreach_get('material_index',mi)
	json.dump(dict(near=NEAR,far=FAR,lamps=[(x+.36*math.cos(r),hh(x,z)+1.72,z-.36*math.sin(r)) for x,z,r in LAMPS],sun=[dv.x,dv.z,-dv.y]),open('layout.json','w'))
	# direct sun alone, then everything: the difference is the soft light
	w0=bg.inputs[1].default_value;bg.inputs[1].default_value=0
	for l in lamps: l.hide_render=True
	sv=vb('S',48,{'DIRECT'});print('vS',time.time()-T0,flush=True)
	if STAGE=='bake': sg=ib(4096,2560,8);np.save('sg.npy',sg.astype(np.float16));print('gS',time.time()-T0,flush=True)
	bg.inputs[1].default_value=w0
	for l in lamps: l.hide_render=False
	tv=vb('T',160,{'DIRECT','INDIRECT'});np.savez('static.npz',V=V,F=F.reshape(-1,3),M=mi,N=n.reshape(-1,3),T=tv,S=sv,names=names);print('vT',time.time()-T0,flush=True)
	if STAGE=='bake': tg=ib(2048,1280,48);np.save('tg.npy',tg);print('gT',time.time()-T0,flush=True)
