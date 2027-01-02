import bpy, math, random
from mathutils import Vector

def build():
    random.seed(17)
    R=random.uniform
    pi=math.pi
    sin,cos=math.sin,math.cos
    S=bpy.context.scene
    S.frame_start=1
    S.frame_end=120
    W=bpy.data.worlds.new('Studio')
    S.world=W
    W.use_nodes=True
    W.node_tree.nodes['Background'].inputs[0].default_value=(.16,.22,.29,1)
    W.node_tree.nodes['Background'].inputs[1].default_value=.32

    def material(name,c,r,metal=0):
        m=bpy.data.materials.new(name)
        m.use_nodes=True
        p=m.node_tree.nodes.get('Principled BSDF')
        p.inputs['Base Color'].default_value=(*c,1)
        p.inputs['Roughness'].default_value=r
        p.inputs['Metallic'].default_value=metal
        return m,p

    def node(m,t,x=0,y=0):
        n=m.node_tree.nodes.new('ShaderNode'+t)
        n.location=(x,y)
        return n

    def link(m,a,b):
        m.node_tree.links.new(a,b)

    def grain(m,p,scale,strength,distance):
        n=node(m,'TexNoise',-600,-300)
        n.inputs['Scale'].default_value=scale
        n.inputs['Detail'].default_value=3
        tc=node(m,'TexCoord',-850,-300)
        link(m,tc.outputs['Object'],n.inputs[0])
        b=node(m,'Bump',-250,-300)
        b.inputs['Strength'].default_value=strength
        b.inputs['Distance'].default_value=distance
        link(m,n.outputs['Fac'],b.inputs['Height'])
        link(m,b.outputs[0],p.inputs['Normal'])
        return n

    shell,p=material('Graphite elastomer',(.024,.032,.041),.31)
    grain(shell,p,32,.13,.012)
    foam,p=material('Open cell face seal',(.015,.019,.024),.83)
    p.inputs['Sheen Weight'].default_value=.22
    grain(foam,p,27,.65,.055)
    lining,p=material('Brushed charcoal fleece',(.045,.053,.063),.79)
    p.inputs['Sheen Weight'].default_value=.38
    grain(lining,p,65,.46,.025)
    trim,p=material('Anodized pewter',(.16,.19,.21),.29,.78)
    gasket,p=material('Lens gasket',(.006,.009,.012),.42)
    floor,p=material('Slate',(.032,.046,.061),.49)
    grain(floor,p,3,.15,.025)
    glass,p=material('Smoke blue curved shield',(.026,.079,.105),.085,.42)
    p.inputs['Coat Weight'].default_value=.32
    p.inputs['Coat Roughness'].default_value=.12
    m=glass
    tc=node(m,'TexCoord',-1200,200)
    noise=node(m,'TexNoise',-990,200)
    noise.inputs['Scale'].default_value=.46
    noise.inputs['Detail'].default_value=5
    noise.inputs['Roughness'].default_value=.68
    link(m,tc.outputs['Object'],noise.inputs[0])
    sep=node(m,'SeparateXYZ',-990,500)
    link(m,tc.outputs['Generated'],sep.inputs[0])
    def op(kind,a,b):
        n=node(m,'Math',-650,300)
        n.operation=kind
        for i,v in enumerate((a,b)):
            if isinstance(v,(float,int)):
                n.inputs[i].default_value=v
            else:
                link(m,v,n.inputs[i])
        return n.outputs[0]
    h=op('MULTIPLY',sep.outputs['Z'],-.49)
    f=op('ADD',noise.outputs['Fac'],h)
    threshold=node(m,'Value',-800,0).outputs[0]
    for frame,v in [(1,-.79),(21,-.54),(61,-.14),(98,.095),(120,.14)]:
        threshold.default_value=v
        threshold.keyframe_insert('default_value',frame=frame)
    fog=op('MULTIPLY',op('ADD',f,threshold),2.15)
    fog.node.use_clamp=True
    fine=grain(m,p,49,.26,.009)
    factor=op('MULTIPLY',fog,op('ADD',.48,op('MULTIPLY',fine.outputs['Fac'],.72)))
    mix=node(m,'MixRGB',-180,300)
    mix.inputs[1].default_value=(.012,.048,.068,1)
    mix.inputs[2].default_value=(.37,.53,.57,1)
    link(m,factor,mix.inputs[0])
    link(m,mix.outputs[0],p.inputs['Base Color'])
    link(m,op('ADD',.065,op('MULTIPLY',factor,.63)),p.inputs['Roughness'])
    link(m,op('SUBTRACT',.32,op('MULTIPLY',fog,.29)),p.inputs['Coat Weight'])

    def mesh(name,V,F,mat):
        d=bpy.data.meshes.new(name)
        d.from_pydata(V,[],F)
        d.update()
        o=bpy.data.objects.new(name,d)
        S.collection.objects.link(o)
        d.materials.append(mat)
        for q in d.polygons:q.use_smooth=True
        return o

    def curve(x):
        return .036*x*x
    def nose(x):
        return 2.27*math.exp(-(x/1.68)**2)
    def outline(t,d):
        a,b=cos(t),sin(t)
        x=(8.45+d)*math.copysign(abs(a)**.73,a)
        z=(3.84+d)*math.copysign(abs(b)**.66,b)
        if b<0:z+=nose(x)
        return x,z

    N=192
    def ring(name,profile,mat):
        V=[]
        for d,y in profile:
            for i in range(N):
                x,z=outline(2*pi*i/N,d)
                V.append((x,curve(x)+y,z))
        F=[]
        for j in range(len(profile)):
            k=(j+1)%len(profile)
            for i in range(N):
                a=(i+1)%N
                F.append((j*N+i,j*N+a,k*N+a,k*N+i))
        o=mesh(name,V,F,mat)
        mod=o.modifiers.new('Moulded radii','SUBSURF')
        mod.levels=1
        mod.render_levels=1
        return o

    ring('Rigid chassis',[(.02,-.34),(.09,-.53),(.81,-.53),(1.02,-.32),
        (1.06,.19),(.95,.56),(.51,.68),(.13,.42)],shell)
    ring('Peripheral bright edge',[(.92,-.38),(1.065,-.29),(1.09,-.19),
        (1.085,-.12),(1.03,-.09)],trim)
    ring('Captured lens bead',[(-.14,-.14),(-.15,.055),(-.1,.15),
        (.09,.21),(.22,.15),(.22,-.22)],gasket)
    ring('Shock absorbing foam',[(.23,.39),(.97,.36),(1.03,.56),
        (.99,1.31),(.88,1.45),(.32,1.45),(.21,1.26)],foam)
    ring('Skin contact fabric',[(.26,1.31),(.97,1.31),(1.01,1.51),
        (.91,1.66),(.39,1.67),(.24,1.55)],lining)

    V=[];F=[]
    for i in range(121):
        t=pi*i/120
        x=8.48*math.copysign(abs(cos(t))**.73,cos(t))
        z=3.87*sin(t)**.66
        for j in range(33):
            u=j/32
            V.append((x,curve(x),-z+nose(x)+(2*z-nose(x))*u))
            a=len(V)-1
            if i*j:F.append((a-34,a-1,a,a-33))
    lens=mesh('Inner optical surface',V,F,glass)
    solid=lens.modifiers.new('Polycarbonate','SOLIDIFY')
    solid.thickness=.095
    solid.offset=-1

    def box(name,loc,dim,mat,bevel):
        bpy.ops.mesh.primitive_cube_add(size=1,location=loc)
        o=bpy.context.object
        o.name=name
        o.dimensions=dim
        bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
        o.data.materials.append(mat)
        b=o.modifiers.new('Rounded corners','BEVEL')
        b.width=bevel;b.segments=4
        return o
    for side in [-1,1]:
        box('Strap pivot',(side*9.51,2.76,.05),(.62,1.1,3.04),shell,.24)
        box('Elastic webbing',(side*9.56,-1.28,.05),(.32,7.47,2.65),lining,.12)
        for z in [-1.08,1.18]:
            box('Woven selvage',(side*9.56,-1.28,z),(.35,7.45,.09),foam,.035)
    bottom=min(outline(2*pi*i/N,1.06)[1] for i in range(N))
    box('Work surface',(0,0,bottom-.31),(200,200,.62),floor,.1)

    water,p=material('Condensate',(.69,.86,.91),.075)
    p.inputs['Transmission Weight'].default_value=.79
    p.inputs['IOR'].default_value=1.333
    for batch in range(6):
        V=[];F=[];start=[]
        for i in range(580):
            x=R(-8.05,8.05)
            z=R(-3.55,3.55)
            limit=3.84*(1-(abs(x)/8.45)**(2/.73))**.33
            if z>limit-.24 or z< -limit+nose(x)+.24:continue
            if abs((z+3.7)/7.4-batch/6)>.25 and random.random()<.78:continue
            r=.009+.065*random.random()**5
            n=Vector((-.072*x,1,0)).normalized()
            u=Vector((n.y,-n.x,0))
            v=Vector((0,0,1))
            c=Vector((x,curve(x),z))
            base=len(V)
            for j in range(4):
                t=.001+j*.55
                for k in range(8):
                    a=k*pi/4
                    delta=r*(sin(t)*(cos(a)*u+sin(a)*v)+.72*cos(t)*n)
                    V.append(c+delta)
                    start.append(c+.018*delta)
                    if j:
                        b=base+8*j+k
                        e=base+8*j+(k+1)%8
                        F.append((b-8,e-8,e,b))
        o=mesh('Nucleating droplets',start,F,water)
        o.shape_key_add(name='Dry')
        key=o.shape_key_add(name='Dew')
        for q,co in zip(key.data,V):q.co=co
        for frame,value in [(1,0),(8+batch*10,0),(64+batch*10,1)]:
            key.value=value
            key.keyframe_insert('value',frame=frame)

    def aim(o,target):
        o.rotation_euler=(Vector(target)-o.location).to_track_quat('-Z','Y').to_euler()
    def light(loc,target,power,size,color,width):
        d=bpy.data.lights.new('Softbox','AREA')
        d.energy=power;d.shape='RECTANGLE';d.size=size;d.size_y=width;d.color=color
        o=bpy.data.objects.new('Softbox',d)
        S.collection.objects.link(o);o.location=loc;aim(o,target)
    light((-8,7,12),(0,1,0),1850,12,(.76,.9,1),3)
    light((12,4,5),(4,2,0),1150,3,(1,.74,.48),9)
    light((0,-6,9),(0,0,0),2100,13,(.56,.77,1),4)
    light((-12,12,1),(-4,1,0),620,2,(.69,.85,1),7)
    d=bpy.data.cameras.new('Macro')
    cam=bpy.data.objects.new('Macro',d)
    S.collection.objects.link(cam);S.camera=cam
    d.lens=53
    d.dof.use_dof=True
    d.dof.aperture_fstop=4
    for frame,loc in [(1,(4.2,36,7.3)),(60,(2.8,35.1,6.4)),(120,(1.1,34.4,5.6))]:
        cam.location=loc
        aim(cam,(0,1,-.12))
        d.dof.focus_distance=(Vector(loc)-Vector((0,.85,0))).length
        cam.keyframe_insert('location',frame=frame)
        cam.keyframe_insert('rotation_euler',frame=frame)
        d.dof.keyframe_insert('focus_distance',frame=frame)
    S.frame_set(1)
