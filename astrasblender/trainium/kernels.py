"""Astra's "Blender" on AWS Trainium: the two functions that run on the chip, written for JAX.

This is an engineering test. It changes no result of the benchmark, whose renderer runs on the CPU only.
The functions do not speed up the renderer in ../cpu, which the benchmark uses. They belong to another part of
our renderer, which draws fixed scenes for a second experiment in the paper. The rest of that part and its
scenes are not released.

On Trainium
    visibility   finds the nearest surface, for the camera and the lights, in tiles of 16 x 16 pixels
    shader       computes materials, lights and highlights, mixes in reflections, gives the final color
Still on the CPU
    projecting and sorting triangles, shadow sampling, ambient occlusion, wood and fabric texture,
    tracing of reflected rays, drawing all glass, smoothing over time

Result: 2,622 s with Trainium and 3,389 s with the CPU only, in total for 32 scenes of 120 frames at
512 x 512. Each scene was drawn once each way on one trn1.2xlarge, with 8 CPU threads and one NeuronCore.
The times leave out compiling and video encoding. With Trainium, 28 scenes were faster and 4 were slower.

This is NOT the speedup from Trainium. Only the Trainium version reuses shadows and reflections that did
not change since the last frame. We have not measured the two effects apart.

Of about one billion pixels 54,382 differ, 2,010 by more than one level of 255, at most by 17. We do not know why.
The 32 are development scenes, not benchmark prompts, and the first 32 of 50 we planned, not a random sample.

The functions use NumPy here. Set the global j to jax.numpy to compile them for the chip.
"""
import math
import numpy as j


def visibility(t,origin):
    # Inputs are projected vertices and two projected edges. Preserve ordered ties.
    px=j.arange(256,dtype=j.int32)
    x=(px%16).astype(j.float32)+.5+origin[:,0,None,None]
    y=(px//16).astype(j.float32)+.5+origin[:,1,None,None]
    ax,ay,az,ex,ey,ez,fx,fy,fz,inv,key=[t[:,:,None,k] for k in range(11)]
    dx=x-ax
    dy=y-ay
    u=(dx*fy-dy*fx)*inv
    v=(dy*ex-dx*ey)*inv
    inside=(u>=0)&(v>=0)&(u+v<=1)
    z=az+ez*u+fz*v
    opaque=j.where(inside&(key>0),z,1.e5)
    glass=j.min(j.where(inside&(key<0),z,1.e5),axis=1)
    depth=j.min(opaque,axis=1,keepdims=True)
    win=j.min(j.where((opaque==depth)&(key>0),key,1.e8),axis=1)
    return j.stack([depth[:,0],win,glass],axis=2)


def sat(x):return j.clip(x,0.,1.)
def smooth(x):
    x=sat(x)
    return x*x*(3.-2.*x)
def dot(x,y):return x[0]*y[0]+x[1]*y[1]+x[2]*y[2]
def sq(x):return x*x
def unit(x):return tuple(k/math.sqrt(dot(x,x)) for k in x)
def panel(delta,z,wi,r,size,a2,dist):
    z=unit(z)
    x=unit((z[1],-z[0],0.))
    y=(x[1]*z[2],-x[0]*z[2],x[0]*z[1]-x[1]*z[0])
    cos=dot(r,z)
    t=dot(delta,z)/j.maximum(.2,cos)
    local=tuple(a*t-b for a,b in zip(r,delta))
    pen=.015+1.75*j.sqrt(a2)*dist
    def side(axis):return smooth(.5+.5*(size*.5-j.abs(dot(local,axis)))/pen)
    return j.where(cos<.2,0.,side(x)*side(y)*sat(dot(wi,z)))

def shader(data,u):
    # channel-major planes, dimension 1 spans nine samples per pixel
    n,r,d,a=[tuple(data[i] for i in range(k,k+3)) for k in (0,3,6,9)]
    k,nv,var,vis,ao,sky=[data[i] for i in range(12,18)]
    hit_t,fade,grain=[data[i] for i in (24,25,26)]
    bg,ground,sun=[tuple(u[i] for i in range(l,l+3)) for l in (0,3,6)]
    metal=k==1
    wood=k==2
    lacquer=k==4
    vinyl=k==5
    glossy_m=metal|lacquer|vinyl
    mul=j.where(wood,.39+.54*grain,j.where((k==7)|(k==6)|(k==3),1.+grain*j.where(k==7,.115,.045),1.))
    rough=j.where(metal,.2,j.where(lacquer,.32,j.where(vinyl,.35,j.where(wood,.5,j.where(k==9,.55,.8)))))
    edge=sq(sq(1.-nv))*(1.-nv)
    a2=sq(sq(rough))+j.minimum(.017,.85*var)
    nl=sat(dot(n,sun))
    diffuse=.63*nl*vis
    blocked=glossy=spot=0.
    for ix,(l,power,size) in enumerate([((-5.,-4.,5.),260.,3.),((6.,-2.,4.),130.,2.5),((-3.,3.,4.),90.,2.)]):
        delta=tuple(m-b for m,b in zip(l,d))
        dist2=dot(delta,delta)
        inv=1./j.maximum(.01,dist2)
        wi=tuple(b*j.sqrt(inv) for b in delta)
        cl=sat(dot(n,wi))
        gate=data[18+ix]
        energy=power*inv*.083*(.035+.965*gate)
        blocked+=cl*(1.-gate)
        diffuse+=energy*cl
        spread=j.maximum(.001,inv*size*size*.28+4.*a2)
        offset=2.*j.maximum(0.,1.-dot(r,wi))
        lobe=energy*spread/sq(spread+offset)
        dist=j.sqrt(dist2)
        patch=panel(delta,l,wi,r,size,a2,dist)
        peak=energy/(.265*inv*size*size+4.*a2)
        glossy+=j.where(glossy_m,.60*lobe+.53*peak*patch,lobe)*sat(6.*cl)
        spot+=panel(delta,l,wi,r,size,.001+.38*var,dist)*sat(6.*cl)
    width=.0046+4.*a2
    glossy+=.63*width/sq(width+2.*j.maximum(0.,1.-dot(r,sun)))*vis*sat(6.*nl)
    up=sat(.5+.5*n[2])
    rz=r[2]
    t=(u[10]-d[2])/j.minimum(-.0001,rz)
    envfade=j.where((rz>=-.0001)|(t<=0.),1.,smooth((d[1]+u[9]+r[1]*t-1.35)/3.2))
    occ=.99*smooth(1.-hit_t/5.8)*smooth(hit_t*95.)*(1.-.54*smooth(hit_t*rough*rough*3.))
    op=1.-.96*occ
    geom=1./j.maximum(.36,nv*(1.-rough)+rough)
    cavity=j.maximum(.34,1.-ao*.104)
    coat=j.where(wood,.10,.55)*(.04+.96*edge)
    contact=1.-j.minimum(.52,ao*.077)
    def mix(x,y,w):return x+(y-x)*w
    colors=[]
    for i in range(3):
        b,g=bg[i],ground[i]
        base=a[i]*mul
        ambient=mix(g*(.43+.38*sat(sun[2]))+b*.12,b,up)*((.25+.75*sky)*j.maximum(.24,1.-.34*blocked))
        direct=j.where(metal,0.,base*(ambient*cavity+diffuse)*.96)
        floor=g*(b+.57*sat(sun[2])+.40)
        env=mix(floor,b,smooth(.5+rz/(.12+rough*rough*2.)))
        analytic=mix(g*(b+.58*sat(sun[2])+.40),b,envfade)
        env=j.where(metal,mix(env,analytic,.88*smooth(j.abs(rz)*9.)),env)
        reflected=data[i+21]
        env=mix(env,j.where(reflected<0.,env,reflected),occ)
        env=j.where(glossy_m|wood,env*(.94+.06*smooth(.5+rz*7.)),env)
        fresnel=mix(j.where(metal,base,.04),1.,edge*(1.-rough))
        refl=(env*cavity+glossy*op*geom)*fresnel
        refl=j.where(wood,refl*1.04,j.where(lacquer,refl*1.13,refl))
        refl+=j.where(wood|lacquer,coat*spot*4.2*op*j.maximum(.26,1.-.35*blocked),0.)
        c=j.where(k<0.,a[i],mix((direct+refl)*contact,b,fade))
        x=j.maximum(j.mean(c,axis=0),0.)
        x=j.where(x>.86,.86+.14*(1.-j.exp((.86-x)/.14)),x)
        s=j.where(x<=.0031308,12.92*x,1.055*j.power(x,1./2.4)-.055)
        colors.append(j.clip(s*255.+.5,0.,255.).astype(j.uint8))
    return j.stack(colors,axis=1)
