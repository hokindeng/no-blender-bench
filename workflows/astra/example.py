import math
import random
import numpy as np
import cv2

_seed = 17
_cache = {}
_pi = math.pi

def _power(x, p):
    return np.sign(x) * np.abs(x) ** p

def _outline(t, d):
    a = np.sin(t)
    b = np.cos(t)
    x = (2.37-d)*_power(a,.82)
    z = 1.19+(1.19-d)*_power(b,.72)
    z += np.where(b<0,.79*np.exp(-(x/.48)**2),-.075*(x/2.37)**2)
    return x,z

_angles = np.arange(128)*(_pi/64)
_base = float(np.min(_outline(_angles,0)[1]))

def _surface(x,z):
    return .43-.137*x*x+.185*(z-1.15)

def _point(t,d,h):
    x,z = _outline(t,d)
    z -= _base
    return np.array([x,_surface(x,z)+h,z],float)

def _rim(s,profile,color,tag,metal=0,rough=.36):
    verts = []
    faces = []
    for j,(d,h) in enumerate(profile):
        x,z = _outline(_angles,d)
        z = z-_base
        verts.extend(np.stack((x,_surface(x,z)+h,z),axis=1).tolist())
        if j:
            for k in range(128):
                a = (j-1)*128+k
                b = (j-1)*128+(k+1)%128
                faces.extend(((a,a+128,b),(b,a+128,b+128)))
    s.mesh(verts,faces,color,tag=tag,metal=metal,rough=rough,smooth=True)

def _lens(s):
    v = []
    f = []
    for j,t in enumerate(np.linspace(-_pi/2,_pi/2,65)):
        x,top = _outline(t,.308)
        _,bottom = _outline(_pi-t,.308)
        for k in range(13):
            z = bottom+(top-bottom)*k/12-_base
            v.append((float(x),float(_surface(x,z)+.024),float(z)))
            if j and k:
                a = j*13+k
                f.extend(((a-14,a-1,a),(a-14,a,a-13)))
    s.mesh(v,f,'25465a',metal=.46,rough=.115,tag=2,smooth=True)

def _strap(s):
    for sign in (-1,1):
        x = sign*2.31
        s.box((x,.012,1.155),(.205,.48,.78),'222f32',
              bevel=.065,tag=4,rough=.43)
        s.box((sign*2.414,.025,1.155),(.048,.34,.63),
              'ac8960',metal=.82,rough=.27,bevel=.022)
        for z in (.945,1.365):
            s.fastener((sign*2.443,.02,z),(sign,0,0),.053,'554e43')
        s.rod((x,.23,.84),(x,.23,1.47),.064,'a18b69',
              metal=.8,rough=.26,n=12)
    path = []
    for j in range(65):
        t = _pi*j/64
        path.append(np.array([2.31*math.cos(t),.225+2.65*math.sin(t),
                              1.155-.835*math.sin(t)**1.45]))
    v,f = [],[]
    for j,p in enumerate(path):
        tangent = path[min(j+1,64)]-path[max(j-1,0)]
        normal = np.cross(tangent,[0,0,1])
        normal /= np.linalg.norm(normal)
        for h,w in ((-.295,-.033),(-.295,.033),(.295,.033),(.295,-.033)):
            v.append(tuple(p+normal*w+[0,0,h]))
        if j:
            for k in range(4):
                a = (j-1)*4+k
                b = (j-1)*4+(k+1)%4
                f.extend(((a,b,a+4),(b,b+4,a+4)))
    s.mesh(v,f,'253b3d',tag=5,rough=.88,smooth=False)
    for h in (-.255,.255):
        s.tube([tuple(p+[0,0,h]) for p in path],.018,'647572',
               rough=.85,n=8)

def scene(i,s):
    s.camera(eye=(2.35,-12,4.65),target=(0,.22,1.13),span=5.68)
    s.stage('293c47')
    _strap(s)
    _rim(s,[(.305,.16),(.17,.235),(.075,.21),(.024,.13),
            (0,.045),(0,-.075),(.024,-.142),(.09,-.175),
            (.26,-.155),(.318,-.058),(.328,.045),(.305,.16)],
         '193537',3,.06,.43)
    _rim(s,[(.045,-.113),(.027,-.175),(.034,-.29),(.064,-.363),
            (.115,-.401),(.172,-.399),(.209,-.366),(.23,-.293),
            (.224,-.194),(.19,-.139),(.045,-.113)],
         '20292b',4,0,.82)
    _rim(s,[(.011,-.036),(.006,-.065),(.009,-.092),(.018,-.103)],
         '88745a',6,.75,.29)
    _rim(s,[(.204,-.201),(.226,-.229),(.255,-.225),
            (.29,-.173),(.319,-.085),(.335,-.033),(.337,.039)],
         'b59870',6,.78,.26)
    _rim(s,[(.298,-.137),(.312,-.137),(.327,-.11),
            (.344,-.042),(.347,.027),(.332,.054)],
         '101e22',3,.04,.32)
    _lens(s)
    for k in range(12):
        t = (k+.5)*_pi/6
        p = _point(t,.252,-.232)
        normal = np.array([-.274*p[0],-1,.185])
        normal /= np.linalg.norm(normal)
        s.rod(tuple(p-normal*.019),tuple(p+normal*.009),.033,
              'd0b991',metal=.84,rough=.24,n=10)
        axis = np.array([math.cos(t),0,-math.sin(t)])
        axis -= normal*np.dot(axis,normal)
        axis *= .021/np.linalg.norm(axis)
        p += normal*.01
        s.rod(tuple(p-axis),tuple(p+axis),.005,'493f34',n=8)
    for side in (-1,1):
        for k in range(6):
            t = side*(.32+.078*k)
            p = _point(t,.255,-.226)
            q = _point(t+.035*side,.255,-.226)
            s.rod(tuple(p),tuple(q),.013,'332f29',rough=.63,n=8)
    s.focus((0,.3,1.2),amount=.32)

def _smooth(a):
    a = np.clip(a,0,1)
    return a*a*(3-2*a)

def _fields(h,w):
    rng = np.random.default_rng(_seed)
    def noise(n):
        a = rng.standard_normal((max(2,h//n),max(2,w//n))).astype(np.float32)
        return cv2.resize(a,(w,h),interpolation=cv2.INTER_CUBIC)
    y,x = np.mgrid[:h,:w].astype(np.float32)
    x = (x-w*.5)/(w*.5)
    y = y/h
    macro = noise(86)*.087+noise(38)*.044+noise(14)*.021+noise(5)*.009
    fine = noise(1)
    grain = noise(2)*.48+fine*.52
    arrival = .115+.61*(1-y)+.21*np.abs(x)+macro
    arrival -= .19*np.exp(-((x+.32)/.31)**2-((y-.62)/.51)**2)
    arrival += .12*np.exp(-((x-.38)/.24)**2-((y-.4)/.34)**2)
    sky = np.exp(-((y-.13+.13*x*x+.08*x)/.22)**2)
    strip = _smooth((.078-np.abs(x+.69-.19*y+.08*y*y))/.019)
    strip *= np.exp(-((y-.25)/.41)**4)
    rim = np.exp(-((x-.81+.16*y)/.055)**2-((y-.37)/.4)**2)
    reflected = (sky[...,None]*np.array([24,42,51],np.float32)
                 +strip[...,None]*np.array([37,48,51],np.float32)
                 +rim[...,None]*np.array([46,39,27],np.float32))
    radius = np.zeros((h,w),np.float32)
    dx = np.zeros_like(radius)
    dy = np.zeros_like(radius)
    age = np.zeros_like(radius)
    for count,lo,hi in ((23500,.48,1.18),(3700,1.1,2.3),(460,2.3,4.9)):
        cx = rng.uniform(0,w,count).astype(np.float32)
        cy = rng.uniform(0,h,count).astype(np.float32)
        r = (lo+(hi-lo)*rng.random(count)**2).astype(np.float32)
        delay = rng.uniform(-.09,.24,count).astype(np.float32)
        m = int(math.ceil(hi))
        yy,xx = np.mgrid[-m:m+1,-m:m+1]
        xx = cx.astype(np.int32)[:,None]+xx.ravel()
        yy = cy.astype(np.int32)[:,None]+yy.ravel()
        u = (xx-cx[:,None])/r[:,None]
        v = (yy-cy[:,None])/(r[:,None]*1.07)
        valid = (xx>=0)&(xx<w)&(yy>=0)&(yy<h)&(u*u+v*v<1.1)
        j,k = np.nonzero(valid)
        key = (yy[j,k],xx[j,k])
        radius[key] = r[j]
        dx[key] = u[j,k]
        dy[key] = v[j,k]
        age[key] = delay[j]
    return x,y,arrival,grain,fine,reflected,radius,dx,dy,age

def shade(i,rgb,depth,ids,project):
    mask = (ids==2).astype(np.uint8)
    a,b,w,h = cv2.boundingRect(mask)
    if w<2 or h<2:
        return rgb.astype(np.uint8)
    sl = np.s_[b:b+h,a:a+w]
    if (h,w) not in _cache:
        _cache[(h,w)] = _fields(h,w)
    x,y,arrival,grain,fine,refl,r,u,v,delay = _cache[(h,w)]
    inside = mask[sl].astype(bool)
    edge = cv2.distanceTransform(mask[sl],cv2.DIST_L2,5)
    t = i/119.
    base = rgb[sl].astype(np.float32)
    clear = base*.38+np.array([9,23,30],np.float32)+refl
    clear += (7*(1-y)+2*grain)[...,None]
    clock = 1.19*t-.055
    vapor = np.zeros_like(x)
    for j in range(3):
        q = t*1.68-j*.31
        cx = -.32+.37*j+.105*np.sin(5*q+j)
        cy = 1.11-.91*q
        vapor += np.exp(-((x-cx-.065*np.sin(9*y+6*q))/(.23+.08*max(q,0)))**2
                        -((y-cy)/.27)**2)*_smooth(q*6)*_smooth((1.38-q)*3)
    wet = _smooth((clock-arrival+.085+.052*vapor)/.32)
    fog = wet*(.64+.047*grain+.035*fine+.06*np.sin(4*x+2*y))
    fog += vapor*.085*(1-wet)
    fog *= .69+.31*_smooth(edge/21)
    mist = np.empty_like(clear)
    mist[:] = (159,183,183)
    mist += (19*(1-y)+8*np.exp(-((x+.5)/.42)**2))[...,None]
    mist += refl*.28
    growth = _smooth((clock-arrival-delay)/.38)
    size = .13+.87*np.sqrt(growth)
    d2 = (u*u+v*v)/(size*size)
    drop = _smooth((1-d2)*3.8)*growth*(r>0)
    fog *= 1-.63*drop
    out = clear+(mist-clear)*fog[...,None]
    glint = np.exp(-((u/size+.33)**2+(v/size+.41)**2)*15)
    caustic = np.exp(-((u/size-.21)**2+(v/size-.56)**2)*8)
    light = drop*(glint*154+caustic*74-18-28*v/size)
    light += growth*(r>0)*np.exp(-((d2-.87)/.19)**2)*-19
    out += light[...,None]*np.array([.93,1,1.04],np.float32)
    out *= (.60+.40*_smooth(edge/16))[...,None]
    out += (np.exp(-((edge-2)/1.1)**2)*12)[...,None]
    rgb[sl][inside] = np.clip(out[inside],0,255).astype(np.uint8)
    return rgb.astype(np.uint8,copy=False)
