import math
import random
import numpy as np

random.seed(17)
rng = np.random.default_rng(17)
F = np.float32
H = 1024
Y, X = np.indices((H, H), dtype=F)
C = np.clip

def sat(a):
    return C(a, 0, 1)

def smooth(a):
    a = sat(a)
    return a*a*(3-2*a)

def bell(a):
    return np.exp(-a*a)

def rgb(a):
    return np.asarray(a, dtype=F)

def mix(a, b, w):
    return a+(b-a)*w[..., None]

def noise(n):
    z = rng.standard_normal((n+1, n+1)).astype(F)
    p = np.arange(H, dtype=F)*(n/H)
    j = p.astype(int)
    f = smooth(p-j.astype(F))
    z = z[:, j]*(1-f)+z[:, j+1]*f
    return z[j]*(1-f[:, None])+z[j+1]*f[:, None]

N = noise(5)
M = noise(17)
L = noise(61)
grain = rng.standard_normal(X.shape).astype(F)
u = (X-405)*.977-(Y-513)*.213
v = (Y-513)*.977+(X-405)*.213
light = 1.1-.00048*Y+.11*N
weave = (np.sin(X*2.3+Y*.84+.6*L)*
         np.sin(Y*2.55-X*.63)+grain*.55)
base = (light*25+2*M+1.8*L+2*weave)[..., None]*rgb([.61,.83,1])
base += rgb([4,6,8])

def shape(x, y):
    a = x/343
    b = (y+19*a-12*a*a)/(251*(1-.105*C(a,-1.5,1.5)))
    return (abs(a)**2.36+abs(b)**2.36)**(1/2.36)

for cx, sign in [(0,1),(963,-1)]:
    d = shape((u-cx-20)*sign, v-78)
    base *= (1-.72*smooth((1.61-d)*3))[...,None]

# Molded flexible nose bridge, underneath the two eye cups.
p = (u-481.5)/155
h = v+22+57*bell(p*1.49)
w = 29+29*smooth((abs(p)-.24)*1.45)
k = h/w
mask = smooth((1-abs(k))*20)*smooth((1.13-abs(p))*40)
base *= (1-.45*bell((h-42)/56)*bell(p*.88))[...,None]
ribs = np.cos(2*np.pi*(u-481.5)/17+.28*k*k)
a = (22+15*bell((k+.29)*2)+58*bell((k+.78)*11)
     +20*bell((k-.86)*18)+7*ribs*smooth((abs(p)-.12)*4))
bridge = a[...,None]*rgb([.65,1.05,1.16])+rgb([4,12,15])
bridge += (65*bell((k+.8)*30)*bell(p*2))[...,None]
base = mix(base,bridge,mask)

def profile(d, stops):
    return np.interp(d,*zip(*stops)).astype(F)

def cup(scene, x, y):
    d = shape(x,y)
    q = shape(x+5,y-39)
    theta = np.arctan2((y-32)/251,x/343)
    s = np.sin(theta)
    c = np.cos(theta)
    key = sat(.46-.48*s-.29*c)
    strip = (bell((c+.56)*5.5)*sat(-s*4)
             +.8*bell((c-.67)*8)*sat(s*4)
             +.44*bell((s+.21)*13))
    # The flared skirt surrounds a recessed, harder lens carrier.
    z = profile(q,[(0,12),(1.11,15),(1.16,26),(1.185,43),
        (1.20,25),(1.217,19),(1.245,32),(1.27,54),
        (1.297,61),(1.327,39),(1.349,22),(1.361,46),
        (1.372,17),(1.38,12)])
    z *= .66+.64*key+.16*np.cos(3*theta+.3)
    z += 7*L*.13+grain*.62
    skirt = z[...,None]*rgb([.45,1.12,1.25])+rgb([3,9,12])
    spec = ((18+69*key+112*strip)*bell((q-1.31+.012*s)*64)
            +(25+95*strip)*bell((q-1.359)*240)
            +42*key*bell((q-1.257)*120)
            +24*strip*bell((q-1.228)*80))
    skirt += spec[...,None]*rgb([.85,.96,1])
    skirt += (13*bell((q-1.288)*21)*sat(s))[...,None]*rgb([.18,1,.8])
    scene = mix(scene,skirt,smooth((1.378-q)*255))
    # Interior silicone wall with a narrow double sealing lip.
    t = sat((d-1.025)/np.maximum(.035,d-q+.188))
    wall = (9+19*t**3+13*sat(s)*bell((t-.65)*2.8)
            +9*key+2*np.sin(8*theta)+.45*grain)
    wall += 12*bell((q-1.165)*125)+26*bell((q-1.183)*180)
    wall = wall[...,None]*rgb([.34,.9,1.07])+rgb([1,5,8])
    wall += ((15+45*strip)*bell((q-1.19)*240))[...,None]
    scene = mix(scene,wall,smooth((1.199-q)*200))
    a = profile(d,[(0,15),(.984,15),(.996,33),(1,72),
        (1.009,33),(1.017,15),(1.025,21),(1.038,54),
        (1.045,24),(1.056,12),(1.066,27),(1.073,13)])
    a *= .65+.7*key
    rim = a[...,None]*rgb([.48,.99,1.22])+rgb([2,7,11])
    rim += ((35+142*strip)*bell((d-1.035)*330)
            +(20+112*key)*bell((d-.999)*470))[...,None]
    scene = mix(scene,rim,smooth((1.072-d)*260))
    # Curved smoke-blue polycarbonate, reflecting a high window.
    A = x/343
    B = y/251
    f = B+.39*A+.23*A*A+.09*B*B
    g = A-.24*B+.08*B*B
    lum = (.43+.43*bell((f+.37)*1.65)+.19*bell((g+.6)*3)
           +.04*N+.018*M)
    glass = lum[...,None]*rgb([28,63,79])+rgb([2,9,15])
    glass += (bell((f-.49)*3.9)*bell((g-.45)*2.8))[...,None]*rgb([27,36,33])
    window = smooth((f+.85)*19)*smooth((-.32-f)*15)
    window *= smooth((g+1.03)*12)*smooth((.36-g)*13)
    window *= 1-.62*bell((g+.39)*35)
    window *= 1-.34*bell((f+.62)*55)
    glass += window[...,None]*rgb([38,50,53])
    glass += (bell((f+.82)*48)*bell((g+.37)*2))[...,None]*rgb([34,42,43])
    glass += (bell((f-.76)*13)*bell((g-.31)*2))[...,None]*rgb([7,17,21])
    glass *= (1-.36*d**4*sat(1.05-d+.94))[...,None]
    glass += ((8+26*strip)*bell((d-.973)*85))[...,None]*rgb([.5,1,1])
    return mix(scene,glass,smooth((.994-d)*280)),d

base, other = cup(base,963-u,v)
base, D = cup(base,u,v)
base += (.52*grain)[...,None]
base = C(base,0,255).astype(F)

# Surface coordinates and persistent condensation nuclei.
iy, ix = np.where(D<.995)
def take(a):
    return a[iy,ix]

a = take(u)/343
b = take(v)/251
d = take(D)
edge = smooth((.994-d)*285)
cloud = .52*take(N)+.27*take(M)+.12*take(L)+.07*take(grain)
fine = rng.random(len(a),dtype=F)
arrival = (.27+.137*a-.118*b+.052*cloud+.035*np.sin(4*a+3*b)
           +.085*fine+.11*d**7)
clear = base[iy,ix]
illum = .85-.14*b-.075*a+.046*take(N)
fog = illum[:,None]*rgb([139,169,181])
density = C(.84+.13*cloud+.12*fine-.22*d**6,.32,1.15)
# Sparse spherical caps, with fixed pinning sites and different growth times.
dist = np.full((H,H),9,dtype=F)
dx = np.zeros_like(dist)
dy = np.zeros_like(dist)
birth = np.zeros_like(dist)
for count, radius in [(21000,1.35),(5200,2.55),(840,4.5),(100,7.2)]:
    j = rng.integers(0,len(a),count)
    xx = ix[j]
    yy = iy[j]
    rr = rng.uniform(.57*radius,radius,count).astype(F)
    fx,fy = rng.uniform(-.5,.5,(2,count)).astype(F)
    start = arrival[j]+rng.uniform(.01,.35,count).astype(F)
    m = math.ceil(radius)
    for l in range(-m,m+1):
        for k in range(-m,m+1):
            if k*k+l*l>(radius+.8)**2:
                continue
            x = xx+k
            y = yy+l
            ok = (x>=0)&(x<H)&(y>=0)&(y<H)
            x,y = x[ok],y[ok]
            rx = (k-fx[ok])/rr[ok]
            ry = (l-fy[ok])/rr[ok]
            r = rx*rx+ry*ry
            keep = (r<1.2)&(r<dist[y,x])
            pos = y[keep],x[keep]
            dist[pos] = r[keep]
            dx[pos] = rx[keep]
            dy[pos] = ry[keep]
            birth[pos] = start[ok][keep]

idx = np.flatnonzero(take(dist)<1.2)
R = take(dist)[idx]
U = take(dx)[idx]
V = take(dy)[idx]
T = take(birth)[idx]
del dist,dx,dy,birth
mistgrain = take(grain)*2.6+5*(fine-.5)
static = base.astype(np.uint8)

def frame(i):
    t = F(i/119)
    age = t-arrival
    veil = smooth((age+.12)*2.65)
    veil *= density*(.72+.08*t)
    film = mix(clear,fog,veil)
    film += (mistgrain*veil)[...,None]
    growth = sat((t-T)*2.9)
    size = .045+.955*growth
    r = R/size
    x = U/np.sqrt(size)
    y = V/np.sqrt(size)
    alpha = smooth((1.08-r)*3.8)*smooth(growth*7)
    glint = bell((x+.32)*5.4)*bell((y+.46)*7)
    caustic = bell((y-.51+.24*x)*5)*bell((x-.13)*2.1)
    shade = 1-.34*bell((r-.79)*5)-.21*bell((y+.31)*3)
    drop = mix(film[idx],clear[idx],.42*sat(1-r))
    drop *= shade[:,None]
    drop += (glint*155+caustic*58+13*bell((r-.96)*12))[:,None]
    film[idx] = mix(film[idx],drop,alpha)
    # A drifting breath disperses above the colder inner surface.
    drift = a*.52-b*.71+.13*cloud+.11*np.sin(5*b+8*t+2*a)
    vapor = bell((drift+1.36-4.15*t)*1.8)*smooth(t*10)*smooth((.8-t)*5)
    vapor *= (.13+.035*np.sin(8*a+6*b-12*t+cloud))*sat(1.3-d)
    film = mix(film,fog,vapor)
    out = static.copy()
    out[iy,ix] = C(mix(clear,film,edge),0,255).astype(np.uint8)
    return out
