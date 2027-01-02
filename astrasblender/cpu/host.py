"""Runs one program for Astra's "Blender". The program is on stdin, the video is movie.mp4.

The program calls the methods of Studio to describe each frame. render.cpp draws it, the program's shade()
paints over it, and finish() adds the backdrop, the focus and the smoke.
"""
import mmap
import os
import random
import struct
import subprocess as sp
import sys
import traceback
from functools import lru_cache
from math import cos, pi, sin
from pathlib import Path

import cv2
import numpy as np

N = 1024
FRAMES = 120
LANES = min(12, os.cpu_count() or 1)  # processes, each draws every LANES-th frame
IDENTITY = np.eye(4)
FLOOR = 8  # the material of the stage in render.cpp. Materials of objects start at 10


# Geometry

def pose(x, y, z, ax, ay, az):
    a, b, c = cos(ax), cos(ay), cos(az)
    d, e, f = sin(ax), sin(ay), sin(az)
    return np.array([[b*c, c*d*e - a*f, a*c*e + d*f, x],
                     [b*f, a*c + d*e*f, a*e*f - c*d, y],
                     [-e, b*d, a*b, z],
                     [0., 0., 0., 1.]])


def unit(q):
    return q / max(np.linalg.norm(q), 1.e-9)


def axis(a, b):
    """The pose in the middle of a and b, with Z from a to b."""
    z = unit(b - a)
    x = unit(np.cross([0, 0, 1] if abs(z[2]) < .9 else [0, 1, 0], z))
    T = IDENTITY.copy()
    T[:3, :3] = np.column_stack((x, np.cross(z, x), z))
    T[:3, 3] = (a + b) * .5
    return T


@lru_cache(None)
def grid(n, r, closed=True):
    """Triangles between r rows of n points."""
    F = []
    for j in range(r - 1):
        for i in range(n if closed else n - 1):
            a = j*n + i
            b = j*n + (i + 1) % n
            F.extend([(a, b, b + n), (a, b + n, a + n)])
    return np.array(F, np.int32)


@lru_cache(64)
def circle(n):
    a = np.arange(n) * (2*pi) / n
    return np.cos(a), np.sin(a)


def lathe(profile, n):
    """Turn a profile of (radius, z) around Z."""
    c, s = circle(n)
    V = np.array([np.stack((r*c, r*s, np.full(n, z)), 1) for r, z in profile]).reshape(-1, 3)
    return V, grid(n, len(profile))


def cylinder(r, h, n, bevel):
    a = h / 2
    b = min(a*.44, bevel, r*.32)
    return lathe([(1e-6, -a), (r - b, -a), (r, -a + b), (r, a - b), (r - b, a), (1e-6, a)], n)


def tube(path, r, n):
    path = np.array(path, float)
    steps = path[1:] - path[:-1]
    Z = np.concatenate([steps[:1], steps[:-1] + steps[1:], steps[-1:]])
    Z /= np.maximum(np.linalg.norm(Z, axis=1)[:, None], 1.e-9)
    ref = np.eye(3)[np.argmin(np.max(abs(Z), axis=0))]
    X = np.cross(Z, ref)
    X /= np.maximum(np.linalg.norm(X, axis=1)[:, None], 1.e-8)
    Y = np.cross(Z, X)
    c, s = circle(n)
    V = path[:, None, :] + r*(X[:, None, :]*c[None, :, None] + Y[:, None, :]*s[None, :, None])
    return V.reshape(-1, 3), grid(n, len(path))


def sweep():
    """The studio stage: a floor that bends up into a wall."""
    bend = [(1.9 + 2.8*sin(a), 2.8*(1 - cos(a))) for a in np.linspace(.03, pi/2, 45)]
    profile = [(-16, 0), (1.9, 0), *bend, (4.7, 18)]
    return np.array([(x, y, z) for y, z in profile for x in (-24, 24)], float), grid(2, len(profile), False)


SWEEP = sweep()
TABLE = (np.array([(-50, -50, 0), (50, -50, 0), (50, 50, 0), (-50, 50, 0)], float),
         np.array([(0, 1, 2), (0, 2, 3)], np.int32))


# Colour

def material(c, metal=0, rough=.36, emit=0):
    h = c.lstrip('#')
    if len(h) == 3:
        h = ''.join(x*2 for x in h)
    assert len(h) == 6
    return tuple((x/255)**2.2 for x in bytes.fromhex(h)) + (float(metal), max(.025, float(rough)), float(emit))


@lru_cache(3)
def canopy(dark, light, seed):
    """Blurred foliage with light between the leaves."""
    rng = np.random.default_rng(seed)
    sky = np.zeros((256, 256, 3), np.float32)
    c0, c1 = (np.array(list(bytes.fromhex(c.lstrip('#'))), np.float32) for c in (dark, light))
    sky[:] = c0
    for count, lo, hi, blur in [(90, 14, 60, 15), (100, 4, 25, 5), (46, 2, 12, 1.5)]:
        layer = sky.copy()
        for j in range(count):
            x, y = map(int, rng.integers(-25, 281, 2))
            a = int(rng.integers(lo, hi))
            t = rng.uniform(.02, .95) * (1.04 - .63*y/256)
            col = c0 + (c1 - c0)*t
            if j % 6 == 0:
                col = col*1.36 + 18
            cv2.ellipse(layer, (x, y), (a, int(a*rng.uniform(.64, 1))), float(rng.uniform(0, 180)), 0, 360,
                        tuple(map(float, col)), -1)
        sky = cv2.addWeighted(sky, .46, cv2.GaussianBlur(layer, (0, 0), blur), .54, 0)
    return cv2.resize(sky.clip(0, 255).astype(np.uint8), (N, N), interpolation=cv2.INTER_CUBIC)


class Studio:
    """One frame. workflows/astra/instruction.txt describes the methods that a program may call."""

    def __init__(self):
        self.parts = []  # (material, tag, vertices, triangles, smooth)
        self.colors = {}  # material values -> material number
        self.floor = SWEEP
        self.stage('283949')
        self.camera()
        self.focus_point = None
        self.aperture = .65
        self.plumes = []
        self.plate = None

    # Camera and surroundings

    def camera(self, eye=(2.3, -12, 5.55), target=(0, 0, 1.72), span=5.32):
        self.eye, self.target, self.span = eye, target, span

    def stage(self, color):
        if color is None:
            self.floor = None
        else:
            self.floor_material = material(color, .05, .54)

    def plane(self, color='315648', grain=.02):
        self.floor = TABLE
        self.floor_material = material(color, float(np.clip(grain, 0, .06)), 1.)  # render.cpp reads the grain as metal

    def backdrop(self, dark='173c2c', light='c3d682', seed=17):
        self.stage(None)
        self.plate = canopy(dark, light, seed)

    def focus(self, point, amount=1.):
        self.focus_point = point
        self.aperture = float(np.clip(amount, 0, 2))

    def plume(self, source, age, height, wind=0., spread=1., density=1., curl=1., duration=None):
        if age > 0 and height > 0:
            self.plumes.append((np.asarray(source, float), float(age), height, wind, spread, density, curl, duration))

    # Objects

    def options(self, color, tag=1, metal=0, rough=.36, emit=0, rot=(0, 0, 0), smooth=True, bevel=.015, n=24,
                wax=False):
        assert 1 <= int(tag) <= 65534
        key = (*material(color, metal, rough, emit), float(bool(wax)))
        m = self.colors.setdefault(key, 10 + len(self.colors))
        return (m, int(tag)), np.radians(rot), max(4, int(n)), bevel, smooth

    def add(self, look, T, V, F, smooth=True):
        V = np.asarray(V, float) @ T[:3, :3].T + T[:3, 3]
        F = np.asarray(F, np.int32)
        assert look[0] < 512 and np.isfinite(V).all() and F.min() >= 0 and F.max() < len(V)
        self.parts.append((*look, V, F, smooth))

    def box(self, center, size_xyz, color, **kw):
        look, r, _, b, _ = self.options(color, **kw)
        x, y, z = np.array(size_xyz) / 2
        if b:
            b = min(b, x*.45, y*.45, z*.45)
            V = []
            for h, a in [(-z, b), (-z + b, 0), (z - b, 0), (z, b)]:
                for i, j in [(1, 1), (-1, 1), (-1, -1), (1, -1)]:
                    side = (i*(x - a), j*(y - b - a*.5), h)
                    front = (i*(x - b - a*.5), j*(y - a), h)
                    V.extend([side, front] if i == j else [front, side])
            F = grid(8, 4).tolist()
            for i in range(1, 7):
                F.extend([(0, i + 1, i), (24, 24 + i, 25 + i)])
        else:
            V = [(i*x, j*y, k*z) for k in [-1, 1] for j in [-1, 1] for i in [-1, 1]]
            F = []
            for a, c, d, e in [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]:
                F.extend([(a, c, d), (a, d, e)])
        self.add(look, pose(*center, *r), V, F, False)

    def ball(self, center, radius, color, **kw):
        look, r, n, _, _ = self.options(color, **kw)
        radii = np.array(radius if np.ndim(radius) else [radius]*3)
        V, F = lathe([(max(.00001, cos(a)), sin(a)) for a in np.linspace(-pi/2, pi/2, n//2 + 1)], n)
        self.add(look, pose(*center, *r), V*radii, F)

    def cyl(self, center, radius, height, color, **kw):
        look, r, n, b, _ = self.options(color, **kw)
        self.add(look, pose(*center, *r), *cylinder(radius, height, n, b))

    def ring(self, center, major_radius, minor_radius, color, **kw):
        look, r, n, _, _ = self.options(color, **kw)
        profile = [(major_radius + minor_radius*cos(a), minor_radius*sin(a)) for a in np.linspace(0, 2*pi, 13)]
        self.add(look, pose(*center, *r), *lathe(profile, n))

    def rod(self, start, end, radius, color, **kw):
        look, _, n, b, _ = self.options(color, **kw)
        a, c = map(np.asarray, (start, end))
        self.add(look, axis(a, c), *cylinder(radius, np.linalg.norm(a - c), n, b))

    def tube(self, points_xyz, radius, color, **kw):
        look, _, n, _, _ = self.options(color, **kw)
        self.add(look, IDENTITY, *tube(points_xyz, radius, n))

    def mesh(self, vertices_xyz, triangle_indices, color, **kw):
        look, _, _, _, smooth = self.options(color, **kw)
        self.add(look, IDENTITY, vertices_xyz, triangle_indices, smooth)

    def fastener(self, point, normal, radius, color='b8b6aa'):
        p = np.array(point, float)
        n = unit(np.array(normal, float))
        r = radius
        top = p + n*.39*r
        self.rod(p, top, r, color, metal=.79, rough=.29, n=12, bevel=.12*r)
        u = axis(p, p + n)[:3, 0]
        self.rod(top - u*.68*r, top + u*.68*r, .085*r, '323132', rough=.5, n=5, bevel=0)

    def blade(self, base, tip, width, color, normal=(0, -1, 0), curl=.12, vein=True):
        a = np.array(base, float)
        d = np.array(tip, float) - a
        L = np.linalg.norm(d)
        if L < 1e-7:
            return
        direction = d / L
        u = np.cross(direction, normal)
        if np.linalg.norm(u) < .01:
            u = np.cross(direction, np.eye(3)[np.argmin(abs(direction))])
        u = unit(u)
        n = unit(np.cross(u, direction))
        t = np.linspace(0, 1, 15)[:, None]
        v = np.linspace(-1, 1, 7)[None, :, None]
        w = .5*width*np.maximum(.008, np.sin(t*np.pi)**.72)*(1.12 - .24*t)
        center = a + t*d + curl*L*np.sin(t*np.pi)*n
        fold = (.21*abs(v)**1.5 + .036*np.sin(14*t[:, None] + v)*v)*w[:, None]
        surface = center[:, None] + u*v*w[:, None] + fold*n
        self.mesh(surface.reshape(-1, 3), grid(7, 15, False), color, rough=.51)
        if vein:
            tone = np.array(list(bytes.fromhex(color.lstrip('#'))))
            if len(tone) == 3:
                c = bytes(np.clip(tone*.86 + 39, 0, 255).astype('uint8')).hex()
                self.tube(center[:-1] + .003*width*n, width*.012, c, n=5, rough=.56)

    def sleeve(self, a, b, outer, inner, color, metal=.5, rough=.3):
        a, b = np.array(a, float), np.array(b, float)
        h = np.linalg.norm(b - a) / 2
        if h < 1.e-7:
            return
        r = min(outer*.99, max(.001*outer, inner))
        e = min(.12*h, .18*(outer - r))
        profile = [(r, -h + e), (r + e, -h), (outer - e, -h), (outer, -h + e),
                   (outer, h - e), (outer - e, h), (r + e, h), (r, h - e), (r, -h + e)]
        look = self.options(color, metal=metal, rough=rough)[0]
        self.add(look, axis(a, b), *lathe(profile, 24))

    @staticmethod
    def separate(center_xy, half_xy, obstacle_xy, obstacle_half_xy, gap=.04):
        x, y = center_xy
        dx = x - obstacle_xy[0]
        dy = y - obstacle_xy[1]
        a = half_xy[0] + obstacle_half_xy[0] + gap - abs(dx)
        b = half_xy[1] + obstacle_half_xy[1] + gap - abs(dy)
        if min(a, b) <= 0:
            return x, y
        if a <= b:
            return (x + a if dx >= 0 else x - a), y
        return x, (y + b if dy >= 0 else y - b)

    # Drawing

    def project(self, x, y, z):
        f = unit(np.subtract(self.target, self.eye))
        r = unit(np.cross(f, [0, 0, 1]))
        up = np.cross(r, f)
        v = [np.subtract(a, b) for a, b in zip((x, y, z), self.eye)]

        def dot(w):
            return sum(a*b for a, b in zip(v, w))
        return N*(.5 + dot(r)/self.span), N*(.5 - dot(up)/self.span), dot(f)

    def packet(self):
        """The frame as bytes for render.cpp: triangle count, camera, materials, triangles."""
        parts = self.parts if self.floor is None else [(FLOOR, 0, *self.floor, True), *self.parts]
        count = sum(len(F) for _, _, _, F, _ in parts)
        assert 1 < count <= 1000000
        mats = np.zeros((512, 7), '<f4')
        mats[FLOOR, :6] = self.floor_material
        for values, m in self.colors.items():
            mats[m] = values
        data = np.empty((count, 20), '<f4')
        verts = np.concatenate([V for _, _, V, _, _ in parts])
        faces = np.concatenate([F for _, _, _, F, _ in parts])
        smooth = np.repeat([bool(s) for *_, s in parts], [len(F) for _, _, _, F, _ in parts])
        start = offset = 0
        for m, tag, V, F, _ in parts:
            end = start + len(F)
            faces[start:end] += offset
            data[start:end, 18:] = [m, tag]
            start = end
            offset += len(V)
        pts = verts[faces]
        n = np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0])
        data[:, :9] = pts.reshape(-1, 9)
        normals = data[:, 9:18].reshape(-1, 3, 3)
        if smooth.any():
            sf, sn = faces[smooth], n[smooth]
            vn = np.zeros_like(verts)
            for j in range(3):
                np.add.at(vn, sf[:, j], sn)
            vn /= np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-12)
            normals[smooth] = vn[sf]
        if not smooth.all():
            fn = n[~smooth]
            fn /= np.maximum(np.linalg.norm(fn, axis=-1, keepdims=True), 1e-12)
            normals[~smooth] = fn[:, None, :]
        assert np.isfinite(data).all() and np.isfinite(mats).all()
        return struct.pack('<i7f', count, *self.eye, *self.target, self.span) + mats.tobytes() + data.tobytes()

    def finish(self, rgb, dep, ids):
        """After shade(): the backdrop behind everything, then the focus, then the smoke."""
        if self.plate is not None:
            cv2.copyTo(self.plate, (ids == 0).astype(np.uint8), rgb)
        if self.aperture > 0:
            z = self.project(*(self.target if self.focus_point is None else self.focus_point))[2]
            coc = np.abs(dep - z)*(5*self.aperture/self.span)
            w = cv2.GaussianBlur(np.minimum(coc, 2.6), (5, 5), .85)
            a = np.clip((w - .24)*.82, 0, 1)
            b = np.clip((w - 1.30)*.74, 0, 1)
            mid = cv2.GaussianBlur(rgb, (7, 7), 1.05)
            far = cv2.GaussianBlur(rgb, (13, 13), 2.32)
            rgb = cv2.blendLinear(cv2.blendLinear(rgb, mid, 1 - a, a), far, 1 - b, b)
        for plume in self.plumes:
            self.smoke(rgb, dep, *plume)
        return rgb

    def smoke(self, rgb, dep, source, t, height, wind, spread, density, curl, duration):
        lo = max(0, t - duration) if duration is not None else 0
        rise = 1.95
        hi = min(t, rise)
        if hi <= lo:
            return
        a = np.linspace(lo, hi, 400, dtype=np.float32)[:, None]
        born = t - a
        u = a / rise
        phase = 4.6*a - 2.6*t + .72*np.sin(3.4*born)
        eddy = 8.7*a - 3.7*t + .86*np.sin(phase)
        # The wind is strongest for the first smoke. The foot stays at the source.
        advect = wind*np.exp(-1.75*born)*(-np.expm1(-2.8*a))/2.8
        cx = advect + curl*u*(.071*np.sin(phase) + .045*np.sin(eddy))
        cz = u + curl*u*(.032*np.cos(phase) + .025*np.cos(eddy))
        v = np.linspace(-1, 1, 23, dtype=np.float32)[None, :]
        theta = 7.9*a - 3.6*t + 1.4*np.sin(phase) + v*(1.35 + 2.4*u)
        w = (.002 + .014*u + .070*u**1.8)*spread
        X = cx + w*(v*np.cos(theta) + .25*np.sin(2*theta + v))
        Y = w*v*np.sin(theta) + .03*u*np.sin(6*a - t)
        Z = cz + w*(.5*v*np.sin(theta) + .22*np.cos(theta*1.7))
        px, py, pz = self.project(source[0] + height*X, source[1] + height*Y, source[2] + height*Z)
        x = np.floor(px).astype(np.int32)
        y = np.floor(py).astype(np.int32)
        valid = (x >= 0) & (x < N - 1) & (y >= 0) & (y < N - 1)
        if not valid.any():
            return
        x = x[valid]
        y = y[valid]
        dx = px[valid] - x
        dy = py[valid] - y
        top, bottom = max(0, y.min() - 28), min(N, y.max() + 29)
        left, right = max(0, x.min() - 28), min(N, x.max() + 29)
        scale = N*height/self.span
        mass = (1 - u**2)*np.clip(12*born + .14, 0, 1)*(.38 + .62*np.cos(1.45*v)**2)
        mass *= 1 + .44*np.exp(-((born - .21)/.19)**2)
        mass *= density*scale*(hi - lo)/(rise*399*23)*1.96
        mass = mass[valid]*(dep[y, x] + .015 > pz[valid])
        layer = np.zeros((bottom - top, right - left), np.float32)
        for a, b, k in [(0, 0, (1 - dx)*(1 - dy)), (0, 1, (1 - dx)*dy), (1, 0, dx*(1 - dy)), (1, 1, dx*dy)]:
            np.add.at(layer, (y - top + b, x - left + a), mass*k)
        fine = cv2.GaussianBlur(layer, (0, 0), float(np.clip(.0032*scale, 1, 2.3)))
        soft = cv2.GaussianBlur(layer, (0, 0), float(np.clip(.010*scale, 2.4, 7.)))
        opacity = -np.expm1(-(.62*fine + .38*soft))
        region = rgb[top:bottom, left:right]
        tint = np.array([199, 211, 222], np.float32)
        region[:] = np.clip(region + (tint - region)*opacity[..., None], 0, 255).astype(np.uint8)


# The run

def tile_remap():
    """cv2.remap refuses maps of more than 32766 rows. Programs use such maps to sample long lists of points."""
    remap = cv2.remap

    def tiled(src, map1, map2, *args, **kw):
        if map1.shape[0] < 32767:
            return remap(src, map1, map2, *args, **kw)
        return np.concatenate([remap(src, map1[j:j + 16384], None if map2 is None else map2[j:j + 16384], *args, **kw)
                               for j in range(0, len(map1), 16384)], axis=0)
    cv2.remap = tiled


def seed():
    random.seed(17)
    np.random.seed(17)


def draw(lane, video, done, program):
    """Draw every LANES-th frame into the shared memory `video` and write one byte to `done` after each."""
    film = os.memfd_create('film')
    os.ftruncate(film, 9*N*N)
    shared = mmap.mmap(film, 9*N*N)
    color = np.frombuffer(shared, np.uint8, 3*N*N).reshape(N, N, 3)
    dep = np.frombuffer(shared, '<f4', N*N, 3*N*N).reshape(N, N)
    ids = np.frombuffer(shared, '<u2', N*N, 7*N*N).reshape(N, N)
    dep.setflags(write=False)
    ids.setflags(write=False)
    tracer = Path(__file__).with_name('render')
    with sp.Popen([tracer, str(film)], pass_fds=(film,), stdin=sp.PIPE, stdout=sp.PIPE) as p:
        first = Studio()
        program['scene'](0, first)
        p.stdin.write(struct.pack('<4f', *first.target, first.span))  # the lamps stay where the first frame puts them
        last = None
        for i in range(lane, FRAMES, LANES):
            seed()
            s = Studio()
            program['scene'](i, s)
            packet = s.packet()
            if packet != last:  # else the picture of the last frame is still there
                p.stdin.write(packet)
                p.stdin.flush()
                last = packet
                if p.stdout.read(1) != b'R':
                    raise RuntimeError('tracer did not produce frame')
            out = np.asarray(program['shade'](i, color.copy(), dep, ids, s.project))
            assert out.shape == color.shape and (out.dtype == np.uint8 or np.isfinite(out).all())
            out = np.require(out if out.dtype == np.uint8 else out.clip(0, 255), np.uint8, ['C', 'W'])
            video[i] = s.finish(out, dep, ids)
            os.write(done, b'1')
        p.stdin.close()
        assert p.wait() == 0


def main():
    code = sys.stdin.read()
    video = np.frombuffer(mmap.mmap(-1, FRAMES*3*N*N), np.uint8).reshape(FRAMES, N, N, 3)
    tile_remap()
    cv2.setNumThreads(1)
    program = {'__name__': 'submission'}
    seed()
    exec(compile(code, 'submission.py', 'exec'), program)
    lanes = []
    for lane in range(LANES):
        r, w = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(r)
            try:
                draw(lane, video, w, program)
            except BaseException:
                traceback.print_exc()
                os._exit(1)
            os._exit(0)
        os.close(w)
        lanes.append((pid, r))
    ff = sp.Popen(['ffmpeg', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1024x1024', '-r', '24',
                   '-i', '-', '-an', '-c:v', 'libx264', '-threads', '4', '-crf', '13', '-pix_fmt', 'yuv420p',
                   '-movflags', '+faststart', 'movie.mp4'], stdin=sp.PIPE)
    for i in range(FRAMES):
        assert os.read(lanes[i % LANES][1], 1) == b'1', ('frame failed', i)
        ff.stdin.write(video[i])
    for pid, _ in lanes:
        assert os.waitpid(pid, 0)[1] == 0
    ff.stdin.close()
    assert ff.wait() == 0


if __name__ == '__main__':
    main()
