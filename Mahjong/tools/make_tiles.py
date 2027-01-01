#!/usr/bin/env python3
"""A mahjong kövek pixelgrafikájának előállítása.

Minden kő 54x66 képpont: 48x60-as előlap, plusz 6 képpontnyi bal és alsó oldallap.
A minták 8-szoros méretben készülnek, majd képpontokra átlagolódnak, és ekkor kapnak árnyékolást.
Futtatás: python3 make_tiles.py   ->  a kész képet beírja a ../mahjong.html fájlba.
Kell hozzá: Pillow, numpy és egy kínai Kaiti betűkészlet (KAITI).
"""
import base64, io, math, pathlib, random, re, sys
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

KAITI = '/Applications/Microsoft Word.app/Contents/Resources/DFonts/Kaiti.ttf'
W, H, D, S = 48, 60, 6, 8
COLS = 7
BAYER = (np.array([[0,8,2,10],[12,4,14,6],[3,11,1,9],[15,7,13,5]]) + .5) / 16 - .5
dither = np.tile(BAYER, (H//4+1, W//4+1))[:H, :W, None]
YY, XX = np.mgrid[0:H*S, 0:W*S]
XX = (XX + .5) / S; YY = (YY + .5) / S

def rgb(h): return np.array([int(h[i:i+2], 16) for i in (1, 3, 5)], float)
def mix(a, b, t): return a + (b - a) * t
def down(a): return a.reshape(H, S, W, S, -1).mean((1, 3))
def moved(a, dx, dy):
    o = np.zeros_like(a)
    h, w = a.shape[:2]
    o[max(dy,0):h+min(dy,0), max(dx,0):w+min(dx,0)] = a[max(-dy,0):h-max(dy,0), max(-dx,0):w-max(dx,0)]
    return o

# ---------- előlap és oldallapok ----------
def paper():
    y, x = np.mgrid[0:H, 0:W]
    t = np.clip((W - x) / W * .5 + y / H * .5, 0, 1)[..., None]
    c = mix(rgb('#fffef6'), rgb('#f3e6b6'), t)
    c = np.round((c + dither * 9) / 5) * 5
    c[:, 0] = rgb('#fffdf0'); c[0, :] = rgb('#fffdf0')
    c[:, -1] = rgb('#b9a878'); c[-1, :] = rgb('#b09c68')
    c[1:-1, -2] = rgb('#e6d9ab'); c[-2, 1:-1] = rgb('#dccd9b')
    return c

def face_mask():
    m = np.ones((H, W), bool)
    for y, x in ((0,0),(0,1),(1,0)):
        for yy in (y, H-1-y):
            for xx in (x, W-1-x): m[yy, xx] = False
    return m

def assemble(face):
    out = np.zeros((H+D, W+D, 4))
    m = face_mask()
    left = ['#fff3c0', '#e9d898', '#cdb878', '#3f9a34', '#2c7d28', '#1a5a1c']
    bott = ['#b39a5e', '#9d8449', '#806a38', '#256b24', '#1b551c', '#103c13']
    for k in range(D, 0, -1):
        y, x = np.nonzero(m)
        col = np.where(((y - x*3) > H-10)[:, None] | (y >= H-2)[:, None], rgb(bott[k-1]), rgb(left[k-1]))
        out[y+k, x+D-k, :3] = col
        out[y+k, x+D-k, 3] = 255
    y, x = np.nonzero(m)
    out[y, x+D, :3] = face[y, x]; out[y, x+D, 3] = 255
    return np.clip(out, 0, 255).astype(np.uint8)

# ---------- festés ----------
class Face:
    def __init__(self): self.px = paper()
    def layer(self, col, a, shadow=.3):
        """col: HxWx3, a: HxW – finom vetett árnyékkal kerül a papírra."""
        a = np.round(np.clip(a, 0, 1) * 5) / 5
        if shadow:
            s = np.clip(moved(a, 1, 1) - a, 0, 1)[..., None] * shadow
            self.px = mix(self.px, rgb('#7a6434'), s)
        self.px = mix(self.px, col, a[..., None])
    def hires(self, col, mask, shadow=.3):
        a = down(mask.astype(float))
        c = down(col * mask[..., None]) / np.maximum(a, 1e-6)
        self.layer(np.round(c / 8) * 8, a[..., 0], shadow)
    def ink(self, mask, hi, mid, lo):
        """Ecsetvonás: fent világosabb, lent sötétebb, a fény felőli élén csillanással."""
        a = down(mask.astype(float))[..., 0]
        y = np.nonzero(a.max(1) > .2)[0]
        t = np.clip((np.arange(H) - y[0]) / max(1, y[-1]-y[0]), 0, 1)[:, None, None]
        c = mix(mix(rgb(hi), rgb(mid), .55), rgb(lo), t * .6) * np.ones((H, W, 1))
        lit = np.clip(a - moved(a, 1, 1), 0, 1)[..., None]
        dark = np.clip(a - moved(a, -1, -1), 0, 1)[..., None]
        c = mix(c, rgb(hi), lit * .75); c = mix(c, rgb(lo), dark * .8)
        self.layer(c, np.clip(a * 1.25 - .08, 0, 1), .45)
    def glyph(self, ch, cx, cy, size, pal, bold=.45, sx=1, sy=1):
        f = ImageFont.truetype(KAITI, int(size * S))
        im = Image.new('L', (W*S*2, W*S*2))
        ImageDraw.Draw(im).text((W*S, W*S), ch, 255, f, 'mm', stroke_width=int(bold * S))
        im = im.crop(im.getbbox()); im = im.resize((int(im.width*sx), int(im.height*sy)))
        big = Image.new('L', (W*S, H*S))
        big.paste(im, (int(cx*S - im.width/2), int(cy*S - im.height/2)))
        self.ink(np.asarray(big) / 255, *pal)

# világos, közép, sötét
BLUE  = ('#7f97f0', '#2f45b8', '#141f6b')
GREEN = ('#7fc46a', '#2c7a34', '#0f3f1a')
RED   = ('#f58a62', '#cc3a22', '#741408')
INK   = ('#5d6472', '#1d1f26', '#050507')
CRIM  = ('#ff6a4c', '#d01c14', '#7c0806')
JADE  = ('#5fd07c', '#12893c', '#06501f')

# ---------- korongok ----------
def disc(f, cx, cy, r, pal):
    hi, mid, lo = map(rgb, pal)
    dx, dy = (XX-cx)/r, (YY-cy)/r
    q = np.hypot(dx, dy); light = np.clip(.5 - (dx+dy)*.42, 0, 1)[..., None]
    solid = np.where(light < .5, mix(lo, mid, light*2), mix(mid, hi, light*2-1))
    pale = mix(rgb('#f4ecd0'), rgb('#ffffff'), light)
    bands = [(.80,1,0),(.64,.80,1),(.38,.64,0),(.22,.38,1),(0,.22,0)]
    c = np.zeros(XX.shape + (3,))
    for a, b, p in bands:
        m = (q >= a) & (q < b); c[m] = (pale if p else solid)[m]
    rim = (q >= .9) & (q < 1); c[rim] = mix(c[rim], lo, .55)
    f.hires(c, q < 1, .5)

def dot1(f):
    cx, cy, r = 23.5, 29.5, 20.5
    dx, dy = XX-cx, YY-cy; q = np.hypot(dx, dy); an = np.arctan2(dy, dx)
    light = np.clip(.5 - (dx+dy)/r*.42, 0, 1)[..., None]
    def sh(p): 
        hi, mid, lo = map(rgb, p); return np.where(light < .5, mix(lo, mid, light*2), mix(mid, hi, light*2-1))
    g, b, rd = sh(GREEN), sh(BLUE), sh(RED); pale = mix(rgb('#f4ecd0'), rgb('#ffffff'), light)
    c = g.copy()
    def put(m, col): c[m] = col[m]
    put(q < 17.6, pale)
    n = 12; pet = np.abs(((an*n/(2*math.pi)) % 1) - .5)            # szirmok
    put((q < 16.6) & (q > 9.8) & (pet < .36 - (q-9.8)*.018), b)
    put((q > 12) & (q < 15) & (pet < .11), pale)
    put(q < 9.6, g); put(q < 8, pale)
    n = 8; pet = np.abs(((an*n/(2*math.pi)) % 1) - .5)
    put((q < 7.2) & (pet < .34), rd); put(q < 3.6, pale); put(q < 2.5, rd)
    f.hires(c, q < r, .5)

DOTS = {
 2: (9.5, [(23.5,18,'B'),(23.5,43,'G')]),
 3: (8.2, [(11.5,13,'B'),(23.5,31,'R'),(35.5,48.5,'G')]),
 4: (8.4, [(13,18,'G'),(33,18,'B'),(13,44,'B'),(33,44,'G')]),
 5: (7.6, [(11.5,16,'G'),(34.5,17.5,'B'),(23,31.5,'R'),(11.5,47,'B'),(34.5,47,'G')]),
 6: (7.2, [(13,13.5,'G'),(32,13.5,'G'),(13,32,'R'),(32,32,'R'),(13,48.5,'R'),(32,48.5,'R')]),
 7: (6.6, [(9.5,10.5,'G'),(22.5,15,'G'),(35.5,20,'G'),(13,34.5,'R'),(32,34.5,'R'),(13,49,'R'),(32,49,'R')]),
 8: (6.3, [(x,y,'B') for x in (13.5,31.5) for y in (10.5,23.8,37.1,50.4)]),
 9: (6.5, [(x,y,c) for y,c in ((15.5,'B'),(32.5,'R'),(49.5,'G')) for x in (9,23,37)]),
}
def centre(xs, ys):
    """Ennyivel kell eltolni a mintát, hogy a kő közepére kerüljön."""
    return 23.5 - (min(xs)+max(xs))/2, 29.5 - (min(ys)+max(ys))/2

def dots(v):
    f = Face()
    if v == 1: dot1(f)
    else:
        r, pts = DOTS[v]; ox, oy = centre([q[0] for q in pts], [q[1] for q in pts])
        for x, y, c in pts: disc(f, x+ox, y+oy, r, {'B':BLUE,'G':GREEN,'R':RED}[c])
    return f

# ---------- bambusz ----------
def stick(f, x0, y0, x1, y1, pal, w=1):
    hi, mid, lo = map(rgb, pal)
    L = math.hypot(x1-x0, y1-y0); ux, uy = (x1-x0)/L, (y1-y0)/L
    t = (XX-x0)*ux + (YY-y0)*uy; n = (XX-x0)*uy - (YY-y0)*ux
    if uy >= 0: n = -n                      # a fény mindig balról jön
    hw = np.full(t.shape, 1.75*w)
    for k in (1.5, L/2, L-1.5):
        e = 1 - ((t-k)/1.75)**2
        hw = np.maximum(hw, 3.7*w*np.sqrt(np.clip(e, 0, 1)))
    m = (np.abs(n) < hw) & (t > 0) & (t < L)
    u = np.clip(n/hw, -1, 1)
    c = np.where((u < -.62)[..., None], mid, np.where((u < .05)[..., None], hi, np.where((u < .5)[..., None], mid, lo)))
    for k in (1.5, L/2, L-1.5): c = np.where((np.abs(t-k-1.35) < .45)[..., None], lo, c)
    f.hires(c, m, .5)

def bams(v):
    f = Face(); G, R = GREEN, RED; todo = []
    def st(x, y, h, p): todo.append((x, y-h/2, x, y+h/2, p, 1))
    if v == 1: peacock(f)
    if v == 2: st(23.5,18,22,G); st(23.5,44,22,G)
    if v == 3: st(23.5,18,22,G); st(12.5,44,22,G); st(34.5,44,22,G)
    if v == 4: [st(x,y,22,G) for y in (18,44) for x in (13,33)]
    if v == 5: [st(x,y,21,G) for y in (18,45) for x in (9.5,36)]; st(22.75,31.5,22,R)
    if v == 6: [st(x,y,22,G) for y in (18,44) for x in (9,22.5,36)]
    if v == 7: st(23,11.5,15.5,R); [st(x,y,15.5,G) for y in (30,48.5) for x in (9,23,37)]
    if v == 8:
        for s in (1, -1):
            o = lambda y: 31.5 + s*(y-31.5)
            for a, b in ((17,23.5),(30,23.5)):
                y0, y1 = o(25), o(13)
                todo.append((10 if a == 17 else 37, y0, b, y1, G, .8))
            for x in (9.5, 37.5): todo.append((x, min(o(7),o(27)), x, max(o(7),o(27)), G, 1))
    if v == 9: [st(x,y,16.5,p) for y in (13,31.5,50) for x,p in ((9,G),(23,R),(37,G))]
    if todo:
        ox, oy = centre([q[k] for q in todo for k in (0,2)], [q[k] for q in todo for k in (1,3)])
        for x0, y0, x1, y1, p, w in todo: stick(f, x0+ox, y0+oy, x1+ox, y1+oy, p, w)
    return f

class Pic:
    """Kézi rajz 8-szoros méretben, a 48x60-as koordinátákkal."""
    def __init__(self, bg=None):
        self.im = Image.new('RGBA', (W*S, H*S), bg or (0,0,0,0)); self.d = ImageDraw.Draw(self.im)
    def sc(self, p): return [(x*S, y*S) for x, y in p]
    def poly(self, p, c): self.d.polygon(self.sc(p), c)
    def line(self, p, c, w):
        self.d.line(self.sc(p), c, int(w*S), 'curve')
        for x, y in (p[0], p[-1]): self.oval(x, y, w/2, w/2, c)
    def oval(self, x, y, rx, ry, c): self.d.ellipse([(x-rx)*S,(y-ry)*S,(x+rx)*S,(y+ry)*S], c)
    def leaf(self, x0, y0, x1, y1, w, c, c2=None, bend=0):
        L = math.hypot(x1-x0, y1-y0); nx, ny = -(y1-y0)/L, (x1-x0)/L
        mid = [(mix(x0,x1,t)+nx*bend*math.sin(math.pi*t), mix(y0,y1,t)+ny*bend*math.sin(math.pi*t)) for t in np.linspace(0,1,15)]
        k = [w*math.sin(math.pi*t**.8) for t in np.linspace(0,1,15)]
        a = [(x+nx*q, y+ny*q) for (x,y),q in zip(mid,k)]; b = [(x-nx*q, y-ny*q) for (x,y),q in zip(mid,k)]
        self.poly(a + b[::-1], c)
        if c2: self.poly(mid + b[::-1], c2)
    def to(self, f, shadow=.35):
        a = np.asarray(self.im).astype(float)
        m = a[..., 3] / 255
        al = down(m); c = down(a[..., :3]*m[..., None]) / np.maximum(al, 1e-6)
        c = np.round((c + dither*10) / 10) * 10
        f.layer(np.clip(c, 0, 255), al[..., 0], shadow)
def curve(p0, p1, p2, n=20):
    return [((1-t)**2*p0[0]+2*t*(1-t)*p1[0]+t*t*p2[0], (1-t)**2*p0[1]+2*t*(1-t)*p1[1]+t*t*p2[1]) for t in np.linspace(0,1,n)]

def peacock(f):
    p = Pic(); ox, oy = 17, 42
    for R0, n, lenw in ((35,9,4.2),(27,8,3.8),(19,6,3.4)):                 # faroktollak három sorban
        for i in range(n):
            a = math.radians(-106 + i*(118/(n-1)))
            x, y = ox+math.cos(a)*R0*.86, oy+math.sin(a)*R0
            x = min(x, 43.5); y = max(y, 6.5)
            p.leaf(ox, oy, x+math.cos(a)*2.5, y+math.sin(a)*2.5, lenw, '#0f5a3a', '#1f8a4c')
            p.oval(x, y, 3.5, 3.5, '#0c4030'); p.oval(x, y, 2.9, 2.9, '#e0b93c')
            p.oval(x, y, 2.1, 2.1, '#2f8fe0'); p.oval(x+.3, y+.3, 1.1, 1.1, '#14206e')
    p.line([(19,52),(18,57)], '#8a5a1c', 1.3); p.line([(23,52),(24,57)], '#8a5a1c', 1.3)
    p.line([(15,57.3),(27,57.3)], '#6b4a1c', 1.2)
    p.oval(20, 46, 8, 7.5, '#0d2f7c'); p.oval(18.6, 44.6, 6.4, 6, '#1c5cc4'); p.oval(17, 43, 3.6, 3.4, '#4fa4f0')
    neck = curve((17,45),(7,36),(13,25)); p.line(neck, '#0d2f7c', 6); p.line([(x-.5,y) for x,y in neck], '#1f66cc', 4.2)
    p.line([(x-1.2,y-.3) for x,y in neck[3:]], '#6fbaf5', 1.4)
    p.oval(12.5, 23.5, 4, 3.6, '#0d2f7c'); p.oval(12.2, 23.2, 3.2, 2.9, '#2a74d8')
    p.poly([(9.5,22.3),(4.8,25),(9.8,25.4)], '#e8a020')
    p.oval(11.2, 22.8, 1.3, 1.3, '#ffffff'); p.oval(11, 22.9, .7, .7, '#000000')
    for dx in (-3, 0, 3): p.line([(12.5,20.5),(12.5+dx,15.5)], '#0d2f7c', .8); p.oval(12.5+dx, 15, 1.2, 1.2, '#e03a28')
    p.to(f)

# ---------- írásjegyek ----------
NUM = '一二三四伍六七八九'
def chars(v):
    f = Face()
    f.glyph(NUM[v-1], 23.5, 13.5, 25, INK, .5, 1.12, .84 if v > 3 else 1)
    f.glyph('萬', 23.5, 41.5, 32, CRIM, .35, 1.1, 1.02)
    return f
def wind(i):
    f = Face(); f.glyph('東南西北'[i], 23.5, 29.5, 43, INK, .8, 1, 1.13); return f
def dragon(i):
    f = Face()
    if i < 2: f.glyph('中發'[i], 23.5, 29.5, 43, (CRIM, JADE)[i], .9 if i == 0 else .55, 1, 1.13); return f
    p = Pic(); o = ('#4a5a86', '#8fa0cc')
    def box(x0, y0, x1, y1):
        for off, c in ((.7, o[1]), (0, o[0])):
            p.d.rectangle([(x0+off)*S, (y0+off)*S, (x1+off)*S-1, (y1+off)*S-1], outline=c, width=int(1*S))
    for g in ((4,4,43,55), (7,7,40,52)): box(*g)
    for x0, x1 in ((21,22.6),(25,26.6)):
        for y0, y1 in ((4,15),(44,55)): p.d.rectangle([x0*S,y0*S,x1*S-1,y1*S-1], o[0])
    for y0, y1 in ((27,28.6),(31,32.6)):
        for x0, x1 in ((4,13),(34,43)): p.d.rectangle([x0*S,y0*S,x1*S-1,y1*S-1], o[0])
    for a in ((4,4,1,1),(43,4,-1,1),(4,55,1,-1),(43,55,-1,-1)): p.line([a[:2], (a[0]+a[2]*8, a[1]+a[3]*10)], o[0], 1)
    box(12, 14, 35, 45); box(14.8, 17, 32.2, 42)
    p.d.rectangle([18*S,21*S,29*S-1,38*S-1], '#fffef6', o[0], int(1.5*S)); p.to(f, .5); return f

# ---------- virágok és évszakok ----------
def flower(i):
    f = Face(); p = Pic(); rnd = random.Random(5+i)
    if i == 0:      # szilvavirág
        for pts, w in ((curve((3,57),(16,48),(20,34)),4.6),(curve((20,34),(24,24),(40,17)),3),(curve((17,42),(30,42),(42,34)),2.4),(curve((21,31),(13,26),(9,16)),2.2)):
            p.line(pts, '#33201a', w); p.line([(x-.5,y-.5) for x,y in pts], '#7d5440', w*.4)
        def bloom(x, y, r):
            for k in range(5):
                a = math.radians(k*72-90); p.oval(x+math.cos(a)*r, y+math.sin(a)*r, r*.86, r*.86, '#a81c48')
            for k in range(5):
                a = math.radians(k*72-90); p.oval(x+math.cos(a)*r-.25, y+math.sin(a)*r-.3, r*.66, r*.66, '#f0658c')
                p.oval(x+math.cos(a)*r*1.1-.5, y+math.sin(a)*r*1.1-.6, r*.34, r*.34, '#ffc0d0')
            p.oval(x, y, r*.5, r*.5, '#8a1030'); p.oval(x, y, r*.3, r*.3, '#ffd84a')
        bloom(22,32,4.4); bloom(37,18,3.6); bloom(38,38,4.2); bloom(10,19,3.4); bloom(14,46,3.6)
        for x, y in ((29,24),(28,46),(43,27)): p.oval(x,y,1.9,1.9,'#a81c48'); p.oval(x-.4,y-.5,1.1,1.1,'#ff8aa8')
    if i == 1:      # orchidea
        for x1,y1,b,w in ((6,22,-6,1.8),(41,16,6,2.2),(46,38,-5,1.9),(3,42,6,1.8),(31,14,2,1.6),(44,52,-5,1.6),(8,54,4,1.5)):
            p.leaf(24,58,x1,y1,w,'#1a4a24','#3f9a44',b)
        for pts in (curve((23,57),(19,36),(14,27)), curve((25,57),(29,42),(36,32))): p.line(pts, '#5a7a2c', 1.2)
        def orch(x, y, r):
            for c, q in (('#9a1830',1),('#ea4a5c',.72)):
                for a in (-90,-150,-30,150,30): 
                    t = math.radians(a); p.leaf(x,y,x+math.cos(t)*r*(.85+.15*q),y+math.sin(t)*r*(.85+.15*q),r*.3*q,c)
            p.oval(x,y+r*.25,r*.3,r*.4,'#ffd0b0'); p.oval(x,y,r*.17,r*.17,'#8a1020')
        orch(13,25,9); orch(36,31,7.5); orch(25,17.5,5.5)
    if i == 2:      # krizantém
        for a,b in (((20,40),(2,55)),((28,42),(45,56)),((12,26),(3,17)),((34,24),(43,13))): p.leaf(*a,*b,4.4,'#1c3a24','#3a7a3c')
        for R0, n, c1, c2 in ((19,18,'#9a5c08','#f2b41e'),(15.5,16,'#b06e0c','#fccb34'),(11.5,13,'#b87810','#ffdc55'),(7.5,9,'#c08818','#ffea80')):
            for k in range(n):
                a = math.radians(k*360/n + R0*7)
                x, y = 23.5+math.cos(a)*R0, 34.5+math.sin(a)*R0
                p.leaf(23.5,34.5,x,y,2.7,c1); p.leaf(23.5,34.5,mix(23.5,x,.95),mix(34.5,y,.95),1.8,c2)
        p.oval(23.5,34.5,3,3,'#b87810'); p.oval(23.2,34.2,2,2,'#fff0a0')
    if i == 3:      # bambusz
        for x0,x1,w in ((15,18,5),(31,36,4.4)):
            for k in range(4):
                t0, t1 = k/4, (k+1)/4
                a = (mix(x0,x1,t0), mix(59,12 if x0 == 15 else 15,t0)); b = (mix(x0,x1,t1), mix(59,12 if x0 == 15 else 15,t1))
                p.line([a,(b[0],b[1]+1)], '#14501f', w); p.line([(a[0]-.3,a[1]-.6),(b[0]-.3,b[1]+1.6)], '#3c9a3c', w*.66)
                p.line([(a[0]-1,a[1]-1),(b[0]-1,b[1]+2)], '#a4e07c', w*.2); p.line([(b[0]-w*.55,b[1]+.4),(b[0]+w*.55,b[1]+.4)], '#0c3a16', 1)
        for a in ((17,24,3,31),(17,24,6,20),(17,24,8,38),(18,24,29,31),(18,24,27,18),(34,29,45,38),(34,29,46,28),(34,29,25,40),(34,29,42,46)): p.leaf(*a,2.3,'#12491c','#47a845',1)
    p.im = ImageChops.offset(p.im, 0, -(5, 4, 5, 4)[i]*S); p.to(f); return f

def sky(p, top, bot, y1):
    for y in range(0, int(y1*S)): p.d.line([(0,y),(W*S,y)], tuple(int(v) for v in mix(rgb(top), rgb(bot), y/(y1*S))))
def season(i):
    f = Face(); p = Pic(); r = random.Random(3+i)
    if i == 0:      # tavasz: fűzfa a dombon
        sky(p,'#9cc4f4','#f0ecfa',60); p.oval(10,46,26,18,'#a39be0'); p.oval(40,45,20,13,'#8d9be0')
        p.oval(14,64,40,20,'#2f9a50'); p.oval(36,66,32,18,'#6cc85c'); p.oval(10,67,24,16,'#46ae54')
        p.line(curve((29,53),(26,40),(27,27)), '#4a2c16', 3.4); p.line(curve((28,52),(25.5,40),(26.5,27)), '#94683a', 1.2)
        for cx,cy,rx,ry in ((27,23,13,8),(18,26,7,6),(36,27,7,6)): p.oval(cx,cy,rx,ry,'#2f8038')
        for cx,cy,rx,ry in ((25,21,10,5.5),(17,25,5,4),(35,25,5,4)): p.oval(cx,cy,rx,ry,'#7cc850')
        for k in range(12):
            x = 11+k*2.9; L = 15+r.random()*7; p.line(curve((mix(x,27,.35),24),(x,27),(x+(x-27)*.09,24+L)), ('#3f9440','#a2dc60')[k%2], 1.3)
        for _ in range(13): x,y=r.uniform(3,45),r.uniform(50,57); p.oval(x,y,1,1,r.choice(['#ff7ca8','#ffffff','#ffe04a']))
    if i == 1:      # nyár: nap, tó és lótusz
        sky(p,'#3c9cf0','#d8f2ff',36); p.oval(35,19,8.5,8.5,'#ffe78a'); p.oval(35,19,6.5,6.5,'#ffc21c'); p.oval(33.6,17.6,3.2,3.2,'#fff3b0')
        p.poly([(0,34),(10,24),(18,31),(28,25),(40,33),(48,30),(48,38),(0,38)], '#3c8a5c'); p.poly([(0,34),(10,24),(13,38),(0,38)], '#64b070')
        for y in range(36*S, 60*S): p.d.line([(0,y),(W*S,y)], tuple(int(v) for v in mix(rgb('#58b8e4'),rgb('#124a90'),(y/S-36)/24)))
        for _ in range(12): x,y=r.uniform(0,42),r.uniform(38,58); p.line([(x,y),(x+5,y)],'#a8e4f8',.7)
        for x,y,w in ((12,54,10),(37,55,9),(40,44,6),(8,43,6)): p.oval(x,y,w,w*.36,'#0e4a2c'); p.oval(x-.5,y-.7,w*.85,w*.27,'#48b04c')
        for a,c in ((-165,'#c02868'),(-15,'#c02868'),(-140,'#e84c88'),(-40,'#e84c88'),(-115,'#ff8cb4'),(-65,'#ff8cb4'),(-90,'#ffd0e0')):
            t=math.radians(a); p.leaf(24,52,24+math.cos(t)*14,52+math.sin(t)*15,3.3,'#8c1448'); p.leaf(24,52,24+math.cos(t)*13,52+math.sin(t)*14,2.5,c)
        p.oval(24,51.5,2.4,1.8,'#ffd030')
    if i == 2:      # ősz: sárga-vörös liget
        sky(p,'#7ccce4','#fdf0b4',34); p.d.rectangle([0,34*S,W*S,H*S], '#f0b838'); p.oval(24,62,34,14,'#d07818'); p.oval(20,63,24,10,'#f0a428')
        p.poly([(21,60),(25,47),(28,47),(35,60)], '#f8e0a0')
        for x,y,s,cs in ((23,30,.75,('#b86a10','#f0b020','#ffe868')),(8,27,1.05,('#8c2408','#dc5014','#ff9838')),(39,28,1.05,('#9c5808','#ecA018','#ffe058'))):
            p.line([(x,56-(s<1)*7),(x,y)], '#3c1c0c', 3*s); p.line([(x-.6,55-(s<1)*7),(x-.6,y)], '#8c5430', 1*s)
            p.line([(x,y+10),(x-5*s,y+2)], '#3c1c0c', 1.3); p.line([(x,y+8),(x+5*s,y)], '#3c1c0c', 1.3)
            blobs = [(math.cos(k*2.4)*math.sqrt(k/34)*9.5*s, math.sin(k*2.4)*math.sqrt(k/34)*10.5*s) for k in range(34)][::-1]
            for lv, c in enumerate(cs):
                for bx,by in blobs[lv*2::1+lv]: p.oval(x+bx-lv*.9,y+by-lv*1.1,(3.4-lv*.85)*s,(3-lv*.8)*s,c)
        for _ in range(22): x,y=r.uniform(1,47),r.uniform(48,58); p.oval(x,y,.9,.7,r.choice(['#c02c10','#ffe860','#8c3c0c']))
    if i == 3:      # tél: havas hegy és fenyők
        sky(p,'#5c6cb4','#dce4fa',44); p.poly([(-4,46),(12,20),(22,34),(31,13),(52,44)], '#4c5890')
        p.poly([(31,13),(52,44),(34,46),(33,30)], '#343c70'); p.poly([(12,20),(22,34),(15,46),(13,32)], '#3c4680')
        p.poly([(31,13),(24,25),(27.5,23.5),(29,28),(32,23),(35,27),(37,23.5),(39.5,25.5)], '#ffffff'); p.poly([(31,13),(39.5,25.5),(37,23.5),(35,27),(33,22)], '#b8c6ec')
        p.poly([(12,20),(6,29),(9.5,28),(12,32),(14,28),(18,28.5)], '#ffffff'); p.poly([(12,20),(18,28.5),(14,28)], '#b8c6ec')
        p.oval(10,58,30,17,'#d0dcf6'); p.oval(40,60,26,18,'#f6faff'); p.oval(8,64,26,15,'#ffffff')
        for x,y,s in ((11,51,1),(38,54,1.15),(25,47,.7)):
            p.line([(x,y),(x,y+4*s)], '#3c2414', 2*s)
            for k in range(3):
                yy=y-k*5*s; w=(7-k*1.7)*s
                p.poly([(x-w,yy),(x,yy-8*s),(x+w,yy)], '#12402e'); p.poly([(x-w*.8,yy-1),(x,yy-8*s),(x+w*.05,yy-2)], '#3f8460')
                p.poly([(x-w*.5,yy-3.6*s),(x,yy-8.2*s),(x+w*.5,yy-3.6*s),(x,yy-5*s)], '#ffffff')
        for _ in range(24): p.oval(r.uniform(2,46),r.uniform(12,50),.65,.65,'#ffffff')
    # keret a kép körül
    p.to(f, 0); base = paper()
    for a in (slice(0,2), slice(H-3,H)): f.px[a] = base[a]
    for a in (slice(0,2), slice(W-3,W)): f.px[:, a] = base[:, a]
    f.px[2, 2:W-3] = f.px[2, 2:W-3]*.55; f.px[2:H-3, 2] = f.px[2:H-3, 2]*.55
    return f

FACES = [dots(v) for v in range(1,10)] + [bams(v) for v in range(1,10)] + [chars(v) for v in range(1,10)] \
      + [wind(i) for i in range(4)] + [dragon(i) for i in range(3)] + [season(i) for i in range(4)] + [flower(i) for i in range(4)]
rows = -(-len(FACES)//COLS); tw, th = W+D, H+D
sheet = Image.new('RGBA', (COLS*tw, rows*th))
for n, f in enumerate(FACES): sheet.paste(Image.fromarray(assemble(f.px), 'RGBA'), (n%COLS*tw, n//COLS*th))
if len(sys.argv) > 1: sheet.save(sys.argv[1]); sys.exit()
buf = io.BytesIO(); sheet.quantize(255, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE).save(buf, 'PNG', optimize=True)
page = pathlib.Path(__file__).resolve().parent.parent / 'mahjong.html'
src = page.read_text('utf-8')
new, n = re.subn(r"(const TILE_SHEET=')[^']*'", lambda m: m[1] + 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode() + "'", src)
assert n == 1, 'TILE_SHEET nem található'
page.write_text(new, 'utf-8'); print(len(FACES), 'kő,', len(buf.getvalue()), 'bájt')
