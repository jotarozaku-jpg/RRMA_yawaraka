"""Tiny software renderer for the examples (needs Pillow). Not part of the engine."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

LOW,HIGH = np.array([236,232,224.]),np.array([18,122,134.])


def font(size):
    for name in ('segoeui.ttf','DejaVuSans.ttf','Arial.ttf'):
        try:
            return ImageFont.truetype(name,size)
        except OSError:
            pass
    return ImageFont.load_default()


def view(x,tri,value=None,top=1.,az=35,el=14,width=420,height=420,span=.26,centre=(0,0,.03),balls=(),title='',over=0):
    """Shaded picture of a surface; value (per vertex) tints it from light to teal at `top`. balls: (centre, radius).
    The last `over` triangles lie on top of the others (cloth)."""
    a,e = np.radians([az,el])
    R = np.array([[np.cos(a),0,-np.sin(a)],
                  [-np.sin(a)*np.sin(e),np.cos(e),-np.cos(a)*np.sin(e)],
                  [np.sin(a)*np.cos(e),np.sin(e),np.cos(a)*np.cos(e)]])
    s = 2*width/span
    flat = lambda p: (np.asarray(p,float)-centre)@R.T
    y = flat(x)
    px = np.c_[y[:,0]*s+width,height-y[:,1]*s]
    t = y[tri]
    n = np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
    n /= np.linalg.norm(n,axis=1,keepdims=True)+1e-12
    light = np.array([-.4,.65,.65])/np.linalg.norm([-.4,.65,.65])
    shade = .35+.65*np.clip(n@light,0,1)
    f = np.zeros(len(tri)) if value is None else np.clip(np.asarray(value)[tri].mean(1)/top,0,1)
    color = (LOW+(HIGH-LOW)*f[:,None])*shade[:,None]
    im = Image.new('RGB',(2*width,2*height),(30,37,45))
    d = ImageDraw.Draw(im)
    depth = t[:,:,2].mean(1)
    depth[len(tri)-over:] += .012
    jobs = [(z,0,i) for i,z in enumerate(depth) if n[i,2]>0]+[(flat(c)[2],1,k) for k,(c,_) in enumerate(balls)]
    for _,kind,i in sorted(jobs):
        if kind==0:
            c = tuple(int(v) for v in color[i])
            d.polygon([tuple(p) for p in px[tri[i]]],fill=c,outline=c)
        else:
            c,r = flat(balls[i][0]),balls[i][1]*s
            o = np.array([c[0]*s+width,height-c[1]*s])
            for k in np.linspace(1,0,24):
                q = o+np.array([-.35,-.45])*r*(1-k)
                w = r*k
                d.ellipse([*(q-w),*(q+w)],fill=tuple(int(v) for v in np.array([196,120,52])*(.62+.5*(1-k))))
    im = im.resize((width,height),Image.LANCZOS)
    if title:
        ImageDraw.Draw(im).multiline_text((14,10),title,fill=(235,240,242),font=font(17),spacing=3)
    return im


def strip(images,path):
    out = Image.new('RGB',(sum(i.width for i in images),images[0].height))
    x = 0
    for i in images:
        out.paste(i,(x,0))
        x += i.width
    path.parent.mkdir(exist_ok=True)
    out.save(path,optimize=True)
    print('saved',path)
