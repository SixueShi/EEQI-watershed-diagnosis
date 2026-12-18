"""Write baseline uncompressed RGB TIFF (600 dpi) without a TIFF encoder.

Pillow is used only to decode the already-generated PNG. TIFF bytes are written
with Python's standard library, little endian, one strip per <=32 rows.
Verify every tag and strip against the source RGB bytes; no libtiff is used
for conversion or verification. Non-opaque PNGs are rejected.
"""
from pathlib import Path
import argparse, hashlib, json, math, struct
from PIL import Image

def require(v,msg):
    if not v: raise ValueError(msg)

def read_png(p):
    with Image.open(p) as im:
        require(im.format=="PNG","Input must be PNG")
        im.load()
        dpi=im.info.get("dpi",())
        require(len(dpi)==2 and all(abs(x-600)<0.1 for x in dpi),"PNG is not 600 dpi")
        rgba=im.convert("RGBA")
        require(rgba.getchannel("A").getextrema()==(255,255),"PNG alpha is not opaque")
        rgb=rgba.convert("RGB")
        return rgb.size,rgb.tobytes()

def write_tiff(p,w,h,b):
    require(len(b)==w*h*3,"Incorrect RGB data size")
    rows=32; counts=[min(rows,h-y)*w*3 for y in range(0,h,rows)]
    # TIFF 6.0 baseline: 13 tags, plus explicit orientation and planar config.
    n=len(counts)
    tags=[(256,4,1,w),(257,4,1,h),(258,3,3,None),(259,3,1,1),
          (262,3,1,2),(273,4,n,None),(274,3,1,1),(277,3,1,3),
          (278,4,1,rows),(279,4,n,None),(282,5,1,None),(283,5,1,None),
          (284,3,1,1),(296,3,1,2)]
    offset=8+2+12*len(tags)+4
    bitspos=offset; offset+=6
    if offset%4:offset+=4-offset%4
    xres=offset;offset+=8
    yres=offset;offset+=8
    sp=offset;offset+=4*n if n>1 else 0
    cp=offset;offset+=4*n if n>1 else 0
    start=offset; offsets=[]
    for c in counts:offsets.append(offset);offset+=c
    require(offset<2**32,"Classic TIFF exceeds 4 GiB")
    vmap={258:bitspos,273:sp if n>1 else offsets[0],279:cp if n>1 else counts[0],282:xres,283:yres}
    with p.open("xb") as f:
        f.write(b"II"+struct.pack("<HIH",42,8,len(tags)))
        for id,typ,count,value in tags:
            val=vmap.get(id,value)
            f.write(struct.pack("<HHII",id,typ,count,val))
        f.write(struct.pack("<I",0))
        f.write(struct.pack("<HHH",8,8,8))
        f.write(b"\0"*(xres-f.tell()))
        f.write(struct.pack("<IIII",600,1,600,1))
        if n>1:
            f.write(struct.pack("<"+"I"*n,*offsets));f.write(struct.pack("<"+"I"*n,*counts))
        require(f.tell()==start,"Internal TIFF offset error")
        f.write(b)
    return offsets,counts

def verify_tiff(p,w,h,b):
    with p.open("rb") as f:
        require(f.read(8)==b"II*\x00\x08\x00\x00\x00","Incorrect TIFF header")
        n=struct.unpack("<H",f.read(2))[0]
        tags={}
        for _ in range(n):
            k,t,c,v=struct.unpack("<HHII",f.read(12));tags[k]=(t,c,v)
        require(f.read(4)==b"\x00"*4,"Unexpected extra IFD")
        require(len(tags)==14,"Incorrect tag count")
        def vals(k):
            t,c,v=tags[k]
            fmt={3:"H",4:"I",5:"II"}[t];length=struct.calcsize("<"+fmt)*c
            if length<=4:raw=struct.pack("<I",v)[:length]
            else:f.seek(v);raw=f.read(length)
            return struct.unpack("<"+fmt*c,raw)
        for k,v in {256:(w,),257:(h,),258:(8,8,8),259:(1,),262:(2,),274:(1,),277:(3,),278:(32,),282:(600,1),283:(600,1),284:(1,),296:(2,)}.items():
            require(vals(k)==v,f"TIFF tag {k} mismatch")
        offsets,counts=vals(273),vals(279)
        require(len(offsets)==len(counts)==math.ceil(h/32),"Incorrect strip count")
        require(sum(counts)==len(b),"Invalid TIFF byte counts")
        pos=0
        for o,c in zip(offsets,counts):
            f.seek(o);require(f.read(c)==b[pos:pos+c],"TIFF strip pixel mismatch");pos+=c
        require(pos==len(b) and offsets[-1]+counts[-1]==p.stat().st_size,"TIFF length mismatch")
    return {"width":w,"height":h,"dpi":[600,600],"compression":"none","pixel_mode":"RGB","source_alpha":"opaque","pixel_equality":"PASS","source_rgb_sha256":hashlib.sha256(b).hexdigest()}

def run(src,dst):
    (w,h),b=read_png(src)
    write_tiff(dst,w,h,b)
    result=verify_tiff(dst,w,h,b)
    result["sha256"]=hashlib.sha256(dst.read_bytes()).hexdigest()
    print(json.dumps(result),flush=True)
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("png",type=Path);p.add_argument("tif",type=Path)
    a=p.parse_args();run(a.png,a.tif)
