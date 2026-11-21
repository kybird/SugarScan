"""Independent raster construction checks for the restricted reference recipe.

No OCR prediction and no renderer imports. This proves declared construction,
not human readability, realistic photometry, or real-photo accuracy.
"""
import hashlib
import json
import cv2
import numpy as np

# Independent ABCDEFG semantic contract (1 means an active segment).
BITS = {"0":"1111110", "1":"0110000", "2":"1101101", "3":"1111001",
        "4":"0110011", "5":"1011011", "6":"1011111", "7":"1110000",
        "8":"1111111", "9":"1111011"}


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def regions(slot, thickness):
    x,y,w,h=slot; t=thickness; g=4; mid=h//2
    return dict(A=(x+t+g,y,x+w-t-g,y+t),
                B=(x+w-t,y+t+g,x+w,y+mid-t//2-g),
                C=(x+w-t,y+mid+t//2+g,x+w,y+h-t-g),
                D=(x+t+g,y+h-t,x+w-t-g,y+h),
                E=(x,y+mid+t//2+g,x+t,y+h-t-g),
                F=(x,y+t+g,x+t,y+mid-t//2-g),
                G=(x+t+g,y+mid-t//2,x+w-t-g,y+mid+t//2))


def expected_image(plan):
    """Rebuild the declared raster with NumPy slices, independent of drawing code."""
    if plan["recipe"] != "controlled_reference_v1":
        raise ValueError("unsupported reference recipe")
    if plan["polarity"] not in ("dark_on_light","light_on_dark"):
        raise ValueError("unsupported polarity")
    value=plan["value"]
    if (not isinstance(value,str) or not value.isascii() or not value.isdigit()
            or str(int(value))!=value or not 30<=int(value)<=599):
        raise ValueError("reference requires an ordinary supported glucose integer")
    if plan["thickness"] not in (14,20) or len(value) not in (2,3):
        raise ValueError("unsupported reference layer")
    if len(plan["slots"]) != len(plan["value"]):
        raise ValueError("slot count differs from source string")
    # Fixed scene and palette are recipe outputs, not legibility thresholds.
    a=np.full((896,516),230,np.uint8)
    a[44:852,36:480]=170
    a[152:503,64:452]=55
    bg,ink=(255,0) if plan["polarity"]=="dark_on_light" else (0,255)
    a[160:495,72:444]=bg
    occupied=np.zeros(a.shape,bool)
    for slot,ch in zip(plan["slots"],plan["value"]):
        x,y,w,h=slot
        if (w,h)!=(88,196) or not (72<=x<x+w<=444 and 160<=y<y+h<=495):
            raise ValueError("slot outside declared LCD")
        if occupied[y:y+h,x:x+w].any():
            raise ValueError("overlapping digit slots")
        occupied[y:y+h,x:x+w]=True
        rs=regions(slot,plan["thickness"])
        for letter,on in zip("ABCDEFG",BITS[ch]):
            if on=="1":
                x0,y0,x1,y1=rs[letter]; a[y0:y1,x0:x1]=ink
    # Buttons are deterministic rectangles, outside the digit/LCD region.
    for cx in (142,258,374): a[635:681,cx-30:cx+30]=205
    return a


def pixel_crop_box(box,width,height):
    return [max(0,int(box[0])),max(0,int(box[1])),min(width,int(box[2])),min(height,int(box[3]))]


def certify(plan,image,reader_pixels,actual_box,claimed=None):
    """Reject wrong construction, support loss, crop substitution and glyph collapse."""
    expected=expected_image(plan)
    if image.shape!=expected.shape or not np.array_equal(image,expected):
        raise ValueError("actual raster differs from independently reconstructed recipe")
    x0,y0,x1,y1=pixel_crop_box(actual_box,image.shape[1],image.shape[0])
    if x1<=x0 or y1<=y0:
        raise ValueError("empty actual detector crop")
    for x,y,w,h in plan["slots"]:
        if not (x0<=x and y0<=y and x+w<=x1 and y+h<=y1):
            raise ValueError("actual detector crop loses digit-field support")
    resized=cv2.resize(image[y0:y1,x0:x1],(144,96),interpolation=cv2.INTER_LINEAR)
    if reader_pixels.shape!=(96,144) or not np.array_equal(resized,reader_pixels):
        raise ValueError("reader pixels are not the bound actual detector crop")
    bg,ink=(255,0) if plan["polarity"]=="dark_on_light" else (0,255)
    witnesses=[]
    for j,(slot,ch) in enumerate(zip(plan["slots"],plan["value"])):
        rs=regions(slot,plan["thickness"])
        observed=""
        for letter in "ABCDEFG":
            xx0,yy0,xx1,yy1=rs[letter]
            # Warp the segment support through the actual crop/resize. Requiring
            # full pure-interior support avoids relying on a single anti-aliased pixel.
            mask=np.zeros_like(image)
            mask[yy0:yy1,xx0:xx1]=255
            support=cv2.resize(mask[y0:y1,x0:x1],(144,96),interpolation=cv2.INTER_LINEAR)==255
            core=cv2.erode(support.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
            if not core.any():
                raise ValueError("segment has no interior witness after actual resize")
            pixels=reader_pixels[core]
            if np.all(pixels==ink): observed+="1"
            elif np.all(pixels==bg): observed+="0"
            else: raise ValueError("segment core lost declared on/off separation")
        if observed!=BITS[ch]:
            raise ValueError("observed segment bits differ from declared digit")
        alternatives={digit:sum(a!=b for a,b in zip(observed,bits)) for digit,bits in BITS.items() if digit!=ch}
        if min(alternatives.values())<1:
            raise ValueError("alternative digit raster collapsed")
        alternative_rasters={}
        sx,sy,sw,sh=slot
        for digit,bits in BITS.items():
            if digit==ch:continue
            counterfactual=image.copy()
            counterfactual[sy:sy+sh,sx:sx+sw]=bg
            for letter,on in zip("ABCDEFG",bits):
                if on=="1":
                    xx0,yy0,xx1,yy1=rs[letter]
                    counterfactual[yy0:yy1,xx0:xx1]=ink
            alternative_pixels=cv2.resize(counterfactual[y0:y1,x0:x1],(144,96),interpolation=cv2.INTER_LINEAR)
            different=int(np.count_nonzero(alternative_pixels!=reader_pixels))
            if different==0:raise ValueError("alternative digit raster collapsed")
            alternative_rasters[digit]=dict(reader_pixel_sha256=digest(alternative_pixels),different_pixel_count=different)
        witnesses.append(dict(index=j,char=ch,observed_bits=observed,
                              minimum_alternative_bit_difference=min(alternatives.values()),
                              counterfactual_reader_rasters=alternative_rasters))
    tensor=reader_pixels.astype(np.float32)/255.0-0.5
    result=dict(method="procedural_clean_certificate_pending_cohort",recipe=plan["recipe"],
                image_pixel_sha256=digest(image),crop_pixel_sha256=digest(reader_pixels),
                tensor_sha256=digest(tensor),pixel_crop_box=[x0,y0,x1,y1],
                reader_shape=[1,1,96,144],source_value=plan["value"],digits=witnesses,
                claims="Declared raster and final-input support only; not human readability or photorealism")
    if claimed:
        for key in ("image_pixel_sha256","crop_pixel_sha256","tensor_sha256","pixel_crop_box","source_value"):
            if claimed.get(key)!=result[key]: raise ValueError("certificate binding mismatch: "+key)
    return result
