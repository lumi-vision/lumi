"""Local contrast control for recurring stripes in a failed encoded attempt."""
import cv2
import numpy as np


def region(frame, alpha):
    h, w = frame.shape[:2]
    size = (min(640,w), max(1,round(h*min(640,w)/w)))
    tile = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    y = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    # Find repeated edges in both polarities. A single step edge is insufficient.
    density = []
    for dx, dy in ((1,0),(0,1)):
        slope = cv2.Sobel(y, cv2.CV_16S, dx, dy, ksize=3)
        rising = cv2.blur((slope>27).astype(np.float32),(25,25))
        falling = cv2.blur((slope<-27).astype(np.float32),(25,25))
        density.append(np.minimum(rising, falling))
    extra = np.maximum(*density)
    seed = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)
    support = np.clip((extra-.023)/.04,0,1)
    # Expand only components containing the model's prediction.
    _, labels = cv2.connectedComponents((support>.1).astype(np.uint8))
    keep = np.bincount(labels.ravel(),weights=(seed>.2).ravel(),minlength=int(labels.max())+1)>6
    keep[0] = False
    support *= keep[labels]
    mask = np.maximum(support, seed)
    mask = cv2.dilate(mask,np.ones((13,13),np.uint8))
    mask = cv2.GaussianBlur(mask,(13,13),2.0)
    return tile,mask,density



def lettering(frame):
    """Protect compact bright glyphs. Long connected bars remain eligible."""
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(gray)
    for threshold in (146, 205, 237):
        _, idx, stats, _ = cv2.connectedComponentsWithStats((gray > threshold).astype(np.uint8))
        width, height, area = stats[:,2:].T
        keep = ((height >= .015*h) & (height < .30*h) & (width < .24*w)
                & (width < 4*height) & (area > .00003*h*w))
        keep[0] = False
        mask[keep[idx]] = 255
    radius = max(1, round(w/800))
    grow = np.ones((2*radius+1,2*radius+1),np.uint8)
    return cv2.GaussianBlur(cv2.dilate(mask,grow),(5,5),.9).astype(np.float32)/255


def correct_stripes(frame, alpha, person, amount, stronger):
    """Reduce stripe contrast around the local tone, only on recheck failures."""
    tile, mask, density = region(frame, alpha)
    if not mask.any() or not any(d.max() >= .065 for d in density):
        return None
    shape = frame.shape[1::-1]
    if person is not None:
        mask *= 1 - cv2.resize(person, mask.shape[::-1]).astype(np.float32) / 255.
    text = lettering(frame)
    glyphs = cv2.resize(text, mask.shape[::-1], interpolation=cv2.INTER_AREA)
    bg = tile.copy()
    bg[glyphs > .2] = 0
    small = ((bg.shape[1]+3)//4, (bg.shape[0]+3)//4)
    base = cv2.resize(bg, small, interpolation=cv2.INTER_AREA)
    base = cv2.GaussianBlur(base, (17,17), 2.8)
    base = cv2.resize(base, shape)
    # Keep a faint line structure and the current frame's original lettering.
    ratio = .040 - .024 * stronger
    mix = cv2.resize(mask, shape) * float(amount * (1-ratio)) * (1-text)
    return cv2.blendLinear(frame, base, 1.-mix, mix)
