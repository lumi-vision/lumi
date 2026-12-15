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


def correct_stripes(frame, alpha, person, amount, stronger, *, sparse=False):
    """Compress contrast in repeated textures, keeping the same frame's detail."""
    tile, mask, density = region(frame, alpha)
    if not mask.any() or not any(d.max() >= .065 for d in density):
        return None
    size = mask.shape[::-1]
    shape = frame.shape[1::-1]
    seed = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)
    if person is not None:
        mask *= 1 - cv2.resize(person, size).astype(np.float32) / 255.
    # A busy shot can connect the whole frame to a very small seed.
    # Start locally and allow more of the surrounding ridges on later attempts.
    if sparse:
        nearby = cv2.dilate(seed, np.ones((25, 25), np.uint8))
        nearby = cv2.GaussianBlur(nearby, (19, 19), 4)
        density_mask = np.clip((np.maximum(*density) - .045) / .075, 0, 1)
        alternate = np.maximum(nearby, density_mask)
        mask *= alternate + (1. - alternate) * min(1., stronger)

    # Repeated lines and dots can have exactly the same dimensions as letters.
    # Protect isolated strokes outside dense patterns, not whole gratings.
    text = lettering(tile)
    repeated = cv2.blur(seed, (21, 21))
    text *= np.clip((.65 - repeated) / .4, 0, 1)
    if sparse:
        text *= np.clip(1 - np.maximum(*density) / .17, 0, 1)

    # Exclude protected pixels from the local reference instead of filling
    # lettering with black. No adjacent video frame contributes any pixels.
    weight = mask * (1. - text)
    if not weight.any():
        return None
    small = ((size[0]+3)//4, (size[1]+3)//4)
    def local_mean(values):
        return cv2.GaussianBlur(cv2.resize(values, small, interpolation=cv2.INTER_AREA),
                                (17,17), 2.8)
    norm = local_mean(weight)
    pivot = local_mean(tile * weight[..., None]) / np.maximum(norm, 1e-5)[..., None]
    pivot[norm < .01] = cv2.resize(tile, small, interpolation=cv2.INTER_AREA)[norm < .01]
    base = cv2.resize(np.rint(pivot).astype(np.uint8), shape)
    # Each failed recheck has a different contrast target.
    ratio = np.interp(stronger, [0, 1, 2, 3], [.32 if sparse else .06, .11 if sparse else .027, .017, .006])
    mix = cv2.resize(weight, shape) * float(amount * (1-ratio))
    return cv2.blendLinear(frame, base, 1.-mix, mix)


def fabric_contrast(frame, corrected, alpha, amount):
    """Handle repeated black/white strokes crossing a protected silhouette.

    This last retry is confined to residual windows and high-contrast,
    near-neutral ridges. No neighbouring frame supplies pixel values.
    """
    if amount <= 0:
        return corrected
    tile, mask, density = region(frame, alpha)
    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    high = cv2.dilate(gray, np.ones((9, 9), np.uint8))
    low = cv2.erode(gray, np.ones((9, 9), np.uint8))
    span = cv2.blur((high-low).astype(np.float32), (13,13))
    repeated = np.clip((np.maximum(*density) - .038) / .068, 0., 1.)
    repeated *= np.clip((span - 60.) / 60., 0., 1.)
    if not repeated.any():
        return corrected
    # Widen over the interior of alternating bars but avoid isolated edges.
    support = cv2.GaussianBlur(cv2.dilate(repeated, np.ones((9,9),np.uint8)), (9,9), 2)
    chroma = (tile.max(2) - tile.min(2)).astype(np.float32)
    neutral = np.clip((46. - chroma) / 23., 0., 1.)
    # Require a nearby light ridge. Dark hair and plain dark fabrics do not
    # need a contrast lift just because they touch a pattern.
    light = cv2.blur((gray > 150).astype(np.float32), (23, 23))
    support *= neutral * mask * np.clip((light - .025) / .095, 0., 1.)
    pivot = cv2.blur(gray, (45, 45))
    size = frame.shape[1::-1]
    target = cv2.cvtColor(cv2.resize(pivot, size), cv2.COLOR_GRAY2BGR)
    # Limit the lift to 16 code values before blending. Saturate instead
    # of overflowing when a channel is already close to white.
    target = cv2.min(target, cv2.add(corrected, (16, 16, 16, 0)))
    mix = cv2.resize(support, size) * float(.82 * amount)
    return cv2.blendLinear(corrected, target, 1.-mix, mix)
