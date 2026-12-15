"""Frame analysis and correction from LUMI spectral ROI 1.2."""
from collections import deque
import math

import cv2
import numpy as np

VERSION = 'spectral-roi-1.2-recurrence'
ANALYSIS_WIDTH = 256
cv2.setNumThreads(2)


def luminance(rgb):
    v = rgb.astype(np.float32) / 255
    linear = np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)
    return linear @ np.array([.2126, .7152, .0722], np.float32)


def clean_mask(mask):
    candidate = (mask > .08).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, 8)
    good = np.zeros(count, np.uint8)
    if count > 1:
        good[1:] = stats[1:, cv2.CC_STAT_AREA] >= max(6, mask.size // 1500)
    retained = mask * good[labels]
    # Keep feathering local, never spread a mask across the entire frame.
    return cv2.GaussianBlur(retained, (5, 5), .9).astype(np.float32)


def spatial_score(gray):
    """Local 16x16 spectrum: high/low energy, periodic concentration, contrast."""
    h, w = gray.shape
    tile = 16
    ph, pw = math.ceil(h/tile)*tile, math.ceil(w/tile)*tile
    padded = cv2.copyMakeBorder(gray, 0, ph-h, 0, pw-w, cv2.BORDER_REFLECT_101)
    blocks = padded.reshape(ph//tile, tile, pw//tile, tile).transpose(0, 2, 1, 3)
    centered = blocks - blocks.mean(axis=(-2, -1), keepdims=True)
    power = abs(np.fft.fft2(centered, axes=(-2, -1))) ** 2
    fy = np.fft.fftfreq(tile)[:, None]; fx = np.fft.fftfreq(tile)[None, :]
    radius = np.sqrt(fx*fx + fy*fy)
    high = radius >= .125
    total = power.sum(axis=(-2, -1)) + 1e-8
    high_power = power[..., high]
    ratio = high_power.sum(axis=-1) / total
    # A periodic pattern concentrates its spectrum; a single edge/noise does not.
    top = np.partition(high_power, -8, axis=-1)[..., -8:].sum(axis=-1)
    concentration = top / total
    contrast = blocks.std(axis=(-2, -1))
    score = .85 * np.clip((ratio-.35)/.40, 0, 1)
    score *= np.clip((concentration-.25)/.40, 0, 1) * np.clip((contrast-.04)/.18, 0, 1)
    coarse = np.repeat(np.repeat(score, tile, axis=0), tile, axis=1)[:h, :w]
    return clean_mask(coarse.astype(np.float32))


class CausalAnalyzer:
    """No future samples, inverse-time reconstruction, or old-mask blending."""
    def __init__(self, fps):
        self.fps = fps
        self.history = deque(maxlen=max(8, round(fps)))
        self.previous = None
        self.score = None
        self.baseline = None
        self.stable = None
        self.ticks = 0
        self.recent = deque(maxlen=max(8, round(fps*.4)))

    def step(self, rgb):
        gray = luminance(rgb)
        spatial = spatial_score(gray)
        cut = False
        moving = np.zeros_like(gray, dtype=bool)
        recurrence = np.zeros_like(gray, dtype=bool)
        recurring_scene = False
        # Compare complete pairs, not just one returning bright frame. This
        # distinguishes repeated flashes from an object leaving once.
        if len(self.recent) >= 4:
            recent = list(self.recent)
            for lag in range(2, min(len(recent), max(3, round(self.fps/3)))+1):
                if len(recent) < lag+1:
                    continue
                match = (abs(gray-recent[-lag]) < .055)
                match &= (abs(recent[-1]-recent[-lag-1]) < .055)
                changing = abs(gray-recent[-1]) > .04
                recurrence |= match & changing
                recurring_scene |= bool(np.mean(match) > .80 and np.mean(changing) > .10)
        if self.previous is not None:
            previous = self.previous
            difference = abs(gray-previous)
            a = (gray-gray.mean()) / max(float(gray.std()), .03)
            b = (previous-previous.mean()) / max(float(previous.std()), .03)
            # Structural discontinuity, rather than brightness alone, resets history.
            cut = bool(np.mean(difference) > .10 and np.mean(abs(a-b)) > .70
                       and np.mean(difference > .05) > .55)
            cut = cut and not recurring_scene
            self.stable = np.where(difference < .008, np.minimum(self.stable+1, 255), 0)
            if not cut and gray.std() > .02 and previous.std() > .02:
                # Normalize illumination before estimating independent object motion.
                p = np.uint8(np.clip(b*35+128,0,255));c = np.uint8(np.clip(a*35+128,0,255))
                flow = cv2.calcOpticalFlowFarneback(p,c,None,.5,2,15,2,5,1.1,0)
                moving = np.linalg.norm(flow,axis=2) > .8
                moving = cv2.dilate(moving.astype(np.uint8),np.ones((3,3),np.uint8)) > 0
        else:
            self.stable = np.zeros_like(gray,dtype=np.uint16)
        if cut:
            self.history.clear();self.score=None;self.baseline=None;self.ticks=0
            self.stable.fill(0)
        elif recurring_scene and len(self.history) < len(self.recent):
            # Repeated flashes can initially look like cuts. Restore only the
            # short, already observed sequence after a matching pair is found.
            self.history = deque(self.recent, maxlen=max(8, round(self.fps)))
        self.history.append(gray)
        self.recent.append(gray)
        minimum=max(8,round(self.fps*.30))
        low_power=high_power=0.
        if len(self.history)>=minimum and self.fps>6 and (self.score is None or self.ticks%2==0):
            samples=np.stack(self.history)
            centered=samples-samples.mean(axis=0)
            spectrum=np.fft.rfft(centered,axis=0)
            frequencies=np.fft.rfftfreq(len(samples),1/self.fps)
            weights=np.full(len(frequencies),2.,np.float32);weights[0]=1
            if len(samples)%2==0:weights[-1]=1
            power=abs(spectrum)**2*weights[:,None,None]/len(samples)**2
            high=(frequencies>=3)&(frequencies<=min(15,self.fps/2))
            low=(frequencies>0)&(frequencies<3)
            high_variance=power[high].sum(axis=0)
            ratio=high_variance/(power[1:].sum(axis=0)+1e-8)
            rms=np.sqrt(high_variance)
            self.score=clean_mask(.92*np.clip((rms-.025)/.09,0,1)*np.clip((ratio-.40)/.40,0,1))
            # Require repeated opposing changes, not a single step/scene onset.
            direction=np.zeros_like(gray,dtype=np.int8)
            turns=np.zeros_like(gray,dtype=np.uint16)
            for change in np.diff(samples,axis=0):
                current=np.where(change>.015,1,np.where(change<-.015,-1,0)).astype(np.int8)
                turns+=(current!=0)&(direction!=0)&(current!=direction)
                direction=np.where(current!=0,current,direction)
            self.score*=turns>=3
            self.baseline=samples.mean(axis=0).astype(np.float32)
            low_power=float(power[low].sum());high_power=float(high_variance.sum())
        temporal=np.zeros_like(gray);delta=np.zeros_like(gray)
        if self.score is not None and not cut:
            # Only attenuate a currently present bright excursion. Never brighten a
            # departed object or synthesize pixels from a past/future scene.
            delta=np.maximum(gray-self.baseline,0)
            supported=(delta>.015)&((~moving)|recurrence)&(self.stable<max(3,round(self.fps*.15)))
            temporal=self.score*supported
            delta*=supported
            # Never stamp the per-pixel historical baseline onto the current
            # frame: it can contain a departed object's silhouette. Use one
            # attenuation per CURRENT bright connected region instead.
            threshold=max(.18, float(np.percentile(gray,95))*.55)
            current_bright=(gray>threshold).astype(np.uint8)
            count,labels,stats,_=cv2.connectedComponentsWithStats(current_bright,8)
            seeds=(temporal>.08)&(gray-self.previous>.02)
            region_t=np.zeros_like(gray);region_d=np.zeros_like(gray)
            for label in range(1,count):
                area=stats[label,cv2.CC_STAT_AREA]
                if area<max(6,gray.size//1500):continue
                region=labels==label;votes=seeds&region
                if votes.sum()<max(6,area*.12):continue
                strength=float(np.percentile(temporal[votes],75))
                attenuation=min(.65,float(np.median(delta[votes]/np.maximum(gray[votes],1e-5))))
                region_t[region]=strength
                region_d[region]=gray[region]*attenuation
            temporal=region_t;delta=region_d
        self.previous=gray;self.ticks+=1
        return temporal.astype(np.float32),spatial,delta,dict(
            temporal_low_energy=low_power,temporal_high_energy=high_power,scene_splits=int(cut))


def correct_frame(rgb, temporal, spatial, residual):
    h,w = rgb.shape[:2]
    tm = cv2.resize(temporal, (w,h), interpolation=cv2.INTER_LINEAR)
    sm = cv2.resize(spatial, (w,h), interpolation=cv2.INTER_LINEAR)
    delta = cv2.resize(np.maximum(residual,0), (w,h), interpolation=cv2.INTER_LINEAR)
    active = np.maximum(tm, sm) > .015
    if not active.any():
        return rgb.copy()
    f = rgb.astype(np.float32)/255
    linear = np.where(f <= .04045, f/12.92, ((f+.055)/1.055)**2.4)
    lum = linear @ np.array([.2126,.7152,.0722], np.float32)
    target = np.clip(lum - tm*delta, 0, lum)
    ratio = np.divide(target, lum, out=np.ones_like(lum), where=lum > 1e-5)
    adjusted = linear * ratio[...,None]
    black = lum <= 1e-5
    adjusted[black] = target[black,None]
    # Spatial ROI reduces only local high-frequency contrast.
    blurred = cv2.GaussianBlur(adjusted, (0,0), max(.7, w/temporal.shape[1]*.85))
    adjusted = np.clip(np.minimum(adjusted,adjusted*(1-sm[...,None]) + blurred*sm[...,None]), 0, 1)
    srgb = np.where(adjusted <= .0031308, adjusted*12.92, 1.055*adjusted**(1/2.4)-.055)
    result = np.rint(np.clip(srgb*255,0,255)).astype(np.uint8)
    result[~active] = rgb[~active]
    return result
