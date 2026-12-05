"""Decode a selected observed bounce frame only; caller owns access control."""
import math
import threading
from fastapi import HTTPException
from fastapi.responses import Response

_decode_lock = threading.Lock()

def selected_bounce_frame(payload, video, event_id):
    events = [e for e in payload['events'] if e['event_id'] == event_id]
    if len(events) != 1:
        raise HTTPException(404, 'Delivery unavailable')
    a = events[0].get('advanced') or {}
    frame = a.get('top_provisional_bounce_frame')
    candidates = a.get('provisional_bounces') or []
    points = [p for p in (a.get('trajectory') or []) if p.get('frame') == frame]
    if type(frame) is not int or frame < 0 or len(candidates) != 1 or candidates[0].get('candidate_frame') != frame or len(points) != 1:
        raise HTTPException(404, 'Unique observed candidate unavailable')
    c, p = candidates[0], points[0]
    w, h = payload['source']['width'], payload['source']['height']
    if not all(math.isfinite(float(v)) for v in (c['x'],c['y'],p['x'],p['y'],w,h)) or not (0 <= c['x'] < w and 0 <= c['y'] < h and math.hypot(c['x']-p['x'],c['y']-p['y']) <= 2):
        raise HTTPException(409, 'Candidate not supported by observation')
    if not _decode_lock.acquire(blocking=False):
        raise HTTPException(429, 'Frame decoder busy; retry shortly')
    cap = None
    try:
        import cv2
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened() or not cap.set(cv2.CAP_PROP_POS_FRAMES,frame):
            raise HTTPException(404, 'Source frame unavailable')
        ok, image = cap.read()
        if not ok or abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - frame - 1) > .5 or image.shape[:2] != (h,w):
            raise HTTPException(409, 'Decoded frame does not match analysis')
        ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY,95])
        if not ok:
            raise HTTPException(500, 'Frame encoding failed')
        return Response(encoded.tobytes(), media_type='image/jpeg', headers={'Cache-Control':'private, no-store'})
    finally:
        if cap is not None: cap.release()
        _decode_lock.release()
