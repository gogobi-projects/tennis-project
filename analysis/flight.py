import json, math, os, time
import cv2, numpy as np



import refit

G = refit.G
BALL_R = refit.BALL_R
FPS = refit.FPS
W_IMG, H_IMG = refit.W_IMG, refit.H_IMG

with open("checks/flight-baseline.json") as fp: OLD_REFIT = json.load(fp)
with open("checks/stroke-types.json") as fp: STROKE_TYPES = json.load(fp)

VOLLEY_INDICES = {23, 25, 33}
HIT_ANCHORS = []
for i, st in enumerate(STROKE_TYPES):
    t, side, sk = st["t"], st["side"], st["kind"]
    if i == len(STROKE_TYPES) - 1:
        kind = "post"
    elif i in VOLLEY_INDICES:
        kind = "volley"
    elif sk in ("drop", "lob", "slice"):
        kind = sk
    elif i == 26:
        kind = "drop"
    else:
        kind = "ground"
    HIT_ANCHORS.append((t, side, kind))


def refine_lateral(path, obs, cams):
    """Fit one lateral offset per flight, with zero offset at either strike."""
    if len(obs) < 12 or len(path) < 3:
        return path
    times = np.array([p[0] for p in path])
    u = (times-times[0])/(times[-1]-times[0])
    shape = 4*u*(1-u)
    residual, slope = [], []
    for f,t,q in obs:
        xyz = refit.sample_model_js(path,t)[0]
        px = refit.project_px(cams[f],xyz)
        residual.append(q-px)
        shifted = refit.project_px(cams[f],xyz+[.01,0,0])
        slope.append((shifted-px)*100*np.interp(t,times,shape))
    residual, slope = np.array(residual), np.array(slope)
    def fit(rows):
        r, j = residual[rows], slope[rows]
        weights = 1/np.maximum(1,np.linalg.norm(r,axis=1,keepdims=True)/2)
        return np.clip((weights*r*j).sum()/max(1,(weights*j*j).sum()),-.08,.08)
    # Each interleaved half must predict the other half better.
    for train,test in [(slice(None,None,2),slice(1,None,2)),(slice(1,None,2),slice(None,None,2))]:
        if np.linalg.norm(residual[test]-slope[test]*fit(train)) >= np.linalg.norm(residual[test]):
            return path
    xs = np.array([p[1] for p in path])+shape*fit(slice(None))
    if np.abs(np.diff(xs)).sum()-abs(xs[-1]-xs[0]) > .02:
        return path
    return [[p[0],float(x),*p[2:]] for p,x in zip(path,xs)]


def choose_paths(old, dense, observations, cams):
    """Keep measured contact positions shared between adjoining flights."""
    boundaries = [old[0][0], *[a[0] for a in HIT_ANCHORS], old[-1][0]]
    result = [old[0]]
    accepted = 0
    for start, end in zip(boundaries, boundaries[1:]):
        first = len(result)-1
        base = [p for p in old if start <= p[0] <= end]
        trial = [p[:] for p in dense if start <= p[0] <= end]
        assert base[0][0] == trial[0][0] == start and base[-1][0] == trial[-1][0] == end
        # Correct each end independently, decaying to zero at the bounce.
        pivot = min(trial, key=lambda p:p[3])[0]
        if pivot in (start,end):
            pivot = (start+end)/2
        corrections = [[base[i][k]-trial[i][k] for k in range(1,4)] for i in (0,-1)]
        for point in trial:
            t = point[0]
            u = (pivot-t)/(pivot-start) if t < pivot else (t-pivot)/(end-pivot)
            for k,delta in enumerate(corrections[int(t>=pivot)],1):
                point[k] += u*u*delta
        trial[0],trial[-1] = base[0],base[-1]
        obs = [(f,t,q) for f,t,q in observations if start<t<end]
        def errors(path):
            return [math.dist(refit.project_px(cams[f],refit.sample_model_js(path,t)[0]),q) for f,t,q in obs]
        a,b = errors(base),errors(trial)
        xs = [p[1] for p in trial]
        straight = sum(abs(x-y) for x,y in zip(xs,xs[1:]))-abs(xs[-1]-xs[0]) < .02
        # Require support across the flight. A single bright false detection
        # must not be able to justify replacing an entire trajectory.
        gain = np.square(a) - np.square(b)
        if (len(a) >= 6 and straight and min(p[3] for p in trial) >= BALL_R - .0001
                and gain.sum() > gain.max() and np.percentile(b,95) <= np.percentile(a,95)
                and max(b) < max(a)+1):
            result.extend(trial[1:])
            accepted += 1
        else:
            # Blend adjacent ballistic velocities only at artificial midair knots.
            # Keep the genuine impulses at impacts and bounces.
            for i,p in enumerate(base[1:-1],1):
                t = p[0]
                if p[3] < .04:
                    result.append(p)
                    continue
                a,c = base[i-1],base[i+1]
                radius = min(.035,(t-a[0])*.4,(c[0]-t)*.4)
                for tau in np.linspace(t-radius,t+radius,21):
                    u = (tau-t+radius)/(2*radius)
                    q = [float(tau)]
                    for k in range(1,4):
                        g = G if k==3 else 0
                        left = (p[k]-a[k])/(t-a[0])-g*(t-a[0])/2
                        right = (c[k]-p[k])/(c[0]-t)+g*(c[0]-t)/2
                        q.append(p[k]+left*(tau-t)+(right-left)*radius*u*u-g*(tau-t)**2/2)
                    result.append(q)
            result.append(base[-1])
        result[first:] = refine_lateral(result[first:], obs, cams)
    print("Improved flights:",accepted,"of",len(boundaries)-1)
    return result


def main():
    t_wall = time.time()
    VIDEO_PATH = os.environ["TENNIS_CLIP"]
    CORNERS_PATH = os.environ["COURT_CORNERS_JSON"]
    with open(CORNERS_PATH) as fp: corners_data = json.load(fp)
    with open(refit.find_player_data_path()) as fp: player_data = json.load(fp)

    near_arr = np.array(player_data["near"], dtype=np.float64)
    far_arr = np.array(player_data["far"], dtype=np.float64)
    near_map = {int(round(p[0] * FPS)): (p[1], p[2]) for p in player_data["near"]}
    far_map = {int(round(p[0] * FPS)): (p[1], p[2]) for p in player_data["far"]}

    def get_player(side, t):
        arr = near_arr if side == "near" else far_arr
        return np.array([float(np.interp(t, arr[:, 0], arr[:, 1])), float(np.interp(t, arr[:, 0], arr[:, 2]))])

    cc_frames = sorted(int(k) for k in corners_data)
    f_min = max(cc_frames[0], int(round(max(refit.T_PRE_START, near_arr[0, 0], far_arr[0, 0]) * FPS)))
    f_max = min(cc_frames[-1], int(round(min(58.52, near_arr[-1, 0], far_arr[-1, 0]) * FPS)))
    t_start = max(refit.T_PRE_START, f_min / FPS)
    t_end = min(refit.T_POST_END, (f_max - 2) / FPS)

    cap = cv2.VideoCapture(VIDEO_PATH)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_min)
    frames = {}
    for f in range(f_min, f_max + 1):
        ok, fr = cap.read()
        if not ok: break
        frames[f] = fr
    cap.release()

    cams = {f: refit.solve_camera_from_corners(corners_data[str(f)]["corners"]) for f in frames}
    cands = refit.detect_ball_candidates(frames, corners_data, near_map, far_map, f_min, f_max - 2)

    old_ball = OLD_REFIT["ball"]
    old_obs = []
    for f in range(f_min, f_max - 1):
        t = f / FPS
        if any(abs(t - th) < 0.04 for th, _, _ in HIT_ANCHORS):
            continue
        pts = cands.get(f, np.zeros((0, 2)))
        if len(pts) == 0: continue
        pos, _ = refit.sample_model_js(old_ball, t)
        uv = refit.project_px(cams[f], pos)
        if 0 <= uv[0] <= W_IMG and 0 <= uv[1] <= H_IMG:
            ds = np.hypot(pts[:, 0] - uv[0], pts[:, 1] - uv[1])
            j = int(np.argmin(ds))
            if ds[j] < 6.5:
                old_obs.append((f, t, pts[j]))

    with open("refit.json") as fp:
        out = json.load(fp)
    out["ball"] = choose_paths(old_ball, out["ball"], old_obs, cams)
    ball_wp = out["ball"]

    old_e, new_e = [], []
    for f, t, q in old_obs:
        po, _ = refit.sample_model_js(old_ball, t)
        pn, _ = refit.sample_model_js(ball_wp, t)
        uvo = refit.project_px(cams[f], po)
        uvn = refit.project_px(cams[f], pn)
        old_e.append(float(math.hypot(uvo[0] - q[0], uvo[1] - q[1])))
        new_e.append(float(math.hypot(uvn[0] - q[0], uvn[1] - q[1])))

    print(f"  SAME {len(old_obs)} BASELINE OBS:")
    print(f"    OLD: RMS={math.sqrt(sum(e*e for e in old_e)/len(old_e)):.3f}px med={np.median(old_e):.3f}px p95={np.percentile(old_e,95):.3f}px max={max(old_e):.3f}px")
    print(f"    NEW: RMS={math.sqrt(sum(e*e for e in new_e)/len(new_e)):.3f}px med={np.median(new_e):.3f}px p95={np.percentile(new_e,95):.3f}px max={max(new_e):.3f}px")

    hits = sorted([(t, 'n') for t in OLD_REFIT['hits']['near']] + [(t, 'f') for t in OLD_REFIT['hits']['far']])
    segs = [(5.0, hits[0][0], 'PRE')] + [(hits[i][0], hits[i+1][0], f'S{i:02d}') for i in range(len(hits)-1)] + [(hits[-1][0], 58.44, 'POST')]
    for t0, t1, lbl in segs:
        eo = [e for (f, t, _), e in zip(old_obs, old_e) if t0 + 0.01 < t < t1 - 0.01]
        en = [e for (f, t, _), e in zip(old_obs, new_e) if t0 + 0.01 < t < t1 - 0.01]
        if eo:
            ro, rn = math.sqrt(sum(x*x for x in eo)/len(eo)), math.sqrt(sum(x*x for x in en)/len(en))
            if rn > ro + 0.35 or rn < ro - 0.35 or lbl in ('PRE', 'S26', 'S28', 'S32'):
                print(f"    {lbl:4s} n={len(eo):2d} old={ro:5.2f}px new={rn:5.2f}px")

    new_all = []
    for f in range(f_min, f_max - 1):
        t = f / FPS
        if any(abs(t - th) < 0.04 for th, _, _ in HIT_ANCHORS): continue
        pts = cands.get(f, np.zeros((0, 2)))
        if len(pts) == 0: continue
        pn, _ = refit.sample_model_js(ball_wp, t)
        uvn = refit.project_px(cams[f], pn)
        if 0 <= uvn[0] <= W_IMG and 0 <= uvn[1] <= H_IMG:
            d = float(np.min(np.hypot(pts[:, 0] - uvn[0], pts[:, 1] - uvn[1])))
            if d < 6.5: new_all.append(d)
    print(f"  NEW ALL <6.5px ({len(new_all)} obs): RMS={math.sqrt(sum(e*e for e in new_all)/len(new_all)):.3f}px med={np.median(new_all):.3f}px p95={np.percentile(new_all,95):.3f}px max={max(new_all):.3f}px")

    new_j = []
    for k in range(1, len(ball_wp) - 1):
        tw = ball_wp[k][0]
        if any(abs(tw - th) < 0.01 for th in out["hits"]["near"] + out["hits"]["far"]) or ball_wp[k][3] <= 0.04:
            continue
        _, sb = refit.sample_model_js(ball_wp, tw - 1e-4)
        _, sa = refit.sample_model_js(ball_wp, tw + 1e-4)
        new_j.append(abs(sa - sb))
    print(f"  Mid-air jumps: max={max(new_j):.2f} km/h, waypoints={len(ball_wp)}, max_hit_dt={max(abs(t1-t0) for t1,t0 in zip(sorted(out['hits']['near']+out['hits']['far']), [h[0] for h in HIT_ANCHORS])):.3f}s")

    if np.mean(np.square(new_e)) >= np.mean(np.square(old_e)):
        raise ValueError("Dense reconstruction did not improve the baseline")
    assert out["hits"] == OLD_REFIT["hits"]
    with open(os.environ.get("FLIGHT_OUTPUT","flight.json"), "w") as fp:
        json.dump(out, fp)


if __name__ == "__main__":
    main()
