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


def _smooth_knots(base):
    """Blend adjacent ballistic velocities at artificial midair knots, keeping contacts and bounces fixed."""
    out = [base[0]]
    for i, p in enumerate(base[1:-1], 1):
        t = p[0]
        if p[3] < .04 or any(abs(t-hit[0]) < 1e-6 for hit in HIT_ANCHORS):
            out.append(p)
            continue
        a, c = base[i-1], base[i+1]
        radius = min(.05, (t-a[0])*.4, (c[0]-t)*.4)
        for tau in np.linspace(t-radius, t+radius, 21):
            u = (tau-t+radius)/(2*radius)
            q = [float(tau)]
            for k in range(1, 4):
                g = G if k == 3 else 0
                left = (p[k]-a[k])/(t-a[0]) - g*(t-a[0])/2
                right = (c[k]-p[k])/(c[0]-t) + g*(c[0]-t)/2
                q.append(p[k] + left*(tau-t) + (right-left)*radius*u*u - g*(tau-t)**2/2)
            out.append(q)
    out.append(base[-1])
    return out


def _subarc_grid(sub, dt_step=.005):
    """Sample a sub-arc densely while preserving existing knot timestamps."""
    ta, tb = sub[0][0], sub[-1][0]
    n = max(2, int(math.ceil((tb - ta) / dt_step)))
    pts_t = sorted(p[0] for p in sub)
    for t in np.linspace(ta, tb, n + 1)[1:-1]:
        if min(abs(t - pt) for pt in pts_t) >= .0025:
            pts_t.append(float(t))
    pts_t.sort()
    out = [sub[0][:]]
    for t in pts_t[1:-1]:
        pos, _ = refit.sample_model_js(sub, t)
        out.append([t, float(pos[0]), float(pos[2]), float(pos[1])])
    out.append(sub[-1][:])
    return out


def refine_subarc(sub, obs, cams, modes=('t', 'y', 'x', 'ty', 'tyx'), reg=8.0,
                  max_dt=.025, max_slope_dt=.14, max_dg=4.5, max_dx=.08, min_n=6, min_span=.50):
    """Fit bounded temporal, height, and lateral quadratic corrections with fixed sub-arc endpoints."""
    ta, tb = sub[0][0], sub[-1][0]
    dt = tb - ta
    if len(obs) < min_n or dt < .15:
        return sub
    us = [(t - ta) / dt for _, t, _ in obs]
    if sum(u < .5 for u in us) < 2 or sum(u >= .5 for u in us) < 2 or (max(us) - min(us)) < min_span:
        return sub

    dense = _subarc_grid(sub)
    times = np.array([p[0] for p in dense])
    u = (times - ta) / dt
    shape = 4.0 * u * (1.0 - u)
    dt_lim = min(max_dt, .25 * max_slope_dt * dt)
    dy_lim = min(.40, .125 * max_dg * dt * dt)
    bounds_map = {'t': (-dt_lim, dt_lim), 'y': (-dy_lim, dy_lim), 'x': (-max_dx, max_dx)}

    def try_mode(mode):
        bnds = [bounds_map[ch] for ch in mode]
        prior = np.diag([reg / (b[1] ** 2 + 1e-9) for b in bnds])

        def eval_res(th, sub_obs):
            d = {'t': 0.0, 'y': 0.0, 'x': 0.0}
            for k, ch in enumerate(mode):
                d[ch] = float(th[k])
            res = []
            for f, t, q in sub_obs:
                ui = (t - ta) / dt
                sv = 4.0 * ui * (1.0 - ui)
                t_eff = float(np.clip(t + d['t'] * sv, ta, tb))
                pos = refit.sample_model_js(dense, t_eff)[0]
                pos = np.array([pos[0] + d['x'] * sv, max(BALL_R, pos[1] + d['y'] * sv), pos[2]])
                res.append(q - refit.project_px(cams[f], pos))
            return np.array(res)

        def fit_rows(rows):
            sub_obs = [obs[k] for k in rows]
            th = np.zeros(len(bnds))
            for _ in range(3):
                r0 = eval_res(th, sub_obs)
                jac = np.zeros((len(sub_obs), 2, len(bnds)))
                for k in range(len(bnds)):
                    th2 = th.copy()
                    th2[k] += 1e-4
                    jac[:, :, k] = (r0 - eval_res(th2, sub_obs)) / 1e-4
                w = np.ones(len(sub_obs))
                for _ in range(3):
                    jr = jac.reshape(-1, len(bnds))
                    rr = r0.reshape(-1)
                    wt = np.repeat(w, 2)
                    step = np.linalg.solve((jr.T * wt) @ jr + prior, (jr.T * wt) @ (rr + jr @ th)) - th
                    th_new = np.array([np.clip(th[k] + step[k], bnds[k][0], bnds[k][1]) for k in range(len(bnds))])
                    err = np.linalg.norm(r0 - np.einsum('nij,j->ni', jac, th_new - th), axis=1)
                    w = 1.0 / np.maximum(1.0, err / 2.0)
                th = th_new
            return th

        idx_all = list(range(len(obs)))
        cv_sq = 0.0
        for tr, te in [(idx_all[::2], idx_all[1::2]), (idx_all[1::2], idx_all[::2])]:
            th = fit_rows(tr)
            te_obs = [obs[k] for k in te]
            e_pred = np.sum(eval_res(th, te_obs) ** 2, axis=1)
            e_base = np.sum(eval_res(np.zeros(len(bnds)), te_obs) ** 2, axis=1)
            gain = e_base - e_pred
            # Require support across the held-out half, not a single detection.
            if gain.sum() <= gain.max():
                return None
            cv_sq += float(e_pred.sum())
        return cv_sq, fit_rows(idx_all)

    best_sq = sum(
        float(np.sum((q - refit.project_px(cams[f], refit.sample_model_js(dense, t)[0])) ** 2))
        for f, t, q in obs
    )
    best_path = sub
    for mode in modes:
        cand = try_mode(mode)
        if cand is None or cand[0] >= best_sq:
            continue
        d = {'t': 0.0, 'y': 0.0, 'x': 0.0}
        for k, ch in enumerate(mode):
            d[ch] = float(cand[1][k])
        new_sub = [dense[0][:]]
        for sv, t_raw in zip(shape[1:-1], times[1:-1]):
            t_eff = float(np.clip(t_raw + d['t'] * sv, ta, tb))
            pos, _ = refit.sample_model_js(dense, t_eff)
            new_sub.append([float(t_raw), float(pos[0]) + d['x'] * sv, float(pos[2]), max(BALL_R, float(pos[1]) + d['y'] * sv)])
        new_sub.append(dense[-1][:])
        xs = [p[1] for p in new_sub]
        if sum(abs(a - b) for a, b in zip(xs, xs[1:])) - abs(xs[-1] - xs[0]) <= .02:
            best_sq = cand[0]
            best_path = new_sub
    return best_path


def choose_paths(old, dense, observations, cams):
    """Keep measured contact and bounce positions fixed while refining each sub-arc."""
    hit_times = {a[0] for a in HIT_ANCHORS}
    smooth = _smooth_knots(old)
    anchors = [0] + [
        i for i, p in enumerate(smooth[1:-1], 1)
        if p[3] < .04 or any(abs(p[0] - ht) < 1e-6 for ht in hit_times)
    ] + [len(smooth) - 1]
    result = [smooth[0]]
    refined = 0
    for i0, i1 in zip(anchors, anchors[1:]):
        sub = smooth[i0:i1 + 1]
        ta, tb = sub[0][0], sub[-1][0]
        obs = [(f, t, q) for f, t, q in observations if ta < t < tb]
        updated = refine_subarc(sub, obs, cams)
        if updated is not sub:
            refined += 1
        result.extend(updated[1:])
    print("Refined sub-arcs:", refined, "of", len(anchors) - 1)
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

    if os.environ.get("FLIGHT_CROSS_VALIDATE") == "1":
        errors = []
        for fold in range(4):
            train = [row for row in old_obs if row[0] % 4 != fold]
            fitted = choose_paths(old_ball, old_ball, train, cams)
            for frame, t, point in old_obs:
                if frame % 4 == fold:
                    xyz, _ = refit.sample_model_js(fitted, t)
                    errors.append(math.dist(refit.project_px(cams[frame], xyz), point))
        print(f"Held out {len(errors)} detections: RMS={np.sqrt(np.mean(np.square(errors))):.3f}px "
              f"median={np.median(errors):.3f}px p95={np.percentile(errors,95):.3f}px")

    out = {
        "ball": choose_paths(old_ball, old_ball, old_obs, cams),
        "hits": OLD_REFIT["hits"],
    }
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
    anchors = {t for t, _, _ in HIT_ANCHORS}
    by_time = {p[0]: p for p in ball_wp}
    if any(by_time.get(p[0]) != p for p in old_ball if p[0] in anchors or p[3] < .04):
        raise ValueError("Refinement changed an impact or bounce")
    with open(os.environ.get("FLIGHT_OUTPUT","flight.json"), "w") as fp:
        json.dump(out, fp)


if __name__ == "__main__":
    main()
