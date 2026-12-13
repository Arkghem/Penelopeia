#!/usr/bin/env python3
"""G3 (docs/深度条件训练方案.md): does the depth adapter give the model back the ground it walked over?

The revisit protocols are three scripted routes of the recorder (bridge/record_chunks.py --route):
lookback (W for 8 s, a standing turn of 180 degrees, then standing and looking back), walkback (the
same, then walking back the way it came) and return (W for 8 s, then S: back the way it came, still
facing where it was going). In a scene whose camera is 22 to 26 m up (the wall, stonehenge) only the
third one shows the camera ground it has seen: a turned-around camera looks at what lies behind the
start, which the first visit never reached. The first part of a rollout is the first visit: its labels,
unprojected with the poses into world points, are the client's persistent map (train/revisit_map.py).
The rest is the revisit, and by then the first visit is out of the model's attention window (the sink
keeps the start image; the rolling part keeps the last 3 s). For chunks of the revisit the picture is
generated three ways from the same noise (trainer.Trainer.generate, as G2 does it):

    zero     NO_INFORMATION: the base model, whatever the adapter's weights
    map      the map drawn into the cameras of the chunk's latents, NO_INFORMATION where it does not reach
    own      the labels of what the engine itself drew at the revisit
    oracle   the labels of the first visit at the same camera: a perfect map (where there is one)

The last latent's last frame is decoded and Depth Anything V2 Small reads its depth, and over the cells
the map reaches (the last latent's) the three are compared with the map's inverse depth:

    follow       rho(depth of the map's picture, the map) - rho(depth of the base's picture, the map):
                 does the picture take back the first visit's depth? G3: at least +0.05
    base_revisit rho(the engine's own labels at the revisit, the map): what the engine remembered by
                 itself (train/g0_revisit.py's number, the baseline)
    keep         rho and PSNR between the own and the zero picture, over all the cells and over the ones
                 the map does not reach: the adapter must not invent anything where the map is silent
    cover        the share of the cells the map reaches

The map is pseudo-labels, good to a correlation and not much more (the pictures are not rigid and
their scale is only approximate), so the same is read a second time against a perfect map, the oracle:
the labels of the first-visit latent whose camera looks the way the revisit's does from within
ORACLE_DU of it (lookaway and return have one: the revisit is where the first visit stood; lookback and
walkback do not: the camera is back at the start, turned around). A fourth picture, oracle, is
generated with them as its condition, and over the cells both the map and the oracle reach

    map_vs_oracle          rho(the map, the oracle): how good the pseudo-label map is
    follow_oracle          rho(depth of the oracle's picture, the oracle) - rho(depth of the base's
                           picture, the oracle): the follow the adapter gives a perfect map. G3's
                           number as the plan words it (the first visit's depth against the revisit's)
    follow_map_vs_oracle   the same for the map's picture: what the map's errors cost
    base_revisit_oracle    rho(the engine's own labels at the revisit, the oracle): what the engine
                           remembered by itself, against the first visit's own labels

And a way to give the ground back that needs no adapter, the latent map: the first visit is forgotten
because its latents leave the attention window (the sink keeps the start image and 1.5 s, the rolling
part the last 3 s), so the `context` chunks before a revisit chunk are replaced by the first visit's
chunks around the oracle's (Trainer.generate's chunks: written where the chunks before c stand, which
is all the cache and the rope know). Two more pictures with the full context:

    latent        the first visit's latents in the window, NO_INFORMATION
    latent_oracle the same, the oracle as the condition: what the adapter adds on top

read against the oracle and the map as the others are, and against the first visit's own frame at the
oracle's latent (PSNR: appearance, which a depth condition cannot carry and latents can):

    psnr_visit_*  that frame against: the engine's recorded revisit frame, the base's, the map's, the
                  oracle's, and with the latent map the two above
    psnr_prev_*   the previous chunk's last recorded frame (what was on screen the frame before) against
                  the same: the cut at the switch. The engine's own is its continuity

and how long it holds (--persist chunks; the camera stands in lookaway, so the oracle stays the
oracle): after the revisit chunk the stream goes on from what the model itself drew (Trainer.commit,
generate with cache_ready), the window rolling as the engine rolls it, NO_INFORMATION:

    rho_persist_n   rho(depth of the n-th chunk generated on, the oracle)
    rho_recorded_n  rho(the engine's own labels n chunks past the revisit, the oracle): what it did alone

And what the context's word is worth, with nothing trained (Trainer.attenuate): with --context-scale s the
values of the rolling context in the cache are multiplied by s before each picture is generated, so the
context is still attended to where it was and only says less. Read as the others are; what the pictures
lose is in their PSNR against the first visit's frame and the frame before. Not 1: no latent-map pictures
(they put chunks into the window, which is not what is read then).

Labels on the recording's gauge (metres per u), as in training. One GPU:

    python train/g3_revisit.py --recording '~/d1/recordings/wall_lookback_*' --tag _metric --gate-score 0.6 \\
        --holdout-every 6 --weight ~/d1/runs/pilot4/adapter.npy --out ~/d1/eval/g3_pilot4_wall.json

Writes the rows and the summary to --out as JSON and prints "G3 {...}".
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import dataset  # noqa: E402
import eval_adapter as ev  # noqa: E402
import revisit_map as rm  # noqa: E402
from depth_adapter import sequence_condition, to_latent_grid  # noqa: E402
from g0_revisit import phases, read  # noqa: E402
from trainer import Trainer  # noqa: E402

MIN_CELLS = 200            # the map must reach this many cells of a chunk's last latent (as g0_revisit)
RETURN_SKIP = 8            # latents of the way back before the revisit is read (return route)
GATE = 0.05                # G3: follow at least this
SPLAT, REDUCE = 2, "median"   # how the map is drawn (revisit_map.map_view): a label is a patch seen from
                              # elsewhere, and the labels are not exact enough for the nearest one to be right
MIN_VIEWS = 3                # a cell is the map's when points of this many first-visit latents land near it: a
                              # rollout whose first visit is not in it (it starts on the way back) has no map
ORACLE_DU, ORACLE_DEG = 0.6, 2.0   # the first-visit latent within this of the revisit's camera is its oracle
PERSIST = 4                 # chunks generated on after a revisit chunk with the latent map in the window
FIELDS = ("cover", "base_revisit", "rho_map_zero", "rho_map_map", "follow", "keep_rho", "keep_psnr_db",
          "keep_unknown_rho", "map_vs_oracle", "base_revisit_oracle", "rho_oracle_zero", "rho_oracle_map",
          "rho_oracle_oracle", "follow_map_vs_oracle", "follow_oracle", "oracle_gap_u",
          "rho_latent_oracle", "rho_latent_oracle_oracle", "follow_latent_oracle", "follow_latent_map",
          "follow_latent_oracle_oracle", "psnr_visit_recorded", "psnr_visit_zero", "psnr_visit_map", "psnr_visit_oracle",
          "psnr_visit_latent", "psnr_visit_latent_oracle", "psnr_prev_recorded", "psnr_prev_zero", "psnr_prev_map",
          "psnr_prev_oracle", "psnr_prev_latent", "psnr_prev_latent_oracle") + \
    tuple(f"rho_persist_{n}" for n in range(1, PERSIST + 1)) + tuple(f"rho_recorded_{n}" for n in range(1, PERSIST + 1))


def visit_psnr(visit, recorded, prev, frames, names):
    """PSNR of the pictures `names` against the first visit's frame, and against the frame that was on screen
    the frame before; the engine's own revisit (recorded) against both too."""
    out = dict(psnr_visit_recorded=round(ev.psnr(recorded, visit), 2), psnr_prev_recorded=round(ev.psnr(recorded, prev), 2))
    for name in names:
        out[f"psnr_visit_{name}"] = round(ev.psnr(frames[name], visit), 2)
        out[f"psnr_prev_{name}"] = round(ev.psnr(frames[name], prev), 2)
    return out


def map_condition(views) -> torch.Tensor:
    """The map's inverse depth for a chunk's latents [F, H, W], 0 where it does not reach, as the
    condition [4, F, H, W]: sequence_condition where the map reaches and NO_INFORMATION (all four
    channels 0) where it does not. Not sequence_condition of the zeros: a zero inverse depth alone
    says "sky", which the map does not know."""
    views = torch.as_tensor(views, dtype=torch.float32)
    known = (views > 0).unsqueeze(0)
    return sequence_condition(views) * known


def revisit_chunks(rel, n_chunks: int, every: int = 2):
    """rel: a rollout's relative poses [n, 4, 4]. (the last latent of the first visit + 1, the first
    latent of the revisit, the chunks to generate, every n-th from the first whole one after the revisit
    starts), or None when the rollout neither turns around nor comes back.

    With a standing turn (lookback, walkback) the first visit is everything before it and the revisit
    starts when it is over. Without one (return) the first visit ends where the camera starts moving
    backwards (z of the translation negative), and the revisit is read RETURN_SKIP latents into the way
    back: by then the view is of ground the camera passed at least 4 s earlier, out of the rolling window."""
    ph = phases(rel)
    if ph is not None:
        t0, t1 = ph
        return t0, t1, list(range(-(-t1 // 4), n_chunks, every))
    back = [k for k in range(1, len(rel)) if float(rel[k][2, 3]) < -0.1]
    if not back:
        return None
    t0 = back[0]
    return t0, t0 + RETURN_SKIP, list(range(-(-(t0 + RETURN_SKIP) // 4), n_chunks, every))


def pose_gap(A_k, A_m):
    """(distance in u, angle between the view axes in degrees) between two cameras."""
    du = float(np.linalg.norm(A_k[:3, 3] - A_m[:3, 3]))
    dot = float(np.clip(A_k[:3, 2] @ A_m[:3, 2], -1.0, 1.0))
    return du, float(np.degrees(np.arccos(dot)))


def oracle_latent(A, t0: int, A_m):
    """The first-visit latent (before t0) whose camera is the oracle of the revisit camera A_m: among the
    ones that look the way it does (within ORACLE_DEG) the nearest in position, when that is within
    ORACLE_DU. None when the first visit never looked at this view from here.

    The heading first: on a standing turn the camera stays where it is, so the latent nearest in
    position alone is one in the middle of the turn, looking 22 degrees off."""
    A_k = A[:t0]
    if not len(A_k):
        return None
    axes = np.clip(A_k[:, :3, 2] @ A_m[:3, 2], -1.0, 1.0)
    d = np.linalg.norm(A_k[:, :3, 3] - A_m[:3, 3], axis=1)
    d[np.degrees(np.arccos(axes)) > ORACLE_DEG] = np.inf
    k = int(d.argmin())
    return k if d[k] <= ORACLE_DU else None


def latent_chunks(k: int, t0: int, context: int):
    """The first visit's chunks for the latent map of a revisit whose oracle is latent k: the `context`
    whole chunks of the first visit around k's, as far from the sink as the context before a chunk can
    stand. None when the first visit is too short for that."""
    last = t0 // 4                                   # chunks wholly before the first visit ends
    first = min(max(k // 4 - context // 2, 2), last - context)
    return list(range(first, first + context)) if first >= 2 else None


def summarize(rows: list) -> dict:
    """Per context length and over everything: the medians of FIELDS and how many rows are above the gate
    (against the map and, of the rows that have one, against the oracle and with the latent map)."""
    def one(group):
        if not group:
            return None
        out = {key: ev.stats(r.get(key) for r in group) for key in FIELDS}
        for name, key in (("n_follow_above_gate", "follow"), ("n_follow_oracle_above_gate", "follow_oracle"),
                          ("n_follow_latent_above_gate", "follow_latent_oracle")):
            follows = [r[key] for r in group if r.get(key) is not None]
            out[name] = sum(f >= GATE for f in follows)
        return out
    contexts = sorted({r["context"] for r in rows}, key=str)
    return dict(by_context={c: one([r for r in rows if r["context"] == c]) for c in contexts},
                all=one(rows), rollouts=len({r["item"] for r in rows}))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--recording", nargs="+", required=True, help="recordings of a revisit route (lookaway, return, lookback, walkback)")
    p.add_argument("--tag", default="", help="the label set and gauge the model was trained on")
    p.add_argument("--weight", default=None, help="the adapter: .npz, a run's state.pt, or a .npy")
    p.add_argument("--entry", choices=("patch", "cam"), default="patch",
                   help="the entry the adapter was trained for (train_adapter.py --entry)")
    p.add_argument("--alpha", type=float, default=1.0, help="the condition's strength (eval_adapter.py --alpha)")
    p.add_argument("--save-frames", default=None, help="directory: <sample>_<rollout>_c<chunk>_<context>/")
    p.add_argument("--out", required=True, help="the JSON to write")
    p.add_argument("--every", type=int, default=2, help="generate every n-th chunk of the revisit")
    p.add_argument("--max-chunks", type=int, default=4, help="chunks generated per rollout")
    p.add_argument("--contexts", default="0,full", help="rolling context before the chunk, in chunks, or 'full'")
    p.add_argument("--splat", type=int, default=SPLAT, help="how the map is drawn (revisit_map.map_view): a label lands on the cells this far around its own")
    p.add_argument("--reduce", default=REDUCE, choices=("max", "median"), help="per cell: the nearest point, or the median of the points that land there")
    p.add_argument("--min-views", type=int, default=MIN_VIEWS, help="a cell is the map's when points of this many first-visit latents land near it")
    p.add_argument("--no-latent-map", action="store_true", help="not the two pictures with the first visit's latents in the window")
    p.add_argument("--persist", type=int, default=PERSIST, help="with the latent map: chunks generated on after the revisit chunk")
    p.add_argument("--context-scale", type=float, default=1.0,
                   help="the rolling context's values in the cache are multiplied by this before each picture is "
                        "generated (Trainer.attenuate); not 1: no latent-map pictures")
    p.add_argument("--gate-score", type=float, default=None, help="as train_adapter.py")
    p.add_argument("--holdout-every", type=int, default=1,
                   help="evaluate only every n-th rollout, the same ones train_adapter.py holds out")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--decoder-gpu", type=int, default=None)
    p.add_argument("--estimator-dir", default="~/models/Depth-Anything-V2-Small-hf")
    p.add_argument("--local-attn-size", type=int, default=18)
    p.add_argument("--sink-size", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    args.data, args.depth, args.depth_tag = args.recording, "gauge", args.tag
    device = torch.device("cuda", args.gpu)
    torch.cuda.set_device(device)
    decoder_device = torch.device("cuda", args.decoder_gpu if args.decoder_gpu is not None else args.gpu)
    import train_adapter
    from PIL import Image

    setup = train_adapter.real_model(args, device.index)
    model, dtype = setup["model"], setup["dtype"]
    if args.weight:
        ev.load_weights(model, args.weight)
    if args.weight and args.alpha != 1.0:
        with torch.no_grad():
            model.depth_weight.mul_(args.alpha)
    entries, (lat_h, lat_w) = dataset.scan(args.data, args.depth, args.depth_tag, args.gate_score)
    items = [dict(name=f"{e['recording'].dir.name}/r{e['rollout']}", entry=e, prompt=e["prompt"],
                  load=lambda e=e: e["recording"].load(e, device, dtype, args.depth)) for e in entries]
    items = items[::args.holdout_every] if args.holdout_every > 1 else items       # as the trainer's split
    if not items:
        sys.exit(f"no calibrated rollout under {args.recording}")
    texts = {}
    for item in items:
        if item["prompt"] not in texts:
            path = train_adapter.text_file(item["prompt"], setup["assets_dir"])
            if not path.is_file():
                sys.exit(f"no T5 embedding for {item['prompt']!r} ({path})")
            texts[item["prompt"]] = torch.load(path, map_location="cpu", weights_only=True)[0].to(device)
        item["text"] = texts[item["prompt"]]
    trainer = Trainer(model, items[0]["text"], setup["sched"], lat_h, lat_w, checkpoint=False, dtype=dtype,
                      device=device, autocast=lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16))
    estimator_dir = Path(args.estimator_dir).expanduser()
    if not estimator_dir.is_dir():
        estimator_dir = ev.pseudo_depth.fetch(ev.pseudo_depth.MODEL, estimator_dir.parent)
    estimator = ev.pseudo_depth.DepthEstimator(estimator_dir, device)
    ckpt_dir, assets_dir = train_adapter.engine_dirs()
    decoder = ev.build_decoder(ckpt_dir, assets_dir, decoder_device)
    contexts = [trainer.full_context if c.strip() == "full" else int(c) for c in args.contexts.split(",")]
    full = trainer.full_context
    latent_map = not args.no_latent_map and args.context_scale == 1.0     # a scale run does not put chunks into the window
    args.persist = args.persist if latent_map else 0

    records, refused, si, prompt = [], {}, 0, None
    with torch.no_grad():
        for item in items:
            entry, rec = item["entry"], item["entry"]["recording"]
            q, A, rel = read(rec, entry, rec.gauge[str(entry["rollout"])]["a"])
            plan = revisit_chunks(rel, len(entry["chunks"]), args.every)
            if plan is None:
                refused[item["name"]] = "the camera neither turns around nor comes back"
                continue
            t0, t1, chunks = plan[:3]
            chunks = chunks[:args.max_chunks]
            K = rec.ks("cpu")[0].tolist()
            ray = rm.rays(rec.lat_h, rec.lat_w, K)
            parts = [rm.world_points(q[k], A[k], ray) for k in range(t0)]
            points = np.concatenate(parts)                              # the client's persistent map: every
            sources = np.concatenate([np.full(len(p), k) for k, p in enumerate(parts)])   # cell a point, its latent
            ro = item["load"]()
            if item["prompt"] != prompt:
                trainer.set_text(item["text"])
                prompt = item["prompt"]
            made = 0
            for c in chunks:
                latents = [4 * c + j for j in range(ro.x0.shape[2])]
                views = np.stack([rm.map_view(points, A[m], rec.lat_h, rec.lat_w, K, splat=args.splat, reduce=args.reduce,
                                              sources=sources, min_views=args.min_views) for m in latents])
                known = torch.from_numpy(views[-1] > 0)
                if int(known.sum()) < MIN_CELLS:
                    continue
                ks = [oracle_latent(A, t0, A[m]) for m in latents]
                oracle = gap = replay = None
                if ks[-1] is not None:             # a camera moves at most half a unit in a chunk: the last latent's oracle does for all four
                    oracle = torch.from_numpy(np.stack([q[k if k is not None else ks[-1]] for k in ks]))
                    seen = oracle[-1] > 0                      # where the first visit had something (not sky)
                    has = seen.to(device)
                    o = oracle[-1][seen].to(device)            # the oracle's inverse depth, on the card
                    gap = pose_gap(A[ks[-1]], A[latents[-1]])
                    if latent_map:
                        replay = latent_chunks(ks[-1], t0, full)
                views = torch.from_numpy(views)
                conds = dict(zero=torch.zeros_like(ro.cond[c]), map=map_condition(views).to(device), own=ro.cond[c])
                if oracle is not None:
                    conds["oracle"] = sequence_condition(oracle).to(device)
                visit = recorded = prev = None
                if oracle is not None:                 # the first visit's frame there, and what was on screen: once a row
                    visit_chunk = ks[-1] // 4
                    visit = ev.decode_frame(ro.x0[visit_chunk], ks[-1] % 4, decoder, decoder_device, dtype,   # the first visit there
                                            warm=ro.x0[visit_chunk - 1] if visit_chunk >= 1 else None)
                    recorded = ev.decode_last(ro.x0[c], decoder, decoder_device, dtype)     # what the engine drew at the revisit
                    prev = ev.decode_last(ro.x0[c - 1], decoder, decoder_device, dtype)     # on screen the frame before
                for context in contexts:
                    label = "full" if context == full else context
                    depth, frames, persist = {}, {}, {}
                    for name in conds:
                        gen = torch.Generator(device=device).manual_seed(args.seed * 1000003 + si)   # the same noise
                        x0 = trainer.generate(ro, c, context, cond=conds[name], generator=gen,
                                              context_scale=args.context_scale)
                        frames[name] = ev.decode_last(x0, decoder, decoder_device, dtype)
                        depth[name] = to_latent_grid(torch.from_numpy(
                            estimator([Image.fromarray(frames[name])])[0])).to(device)
                    if replay is not None and context == full:       # the first visit's latents where the chunks before c stood
                        for name, cond in (("latent", conds["zero"]), ("latent_oracle", conds["oracle"])):
                            gen = torch.Generator(device=device).manual_seed(args.seed * 1000003 + si)   # the same noise
                            x0 = trainer.generate(ro, c, context, cond=cond, generator=gen, chunks=replay)
                            if name == "latent":
                                x_latent = x0
                            frames[name] = ev.decode_last(x0, decoder, decoder_device, dtype)
                            depth[name] = to_latent_grid(torch.from_numpy(
                                estimator([Image.fromarray(frames[name])])[0])).to(device)
                    if args.persist > 0:                    # the stream goes on from the latent map's chunk
                            trainer.commit(x_latent, ro, c, conds["zero"])
                            for n in range(1, args.persist + 1):
                                if c + n >= ro.n_chunks or oracle_latent(A, t0, A[4 * (c + n) + 3]) != ks[-1]:
                                    break                                   # off the end, or the camera left the oracle's view
                                gen = torch.Generator(device=device).manual_seed(args.seed * 1000003 + si + 7919 * n)
                                x = trainer.generate(ro, c + n, full, cond=conds["zero"], generator=gen, cache_ready=True)
                                trainer.commit(x, ro, c + n, conds["zero"])
                                name = f"persist_{n}"
                                frames[name] = ev.decode_last(x, decoder, decoder_device, dtype)
                                depth[name] = to_latent_grid(torch.from_numpy(
                                    estimator([Image.fromarray(frames[name])])[0])).to(device)
                                persist[n] = (round(ev.corr(depth[name][has], o), 4),            # what the stream drew, n chunks on
                                              round(ev.corr(ro.cond[c + n][0][-1][has], o), 4))   # what the engine drew by itself
                    kk = known.to(device)
                    unknown = ~kk
                    target = views[-1][known].to(device)            # the map where it reaches, on the card
                    own_last = ro.cond[c][0][-1]
                    rho = {name: ev.corr(depth[name][kk], target) for name in depth}
                    row = dict(item=item["name"], chunk=c, context=label, seconds_after_visit=round(float(4 * c + 3 - t0) * 0.25, 2),
                               cover=round(float(known.float().mean()), 4),
                               base_revisit=round(ev.corr(own_last[kk], target), 4),
                               rho_map_zero=round(rho["zero"], 4), rho_map_map=round(rho["map"], 4),
                               follow=round(rho["map"] - rho["zero"], 4),
                               keep_rho=round(ev.corr(depth["own"], depth["zero"]), 4),
                               keep_unknown_rho=round(ev.corr(depth["own"][unknown], depth["zero"][unknown]), 4)
                               if int(unknown.sum()) >= MIN_CELLS else None,
                               keep_psnr_db=round(ev.psnr(frames["own"], frames["zero"]), 2))
                    if oracle is not None:                          # against the first visit's own labels at this camera
                        rho_o = {name: ev.corr(depth[name][has], o) for name in depth}
                        row.update(map_vs_oracle=round(ev.corr(views[-1][known & seen], oracle[-1][known & seen]), 4),
                                   base_revisit_oracle=round(ev.corr(own_last[has], o), 4),
                                   rho_oracle_zero=round(rho_o["zero"], 4), rho_oracle_map=round(rho_o["map"], 4),
                                   rho_oracle_oracle=round(rho_o["oracle"], 4),
                                   follow_map_vs_oracle=round(rho_o["map"] - rho_o["zero"], 4),
                                   follow_oracle=round(rho_o["oracle"] - rho_o["zero"], 4),
                                   oracle_latent=ks[-1], oracle_gap_u=round(gap[0], 3),
                                   **visit_psnr(visit, recorded, prev, frames, ("zero", "map", "oracle")))
                        if replay is not None and context == full:   # the latent map (full context only), against the same things
                            row.update(latent_chunks=",".join(map(str, replay)),
                                       rho_latent_oracle=round(rho_o["latent"], 4),
                                       rho_latent_oracle_oracle=round(rho_o["latent_oracle"], 4),
                                       follow_latent_oracle=round(rho_o["latent"] - rho_o["zero"], 4),
                                       follow_latent_map=round(rho["latent"] - rho["zero"], 4),
                                       follow_latent_oracle_oracle=round(rho_o["latent_oracle"] - rho_o["zero"], 4),
                                       **visit_psnr(visit, recorded, prev, frames, ("latent", "latent_oracle")))
                            for n, (mine, engine) in persist.items():
                                row[f"rho_persist_{n}"], row[f"rho_recorded_{n}"] = mine, engine
                    if args.save_frames:
                        folder = Path(args.save_frames).expanduser() / f"{si:03d}_{item['name'].replace('/', '_')}_c{c}_{label}"
                        folder.mkdir(parents=True, exist_ok=True)
                        for name in frames:
                            Image.fromarray(frames[name]).save(folder / f"{name}.jpg", quality=92)
                            Image.fromarray(ev.map_image(depth[name])).save(folder / f"depth_{name}.png")
                        Image.fromarray(ev.map_image(views[-1])).save(folder / "target_map.png")
                        Image.fromarray(ev.map_image(own_last)).save(folder / "target_own.png")
                        if oracle is not None:
                            Image.fromarray(ev.map_image(oracle[-1])).save(folder / "target_oracle.png")
                        if visit is not None:
                            for name, picture in (("visit", visit), ("recorded", recorded), ("prev", prev)):
                                Image.fromarray(picture).save(folder / f"{name}.jpg", quality=92)
                    records.append(row)
                    unknown_rho = row["keep_unknown_rho"]
                    scale = "" if args.context_scale == 1.0 else f" (the context's values x{args.context_scale:g})"
                    print(f"{item['name']} chunk {c} {label}{scale}: {row['seconds_after_visit']} s after the first visit, cover "
                          f"{row['cover']:.3f}, base {row['base_revisit']:+.3f}, follow {row['follow']:+.3f}, "
                          f"keep {row['keep_rho']:.3f}" + (f"/{unknown_rho:.3f}" if unknown_rho is not None else "/-"), flush=True)
                    if oracle is not None:
                        print(f"    against the oracle (latent {ks[-1]}, {row['oracle_gap_u']:.2f} u off): the map {row['map_vs_oracle']:+.3f}, "
                              f"the engine's own labels {row['base_revisit_oracle']:+.3f}; rho {row['rho_oracle_zero']:+.3f} -> "
                              f"{row['rho_oracle_map']:+.3f} (map) -> {row['rho_oracle_oracle']:+.3f} (oracle): follow "
                              f"{row['follow_map_vs_oracle']:+.3f} / {row['follow_oracle']:+.3f}; PSNR to the first visit's frame "
                              f"{row['psnr_visit_zero']:.1f} -> {row['psnr_visit_map']:.1f} -> {row['psnr_visit_oracle']:.1f}, "
                              f"to the frame before {row['psnr_prev_zero']:.1f} -> {row['psnr_prev_map']:.1f} -> "
                              f"{row['psnr_prev_oracle']:.1f}", flush=True)
                    if replay is not None and context == full:
                        print(f"    latent map (chunks {row['latent_chunks']}): rho {row['rho_latent_oracle']:+.3f} against the oracle, follow "
                              f"{row['follow_latent_oracle']:+.3f} ({row['follow_latent_oracle_oracle']:+.3f} with the oracle too); PSNR to the "
                              f"first visit's frame: recorded {row['psnr_visit_recorded']:.1f} dB, base {row['psnr_visit_zero']:.1f}, "
                              f"latent map {row['psnr_visit_latent']:.1f}, with the oracle {row['psnr_visit_latent_oracle']:.1f}", flush=True)
                made += 1
                si += 1
            del ro
            torch.cuda.empty_cache()
            if not made:
                refused[item["name"]] = "the map reaches too little of the revisit"
    try:
        summary = summarize(records)
    except Exception as e:
        summary = dict(error=repr(e))
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(args=vars(args), weight=args.weight, summary=summary, refused=refused,
                                   rows=records), indent=1))
    print("G3 " + json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
