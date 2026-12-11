#!/usr/bin/env python3
# make_pass190.py <pass190.ll> <out.ll> <t> [--no-reweight]
#
# Builds a variant of the ML frame interpolator's final compositor (mlfi_{4k,8k}_pass190) that
# places the generated frame at time t in (0, 1) instead of 0.5, reusing the network's output
# computed for t = 0.5 ("shared optical flow"):
#
#   pass190 blends, with per-pixel network weights h0..h4:
#     h0 * [rgb1(p - s1) where the 1->0.5 splat is valid, else rgb0(p - s0)]
#     h1 * [rgb0(p - s0) where the 0->0.5 splat is valid, else rgb1(p - s1)]
#     h2 * rgb0(p + f0)          f0: network flow from the t=0.5 frame to frame 0
#     h3 * rgb1(p + f1)          f1: network flow from the t=0.5 frame to frame 1
#     h4 * (rgb0(p) + rgb1(p)) / 2
#   s0/s1 are forward flows splatted to t=0.5.
#
# variant: frame-0 flows (s0, f0) scaled by 2t, frame-1 flows (s1, f1) by 2(1-t); unless
# --no-reweight, each rgb0/rgb1 weight pair (h1:h0, h2:h3) is tilted by (1-t):t keeping its sum,
# and the h4 term becomes h4 * ((1-t) rgb0(p) + t rgb1(p)). At t = 0.5 this is the original.
# The SSA names are the same in the 4k and 8k shaders; every edit checks its exact anchor line.
import re
import struct
import sys


def hexf(x):
    return "0x%016X" % struct.unpack("<Q", struct.pack("<d", struct.unpack("<f", struct.pack("<f", x))[0]))[0]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    reweight = "--no-reweight" not in sys.argv
    src, dst, t = args[0], args[1], float(args[2])
    k0, k1 = hexf(2 * t), hexf(2 * (1 - t))
    w0, w1 = hexf(1 - t), hexf(t)
    lines = open(src, encoding="utf-8").read().split("\n")
    code = [l.split("  ;")[0].rstrip() for l in lines]
    idx = {}
    for i, c in enumerate(code):
        m = re.match(r"^\s*(%\d+) = ", c)
        if m:
            idx[m.group(1)] = i
    ins = {}   # line -> lines inserted before it

    def expect(name, text):
        i = idx[name]
        if code[i].strip() != f"{name} = {text}":
            sys.exit(f"anchor mismatch at {name}: {code[i].strip()!r} != {text!r}")
        return i

    def sub(name, text, new_text, before):
        i = expect(name, text)
        lines[i] = f"  {name} = {new_text}"
        ins.setdefault(i, []).extend(before)

    # --- flows: s1 (%226/%227) and f1 (%242/%243) by 2(1-t); s0 (%211/%212) and f0 (%236/%237) by 2t
    for nm, x, y, k, tag in (("%244", "%226", "%39", k1, "s1x"), ("%245", "%227", "%40", k1, "s1y")):
        sub(nm, f"fsub fast float {y}, {x}", f"fsub fast float {y}, %mfg_{tag}", [f"  %mfg_{tag} = fmul fast float {x}, {k}"])
    for nm, x, y, k, tag in (("%255", "%211", "%39", k0, "s0x"), ("%256", "%212", "%40", k0, "s0y")):
        sub(nm, f"fsub fast float {y}, {x}", f"fsub fast float {y}, %mfg_{tag}", [f"  %mfg_{tag} = fmul fast float {x}, {k}"])
    for nm, x, y, k, tag in (("%265", "%236", "%39", k0, "f0x"), ("%266", "%237", "%40", k0, "f0y"),
                             ("%275", "%242", "%39", k1, "f1x"), ("%276", "%243", "%40", k1, "f1y")):
        sub(nm, f"fadd fast float {x}, {y}", f"fadd fast float %mfg_{tag}, {y}", [f"  %mfg_{tag} = fmul fast float {x}, {k}"])

    if reweight:
        # weights: %311 (h0, rgb1-preferring), %317 (h1, rgb0-preferring), %323 (h2, rgb0), %329 (h3, rgb1)
        expect("%311", "fpext half %310 to float")
        expect("%317", "fpext half %316 to float")
        expect("%323", "fpext half %322 to float")
        expect("%329", "fpext half %328 to float")

        def tilt(a, b, tag):   # a: rgb0 side, b: rgb1 side -> new names
            return [f"  %mfg_{tag}s = fadd fast float {a}, {b}",
                    f"  %mfg_{tag}a = fmul fast float {a}, {w0}",
                    f"  %mfg_{tag}b = fmul fast float {b}, {w1}",
                    f"  %mfg_{tag}n = fadd fast float %mfg_{tag}a, %mfg_{tag}b",
                    f"  %mfg_{tag}m = call float @dx.op.binary.f32(i32 35, float %mfg_{tag}n, float 0x3EB0C6F7A0000000)",
                    f"  %mfg_{tag}r = fdiv fast float %mfg_{tag}s, %mfg_{tag}m",
                    f"  %mfg_{tag}A = fmul fast float %mfg_{tag}a, %mfg_{tag}r",
                    f"  %mfg_{tag}B = fmul fast float %mfg_{tag}b, %mfg_{tag}r"]
        # the weights are loaded from the [6 x half] array %17 interleaved with their uses: load all
        # four up front (before %305, the first use after the upsampling loop) and tilt them there
        after = expect("%305", "getelementptr inbounds [6 x half], [6 x half]* %17, i32 0, i32 4")
        pre = []
        for k, nm in enumerate(("%mfg_h0", "%mfg_h1", "%mfg_h2", "%mfg_h3")):
            pre += [f"  {nm}p = getelementptr inbounds [6 x half], [6 x half]* %17, i32 0, i32 {k}",
                    f"  {nm}v = load half, half* {nm}p, align 2",
                    f"  {nm} = fpext half {nm}v to float"]
        ins.setdefault(after, []).extend(pre + tilt("%mfg_h1", "%mfg_h0", "p") + tilt("%mfg_h2", "%mfg_h3", "q"))
        for nm, old, new in (("%312", "%311", "%mfg_pB"), ("%313", "%311", "%mfg_pB"), ("%314", "%311", "%mfg_pB"),
                             ("%318", "%317", "%mfg_pA"), ("%319", "%317", "%mfg_pA"), ("%320", "%317", "%mfg_pA"),
                             ("%324", "%323", "%mfg_qA"), ("%325", "%323", "%mfg_qA"), ("%326", "%323", "%mfg_qA"),
                             ("%330", "%329", "%mfg_qB"), ("%331", "%329", "%mfg_qB"), ("%332", "%329", "%mfg_qB")):
            i = idx[nm]
            if old not in code[i] or not code[i].strip().startswith(f"{nm} = fmul fast float {old},"):
                sys.exit(f"anchor mismatch at {nm}: {code[i].strip()}")
            if i < after:
                sys.exit(f"{nm} precedes the inserted weights")
            lines[i] = code[i].replace(f"float {old},", f"float {new},", 1)
        # average term: %341 = rgb1(p) + rgb0(p)  ->  2(1-t) rgb0(p) + 2t rgb1(p)   (times h4/2 later)
        for nm, b, a in (("%341", "%338", "%334"), ("%347", "%339", "%335"), ("%353", "%340", "%336")):
            tag = nm[1:]
            sub(nm, f"fadd fast float {b}, {a}", f"fadd fast float %mfg_{tag}b, %mfg_{tag}a",
                [f"  %mfg_{tag}a = fmul fast float {a}, {k1}", f"  %mfg_{tag}b = fmul fast float {b}, {k0}"])

    out = []
    for i, l in enumerate(lines):
        out += ins.get(i, [])
        out.append(l)
    open(dst, "w", encoding="utf-8", newline="\n").write("\n".join(out))


if __name__ == "__main__":
    main()
