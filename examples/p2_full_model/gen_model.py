#!/usr/bin/env python3
"""Generate an N-layer pre-norm transformer in Xern MLIR — the dump form
consumed by `cerebras-hlo-opt --xern-to-fabric`.

Stacks the p2_transformer layer N times, threading each layer's output into
the next layer's input. Layer l owns its own weight set {g1,Wq,Wk,Wv,Wo,
g2,W1,W2}; the only shared input is the model input x.

  usage: gen_model.py [num_layers] > full_model.xern.mlir   (default 4)
"""
import sys

T, M, D, H = 16, 16, 16, 32


def tt(*dims):
    idx = ", ".join(f'#xern.index<"{n}", {s}>' for n, s in dims)
    return f"!xern.tensor<[{idx}], f32>"


TM = tt(("T", T), ("M", M))
M1 = tt(("M", M),)
MD = tt(("M", M), ("D", D))
TD = tt(("T", T), ("D", D))
DM = tt(("D", D), ("M", M))
MH = tt(("M", M), ("H", H))
HM = tt(("H", H), ("M", M))
TH = tt(("T", T), ("H", H))


def main() -> int:
    nl = int(sys.argv[1]) if len(sys.argv) > 1 else 4

    args = [("%x", TM)]
    for l in range(nl):
        args += [(f"%g1_{l}", M1), (f"%Wq_{l}", MD), (f"%Wk_{l}", MD),
                 (f"%Wv_{l}", MD), (f"%Wo_{l}", DM), (f"%g2_{l}", M1),
                 (f"%W1_{l}", MH), (f"%W2_{l}", HM)]

    out = []
    out.append(
        f"// A {nl}-layer pre-norm transformer in Xern MLIR — the full-model")
    out.append(
        "// milestone. Each layer is the p2_transformer block (attention")
    out.append(
        "// sublayer + FFN sublayer, RMS-norm + residual); layer l's output")
    out.append(
        f"// feeds layer l+1. {12 * nl} ops -> a {12 * nl}-rectangle Fabric")
    out.append(
        "// program flowed through the generic graph composer onto the WSE.")
    out.append('"xern.kernel"() ({')
    arglines = [f"^entry({args[0][0]}: {args[0][1]}," ]
    for i, (nm, ty) in enumerate(args[1:], start=1):
        tail = "," if i < len(args) - 1 else "):"
        arglines.append(f"       {nm}: {ty}{tail}")
    out.extend(arglines)

    cur = "%x"
    for l in range(nl):
        nx, Q, K, V = f"%nx_{l}", f"%Q_{l}", f"%K_{l}", f"%V_{l}"
        A, O, a = f"%A_{l}", f"%O_{l}", f"%a_{l}"
        na, h1, h2, h3, y = (f"%na_{l}", f"%h1_{l}", f"%h2_{l}",
                             f"%h3_{l}", f"%y_{l}")
        out.append(f"  // ---- layer {l} ----")
        out.append(f'  {nx} = "xern.rmsnorm"({cur}, %g1_{l})')
        out.append(f"      : ({TM}, {M1}) -> {TM}")
        for proj, w in ((Q, f"%Wq_{l}"), (K, f"%Wk_{l}"), (V, f"%Wv_{l}")):
            out.append(
                f'  {proj} = "xern.contract"({nx}, {w}) '
                '{contracted_indices = ["M"]}')
            out.append(f"      : ({TM}, {MD}) -> {TD}")
        out.append(f'  {A} = "xern.attention"({Q}, {K}, {V})')
        out.append(f"      : ({TD}, {TD}, {TD}) -> {TD}")
        out.append(
            f'  {O} = "xern.contract"({A}, %Wo_{l}) '
            '{contracted_indices = ["D"]}')
        out.append(f"      : ({TD}, {DM}) -> {TM}")
        out.append(f'  {a} = "xern.add"({cur}, {O})')
        out.append(f"      : ({TM}, {TM}) -> {TM}")
        out.append(f'  {na} = "xern.rmsnorm"({a}, %g2_{l})')
        out.append(f"      : ({TM}, {M1}) -> {TM}")
        out.append(
            f'  {h1} = "xern.contract"({na}, %W1_{l}) '
            '{contracted_indices = ["M"]}')
        out.append(f"      : ({TM}, {MH}) -> {TH}")
        out.append(f'  {h2} = "xern.gelu"({h1})')
        out.append(f"      : ({TH}) -> {TH}")
        out.append(
            f'  {h3} = "xern.contract"({h2}, %W2_{l}) '
            '{contracted_indices = ["H"]}')
        out.append(f"      : ({TH}, {HM}) -> {TM}")
        out.append(f'  {y} = "xern.add"({a}, {h3})')
        out.append(f"      : ({TM}, {TM}) -> {TM}")
        cur = y

    out.append(f'  "xern.return"({cur})')
    out.append(f"      : ({TM}) -> ()")
    out.append('}) {sym_name = "full_model"} : () -> ()')
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
