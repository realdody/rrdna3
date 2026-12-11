// layout_probe.hlsl - dump the raw container registers of a wave-matrix load, per lane.
// PROPS / STRIDE are defined on the command line. u0 holds byte i = i & 0xff (+ tile marker).
RWByteAddressBuffer AmdExt : register(u0, space2147420894);
RWByteAddressBuffer U : register(u0);
#define MG(op, ph, imm) (0x50000000u | ((ph) << 24) | ((imm) << 8) | (op))
uint X(uint inst, uint a, uint b) { uint r; AmdExt.InterlockedCompareExchange(inst, a, b, r); return r; }
[numthreads(32, 1, 1)]
void main(uint3 tid : SV_GroupThreadID)
{
    uint a = X(MG(0x29, 0, 0), 0, STRIDE);
    uint d = U.Load(a);
    X(MG(0x29, 1, PROPS), d, 0);
    uint r[8];
    r[0] = X(MG(0x29, 2, 0x00), 0, 0); r[1] = X(MG(0x29, 2, 0x01), 0, 0);
    r[2] = X(MG(0x29, 2, 0x02), 0, 0); r[3] = X(MG(0x29, 2, 0x03), 0, 0);
    r[4] = X(MG(0x29, 2, 0x10), 0, 0); r[5] = X(MG(0x29, 2, 0x11), 0, 0);
    r[6] = X(MG(0x29, 2, 0x12), 0, 0); r[7] = X(MG(0x29, 2, 0x13), 0, 0);
    [unroll] for (int j = 0; j < 8; j++) U.Store(0x100000 + tid.x * 32 + j * 4, r[j]);
}
