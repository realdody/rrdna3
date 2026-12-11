// wmma_micro.hlsl - micro kernels emitting the same AMD wave-matrix intrinsic sequences as the
// FSR 4.0.2 mlfi shaders. One 16x16 tile per thread group (32 threads = one wave32).
//
// KERNEL_F16 (native F16, needs no rewrite):  validates harness + layout semantics vs numpy
//   A  F16 row-major     t0 @ tile*1024           stride 32
//   B  F16 column-major  u0 @ tile*512            stride 32
//   C  F32 acc col-major t0 @ 0x100000+tile*1024  stride 64
//   D = A*B + C  -> Copy Acc->F16 B -> store F16 col-major u0 @ 0x100000+tile*512 stride 32
//
// KERNEL_FP8 (FP8 ops, must go through rewrite_fg.py):
//   A  FP8 row-major     t0 @ tile*256            stride 16
//   B  FP8 column-major  u0 @ tile*256            stride 16
//   C  F32 acc col-major t0 @ 0x100000+tile*1024  stride 64
//   D = A*B + C (FP8 MulAcc)
//   out1: Copy Acc->F16 B, store F16      u0 @ 0x400000+tile*512 stride 32
//   out2: Copy Acc->FP8 B (sat), store FP8 u0 @ 0x200000+tile*256 stride 16
//   out3: Copy FP8->FP8, Copy FP8->Acc, Copy Acc->F16 B, store F16  u0 @ 0x600000+tile*512 stride 32
RWByteAddressBuffer AmdExt : register(u0, space2147420894);
ByteAddressBuffer W : register(t0);
RWByteAddressBuffer U : register(u0);

#define MG(op, ph, imm) (0x50000000u | ((ph) << 24) | ((imm) << 8) | (op))
uint X(uint inst, uint a, uint b) { uint r; AmdExt.InterlockedCompareExchange(inst, a, b, r); return r; }

struct M8 { uint r[8]; };

M8 Results(uint op)
{
    M8 m;
    m.r[0] = X(MG(op, 2, 0x00), 0, 0); m.r[1] = X(MG(op, 2, 0x01), 0, 0);
    m.r[2] = X(MG(op, 2, 0x02), 0, 0); m.r[3] = X(MG(op, 2, 0x03), 0, 0);
    m.r[4] = X(MG(op, 2, 0x10), 0, 0); m.r[5] = X(MG(op, 2, 0x11), 0, 0);
    m.r[6] = X(MG(op, 2, 0x12), 0, 0); m.r[7] = X(MG(op, 2, 0x13), 0, 0);
    return m;
}
void Pairs(uint op, uint base, M8 m)
{
    X(MG(op, 0, base | 0x00), m.r[0], m.r[1]); X(MG(op, 0, base | 0x01), m.r[2], m.r[3]);
    X(MG(op, 0, base | 0x10), m.r[4], m.r[5]); X(MG(op, 0, base | 0x11), m.r[6], m.r[7]);
}
M8 LoadW(uint props, uint off, uint stride) { uint a = X(MG(0x29, 0, 0), off, stride); uint d = W.Load(a); X(MG(0x29, 1, props), d, 0); return Results(0x29); }
M8 LoadU(uint props, uint off, uint stride) { uint a = X(MG(0x29, 0, 0), off, stride); uint d = U.Load(a); X(MG(0x29, 1, props), d, 0); return Results(0x29); }
M8 MulAcc(uint op, M8 A, M8 B, M8 C) { Pairs(0x28, 0x100, A); Pairs(0x28, 0x200, B); Pairs(0x28, 0x300, C); X(MG(0x28, 1, op), 0, 0); return Results(0x28); }
M8 Copy(M8 s, uint src, uint dst, uint flag) { Pairs(0x32, 0, s); X(MG(0x32, 1, src), dst, flag); return Results(0x32); }
void StoreU(M8 m, uint props, uint off, uint stride)
{
    uint a = X(MG(0x2a, 0, 0), off, stride);
    uint d = U.Load(a);
    X(MG(0x2a, 1, 0x00), m.r[0], m.r[1]); X(MG(0x2a, 1, 0x01), m.r[2], m.r[3]);
    X(MG(0x2a, 1, 0x10), m.r[4], m.r[5]); X(MG(0x2a, 1, 0x11), m.r[6], m.r[7]);
    X(MG(0x2a, 2, props), d, 0);
}

[numthreads(32, 1, 1)]
void main(uint3 gid : SV_GroupID)
{
    uint t = gid.x;
    M8 C = LoadW(0xa6, 0x100000 + t * 1024, 64);
#ifdef KERNEL_F16
    M8 A = LoadW(0x04, t * 1024, 32);
    M8 B = LoadU(0x94, t * 512, 32);
    M8 D = MulAcc(0x05, A, B, C);
    StoreU(Copy(D, 0x26, 20, 1), 0x94, 0x100000 + t * 512, 32);
#else
    M8 A = LoadW(0x0a, t * 256, 16);
    M8 B = LoadU(0x9a, t * 256, 16);
    M8 D = MulAcc(0x07, A, B, C);
    StoreU(Copy(D, 0x26, 20, 1), 0x94, 0x400000 + t * 512, 32);
    M8 Q = Copy(D, 0x26, 26, 1);
    StoreU(Q, 0x9a, 0x200000 + t * 256, 16);
    M8 Q2 = Copy(Q, 0x1a, 26, 0);
    M8 R = Copy(Q2, 0x1a, 38, 0);
    StoreU(Copy(R, 0x26, 20, 1), 0x94, 0x600000 + t * 512, 32);
#endif
}
